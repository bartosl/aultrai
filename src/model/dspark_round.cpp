// DSpark / DFlash speculative verify round.
#include "model.h"
#include "model/internal.h"
#include "model/dspark_graph.h"
#include "model/dspark_lookup.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace aul {

void Engine::build_dspark_verify() {
    if (!dspark_ || has_mtp_) return;
    const auto& info = dspark_->info();
    const bool head_ok = (head_fmt_ == 0 || head_fmt_ == 4 || head_fmt_ == 14 ||
                          (head_fmt_ == 2 && p_gemv_q5k_m_ != VK_NULL_HANDLE));
    if (!head_ok) {
        if (dspark_auto_) {
            logi("[dspark] auto-attach skipped: target lm_head fmt=%u unsupported by verify",
                 (unsigned)head_fmt_);
            dspark_.reset();
            return;
        }
        fail("dspark verify: target lm_head fmt=%d unsupported", (int)head_fmt_);
    }

    const int max_k = info.sample_from_anchor
    ? std::min(info.block_size, dspark::kMaxDraftRows)
    : std::max(1, std::min(info.block_size - 1, dspark::kMaxDraftRows));
    // k=4 -> M=5 verify rows: single weight pass across all small-batch GEMVs.
    dspark_ndraft_ = std::min(4, max_k);
    if (const char* k = getenv("AULTRAI_DSPARK_K")) {
        const int kv = atoi(k);
        if (kv >= 1) dspark_ndraft_ = std::min(kv, max_k);
    }

    const int E = cfg.n_embd, V = cfg.n_vocab;
    const bool saved_nobarrier = nobarrier_;
    nobarrier_ = false;

    auto build_pair = [&](int k, VkCommandBuffer& verify, VkCommandBuffer& head) {
        const int nb = k + 1;
        if (nb < 2 || nb > dspark::kMaxBlockRows)
            fail("dspark verify: bad draft count %d (1..%d)", k, dspark::kMaxDraftRows);
        build_prefill_graph(false, nb, &verify);
        VkCommandBuffer cb = vk.begin(false);
        head = cb;
        // Order after verify when submitted via vk.submit2(vcb, hcb).
        vk.barrier(cb);
        auto disp = [&](VkPipeline p, uint32_t gx, const PC& pc) {
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0,
                                    nullptr);
            vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t)sizeof(PC),
                               pc.u);
            vkCmdDispatch(cb, gx, 1, 1);
            if (!nobarrier_) vk.barrier(cb);
        };
        {
            PC r{};
            r.u[0] = act_off_.X;
            r.u[1] = act_off_.XB;
            r.u[2] = out_norm_;
            r.u[3] = (uint32_t)E;
            r.u[4] = (uint32_t)nb;
            memcpy(&r.u[5], &cfg.rms_eps, 4);
            r.u[7] = 2u; // 4-subgroup parallel RMSNorm
            disp(p_rms_, (uint32_t)nb, r);
        }
        {
            PC q{};
            q.u[0] = act_off_.XB;
            q.u[3] = (uint32_t)(nb * E);
            disp(p_quant_, (uint32_t)(nb * E) / 64u, q);
        }
        if (head_fmt_ == 2) {
            uint32_t sc_bits = 0, cap_bits = 0;
            if (arch_ == "muse-glimmer" && cfg.logit_scale != 1.0f &&
                !getenv("AULTRAI_NO_LOGIT_SCALE"))
                memcpy(&sc_bits, &cfg.logit_scale, 4);
            if (cfg.final_logit_softcap > 0.0f && !getenv("AULTRAI_NO_SOFTCAP"))
                memcpy(&cap_bits, &cfg.final_logit_softcap, 4);
            const bool r2 = nb <= 5;
            const uint32_t gx = r2 ? (((uint32_t)V + 7u) / 8u) : (((uint32_t)V + 3u) / 4u);
            for (int t0 = 0; t0 < nb; t0 += 8) {
                PC h{};
                h.u[0] = (uint32_t)(head_q_ / 16);
                h.u[1] = dspark_l_.DLOGITS;
                h.u[2] = (uint32_t)E;
                h.u[3] = (uint32_t)V;
                h.u[4] = (uint32_t)V;
                h.u[5] = (uint32_t)t0 | (r2 ? 0x80000000u : 0u);
                h.u[6] = sc_bits;
                h.u[7] = cap_bits;
                disp(p_gemv_q5k_m_, gx, h);
            }
        } else {
            PC h{};
            h.u[0] = (uint32_t)(head_q_ / 16);
            if (head_fmt_ == 4 && p_gemv_q6k_m_ != VK_NULL_HANDLE && nb <= 8) {
                h.u[1] = dspark_l_.DLOGITS;
                h.u[2] = (uint32_t)E;
                h.u[3] = (uint32_t)V;
                h.u[4] = 0;
                h.u[5] = (uint32_t)(head_s_ / 2);
                h.u[6] = (uint32_t)V;
                disp(p_gemv_q6k_m_, ((uint32_t)V + 3u) / 4u, h);
            } else if (head_fmt_ == 4) {
                h.u[1] = (uint32_t)(head_s_ / 2);
                h.u[2] = dspark_l_.DLOGITS;
                h.u[3] = (uint32_t)E;
                h.u[4] = (uint32_t)V;
                h.u[5] = (uint32_t)V;
                disp(p_gemm_q6k_, ((uint32_t)V + 3u) / 4u, h);
            } else if (head_fmt_ == 14) {
                h.u[1] = dspark_l_.DLOGITS;
                h.u[2] = (uint32_t)E;
                h.u[3] = (uint32_t)V;
                h.u[4] = (uint32_t)V;
                h.u[5] = 0;
                h.u[6] = (uint32_t)(head_s_ / 2);
                disp(p_gemm_iq2xxs_c66_, ((uint32_t)V + 7u) / 8u, h);
            } else {
                h.u[1] = (uint32_t)(head_s_ / 2);
                h.u[2] = dspark_l_.DLOGITS;
                h.u[3] = 0;
                h.u[4] = 0;
                h.u[5] = (uint32_t)E;
                h.u[6] = (uint32_t)V;
                h.u[7] = (uint32_t)V;
                disp(p_gemm_, ((uint32_t)V + 7u) / 8u, h);
            }
        }
        vk.end(cb);
    };

    dspark_short_k_ = std::min(2, dspark_ndraft_);
    if (dspark_short_k_ == dspark_ndraft_) {
        build_pair(dspark_ndraft_, cmd_verify_, cmd_dspark_head_);
        cmd_verify_short_ = cmd_verify_;
        cmd_dspark_head_short_ = cmd_dspark_head_;
    } else {
        build_pair(dspark_ndraft_, cmd_verify_, cmd_dspark_head_);
        build_pair(dspark_short_k_, cmd_verify_short_, cmd_dspark_head_short_);
    }
    nobarrier_ = saved_nobarrier;
    logi("[dspark] verify graphs built (long k=%d, short k=%d)", dspark_ndraft_,
         dspark_short_k_);
}

int Engine::dspark_propose(int32_t anchor, int32_t* out) {
    if (!dspark_) return 0;
    const int nd = std::max(1, std::min(dspark_ndraft_, dspark::kMaxDraftRows));
    dspark_hist_.push_back(anchor);
    dspark_pos_anchor_ = (int32_t)pos_;
    dspark_n_ctx_ = (int32_t)pos_ + 1 - (dspark_l_.ctx_excl ? 1 : 0);
    int32_t ds[dspark::kMaxDraftRows] = {0};
    dspark_draft_block(anchor, ds);
    if (getenv("AULTRAI_DSPARK_TIME"))
        logi("[dspark] conf %.3f", dspark_conf_);
    if (getenv("AULTRAI_DSPARK_NO_LOOKUP")) {
        for (int k = 0; k < nd; k++) out[k] = ds[k];
        return nd;
    }
    int32_t lk[dspark::kMaxDraftRows];
    dspark::LookupResult lr;
    const int lc = dspark::lookup_propose(dspark_hist_, nd, dspark::kLookupMin, lk, &lr);
    const bool use_lk = lc >= 2 || (lc >= 1 && lk[0] == ds[0]);
    for (int k = 0; k < nd; k++) out[k] = (use_lk && k < lc) ? lk[k] : ds[k];
    if (getenv("AULTRAI_DSPARK_TIME") && lc > 0)
        logi("[dspark] lookup: match %d, proposed %d, use=%d", lr.match_len, lc, (int)use_lk);
    return nd;
}

int Engine::dspark_verify_round(int32_t pending, const int32_t* drafts, int n_draft, float temp,
                                int top_k, float top_p, uint64_t& rng, int32_t* out,
                                int32_t* next_tok, bool short_block) {
    if (!dspark_ || !drafts) return 0;
    if (short_block && (!cmd_verify_short_ || !cmd_dspark_head_short_)) short_block = false;
    const VkCommandBuffer vcb = short_block ? cmd_verify_short_ : cmd_verify_;
    const VkCommandBuffer hcb = short_block ? cmd_dspark_head_short_ : cmd_dspark_head_;
    const int max_k = short_block ? dspark_short_k_ : dspark_ndraft_;
    if (vcb == VK_NULL_HANDLE || hcb == VK_NULL_HANDLE) return 0;
    if (n_draft < 1) n_draft = 1;
    if (n_draft > max_k) n_draft = max_k;
    if (n_draft > dspark::kMaxDraftRows) n_draft = dspark::kMaxDraftRows;
    if (max_k < 1 || max_k > dspark::kMaxDraftRows) return 0;
    const int vm = n_draft + 1;
    if (vm < 2 || vm > dspark::kMaxBlockRows) return 0;
    const int E = cfg.n_embd, V = cfg.n_vocab;
    const uint32_t p0 = pos_;
    if ((uint64_t)p0 + (uint64_t)vm > (uint64_t)cfg.ctx) return 0;
    if (dspark_l_.DLOGITS == 0 || dspark_l_.ctx_layer == 0) return 0;

    for (int i = 0; i < vm; i++) embed_row(i == 0 ? pending : drafts[i - 1], i);
    vk.flush_range(act_, (uint64_t)act_off_.X * 4, (uint64_t)vm * (uint64_t)E * 4);
    uint32_t* dyn = (uint32_t*)dyn_.ptr;
    dyn[0] = p0;
    dyn[1] = p0 + (uint32_t)vm;
    dyn[2] = 0;
    dyn[3] = (uint32_t)(vm - 1);
    dyn[4] = (uint32_t)vm;
    dyn[6] = 0u;
    dyn[9] = p0;
    vk.flush(dyn_);

    const double t_verify = now_ms();
    double trunk_ms = 0.0, head_ms = 0.0;
    if (getenv("AULTRAI_DSPARK_TIME")) {
        vk.submit(vcb);
        vk.wait();
        trunk_ms = now_ms() - t_verify;
        const double t_head = now_ms();
        vk.submit(hcb);
        vk.wait();
        head_ms = now_ms() - t_head;
    } else {
        // Single queue submission + single fence wait for trunk + head.
        vk.submit2(vcb, hcb);
        vk.wait();
    }
    const double verify_ms = now_ms() - t_verify;
    vk.invalidate_range(act_, (uint64_t)dspark_l_.DLOGITS * 4,
                        (uint64_t)vm * (uint64_t)V * 4);

    float* lg = (float*)act_.ptr + dspark_l_.DLOGITS;
    int n_emit = 0, accepted = 0;
    int32_t bonus = tok.eos_id;
    out[n_emit++] = pending;
    push_recent(pending);
    for (int i = 0; i < n_draft; i++) {
        float* row = lg + (size_t)i * (size_t)V;
        apply_penalties(row, n_vocab_, recent_, repeat_penalty_, penalty_counts_, presence_penalty_,
                        frequency_penalty_);
        const int32_t t = sample_row(row, temp, top_k, top_p, rng);
        if (t != drafts[i]) {
            bonus = t;
            break;
        }
        out[n_emit++] = drafts[i];
        push_recent(drafts[i]);
        dspark_hist_.push_back(drafts[i]);
        accepted++;
        if (drafts[i] == tok.eos_id) {
            bonus = drafts[i];
            break;
        }
    }
    if (accepted == n_draft) {
        float* row = lg + (size_t)n_draft * (size_t)V;
        apply_penalties(row, n_vocab_, recent_, repeat_penalty_, penalty_counts_, presence_penalty_,
                        frequency_penalty_);
        bonus = sample_row(row, temp, top_k, top_p, rng);
    }
    pos_ = p0 + (uint32_t)accepted + 1;
    if (pos_ > (uint32_t)cfg.ctx) pos_ = (uint32_t)cfg.ctx;

    const double t_ctx = now_ms();
    dspark_ctx_features((int)p0, 0, accepted + 1);
    if (getenv("AULTRAI_DSPARK_TIME"))
        logi("[dspark] round: accepted %d/%d, %d rows committed, trunk %.2f + head %.2f = %.2f ms, "
             "ctx %.2f ms",
             accepted, n_draft, accepted + 1, trunk_ms, head_ms, verify_ms, now_ms() - t_ctx);

    stats.spec_rounds++;
    stats.spec_drafts += n_draft;
    stats.spec_accepted += accepted;
    *next_tok = bonus;
    return n_emit;
}

} // namespace aul
