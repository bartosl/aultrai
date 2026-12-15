// DSpark speculative verify round (MCP5-P4.5).
//
// One target pass over the pending token + up to 7 drafts, the shared lm_head
// for all 8 rows, then accept the longest matching prefix. This differs from
// spec_round (MTP) in three ways: the verify graph is built for 8 rows on a
// target without a nextn block, the head writes the draft layout's DLOGITS,
// and after the round the target hidden states of the committed rows are fed
// back into the draft context cache instead of an MTP pending-h buffer.
//
// Correctness: the drafts are greedy point-mass proposals and every emitted
// token is decided by the target's own sampler (accept iff the sample equals
// the draft, otherwise emit the target sample). At temperature 0 this is
// exactly "accept iff the draft equals the target argmax"; at any temperature
// it preserves the target distribution. KV rows past the accepted prefix are
// overwritten by the next round (no SSM state on this target).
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
    if (head_fmt_ != 0 && head_fmt_ != 4 && head_fmt_ != 14) {
        if (dspark_auto_) {
            logi("[dspark] auto-attach skipped: target lm_head fmt=%u, draft needs Q8_0/Q6_K/IQ2_XXS-c66",
                 (unsigned)head_fmt_);
            dspark_.reset();
            return;
        }
        fail("dspark verify: the target lm_head must be Q8_0, Q6_K or fmt 14 (head_fmt_=%d)",
             head_fmt_);
    }
    // A 7-wide block reads the expert union of up to 8 rows; on this MoE target
    // that can cost more than the extra accepted tokens. AULTRAI_DSPARK_K picks
    // how many of the 7 drafts are verified (the acceptance harness reports the
    // per-k prefix so the choice is measured, not guessed).
    // Default k=4 (M=5): hits the M<=5 multi-row GEMV arm on dense + lm_head and
    // avoids loading ~20 extra MoE experts/layer for the low-survival slots 5..7.
    dspark_ndraft_ = std::min(4, dspark::kBlockRows);
    if (const char* k = getenv("AULTRAI_DSPARK_K")) {
        const int kv = atoi(k);
        dspark_ndraft_ = std::max(1, std::min(kv, dspark::kBlockRows));
    }
    const int E = cfg.n_embd, V = cfg.n_vocab;
    // The verify graph runs the full MoE trunk over several rows. Recorded
    // barriers are mandatory here regardless of --nobarrier (that debug flag
    // removes them from the whole graph and the MoE kernels race).
    const bool saved_nobarrier = nobarrier_;
    nobarrier_ = false;
    // Build one (verify, head) pair for k verified drafts. The short pair is
    // the auto controller's probe (k=2); the long pair is the normal block.
    auto build_pair = [&](int k, VkCommandBuffer& verify, VkCommandBuffer& head) {
        const int nb = k + 1;
        if (nb < 2 || nb > dspark::kBlockRows + 1)
            fail("dspark verify: bad draft count %d (1..%d)", k, dspark::kBlockRows);
        // Batched trunk pass: writes the nb KV rows and the post-layer
        // residuals (the draft capture hook fires over M=nb), no head.
        build_prefill_graph(false, nb, &verify);
        VkCommandBuffer cb = vk.begin(false);
        head = cb;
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
            disp(p_rms_, (uint32_t)nb, r);
        }
        {
            PC q{};
            q.u[0] = act_off_.XB;
            q.u[3] = (uint32_t)(nb * E);
            disp(p_quant_, (uint32_t)(nb * E) / 64u, q);
        }
        {
            PC h{};
            h.u[0] = (uint32_t)(head_q_ / 16);
            if (head_fmt_ == 4 && p_gemv_q6k_m_ != VK_NULL_HANDLE && nb <= 5) {
                // Q6_K batched GEMV (the MTP verify-head mechanism): the lm_head
                // block is read once for every row, block scales in u[5].
                h.u[1] = dspark_l_.DLOGITS;
                h.u[2] = (uint32_t)E;
                h.u[3] = (uint32_t)V;
                h.u[4] = 0;
                h.u[5] = (uint32_t)(head_s_ / 2);
                h.u[6] = (uint32_t)V;
                disp(p_gemv_q6k_m_, ((uint32_t)V + 3u) / 4u, h);
            } else if (head_fmt_ == 4) { // Q6_K: {wq, block scales, out, cols, rows, ostride}
                h.u[1] = (uint32_t)(head_s_ / 2);
                h.u[2] = dspark_l_.DLOGITS;
                h.u[3] = (uint32_t)E;
                h.u[4] = (uint32_t)V;
                h.u[5] = (uint32_t)V;
                disp(p_gemm_q6k_, ((uint32_t)V + 3u) / 4u, h);
            } else if (head_fmt_ == 14) {
                // Compact IQ2_XXS batch GEMM: {wq, out, cols, rows, ostride, t_off, ws}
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
    // The request history for the lookup drafter ends at the anchor (the token
    // at pos_); committed drafts are appended by verify_round.
    dspark_hist_.push_back(anchor);
    dspark_pos_anchor_ = (int32_t)pos_;
    dspark_n_ctx_ = (int32_t)pos_ + 1 - (dspark_l_.ctx_excl ? 1 : 0);
    int32_t ds[7] = {0};
    dspark_draft_block(anchor, ds);
    if (getenv("AULTRAI_DSPARK_TIME"))
        logi("[dspark] conf %.3f", dspark_conf_);
    if (getenv("AULTRAI_DSPARK_NO_LOOKUP")) {
        for (int k = 0; k < 7; k++) out[k] = ds[k];
        return 7;
    }
    int32_t lk[7];
    dspark::LookupResult lr;
    const int lc = dspark::lookup_propose(dspark_hist_, 7, dspark::kLookupMin, lk, &lr);
    // A >=2-token lookup replaces the block prefix; a single token only wins
    // when it agrees with DSpark (it then carries no information).
    const bool use_lk = lc >= 2 || (lc >= 1 && lk[0] == ds[0]);
    for (int k = 0; k < 7; k++) out[k] = (use_lk && k < lc) ? lk[k] : ds[k];
    if (getenv("AULTRAI_DSPARK_TIME") && lc > 0)
        logi("[dspark] lookup: match %d, proposed %d, use=%d", lr.match_len, lc, (int)use_lk);
    return 7;
}

int Engine::dspark_verify_round(int32_t pending, const int32_t* drafts, int n_draft, float temp,
                                int top_k, float top_p, uint64_t& rng, int32_t* out,
                                int32_t* next_tok, bool short_block) {
    if (!dspark_ || !drafts) return 0;
    // Auto's probe uses the shorter captured graph; force/1 and the long mode
    // use the full 7-draft graph. Fall back to the long pair if the short pair
    // was not built (AULTRAI_DSPARK_K=1/2 aliases them at init).
    if (short_block && (!cmd_verify_short_ || !cmd_dspark_head_short_)) short_block = false;
    const VkCommandBuffer vcb = short_block ? cmd_verify_short_ : cmd_verify_;
    const VkCommandBuffer hcb = short_block ? cmd_dspark_head_short_ : cmd_dspark_head_;
    const int max_k = short_block ? dspark_short_k_ : dspark_ndraft_;
    if (vcb == VK_NULL_HANDLE || hcb == VK_NULL_HANDLE) return 0;
    // Hard bounds: each verify graph and head graph is captured for exactly
    // max_k + 1 rows (<= 8). A bad value here would dispatch the prefill graph
    // past its capture, so clamp before anything is recorded.
    if (n_draft < 1) n_draft = 1;
    if (n_draft > max_k) n_draft = max_k;
    if (n_draft > dspark::kBlockRows) n_draft = dspark::kBlockRows;
    if (max_k < 1 || max_k > dspark::kBlockRows) return 0;
    const int vm = n_draft + 1;
    if (vm < 2 || vm > dspark::kBlockRows + 1) return 0;
    const int E = cfg.n_embd, V = cfg.n_vocab;
    const uint32_t p0 = pos_;
    // Never dispatch KV rows past the resolved context.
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
    dyn[9] = p0;
    vk.flush(dyn_);

    const double t_verify = now_ms();
    vk.submit(vcb);
    // VkCtx::submit() resets the one shared fence on every call, so two queued
    // submits without a wait would reset a fence that is still pending. Keep the
    // wait; the separate barrier-only command buffer is redundant because
    // build_prefill_graph already ends vcb with a compute->compute barrier.
    vk.wait();
    const double trunk_ms = now_ms() - t_verify;
    const double t_head = now_ms();
    vk.submit(hcb);
    vk.wait();
    const double head_ms = now_ms() - t_head;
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
    // Accepted+1 rows are committed; rejected KV rows stay at positions >= the
    // new pos_ and the next round overwrites them (this target has no SSM
    // state, so no explicit rollback copy is needed and pos_ cannot underflow).
    pos_ = p0 + (uint32_t)accepted + 1;
    if (pos_ > (uint32_t)cfg.ctx) pos_ = (uint32_t)cfg.ctx; // defensive

    // Feed the committed rows' target hidden states into the draft context.
    // Capture row r is the residual of the token at p0 + r, and context rows
    // for the next anchor (p0 + accepted + 1) are exactly p0..p0+accepted.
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
