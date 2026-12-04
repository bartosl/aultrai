// MTP (nextn) drafter + speculative verify.
#include "model.h"
#include "model/internal.h"
#include <cstdlib>
#include <cstring>
#include <vector>

namespace aul {
// ---- MTP (nextn) draft step ------------------------------------------------
// Two graphs over the same layer: with_head = the drafter (needs logits + argmax),
// body-only = priming the draft's KV from the trunk's accepted tokens.
void Engine::build_mtp_graph(bool with_head) {
    if (!has_mtp_) return;
    const int E = cfg.n_embd, F = cfg.n_ff, HD = cfg.head_dim;
    const int q_rows = cfg.n_heads * HD, k_rows = cfg.n_kv_heads * HD;
    const int qkv_rows = 2 * q_rows + 2 * k_rows;
    const Layer& L = mtp_;

    VkCommandBuffer cb = vk.begin(false);
    auto dispatch = [&](VkPipeline pl, uint32_t gx, const PC& pc, uint32_t gy = 1u) {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0, nullptr);
        vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, pc.u);
        vkCmdDispatch(cb, gx, gy, 1);
        if (!nobarrier_) vk.barrier(cb);
    };
    auto rms = [&](uint32_t in, uint32_t out, uint32_t w, uint32_t n, uint32_t rows) {
        PC pc{};
        pc.u[0] = in; pc.u[1] = out; pc.u[2] = w; pc.u[3] = n; pc.u[4] = rows;
        memcpy(&pc.u[5], &cfg.rms_eps, 4);
        dispatch(p_rms_, rows, pc);
    };
    auto quant = [&](uint32_t src, uint32_t n) {
        PC pc{};
        pc.u[0] = src; pc.u[3] = n;
        dispatch(p_quant_, (n + 63) / 64, pc);
    };
    auto gv = [&](uint64_t q, uint64_t so, uint32_t rows, uint32_t cols, uint32_t out, int fmt, bool acc) {
        PC pc{};
        pc.u[0] = (uint32_t)(q / 16);
        if (fmt) {
            pc.u[1] = out; pc.u[2] = cols; pc.u[3] = rows; pc.u[4] = acc ? 1u : 0u;
            if (fmt == 4) pc.u[5] = (uint32_t)(so / 2); // Q6_K: f16 block scales live in ws_
            dispatch(gemv_pipe((uint8_t)fmt), (rows + 3) / 4, pc);
        } else {
            pc.u[1] = (uint32_t)(so / 2); pc.u[2] = 0; pc.u[3] = 0;
            pc.u[4] = cols; pc.u[5] = out; pc.u[6] = rows; pc.u[7] = acc ? 1u : 0u;
            dispatch(gemv_pipe(0), (rows + 3) / 4, pc);
        }
    };

    // x = eh_proj( cat(enorm(emb_draft), hnorm(h_trunk)) )
    rms(act_off_.MTP_EMB, act_off_.MTP_IN, L.mtp_enorm, (uint32_t)E, 1);
    rms(act_off_.MTP_H, act_off_.MTP_IN + (uint32_t)E, L.mtp_hnorm, (uint32_t)E, 1);
    quant(act_off_.MTP_IN, 2u * (uint32_t)E);
    gv(L.eh_q, L.eh_s, (uint32_t)E, 2u * (uint32_t)E, act_off_.MTP_X, L.fmt_eh, false);

    // attention block (q35 layout: q+gate interleaved, then k, then v)
    rms(act_off_.MTP_X, act_off_.XB, L.attn_norm, (uint32_t)E, 1);
    quant(act_off_.XB, (uint32_t)E);
    gv(L.qkv_q, L.qkv_s, (uint32_t)(2 * q_rows), (uint32_t)E, act_off_.QKV, L.fmt_qkv, false);
    gv(L.k_q, L.k_s, (uint32_t)k_rows, (uint32_t)E, act_off_.QKV + (uint32_t)(2 * q_rows), L.fmt_k, false);
    gv(L.v_q, L.v_s, (uint32_t)k_rows, (uint32_t)E, act_off_.QKV + (uint32_t)(2 * q_rows + k_rows),
       L.fmt_v, false);
    {
        PC pc{};
        pc.u[0] = act_off_.QKV; pc.u[1] = act_off_.Q; pc.u[2] = act_off_.GATE;
        pc.u[3] = (uint32_t)cfg.n_heads; pc.u[4] = (uint32_t)HD;
        pc.u[5] = (uint32_t)qkv_rows; pc.u[6] = (uint32_t)q_rows;
        dispatch(p_split_, (uint32_t)cfg.n_heads, pc);
    }
    const uint32_t qsrc = act_off_.Q;
    const uint32_t ksrc = act_off_.QKV + (uint32_t)(2 * q_rows);
    const uint32_t vsrc = ksrc + (uint32_t)k_rows;
    rms(qsrc, qsrc, L.q_norm, (uint32_t)HD, (uint32_t)cfg.n_heads);
    rms(ksrc, ksrc, L.k_norm, (uint32_t)HD, (uint32_t)cfg.n_kv_heads);
    {
        PC pc{};
        pc.u[0] = qsrc; pc.u[1] = ksrc; pc.u[2] = (uint32_t)cfg.n_heads;
        pc.u[3] = (uint32_t)cfg.n_kv_heads; pc.u[4] = (uint32_t)HD;
        pc.u[5] = invfreq_off_; pc.u[6] = (uint32_t)cfg.n_rot;
        dispatch(p_rope_, (uint32_t)(cfg.n_heads + cfg.n_kv_heads), pc);
        PC k{};
        k.u[0] = ksrc; k.u[1] = vsrc; k.u[2] = (uint32_t)L.kv_slot;
        k.u[3] = (uint32_t)cfg.n_kv_heads; k.u[4] = (uint32_t)HD; k.u[5] = (uint32_t)cfg.ctx;
        dispatch(p_kvstore_, ((uint32_t)(cfg.n_kv_heads * HD) + 255) / 256, k);
        PC a{};
        a.u[0] = qsrc; a.u[1] = act_off_.ATTN; a.u[2] = (uint32_t)L.kv_slot;
        a.u[3] = (uint32_t)cfg.n_heads; a.u[4] = (uint32_t)cfg.n_kv_heads;
        a.u[5] = (uint32_t)HD; a.u[6] = (uint32_t)cfg.ctx;
        dispatch(p_attn_, (uint32_t)cfg.n_heads, a);
        PC g{};
        g.u[0] = act_off_.ATTN; g.u[1] = act_off_.GATE; g.u[2] = (uint32_t)q_rows;
        dispatch(p_attn_gate_, ((uint32_t)q_rows + 255) / 256, g);
    }
    quant(act_off_.ATTN, (uint32_t)q_rows);
    gv(L.wo_q, L.wo_s, (uint32_t)E, (uint32_t)q_rows, act_off_.MTP_X, L.fmt_wo, true);

    // FFN: the nextn block is a full decoder layer of the same kind the trunk runs, so
    // a MoE model needs the router + k experts + the shared expert here as well.
    // The residual stream of the draft is MTP_X.
    rms(act_off_.MTP_X, act_off_.XB, L.ffn_norm, (uint32_t)E, 1);
    quant(act_off_.XB, (uint32_t)E);
    if (cfg.n_expert) {
        const uint32_t nfe = (uint32_t)cfg.n_ff_exp;
        const uint32_t nact = (uint32_t)cfg.n_expert_used * nfe;
        { // router: the batched GEMM kernel (GEMV/GEMM disagreed by ~0.6 in the trunk)
            PC g{};
            g.u[0] = (uint32_t)(L.rt_q / 16);
            if (L.fmt_rt) {
                g.u[1] = act_off_.MOE_LOG;
                g.u[2] = (uint32_t)E;
                g.u[3] = (uint32_t)cfg.n_expert;
                g.u[4] = (uint32_t)cfg.n_expert;
            } else {
                g.u[1] = (uint32_t)(L.rt_s / 2);
                g.u[2] = act_off_.MOE_LOG;
                g.u[3] = 0;
                g.u[4] = 0;
                g.u[5] = (uint32_t)E;
                g.u[6] = (uint32_t)cfg.n_expert;
                g.u[7] = (uint32_t)cfg.n_expert;
            }
            dispatch(gemm_pipe(L.fmt_rt), ((uint32_t)cfg.n_expert + 7) / 8, g);
        }
        {
            PC pc{};
            pc.u[0] = act_off_.MOE_LOG;
            pc.u[1] = (uint32_t)cfg.n_expert;
            pc.u[2] = (uint32_t)cfg.n_expert_used;
            dispatch(p_moe_route_, 1, pc);
        }
        // single token, one expert per slot: identical encoding to the trunk decode path
        auto moe_gv = [&](uint64_t q, uint64_t so, uint32_t rows, uint32_t cols, uint32_t out,
                          uint8_t fmt, uint32_t stride, uint32_t flags) {
            PC pc{};
            pc.u[0] = (uint32_t)(q / 16);
            pc.u[1] = (uint32_t)((fmt == 20 || fmt == 22) ? so / 4 : so / 2);
            pc.u[2] = cols;
            pc.u[3] = out;
            pc.u[4] = rows;
            pc.u[5] = flags;
            pc.u[6] = (uint32_t)cfg.n_expert_used;
            pc.u[7] = stride;
            VkPipeline pl = moe_pipe_decode(fmt);
            uint32_t lpr = std::min<uint32_t>(64u, (cols / 256u) * 8u);
            uint32_t rpw = lpr ? 64u / lpr : 1u;
            uint32_t wgs = (rows + 4u * rpw - 1u) / (4u * rpw);
            dispatch(pl, wgs, pc, (flags & 16u) ? (uint32_t)cfg.n_expert_used : 1u);
        };
        moe_gv(L.ge_q, L.ge_s, nfe, (uint32_t)E, act_off_.MOE_GU, L.fmt_ge, L.ge_stride, 20u);
        moe_gv(L.ue_q, L.ue_s, nfe, (uint32_t)E, act_off_.MOE_UP, L.fmt_ue, L.ue_stride, 20u);
        {
            PC pc{};
            pc.u[0] = act_off_.MOE_GU; pc.u[1] = act_off_.MOE_UP; pc.u[2] = nact;
            dispatch(p_swiglu_, (nact + 255) / 256, pc);
        }
        quant(act_off_.MOE_GU, nact);
        moe_gv(L.de_q, L.de_s, (uint32_t)E, nfe, act_off_.MTP_X, L.fmt_de, L.de_stride, 11u);
        if (cfg.n_expert_shared) {
            // the expert down requantised aq_, so the shared expert must re-read a
            // freshly quantised activation (same as the trunk)
            quant(act_off_.XB, (uint32_t)E);
            const uint32_t nfs = (uint32_t)cfg.n_ff_shexp;
            gv(L.shg_q, L.shg_s, 1, (uint32_t)E, act_off_.MOE_SH, L.fmt_shg, false);
            gv(L.she_q, L.she_s, nfs, (uint32_t)E, act_off_.MOE_SHG, L.fmt_she, false);
            gv(L.shu_q, L.shu_s, nfs, (uint32_t)E, act_off_.MOE_SHU, L.fmt_shu, false);
            {
                PC pc{};
                pc.u[0] = act_off_.MOE_SHG; pc.u[1] = act_off_.MOE_SHU; pc.u[2] = nfs;
                dispatch(p_swiglu_, (nfs + 255) / 256, pc);
            }
            quant(act_off_.MOE_SHG, nfs);
            gv(L.shd_q, L.shd_s, (uint32_t)E, nfs, act_off_.MOE_SHD, L.fmt_shd, false);
            {
                PC pc{};
                pc.u[0] = act_off_.MTP_X;
                pc.u[1] = act_off_.MOE_SHD;
                pc.u[2] = act_off_.MOE_SH;
                pc.u[3] = (uint32_t)E;
                dispatch(p_shexp_, ((uint32_t)E + 63) / 64, pc);
            }
        }
    } else {
        gv(L.gu_q, L.gu_s, (uint32_t)F, (uint32_t)E, act_off_.GU, L.fmt_gu, false);
        gv(L.gu2_q, L.gu2_s, (uint32_t)F, (uint32_t)E, act_off_.UP, L.fmt_gu2, false);
        {
            PC pc{};
            pc.u[0] = act_off_.GU; pc.u[1] = act_off_.UP; pc.u[2] = (uint32_t)F;
            dispatch(p_swiglu_, ((uint32_t)F + 255) / 256, pc);
        }
        quant(act_off_.GU, (uint32_t)F);
        gv(L.wd_q, L.wd_s, (uint32_t)E, (uint32_t)F, act_off_.MTP_X, L.fmt_wd, true);
    }

    // shared head norm + head -> draft logits, argmax into dyn[11].
    // Only the draft graph needs this; the ingest graph (priming the MTP KV from the
    // prompt) would pay a full lm_head read per prompt token for logits it discards.
    if (with_head) {
        rms(act_off_.MTP_X, act_off_.XB, L.mtp_head_norm, (uint32_t)E, 1);
        quant(act_off_.XB, (uint32_t)E);
        gv(head_q_, head_s_, (uint32_t)cfg.n_vocab, (uint32_t)E, act_off_.MTP_LOGITS, head_fmt_, false);
        {
            PC pc{};
            pc.u[0] = act_off_.MTP_LOGITS; pc.u[1] = (uint32_t)cfg.n_vocab; pc.u[2] = 11;
            dispatch(p_argmax_, 1, pc);
        }
    }
    vk.end(cb);
    if (with_head) cmd_mtp_ = cb; else cmd_mtp_body_ = cb;
    logi("[mtp] draft %s graph built", with_head ? "head" : "body");
}

// Runs the MTP block over the tokens the trunk just processed (so the MTP keeps
// its own KV history and the pending post-norm h for the next draft).
void Engine::mtp_ingest(const std::vector<int32_t>& toks, uint32_t pos0, int h_row) {
    if (!has_mtp_ || toks.empty()) return;
    const int E = cfg.n_embd;
    const int m = (int)toks.size();
    if (mtp_h_raw_) {
        // The MTP block normalizes its own h input (nextn.hnorm), so it must be fed the
        // trunk's *final* hidden state, not the output-normalized one the lm_head reads.
        // Feeding out_norm(X) here double-normalized h and wrecked the draft accuracy.
        vk.invalidate(act_);
        const float* src = (const float*)act_.ptr + act_off_.X + (uint32_t)h_row * (uint32_t)E;
        memcpy((float*)act_.ptr + act_off_.MTP_HB, src, (size_t)m * (size_t)E * 4);
    } else { // pre-output-norm rows via the GPU rms kernel (A/B: AU_MTP_H_RAW=0)
        VkCommandBuffer cb = vk.begin(true);
        PC pc{};
        pc.u[0] = act_off_.X + (uint32_t)h_row * (uint32_t)E;
        pc.u[1] = act_off_.MTP_HB;
        pc.u[2] = out_norm_;
        pc.u[3] = (uint32_t)E;
        pc.u[4] = (uint32_t)m;
        memcpy(&pc.u[5], &cfg.rms_eps, 4);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_rms_);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0, nullptr);
        vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, pc.u);
        vkCmdDispatch(cb, (uint32_t)m, 1, 1);
        vk.end(cb);
        vk.submit(cb);
        vk.wait();
        vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cb);
        vk.invalidate(act_);
    }
    uint32_t* dyn = (uint32_t*)dyn_.ptr;
    for (int k = 0; k < m; k++) {
        const uint32_t hoff = (k == 0) ? act_off_.MTP_H : act_off_.MTP_HB + (uint32_t)(k - 1) * (uint32_t)E;
        memcpy((float*)act_.ptr + act_off_.MTP_H, (float*)act_.ptr + hoff, (size_t)E * 4);
        embed_to(toks[(size_t)k], act_off_.MTP_EMB);
        vk.flush(act_);
        dyn[0] = pos0 + (uint32_t)k;
        dyn[1] = pos0 + (uint32_t)k + 1;
        dyn[9] = pos0 + (uint32_t)k;
        dyn[4] = 1;
        vk.flush(dyn_);
        // Body-only graph: priming the draft's KV needs no logits, so it must not pay
        // for the 273 MB lm_head read per token (that was doubling prefill with MTP on).
        vk.submit(getenv("AU_MTP_PROBE") ? cmd_mtp_ : cmd_mtp_body_);
        vk.wait();
        vk.invalidate(act_);
        if (getenv("AU_MTP_PROBE") && k + 1 < m)
            logi("[mtp-probe] pos %u: mtp %d (%s) | next %d (%s)", pos0 + (uint32_t)k,
                 (int)((uint32_t*)dyn_.ptr)[11], tok_str((int32_t)((uint32_t*)dyn_.ptr)[11]).c_str(),
                 toks[(size_t)k + 1], tok_str(toks[(size_t)k + 1]).c_str());
    }
    // pending h for the next call = the last post-norm row
    memcpy((float*)act_.ptr + act_off_.MTP_H,
           (float*)act_.ptr + act_off_.MTP_HB + (size_t)(m - 1) * (size_t)E, (size_t)E * 4);
    vk.flush(act_);
    if (getenv("AU_MTP_PROBE")) {
        const uint16_t* kcv = (const uint16_t*)kc_.ptr;
        const uint64_t kb = (uint64_t)mtp_.kv_slot * cfg.n_kv_heads * cfg.ctx * cfg.head_dim;
        float* lg = (float*)act_.ptr + act_off_.MTP_LOGITS;
        float* mx = (float*)act_.ptr + act_off_.MTP_X;
        float* px = (float*)act_.ptr + act_off_.MTP_H;
        logi("[mtp-dbg] kv slot %d pos0: %.4f %.4f %.4f %.4f", mtp_.kv_slot,
             half_to_float(kcv[kb + 0]), half_to_float(kcv[kb + 1]), half_to_float(kcv[kb + 2]),
             half_to_float(kcv[kb + 3]));
        logi("[mtp-dbg] h[0..3] %.4f %.4f %.4f %.4f | X[0..3] %.4f %.4f %.4f %.4f", px[0], px[1], px[2],
             px[3], mx[0], mx[1], mx[2], mx[3]);
        logi("[mtp-dbg] logits[0..3] %.4f %.4f %.4f %.4f", lg[0], lg[1], lg[2], lg[3]);
    }
}

void Engine::mtp_draft(int32_t tok_emb, int n_drafts, int32_t* out, int h_row) {
    if (!has_mtp_) return;
    const int E = cfg.n_embd;
    uint32_t* dyn = (uint32_t*)dyn_.ptr;
    if (h_row > 0) {
        // bring the hidden state of the last chunk row to row 0 (the graph reads row 0)
        memmove((float*)act_.ptr + act_off_.X, (float*)act_.ptr + act_off_.X + (size_t)h_row * cfg.n_embd,
                (size_t)cfg.n_embd * 4);
        vk.flush(act_);
    }
    for (int k = 0; k < n_drafts; k++) {
        embed_to(tok_emb, act_off_.MTP_EMB);
        vk.flush(act_);
        dyn[0] = pos_ + (uint32_t)k;
        dyn[1] = pos_ + (uint32_t)k + 1;
        dyn[3] = 0;
        dyn[4] = 1;
        dyn[9] = pos_ + (uint32_t)k;
        vk.flush(dyn_);
        vk.submit(cmd_mtp_);
        vk.wait();
        vk.invalidate(act_);
        vk.invalidate(dyn_);
        int32_t t = (int32_t)((uint32_t*)dyn_.ptr)[11];
        out[k] = t;
        tok_emb = t;
        // the baseline chains the *draft's own* hidden state into the next step: at step k+1
        // the MTP block sees (emb(drafted token), h of the previous MTP output). Without
        // this every step re-uses the trunk h and the draft degrades to the 1-token case.
        if (k + 1 < n_drafts)
            memcpy((float*)act_.ptr + act_off_.MTP_H, (float*)act_.ptr + act_off_.MTP_X,
                   (size_t)E * 4);
    }
}

void Engine::build_spec_graph() {
    if (!has_mtp_) return;
    const int E = cfg.n_embd;
    const uint32_t VM = (uint32_t)spec_vm_; // rows verified in one pass: pending + drafts
    const bool saved_narrow = narrow_gemm_;
    // The narrow int8 kernels are compiled for exactly two token rows (TMAX=2). With a
    // single draft that is the best choice; with more drafts we use the batched kernels,
    // which stage up to 32 rows and still read each weight block only once - the whole
    // point of speculating on a bandwidth-bound GPU.
    narrow_gemm_ = (VM == 2);
    VkCommandBuffer cb = vk.begin(false);
    cmd_head2_ = cb;
    auto dispatch = [&](VkPipeline pl, uint32_t gx, const PC& pc, uint32_t gy = 1u) {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0, nullptr);
        vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, pc.u);
        vkCmdDispatch(cb, gx, gy, 1);
        if (!nobarrier_) vk.barrier(cb);
    };
    { // out_norm over the verify rows
        PC pc{};
        pc.u[0] = act_off_.X;
        pc.u[1] = act_off_.XB;
        pc.u[2] = out_norm_;
        pc.u[3] = (uint32_t)E;
        pc.u[4] = VM;
        memcpy(&pc.u[5], &cfg.rms_eps, 4);
        dispatch(p_rms_, VM, pc);
    }
    { // quantize the verify rows
        PC pc{};
        pc.u[0] = act_off_.XB;
        pc.u[3] = VM * (uint32_t)E;
        dispatch(p_quant_, (VM * (uint32_t)E + 63u) / 64u, pc);
    }
    { // head over all verify rows, one read of lm_head for the whole batch.
      // Each format's GEMM has its own push-constant layout and grid - the Q6_K head
      // (Ornith's native lm_head format) in particular takes its block scales in u[1],
      // which the previous 2-row code did not do, so the batched logits were garbage.
        PC pc{};
        pc.u[0] = (uint32_t)(head_q_ / 16);
        if (head_fmt_ == 4 && p_gemv_q6k_m_ != VK_NULL_HANDLE && VM <= 5) {
            // Q6_K batched GEMV: the lm_head block (256 MB) is read once for all
            // verify rows at ~2x the bandwidth of the batched gemm's LDS path.
            pc.u[1] = act_off_.SPEC_LOGITS;
            pc.u[2] = (uint32_t)E;
            pc.u[3] = (uint32_t)cfg.n_vocab;
            pc.u[4] = 0;
            pc.u[5] = (uint32_t)(head_s_ / 2);
            pc.u[6] = (uint32_t)cfg.n_vocab; // ostride
            dispatch(p_gemv_q6k_m_, ((uint32_t)cfg.n_vocab + 3) / 4, pc);
        } else if (head_fmt_ == 4) { // Q6_K: {wq, block scales, out, cols, rows, ostride}
            pc.u[1] = (uint32_t)(head_s_ / 2);
            pc.u[2] = act_off_.SPEC_LOGITS;
            pc.u[3] = (uint32_t)E;
            pc.u[4] = (uint32_t)cfg.n_vocab;
            pc.u[5] = (uint32_t)cfg.n_vocab; // ostride between output token rows
            dispatch(gemm_pipe(head_fmt_), ((uint32_t)cfg.n_vocab + 3) / 4, pc);
        } else if (head_fmt_) {
            pc.u[1] = act_off_.SPEC_LOGITS;
            pc.u[2] = (uint32_t)E;
            pc.u[3] = (uint32_t)cfg.n_vocab;
            pc.u[4] = (uint32_t)cfg.n_vocab; // ostride
            pc.u[5] = 0;                     // first token of the pass
            dispatch(gemm_pipe(head_fmt_), ((uint32_t)cfg.n_vocab + 7) / 8, pc);
        } else {
            pc.u[1] = (uint32_t)(head_s_ / 2);
            pc.u[2] = act_off_.SPEC_LOGITS;
            pc.u[3] = 0;
            pc.u[4] = 0;
            pc.u[5] = (uint32_t)E;
            pc.u[6] = (uint32_t)cfg.n_vocab;
            pc.u[7] = (uint32_t)cfg.n_vocab;
            dispatch(p_gemm_, ((uint32_t)cfg.n_vocab + 7) / 8, pc);
        }
    }
    vk.end(cb);
    narrow_gemm_ = saved_narrow;
    logi("[mtp] verify graph built (batched head, %u rows, fmt %u)", VM, (unsigned)head_fmt_);
}

static int32_t argmax_row(const float* l, uint32_t n) {
    int32_t best = 0;
    float bv = l[0];
    for (uint32_t i = 1; i < n; i++)
        if (l[i] > bv) { bv = l[i]; best = (int32_t)i; }
    return best;
}

// One MTP speculative round. `tok_in` is the pending token that belongs at position
// pos_. Returns the number of tokens written to out[] (the pending token plus the
// accepted drafts); *next_tok is the target's own sample for the following position,
// which the next round feeds back in.
//
// Following the baseline's draft-mtp: the drafts are greedy (the MTP argmax) and the
// target decides every row with its OWN sampler (temperature/top-k/top-p/repeat
// penalty). A draft is accepted only while it equals what the target sampled - which
// is why this now works at any temperature, not only at temp 0.
int Engine::spec_round(int32_t tok_in, float temp, int top_k, float top_p, uint64_t& rng,
                       int n_draft, int32_t* out, int32_t* next_tok) {
    if (!has_mtp_) return 0;
    const int E = cfg.n_embd;
    n_draft = std::max(1, std::min(n_draft, spec_n_draft_));
    const int vm = n_draft + 1;
    const int32_t eos = tok.eos_id;

    int32_t d[kMaxDraft] = {0};
    const double t_round0 = now_ms();
    mtp_draft(tok_in, n_draft, d); // MTP ingests tok at pos_, predicts pos_+1..pos_+n
    if (getenv("AU_MTP_TIME"))
        logi("[mtp-time] draft x%d %.2f ms", n_draft, now_ms() - t_round0);

    // No snapshot: the verify graph writes a per-row state history (ssm_scan /
    // ssm_conv), and slot 0 of the state buffer is the entry state of this round.
    // A rejection therefore only restores slot 0 from history[accepted+1].

    // One batched trunk pass over [pending, draft0..draftN-1]. The head graph turns
    // all vm rows into logits with a single read of lm_head - on a memory-bound GPU
    // that is the whole point of speculating.
    const uint32_t p0 = pos_;
    const double tf0 = now_ms();
    for (int i = 0; i < vm; i++) embed_row(i == 0 ? tok_in : d[i - 1], i);
    vk.flush(act_);
    if (getenv("AU_MTP_TIME"))
        logi("[mtp-time] embed+flush %.2f ms", now_ms() - tf0);
    uint32_t* dyn = (uint32_t*)dyn_.ptr;
    dyn[0] = p0;
    dyn[1] = p0 + (uint32_t)vm;
    dyn[2] = 0;
    dyn[3] = (uint32_t)(vm - 1);
    dyn[4] = (uint32_t)vm;
    dyn[9] = p0;
    vk.flush(dyn_);
    const double tv0 = now_ms();
    vk.submit(cmd_verify_);
    {
        // separate submissions: make the verify writes visible to the head pass
        VkCommandBuffer bar = vk.begin(true);
        vk.barrier(bar);
        vk.end(bar);
        vk.submit(bar);
        vk.wait();
        vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &bar);
    }
    const double tv1 = now_ms();
    vk.submit(cmd_head2_);
    vk.wait();
    if (getenv("AU_MTP_TIME"))
        logi("[mtp-time] verify %.2f ms + head %.2f ms (vm=%d)", tv1 - tv0, now_ms() - tv1, vm);
    if (getenv("AU_PROF_V")) {
        static bool done = false;
        if (!done) { done = true; dump_profile(cmd_verify_); }
    }
    vk.invalidate(act_);

    const double t_inv1 = now_ms();
    if (getenv("AU_MTP_TIME"))
        logi("[mtp-time] post-verify block %.2f ms", t_inv1 - tv0);
    const double t_acc0 = t_inv1;
    // Accept: row i holds the target's distribution for position p0+i+1, which is
    // exactly what draft i claims to be.
    float* lg = (float*)act_.ptr + act_off_.SPEC_LOGITS;
    int n_emit = 0;
    int accepted = 0;
    int32_t bonus = eos;
    out[n_emit++] = tok_in;
    push_recent(tok_in);
    for (int i = 0; i < n_draft; i++) {
        float* row = lg + (size_t)i * (size_t)cfg.n_vocab;
        apply_penalties(row, n_vocab_, recent_, repeat_penalty_);
        const int32_t t = sample_row(row, temp, top_k, top_p, rng);
        if (t != d[i]) { bonus = t; break; }
        out[n_emit++] = d[i];
        push_recent(d[i]);
        accepted++;
        if (d[i] == eos) { bonus = d[i]; break; }
    }
    if (accepted == n_draft) {
        // every draft matched: the last row still yields a free bonus token
        float* row = lg + (size_t)n_draft * (size_t)cfg.n_vocab;
        apply_penalties(row, n_vocab_, recent_, repeat_penalty_);
        bonus = sample_row(row, temp, top_k, top_p, rng);
    }
    stats.spec_rounds++;
    stats.spec_drafts += n_draft;
    stats.spec_accepted += accepted;
    if (getenv("AU_MTP_TIME"))
        logi("[mtp-time] accept %.2f ms (%d rows scanned)", now_ms() - t_acc0, n_draft);
    if (getenv("AU_MTP_STATS") && stats.spec_rounds % 50 == 0)
        logi("[mtp] round %d: accepted %d/%d drafts, %.2f tokens per pass", stats.spec_rounds,
             stats.spec_accepted, stats.spec_drafts,
             1.0 + (double)stats.spec_accepted / std::max(1, stats.spec_rounds));

    // Roll the rejected rows back from the per-row history. history[k] is the
    // state after k verified rows, so the accepted prefix is history[accepted+1]
    // and no replay is needed: the trunk state lands exactly where the accepted
    // tokens left it, while the stale KV/MTP rows past pos_ are overwritten by
    // the next round.
    if (accepted < n_draft) {
        const double tr0 = now_ms();
        VkCommandBuffer cb = vk.begin(true);
        if (ssm_hist_stride_) {
            VkBufferCopy r{};
            r.srcOffset = (uint64_t)(accepted + 1) * (uint64_t)ssm_hist_stride_ * 4ull;
            r.size = (uint64_t)ssm_hist_stride_ * 4ull;
            vkCmdCopyBuffer(cb, ssm_state_.buf, ssm_state_.buf, 1, &r);
        }
        if (conv_hist_stride_) {
            VkBufferCopy r{};
            r.srcOffset = (uint64_t)(accepted + 1) * (uint64_t)conv_hist_stride_ * 4ull;
            r.size = (uint64_t)conv_hist_stride_ * 4ull;
            vkCmdCopyBuffer(cb, ssm_conv_.buf, ssm_conv_.buf, 1, &r);
        }
        vk.end(cb);
        vk.submit(cb);
        vk.wait();
        vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cb);
        vk.invalidate(ssm_state_);
        if (ssm_conv_.buf) vk.invalidate(ssm_conv_);
        if (getenv("AU_MTP_TIME"))
            logi("[mtp-time] rollback %.2f ms (history[%d])", now_ms() - tr0, accepted + 1);
    }
    pos_ = p0 + (uint32_t)accepted + 1;
    // MTP pairs written past the accepted prefix are stale but harmless: they sit at
    // positions >= pos_ and the next round overwrites them. Its pending h must be the
    // trunk's hidden state of the last accepted token (row `accepted`).
    const float* hsrc;
    if (mtp_h_raw_) {
        hsrc = (const float*)act_.ptr + act_off_.X + (size_t)accepted * (size_t)E;
    } else { // A/B mode: h as output-normalized (what the head graph left in XB)
        hsrc = (const float*)act_.ptr + act_off_.XB + (size_t)accepted * (size_t)E;
        if (accepted < n_draft) hsrc = nullptr; // replay pass had no head
    }
    if (hsrc) {
        const double tf1 = now_ms();
        memcpy((float*)act_.ptr + act_off_.MTP_H, hsrc, (size_t)E * 4);
        vk.flush(act_);
        if (getenv("AU_MTP_TIME"))
            logi("[mtp-time] h-flush %.2f ms", now_ms() - tf1);
    } else {
        VkCommandBuffer cb = vk.begin(true);
        PC pc{};
        pc.u[0] = act_off_.X + (uint32_t)accepted * (uint32_t)E;
        pc.u[1] = act_off_.MTP_H;
        pc.u[2] = out_norm_;
        pc.u[3] = (uint32_t)E;
        pc.u[4] = 1;
        memcpy(&pc.u[5], &cfg.rms_eps, 4);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_rms_);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0, nullptr);
        vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, pc.u);
        vkCmdDispatch(cb, 1, 1, 1);
        vk.end(cb);
        vk.submit(cb);
        vk.wait();
        vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cb);
        vk.invalidate(act_);
    }
    *next_tok = bonus;
    if (getenv("AU_MTP_TIME"))
        logi("[mtp-time] round %.2f ms, emitted %d (accepted %d/%d)", now_ms() - t_round0,
             n_emit, accepted, n_draft);
    return n_emit;
}

} // namespace aul
