// MTP (nextn) drafter + speculative verify.
#include "model.h"
#include "model/internal.h"
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <vector>

namespace aul {
// ---- MTP (nextn) draft step ------------------------------------------------
// Two graphs over the same layer: with_head = the drafter (needs logits + argmax),
// body-only = priming the draft's KV from the trunk's accepted tokens.
void Engine::build_mtp_graph(bool with_head) {
    if (!has_mtp_) return;
    if (caps_.qwen4) { build_qwen4_mtp_graph(with_head); return; }
    const int E = cfg.n_embd, F = cfg.n_ff, HD = cfg.head_dim;
    const int q_rows = cfg.n_heads * HD, k_rows = cfg.n_kv_heads * HD;
    const int qkv_rows = 2 * q_rows + 2 * k_rows;
    const Layer& L = mtp_;

    VkCommandBuffer cb = vk.begin(false);
    auto dispatch = [&](VkPipeline pl, uint32_t gx, const PC& pc, uint32_t gy = 1u) {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0, nullptr);
        vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t)sizeof(PC), pc.u);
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
            // Q6_K and fmt 14 (compact IQ2_XXS) keep block scales/d in ws_.
            if (fmt == 4 || fmt == 14) pc.u[5] = (uint32_t)(so / 2);
            dispatch(gemv_pipe((uint8_t)fmt), fmt == 14 ? (rows + 15) / 16 : (rows + 3) / 4, pc);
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

// qwen4exp MTP: 4 HC residual streams, eh_proj per stream, layer-40 HC mixers +
// attention + MoE, then the nextn HC head mixer. Draft-only correctness does not
// affect output (the trunk verifies), so this graph may use simpler kernels.
void Engine::build_qwen4_mtp_graph(bool with_head) {
    const int E = cfg.n_embd, HD = cfg.head_dim;
    const int hc = cfg.hc_count, C = hc * E, rank = cfg.hc_low_rank;
    const int q_rows = cfg.n_heads * HD, k_rows = cfg.n_kv_heads * HD;
    const int qkv_rows = 2 * q_rows + 2 * k_rows;
    const Layer& L = mtp_;

    VkCommandBuffer cb = vk.begin(false);
    auto dispatch = [&](VkPipeline pl, uint32_t gx, const PC& pc, uint32_t gy = 1u) {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0, nullptr);
        vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t)sizeof(PC), pc.u);
        vkCmdDispatch(cb, gx, gy, 1);
        if (!nobarrier_) vk.barrier(cb);
    };
    auto rms = [&](uint32_t in, uint32_t out, uint32_t w, uint32_t n, uint32_t rows,
                   uint32_t stride) {
        PC pc{};
        pc.u[0] = in; pc.u[1] = out; pc.u[2] = w; pc.u[3] = n; pc.u[4] = rows;
        memcpy(&pc.u[5], &cfg.rms_eps, 4); pc.u[6] = stride;
        dispatch(p_rms_, rows, pc);
    };
    auto quant = [&](uint32_t src, uint32_t n) {
        PC pc{};
        pc.u[0] = src; pc.u[3] = n;
        dispatch(p_quant_, (n + 63) / 64, pc);
    };
    auto gv = [&](uint64_t q, uint64_t so, uint32_t rows, uint32_t cols, uint32_t out,
                  int fmt, bool acc) {
        PC pc{};
        pc.u[0] = (uint32_t)(q / 16);
        if (fmt) {
            pc.u[1] = out; pc.u[2] = cols; pc.u[3] = rows; pc.u[4] = acc ? 1u : 0u;
            if (fmt == 4 || fmt == 14) pc.u[5] = (uint32_t)(so / 2);
            dispatch(gemv_pipe((uint8_t)fmt), fmt == 14 ? (rows + 15) / 16 : (rows + 3) / 4, pc);
        } else {
            pc.u[1] = (uint32_t)(so / 2); pc.u[2] = 0; pc.u[3] = 0;
            pc.u[4] = cols; pc.u[5] = out; pc.u[6] = rows; pc.u[7] = acc ? 1u : 0u;
            dispatch(gemv_pipe(0), (rows + 3) / 4, pc);
        }
    };
    auto copyf = [&](uint32_t src, uint32_t dst, uint32_t n) {
        PC pc{};
        pc.u[0] = src; pc.u[1] = dst; pc.u[2] = n;
        dispatch(p_copyf_, (n + 255) / 256, pc);
    };
    auto hc_mix = [&](uint64_t up_q, uint64_t up_s, uint64_t dn_q, uint64_t dn_s,
                      uint8_t fup, uint8_t fdn, uint32_t norm, uint32_t inj) {
        {
            PC pc{};
            pc.u[0] = act_off_.HC; pc.u[1] = act_off_.HC_XN; pc.u[2] = norm;
            pc.u[3] = (uint32_t)E; pc.u[4] = 1u;
            memcpy(&pc.u[5], &cfg.rms_eps, 4); pc.u[6] = (uint32_t)C; pc.u[7] = 1u;
            dispatch(p_rms_, 1u, pc, (uint32_t)hc);
        }
        gv(dn_q, dn_s, (uint32_t)(rank + hc), (uint32_t)C, act_off_.HC_LOW, fdn, false);
        PC a{};
        a.u[0] = act_off_.HC_LOW; a.u[1] = inj; a.u[2] = (uint32_t)rank; a.u[3] = (uint32_t)hc;
        a.u[4] = 1; const float inv = 1.0f / (float)hc;
        memcpy(&a.u[5], &inv, 4); a.u[6] = act_off_.HC_LOWC; a.u[7] = 1u;
        dispatch(p_hc_act_, 1, a);
        gv(up_q, up_s, (uint32_t)C, (uint32_t)rank, act_off_.HC_GATE, fup, false);
        PC m{};
        m.u[0] = act_off_.HC_XN; m.u[1] = act_off_.HC_GATE; m.u[2] = act_off_.XB;
        m.u[3] = (uint32_t)E; m.u[4] = (uint32_t)hc; m.u[5] = 1; m.u[6] = 1u;
        dispatch(p_hc_mix_, ((uint32_t)E + 255u) / 256u, m);
    };
    auto hc_combine = [&](uint32_t inj, uint32_t block) {
        PC pc{};
        pc.u[0] = act_off_.HC; pc.u[1] = block; pc.u[2] = inj;
        pc.u[3] = (uint32_t)E; pc.u[4] = (uint32_t)hc; pc.u[5] = 1;
        dispatch(p_hc_combine_, ((uint32_t)E + 255u) / 256u, pc);
    };
    auto moe_gemv_b = [&](uint64_t q, uint64_t so, uint32_t rows, uint32_t cols, uint32_t out,
                          uint8_t fmt, uint32_t stride, uint32_t flags, const char* label) {
        PC pc{};
        pc.u[0] = (uint32_t)(q / 16);
        pc.u[1] = (uint32_t)((fmt == 20 || fmt == 22) ? so / 4 : so / 2);
        pc.u[2] = cols; pc.u[3] = out; pc.u[4] = rows;
        const bool wide = cols == 512u && (fmt == 8 || fmt == 9 || fmt == 11 || fmt == 12 ||
                                           fmt == 22) && rows >= 16u &&
                          getenv("AULTRAI_NO_MOE_DOWN_WIDE") == nullptr;
        pc.u[5] = flags | (wide ? 16u : 0u);
        pc.u[6] = (uint32_t)cfg.n_expert_used;
        pc.u[7] = stride;
        VkPipeline pl = (fmt == 1)    ? p_gemv_q4k_moe_b_
                        : (fmt == 4)  ? p_gemv_q6k_moe_b_
                        : (fmt == 2)  ? p_gemv_q5k_moe_b_
                        : (fmt == 13) ? p_gemv_q3k_moe_b_
                        : (fmt == 10) ? p_gemv_q2k_moe_b_
                        : (fmt == 20) ? p_gemv_iq3xxs_c_moe_b_
                        : (fmt == 22) ? p_gemv_iq3s_c_moe_b_
                        : (fmt == 7)  ? p_gemv_iq2xxs_moe_b_
                        : (fmt == 8)  ? p_gemv_iq2xs_moe_b_
                        : (fmt == 9)  ? p_gemv_iq2s_moe_b_
                        : (fmt == 11) ? p_gemv_iq1s_moe_b_
                        : (fmt == 12) ? p_gemv_iq1m_moe_b_
                        : (fmt == 5)  ? p_gemv_iq4xs_moe_b_
                                      : p_gemv_q8_moe_b_;
        dispatch(pl, 1, pc, wide ? (rows + 15u) / 16u : (rows + 3u) / 4u);
    };

    // h input (4 HC streams) is in MTP_H; token embedding in MTP_EMB.
    // MTP_IN layout: [0,E)=e_norm, [E,5E)=h_norm, [5E,7E)=per-stream [e;h_s].
    rms(act_off_.MTP_EMB, act_off_.MTP_IN, L.mtp_enorm, (uint32_t)E, 1, 0u);
    rms(act_off_.MTP_H, act_off_.MTP_IN + (uint32_t)E, L.mtp_hnorm, (uint32_t)C, 1, 0u);
    for (int s = 0; s < hc; s++) {
        copyf(act_off_.MTP_IN, act_off_.MTP_IN + 5u * (uint32_t)E, (uint32_t)E);
        copyf(act_off_.MTP_IN + (uint32_t)E + (uint32_t)s * (uint32_t)E,
              act_off_.MTP_IN + 6u * (uint32_t)E, (uint32_t)E);
        quant(act_off_.MTP_IN + 5u * (uint32_t)E, 2u * (uint32_t)E);
        gv(L.eh_q, L.eh_s, (uint32_t)E, 2u * (uint32_t)E,
           act_off_.MTP_X + (uint32_t)s * (uint32_t)E, L.fmt_eh, false);
    }
    copyf(act_off_.MTP_X, act_off_.HC, (uint32_t)C);

    // layer 40: HC attn mix -> gated attention -> HC combine -> HC ffn mix -> MoE
    hc_mix(L.hca_up_q, L.hca_up_s, L.hca_dn_q, L.hca_dn_s, L.fmt_hca_up, L.fmt_hca_dn,
           L.hca_norm, act_off_.HC_INJA);
    gv(L.qkv_q, L.qkv_s, (uint32_t)(2 * q_rows), (uint32_t)E, act_off_.QKV, L.fmt_qkv, false);
    gv(L.k_q, L.k_s, (uint32_t)k_rows, (uint32_t)E, act_off_.QKV + (uint32_t)(2 * q_rows),
       L.fmt_k, false);
    gv(L.v_q, L.v_s, (uint32_t)k_rows, (uint32_t)E,
       act_off_.QKV + (uint32_t)(2 * q_rows + k_rows), L.fmt_v, false);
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
    rms(qsrc, qsrc, L.q_norm, (uint32_t)HD, (uint32_t)cfg.n_heads, (uint32_t)HD);
    rms(ksrc, ksrc, L.k_norm, (uint32_t)HD, (uint32_t)cfg.n_kv_heads, (uint32_t)HD);
    {
        PC pc{};
        pc.u[0] = qsrc; pc.u[1] = ksrc; pc.u[2] = (uint32_t)cfg.n_heads;
        pc.u[3] = (uint32_t)cfg.n_kv_heads; pc.u[4] = (uint32_t)HD;
        pc.u[5] = invfreq_off_; pc.u[6] = (uint32_t)q_rows; pc.u[7] = (uint32_t)cfg.n_rot;
        dispatch(p_rope_b_, (uint32_t)(cfg.n_heads + cfg.n_kv_heads), pc);
    }
    {
        PC k{};
        k.u[0] = ksrc; k.u[1] = vsrc; k.u[2] = (uint32_t)L.kv_slot;
        k.u[3] = (uint32_t)cfg.n_kv_heads; k.u[4] = (uint32_t)HD; k.u[5] = (uint32_t)cfg.ctx;
        k.u[6] = (uint32_t)qkv_rows;
        dispatch(p_kvstore_b_, ((uint32_t)(cfg.n_kv_heads * HD) + 255) / 256, k);
        PC a{};
        a.u[0] = qsrc; a.u[1] = act_off_.ATTN; a.u[2] = (uint32_t)L.kv_slot;
        a.u[3] = (uint32_t)cfg.n_heads; a.u[4] = (uint32_t)cfg.n_kv_heads;
        a.u[5] = (uint32_t)HD; a.u[6] = (uint32_t)cfg.ctx; a.u[7] = (uint32_t)q_rows;
        a.u[8] = L.attn_sinks;
        a.u[9] = attn_window(L.sliding, cfg.sliding_window);
        const int gqa = cfg.n_heads / std::max(1, cfg.n_kv_heads);
        const bool split_mtp = kPrefillMax >= 50 && !caps_.rel_bias &&
                               p_attn_combine_ != VK_NULL_HANDLE &&
                               gqa >= 1 && gqa <= 16 && (HD == 128 || HD == 256);
        if (split_mtp) {
            dispatch(p_attn_pre_, (uint32_t)cfg.n_kv_heads, a, 48u);
            dispatch(p_attn_combine_, (uint32_t)cfg.n_heads, a);
        } else {
            dispatch(p_attn_, (uint32_t)cfg.n_heads, a);
        }
    }
    {
        PC g{};
        g.u[0] = act_off_.ATTN; g.u[1] = act_off_.GATE; g.u[2] = (uint32_t)q_rows;
        dispatch(p_attn_gate_, ((uint32_t)q_rows + 255) / 256, g);
    }
    quant(act_off_.ATTN, (uint32_t)q_rows);
    gv(L.wo_q, L.wo_s, (uint32_t)E, (uint32_t)q_rows, act_off_.RES, L.fmt_wo, false);
    hc_combine(act_off_.HC_INJA, act_off_.RES);

    { // zero X, FFN HC mix, MoE block
        PC z{}; z.u[0] = act_off_.X; z.u[1] = (uint32_t)E;
        dispatch(p_zero_, ((uint32_t)E + 255) / 256, z);
    }
    hc_mix(L.hcf_up_q, L.hcf_up_s, L.hcf_dn_q, L.hcf_dn_s, L.fmt_hcf_up, L.fmt_hcf_dn,
           L.hcf_norm, act_off_.HC_INJF);
    if (L.is_moe && cfg.n_expert) {
        const uint32_t nfe = (uint32_t)cfg.n_ff_exp;
        const uint32_t nact = (uint32_t)cfg.n_expert_used * nfe;
        gv(L.rt_q, L.rt_s, (uint32_t)cfg.n_expert, (uint32_t)E, act_off_.MOE_LOG, L.fmt_rt,
           false);
        {
            PC rt{};
            rt.u[0] = act_off_.MOE_LOG; rt.u[1] = (uint32_t)cfg.n_expert;
            rt.u[2] = (uint32_t)cfg.n_expert_used; rt.u[3] = (uint32_t)cfg.n_expert;
            rt.u[4] = (caps_.sigmoid_route ? 1u : 0u) | (L.exp_b ? 2u : 0u);
            rt.u[5] = L.exp_b; const float rs = cfg.expert_weights_scale; memcpy(&rt.u[6], &rs, 4);
            dispatch(p_moe_route_b_, 1, rt);
        }
        moe_gemv_b(L.ge_q, L.ge_s, nfe, (uint32_t)E, act_off_.MOE_GU, L.fmt_ge,
                   L.ge_stride, 4u, "mtp moe gate");
        moe_gemv_b(L.ue_q, L.ue_s, nfe, (uint32_t)E, act_off_.MOE_UP, L.fmt_ue,
                   L.ue_stride, 4u, "mtp moe up");
        {
            PC sw{};
            sw.u[0] = act_off_.MOE_GU; sw.u[1] = act_off_.MOE_UP; sw.u[2] = nact;
            sw.u[3] = nact; sw.u[4] = nact;
            dispatch(p_swiglu_, (nact + 255) / 256, sw);
        }
        quant(act_off_.MOE_GU, nact);
        moe_gemv_b(L.de_q, L.de_s, (uint32_t)E, nfe, act_off_.X, L.fmt_de,
                   L.de_stride, 11u, "mtp moe down");
        if (cfg.n_expert_shared) {
            const uint32_t nfs = (uint32_t)cfg.n_ff_shexp;
            quant(act_off_.XB, (uint32_t)E);
            gv(L.shg_q, L.shg_s, 1, (uint32_t)E, act_off_.MOE_SH, L.fmt_shg, false);
            gv(L.she_q, L.she_s, nfs, (uint32_t)E, act_off_.MOE_SHG, L.fmt_she, false);
            gv(L.shu_q, L.shu_s, nfs, (uint32_t)E, act_off_.MOE_SHU, L.fmt_shu, false);
            {
                PC sw{};
                sw.u[0] = act_off_.MOE_SHG; sw.u[1] = act_off_.MOE_SHU; sw.u[2] = nfs;
                sw.u[3] = nfs; sw.u[4] = nfs;
                dispatch(p_swiglu_, (nfs + 255) / 256, sw);
            }
            quant(act_off_.MOE_SHG, nfs);
            gv(L.shd_q, L.shd_s, (uint32_t)E, nfs, act_off_.MOE_SHD, L.fmt_shd, false);
            {
                PC sh{};
                sh.u[0] = act_off_.X; sh.u[1] = act_off_.MOE_SHD; sh.u[2] = act_off_.MOE_SH;
                sh.u[3] = (uint32_t)E; sh.u[4] = (uint32_t)E; sh.u[5] = (uint32_t)E;
                sh.u[6] = 1;
                dispatch(p_shexp_b_, ((uint32_t)E + 255) / 256, sh);
            }
        }
    } else {
        // dense MTP FFN (not used by qwen4 35B, kept for completeness)
        gv(L.gu_q, L.gu_s, (uint32_t)cfg.n_ff, (uint32_t)E, act_off_.GU, L.fmt_gu, false);
        gv(L.gu2_q, L.gu2_s, (uint32_t)cfg.n_ff, (uint32_t)E, act_off_.UP, L.fmt_gu2, false);
        PC sw{};
        sw.u[0] = act_off_.GU; sw.u[1] = act_off_.UP; sw.u[2] = (uint32_t)cfg.n_ff;
        sw.u[3] = (uint32_t)cfg.n_ff; sw.u[4] = (uint32_t)cfg.n_ff;
        dispatch(p_swiglu_, ((uint32_t)cfg.n_ff + 255) / 256, sw);
        quant(act_off_.GU, (uint32_t)cfg.n_ff);
        gv(L.wd_q, L.wd_s, (uint32_t)E, (uint32_t)cfg.n_ff, act_off_.X, L.fmt_wd, true);
    }
    hc_combine(act_off_.HC_INJF, act_off_.X);

    if (with_head) {
        // HC head mixer: per-stream norm -> down(rank) -> silu -> up(C) -> mean mix.
        {
            PC pc{};
            pc.u[0] = act_off_.HC; pc.u[1] = act_off_.HC_XN; pc.u[2] = ohc_norm_;
            pc.u[3] = (uint32_t)E; pc.u[4] = 1u;
            memcpy(&pc.u[5], &cfg.rms_eps, 4); pc.u[6] = (uint32_t)C; pc.u[7] = 1u;
            dispatch(p_rms_, 1u, pc, (uint32_t)hc);
        }
        gv(ohc_dn_q_, ohc_dn_s_, (uint32_t)rank, (uint32_t)C, act_off_.HC_LOW, fmt_ohc_dn_,
           false);
        {
            PC a{};
            a.u[0] = act_off_.HC_LOW; a.u[1] = 0; a.u[2] = (uint32_t)rank; a.u[3] = 0;
            a.u[4] = 1; const float inv = 1.0f / (float)hc;
            memcpy(&a.u[5], &inv, 4); a.u[6] = act_off_.HC_LOWC; a.u[7] = 1u;
            dispatch(p_hc_act_, 1, a);
        }
        gv(ohc_up_q_, ohc_up_s_, (uint32_t)C, (uint32_t)rank, act_off_.HC_GATE, fmt_ohc_up_,
           false);
        {
            PC m{};
            m.u[0] = act_off_.HC_XN; m.u[1] = act_off_.HC_GATE; m.u[2] = act_off_.XB;
            m.u[3] = (uint32_t)E; m.u[4] = (uint32_t)hc; m.u[5] = 1; m.u[6] = 1u;
            dispatch(p_hc_mix_, ((uint32_t)E + 255u) / 256u, m);
        }
        if (head_fmt_ == 4) {
            PC g{};
            g.u[0] = (uint32_t)(head_q_ / 16); g.u[1] = act_off_.MTP_LOGITS;
            g.u[2] = (uint32_t)E; g.u[3] = (uint32_t)cfg.n_vocab;
            g.u[4] = 0; g.u[5] = (uint32_t)(head_s_ / 2); g.u[6] = 1u;
            dispatch(gemv_pipe(4), ((uint32_t)cfg.n_vocab + 7u) / 8u, g);
        } else {
            gv(head_q_, head_s_, (uint32_t)cfg.n_vocab, (uint32_t)E, act_off_.MTP_LOGITS,
               head_fmt_, false);
        }
        PC am{};
        am.u[0] = act_off_.MTP_LOGITS; am.u[1] = (uint32_t)cfg.n_vocab; am.u[2] = 11;
        dispatch(p_argmax_, 1, am);
    }
    copyf(act_off_.HC, act_off_.MTP_X, (uint32_t)C);
    vk.end(cb);
    if (with_head) cmd_mtp_ = cb; else cmd_mtp_body_ = cb;
    logi("[mtp] qwen4 HC draft %s graph built (hc=%d rank=%d)", with_head ? "head" : "body",
         hc, rank);
}

// Runs the MTP block over the tokens the trunk just processed (so the MTP keeps
// its own KV history and the pending post-norm h for the next draft).
void Engine::build_mtp_prime_graph() {
    if (!has_mtp_ || !caps_.qwen4 || p_mtp_prep_ == VK_NULL_HANDLE) return;
    // One batched pass per prompt chunk primes the MTP block's KV cache; see the
    // mrows==-3 branch in build_prefill_graph for what it does and skips.
    build_prefill_graph(false, -3, &cmd_mtp_prime_);
    build_prefill_graph(false, -4, &cmd_mtp_prime_small_);
    logi("[mtp] batched prompt KV prime built (%d rows + %d-row short variant, kv slot %d)",
         prefill_chunk_, 32, mtp_.kv_slot);
}

void Engine::mtp_ingest(const std::vector<int32_t>& toks, uint32_t pos0, int h_row) {
    if (!has_mtp_ || toks.empty()) return;
    const int E = cfg.n_embd;
    const int m = (int)toks.size();
    if (caps_.qwen4) {
        // Trunk h is the 4-stream HC residual, one row per token of this chunk.
        const int C = cfg.hc_count * E;
        vk.invalidate(act_);
        for (int k = 0; k < m; k++)
            memcpy((float*)act_.ptr + act_off_.MTP_HB + (size_t)k * C,
                   (float*)act_.ptr + act_off_.HC + (size_t)(h_row + k) * C,
                   (size_t)C * 4);
        vk.flush(act_);
        uint32_t* dyn = (uint32_t*)dyn_.ptr;
        for (int k = 0; k < m; k++) {
            memcpy((float*)act_.ptr + act_off_.MTP_H,
                   (float*)act_.ptr + act_off_.MTP_HB + (size_t)k * C, (size_t)C * 4);
            embed_to(toks[(size_t)k], act_off_.MTP_EMB);
            vk.flush(act_);
            dyn[0] = pos0 + (uint32_t)k;
            dyn[1] = pos0 + (uint32_t)k + 1;
            dyn[9] = pos0 + (uint32_t)k;
            dyn[4] = 1;
            dyn[6] = 0; // MTP draft: legacy 48-split attention
            vk.flush(dyn_);
            vk.submit(getenv("AU_MTP_PROBE") ? cmd_mtp_ : cmd_mtp_body_);
            vk.wait();
            vk.invalidate(act_);
            if (getenv("AU_MTP_PROBE") && k + 1 < m)
                logi("[mtp-probe] pos %u: mtp %d | next %d", pos0 + (uint32_t)k,
                     (int)((uint32_t*)dyn_.ptr)[11], toks[(size_t)k + 1]);
        }
        memcpy((float*)act_.ptr + act_off_.MTP_H,
               (float*)act_.ptr + act_off_.MTP_HB + (size_t)(m - 1) * C, (size_t)C * 4);
        // Only this row is host-written after the loop; the arena is hundreds of MB.
        vk.flush_range(act_, (uint64_t)act_off_.MTP_H * 4, (size_t)C * 4);
        return;
    }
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
        vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t)sizeof(PC), pc.u);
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
        dyn[6] = 0; // MTP draft: legacy 48-split attention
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
        dyn[6] = 0; // MTP draft: legacy 48-split attention
        vk.flush(dyn_);
        vk.submit(cmd_mtp_);
        vk.wait();
        vk.invalidate(act_);
        vk.invalidate(dyn_);
        int32_t t = (int32_t)((uint32_t*)dyn_.ptr)[11];
        out[k] = t;
        tok_emb = t;
        // the reference chains the *draft's own* hidden state into the next step: at step k+1
        // the MTP block sees (emb(drafted token), h of the previous MTP output). Without
        // this every step re-uses the trunk h and the draft degrades to the 1-token case.
        if (k + 1 < n_drafts) {
            const size_t hbytes = (size_t)(caps_.qwen4 ? cfg.hc_count * cfg.n_embd : E) * 4;
            memcpy((float*)act_.ptr + act_off_.MTP_H, (float*)act_.ptr + act_off_.MTP_X,
                   hbytes);
            // Make the new h visible to the device before the next draft step
            // without flushing the whole activation arena.
            vk.flush_range(act_, (uint64_t)act_off_.MTP_H * 4, hbytes);
        }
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
    // The head pass reads what the verify pass wrote. Record the memory
    // dependency inside this command buffer so it is self-contained and valid
    // when submitted right after cmd_verify_ in the same queue submit.
    if (!nobarrier_) vk.barrier(cb);
    auto dispatch = [&](VkPipeline pl, uint32_t gx, const PC& pc, uint32_t gy = 1u) {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0, nullptr);
        vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t)sizeof(PC), pc.u);
        vkCmdDispatch(cb, gx, gy, 1);
        if (!nobarrier_) vk.barrier(cb);
    };
    if (caps_.qwen4) {
        // qwen4 has no output_norm: the final HC mixer is the norm. Run it over
        // every verify row so each row gets its own logits.
        const int hc = cfg.hc_count, C = hc * E;
        for (int s = 0; s < hc; s++) {
            PC pc{};
            pc.u[0] = act_off_.HC + (uint32_t)s * (uint32_t)E;
            pc.u[1] = act_off_.HC_XN + (uint32_t)s * (uint32_t)E;
            pc.u[2] = ohc_norm_ + (uint32_t)s * (uint32_t)E;
            pc.u[3] = (uint32_t)E; pc.u[4] = VM;
            memcpy(&pc.u[5], &cfg.rms_eps, 4); pc.u[6] = (uint32_t)C;
            dispatch(p_rms_, VM, pc);
        }
        { // quantize the HC head input
            PC pc{};
            pc.u[0] = act_off_.HC_XN; pc.u[3] = VM * (uint32_t)C;
            dispatch(p_quant_, (VM * (uint32_t)C + 63u) / 64u, pc);
        }
        { // head down (Q8_0): {wq, ws, out, aq, asc, cols, rows, ostride}
            PC pc{};
            pc.u[0] = (uint32_t)(ohc_dn_q_ / 16);
            pc.u[1] = (uint32_t)(ohc_dn_s_ / 2);
            pc.u[2] = act_off_.HC_LOW; pc.u[3] = 0; pc.u[4] = 0;
            pc.u[5] = (uint32_t)C; pc.u[6] = (uint32_t)cfg.hc_low_rank;
            pc.u[7] = (uint32_t)cfg.hc_low_rank;
            dispatch(p_gemm_, ((uint32_t)cfg.hc_low_rank + 7) / 8, pc);
        }
        { // silu(low) (no inject rows on the head mixer)
            PC pc{};
            pc.u[0] = act_off_.HC_LOW; pc.u[1] = 0;
            pc.u[2] = (uint32_t)cfg.hc_low_rank; pc.u[3] = 0; pc.u[4] = VM;
            const float inv = 1.0f / (float)hc;
            memcpy(&pc.u[5], &inv, 4); pc.u[6] = act_off_.HC_LOWC;
            dispatch(p_hc_act_, VM, pc);
        }
        { // quantize the rank rows
            PC pc{};
            pc.u[0] = act_off_.HC_LOWC; pc.u[3] = VM * (uint32_t)cfg.hc_low_rank;
            dispatch(p_quant_, (VM * (uint32_t)cfg.hc_low_rank + 63u) / 64u, pc);
        }
        { // head up (Q8_0) -> hc*E gates
            PC pc{};
            pc.u[0] = (uint32_t)(ohc_up_q_ / 16);
            pc.u[1] = (uint32_t)(ohc_up_s_ / 2);
            pc.u[2] = act_off_.HC_GATE; pc.u[3] = 0; pc.u[4] = 0;
            pc.u[5] = (uint32_t)cfg.hc_low_rank; pc.u[6] = (uint32_t)C; pc.u[7] = (uint32_t)C;
            dispatch(p_gemm_, ((uint32_t)C + 7) / 8, pc);
        }
        { // mean mix over the streams -> XB [VM][E]
            PC pc{};
            pc.u[0] = act_off_.HC_XN; pc.u[1] = act_off_.HC_GATE; pc.u[2] = act_off_.XB;
            pc.u[3] = (uint32_t)E; pc.u[4] = (uint32_t)hc; pc.u[5] = VM;
            dispatch(p_hc_mix_, (VM * (uint32_t)E + 255u) / 256u, pc);
        }
    } else { // out_norm over the verify rows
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
            // fmt 14 (compact IQ2_XXS) keeps d in ws_ (f16 units).
            if (head_fmt_ == 14) pc.u[6] = (uint32_t)(head_s_ / 2);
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
// Following the reference draft-mtp: the drafts are greedy (the MTP argmax) and the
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

    // qwen4: the verify graph advances the PLE conv history for all vm rows,
    // including drafts that may be rejected. Snapshot it and replay only the
    // accepted prefix after the round.
    const bool ple_rb = caps_.qwen4 && cfg.ple_layer >= 0 && !getenv("AULTRAI_Q4_NO_PLE");
    const int ple_C = caps_.qwen4 ? cfg.hc_count * E : 0;
    const int ple_hist_len = (cfg.ple_conv - 1) * cfg.ple_ngram;
    const size_t ple_hist_n = (size_t)ple_hist_len * (size_t)ple_C;
    if (ple_rb) {
        vk.invalidate_range(act_, (uint64_t)act_off_.PLE_HIST * 4, ple_hist_n * 4);
        ple_hist_bak_.resize(ple_hist_n);
        memcpy(ple_hist_bak_.data(), (const float*)act_.ptr + act_off_.PLE_HIST,
               ple_hist_n * 4);
    }

    // No snapshot: the verify graph writes a per-row state history (ssm_scan /
    // ssm_conv), and slot 0 of the state buffer is the entry state of this round.
    // A rejection therefore only restores slot 0 from history[accepted+1].

    // One batched trunk pass over [pending, draft0..draftN-1]. The head graph turns
    // all vm rows into logits with a single read of lm_head - on a memory-bound GPU
    // that is the whole point of speculating.
    const uint32_t p0 = pos_;
    const double tf0 = now_ms();
    std::vector<int32_t> ple_save;
    const bool ple_on = caps_.qwen4 && cfg.ple_layer >= 0 && !getenv("AULTRAI_Q4_NO_PLE");
    if (ple_on) ple_save = ple_tok_;
    for (int i = 0; i < vm; i++) embed_row(i == 0 ? tok_in : d[i - 1], i);
    if (ple_on) {
        // The verify rows need their own PLE n-gram rows; without this the graph
        // reuses the last prefill rows and the target logits are wrong.
        for (int i = 0; i < vm; i++)
            ple_row(i == 0 ? tok_in : d[i - 1],
                    act_off_.PLE_EMB + (uint32_t)i * (uint32_t)E);
        ple_tok_ = ple_save;
    }
    vk.flush_range(act_, (uint64_t)act_off_.X * 4, (uint64_t)vm * (uint64_t)E * 4);
    if (ple_on)
        vk.flush_range(act_, (uint64_t)act_off_.PLE_EMB * 4,
                       (uint64_t)vm * (uint64_t)E * 4);
    if (getenv("AU_MTP_TIME"))
        logi("[mtp-time] embed+flush %.2f ms", now_ms() - tf0);
    uint32_t* dyn = (uint32_t*)dyn_.ptr;
    dyn[0] = p0;
    dyn[1] = p0 + (uint32_t)vm;
    dyn[2] = 0;
    dyn[3] = (uint32_t)(vm - 1);
    dyn[4] = (uint32_t)vm;
    dyn[9] = p0;
    dyn[6] = 0; // MTP verify (multi-row): legacy 48-split attention
    // The verify graph is a prefill graph: with a projector loaded its rope
    // kernels are the mRoPE ones, which read dyn[10]/dyn[11] as pos/mode.
    // dyn[11] otherwise still holds the draft argmax from mtp_draft().
    dyn[10] = p0;
    dyn[11] = 0;
    vk.flush(dyn_);
    const double tv0 = now_ms();
    static const bool single_submit = [] {
        const char* e = getenv("AULTRAI_MTP_SINGLE_SUBMIT");
        return e && e[0] == '1' && e[1] == 0;
    }();
    if (single_submit) {
        vk.submit2(cmd_verify_, cmd_head2_);
        vk.wait();
        if (getenv("AU_MTP_TIME"))
            logi("[mtp-time] verify+head %.2f ms (vm=%d, single submit)", now_ms() - tv0, vm);
    } else {
        vk.submit(cmd_verify_);
        vk.wait(); // the shared fence must be idle before the barrier CB is submitted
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
    }
    if (getenv("AU_PROF_V")) {
        static bool done = false;
        if (!done) { done = true; dump_profile(cmd_verify_); }
    }
    // Only the per-row logits are read on the host after the head pass; the
    // activation arena is hundreds of MB.
    vk.invalidate_range(act_, (uint64_t)act_off_.SPEC_LOGITS * 4,
                        (size_t)(n_draft + 1) * (size_t)cfg.n_vocab * 4);

    const double t_inv1 = now_ms();
    if (getenv("AU_MTP_TIME"))
        logi("[mtp-time] post-verify block %.2f ms", t_inv1 - tv0);
    if (getenv("AU_MTP_TOPK")) {
        const float* lgd = (const float*)act_.ptr + act_off_.SPEC_LOGITS;
        for (int i = 0; i <= n_draft; i++) {
            const float* row = lgd + (size_t)i * (size_t)cfg.n_vocab;
            int idx[8];
            for (int j = 0; j < 8; j++) idx[j] = 0;
            for (int j = 0; j < n_vocab_; j++) {
                for (int k = 0; k < 8; k++) {
                    if (row[j] > row[idx[k]]) {
                        for (int l = 7; l > k; l--) idx[l] = idx[l - 1];
                        idx[k] = j;
                        break;
                    }
                }
            }
            char line[512];
            int p = 0;
            for (int k = 0; k < 8; k++)
                p += snprintf(line + p, sizeof(line) - (size_t)p, " %d=%.3f", idx[k],
                              (double)(row[idx[k]] - row[idx[0]]));
            logi("[mtp-topk] row %d:%s", i, line);
        }
    }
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
        apply_penalties(row, n_vocab_, recent_, repeat_penalty_, penalty_counts_, presence_penalty_,
                        frequency_penalty_);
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
        apply_penalties(row, n_vocab_, recent_, repeat_penalty_, penalty_counts_, presence_penalty_,
                        frequency_penalty_);
        bonus = sample_row(row, temp, top_k, top_p, rng);
    }
    if (ple_on) {
        // Accepted prefix only: the pending token plus the drafts that verified.
        auto keep = [&](int32_t t) {
            if (t == cfg.ple_eos) {
                ple_tok_.clear();
            } else {
                ple_tok_.push_back(t);
                if ((int)ple_tok_.size() > cfg.ple_ngram - 1) ple_tok_.erase(ple_tok_.begin());
            }
        };
        keep(tok_in);
        for (int i = 0; i < accepted; i++) keep(d[i]);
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
    if (ple_rb) {
        const double tp0 = now_ms();
        memcpy((float*)act_.ptr + act_off_.PLE_HIST, ple_hist_bak_.data(), ple_hist_n * 4);
        vk.flush_range(act_, (uint64_t)act_off_.PLE_HIST * 4, ple_hist_n * 4);
        uint32_t* d = (uint32_t*)dyn_.ptr;
        d[4] = (uint32_t)(accepted + 1);
        vk.flush(dyn_);
        VkCommandBuffer cb = vk.begin(true);
        PC pc{};
        pc.u[0] = act_off_.PLE_GATED;
        pc.u[1] = act_off_.PLE_HIST;
        pc.u[2] = (uint32_t)ple_C;
        pc.u[3] = (uint32_t)(accepted + 1);
        pc.u[4] = (uint32_t)ple_hist_len;
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_ple_hist_);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0,
                                nullptr);
        vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t)sizeof(PC), pc.u);
        vkCmdDispatch(cb, ((uint32_t)ple_C + 255u) / 256u, 1, 1);
        vk.end(cb);
        vk.submit(cb);
        vk.wait();
        vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cb);
        if (getenv("AU_MTP_TIME"))
            logi("[mtp-time] ple rollback %.2f ms", now_ms() - tp0);
    }
    pos_ = p0 + (uint32_t)accepted + 1;
    // MTP pairs written past the accepted prefix are stale but harmless: they sit at
    // positions >= pos_ and the next round overwrites them. Its pending h must be the
    // trunk's hidden state of the last accepted token (row `accepted`).
    if (caps_.qwen4) {
        // Trunk h is the 4-stream HC residual of the last accepted row.
        const int C = cfg.hc_count * E;
        memcpy((float*)act_.ptr + act_off_.MTP_H,
               (const float*)act_.ptr + act_off_.HC + (size_t)accepted * (size_t)C,
               (size_t)C * 4);
        vk.flush_range(act_, (uint64_t)act_off_.MTP_H * 4, (size_t)C * 4);
    } else {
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
        vk.flush_range(act_, (uint64_t)act_off_.MTP_H * 4, (size_t)E * 4);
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
        vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t)sizeof(PC), pc.u);
        vkCmdDispatch(cb, 1, 1, 1);
        vk.end(cb);
        vk.submit(cb);
        vk.wait();
        vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cb);
        vk.invalidate(act_);
    }
    }
    *next_tok = bonus;
    if (getenv("AU_MTP_TIME"))
        logi("[mtp-time] round %.2f ms, emitted %d (accepted %d/%d)", now_ms() - t_round0,
             n_emit, accepted, n_draft);
    return n_emit;
}

} // namespace aul
