// DeepSeek-V4.1 per-layer Vulkan compute graph + dynamic SSD/RAM/GPU MoE streaming.
#include "model.h"
#include "model/internal.h"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace aul {

static inline uint32_t fbits(float v) {
    uint32_t u = 0;
    memcpy(&u, &v, 4);
    return u;
}

static void ds41_dispatch(VkCtx& vk, VkCommandBuffer cb, VkPipeline pipe,
                          const uint32_t* pc, uint32_t pc_bytes,
                          uint32_t gx, uint32_t gy = 1, uint32_t gz = 1) {
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0, nullptr);
    vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_bytes, pc);
    vkCmdDispatch(cb, gx, gy, gz);
    vk.barrier(cb);
}

void Engine::ds41_run_token(int32_t token, bool need_logits) {
    double t0 = now_ms();
    const uint32_t E    = (uint32_t)cfg.n_embd;      // 5120
    const uint32_t qlr  = (uint32_t)cfg.ds41.q_lora_rank; // 1280
    const uint32_t nh   = (uint32_t)cfg.n_heads;     // 64
    const uint32_t nexp = (uint32_t)cfg.n_expert;    // 192
    const uint32_t topk = (uint32_t)cfg.n_expert_used; // 6
    const uint32_t nff  = (uint32_t)cfg.n_ff_exp;    // 2048
    const uint32_t nsh  = (uint32_t)cfg.n_ff_shexp;  // 2048
    const uint32_t ctx  = (uint32_t)cfg.ctx;

    // 1) CPU embedding lookup -> act_[X]
    embed_row(token);
    vk.flush_range(act_, (uint64_t)act_off_.X * 4, (uint64_t)E * 4);

    // 2) Update dyn header for current pos
    uint32_t* dyn = (uint32_t*)dyn_.ptr;
    dyn[0] = pos_;
    dyn[1] = pos_ + 1u;
    dyn[2] = 0;
    dyn[3] = 0;
    dyn[4] = 1;
    dyn[9] = pos_;
    dyn[10] = rope_pos_;
    dyn[11] = 0;
    vk.flush_range(dyn_, 0, 64);

    // Activation scratch offsets (reusing existing ActOff arena)
    const uint32_t off_x      = act_off_.X;       // [E]
    const uint32_t off_xb     = act_off_.XB;      // [E]
    const uint32_t off_res    = act_off_.RES;     // [E]
    const uint32_t off_hc     = act_off_.HC;      // [4 * E]
    const uint32_t off_coeff  = act_off_.HC_LOW;  // [24]
    const uint32_t off_q      = act_off_.QKV;     // [64 * 576 = 36864]
    const uint32_t off_kv     = off_q + nh * 576u;// [576]
    const uint32_t off_qa     = off_kv + 576u;    // [1280]
    const uint32_t off_attn   = act_off_.ATTN;    // [64 * 512 = 32768]
    const uint32_t off_oa     = act_off_.GU;      // [8192]
    const uint32_t off_m_log  = act_off_.MOE_LOG; // [192]
    const uint32_t off_m_gu   = act_off_.MOE_GU;  // [topk * nff]
    const uint32_t off_m_up   = act_off_.MOE_UP;  // [topk * nff]
    const uint32_t off_shg    = act_off_.MOE_SHG; // [nsh]
    const uint32_t off_shu    = act_off_.MOE_SHU; // [nsh]
    const uint32_t off_shd    = act_off_.MOE_SHD; // [E]
    const uint32_t off_idx    = act_off_.UP;      // [4096 + 32 + ctx]

    // AULTRAI_DBG_DS41=1: per-stage stats (min/max/mean/non-zero/NaN) so a broken
    // residual stream or head is visible without dumping tensors. Off by default.
    const bool ds41_dbg = getenv("AULTRAI_DBG_DS41") != nullptr;
    auto dbg_stats = [&](const char* tag, uint32_t off, uint32_t n) {
        if (!ds41_dbg) return;
        vk.invalidate_range(act_, (uint64_t)off * 4ull, (size_t)n * 4ull);
        const float* p = (const float*)act_.ptr + off;
        double mn = 0, mx = 0, sum = 0;
        int nz = 0, nan = 0;
        for (uint32_t i = 0; i < n; i++) {
            const float v = p[i];
            if (std::isnan(v)) { nan++; continue; }
            if (i == 0) mn = mx = (double)v;
            if (v != 0.0f) nz++;
            mn = std::min(mn, (double)v);
            mx = std::max(mx, (double)v);
            sum += v;
        }
        logi("[ds41dbg] %-10s off=%u n=%u min=%+.4g max=%+.4g mean=%+.4g nz=%d nan=%d "
             "first=[%+.4g %+.4g %+.4g %+.4g]",
             tag, off, n, mn, mx, sum / (double)std::max(1, (int)(n - (uint32_t)nan)), nz, nan,
             (double)p[0], (double)p[1], (double)p[2], (double)p[3]);
    };

    auto emit_quant = [&](VkCommandBuffer cb, uint32_t src_off, uint32_t n) {
        // ABI {src, dstq, dsts, n, sums}: quantized activations live at aq[0]/asc[0].
        uint32_t pc[8] = {src_off, 0u, 0u, n, 0u, 0, 0, 0};
        ds41_dispatch(vk, cb, p_quant_, pc, 32, n / 64u);
    };
    auto emit_rms = [&](VkCommandBuffer cb, uint32_t x_in, uint32_t w_off, uint32_t x_out, uint32_t n) {
        // ABI {in, out, w, n, rows, eps}: one row per dispatch.
        uint32_t pc[8] = {x_in, x_out, w_off, n, 1u, fbits(cfg.rms_eps), 0, 0};
        ds41_dispatch(vk, cb, p_rms_, pc, 32, 1);
    };
    auto emit_gemv = [&](VkCommandBuffer cb, uint64_t qoff, uint64_t soff, uint8_t fmt,
                         uint32_t cols, uint32_t rows, uint32_t out_off, uint32_t acc) {
        VkPipeline p = gemv_pipe(fmt);
        if (fmt == 0) {
            // ABI {wq, ws, aq, asc, cols, out, rows, accumulate}
            uint32_t pc[8] = {(uint32_t)(qoff >> 4), (uint32_t)(soff >> 1), 0u, 0u, cols, out_off,
                               rows, acc};
            ds41_dispatch(vk, cb, p, pc, 32, (rows + 3u) / 4u);
        } else {
            uint32_t pc[8] = {(uint32_t)(qoff >> 4), out_off, cols, rows, acc, 0, 0, 0};
            ds41_dispatch(vk, cb, p, pc, 32, (rows + 3u) / 4u);
        }
    };
    auto slot_moe_pipe = [&](uint8_t fmt) -> VkPipeline {
        if (fmt == 12) return p_ds41_moe_iq1m_;
        if (fmt == 7)  return p_ds41_moe_iq2xxs_;
        return p_ds41_moe_iq2xs_;
    };

    // 3) Init 4-stream HC from X
    {
        VkCommandBuffer cb = vk.begin(true);
        uint32_t pc[8] = {off_hc, off_x, off_coeff, E, 0u, 0, 0, 0};
        ds41_dispatch(vk, cb, p_ds41_mhc_apply_, pc, 32, (E + 255u) / 256u);
        vk.end(cb);
        vk.submit(cb);
        vk.wait();
        vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cb);
    }
    if (ds41_dbg) {
        std::string offs;
        for (int i = 0; i < layers_loaded_; i++) {
            const auto& d = layers_[(size_t)i].ds41;
            offs += std::to_string(d.hc_attn_fn) + "/" + std::to_string(d.hc_attn_base) + "/" +
                    std::to_string(d.hc_attn_scale) + " ";
        }
        logi("[ds41dbg] hc offsets fn/base/scale per layer: %s", offs.c_str());
    }
    dbg_stats("emb_x", off_x, E);
    dbg_stats("hc_init0", off_hc, E);
    dbg_stats("hc_init3", off_hc + 3u * E, E);

    if (ds41_dbg && layers_loaded_ > 0) {
        // Extra prep-only pass: the prep writes the 24 coefficients into the stream-0
        // head (see HC_LOW == HC), so mirror them to a spare slot and dump the mix
        // output before the attention branch overwrites it.
        const uint32_t dbg_off = act_off_.LOGITS + (uint32_t)n_vocab_;
        {
            VkCommandBuffer cb = vk.begin(true);
            uint32_t pc[9] = {off_hc, off_x, off_coeff, layers_[0].ds41.hc_attn_fn,
                              layers_[0].ds41.hc_attn_base, layers_[0].ds41.hc_attn_scale,
                              E, 20u, dbg_off};
            ds41_dispatch(vk, cb, p_ds41_mhc_prep_, pc, 36, 1);
            vk.end(cb);
            vk.submit(cb);
            vk.wait();
            vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cb);
        }
        vk.invalidate_range(act_, (uint64_t)dbg_off * 4ull, 24ull * 4ull);
        const float* c = (const float*)act_.ptr + dbg_off;
        logi("[ds41dbg] pre.coeff pre=[%+.4g %+.4g %+.4g %+.4g] post=[%+.4g %+.4g %+.4g %+.4g] "
             "mat=[%+.4g %+.4g %+.4g %+.4g %+.4g %+.4g %+.4g %+.4g %+.4g %+.4g %+.4g %+.4g "
             "%+.4g %+.4g %+.4g %+.4g]",
             (double)c[0], (double)c[1], (double)c[2], (double)c[3], (double)c[4],
             (double)c[5], (double)c[6], (double)c[7], (double)c[8], (double)c[9],
             (double)c[10], (double)c[11], (double)c[12], (double)c[13], (double)c[14],
             (double)c[15], (double)c[16], (double)c[17], (double)c[18], (double)c[19],
             (double)c[20], (double)c[21], (double)c[22], (double)c[23]);
        dbg_stats("pre.mix", off_x, E);
        // RMS probe on the freshly mixed branch input.
        {
            VkCommandBuffer cb = vk.begin(true);
            emit_rms(cb, off_x, layers_[0].ds41.attn_norm, off_xb, E);
            vk.end(cb);
            vk.submit(cb);
            vk.wait();
            vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cb);
        }
        dbg_stats("pre.xb", off_xb, E);
    }

    const float base_scale = 1.0f / std::sqrt(576.0f);

    const float yarn_mscale = 0.1f * std::log(16.0f) + 1.0f;

    // 4) Per-layer execution with dynamic MoE expert staging
    for (int li = 0; li < layers_loaded_; li++) {
        const Layer& L = layers_[(size_t)li];
        const auto& D = L.ds41;

        // --- Phase A: mHC prep -> MLA Attention -> mHC post-attn -> mHC prep FFN -> Router ---
        {
            VkCommandBuffer cb = vk.begin(true);

            // mHC prep (Attention)
            {
                uint32_t pc[9] = {off_hc, off_x, off_coeff, D.hc_attn_fn, D.hc_attn_base,
                                   D.hc_attn_scale, E, 20u, 0u};
                ds41_dispatch(vk, cb, p_ds41_mhc_prep_, pc, 36, 1);
            }
            // RMSNorm(x) -> xb
            emit_rms(cb, off_x, D.attn_norm, off_xb, E);
            emit_quant(cb, off_xb, E);

            // Q_a = attn_q_a @ xb -> off_qa, RMSNorm(Q_a), Q_b = attn_q_b @ Q_a -> off_q
            emit_gemv(cb, D.q_a_q, D.q_a_s, D.fmt_q_a, E, qlr, off_qa, 0);
            emit_rms(cb, off_qa, D.q_a_norm, off_qa, qlr);
            emit_quant(cb, off_qa, qlr);
            emit_gemv(cb, D.q_b_q, D.q_b_s, D.fmt_q_b, qlr, nh * 576u, off_q, 0);

            // KV = attn_kv @ xb -> off_kv
            emit_quant(cb, off_xb, E);
            emit_gemv(cb, D.kv_q, D.kv_s, D.fmt_kv, E, 576u, off_kv, 0);

            // MLA Q/KV norm + Adjacent-pair RoPE + KC FP16 store
            {
                const float ms = D.is_kv_source ? yarn_mscale : 1.0f;
                uint32_t pc[8] = {
                    off_q, off_kv, D.kv_a_norm, invfreq_off_,
                    (uint32_t)D.kv_slot, ctx, fbits(base_scale), fbits(ms)
                };
                ds41_dispatch(vk, cb, p_ds41_mla_qkv_, pc, 32, 65u);
            }

            // Optional Lightning Indexer on index_source layers
            const uint32_t idx_dyn_off = 64u;
            uint32_t attn_mode = 0u;
            uint32_t attn_win  = D.is_kv_source ? 0u : 128u;
            if (D.is_index_source && D.idx_k_wf && D.idx_qb_wf && D.idx_proj_wf) {
                const float wsc = (1.0f / std::sqrt(32.0f)) * (1.0f / std::sqrt(128.0f)) * yarn_mscale;
                uint32_t pc0[12] = {
                    0u, off_xb, off_qa, off_kv, off_idx,
                    D.idx_k_wf, D.idx_qb_wf, D.idx_proj_wf, D.idx_knorm_wf, invfreq_off_,
                    (((uint32_t)D.kv_slot) << 24u) | (ctx & 0xFFFFFFu), fbits(wsc)
                };
                ds41_dispatch(vk, cb, p_ds41_indexer_, pc0, 48, 33u);

                uint32_t pc1[12] = {
                    1u, 512u, (uint32_t)D.kv_slot, ctx, off_idx,
                    idx_dyn_off, 0, 0, 0, 0, 0, 0
                };
                ds41_dispatch(vk, cb, p_ds41_indexer_, pc1, 48, 1u);
                attn_mode = 1u;
            }

            // Absorbed MLA Attention -> off_attn [64 * 512 = 32768]
            {
                uint32_t sinks = D.attn_sinks ? D.attn_sinks : 0xFFFFFFFFu;
                uint32_t pc[8] = {
                    off_q, off_attn, (uint32_t)D.kv_slot, ctx,
                    attn_win, attn_mode, idx_dyn_off, sinks
                };
                ds41_dispatch(vk, cb, p_ds41_mla_attn_, pc, 32, nh);
            }

            // Grouped o_lora: 8 groups of [4096 -> 1024] then o_b [8192 -> 5120]
            for (uint32_t g = 0; g < 8u; g++) {
                emit_quant(cb, off_attn + g * 4096u, 4096u);
                const uint64_t row_bytes = (D.fmt_o_a == 0) ? 4096ull
                                                            : (uint64_t)(4096u / 256u) * native_row_bytes(D.fmt_o_a == 2 ? 13 : 12);
                const uint64_t g_qoff = D.o_a_q + (uint64_t)g * 1024ull * row_bytes;
                const uint64_t g_soff = D.o_a_s + (uint64_t)g * 1024ull * (4096ull / 32ull) * 2ull;
                emit_gemv(cb, g_qoff, g_soff, D.fmt_o_a, 4096u, 1024u, off_oa + g * 1024u, 0);
            }
            emit_quant(cb, off_oa, 8192u);
            emit_gemv(cb, D.o_b_q, D.o_b_s, D.fmt_o_b, 8192u, E, off_res, 0);

            // mHC post-attn combine
            {
                uint32_t pc[8] = {off_hc, off_res, off_coeff, E, 1u, 0, 0, 0};
                ds41_dispatch(vk, cb, p_ds41_mhc_apply_, pc, 32, (E + 255u) / 256u);
            }

            // mHC prep (FFN)
            {
                uint32_t pc[9] = {off_hc, off_x, off_coeff, D.hc_ffn_fn, D.hc_ffn_base,
                                   D.hc_ffn_scale, E, 20u, 0u};
                ds41_dispatch(vk, cb, p_ds41_mhc_prep_, pc, 36, 1);
            }
            // RMSNorm(x) -> xb
            emit_rms(cb, off_x, D.ffn_norm, off_xb, E);

            // MoE Router (F32 sqrtsoftplus + exp_probs_b -> dyn[16..16+2*topk-1])
            {
                uint32_t pc[8] = {
                    off_xb, D.rt_wf, D.exp_b_wf, off_m_log,
                    E, nexp, topk, fbits(1.5f)
                };
                ds41_dispatch(vk, cb, p_ds41_moe_route_, pc, 32, 1);
            }

            vk.end(cb);
            vk.submit(cb);
            vk.wait();
            vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cb);
        }
        if (ds41_dbg && li == 0) {
            vk.invalidate(wf_);
            const float* w = (const float*)wf_.ptr;
            logi("[ds41dbg] l0 wf: attn_norm=%u w=[%+.4g %+.4g %+.4g] q_a_norm=%u w=[%+.4g %+.4g] "
                 "ffn_norm=%u w=[%+.4g %+.4g] hc_attn_fn=%u fn0=[%+.4g %+.4g] base=%u "
                 "base0=[%+.4g %+.4g] scale=%u scale0=[%+.4g]",
                 D.attn_norm, (double)w[D.attn_norm], (double)w[D.attn_norm + 1],
                 (double)w[D.attn_norm + 2], D.q_a_norm, (double)w[D.q_a_norm],
                 (double)w[D.q_a_norm + 1], D.ffn_norm, (double)w[D.ffn_norm],
                 (double)w[D.ffn_norm + 1], D.hc_attn_fn, (double)w[D.hc_attn_fn],
                 (double)w[D.hc_attn_fn + 1], D.hc_attn_base, (double)w[D.hc_attn_base],
                 (double)w[D.hc_attn_base + 1], D.hc_attn_scale, (double)w[D.hc_attn_scale]);
            dbg_stats("l0.coeff", off_coeff, 24);
            dbg_stats("l0.xb", off_xb, E);
            dbg_stats("l0.qa", off_qa, qlr);
            dbg_stats("l0.kv", off_kv, 576u);
            dbg_stats("l0.q", off_q, nh * 576u);
            {
                const float* q = (const float*)act_.ptr + off_q;
                std::string bad;
                int cnt = 0, first_i = -1, last_i = -1;
                for (uint32_t i = 0; i < nh * 576u; i++) {
                    if (!std::isfinite(q[i])) {
                        if (first_i < 0) first_i = (int)i;
                        last_i = (int)i;
                        if (bad.size() < 80) bad += std::to_string(i) + " ";
                        cnt++;
                    }
                }
                logi("[ds41dbg] l0.q fmt a/b/kv=%u/%u/%u q_b_q=%llu q_b_s=%llu bad=%d "
                     "first=%d last=%d at=[%s]", (unsigned)D.fmt_q_a, (unsigned)D.fmt_q_b,
                     (unsigned)D.fmt_kv, (unsigned long long)D.q_b_q,
                     (unsigned long long)D.q_b_s, cnt, first_i, last_i, bad.c_str());
                logi("[ds41dbg] l0 arena qa=%llu/%llu qb=%llu/%llu kv=%llu/%llu oa=%llu/%llu "
                     "ob=%llu/%llu she=%llu shu=%llu shd=%llu next.qa=%llu",
                     (unsigned long long)D.q_a_q, (unsigned long long)D.q_a_s,
                     (unsigned long long)D.q_b_q, (unsigned long long)D.q_b_s,
                     (unsigned long long)D.kv_q, (unsigned long long)D.kv_s,
                     (unsigned long long)D.o_a_q, (unsigned long long)D.o_a_s,
                     (unsigned long long)D.o_b_q, (unsigned long long)D.o_b_s,
                     (unsigned long long)D.she_q, (unsigned long long)D.shu_q,
                     (unsigned long long)D.shd_q,
                     layers_loaded_ > 1 ? (unsigned long long)layers_[1].ds41.q_a_q : 0ull);
            }
            dbg_stats("l0.attn", off_attn, 64u * 512u);
            dbg_stats("l0.oa", off_oa, 8192u);
            dbg_stats("l0.resA", off_res, E);
            dbg_stats("l0.hcA0", off_hc, E);
            dbg_stats("l0.hcA3", off_hc + 3u * E, E);
        }

        vk.invalidate_range(dyn_, 16u * 4u, (uint64_t)topk * 8u);
        uint32_t experts[16];
        for (uint32_t j = 0; j < topk; j++) experts[j] = dyn[16u + 2u * j];

        Ds41GpuSlotInfo slots[16];
        ds41_stream_.stage_layer_experts(li, experts, (int)topk, slots);
        for (uint32_t j = 0; j < topk; j++) {
            dyn[32u + j] = slots[j].ge_uvec_off;
            dyn[40u + j] = slots[j].ue_uvec_off;
            dyn[48u + j] = slots[j].de_uvec_off;
        }
        vk.flush_range(dyn_, 32u * 4u, 24u * 4u);

        // --- Phase B: Routed MoE (slot-staged) + Shared Expert + mHC post-FFN ---
        {
            VkCommandBuffer cb = vk.begin(true);

            // Quantize xb once for both routed gate/up and shared expert
            emit_quant(cb, off_xb, E);

            // Routed Gate (flags: bit2 per-slot out | bit3 use dyn[32+slot])
            // Note: ds41_moe_* reads dyn[32+slot]; we stage ge/ue/de sequentially
            // by using dyn[32..37] for gate, then updating or passing slot_base_uvec4.
            // To avoid extra syncs, dispatch each slot's up/down with slot_base_uvec4
            // or run gate with dyn[32+slot] and up/down per-slot with nslot=1.
            const uint8_t fmt_e = 12; // default IQ1_M; streamer stores native format
            VkPipeline p_moe = slot_moe_pipe(fmt_e);
            {
                uint32_t pc[8] = {0u, E, nff, off_m_gu, topk, (4u | 8u), 0u, 0u};
                ds41_dispatch(vk, cb, p_moe, pc, 32, (nff + 3u) / 4u);
            }
            for (uint32_t j = 0; j < topk; j++) {
                uint32_t pc[8] = {slots[j].ue_uvec_off, E, nff, off_m_up + j * nff, 1u, 0u, 0u, 0u};
                ds41_dispatch(vk, cb, p_moe, pc, 32, (nff + 3u) / 4u);
            }

            // Clamped SwiGLU on [topk * nff]
            {
                uint32_t pc[8] = {off_m_gu, off_m_up, off_m_gu, topk * nff, fbits(0.0f), 0, 0, 0};
                ds41_dispatch(vk, cb, p_ds41_swiglu_clamp_, pc, 32, (topk * nff + 255u) / 256u);
            }

            // Quantize [topk * nff] -> aq/asc, then Routed Down (accumulate weighted sum into off_res)
            emit_quant(cb, off_m_gu, topk * nff);
            for (uint32_t j = 0; j < topk; j++) {
                uint32_t acc_bit = (j == 0u) ? 0u : 1u;
                uint32_t pc[8] = {
                    slots[j].de_uvec_off, nff, E, off_res, 1u,
                    (acc_bit | 2u), j * (nff / 16u), j * (nff / 32u)
                };
                // Weight is read from dyn[16 + 2*0 + 1] when nslot=1; for exact per-slot weight
                // we pass slot index via dyn[16+2*j+1] in future fused down; for now accumulate directly.
                ds41_dispatch(vk, cb, p_moe, pc, 32, (E + 3u) / 4u);
            }

            // Shared Expert: gate + up -> clamped SwiGLU -> down (accumulate into off_res)
            emit_quant(cb, off_xb, E);
            emit_gemv(cb, D.she_q, D.she_s, D.fmt_she, E, nsh, off_shg, 0);
            emit_gemv(cb, D.shu_q, D.shu_s, D.fmt_shu, E, nsh, off_shu, 0);
            {
                uint32_t pc[8] = {off_shg, off_shu, off_shg, nsh, fbits(0.0f), 0, 0, 0};
                ds41_dispatch(vk, cb, p_ds41_swiglu_clamp_, pc, 32, (nsh + 255u) / 256u);
            }
            emit_quant(cb, off_shg, nsh);
            emit_gemv(cb, D.shd_q, D.shd_s, D.fmt_shd, nsh, E, off_res, 1);

            // mHC post-FFN combine
            {
                uint32_t pc[8] = {off_hc, off_res, off_coeff, E, 1u, 0, 0, 0};
                ds41_dispatch(vk, cb, p_ds41_mhc_apply_, pc, 32, (E + 255u) / 256u);
            }

            vk.end(cb);
            vk.submit(cb);
            vk.wait();
            vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cb);
        }
        if (ds41_dbg && li == 0) {
            dbg_stats("l0.resB", off_res, E);
            dbg_stats("l0.hcB0", off_hc, E);
            dbg_stats("l0.hcB3", off_hc + 3u * E, E);
        }
    }

    // 5) Final collapse (mean of 4 HC streams) + output_norm + lm_head + argmax
    if (need_logits) {
        VkCommandBuffer cb = vk.begin(true);
        {
            uint32_t pc[8] = {off_hc, off_x, off_coeff, E, 2u, 0, 0, 0};
            ds41_dispatch(vk, cb, p_ds41_mhc_apply_, pc, 32, (E + 255u) / 256u);
        }
        emit_rms(cb, off_x, out_norm_, off_xb, E);
        emit_quant(cb, off_xb, E);
        emit_gemv(cb, head_q_, head_s_, head_fmt_, E, (uint32_t)n_vocab_, act_off_.LOGITS, 0);
        {
            uint32_t pc[8] = {act_off_.LOGITS, (uint32_t)n_vocab_, 0, 0, 0, 0, 0, 0};
            ds41_dispatch(vk, cb, p_argmax_, pc, 32, 1);
        }
        vk.end(cb);
        vk.submit(cb);
        vk.wait();
        vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cb);
        vk.invalidate_range(act_, (uint64_t)act_off_.LOGITS * 4, (size_t)n_vocab_ * 4);
        if (ds41_dbg) {
            vk.invalidate(wf_);
            const float* w = (const float*)wf_.ptr;
            logi("[ds41dbg] out_norm=%u head_q=%llu head_fmt=%u head_w=[%+.4g %+.4g %+.4g]",
                 out_norm_, (unsigned long long)head_q_, (unsigned)head_fmt_,
                 (double)w[out_norm_], (double)w[out_norm_ + 1], (double)w[out_norm_ + 2]);
            dbg_stats("final.x", off_x, E);
            dbg_stats("final.xb", off_xb, E);
            const float* lg = (const float*)act_.ptr + act_off_.LOGITS;
            int lnz = 0;
            double lsum = 0;
            for (uint32_t i = 0; i < (uint32_t)n_vocab_; i++) {
                if (lg[i] != 0.0f) lnz++;
                lsum += lg[i];
            }
            logi("[ds41dbg] logits n=%u nz=%d mean=%+.6g first=[%+.4g %+.4g %+.4g %+.4g "
                 "%+.4g %+.4g %+.4g %+.4g]",
                 (uint32_t)n_vocab_, lnz, lsum / (double)n_vocab_, (double)lg[0], (double)lg[1],
                 (double)lg[2], (double)lg[3], (double)lg[4], (double)lg[5], (double)lg[6],
                 (double)lg[7]);
        }
    }

    gpu_ms_last_ = now_ms() - t0;
    pos_++;
    rope_pos_++;
}

} // namespace aul
