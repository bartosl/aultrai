// DeepSeek-V4.1 per-layer Vulkan compute graph + dynamic SSD/RAM/GPU MoE streaming.
#include "model.h"
#include "model/internal.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace aul {

static inline uint32_t fbits(float v) {
    uint32_t u = 0;
    memcpy(&u, &v, 4);
    return u;
}

static uint64_t ds41_fmt_row_bytes(uint8_t fmt, uint32_t cols) {
    if (fmt == 0) return (uint64_t)cols; // Q8_0
    uint64_t blk_bytes = 144;
    switch (fmt) {
        case 1:  blk_bytes = 144; break; // Q4_K
        case 2:  blk_bytes = 176; break; // Q5_K
        case 3:  blk_bytes = 128; break; // IQ3_S
        case 4:  blk_bytes = 208; break; // Q6_K
        case 5:  blk_bytes = 144; break; // IQ4_XS
        case 6:  blk_bytes = 128; break; // IQ3_XXS
        case 7:  blk_bytes = 80;  break; // IQ2_XXS
        case 8:  blk_bytes = 96;  break; // IQ2_XS
        case 9:  blk_bytes = 96;  break; // IQ2_S
        case 10: blk_bytes = 96;  break; // Q2_K
        case 11: blk_bytes = 64;  break; // IQ1_S
        case 12: blk_bytes = 80;  break; // IQ1_M
        case 13: blk_bytes = 112; break; // Q3_K
        default: blk_bytes = 144; break;
    }
    return (uint64_t)(cols / 256u) * blk_bytes;
}

static uint64_t ds41_fmt_scale_bytes(uint8_t fmt, uint32_t cols) {
    if (fmt == 0) return (uint64_t)(cols / 32u) * 2ull;  // Q8_0: 1 f16 / 32
    if (fmt == 4) return (uint64_t)(cols / 256u) * 2ull; // Q6_K: 1 f16 / 256
    return 0ull;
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
    const uint32_t E    = (uint32_t)cfg.n_embd;        // 5120
    const uint32_t HD   = (uint32_t)cfg.head_dim;      // 512 (rope 64 included)
    const uint32_t qlr  = (uint32_t)cfg.ds41.q_lora_rank; // 1280
    const uint32_t nh   = (uint32_t)cfg.n_heads;       // 64
    const uint32_t nexp = (uint32_t)cfg.n_expert;      // 192
    const uint32_t topk = (uint32_t)cfg.n_expert_used; // 6
    const uint32_t nff  = (uint32_t)cfg.n_ff_exp;      // 2304
    const uint32_t nsh  = (uint32_t)cfg.n_ff_shexp;    // 2304
    const uint32_t ctx  = (uint32_t)cfg.ctx;
    const uint32_t swa_win = (cfg.sliding_window > 0) ? (uint32_t)cfg.sliding_window : 128u;
    const uint32_t sink_iters = (uint32_t)std::max(1, cfg.ds41.hc_sinkhorn_iters);

    // 1) CPU embedding lookup -> act_[X]
    embed_row(token);
    vk.flush_range(act_, (uint64_t)act_off_.X * 4, (uint64_t)E * 4);

    // 1b) Kick off async SSD Engram prefetch for current n-gram
    const bool use_engram = !getenv("AULTRAI_NO_ENGRAM") &&
                            !cfg.ds41.ple_layers.empty() &&
                            cfg.ple_n_heads > 0 &&
                            !cfg.ple_mult.empty() &&
                            !cfg.ple_vocab.empty() &&
                            !cfg.ple_off.empty();
    if (use_engram) {
        int32_t mapped = token;
        if (!cfg.ds41.engram_token_map.empty() &&
            token >= 0 && (size_t)token < cfg.ds41.engram_token_map.size()) {
            mapped = cfg.ds41.engram_token_map[(size_t)token];
        }
        const int ngram = std::max(2, cfg.ple_ngram);
        const int per   = std::max(1, cfg.ple_heads_per_ngram);
        const int nh_e  = cfg.ple_n_heads;
        const int n_el  = (int)cfg.ds41.ple_layers.size();
        std::vector<int64_t> nctx((size_t)ngram, (int64_t)cfg.ds41.engram_pad_id);
        nctx[0] = mapped;
        for (int s = 1; s < ngram; s++) {
            if (ds41_tok_hist_.size() >= (size_t)s)
                nctx[(size_t)s] = ds41_tok_hist_[ds41_tok_hist_.size() - (size_t)s];
        }
        std::vector<uint64_t> erows((size_t)(n_el * nh_e), 0);
        for (int el = 0; el < n_el; el++) {
            const size_t mbase = (cfg.ple_mult.size() >= (size_t)((el + 1) * ngram))
                                     ? (size_t)(el * ngram) : 0u;
            for (int h = 0; h < nh_e; h++) {
                const int n = 2 + h / per;
                uint64_t mixed = (uint64_t)nctx[0] * (uint64_t)cfg.ple_mult[mbase + 0];
                for (int j = 1; j < n; j++)
                    mixed ^= (uint64_t)nctx[(size_t)j] * (uint64_t)cfg.ple_mult[mbase + (size_t)j];
                const size_t gh = (size_t)(el * nh_e + h);
                if (gh < cfg.ple_vocab.size() && gh < cfg.ple_off.size() && cfg.ple_vocab[gh] > 0)
                    erows[gh] = (mixed % (uint64_t)cfg.ple_vocab[gh]) + (uint64_t)cfg.ple_off[gh];
            }
        }
        ds41_stream_.prefetch_engram(erows.data(), (int)erows.size());
        ds41_tok_hist_.push_back(mapped);
        if ((int)ds41_tok_hist_.size() > ngram)
            ds41_tok_hist_.erase(ds41_tok_hist_.begin());
    }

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

    // Non-overlapping scratch layout inside ActOff:
    // Note: Q and GATE each hold 512 * 32768 = 16,777,216 floats!
    const uint32_t off_x       = act_off_.X;            // [5120]
    const uint32_t off_xb      = act_off_.XB;           // [5120]
    const uint32_t off_res     = act_off_.RES;          // [5120]
    const uint32_t off_hc      = act_off_.HC;           // [4 * 5120 = 20480]
    const uint32_t off_coeffA  = act_off_.HC_LOW;       // [24] attention coefficients
    const uint32_t off_coeffB  = act_off_.LOGITS;       // [24] ffn coefficients (scratch; logits written at the end)
    {   // identity pre-mix for the first sublayer (reference: make_identity_pre_mix)
        float* c = (float*)act_.ptr + off_coeffB;
        c[0] = 1.0f; c[1] = 0.0f; c[2] = 0.0f; c[3] = 0.0f;
        vk.flush_range(act_, (uint64_t)off_coeffB * 4u, 16u);
    }
    const uint32_t off_q       = act_off_.QKV;          // [64 * 512 = 32768]
    const uint32_t off_kv      = off_q + nh * HD;       // [512]
    const uint32_t off_qa      = off_kv + HD;           // [1280]
    const uint32_t off_attn    = act_off_.ATTN;         // [64 * 512 = 32768]
    const uint32_t off_oa      = act_off_.Q;            // [8192]
    const uint32_t off_eng_emb = act_off_.Q + 16384u;   // [6144]
    const uint32_t off_eng_kv  = act_off_.Q + 32768u;   // [5 * 5120 = 25600]
    const uint32_t off_idx     = act_off_.GATE;         // [4096 + 32 + ctx] (16.7M room)
    const uint32_t off_m_log   = act_off_.MOE_LOG;      // [192]
    const uint32_t off_m_gu    = act_off_.MOE_GU;       // [6 * 2304]
    const uint32_t off_m_up    = act_off_.MOE_UP;       // [6 * 2304]
    const uint32_t off_shg     = act_off_.MOE_SHG;      // [2304]
    const uint32_t off_shu     = act_off_.MOE_SHU;      // [2304]
    const uint32_t off_shd     = act_off_.MOE_SHD;      // [5120]

    // AULTRAI_DBG_DS41=1: per-stage min/max/mean/NaN stats of act_ ranges.
    const bool dbg = getenv("AULTRAI_DBG_DS41") != nullptr;
    static double s_stage_ms = 0.0;
    const bool dbg_early = dbg && getenv("AULTRAI_DBG_EARLY") != nullptr;
    const bool dbg_all = dbg && getenv("AULTRAI_DBG_ALL") != nullptr; // dump every layer
    int dbg_layer = -1;
    auto dbg_dump = [&](const char* tag, uint32_t off, uint32_t n) {
        if (!dbg || n == 0) return;
        vk.invalidate_range(act_, (uint64_t)off * 4u, (uint64_t)n * 4u);
        const float* a = (const float*)act_.ptr + off;
        float mn = 1e30f, mx = -1e30f, sum = 0.0f;
        uint32_t nan = 0;
        for (uint32_t i = 0; i < n; i++) {
            const float v = a[i];
            if (!std::isfinite(v)) { nan++; continue; }
            mn = std::min(mn, v);
            mx = std::max(mx, v);
            sum += v;
        }
        const uint32_t good = n - nan;
        if (dbg_layer < 0 || dbg_layer == 0 || dbg_layer + 1 == layers_loaded_)
            logi("[dbg] %-12s off %-6u n %-6u | min %+.4f max %+.4f mean %+.4f bad %u | %+.4f %+.4f %+.4f",
                 tag, off, n, good ? mn : 0.0f, good ? mx : 0.0f, good ? sum / (float)good : 0.0f, nan,
                 a[0], a[1], a[2]);
        if (const char* dp = getenv("AULTRAI_DUMP_DS41")) {
            std::string fn = std::string(dp) + "." + tag +
                             (dbg_layer >= 0 ? ".L" + std::to_string(dbg_layer) : std::string()) +
                             ".p" + std::to_string((int)pos_) + ".f32";
            FILE* f = fopen(fn.c_str(), "wb");
            if (f) { fwrite(a, 4, n, f); fclose(f); }
        }
    };
    auto dbg_wf = [&](const char* tag, uint32_t off, uint32_t n) {
        if (!dbg || n == 0) return;
        vk.invalidate(wf_);
        const float* w = (const float*)wf_.ptr + off;
        float mn = 1e30f, mx = -1e30f, sum = 0.0f;
        uint32_t nan = 0;
        for (uint32_t i = 0; i < n; i++) {
            const float v = w[i];
            if (!std::isfinite(v)) { nan++; continue; }
            mn = std::min(mn, v);
            mx = std::max(mx, v);
            sum += v;
        }
        const uint32_t good = n - nan;
        logi("[dbg-wf] %-12s off %-6u n %-6u | min %+.4f max %+.4f mean %+.4f bad %u | %+.4f %+.4f %+.4f",
             tag, off, n, good ? mn : 0.0f, good ? mx : 0.0f, good ? sum / (float)good : 0.0f, nan,
             w[0], w[1], w[2]);
    };
    auto dbg_badmap = [&](const char* tag, uint32_t off, uint32_t n, uint32_t chunk) {
        if (!dbg) return;
        vk.invalidate_range(act_, (uint64_t)off * 4u, (uint64_t)n * 4u);
        const float* a = (const float*)act_.ptr + off;
        std::string s;
        for (uint32_t c0 = 0; c0 < n; c0 += chunk) {
            uint32_t b = 0;
            for (uint32_t i = c0; i < c0 + chunk && i < n; i++)
                if (!std::isfinite(a[i])) b++;
            if (b) s += std::to_string(c0 / chunk) + ":" + std::to_string(b) + " ";
        }
        logi("[dbg] %-12s badmap(chunk %u): %s", tag, chunk, s.c_str());
    };
    dbg_dump("x-embed", off_x, E);
    auto dbg_wq = [&](const char* tag, uint64_t off_bytes, uint32_t nu) { // off in bytes, nu uvec4s
        if (!dbg || nu == 0) return;
        std::vector<uint8_t> raw((size_t)nu * 16u);
        wq_read(raw.data(), off_bytes, raw.size());
        const uint16_t* h = (const uint16_t*)raw.data();
        uint32_t bad = 0;
        for (size_t i = 0; i < raw.size() / 2u; i++) {
            const uint16_t v = h[i];
            if ((v & 0x7C00u) == 0x7C00u && (v & 0x03FFu)) bad++; // NaN or Inf half
        }
        logi("[dbg-wq] %-10s off %llu n %u | badhalf %u | %.5f %.5f %.5f %.5f", tag,
             (unsigned long long)off_bytes, nu, bad, half_to_float(h[0]), half_to_float(h[1]),
             half_to_float(h[2]), half_to_float(h[3]));
    };
    if (dbg && !layers_.empty()) {
        const auto& D0 = layers_[0].ds41;
        dbg_wf("hc_attn_fn", D0.hc_attn_fn, 24u * 4u * E);
        dbg_wf("hc_attn_base", D0.hc_attn_base, 24u);
        dbg_wf("hc_attn_scale", D0.hc_attn_scale, 3u);
        dbg_wf("attn_norm", D0.attn_norm, E);
        dbg_wf("q_a_norm", D0.q_a_norm, qlr);
        dbg_wf("kv_a_norm", D0.kv_a_norm, HD);
        dbg_wf("out_norm", out_norm_, E);
    }

    // Exact push-constant matches to graph_seq.cpp:
    auto emit_quant = [&](VkCommandBuffer cb, uint32_t src_off, uint32_t n) {
        uint32_t pc[8] = {src_off, 0u, 0u, n, 0u, 0u, 0u, 0u};
        ds41_dispatch(vk, cb, p_quant_, pc, 32, n / 64u);
    };
    auto emit_rms = [&](VkCommandBuffer cb, uint32_t in_off, uint32_t w_off, uint32_t out_off, uint32_t n) {
        uint32_t pc[8] = {in_off, out_off, w_off, n, 1u, fbits(cfg.rms_eps), 0u, 0u};
        ds41_dispatch(vk, cb, p_rms_, pc, 32, 1u);
    };
    auto emit_gemv = [&](VkCommandBuffer cb, uint64_t qoff, uint64_t soff, uint8_t fmt,
                         uint32_t cols, uint32_t rows, uint32_t out_off, uint32_t acc) {
        if (fmt != 0) {
            uint32_t pc[8] = {
                (uint32_t)(qoff / 16ull),
                out_off,
                cols,
                rows,
                acc,
                (fmt == 4) ? (uint32_t)(soff / 2ull) : 0u,
                0u, 0u
            };
            ds41_dispatch(vk, cb, gemv_pipe(fmt), pc, 32, (rows + 3u) / 4u);
        } else {
            uint32_t pc[8] = {
                (uint32_t)(qoff / 16ull),
                (uint32_t)(soff / 2ull),
                0u,
                0u,
                cols,
                out_off,
                rows,
                acc
            };
            ds41_dispatch(vk, cb, p_gemv_, pc, 32, (rows + 3u) / 4u);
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
        uint32_t pc[8] = {off_hc, off_x, off_coeffA, E, 0u, 0, 0, 0};
        ds41_dispatch(vk, cb, p_ds41_mhc_apply_, pc, 32, (E + 255u) / 256u);
        vk.end(cb);
        vk.submit(cb);
        vk.wait();
        vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cb);
    }
    dbg_dump("hc-init", off_hc, 4u * E);
    const float base_scale = 1.0f / std::sqrt((float)HD);
    const float yarn_mscale = (cfg.ds41.yarn_factor > 1.0f)
                                  ? (0.1f * std::log(cfg.ds41.yarn_factor) + 1.0f)
                                  : 1.0f;
    const uint32_t rope_swa_wf  = invfreq_off_;
    const uint32_t rope_yarn_wf = invfreq_off_ + (uint32_t)(cfg.n_rot / 2);

    uint32_t last_idx_k_slot = 0u;
    uint32_t last_kv_src_slot = UINT32_MAX;
    const bool kv_share = getenv("AULTRAI_KV_SHARE") != nullptr; // A/B: non-source layers read the nearest kv_source slot
    int engram_ord = 0;
    // compressed-KV cache slot each layer reads (nearest kv_source layer at or before it) */
    uint32_t max_cratio = 1u;
    for (int x : cfg.ds41.compress_ratios) max_cratio = std::max(max_cratio, (uint32_t)std::max(0, x));
    std::vector<uint32_t> comp_slot_of((size_t)layers_loaded_, ds41_comp_slots_.empty() ? 0u : ds41_comp_slots_[0]);
    {
        size_t si = 0;
        uint32_t cur = comp_slot_of.empty() ? 0u : comp_slot_of[0];
        for (int i = 0; i < layers_loaded_; i++) {
            if (layers_[(size_t)i].ds41.is_kv_source && si < ds41_comp_slots_.size())
                cur = ds41_comp_slots_[si++];
            comp_slot_of[(size_t)i] = cur;
        }
    }

    // 4) Per-layer execution
    for (int li = 0; li < layers_loaded_; li++) {
        const Layer& L = layers_[(size_t)li];
        const auto& D = L.ds41;
        dbg_layer = li;

        // Optional Engram injection into 4-stream HC prior to Attention
        if (use_engram && D.eng_gate_wf != UINT32_MAX && D.eng_kv_rows > 0 &&
            engram_ord < (int)cfg.ds41.ple_layers.size()) {
            const uint32_t eng_floats = (uint32_t)(cfg.ple_n_heads * cfg.ple_head_dim);
            ds41_stream_.collect_engram(engram_ord, (float*)act_.ptr + off_eng_emb);
            vk.flush_range(act_, (uint64_t)off_eng_emb * 4, (uint64_t)eng_floats * 4);
            engram_ord++;

            VkCommandBuffer ecb = vk.begin(true);
            emit_quant(ecb, off_eng_emb, D.eng_kv_cols);
            emit_gemv(ecb, D.eng_kv_q, D.eng_kv_s, D.fmt_eng_kv,
                      D.eng_kv_cols, D.eng_kv_rows, off_eng_kv, 0);
            uint32_t epc[8] = {
                off_hc, off_eng_kv, D.eng_gate_wf, E,
                D.eng_kv_rows / E,
                getenv("AULTRAI_ENGRAM_SIG") ? (uint32_t)atoi(getenv("AULTRAI_ENGRAM_SIG")) : 0u,
                0u, 0u
            };
            ds41_dispatch(vk, ecb, p_ds41_engram_apply_, epc, 32, 4u);
            vk.end(ecb);
            vk.submit(ecb);
            vk.wait();
            vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &ecb);
            dbg_dump("eng-emb", off_eng_emb, 64);
            dbg_dump("eng-kv", off_eng_kv, 64);
            dbg_dump("hc-engram", off_hc, 4u * E);
        }

        const bool is_global = D.is_index_source || D.is_kv_source;
        const bool rope_yarn = D.compress_ratio > 0; // reference: YaRN only on compressed-KV layers
        if (D.is_kv_source) last_kv_src_slot = (uint32_t)D.kv_slot;
        const uint32_t kv_read_slot =
            (kv_share && !D.is_kv_source && last_kv_src_slot != UINT32_MAX) ? last_kv_src_slot
                                                                           : (uint32_t)D.kv_slot;
        if (dbg)
            logi("[dbg] layer %d: is_global=%d kv_src=%d idx_src=%d ratio=%d kv_slot=%u read=%u rope_wf=%u",
                 li, (int)is_global, (int)D.is_kv_source, (int)D.is_index_source, (int)D.compress_ratio,
                 (uint32_t)D.kv_slot, kv_read_slot, rope_yarn ? rope_yarn_wf : rope_swa_wf);
        const uint32_t layer_rope_wf = rope_yarn ? rope_yarn_wf : rope_swa_wf;
        const float q_mscale = 1.0f; // reference: softmax_scale is exactly head_dim^-0.5

        // --- Phase A: mHC prep -> MLA Attention -> mHC post-attn -> mHC prep FFN -> Router ---
        {
            VkCommandBuffer cb = vk.begin(true);

            // mHC prep (Attention): writes A, collapses with the previous sublayer's pre-mix
            {
                uint32_t pc[9] = {
                    off_hc, off_x, off_coeffA,
                    D.hc_attn_fn, D.hc_attn_base, D.hc_attn_scale,
                    E, sink_iters, off_coeffB
                };
                ds41_dispatch(vk, cb, p_ds41_mhc_prep_, pc, 36, 1u);
            }
            // RMSNorm(x) -> xb
            emit_rms(cb, off_x, D.attn_norm, off_xb, E);
            emit_quant(cb, off_xb, E);

            // Q_a = attn_q_a @ xb -> off_qa, RMSNorm(Q_a), Q_b = attn_q_b @ Q_a -> off_q
            emit_gemv(cb, D.q_a_q, D.q_a_s, D.fmt_q_a, E, qlr, off_qa, 0);
            emit_rms(cb, off_qa, D.q_a_norm, off_qa, qlr);
            emit_quant(cb, off_qa, qlr);
            emit_gemv(cb, D.q_b_q, D.q_b_s, D.fmt_q_b, qlr, nh * HD, off_q, 0);
            if (dbg_early) {
                vk.end(cb);
                vk.submit(cb);
                vk.wait();
                vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cb);
                dbg_dump("early-q", off_q, nh * HD);
                dbg_badmap("early-q", off_q, nh * HD, HD);
                dbg_badmap("early-q-wg", off_q, nh * HD, 4u * HD);
                if (asc_.buf) {
                    vk.invalidate(asc_);
                    const uint16_t* ah = (const uint16_t*)asc_.ptr;
                    uint32_t bad = 0;
                    float mn = 1e30f, mx = -1e30f;
                    for (uint32_t i = 0; i < 40; i++) {
                        float v = half_to_float(ah[i]);
                        if (!std::isfinite(v)) { bad++; continue; }
                        mn = std::min(mn, v); mx = std::max(mx, v);
                    }
                    logi("[dbg-asc] n40 | min %+.6f max %+.6f bad %u | %.6f %.6f", mn, mx, bad,
                         half_to_float(ah[0]), half_to_float(ah[1]));
                }
                if (asum_.buf) {
                    vk.invalidate(asum_);
                    const int* ai = (const int*)asum_.ptr;
                    long long mn = ai[0], mx = ai[0];
                    for (uint32_t i = 0; i < 80; i++) { mn = std::min<long long>(mn, ai[i]); mx = std::max<long long>(mx, ai[i]); }
                    logi("[dbg-asum] n80 | min %lld max %lld | %d %d %d %d", mn, mx, ai[0], ai[1], ai[2], ai[3]);
                }
                if (aq_.buf) {
                    vk.invalidate(aq_);
                    const uint8_t* ab = (const uint8_t*)aq_.ptr;
                    uint32_t nz = 0;
                    for (uint32_t i = 0; i < 1280; i++) if (ab[i]) nz++;
                    logi("[dbg-aq] first1280 nonzero %u | %u %u %u %u", nz, ab[0], ab[1], ab[2], ab[3]);
                }
                return;
            }

            // KV = attn_kv @ xb -> off_kv
            emit_quant(cb, off_xb, E);
            emit_gemv(cb, D.kv_q, D.kv_s, D.fmt_kv, E, HD, off_kv, 0);

            // KV compressor: only kv_source layers pool every `ratio` tokens into
            // the SHARED compressed KV cache (reference: _compress_kv).
            const uint32_t cratio = (li < (int)cfg.ds41.compress_ratios.size())
                                        ? (uint32_t)std::max(0, cfg.ds41.compress_ratios[(size_t)li])
                                        : 0u;
            if (cratio > 0u && D.is_kv_source && D.comp_kv_wf != UINT32_MAX &&
                D.comp_gate_wf != UINT32_MAX && D.comp_norm_wf != UINT32_MAX) {
                const uint32_t off_ckv = off_eng_emb;      // [HD] scratch
                const uint32_t off_cgt = off_eng_emb + HD; // [HD] scratch
                auto emit_f32mv = [&](uint32_t w_off, uint32_t out_off, uint32_t rows) {
                    uint32_t fp[8] = {w_off, off_xb, out_off, E, rows, 0u, 0u, 0u};
                    ds41_dispatch(vk, cb, p_ds41_f32mv_, fp, 32, rows);
                };
                emit_f32mv(D.comp_kv_wf, off_ckv, HD);
                emit_f32mv(D.comp_gate_wf, off_cgt, HD);
                uint32_t cpc[10] = {
                    off_ckv, off_cgt, (uint32_t)li * max_cratio * HD * 2u,
                    D.comp_norm_wf, layer_rope_wf, cratio,
                    (uint32_t)(pos_ % (int)cratio), (uint32_t)(pos_ / (int)cratio),
                    comp_slot_of[(size_t)li] * ctx * HD, (uint32_t)((pos_ / (int)cratio) * (int)cratio)
                };
                ds41_dispatch(vk, cb, p_ds41_compressor_, cpc, 40, 1u);
            }

            // MLA Q/KV norm + Adjacent-pair RoPE + KC FP16 store
            {
                uint32_t pc[9] = {
                    off_q, off_kv, D.kv_a_norm, layer_rope_wf,
                    (uint32_t)D.kv_slot, ctx, fbits(base_scale), fbits(q_mscale),
                    getenv("AULTRAI_KV_NORM_NOPE") ? 1u : 0u
                };
                ds41_dispatch(vk, cb, p_ds41_mla_qkv_, pc, 36, 65u);
            }

            // Lightning Indexer on global sparse-attention layers
            const uint32_t idx_dyn_off = 64u;
            uint32_t attn_mode = 0u;
            uint32_t attn_win  = is_global ? 0u : swa_win;
            const bool has_idx = D.is_index_source &&
                                 D.idx_qb_wf != UINT32_MAX &&
                                 D.idx_proj_wf != UINT32_MAX;
            if (has_idx && getenv("AULTRAI_DS41_IDX")) { // legacy raw-token indexer, off until ported to compressed positions
                const bool writes_k_idx = (D.idx_k_wf != UINT32_MAX && D.idx_knorm_wf != UINT32_MAX);
                if (writes_k_idx) last_idx_k_slot = (uint32_t)D.kv_slot;
                uint32_t read_idx_slot = last_idx_k_slot;
                if (!writes_k_idx && cfg.ds41.candidate_source_layer >= 0 &&
                    cfg.ds41.candidate_source_layer < layers_loaded_) {
                    read_idx_slot = (uint32_t)layers_[(size_t)cfg.ds41.candidate_source_layer].ds41.kv_slot;
                }
                const float idx_nh = std::sqrt((float)std::max(1, cfg.ds41.index_n_heads));
                const float idx_hd = std::sqrt((float)std::max(1, cfg.ds41.index_head_dim));
                float wsc = (1.0f / idx_nh) * (1.0f / idx_hd) * yarn_mscale;
                if (const char* iv = getenv("AULTRAI_IDX_SCALE")) { // A/B
                    const int v = atoi(iv);
                    if (v == 1) wsc = 1.0f;
                    else if (v == 2) wsc = (1.0f / idx_hd) * yarn_mscale;
                    else if (v == 3) wsc = (1.0f / idx_nh) * yarn_mscale;
                }
                uint32_t pc0[12] = {
                    0u, off_xb, off_qa, off_kv, off_idx,
                    D.idx_k_wf, D.idx_qb_wf, D.idx_proj_wf, D.idx_knorm_wf, layer_rope_wf,
                    (((uint32_t)D.kv_slot) << 24u) | (ctx & 0xFFFFFFu), fbits(wsc)
                };
                ds41_dispatch(vk, cb, p_ds41_indexer_, pc0, 48, 33u);

                const uint32_t topk_idx = (cfg.ds41.index_topk > 0) ? (uint32_t)cfg.ds41.index_topk : 512u;
                uint32_t pc1[12] = {
                    1u, topk_idx, read_idx_slot, ctx, off_idx,
                    idx_dyn_off, 0, 0, 0, 0, 0, 0
                };
                ds41_dispatch(vk, cb, p_ds41_indexer_, pc1, 48, 1u);
                attn_mode = 1u;
            }

            // Absorbed MLA Attention -> off_attn [64 * 512 = 32768]
            {
                uint32_t pc[11] = {
                    off_q, off_attn, kv_read_slot, ctx,
                    attn_win, attn_mode, idx_dyn_off, D.attn_sinks, layer_rope_wf,
                    comp_slot_of[(size_t)li], (cratio > 0u) ? (uint32_t)((pos_ + 1) / (int)cratio) : 0u
                };
                ds41_dispatch(vk, cb, p_ds41_mla_attn_, pc, 44, nh);
            }

            // Grouped o_lora: 8 groups of [4096 -> 1024] then o_b [8192 -> 5120]
            const uint32_t o_groups = (uint32_t)std::max(1, cfg.ds41.o_groups);
            const uint32_t o_rank   = (uint32_t)std::max(1, cfg.ds41.o_lora_rank);
            const uint32_t g_in     = (nh * 512u) / o_groups; // 4096
            const uint64_t oa_rbytes = ds41_fmt_row_bytes(D.fmt_o_a, g_in);
            const uint64_t oa_sbytes = ds41_fmt_scale_bytes(D.fmt_o_a, g_in);
            for (uint32_t g = 0; g < o_groups; g++) {
                emit_quant(cb, off_attn + g * g_in, g_in);
                const uint64_t g_qoff = D.o_a_q + (uint64_t)g * (uint64_t)o_rank * oa_rbytes;
                const uint64_t g_soff = D.o_a_s + (uint64_t)g * (uint64_t)o_rank * oa_sbytes;
                emit_gemv(cb, g_qoff, g_soff, D.fmt_o_a, g_in, o_rank, off_oa + g * o_rank, 0);
            }
            emit_quant(cb, off_oa, o_groups * o_rank);
            emit_gemv(cb, D.o_b_q, D.o_b_s, D.fmt_o_b, o_groups * o_rank, E, off_res, 0);

            // mHC post-attn combine
            {
                uint32_t pc[8] = {off_hc, off_res, off_coeffA, E, 1u, 0, 0, 0};
                ds41_dispatch(vk, cb, p_ds41_mhc_apply_, pc, 32, (E + 255u) / 256u);
            }

            // mHC prep (FFN): writes B, collapses with this layer's attention pre-mix
            {
                uint32_t pc[9] = {
                    off_hc, off_x, off_coeffB,
                    D.hc_ffn_fn, D.hc_ffn_base, D.hc_ffn_scale,
                    E, sink_iters, off_coeffA
                };
                ds41_dispatch(vk, cb, p_ds41_mhc_prep_, pc, 36, 1u);
            }
            // RMSNorm(x) -> xb
            emit_rms(cb, off_x, D.ffn_norm, off_xb, E);

            // MoE Router (F32 sqrtsoftplus + exp_probs_b -> dyn[16..16+2*topk-1])
            {
                uint32_t pc[9] = {
                    off_xb, D.rt_wf, D.exp_b_wf, off_m_log,
                    E, nexp, topk, fbits(cfg.expert_weights_scale),
                    (uint32_t)std::max(0, (getenv("AULTRAI_ROUTE_MODE") ? atoi(getenv("AULTRAI_ROUTE_MODE")) : 0))
                };
                ds41_dispatch(vk, cb, p_ds41_moe_route_, pc, 36, 1u);
            }

            vk.end(cb);
            vk.submit(cb);
            vk.wait();
            vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cb);
            if (dbg_all || li == 0 || li + 1 == layers_loaded_) {
                dbg_dump("xb-attn", off_xb, E);
                dbg_dump("coeff-A", off_coeffA, 24);
                dbg_dump("coeff-B", off_coeffB, 24);
                dbg_dump("q", off_q, 64);
                dbg_dump("q-full", off_q, nh * HD);
                for (uint32_t hh : {0u, 55u, 56u, 60u, 63u}) {
                    char tg[32];
                    snprintf(tg, sizeof(tg), "q-h%u", hh);
                    dbg_dump(tg, off_q + hh * HD, HD);
                }
                dbg_dump("qa-full", off_qa, qlr);
                {
                    const uint32_t sb_row = 1280u / 256u;
                    const uint64_t rb = (uint64_t)sb_row * 176u;
                    dbg_wq("q_b-r0", D.q_b_q, (uint32_t)(sb_row * 11u));
                    dbg_wq("q_b-r32255", D.q_b_q + 32255ull * rb, (uint32_t)(sb_row * 11u));
                    dbg_wq("q_b-r32256", D.q_b_q + 32256ull * rb, (uint32_t)(sb_row * 11u));
                    dbg_wq("q_b-r32767", D.q_b_q + 32767ull * rb, (uint32_t)(sb_row * 11u));
                }
                dbg_dump("kv", off_kv, HD);
                dbg_dump("attn", off_attn, 64);
                dbg_dump("attn-full", off_attn, nh * 512u);
                for (uint32_t g = 0; g < 8u; g++) {
                    char tg[32];
                    snprintf(tg, sizeof(tg), "oa-g%u", g);
                    dbg_dump(tg, off_oa + g * 1024u, 1024u);
                }
                dbg_dump("oa-full", off_oa, 8192);
                dbg_dump("res-a", off_res, E);
                dbg_dump("hc-a", off_hc, 4u * E);
                dbg_dump("xb-ffn", off_xb, E);
                dbg_dump("mlog", off_m_log, 8);
            }
        }

        // --- Host Bridge: Read top-k expert IDs & stage into GPU slot pool ---
        vk.invalidate_range(dyn_, 16u * 4u, (uint64_t)topk * 8u);
        uint32_t experts[16];
        for (uint32_t j = 0; j < topk; j++) experts[j] = dyn[16u + 2u * j];

        Ds41GpuSlotInfo slots[16];
        const double t_stage0 = now_ms();
        ds41_stream_.stage_layer_experts(li, experts, (int)topk, slots);
        s_stage_ms += now_ms() - t_stage0;
        if (dbg && (li == 0 || li + 1 == layers_loaded_)) {
            std::string ex;
            for (uint32_t j = 0; j < topk; j++)
                ex += std::to_string(experts[j]) + "(slot " + std::to_string(slots[j].slot) + ") ";
            logi("[dbg] layer %d experts: %s", li, ex.c_str());
        }
        const uint64_t sb = ds41_stream_.slot_bytes();
        for (uint32_t j = 0; j < topk; j++) {
            vk.flush_range(ds41_slots_, (uint64_t)slots[j].slot * sb, sb);
            dyn[32u + j] = slots[j].ge_uvec_off;
            dyn[40u + j] = slots[j].ue_uvec_off;
            dyn[48u + j] = slots[j].de_uvec_off;
        }
        vk.flush_range(dyn_, 32u * 4u, 24u * 4u);

        // --- Phase B: Routed MoE (exact per-matrix format & per-slot weights) + Shared Expert ---
        {
            const Ds41ExpertLoc& loc = ds41_stream_.layer_loc(li);
            VkPipeline p_ge = slot_moe_pipe(loc.fmt_ge);
            VkPipeline p_ue = slot_moe_pipe(loc.fmt_ue);
            VkPipeline p_de = slot_moe_pipe(loc.fmt_de);
            const float clamp_exp = (li < (int)cfg.ds41.swiglu_clamp_exp.size())
                                        ? cfg.ds41.swiglu_clamp_exp[(size_t)li] : 0.0f;
            const float clamp_shexp = (li < (int)cfg.ds41.swiglu_clamp_shexp.size())
                                          ? cfg.ds41.swiglu_clamp_shexp[(size_t)li] : 0.0f;

            VkCommandBuffer cb = vk.begin(true);

            emit_quant(cb, off_xb, E);

            // Routed Gate (dyn[32 + slot]) & Up (dyn[40 + slot]) -> per-slot out
            {
                uint32_t pc_g[8] = {32u, E, nff, off_m_gu, topk, (4u | 8u), 0u, 0u};
                ds41_dispatch(vk, cb, p_ge, pc_g, 32, (nff + 3u) / 4u);

                uint32_t pc_u[8] = {40u, E, nff, off_m_up, topk, (4u | 8u), 0u, 0u};
                ds41_dispatch(vk, cb, p_ue, pc_u, 32, (nff + 3u) / 4u);
            }

            // Clamped SwiGLU on [topk * nff]
            {
                uint32_t pc[8] = {off_m_gu, off_m_up, off_m_gu, topk * nff, fbits(clamp_exp), 0, 0, 0};
                ds41_dispatch(vk, cb, p_ds41_swiglu_clamp_, pc, 32, (topk * nff + 255u) / 256u);
            }

            // Quantize [topk * nff] -> Routed Down (dyn[48 + slot], per-slot weight & aq/asc) -> off_res
            emit_quant(cb, off_m_gu, topk * nff);
            {
                uint32_t pc_d[8] = {48u, nff, E, off_res, topk, (2u | 8u | 16u), 0u, 0u};
                ds41_dispatch(vk, cb, p_de, pc_d, 32, (E + 3u) / 4u);
            }

            // Shared Expert: gate + up -> clamped SwiGLU -> down (+= off_res)
            emit_quant(cb, off_xb, E);
            emit_gemv(cb, D.she_q, D.she_s, D.fmt_she, E, nsh, off_shg, 0);
            emit_gemv(cb, D.shu_q, D.shu_s, D.fmt_shu, E, nsh, off_shu, 0);
            {
                uint32_t pc[8] = {off_shg, off_shu, off_shg, nsh, fbits(clamp_shexp), 0, 0, 0};
                ds41_dispatch(vk, cb, p_ds41_swiglu_clamp_, pc, 32, (nsh + 255u) / 256u);
            }
            emit_quant(cb, off_shg, nsh);
            emit_gemv(cb, D.shd_q, D.shd_s, D.fmt_shd, nsh, E, off_res, 1);

            // mHC post-FFN combine
            {
                uint32_t pc[8] = {off_hc, off_res, off_coeffB, E, 1u, 0, 0, 0};
                ds41_dispatch(vk, cb, p_ds41_mhc_apply_, pc, 32, (E + 255u) / 256u);
            }

            vk.end(cb);
            vk.submit(cb);
            vk.wait();
            vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cb);
            if (dbg_all || li == 0 || li + 1 == layers_loaded_) {
                dbg_dump("res-moe", off_res, E);
                dbg_dump("gu", off_m_gu, topk * nff);
                dbg_dump("hc-b", off_hc, 4u * E);
            }
        }
    }

    dbg_layer = -1;

    // 5) Final collapse (weighted by the last FFN's pre-mix) + output_norm + lm_head + CPU argmax
    if (need_logits) {
        VkCommandBuffer cb = vk.begin(true);
        {
            uint32_t pc[8] = {off_hc, off_x, off_coeffB, E, 3u, 0, 0, 0};
            ds41_dispatch(vk, cb, p_ds41_mhc_apply_, pc, 32, (E + 255u) / 256u);
        }
        emit_rms(cb, off_x, out_norm_, off_xb, E);
        emit_quant(cb, off_xb, E);
        emit_gemv(cb, head_q_, head_s_, head_fmt_, E, (uint32_t)n_vocab_, act_off_.LOGITS, 0);
        vk.end(cb);
        vk.submit(cb);
        vk.wait();
        vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cb);
        dbg_dump("x-final", off_x, E);
        dbg_dump("xb-final", off_xb, E);
        dbg_dump("logits", act_off_.LOGITS, 16);

        vk.invalidate_range(act_, (uint64_t)act_off_.LOGITS * 4, (size_t)n_vocab_ * 4);
        const float* lg = (const float*)act_.ptr + act_off_.LOGITS;
        if (dbg) {
            uint32_t bad = 0;
            float mn = 1e30f, mx = -1e30f;
            for (int i = 0; i < n_vocab_; i++) {
                if (!std::isfinite(lg[i])) { bad++; continue; }
                mn = std::min(mn, lg[i]);
                mx = std::max(mx, lg[i]);
            }
            logi("[dbg] logits-full  n %d | min %+.4f max %+.4f bad %u", n_vocab_, mn, mx, bad);
        }
        int best = 0;
        float best_v = lg[0];
        for (int i = 1; i < n_vocab_; i++) {
            if (lg[i] > best_v) { best_v = lg[i]; best = i; }
        }
        dyn[8] = (uint32_t)best;
        vk.flush_range(dyn_, 8u * 4u, 4u);
    }

    gpu_ms_last_ = now_ms() - t0;
    if (getenv("AULTRAI_DS41_TIMING")) {
        logi("[ds41] pos %d: %.1f ms total, %.1f ms expert staging (%.0f%%)",
             (int)pos_, gpu_ms_last_, s_stage_ms,
             gpu_ms_last_ > 0.0 ? 100.0 * s_stage_ms / gpu_ms_last_ : 0.0);
        s_stage_ms = 0.0;
    }
    pos_++;
    rope_pos_++;
}

} // namespace aul
