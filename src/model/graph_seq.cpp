// Single-token (legacy decode) graph. Kept behind AULTRAI_DECODE_SEQ
// for A/B against the batched-M=1 graph - numerics differ (T-071).
#include "model.h"
#include "model/internal.h"
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace aul {
void Engine::build_graph(bool with_head) {
    const int E = cfg.n_embd, F = cfg.n_ff, HD = cfg.head_dim;
    const int q_rows = cfg.n_heads * HD, k_rows = cfg.n_kv_heads * HD;
    const bool q35 = caps_.hybrid;
    const int qkv_rows = q35 ? (2 * q_rows + 2 * k_rows) : (q_rows + 2 * k_rows);
    const int ssm_ch = q35 ? (2 * cfg.ssm_group * cfg.ssm_state + cfg.ssm_dt_rank * cfg.ssm_state) : 0;
    // Granite explicit QK scale; 0 = the kernel's 1/sqrt(head_dim) default.
    uint32_t attn_scale_bits = 0;
    if (cfg.attn_scale > 0.0f) memcpy(&attn_scale_bits, &cfg.attn_scale, 4);

    VkCommandBuffer cb_ = vk.begin(false);
    if (with_head) cmd_ = cb_; else cmd_nohead_ = cb_;
    prof_idx_ = 0;
    prof_labels_.clear();
    if (profile_) vkCmdResetQueryPool(cb_, vk.qpool, 0, 8192);

    bool prof = profile_;
    auto dispatch_l = [&](VkPipeline p, uint32_t gx, const PC& pc, const char* label,
                          uint32_t gy = 1u) {
        bool rec = prof && (prof_idx_ + 2 <= 8190);
        if (rec)
            vkCmdWriteTimestamp(cb_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk.qpool, prof_idx_);
        vkCmdBindPipeline(cb_, VK_PIPELINE_BIND_POINT_COMPUTE, p);
        vkCmdBindDescriptorSets(cb_, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0, nullptr);
        vkCmdPushConstants(cb_, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t)sizeof(PC), pc.u);
        vkCmdDispatch(cb_, gx, gy, 1);
        if (rec) {
            vkCmdWriteTimestamp(cb_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk.qpool, prof_idx_ + 1);
            prof_labels_.push_back(label);
            prof_idx_ += 2;
        }
        if (!nobarrier_) vk.barrier(cb_);
    };
    auto dispatch = [&](VkPipeline p, uint32_t gx, const PC& pc, const char* label = "?") {
        dispatch_l(p, gx, pc, label);
    };
    auto gemv_impl = [&](uint64_t wq_off, uint64_t ws_off, uint32_t rows, uint32_t cols,
                         uint32_t out_off, int fmt, bool accumulate) {
        PC pc{};
        pc.u[0] = (uint32_t)(wq_off / 16);
        if (getenv("AULTRAI_CHECK_GRAPH")) graph_used_[wq_off] = rows;
        if (fmt == 14) {
            pc.u[1] = out_off;
            pc.u[2] = cols;
            pc.u[3] = rows;
            pc.u[4] = accumulate ? 1u : 0u;
            pc.u[5] = (uint32_t)(ws_off / 2);
            if (p_gemv_iq2xxs_c66_acc64_ != VK_NULL_HANDLE && getenv("AULTRAI_IQ2_ACC64"))
                dispatch_l(p_gemv_iq2xxs_c66_acc64_, (rows + 3u) / 4u, pc, "gemv_iq2xxs_c66_acc64");
            else
                dispatch_l(p_gemv_iq2xxs_c66_, (rows + 15u) / 16u, pc, "gemv_iq2xxs_c66");
            return;
        }
        if (fmt) {
            pc.u[1] = out_off;
            pc.u[2] = cols;
            pc.u[3] = rows;
            pc.u[4] = accumulate ? 1u : 0u;
            if (fmt == 4) pc.u[5] = (uint32_t)(ws_off / 2);
            static const char* fnames[] = {"gemv_q8", "gemv_q4k", "gemv_q5k", "gemv_iq3s", "gemv_q6k",
                                           "gemv_iq4xs", "gemv_iq3xxs", "gemv_iq2xxs", "gemv_iq2xs", "gemv_iq2s",
                                           "gemv_q2k", "gemv_iq1s", "gemv_iq1m"};
            dispatch_l(gemv_pipe((uint8_t)fmt), (rows + 3) / 4, pc, fnames[fmt >= 0 && fmt < 13 ? fmt : 4]);
            return;
        }
        pc.u[1] = (uint32_t)(ws_off / 2);
        pc.u[2] = 0;                       // activation quants offset (uvec4)
        pc.u[3] = 0;                       // activation scales offset (f16)
        pc.u[4] = cols;
        pc.u[5] = out_off;
        pc.u[6] = rows;
        pc.u[7] = accumulate ? 1u : 0u;
        dispatch_l(p_gemv_, (rows + 3) / 4, pc, "gemv_q8");
    };
    auto gemv = [&](uint64_t wq_off, uint64_t ws_off, uint32_t rows, uint32_t cols, uint32_t out_off,
                    int fmt) { gemv_impl(wq_off, ws_off, rows, cols, out_off, fmt, false); };
    auto gemv_add = [&](uint64_t wq_off, uint64_t ws_off, uint32_t rows, uint32_t cols,
                        uint32_t out_off, int fmt) {
        gemv_impl(wq_off, ws_off, rows, cols, out_off, fmt, true);
    };
    auto quantize = [&](uint32_t src_off, uint32_t n) {
        PC pc{};
        pc.u[0] = src_off;
        pc.u[1] = 0;
        pc.u[2] = 0;
        pc.u[3] = n;
        pc.u[4] = 0; // block sums -> asum[0]
        dispatch(p_quant_, n / 64, pc, "quantize");
    };
    auto rmsnorm = [&](uint32_t in_off, uint32_t out_off, uint32_t w_off, uint32_t n, uint32_t rows) {
        PC pc{};
        pc.u[0] = in_off;
        pc.u[1] = out_off;
        pc.u[2] = w_off;
        pc.u[3] = n;
        pc.u[4] = rows;
        memcpy(&pc.u[5], &cfg.rms_eps, 4);
        dispatch(p_rms_, rows, pc, "rmsnorm");
    };
    // Same shader with an explicit epsilon (Muse's sandwich post norms).
    auto rmsnorm_eps = [&](uint32_t in_off, uint32_t out_off, uint32_t w_off, uint32_t n,
                           float eps) {
        PC pc{};
        pc.u[0] = in_off;
        pc.u[1] = out_off;
        pc.u[2] = w_off;
        pc.u[3] = n;
        pc.u[4] = 1;
        memcpy(&pc.u[5], &eps, 4);
        dispatch(p_rms_, 1, pc, "post_rmsnorm");
    };
    auto rope = [&](uint32_t q_off, uint32_t k_off) {
        PC pc{};
        pc.u[0] = q_off;
        pc.u[1] = k_off;
        pc.u[2] = (uint32_t)cfg.n_heads;
        pc.u[3] = (uint32_t)cfg.n_kv_heads;
        pc.u[4] = (uint32_t)HD;
        pc.u[5] = invfreq_off_;
        if (mrope_) {
            pc.u[6] = (uint32_t)cfg.n_rot;
            memcpy(&pc.u[7], &cfg.rope_theta, 4);
            dispatch(p_rope_md_, (uint32_t)(cfg.n_heads + cfg.n_kv_heads), pc, "rope mrope");
        } else {
            pc.u[6] = (uint32_t)cfg.n_rot;
            dispatch(caps_.rope_norm ? p_rope_norm_ : p_rope_,
                     (uint32_t)(cfg.n_heads + cfg.n_kv_heads), pc, "rope");
        }
    };
    auto split_qg = [&](uint32_t src, uint32_t q, uint32_t g, uint32_t ntok, uint32_t src_stride) {
        PC pc{};
        pc.u[0] = src;
        pc.u[1] = q;
        pc.u[2] = g;
        pc.u[3] = (uint32_t)cfg.n_heads;
        pc.u[4] = (uint32_t)HD;
        pc.u[5] = src_stride;
        pc.u[6] = (uint32_t)q_rows;
        dispatch(p_split_, ntok * (uint32_t)cfg.n_heads, pc, "split_qg");
    };
    auto apply_gate = [&](uint32_t out, uint32_t g, uint32_t n) {
        PC pc{};
        pc.u[0] = out;
        pc.u[1] = g;
        pc.u[2] = n;
        dispatch(p_attn_gate_, (n + 255) / 256, pc, "attn_gate");
    };
    auto ssm_prep = [&](const Layer& L, uint32_t ntok) {
        PC pc{};
        pc.u[0] = act_off_.SAB;
        pc.u[1] = L.ssm_a;
        pc.u[2] = L.ssm_dt;
        pc.u[3] = (uint32_t)cfg.ssm_dt_rank;
        pc.u[4] = ntok;
        dispatch(p_ssm_prep_, (ntok * (uint32_t)cfg.ssm_dt_rank + 255) / 256, pc, "ssm_prep");
    };
    auto ssm_conv = [&](uint32_t src, uint32_t dst, const Layer& L, uint32_t ntok) {
        PC pc{};
        pc.u[0] = src;
        pc.u[1] = dst;
        pc.u[2] = L.ssm_conv;
        pc.u[3] = L.cst;
        pc.u[4] = (uint32_t)ssm_ch;
        pc.u[5] = ntok;
        pc.u[6] = (uint32_t)cfg.ssm_conv;
        dispatch(p_ssm_conv_, ((uint32_t)ssm_ch + 255) / 256, pc, "ssm_conv");
    };
    auto ssm_scan = [&](uint32_t src, uint32_t dst, const Layer& L, uint32_t ntok) {
        PC pc{};
        pc.u[0] = src;
        pc.u[1] = dst;
        pc.u[2] = act_off_.SAB;
        pc.u[3] = L.sst;
        pc.u[4] = ntok;
        pc.u[5] = (uint32_t)cfg.ssm_dt_rank;
        pc.u[6] = (uint32_t)cfg.ssm_state;
        // low 16 bits: n_k_heads, bit 16: q/k heads are repeated (not cycled)
        pc.u[7] = (uint32_t)cfg.ssm_group | (caps_.ssm_qk_repeat ? 0x10000u : 0u);
        dispatch(p_ssm_scan_, (uint32_t)cfg.ssm_dt_rank * (((uint32_t)cfg.ssm_state + 3) / 4), pc, "ssm_scan");
    };
    auto ssm_norm = [&](uint32_t o, uint32_t z, const Layer& L, uint32_t ntok) {
        PC pc{};
        pc.u[0] = o;
        pc.u[1] = z;
        pc.u[2] = L.ssm_norm;
        pc.u[3] = ntok;
        pc.u[4] = (uint32_t)cfg.ssm_dt_rank;
        pc.u[5] = (uint32_t)cfg.ssm_state;
        memcpy(&pc.u[6], &cfg.rms_eps, 4);
        dispatch(p_ssm_norm_, ntok * (uint32_t)cfg.ssm_dt_rank, pc, "ssm_norm");
    };
    // LFM2 shortconv (seq/decode graph)
    auto shortconv = [&](const Layer& L, uint32_t ntok) {
        PC pc{};
        pc.u[0] = act_off_.SC_IN;
        pc.u[1] = act_off_.SC_OUT;
        pc.u[2] = L.sc_w;
        pc.u[3] = act_off_.SC_STATE + L.cst;
        pc.u[4] = ntok;
        pc.u[5] = (uint32_t)E;
        pc.u[6] = (uint32_t)cfg.shortconv;
        dispatch(p_shortconv_, ((uint32_t)E + 255u) / 256u, pc, "shortconv");
    };

    int n_layers = layers_loaded_;
    for (int i = 0; i < n_layers; i++) {
        const Layer& L = layers_[(size_t)i];
        rmsnorm(act_off_.X, act_off_.XB, L.attn_norm, (uint32_t)E, 1);
        quantize(act_off_.XB, (uint32_t)E);
        if (L.is_ssm) {
            gemv(L.qkv_q, L.qkv_s, (uint32_t)ssm_ch, (uint32_t)E, act_off_.SQKV, L.fmt_qkv);
            gemv(L.ag_q, L.ag_s, (uint32_t)cfg.ssm_inner, (uint32_t)E, act_off_.SGATE, L.fmt_ag);
            if (L.fmt_al == 0 && L.fmt_be == 0) {
                // alpha and beta are two Q8_0 matrices appended back-to-back
                gemv(L.al_q, L.al_s, (uint32_t)(2 * cfg.ssm_dt_rank), (uint32_t)E, act_off_.SAB, false);
            } else {
                gemv(L.al_q, L.al_s, (uint32_t)cfg.ssm_dt_rank, (uint32_t)E, act_off_.SAB,
                     L.fmt_al);
                gemv(L.be_q, L.be_s, (uint32_t)cfg.ssm_dt_rank, (uint32_t)E,
                     act_off_.SAB + (uint32_t)cfg.ssm_dt_rank, L.fmt_be);
            }
            ssm_prep(L, 1);
            ssm_conv(act_off_.SQKV, act_off_.SCONV, L, 1);
            ssm_scan(act_off_.SCONV, act_off_.SOUT, L, 1);
            ssm_norm(act_off_.SOUT, act_off_.SGATE, L, 1);
            quantize(act_off_.SOUT, (uint32_t)cfg.ssm_inner);
            gemv_add(L.so_q, L.so_s, (uint32_t)E, (uint32_t)cfg.ssm_inner, act_off_.X, L.fmt_so);
        } else if (L.is_conv) {
            // LFM2 shortconv layer
            gemv(L.sc_q, L.sc_s, 3u * (uint32_t)E, (uint32_t)E, act_off_.SC_IN, L.fmt_sc);
            shortconv(L, 1);
            quantize(act_off_.SC_OUT, (uint32_t)E);
            gemv_add(L.so2_q, L.so2_s, (uint32_t)E, (uint32_t)E, act_off_.X, L.fmt_so2);
        } else {
            // qwen3 dense fuses q/k/v into one blob and runs a single GEMV;
            // qwen35 and qwen3moe keep them separate (own quant formats).
            if ((cfg.n_expert || caps_.sep_qkv) && !q35) {
                gemv(L.qkv_q, L.qkv_s, (uint32_t)q_rows, (uint32_t)E, act_off_.QKV, L.fmt_qkv);
                gemv(L.k_q, L.k_s, (uint32_t)k_rows, (uint32_t)E,
                     act_off_.QKV + (uint32_t)q_rows, L.fmt_k);
                gemv(L.v_q, L.v_s, (uint32_t)k_rows, (uint32_t)E,
                     act_off_.QKV + (uint32_t)(q_rows + k_rows), L.fmt_v);
            } else if (q35) {
                gemv(L.qkv_q, L.qkv_s, (uint32_t)(2 * q_rows), (uint32_t)E, act_off_.QKV,
                     L.fmt_qkv);
                gemv(L.k_q, L.k_s, (uint32_t)k_rows, (uint32_t)E, act_off_.QKV + (uint32_t)(2 * q_rows),
                     L.fmt_k);
                gemv(L.v_q, L.v_s, (uint32_t)k_rows, (uint32_t)E,
                     act_off_.QKV + (uint32_t)(2 * q_rows + k_rows), L.fmt_v);
            } else {
                gemv(L.qkv_q, L.qkv_s, (uint32_t)qkv_rows, (uint32_t)E, act_off_.QKV, L.fmt_qkv);
            }
            if (caps_.gated_attn)
                gemv(L.ag_q, L.ag_s, (uint32_t)q_rows, (uint32_t)E, act_off_.GATE, L.fmt_ag);
            if (caps_.qkv_bias) { // qwen2: y = W x + b before norm/rope
                PC pc{};
                pc.u[0] = act_off_.QKV;
                pc.u[1] = L.qkv_bias;
                pc.u[2] = (uint32_t)qkv_rows;
                pc.u[3] = (uint32_t)qkv_rows;
                pc.u[4] = 1;
                dispatch(p_bias_add_, ((uint32_t)qkv_rows + 255u) / 256u, pc, "qkv_bias");
            }
            uint32_t qsrc = act_off_.QKV, ksrc = act_off_.QKV + (uint32_t)q_rows;
            uint32_t vsrc = ksrc + (uint32_t)k_rows;
            if (q35) {
                split_qg(act_off_.QKV, act_off_.Q, act_off_.GATE, 1, (uint32_t)qkv_rows);
                qsrc = act_off_.Q;
                ksrc = act_off_.QKV + (uint32_t)(2 * q_rows);
                vsrc = ksrc + (uint32_t)k_rows;
            }
            if (!caps_.no_qk_norm) {
                rmsnorm(qsrc, qsrc, L.q_norm, (uint32_t)HD, (uint32_t)cfg.n_heads);
                rmsnorm(ksrc, ksrc, L.k_norm, (uint32_t)HD, (uint32_t)cfg.n_kv_heads);
            }
            if (L.has_rope) rope(qsrc, ksrc);
            {
                PC pc{};
                pc.u[0] = ksrc;
                pc.u[1] = vsrc;
                pc.u[2] = (uint32_t)L.kv_slot;
                pc.u[3] = (uint32_t)cfg.n_kv_heads;
                pc.u[4] = (uint32_t)HD;
                pc.u[5] = (uint32_t)cfg.ctx;
                dispatch(p_kvstore_, ((uint32_t)(cfg.n_kv_heads * HD) + 255) / 256, pc, "kvstore");
            }
            {
                PC pc{};
                pc.u[0] = qsrc;
                pc.u[1] = act_off_.ATTN;
                pc.u[2] = (uint32_t)L.kv_slot;
                pc.u[3] = (uint32_t)cfg.n_heads;
                pc.u[4] = (uint32_t)cfg.n_kv_heads;
                pc.u[5] = (uint32_t)HD;
                pc.u[6] = (uint32_t)cfg.ctx;
                pc.u[8] = L.attn_sinks;
                pc.u[9] = L.sliding ? (uint32_t)cfg.sliding_window : 0u;
                pc.u[7] = attn_scale_bits; // Granite explicit QK scale (0 = default)
                dispatch(p_attn_, (uint32_t)cfg.n_heads, pc, "attn");
            }
            if (q35 || caps_.gated_attn)
                apply_gate(act_off_.ATTN, act_off_.GATE, (uint32_t)q_rows);
            quantize(act_off_.ATTN, (uint32_t)q_rows);
            if (caps_.sandwich_norm) {
                gemv(L.wo_q, L.wo_s, (uint32_t)E, (uint32_t)q_rows, act_off_.RES, L.fmt_wo);
                rmsnorm_eps(act_off_.RES, act_off_.RES, L.post_attn_norm, (uint32_t)E,
                            cfg.post_rms_eps);
                PC addp{};
                addp.u[0] = act_off_.X;
                addp.u[1] = act_off_.RES;
                addp.u[2] = (uint32_t)E;
                dispatch(p_add_, ((uint32_t)E + 255) / 256, addp, "post_attn_add");
            } else if (arch_ == "granite" && cfg.res_scale != 1.0f) {
                // Granite: residual + attn_out * residual_multiplier.
                gemv(L.wo_q, L.wo_s, (uint32_t)E, (uint32_t)q_rows, act_off_.RES, L.fmt_wo);
                PC addp{};
                addp.u[0] = act_off_.X;
                addp.u[1] = act_off_.RES;
                addp.u[2] = (uint32_t)E;
                addp.u[3] = (uint32_t)E;
                addp.u[4] = (uint32_t)E;
                float rs = cfg.res_scale;
                memcpy(&addp.u[6], &rs, 4);
                dispatch(p_add_b_, ((uint32_t)E + 255) / 256, addp, "post_attn_add_scaled");
            } else {
                gemv_add(L.wo_q, L.wo_s, (uint32_t)E, (uint32_t)q_rows, act_off_.X, L.fmt_wo);
            }
        }
        rmsnorm(act_off_.X, act_off_.XB, L.ffn_norm, (uint32_t)E, 1);
        quantize(act_off_.XB, (uint32_t)E);
        const bool dbg_moe = L.is_moe && i == 0 && getenv("AULTRAI_DUMP_DEEP") != nullptr;
        auto dbg_copy = [&](uint32_t src, uint32_t dst, uint32_t n) {
            PC pc{};
            pc.u[0] = src;
            pc.u[1] = dst;
            pc.u[2] = n;
            dispatch(p_copyf_, (n + 255) / 256, pc, "dbg_copy");
        };
        if (dbg_moe) {
            dbg_copy(act_off_.X, act_off_.MOE_DBG, (uint32_t)E);                    // pre-FFN X
            dbg_copy(act_off_.XB, act_off_.MOE_DBG + (uint32_t)E, (uint32_t)E);     // ffn-normed XB
        }
        if (L.is_moe) {
            if (getenv("AULTRAI_SKIP_MOE")) { /* debug bisect: skip the FFN entirely */ }
            else {
            const uint32_t nfe = (uint32_t)cfg.n_ff_exp;
            const uint32_t nact = (uint32_t)cfg.n_expert_used * nfe;
            // Router via the SAME batched GEMM kernel in both graphs: the GEMV
            // variant and the GEMM variant disagreed by ~0.6 in the logits, which
            // selected different experts in prefill vs decode.
            { // T-071: snapshot pre-MoE residual into dead RES
                PC cp{}; cp.u[0] = act_off_.X; cp.u[1] = act_off_.RES;
                cp.u[2] = (uint32_t)cfg.n_embd;
                dispatch(p_copyf_, ((uint32_t)cfg.n_embd + 255) / 256, cp, "trace xp");
            }
            if (caps_.f32_router) {
                PC g{};
                g.u[0] = L.rt_f32;
                g.u[1] = act_off_.XB;
                g.u[2] = act_off_.MOE_LOG;
                g.u[3] = (uint32_t)cfg.n_expert;
                g.u[4] = (uint32_t)E;
                g.u[5] = (uint32_t)E;
                dispatch(p_gemv_f32_, (uint32_t)cfg.n_expert, g, "moe_router_f32");
            } else {
                PC g{};
                g.u[0] = (uint32_t)(L.rt_q / 16);
                if (L.fmt_rt) {
                    g.u[1] = act_off_.MOE_LOG;
                    g.u[2] = (uint32_t)E;
                    g.u[3] = (uint32_t)cfg.n_expert;
                    g.u[4] = (uint32_t)cfg.n_expert;
                } else { // Q8_0: its own push-constant layout
                    g.u[1] = (uint32_t)(L.rt_s / 2);
                    g.u[2] = act_off_.MOE_LOG;
                    g.u[3] = 0;
                    g.u[4] = 0;
                    g.u[5] = (uint32_t)E;
                    g.u[6] = (uint32_t)cfg.n_expert;
                    g.u[7] = (uint32_t)cfg.n_expert;
                }
                dispatch(gemm_pipe(L.fmt_rt), ((uint32_t)cfg.n_expert + 7) / 8, g,
                         "moe_router_gemm");
            }
            if (act_off_.TRACE) { // router logits of the last token (prefill==decode check)
                PC pc{};
                pc.u[0] = act_off_.MOE_LOG;
                pc.u[1] = act_off_.TRACE + (uint32_t)(cfg.n_layers + 1) * (uint32_t)E;
                pc.u[2] = (uint32_t)cfg.n_expert;
                dispatch(p_trace_x_, ((uint32_t)cfg.n_expert + 255) / 256, pc, "trace router");
            }
            {
                PC pc{};
                pc.u[0] = act_off_.MOE_LOG;
                pc.u[1] = (uint32_t)cfg.n_expert;
                pc.u[2] = (uint32_t)cfg.n_expert_used;
                pc.u[3] = (caps_.sigmoid_route ? 1u : 0u) | (L.exp_b ? 2u : 0u);
                pc.u[4] = L.exp_b;
                const float rs = cfg.expert_weights_scale;
                memcpy(&pc.u[5], &rs, 4);
                dispatch(p_moe_route_, 1, pc, "moe_route");
            }
            auto moe_gemv = [&](uint64_t q, uint64_t so, uint32_t rows, uint32_t cols, uint32_t out,
                                uint8_t fmt, uint32_t stride, uint32_t flags, const char* label) {
                PC pc{};
                pc.u[0] = (uint32_t)(q / 16);
                if (getenv("AULTRAI_CHECK_GRAPH")) graph_used_[q] = rows;
                pc.u[1] = (uint32_t)((fmt == 20 || fmt == 22) ? so / 4 : so / 2);
                pc.u[2] = cols;
                pc.u[3] = out;
                pc.u[4] = rows;
                pc.u[5] = flags;
                pc.u[6] = (uint32_t)cfg.n_expert_used;
                pc.u[7] = stride;
                if (getenv("AULTRAI_MOE_ONE") || getenv("AULTRAI_MOE_RAW")) {
                    // debug: only slot 0, no routing weight
                    pc.u[6] = 1u;
                    if (flags & 8u) pc.u[5] = flags & 3u;
                }
                VkPipeline pl = moe_pipe_decode(fmt);
                // compact kernels pack 64/min(64, (cols/256)*8) rows into a warp
                uint32_t lpr = std::min<uint32_t>(64u, (cols / 256u) * 8u);
                uint32_t rpw = lpr ? 64u / lpr : 1u;
                uint32_t wgs = (rows + 4u * rpw - 1u) / (4u * rpw);
                if ((flags & 16u) != 0u)
                    dispatch_l(pl, wgs, pc, label, (uint32_t)cfg.n_expert_used);
                else
                    dispatch_l(pl, wgs, pc, label);
            };
            // gate/up: activation is the shared XB (flags bit1 = 0)
            moe_gemv(L.ge_q, L.ge_s, nfe, (uint32_t)E, act_off_.MOE_GU, L.fmt_ge, L.ge_stride, 20u,
                     "moe gate");
            if (dbg_moe) dbg_copy(act_off_.MOE_GU, act_off_.MOE_DBG + 2u * (uint32_t)E, nact);
            moe_gemv(L.ue_q, L.ue_s, nfe, (uint32_t)E, act_off_.MOE_UP, L.fmt_ue, L.ue_stride, 20u,
                     "moe up");
            if (dbg_moe)
                dbg_copy(act_off_.MOE_UP, act_off_.MOE_DBG + 2u * (uint32_t)E + nact, nact);
            {
                PC pc{};
                pc.u[0] = act_off_.MOE_GU;
                pc.u[1] = act_off_.MOE_UP;
                pc.u[2] = nact;
                dispatch(p_swiglu_, (nact + 255) / 256, pc, "moe swiglu");
            }
            quantize(act_off_.MOE_GU, nact);
            if (dbg_moe) { // capture the quantised activation the down GEMV consumes
                const uint32_t dq = act_off_.MOE_DBG + 3u * (uint32_t)E + 2u * nact;
                PC pc{};
                pc.u[0] = 0;
                pc.u[1] = dq;
                pc.u[2] = nact / 4u;
                pc.u[3] = 0;
                dispatch(p_dbgraw_, (nact / 4u + 63) / 64, pc, "dbg aq");
                pc.u[0] = 0;
                pc.u[1] = dq + nact / 4u;
                pc.u[2] = nact / 64u;
                pc.u[3] = 1;
                dispatch(p_dbgraw_, (nact / 64u + 63) / 64, pc, "dbg asc");
            }
            // down: per-expert activation slice (flags bit1 = 1), accumulate over slots (bit0)
            if (getenv("AULTRAI_MOE_RAW")) { // debug: dump the raw slot-0 down output
                moe_gemv(L.de_q, L.de_s, (uint32_t)E, nfe,
                         act_off_.MOE_DBG + 2u * (uint32_t)E + 2u * nact, L.fmt_de, L.de_stride,
                         6u, "moe down raw");
            } else {
                moe_gemv(L.de_q, L.de_s, (uint32_t)E, nfe, act_off_.X, L.fmt_de, L.de_stride, 11u,
                         "moe down");
            }
            if (cfg.n_expert_shared && !getenv("AULTRAI_NO_SHEXP")) {
                // shared expert: out += sigmoid(w_g . x) * down(silu(gate . x) * (up . x))
                // NOTE: aq_ is a single scratch buffer and the expert down GEMV above
                // requantised it with the expert activation, so XB must be quantised
                // again or the shared expert reads the wrong activation.
                quantize(act_off_.XB, (uint32_t)E);
                const uint32_t nfs = (uint32_t)cfg.n_ff_shexp;
                if (!caps_.shexp_add) {
                    gemv(L.shg_q, L.shg_s, 1, (uint32_t)E, act_off_.MOE_SH, L.fmt_shg);
                }
                gemv(L.she_q, L.she_s, nfs, (uint32_t)E, act_off_.MOE_SHG, L.fmt_she);
                gemv(L.shu_q, L.shu_s, nfs, (uint32_t)E, act_off_.MOE_SHU, L.fmt_shu);
                {
                    PC pc{};
                    pc.u[0] = act_off_.MOE_SHG;
                    pc.u[1] = act_off_.MOE_SHU;
                    pc.u[2] = nfs;
                    dispatch(p_swiglu_, (nfs + 255) / 256, pc, "shexp swiglu");
                }
                quantize(act_off_.MOE_SHG, nfs);
                gemv(L.shd_q, L.shd_s, (uint32_t)E, nfs, act_off_.MOE_SHD, L.fmt_shd);
                if (caps_.shexp_add) {
                    PC pc{};
                    pc.u[0] = act_off_.X;
                    pc.u[1] = act_off_.MOE_SHD;
                    pc.u[2] = (uint32_t)E;
                    dispatch(p_add_, ((uint32_t)E + 255) / 256, pc, "shexp add");
                } else {
                    PC pc{};
                    pc.u[0] = act_off_.X;
                    pc.u[1] = act_off_.MOE_SHD;
                    pc.u[2] = act_off_.MOE_SH;
                    pc.u[3] = (uint32_t)E;
                    dispatch(p_shexp_, ((uint32_t)E + 63) / 64, pc, "shexp scale");
                }
            }
            if (dbg_moe && !getenv("AULTRAI_MOE_RAW"))
                dbg_copy(act_off_.X, act_off_.MOE_DBG + 2u * (uint32_t)E + 2u * nact, (uint32_t)E);
            }
        } else {
        gemv(L.gu_q, L.gu_s, (uint32_t)F, (uint32_t)E, act_off_.GU, L.fmt_gu);
        gemv(L.gu2_q, L.gu2_s, (uint32_t)F, (uint32_t)E, act_off_.UP, L.fmt_gu2);
        {
            PC pc{};
            pc.u[0] = act_off_.GU;
            pc.u[1] = act_off_.UP;
            pc.u[2] = (uint32_t)F;
            dispatch(p_swiglu_, ((uint32_t)F + 255) / 256, pc, "swiglu");
        }
        quantize(act_off_.GU, (uint32_t)F);
        if (caps_.sandwich_norm) {
            gemv(L.wd_q, L.wd_s, (uint32_t)E, (uint32_t)F, act_off_.RES, L.fmt_wd);
            rmsnorm_eps(act_off_.RES, act_off_.RES, L.post_ffn_norm, (uint32_t)E, cfg.post_rms_eps);
            PC addp{};
            addp.u[0] = act_off_.X;
            addp.u[1] = act_off_.RES;
            addp.u[2] = (uint32_t)E;
            dispatch(p_add_, ((uint32_t)E + 255) / 256, addp, "post_ffn_add");
        } else if (arch_ == "granite" && cfg.res_scale != 1.0f) {
            // Granite: residual + ffn_out * residual_multiplier.
            gemv(L.wd_q, L.wd_s, (uint32_t)E, (uint32_t)F, act_off_.RES, L.fmt_wd);
            PC addp{};
            addp.u[0] = act_off_.X;
            addp.u[1] = act_off_.RES;
            addp.u[2] = (uint32_t)E;
            addp.u[3] = (uint32_t)E;
            addp.u[4] = (uint32_t)E;
            float rs = cfg.res_scale;
            memcpy(&addp.u[6], &rs, 4);
            dispatch(p_add_b_, ((uint32_t)E + 255) / 256, addp, "post_ffn_add_scaled");
        } else {
            gemv_add(L.wd_q, L.wd_s, (uint32_t)E, (uint32_t)F, act_off_.X, L.fmt_wd);
        }
        }
        if (act_off_.TRACE) { // per-layer X for the prefill-vs-decode comparison
            PC pc{};
            pc.u[0] = act_off_.X;
            pc.u[1] = act_off_.TRACE + (uint32_t)i * (uint32_t)E;
            pc.u[2] = (uint32_t)E;
            dispatch(p_trace_x_, ((uint32_t)E + 255) / 256, pc, "trace x");
        }
        if (getenv("AULTRAI_TRACE")) {
            // debug: per-layer residual magnitude (single-token decode only)
            vk.end(cb_);
            vk.submit(cb_);
            vk.wait();
            vk.invalidate(act_);
            const float* a = (const float*)act_.ptr;
            double mx = 0; int nan = 0, inf = 0;
            for (int k = 0; k < E; k++) {
                float v = a[act_off_.X + k];
                if (!(v == v)) { nan++; continue; }
                if (v > 3e38f || v < -3e38f) { inf++; continue; }
                mx = std::max(mx, (double)std::fabs(v));
            }
            logi("[trace] blk.%02d %s max=%.4g nan=%d inf=%d", i, L.is_ssm ? "ssm" : "attn", mx, nan, inf);
            cb_ = vk.begin(true);
        }
    }

    if (with_head) {
        if ((arch_ == "muse-glimmer" || arch_ == "granite") && cfg.logit_scale != 1.0f &&
            !getenv("AULTRAI_NO_LOGIT_SCALE")) {
            PC pc{};
            pc.u[0] = act_off_.X;
            pc.u[1] = act_off_.XB;
            pc.u[2] = out_norm_;
            pc.u[3] = (uint32_t)E;
            pc.u[4] = 3; // dyn[3] == 0 in run_token
            memcpy(&pc.u[5], &cfg.rms_eps, 4);
            // Muse stores a multiplier; Granite stores logits_scaling (a divisor).
            float ls = arch_ == "granite" ? 1.0f / cfg.logit_scale : cfg.logit_scale;
            memcpy(&pc.u[6], &ls, 4);
            dispatch(p_rms_last_, 1, pc, "out_norm");
        } else {
            rmsnorm(act_off_.X, act_off_.XB, out_norm_, (uint32_t)E, 1);
        }
        quantize(act_off_.XB, (uint32_t)E);
        gemv(head_q_, head_s_, (uint32_t)cfg.n_vocab, (uint32_t)E, act_off_.LOGITS, head_fmt_);
        if (cfg.final_logit_softcap > 0.0f && !getenv("AULTRAI_NO_SOFTCAP")) {
            if (p_softcap_ == VK_NULL_HANDLE)
                fail("%s: final_logit_softcap=%.1f requires the 'softcap' shader",
                     arch_.c_str(), (double)cfg.final_logit_softcap);
            PC sc{};
            sc.u[0] = act_off_.LOGITS;
            sc.u[1] = (uint32_t)cfg.n_vocab;
            memcpy(&sc.u[2], &cfg.final_logit_softcap, 4);
            dispatch(p_softcap_, ((uint32_t)cfg.n_vocab + 255u) / 256u, sc, "softcap");
        }
        PC pc{};
        pc.u[0] = act_off_.LOGITS;
        pc.u[1] = (uint32_t)cfg.n_vocab;
        pc.u[2] = 8; // dyn[8] = argmax index
        dispatch(p_argmax_, 1, pc, "argmax");
    }

    vk.end(cb_);
    if (getenv("AULTRAI_CHECK_GRAPH")) check_graph_coverage();
    if (profile_) logi("[prof] graph dispatches %u", prof_idx_ / 2);
    if (profile_) prof_recs_.push_back({cb_, prof_idx_, prof_labels_});
}

} // namespace aul
