// Inkling-2 pass-0 decode graph (design §1.2/§1.3, §3.1).
//
// One emitter for M=1: embed -> token_embd_norm -> 24 layers (prelude 0..5,
// core 6..17 once, tail 18..23) -> output depth mix -> output_norm -> head ->
// softcap. Pass 0 has no cross-pass messages or loop repetition (INK-031); the
// kickoff/control path is therefore `inputs = mix(blocks, cur, res_query)`.
//
// Buffers use row 0 of the M=kPrefillMax arena (M1 = M=1); block banks are
// packed contiguously in BNK (one E-row per block) so mix() sees [S-1][1][E].
#include "model.h"
#include "model/internal.h"
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace aul {

void Engine::build_inkling_graph(bool with_head, int mrows) {
    (void)mrows; // M1: decode is always M=1; the M2 emitter reuses this body.
    const int E = cfg.n_embd, HD = cfg.head_dim;
    const int q_rows = cfg.n_heads * HD, k_rows = cfg.n_kv_heads * HD;
    const int nkv = cfg.n_kv_heads, nh = cfg.n_heads;
    const uint32_t ones = cfg.ink.ones_off;
    const uint32_t sconv = (uint32_t)cfg.ink.n_sconv_channels;
    const uint32_t NONE = 0xFFFFFFFFu;
    const uint32_t nrel = (uint32_t)cfg.ink.n_rel;
    const uint32_t extent = (uint32_t)cfg.ink.n_rel_extent;

    VkCommandBuffer cb_ = vk.begin(false);
    if (with_head) cmd_dec_ = cb_; else cmd_dec_nohead_ = cb_;
    // Inkling is not caps_.hybrid, so create_pipelines does not build the
    // attention-gate pipeline for it; create it once and cache it.
    if (p_attn_gate_ == VK_NULL_HANDLE) p_attn_gate_ = vk.make_pipeline("attn_gate", 32);
    const VkPipeline p_gate = p_attn_gate_;
    prof_idx_ = 0;
    prof_labels_.clear();
    if (profile_) vkCmdResetQueryPool(cb_, vk.qpool, 0, 8192);
    bool prof = profile_;

    auto dispatch_l = [&](VkPipeline p, uint32_t gx, uint32_t gy, uint32_t gz, const PC& pc,
                          const char* label) {
        if (p == VK_NULL_HANDLE) fail("inkling: pipeline '%s' is not available", label);
        bool rec = prof && (prof_idx_ + 2 <= 8190);
        if (rec) vkCmdWriteTimestamp(cb_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk.qpool, prof_idx_);
        vkCmdBindPipeline(cb_, VK_PIPELINE_BIND_POINT_COMPUTE, p);
        vkCmdBindDescriptorSets(cb_, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0,
                                nullptr);
        vkCmdPushConstants(cb_, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t)sizeof(PC), pc.u);
        vkCmdDispatch(cb_, gx, gy, gz);
        if (rec) {
            vkCmdWriteTimestamp(cb_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk.qpool, prof_idx_ + 1);
            prof_labels_.push_back(label);
            prof_idx_ += 2;
        }
        if (!nobarrier_) vk.barrier(cb_);
    };
    auto dispatch = [&](VkPipeline p, uint32_t gx, const PC& pc, const char* label) {
        dispatch_l(p, gx, 1, 1, pc, label);
    };
    auto gemv_impl = [&](uint64_t wq, uint64_t ws, uint32_t rows, uint32_t cols, uint32_t out,
                         int fmt, bool accumulate) {
        PC pc{};
        pc.u[0] = (uint32_t)(wq / 16);
        if (getenv("AULTRAI_CHECK_GRAPH")) graph_used_[wq] = rows;
        if (fmt) {
            pc.u[1] = out;
            pc.u[2] = cols;
            pc.u[3] = rows;
            pc.u[4] = accumulate ? 1u : 0u;
            if (fmt == 4) pc.u[5] = (uint32_t)(ws / 2);
            dispatch(gemv_pipe((uint8_t)fmt), (rows + 3) / 4, pc, "inkling gemv");
            return;
        }
        pc.u[1] = (uint32_t)(ws / 2);
        pc.u[2] = 0;
        pc.u[3] = 0;
        pc.u[4] = cols;
        pc.u[5] = out;
        pc.u[6] = rows;
        pc.u[7] = accumulate ? 1u : 0u;
        dispatch(p_gemv_, (rows + 3) / 4, pc, "inkling gemv_q8");
    };
    auto gemv = [&](uint64_t q, uint64_t s, uint32_t rows, uint32_t cols, uint32_t out, int fmt) {
        gemv_impl(q, s, rows, cols, out, fmt, false);
    };
    auto f32gemv = [&](uint32_t wf, uint32_t x, uint32_t out, uint32_t rows, uint32_t cols) {
        PC pc{};
        pc.u[0] = wf;
        pc.u[1] = x;
        pc.u[2] = out;
        pc.u[3] = rows;
        pc.u[4] = cols;
        pc.u[5] = cols;
        dispatch(p_gemv_f32_, rows, pc, "inkling f32 gemv");
    };
    auto quantize = [&](uint32_t src, uint32_t n) {
        PC pc{};
        pc.u[0] = src;
        pc.u[1] = 0;
        pc.u[2] = 0;
        pc.u[3] = n;
        pc.u[4] = 0;
        dispatch(p_quant_, n / 64, pc, "inkling quantize");
    };
    auto rms = [&](uint32_t in, uint32_t out, uint32_t w, uint32_t n, uint32_t rows,
                   uint32_t stride) {
        PC pc{};
        pc.u[0] = in;
        pc.u[1] = out;
        pc.u[2] = w;
        pc.u[3] = n;
        pc.u[4] = rows;
        memcpy(&pc.u[5], &cfg.rms_eps, 4);
        pc.u[6] = stride;
        dispatch(p_rms_, rows, pc, "inkling rmsnorm");
    };
    auto copyf = [&](uint32_t src, uint32_t dst, uint32_t n) {
        PC pc{};
        pc.u[0] = src;
        pc.u[1] = dst;
        pc.u[2] = n;
        dispatch(p_copyf_, (n + 255) / 256, pc, "inkling copy");
    };
    auto addf = [&](uint32_t dst, uint32_t src, uint32_t n) {
        PC pc{};
        pc.u[0] = dst;
        pc.u[1] = src;
        pc.u[2] = n;
        dispatch(p_add_, (n + 255) / 256, pc, "inkling add");
    };
    auto mixq = [&](uint32_t states, uint32_t wf_query, uint32_t cur, uint32_t out, uint32_t S,
                    uint32_t Q) {
        // mix.comp reads the learned query directly from WF; no ACT staging, so
        // every layer's query stays intact for the whole recorded graph.
        PC pc{};
        pc.u[0] = states;
        pc.u[1] = cur;
        pc.u[2] = wf_query;
        pc.u[3] = out;
        pc.u[4] = S;
        pc.u[5] = Q;
        pc.u[6] = 1; // M
        pc.u[7] = (uint32_t)E;
        const float scale = 1.0f / sqrtf((float)E);
        memcpy(&pc.u[8], &scale, 4);
        dispatch(p_mix_, Q, pc, "inkling mix");
    };
    auto ctrl = [&](uint32_t cur, uint32_t msg, uint32_t down, uint32_t gain, uint32_t forget,
                    uint32_t out) {
        // Split into three coalesced stages (2026-12-05). The single-workgroup
        // loop_ctrl read 2.36 MB of F32 controller weights with a 256 B lane
        // stride: 0.45 ms x 95 dispatches = 43 ms/token, the largest kernel item
        // in the Inkling decode profile. Fall back to it for unusual ranks.
        const uint32_t rank = (uint32_t)cfg.ink.loop_gate_rank;
        if (p_loop_norm_ != VK_NULL_HANDLE && p_loop_down_ != VK_NULL_HANDLE &&
            p_loop_apply_ != VK_NULL_HANDLE && rank > 0u && rank <= 64u) {
            const uint32_t gate_off = act_off_.LCTRL;
            const uint32_t down_off = act_off_.LCTRL + 2u * (uint32_t)E;
            const float eps = 1.0e-6f; // the reference control() uses the fixed 1e-6
            {
                PC pc{};
                pc.u[0] = cur;
                pc.u[1] = msg;
                pc.u[2] = gate_off;
                pc.u[3] = (uint32_t)E;
                memcpy(&pc.u[4], &eps, 4);
                dispatch(p_loop_norm_, 1, pc, "inkling loop norm");
            }
            {
                PC pc{};
                pc.u[0] = gate_off;
                pc.u[1] = down;
                pc.u[2] = down_off;
                pc.u[3] = (uint32_t)E;
                pc.u[4] = rank;
                dispatch(p_loop_down_, rank, pc, "inkling loop down");
            }
            {
                PC pc{};
                pc.u[0] = cur;
                pc.u[1] = msg;
                pc.u[2] = down_off;
                pc.u[3] = gain;
                pc.u[4] = forget;
                pc.u[5] = out;
                pc.u[6] = (uint32_t)E;
                pc.u[7] = rank;
                dispatch(p_loop_apply_, (uint32_t)E, pc, "inkling loop apply");
            }
            return;
        }
        PC pc{};
        pc.u[0] = cur;
        pc.u[1] = msg;
        pc.u[2] = down;
        pc.u[3] = gain;
        pc.u[4] = forget;
        pc.u[5] = out;
        pc.u[6] = (uint32_t)E;
        pc.u[7] = (uint32_t)cfg.ink.loop_gate_rank;
        pc.u[8] = 1; // M
        const float eps = 1.0e-6f; // the reference control() uses the fixed 1e-6
        memcpy(&pc.u[9], &eps, 4);
        dispatch(p_loop_ctrl_, 1, pc, "inkling loop ctrl");
    };
    // pass-0 query scratch: none; mix reads the learned queries directly from WF.
    auto clip = [&](uint32_t x, uint32_t out, uint32_t scale, uint32_t rows, uint32_t n,
                    uint32_t stride, float thr, uint32_t heads) {
        PC pc{};
        pc.u[0] = x;
        pc.u[1] = out;
        pc.u[2] = scale;
        pc.u[3] = rows;
        pc.u[4] = n;
        pc.u[5] = stride;
        memcpy(&pc.u[6], &thr, 4);
        pc.u[7] = heads;
        dispatch(p_clip_l2_, rows, pc, "inkling clip");
    };
    auto sconvf = [&](uint32_t in, uint32_t out, uint32_t w, uint32_t state, uint32_t nch,
                      uint32_t dyn, uint32_t heads, uint32_t hd, float scale) {
        PC pc{};
        pc.u[0] = in;
        pc.u[1] = out;
        pc.u[2] = w;
        pc.u[3] = state;
        pc.u[4] = dyn;
        pc.u[5] = 1; // ntok
        pc.u[6] = nch;
        pc.u[7] = 4; // k
        pc.u[8] = heads;
        pc.u[9] = hd;
        memcpy(&pc.u[10], &scale, 4);
        pc.u[11] = sconv; // history row stride
        dispatch(p_shortconv_dyn_, (nch + 255) / 256, pc, "inkling shortconv");
    };

    PreDispatch pd;
    pd.dispatch = dispatch;
    pd.dispatch2 = [&](VkPipeline p, uint32_t gx, uint32_t gy, const PC& pc, const char* l) {
        dispatch_l(p, gx, gy, 1, pc, l);
    };
    pd.dispatch3 = [&](VkPipeline p, uint32_t gx, uint32_t gy, uint32_t gz, const PC& pc,
                       const char* l) { dispatch_l(p, gx, gy, gz, pc, l); };
    pd.quantize = quantize;
    pd.moe_pipe = [&](uint8_t fmt) { return moe_pipe_decode(fmt); };

    const char* substage_env = getenv("AULTRAI_INK_SUBSTAGE");
    const std::string substage = substage_env ? substage_env : "";
    const int substage_chunk = getenv("AULTRAI_INK_SUBSTAGE_CHUNK")
                                   ? atoi(getenv("AULTRAI_INK_SUBSTAGE_CHUNK"))
                                   : 0;
    if (!substage.empty() && !layers_.empty())
        logi("[inkling] substage=%s blk0 attn_res_q=%u ffn_res_q=%u out_res_q=%u", substage.c_str(),
             layers_[0].attn_res_q, layers_[0].ffn_res_q, cfg.ink.out_res_q);

    // Input norm over the raw embedding (run_token already wrote X).
    rms(act_off_.X, act_off_.X, cfg.ink.emb_norm_off, (uint32_t)E, 1, 0);

    const int n = layers_loaded_;
    int nblocks = 0;
    int visit = 0;
    const int loop_start = cfg.ink.loop_start;
    const int loop_end = cfg.ink.loop_end;
    const int loop_core = loop_end - loop_start;
    const int loop_block = cfg.ink.attn_res_block;
    int passes = cfg.ink.loop_count;
    if (const char* pe = getenv("AULTRAI_INK_PASSES")) {
        const int v = atoi(pe);
        if (v > 0 && v <= passes) passes = v;
    }
    if (n != cfg.n_layers)
        logi("[model] inkling: partial debug graph %d/%d layers (loop passes disabled)", n,
             cfg.n_layers);
    else if (passes != cfg.ink.loop_count)
        logi("[model] inkling: forcing %d/%d loop passes (AULTRAI_INK_PASSES)", passes,
             cfg.ink.loop_count);

    // One layer visit: the physical layer supplies shared weights, `slot` selects
    // the per-visit KV/conv state, and `visit_idx` selects the trace row.
    const uint32_t loop_combo = 16u * (uint32_t)E;
    auto loop_slot = [&](int phys) -> int {
        if (phys == loop_start) return 0;
        if (phys == loop_start + 5) return 1;
        if (phys == loop_end - 1) return 2;
        return -1;
    };
    auto emit_layer = [&](int phys, uint32_t slot, int visit_idx, int pass) {
        Layer& L = layers_[(size_t)phys];
        const bool full = !L.sliding;
        const bool block_start = (phys % loop_block) == 0;
        const bool has_msg = pass > 0;
        const uint32_t state = act_off_.SC_STATE + slot * 3u * sconv;

        // Cross-pass message for this core visit: mix(previous-pass bank + output).
        if (has_msg)
            mixq(act_off_.MSGB, L.msg_q, act_off_.MSGB_OUT, act_off_.MSG, 2, 4);

        copyf(act_off_.X, act_off_.SAVE, (uint32_t)E); // inpSA
        uint32_t in0 = act_off_.X, in1 = act_off_.X, in2 = act_off_.X;
        if (phys > 0 && L.attn_res_q) {
            rms(act_off_.X, act_off_.MIX_CUR, ones, (uint32_t)E, 1, 0);
            mixq(act_off_.BNK, L.attn_res_q, act_off_.MIX_CUR, act_off_.MIX,
                 (uint32_t)nblocks + 1u, (uint32_t)L.n_queries);
            in0 = act_off_.MIX;
            in1 = act_off_.MIX + (L.n_queries > 1 ? (uint32_t)E : 0u);
            in2 = act_off_.MIX + (L.n_queries > 2 ? 2u * (uint32_t)E : 0u);
        }
        if (has_msg) {
            ctrl(in0, act_off_.MSG, L.ctrl_down[0], L.ctrl_gain[0], L.ctrl_forget[0],
                 act_off_.CTRL);
            ctrl(in1, act_off_.MSG + (uint32_t)E, L.ctrl_down[1], L.ctrl_gain[1],
                 L.ctrl_forget[1], act_off_.CTRL + (uint32_t)E);
            ctrl(in2, act_off_.MSG + 2u * (uint32_t)E, L.ctrl_down[2], L.ctrl_gain[2],
                 L.ctrl_forget[2], act_off_.CTRL + 2u * (uint32_t)E);
            in0 = act_off_.CTRL;
            in1 = act_off_.CTRL + (uint32_t)E;
            in2 = act_off_.CTRL + 2u * (uint32_t)E;
        }
        const uint32_t n0 = act_off_.NIN, n1 = act_off_.NIN + (uint32_t)E,
                       n2 = act_off_.NIN + 2u * (uint32_t)E;
        if (full) {
            rms(in0, n0, L.attn_q_inp_norm, (uint32_t)E, 1, 0);
            rms(in1, n1, L.attn_k_inp_norm, (uint32_t)E, 1, 0);
            rms(in2, n2, L.attn_v_inp_norm, (uint32_t)E, 1, 0);
        } else if (has_msg) {
            rms(in0, n0, L.attn_norm, (uint32_t)E, 1, 0);
            rms(in1, n1, L.attn_norm, (uint32_t)E, 1, 0);
            rms(in2, n2, L.attn_norm, (uint32_t)E, 1, 0);
        } else {
            rms(in0, n0, L.attn_norm, (uint32_t)E, 1, 0);
            rms(in0, n1, L.attn_norm, (uint32_t)E, 1, 0);
            rms(in0, n2, L.attn_norm, (uint32_t)E, 1, 0);
        }

        // R and sink are projections of the query input (NIN[0]).
        f32gemv(L.attn_rel, n0, act_off_.REL, (uint32_t)(nh * (int)nrel), (uint32_t)E);
        f32gemv(L.attn_sink_proj, n0, act_off_.SINK, (uint32_t)nh, (uint32_t)E);

        quantize(n0, (uint32_t)E);
        gemv(L.qkv_q, L.qkv_s, (uint32_t)q_rows, (uint32_t)E, act_off_.Q, L.fmt_qkv);
        gemv(L.ag_q, L.ag_s, (uint32_t)q_rows, (uint32_t)E, act_off_.GATE, L.fmt_ag);
        quantize(n1, (uint32_t)E);
        gemv(L.k_q, L.k_s, (uint32_t)k_rows, (uint32_t)E, act_off_.KRAW, L.fmt_k);
        quantize(n2, (uint32_t)E);
        gemv(L.v_q, L.v_s, (uint32_t)k_rows, (uint32_t)E, act_off_.VRAW, L.fmt_v);

        uint32_t dynk = NONE, dynv = NONE;
        if (full) {
            const uint32_t scratch = act_off_.SINK + (uint32_t)nh; // 32 floats each
            f32gemv(L.attn_k_conv_proj, n1, scratch, 32u, (uint32_t)E);
            f32gemv(L.attn_v_conv_proj, n2, scratch + 32u, 32u, (uint32_t)E);
            dynk = scratch;
            dynv = scratch + 32u;
        }

        clip(act_off_.Q, act_off_.Q, L.attn_q_clip, (uint32_t)nh, (uint32_t)HD, (uint32_t)HD,
             cfg.ink.qk_clip, (uint32_t)nh);
        clip(act_off_.REL, act_off_.REL, L.attn_rel_clip, (uint32_t)nh, nrel, nrel,
             cfg.ink.rel_clip, (uint32_t)nh);

        uint32_t tau = NONE;
        if (full) {
            PC pc{};
            pc.u[0] = act_off_.TAU;
            memcpy(&pc.u[1], &cfg.ink.log_scale_alpha, 4);
            pc.u[2] = (uint32_t)cfg.ink.log_scale_floor;
            pc.u[3] = 1u;
            dispatch(p_logscale_, 1, pc, "inkling logscale");
            tau = act_off_.TAU;
        }
        {
            PC pc{};
            pc.u[0] = act_off_.REL;
            pc.u[1] = L.attn_rel_bias;
            pc.u[2] = act_off_.SINK;
            pc.u[3] = act_off_.BIAS;
            pc.u[4] = 1u; // rows
            pc.u[5] = (uint32_t)nh;
            pc.u[6] = nrel;
            pc.u[7] = extent;
            pc.u[8] = tau;
            const uint32_t total = (uint32_t)nh * (extent + 1u);
            dispatch(p_rel_bias_, (total + 255u) / 256u, pc, "inkling rel_bias");
        }

        const float kscale = full ? (1.0f / 3.0f) : (1.0f / 2.2360679775f);
        sconvf(act_off_.KRAW, act_off_.KCONV, L.attn_k_conv, state + 0u, (uint32_t)k_rows, dynk,
               (uint32_t)nkv, (uint32_t)HD, kscale);
        sconvf(act_off_.VRAW, act_off_.VCONV, L.attn_v_conv, state + (uint32_t)k_rows,
               (uint32_t)k_rows, dynv, (uint32_t)nkv, (uint32_t)HD, kscale);
        // reference order: project -> shortconv -> clip (K) / RMSNorm (V).
        clip(act_off_.KCONV, act_off_.KCONV, NONE, (uint32_t)nkv, (uint32_t)HD, (uint32_t)HD,
             cfg.ink.qk_clip, (uint32_t)nkv);
        rms(act_off_.VCONV, act_off_.VCONV, ones, (uint32_t)HD, (uint32_t)nkv, (uint32_t)HD);
        {
            PC pc{};
            pc.u[0] = act_off_.KCONV;
            pc.u[1] = act_off_.VCONV;
            pc.u[2] = slot;
            pc.u[3] = (uint32_t)nkv;
            pc.u[4] = (uint32_t)HD;
            pc.u[5] = (uint32_t)cfg.ctx;
            dispatch(p_kvstore_, ((uint32_t)(nkv * HD) + 255) / 256, pc, "inkling kvstore");
        }
        {
            PC pc{};
            pc.u[0] = act_off_.Q;
            pc.u[1] = act_off_.ATTN;
            pc.u[2] = slot;
            pc.u[3] = (uint32_t)nh;
            pc.u[4] = (uint32_t)nkv;
            pc.u[5] = (uint32_t)HD;
            pc.u[6] = (uint32_t)cfg.ctx;
            pc.u[7] = (uint32_t)q_rows; // qstride
            pc.u[8] = NONE;             // Inkling sink is part of the bias
            pc.u[9] = full ? 0u : (uint32_t)cfg.sliding_window;
            pc.u[10] = act_off_.BIAS;
            pc.u[11] = extent;
            dispatch(p_attn_pre2_, (uint32_t)nkv, pc, "inkling attn");
        }
        {
            PC pc{};
            pc.u[0] = act_off_.ATTN;
            pc.u[1] = act_off_.GATE;
            pc.u[2] = (uint32_t)q_rows;
            dispatch(p_gate, ((uint32_t)q_rows + 255) / 256, pc, "inkling attn gate");
        }
        quantize(act_off_.ATTN, (uint32_t)q_rows);
        gemv(L.wo_q, L.wo_s, (uint32_t)E, (uint32_t)q_rows, act_off_.AOUT, L.fmt_wo);
        if (substage == "attn_out_pre_conv") copyf(act_off_.AOUT, act_off_.CTRL, (uint32_t)E);
        sconvf(act_off_.AOUT, act_off_.AOUT, L.attn_post_conv, state + 2048u, (uint32_t)E, NONE, 0u,
               0u, 1.0f / 2.2360679775f);

        if (block_start) {
            if (act_off_.LOOP_DBG && phys == loop_start + loop_block)
                copyf(act_off_.SAVE, act_off_.LOOP_DBG + 6u * loop_combo, (uint32_t)E);
            rms(act_off_.SAVE, act_off_.BNK + (uint32_t)nblocks * (uint32_t)E, ones,
                (uint32_t)E, 1, 0);
            nblocks++;
            copyf(act_off_.AOUT, act_off_.X, (uint32_t)E);
        } else {
            copyf(act_off_.SAVE, act_off_.X, (uint32_t)E);
            addf(act_off_.X, act_off_.AOUT, (uint32_t)E);
        }

        // FFN: depth mix -> (control) -> ffn_norm -> SITU MoE -> post conv -> residual.
        copyf(act_off_.X, act_off_.RES, (uint32_t)E); // ffn_inp
        rms(act_off_.X, act_off_.MIX_CUR, ones, (uint32_t)E, 1, 0);
        mixq(act_off_.BNK, L.ffn_res_q, act_off_.MIX_CUR, act_off_.MIX,
             (uint32_t)nblocks + 1u, 1);
        if (has_msg) {
            ctrl(act_off_.MIX, act_off_.MSG + 3u * (uint32_t)E, L.ctrl_down[3], L.ctrl_gain[3],
                 L.ctrl_forget[3], act_off_.CTRL + 3u * (uint32_t)E);
            rms(act_off_.CTRL + 3u * (uint32_t)E, act_off_.X, L.ffn_norm, (uint32_t)E, 1, 0);
        } else {
            rms(act_off_.MIX, act_off_.X, L.ffn_norm, (uint32_t)E, 1, 0);
        }
        if (substage == "ffn_norm" || substage == "moe_in")
            copyf(act_off_.X, act_off_.CTRL, (uint32_t)E); // debug capture before MoE
        {
            if (getenv("AULTRAI_CHECK_GRAPH")) {
                // coverage checker compares against the generic suffix names;
                // record the fused gate/up and down offsets explicitly.
                graph_used_[L.ge_q] = (uint32_t)cfg.n_ff_exp;
                graph_used_[L.ue_q] = (uint32_t)cfg.n_ff_exp;
                graph_used_[L.de_q] = (uint32_t)E;
            }
            InklingMoeDesc md;
            md.n_embd = E;
            md.n_ff_exp = cfg.n_ff_exp;
            md.n_expert = cfg.n_expert;
            md.n_expert_used = cfg.n_expert_used;
            md.rt_f32 = L.rt_f32;
            md.exp_b = L.exp_b;
            md.ge_q = L.ge_q; md.ge_s = L.ge_s; md.fmt_ge = L.fmt_ge; md.ge_stride = L.ge_stride;
            md.ue_q = L.ue_q; md.ue_s = L.ue_s; md.fmt_ue = L.fmt_ue; md.ue_stride = L.ue_stride;
            md.de_q = L.de_q; md.de_s = L.de_s; md.fmt_de = L.fmt_de; md.de_stride = L.de_stride;
            md.situ_beta = cfg.ink.situ_beta;
            md.situ_lb = cfg.ink.situ_linear_beta;
            md.weights_scale = cfg.ink.expert_weights_scale;
            md.x_off = act_off_.X;
            md.log_off = act_off_.MOE_LOG;
            md.gu_off = act_off_.MOE_GU;
            md.up_off = act_off_.MOE_UP;
            md.out_off = act_off_.FOUT;
            md.ffn_conv_wf = L.ffn_post_conv;
            md.conv_state = state + 4352u;
            md.conv_state_stride = sconv;
            md.p_gemv_f32 = p_gemv_f32_;
            md.p_copyf = p_copyf_;
            md.cap_gate = (substage == "ffn_moe_gate") ? act_off_.MOE_DBG : 0xFFFFFFFFu;
            md.cap_situ = (substage == "ffn_moe_situ") ? act_off_.MOE_DBG : 0xFFFFFFFFu;
            md.cap_down = (substage == "ffn_out_pre_conv") ? act_off_.MOE_DBG : 0xFFFFFFFFu;
            md.cap_down_slots = (substage == "ffn_moe_down") ? act_off_.MOE_DBG : 0xFFFFFFFFu;
            md.p_route = p_moe_route_;
            md.p_situ = p_situ_;
            md.p_shortconv = p_shortconv_dyn_;
            inkling_moe_emit(md, pd);
        }
        copyf(act_off_.RES, act_off_.X, (uint32_t)E);
        addf(act_off_.X, act_off_.FOUT, (uint32_t)E);
        if (act_off_.TRACE) {
            PC pc{};
            pc.u[0] = act_off_.X;
            pc.u[1] = act_off_.TRACE + (uint32_t)visit_idx * (uint32_t)E;
            pc.u[2] = (uint32_t)E;
            dispatch(p_trace_x_, ((uint32_t)E + 255) / 256, pc, "inkling trace x");
        }
        if (pass > 0 && act_off_.LOOP_DBG) {
            const int s = loop_slot(phys);
            if (s >= 0) {
                const uint32_t combo =
                    act_off_.LOOP_DBG + (uint32_t)((pass - 1) * 3 + s) * loop_combo;
                copyf(act_off_.MSG, combo, 4u * (uint32_t)E);
                copyf(act_off_.CTRL, combo + 6u * (uint32_t)E, 4u * (uint32_t)E);
            }
        }
    };

    // Partial debug graphs keep the pass-0 layer order; the full graph runs the
    // real schedule: prelude once, core x passes, tail once.
    if (n < cfg.n_layers) {
        for (int il = 0; il < loop_start && il < n; ++il) {
            emit_layer(il, (uint32_t)il, visit, 0);
            visit++;
        }
        for (int ip = loop_start; ip < loop_end && visit < n; ++ip) {
            emit_layer(ip, (uint32_t)ip, visit, 0);
            visit++;
        }
        for (int il = loop_end; il < cfg.n_layers && visit < n; ++il) {
            emit_layer(il, (uint32_t)il, visit, 0);
            visit++;
        }
    } else {
        for (int il = 0; il < loop_start; ++il) {
            emit_layer(il, (uint32_t)il, visit, 0);
            visit++;
        }
        // Every pass restarts from the prelude output; keep a copy in BNK row 4
        // (the output mix only ever reads rows 0..nblocks-1).
        copyf(act_off_.X, act_off_.BNK + 4u * (uint32_t)E, (uint32_t)E);
        const int prelude_blocks = nblocks;
        for (int pass = 0; pass < passes; ++pass) {
            if (pass > 0) {
                // bank = previous pass's blocks after the first core block; the
                // message mix gets one normalized row plus the previous output.
                const int bank_src = prelude_blocks + 1;
                const int nb_msg = nblocks - bank_src;
                if (nb_msg != 1)
                    logi("[inkling] loop message bank has %d blocks (MSGB holds 1)", nb_msg);
                if (nb_msg >= 1)
                    copyf(act_off_.BNK + (uint32_t)bank_src * (uint32_t)E, act_off_.MSGB,
                          (uint32_t)E);
                if (act_off_.LOOP_DBG) {
                    const uint32_t raw_bank = act_off_.LOOP_DBG + 6u * loop_combo;
                    const uint32_t raw_out = raw_bank + (uint32_t)E;
                    copyf(act_off_.X, raw_out, (uint32_t)E);
                    for (int j = 0; j < 3; ++j) {
                        const uint32_t combo =
                            act_off_.LOOP_DBG + (uint32_t)((pass - 1) * 3 + j) * loop_combo;
                        copyf(raw_out, combo + 4u * (uint32_t)E, (uint32_t)E);
                        copyf(raw_bank, combo + 5u * (uint32_t)E, (uint32_t)E);
                    }
                }
                rms(act_off_.X, act_off_.MSGB_OUT, ones, (uint32_t)E, 1, 0);
                copyf(act_off_.BNK + 4u * (uint32_t)E, act_off_.X, (uint32_t)E);
                nblocks = prelude_blocks;
            }
            for (int ip = loop_start; ip < loop_end; ++ip) {
                const uint32_t slot = (pass == 0)
                                          ? (uint32_t)ip
                                          : (uint32_t)(cfg.n_layers + (pass - 1) * loop_core +
                                                       (ip - loop_start));
                emit_layer(ip, slot, visit, pass);
                visit++;
            }
        }
        for (int il = loop_end; il < cfg.n_layers; ++il) {
            emit_layer(il, (uint32_t)il, visit, 0);
            visit++;
        }
    }

    // Layer-0 substage probe: copy the requested buffer into X so the normal
    // AULTRAI_TRACE_OUT/AULTRAI_DUMP_X dumper captures it (one env per run).
    // Large stages are dumped in E-sized chunks via AULTRAI_INK_SUBSTAGE_CHUNK.
    if (!substage.empty()) {
        const uint32_t nact = (uint32_t)cfg.n_expert_used * (uint32_t)cfg.n_ff_exp;
        struct Stage { const char* name; uint32_t off; uint32_t len; };
        const Stage stages[] = {
            {"v0", act_off_.SAVE, (uint32_t)E},
            {"l_inp", act_off_.SAVE, (uint32_t)E},
            {"nin", act_off_.NIN, (uint32_t)E},
            {"attn_in_q", act_off_.NIN, (uint32_t)E},
            {"attn_in_k", act_off_.NIN + (uint32_t)E, (uint32_t)E},
            {"attn_in_v", act_off_.NIN + 2u * (uint32_t)E, (uint32_t)E},
            {"q", act_off_.Q, (uint32_t)q_rows},
            {"Qcur", act_off_.Q, (uint32_t)q_rows},
            {"k", act_off_.KCONV, (uint32_t)k_rows},
            {"Kcur", act_off_.KCONV, (uint32_t)k_rows},
            {"v", act_off_.VCONV, (uint32_t)k_rows},
            {"Vcur", act_off_.VCONV, (uint32_t)k_rows},
            {"kraw", act_off_.KRAW, (uint32_t)k_rows},
            {"vraw", act_off_.VRAW, (uint32_t)k_rows},
            {"Rcur", act_off_.REL, (uint32_t)(nh * (int)nrel)},
            {"attn", act_off_.ATTN, (uint32_t)q_rows},
            {"gate", act_off_.GATE, (uint32_t)q_rows},
            {"bias", act_off_.BIAS, (uint32_t)(nh * ((int)extent + 1))},
            {"sink", act_off_.SINK, (uint32_t)nh},
            {"attn_out_pre_conv", act_off_.CTRL, (uint32_t)E},
            {"attn_out", act_off_.AOUT, (uint32_t)E},
            {"aout", act_off_.AOUT, (uint32_t)E},
            {"bank", act_off_.SAVE, (uint32_t)E},
            {"ffn_inp", act_off_.RES, (uint32_t)E},
            {"ffn_in", act_off_.RES, (uint32_t)E},
            {"mix", act_off_.MIX, (uint32_t)E},
            {"ffn_norm", act_off_.CTRL, (uint32_t)E},
            {"ffn_moe_logits", act_off_.MOE_LOG, (uint32_t)cfg.n_expert},
            {"ffn_moe_gate", act_off_.MOE_DBG, nact},
            {"ffn_moe_up", act_off_.MOE_UP, nact},
            {"ffn_moe_situ", act_off_.MOE_DBG, nact},
            {"ffn_moe_down", act_off_.MOE_DBG, (uint32_t)(cfg.n_expert_used * E)},
            {"gu", act_off_.MOE_GU, nact},
            {"up", act_off_.MOE_UP, nact},
            {"ffn_out_pre_conv", act_off_.MOE_DBG, (uint32_t)E},
            {"ffn_out", act_off_.FOUT, (uint32_t)E},
            {"down", act_off_.FOUT, (uint32_t)E},
            {"l_out", act_off_.X, (uint32_t)E},
            {"x", act_off_.X, (uint32_t)E},
        };
        bool found = false;
        for (const Stage& s : stages) {
            if (substage != s.name) continue;
            found = true;
            const uint32_t chunk = (uint32_t)substage_chunk;
            if (chunk * (uint32_t)E >= s.len) break;
            const uint32_t ncopy = std::min<uint32_t>((uint32_t)E, s.len - chunk * (uint32_t)E);
            copyf(s.off + chunk * (uint32_t)E, act_off_.X, ncopy);
        }
        if (!found) logi("[inkling] unknown AULTRAI_INK_SUBSTAGE '%s'", substage.c_str());
    }
    // Pass-0 probe hook: RAW_X dumps the residual stream that feeds the next
    // layer (reference ref_layer_NN) without the output mix/norm/head.
    if (getenv("AULTRAI_INK_DUMP_RAW_X")) {
        vk.end(cb_);
        if (profile_) prof_recs_.push_back({cb_, prof_idx_, prof_labels_});
        logi("[model] inkling: probe raw X after %d visits", visit);
        return;
    }
    // Output depth mix over the blocks + current stream, then norm/head.
    rms(act_off_.X, act_off_.MIX_CUR, ones, (uint32_t)E, 1, 0);
    mixq(act_off_.BNK, cfg.ink.out_res_q, act_off_.MIX_CUR, act_off_.MIX,
         (uint32_t)nblocks + 1u, 1);
    rms(act_off_.MIX, act_off_.X, out_norm_, (uint32_t)E, 1, 0);
    if (with_head) {
        quantize(act_off_.X, (uint32_t)E);
        gemv(head_q_, head_s_, (uint32_t)n_vocab_, (uint32_t)E, act_off_.LOGITS, head_fmt_);
        if (cfg.ink.final_logit_softcap > 0.0f) {
            PC pc{};
            pc.u[0] = act_off_.LOGITS;
            pc.u[1] = (uint32_t)n_vocab_;
            memcpy(&pc.u[2], &cfg.ink.final_logit_softcap, 4);
            dispatch(p_softcap_, ((uint32_t)n_vocab_ + 255) / 256, pc, "inkling softcap");
        }
    }
    if (getenv("AULTRAI_INK_DUMP_BANK0")) copyf(act_off_.BNK, act_off_.X, (uint32_t)E);
    vk.end(cb_);
    if (getenv("AULTRAI_CHECK_GRAPH")) check_graph_coverage();
    if (profile_) prof_recs_.push_back({cb_, prof_idx_, prof_labels_});
    logi("[model] inkling: pass-0 decode graph (%d layers, %d banks%s)", n, nblocks,
         with_head ? ", head+softcap" : ", no head");
}

} // namespace aul



