// Batched-graph MoE block: router, sort, grouped gate/up/down, shared expert.
#include "model.h"
#include "model/internal.h"
#include <cstdlib>
#include <algorithm>
#include <cstdio>
#include <cstring>

namespace aul {

void Engine::emit_pre_moe(VkCommandBuffer cb, const Layer& L, int M,
                        const PreDispatch& pd) {
    const int E = cfg.n_embd;
    // grid.x only needs to cover the experts that receive tokens (compact list
    // built by moe_sort_b): for M=1 decode that is <= n_expert_used, not 256.
    const uint32_t egrid = std::min((uint32_t)cfg.n_expert,
                                    (uint32_t)M * (uint32_t)std::max(1, cfg.n_expert_used));
    auto dispatch = [&](VkPipeline p, uint32_t gx, const PC& pc, const char* label) {
        pd.dispatch(p, gx, pc, label);
    };
    auto dispatch2 = [&](VkPipeline p, uint32_t gx, uint32_t gy, const PC& pc, const char* label) {
        pd.dispatch2(p, gx, gy, pc, label);
    };
    auto dispatch3 = [&](VkPipeline p, uint32_t gx, uint32_t gy, uint32_t gz, const PC& pc,
                         const char* label) { pd.dispatch3(p, gx, gy, gz, pc, label); };
    auto gemm = [&](uint64_t wq_off, uint64_t ws_off, uint32_t n_rows, uint32_t cols,
                    uint32_t out_off, uint32_t ostride, const char* label, int fmt,
                    bool force_i8 = false) {
        pd.gemm(wq_off, ws_off, n_rows, cols, out_off, ostride, label, fmt, force_i8);
    };
    auto quantize = [&](uint32_t src_off, uint32_t n) { pd.quantize(src_off, n); };
    // Fine MoE budget gates (timing only, garbage output). Measured 2026-10-31:
    // MoE = 73.5 % of pp512, yet the m8/cmz/gemv_g GU variants all cost nearly
    // the same -> the bottleneck is in the chain SHARED by them. These gates say
    // which part: RT=router+top-k+sort, GU=expert gate/up, SW=swiglu+quant,
    // DN=expert down+reduce, SH=shared expert.
    const bool no_rt = getenv("AULTRAI_SKIP_MOE_RT") != nullptr;
    // set by the fused M=1 gate+up+swiglu arm; skips the separate swiglu pass
    bool gu_swiglu_done = false;
    // set when the fused arm also wrote the Q8 pack (skips quantize(MOE_GU))
    bool gu_q8_done = false;
    const bool no_gu = getenv("AULTRAI_SKIP_MOE_GU") != nullptr;
    const bool no_sw = getenv("AULTRAI_SKIP_MOE_SW") != nullptr;
    const bool no_dn = getenv("AULTRAI_SKIP_MOE_DN") != nullptr;
    const bool no_sh = getenv("AULTRAI_SKIP_MOE_SH") != nullptr;

    if (arch_ == "gemma4") {
        // Gemma4 MoE: F32 router from the pre-normalized G4_RIN buffer, softmax
        // top-k, per-expert scale folded into the weights, GELU experts. The
        // graph provides the quantized expert input in XB and the residual gate
        // output buffer as RES (zeroed by the caller).
        const uint32_t nfe = (uint32_t)cfg.n_ff_exp;
        const uint32_t nact = (uint32_t)cfg.n_expert_used * nfe;
        if (p_gemm_f32_ == VK_NULL_HANDLE || p_moe_route_b_ == VK_NULL_HANDLE)
            fail("gemma4: MoE router shaders missing");
        {
            PC g{};
            g.u[0] = L.rt_f32;
            g.u[1] = act_off_.G4_RIN;
            g.u[2] = act_off_.MOE_LOG;
            g.u[3] = (uint32_t)cfg.n_expert;
            g.u[4] = (uint32_t)E;
            g.u[5] = (uint32_t)M;
            g.u[6] = (uint32_t)cfg.n_expert;
            dispatch2(p_gemm_f32_, (uint32_t)cfg.n_expert, (uint32_t)M, g,
                      "pre gemma4 router f32");
        }
        {
            PC pc{};
            pc.u[0] = act_off_.MOE_LOG;
            pc.u[1] = (uint32_t)cfg.n_expert;
            pc.u[2] = (uint32_t)cfg.n_expert_used;
            pc.u[3] = (uint32_t)cfg.n_expert;
            pc.u[4] = 0u; // softmax, no selection bias
            pc.u[5] = 0u;
            const float one = 1.0f;
            memcpy(&pc.u[6], &one, 4);
            dispatch2(p_moe_route_b_, 1u, (uint32_t)M, pc, "pre gemma4 route_b");
        }
        {
            PC pc{};
            pc.u[0] = (uint32_t)M;
            pc.u[1] = (uint32_t)cfg.n_expert_used;
            pc.u[2] = L.de_scale;
            pc.u[3] = (uint32_t)cfg.n_expert;
            dispatch(p_moe_scale_w_,
                     ((uint32_t)M * (uint32_t)cfg.n_expert_used + 255u) / 256u, pc,
                     "pre gemma4 moe scale");
        }
        auto g4_mv = [&](uint64_t q, uint64_t so, uint32_t rows, uint32_t cols, uint32_t out,
                         uint8_t fmt, uint32_t stride, uint32_t flags, const char* label) {
            PC pc{};
            pc.u[0] = (uint32_t)(q / 16);
            pc.u[1] = (uint32_t)(so / 2);
            pc.u[2] = cols;
            pc.u[3] = out;
            pc.u[4] = rows;
            pc.u[5] = flags;
            pc.u[6] = (uint32_t)cfg.n_expert_used;
            pc.u[7] = stride;
            VkPipeline pl = VK_NULL_HANDLE;
            if (fmt == 1) pl = p_gemv_q4k_moe_b_;
            else if (fmt == 0) pl = p_gemv_q8_moe_b_;
            else if (fmt == 4) pl = p_gemv_q6k_moe_b_;
            else if (fmt == 2) pl = p_gemv_q5k_moe_b_;
            else fail("gemma4: unsupported expert format %u", (unsigned)fmt);
            const bool can_b2 = getenv("AULTRAI_G4_NO_MOE_B2") == nullptr &&
                                M == 1 && fmt == 1 && (flags & 4u) != 0u &&
                                (uint32_t)cfg.n_expert_used <= 16u;
            if (can_b2 && cols == 2816u && p_gemv_q4k_moe_stream_ != VK_NULL_HANDLE)
                pl = p_gemv_q4k_moe_stream_;
            else if (can_b2 && p_gemv_q4k_moe_b2_ != VK_NULL_HANDLE)
                pl = p_gemv_q4k_moe_b2_;
            dispatch2(pl, (uint32_t)M, (rows + 3u) / 4u, pc, label);
        };
        const uint32_t map_off = 16u + 2u * (uint32_t)M * (uint32_t)cfg.n_expert_used;
        const bool use_grouped_gu = M >= 8 && L.fmt_ge == 1 && L.fmt_ue == 1 &&
                                    p_moe_sort_b_ != VK_NULL_HANDLE &&
                                    p_gemm_q4k_moe_g_ != VK_NULL_HANDLE &&
                                    getenv("AULTRAI_G4_NO_GROUP_GU") == nullptr;
        bool g4_map_ready = false;
        if (use_grouped_gu) {
            PC sp{};
            sp.u[0] = map_off;
            sp.u[1] = (uint32_t)cfg.n_expert;
            sp.u[2] = (uint32_t)cfg.n_expert_used;
            sp.u[3] = (uint32_t)M;
            dispatch(p_moe_sort_b_, 1u, sp, "pre gemma4 moe sort_b");
            g4_map_ready = true;
            auto g4_grp_gu = [&](uint64_t q, uint32_t out, uint32_t stride, const char* label) {
                PC m{};
                m.u[0] = (uint32_t)(q / 16);
                m.u[1] = map_off;
                m.u[2] = (uint32_t)E;
                m.u[3] = out;
                m.u[4] = nfe;
                m.u[5] = 4u;
                m.u[6] = (uint32_t)cfg.n_expert_used;
                m.u[7] = stride;
                dispatch2(p_gemm_q4k_moe_g_, egrid, (nfe + 3u) / 4u, m, label);
            };
            g4_grp_gu(L.ge_q, act_off_.MOE_GU, L.ge_stride, "pre gemma4 moe grp gate");
            g4_grp_gu(L.ue_q, act_off_.MOE_UP, L.ue_stride, "pre gemma4 moe grp up");
        } else {
            g4_mv(L.ge_q, L.ge_s, nfe, (uint32_t)E, act_off_.MOE_GU, L.fmt_ge, L.ge_stride, 4u,
                  "pre gemma4 moe gate");
            g4_mv(L.ue_q, L.ue_s, nfe, (uint32_t)E, act_off_.MOE_UP, L.fmt_ue, L.ue_stride, 4u,
                  "pre gemma4 moe up");
        }
        {
            PC pc{};
            pc.u[0] = act_off_.MOE_GU;
            pc.u[1] = act_off_.MOE_UP;
            pc.u[2] = nact;
            pc.u[3] = nact;
            pc.u[4] = nact;
            dispatch(p_geglu_b_, (uint32_t)M * ((nact + 255u) / 256u), pc,
                     "pre gemma4 moe geglu");
        }
        quantize(act_off_.MOE_GU, (uint32_t)M * nact);
        const VkPipeline dn_grp = (M >= 8 && L.fmt_de == 0 && getenv("AULTRAI_G4_NO_GROUP_DN") == nullptr)
                                      ? (p_moe_q8_mg16_ != VK_NULL_HANDLE ? p_moe_q8_mg16_ : p_moe_q8_mg_)
                                      : VK_NULL_HANDLE;
        if (dn_grp != VK_NULL_HANDLE && p_moe_sort_b_ != VK_NULL_HANDLE &&
            p_moe_reduce_b_ != VK_NULL_HANDLE) {
            if (!g4_map_ready) {
                PC sp{};
                sp.u[0] = map_off;
                sp.u[1] = (uint32_t)cfg.n_expert;
                sp.u[2] = (uint32_t)cfg.n_expert_used;
                sp.u[3] = (uint32_t)M;
                dispatch(p_moe_sort_b_, 1u, sp, "pre gemma4 moe dn sort_b");
            }
            PC md{};
            md.u[0] = (uint32_t)(L.de_q / 16);
            md.u[1] = (uint32_t)(L.de_s / 2);
            md.u[2] = map_off;
            md.u[3] = nfe;
            md.u[4] = act_off_.MOE_DNP;
            md.u[5] = (uint32_t)E;
            md.u[6] = 2u | 8u; // per-entry activation rows; fold the scaled routing weight
            md.u[7] = (uint32_t)cfg.n_expert_used;
            md.u[8] = L.de_stride;
            dispatch2(dn_grp, egrid, ((uint32_t)E + 15u) / 16u, md, "pre gemma4 moe grp down");
            PC rp{};
            rp.u[0] = act_off_.MOE_DNP;
            rp.u[1] = act_off_.RES;
            rp.u[2] = (uint32_t)E;
            rp.u[3] = (uint32_t)cfg.n_expert_used;
            dispatch(p_moe_reduce_b_, (uint32_t)M * (((uint32_t)E + 255u) / 256u), rp,
                     "pre gemma4 moe dn sum");
        } else {
            auto g4_dn_mv = [&](uint64_t q, uint64_t so, uint32_t rows, uint32_t cols,
                                uint32_t out, uint8_t fmt, uint32_t stride, uint32_t flags) {
                PC pc{};
                pc.u[0] = (uint32_t)(q / 16);
                pc.u[1] = (uint32_t)(so / 2);
                pc.u[2] = cols;
                pc.u[3] = out;
                pc.u[4] = rows;
                pc.u[5] = flags;
                pc.u[6] = (uint32_t)cfg.n_expert_used;
                pc.u[7] = stride;
                VkPipeline pl = (fmt == 0) ? p_gemv_q8_moe_b_
                              : (fmt == 1) ? p_gemv_q4k_moe_b_
                              : (fmt == 4) ? p_gemv_q6k_moe_b_
                                           : p_gemv_q5k_moe_b_;
                dispatch2(pl, (uint32_t)M, (rows + 3u) / 4u, pc, "pre gemma4 moe down");
            };
            g4_dn_mv(L.de_q, L.de_s, (uint32_t)E, nfe, act_off_.RES, L.fmt_de, L.de_stride, 11u);
        }
        return;
    }

    auto moe_gemv_g = [&](uint64_t q, uint32_t rows, uint32_t cols, uint32_t out,
                          uint32_t stride, uint32_t flags, uint8_t fmt) {
        PC pc{};
        pc.u[0] = (uint32_t)(q / 16);
        pc.u[1] = 16u + 2u * (uint32_t)M * (uint32_t)cfg.n_expert_used; // map_off
        pc.u[2] = cols;
        pc.u[3] = out;
        pc.u[4] = rows;
        pc.u[5] = flags;
        pc.u[6] = (uint32_t)cfg.n_expert_used;
        pc.u[7] = stride;
        VkPipeline pl = moe_pipe_grouped(fmt);
        if (pl == VK_NULL_HANDLE) pl = p_gemm_iq2xxs_moe_g_;
        // The format in the label keeps the profile usable with mixed-expert
        // models (each grouped kernel/format has its own cost); 'd' marks the
        // down shape (per-entry activations) vs 'u' gate/up.
        char lab[32];
        snprintf(lab, sizeof lab, "pre moe g%d%c", (int)fmt, (flags & 2u) ? 'd' : 'u');
        dispatch2(pl, egrid, (rows + 3) / 4, pc, lab);
    };
    auto moe_gemv_b = [&](uint64_t q, uint64_t so, uint32_t rows, uint32_t cols, uint32_t out,
                          uint8_t fmt, uint32_t stride, uint32_t flags, const char* label,
                          bool up = false) {
        PC pc{};
        pc.u[0] = (uint32_t)(q / 16);
        pc.u[1] = (uint32_t)((fmt == 20 || fmt == 22) ? so / 4 : so / 2);
        pc.u[2] = cols;
        pc.u[3] = out;
        pc.u[4] = rows;
        // cols==512 (down exps) + IQ1/IQ2: pack 4 rows per warp (bit4), half
        // the grid in y. Other formats keep the old mapping.
        const bool wide = cols == 512u && (fmt == 8 || fmt == 9 || fmt == 11 || fmt == 12 || fmt == 22) &&
                          rows >= 16u && getenv("AULTRAI_NO_MOE_DOWN_WIDE") == nullptr;
        pc.u[5] = flags | (wide ? 16u : 0u);
        pc.u[6] = (uint32_t)cfg.n_expert_used;
        pc.u[7] = stride;
        // O1 expert GEMV v2, default ON: two-experts-per-warp kernels,
        // bit-identical per (row, slot). q4k arm = gate/up (bit2 per-slot
        // output); q6k arm = the K=512 down shape. Both keep one row per warp,
        // so the grid is unchanged; only the pipeline differs. AULTRAI_NO_MOE_
        // GEMV2 restores the old _b kernels; AULTRAI_MOE_GEMV2 stays accepted
        // (the arm is already on). Shapes the v2 kernels do not handle fall
        // back silently (normal format selection, not an error).
        const bool no_b2 = getenv("AULTRAI_NO_MOE_GEMV2") != nullptr;
        const bool shape_b2q4 = !wide && fmt == 1 && (flags & 4u) != 0u &&
                                p_gemv_q4k_moe_b2_ != VK_NULL_HANDLE;
        const bool shape_b2q6 = !wide && fmt == 4 && cols == 512u &&
                                p_gemv_q6k_moe_b2_ != VK_NULL_HANDLE;
        const bool b2q4 = !no_b2 && shape_b2q4;
        const bool b2q6 = !no_b2 && shape_b2q6;
        const bool b2 = b2q4 || b2q6;
        // M=1 gate/up streaming arm. Default ON since the 2026-12-11 clean run;
        // AULTRAI_NO_MOE_GU_STREAM reverts to the _b/_b2 arms.
        const bool gu_stream = getenv("AULTRAI_NO_MOE_GU_STREAM") == nullptr;
        const bool stream_shape = gu_stream && M == 1 && !wide && (flags & 4u) != 0u &&
                                  cols == 2048u && cfg.n_expert_used <= 16;
        const bool s4 = stream_shape && fmt == 1 &&
                        p_gemv_q4k_moe_stream_ != VK_NULL_HANDLE;
        const bool s6 = stream_shape && fmt == 4 && up &&
                        p_gemv_q6k_moe_stream_ != VK_NULL_HANDLE;
        VkPipeline pl = s4 ? p_gemv_q4k_moe_stream_
                        : s6 ? p_gemv_q6k_moe_stream_
                        : b2 ? (b2q4 ? p_gemv_q4k_moe_b2_ : p_gemv_q6k_moe_b2_)
                        : (fmt == 1)  ? p_gemv_q4k_moe_b_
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
        // Sibling elision: gate reads XB and writes MOE_GU; up writes MOE_UP.
        // Hold the barrier across gate, release it on up (bit2 = per-slot out).
        dispatch2(pl, (uint32_t)M, wide ? (rows + 15u) / 16u : (rows + 3u) / 4u, pc, label);
    };
    // O2f grouped-exact expert GEMM (AULTRAI_MOE_GEMM2, default OFF). Only the
    // layers that currently fall back to the per-token batched GEMV use it, so
    // replacing them cannot move ids: moe_gemm_*_mg runs gemv_*_moe_b's exact
    // 64-lane split and subgroupAdd over the sorted entry list.
    const bool gemm2 = M >= 2 && getenv("AULTRAI_MOE_GEMM2") != nullptr;
    // Down is opt-in: the grouped-exact down kernel is bit-identical in
    // tests/vk but flips one --test-prefill top-1 probe on MiniCPM5, so the
    // default GEMM2 path only routes gate/up. AULTRAI_MOE_GEMM2_DN enables it.
    const bool g2gu = gemm2;
    const bool g2dn = gemm2 && getenv("AULTRAI_MOE_GEMM2_DN") != nullptr;
    auto mg_pipe = [&](uint8_t fmt) -> VkPipeline {
        switch (fmt) {
            case 1: return p_moe_q4k_mg_;
            case 2: return p_moe_q5k_mg_;
            case 4: return p_moe_q6k_mg_;
            case 0: return p_moe_q8_mg_;
            default: return VK_NULL_HANDLE;
        }
    };
    // Gate/up: Q6_K is DOWN-only on the mg path. The grouped gate/up Q6_K
    // kernel re-associates the per-lane sum by 1-4 ULP vs gemv_q6k_moe_b
    // (tests/vk moe_gemm2_exact), so it is not routed; down Q6_K is verified
    // bit-identical.
    auto mg_gu_pipe = [&](uint8_t fmt) -> VkPipeline {
        return fmt == 4 ? VK_NULL_HANDLE : mg_pipe(fmt);
    };
    auto mg_dispatch = [&](VkPipeline pl, uint64_t q, uint64_t so, uint32_t rows, uint32_t cols,
                           uint32_t out, uint32_t stride, uint32_t flags, const char* label) {
        PC m{};
        m.u[0] = (uint32_t)(q / 16);
        m.u[1] = (uint32_t)(so / 2);          // ws_off (q6k/q8; ignored by q4k/q5k)
        m.u[2] = 16u + 2u * (uint32_t)M * (uint32_t)cfg.n_expert_used; // map_off
        m.u[3] = cols;
        m.u[4] = out;
        m.u[5] = rows;
        m.u[6] = flags;
        m.u[7] = (uint32_t)cfg.n_expert_used;
        m.u[8] = stride;
        dispatch2(pl, egrid, (rows + 15u) / 16u, m, label);
    };
    auto mg_sort = [&]() {
        PC pc{};
        pc.u[0] = 16u + 2u * (uint32_t)M * (uint32_t)cfg.n_expert_used; // map_off
        pc.u[1] = (uint32_t)cfg.n_expert;
        pc.u[2] = (uint32_t)cfg.n_expert_used;
        pc.u[3] = (uint32_t)M;
        dispatch(p_moe_sort_b_, 1, pc, "pre moe sort_b");
    };
    // O2g order-preserving grouped expert GEMM (default ON). Only layers that
    // currently run the per-token batched GEMV take it (mixed expert formats
    // cannot use the fmt-equality grouped arm), so the production kernels of
    // the all-Q4_K layers, and therefore the ids, stay untouched. The kernel is
    // bit-identical to gemv_*_moe_b; AULTRAI_NO_MOE_GROUPED restores the old
    // per-token path and AULTRAI_MOE_GROUPED still forces it on.
    const bool grouped = M >= 2 &&
                         (getenv("AULTRAI_MOE_GROUPED") != nullptr ||
                          getenv("AULTRAI_NO_MOE_GROUPED") == nullptr);
    const bool g16_gu = grouped && getenv("AULTRAI_MOE_GROUPED_NO_GU") == nullptr;
    const bool g16_dn = grouped && getenv("AULTRAI_MOE_GROUPED_NO_DN") == nullptr;
    auto g16_pipe = [&](uint8_t fmt, uint32_t cols, bool gu) -> VkPipeline {
        if ((cols % 256u) != 0u) return VK_NULL_HANDLE;
        switch (fmt) {
            case 1: return cols <= 2048u ? p_moe_q4k_mg16_ : VK_NULL_HANDLE;
            case 2: return cols <= 2048u ? p_moe_q5k_mg16_ : VK_NULL_HANDLE;
            // Q6_K gate/up is 1-4 ULP off the reference, and Q6_K down shifts
            // the prefill logits by the same reassociation (O2f finding), so
            // both stay opt-in; ids were unchanged but the default must stay
            // bit-identical.
            case 4: return (!gu && getenv("AULTRAI_MOE_GROUPED_Q6DN"))
                            ? p_moe_q6k_mg16_ : VK_NULL_HANDLE;
            case 0: return p_moe_q8_mg16_;
            default: return VK_NULL_HANDLE;
        }
    };
    // AULTRAI_MOE_ALLG (default OFF): MiniCPM5's all-Q4_K expert layers run
    // the fast but non-exact m8w/m8wd arm. This routes exactly those layers
    // (gate, up and down all Q4_K) through the O2g grouped-exact mg16 kernel;
    // mixed-format layers keep their existing path. AULTRAI_NO_MOE_GROUPED
    // wins over it. g16_pipe's cols guard applies; a shape that does not fit
    // keeps the old arm and logs once.
    const bool allg = M >= 2 && getenv("AULTRAI_MOE_ALLG") != nullptr &&
                      getenv("AULTRAI_NO_MOE_GROUPED") == nullptr;
    const bool allg_layer = allg && L.fmt_ge == 1 && L.fmt_ue == 1 && L.fmt_de == 1;
    auto allg_fallback = [&](const char* which) {
        static bool warned = false;
        if (!warned) {
            logi("[moe] AULTRAI_MOE_ALLG: %s Q4_K shape not groupable "
                 "(cols must be a 256 multiple and <= 2048); using the old m8w arm", which);
            warned = true;
        }
    };
            if (getenv("AULTRAI_SKIP_MOE")) { /* debug bisect: skip the FFN entirely */ }
            else {
            bool route_chain_done = false; // fused router+top-k+sort ran this layer
            const uint32_t nfe = (uint32_t)cfg.n_ff_exp;
            const uint32_t nact = (uint32_t)cfg.n_expert_used * nfe;
            // force_i8: router MUST match the decode gv bit-for-bit. The f16-coopmat
            // variant rounds int products (127*127 > f16 exact range) -> borderline
            // top-8 selections FLIP -> whole MoE output diverges (measured: batch vs
            // seq rel 0.60 on a 12-token prompt, top1 mismatch). int8 dp4a == gv.
            if (act_off_.TRACE) { // T-071: snapshot pre-MoE residual (RES is dead past
                // residual add). DEBUG-ONLY: unconditional it cost one dispatch+barrier
                // per layer on decode (measured 2026-10-31: 123 sites, AULTRAI_X_TRACE off).
                PC cp{}; cp.u[0] = act_off_.X; cp.u[1] = act_off_.RES;
                cp.u[2] = (uint32_t)M * (uint32_t)cfg.n_embd;
                dispatch(p_copyf_, (uint32_t)M * ((uint32_t)cfg.n_embd + 255) / 256, cp,
                         "pre trace xp");
            }
            if (!no_rt) {
            if (caps_.f32_router) {
                // F32 router: read the normed input before it is quantised. The
                // lane reduction matches gemv_f32 exactly, so M=1 (decode) and
                // the batched rows agree bit-for-bit.
                PC g{};
                g.u[0] = L.rt_f32;
                g.u[1] = act_off_.XB;
                g.u[2] = act_off_.MOE_LOG;
                g.u[3] = (uint32_t)cfg.n_expert;
                g.u[4] = (uint32_t)E;
                g.u[5] = (uint32_t)M;
                g.u[6] = (uint32_t)cfg.n_expert;
                // Tiled prefill path (gemm_f32_tiled.comp): one workgroup =
                // 4 expert rows x 32 tokens, weight staged once in LDS. The
                // per-output lane reduction is unchanged, so the logits are
                // bit-identical. Decode (M < 8) and cols > 2048 keep the old
                // GEMV-shaped kernel; AULTRAI_MOE_ROUTER_OLD forces it too.
                constexpr uint32_t kTileRows = 4u, kTileToks = 32u;
                const bool router_old = getenv("AULTRAI_MOE_ROUTER_OLD") != nullptr;
                const bool tile_ok = !router_old && M >= 8 && E <= 2048 &&
                                     p_gemm_f32_tiled_ != VK_NULL_HANDLE;
                // DEC-ROUTER-TOPK: at M=1 the f32 router matmul and the
                // top-k/sort chain are one dispatch (route_chain mode 2: the
                // last matmul workgroup runs the chain). n_exp > 512 keeps the
                // old path (the map's 512-slot limit).
                // AULTRAI_ROUTE_CHAIN_OLD=1 restores all three old dispatches.
                const bool route_chain_ok = M == 1 && !router_old &&
                                            getenv("AULTRAI_ROUTE_CHAIN_OLD") == nullptr &&
                                            (uint32_t)cfg.n_expert <= 512u &&
                                            p_route_chain_ != VK_NULL_HANDLE;
                // NODE-router (default ON since the 2026-12-11 clean run): mode
                // 3, the R1 retile (40 WGs) + R2 rank top-k + R3 shuffle scans.
                // Byte-identical map; AULTRAI_NO_ROUTE_FAST restores mode 2.
                const bool route_fast = route_chain_ok &&
                                        getenv("AULTRAI_NO_ROUTE_FAST") == nullptr &&
                                        (uint32_t)cfg.n_expert <= 256u;
                g.u[7] = kTileToks;
                if (route_chain_ok) {
                    PC r{};
                    r.u[0] = route_fast ? 3u : 2u;              // 2: fused, 3: fast
                    r.u[1] = L.rt_f32;                          // wf_off
                    r.u[2] = act_off_.XB;                       // x_off
                    r.u[3] = act_off_.MOE_LOG;                  // logits_off
                    r.u[4] = (uint32_t)cfg.n_expert;            // rows
                    r.u[5] = (uint32_t)E;                       // cols
                    r.u[6] = (uint32_t)M;                       // ntok
                    r.u[7] = (uint32_t)cfg.n_expert_used;       // k == nslot
                    r.u[8] = (caps_.sigmoid_route ? 1u : 0u) | (L.exp_b ? 2u : 0u);
                    r.u[9] = L.exp_b;                           // bias_off
                    const float rs0 = cfg.expert_weights_scale;
                    memcpy(&r.u[10], &rs0, 4);                  // scale_bits
                    r.u[11] = 16u + 2u * (uint32_t)M * (uint32_t)cfg.n_expert_used; // map_off
                    const uint32_t rows_per_wg = route_fast ? 4u : 8u;
                    dispatch2(p_route_chain_, ((uint32_t)cfg.n_expert + rows_per_wg - 1u) /
                                                  rows_per_wg,
                              (uint32_t)M, r, "pre moe route_chain");
                    route_chain_done = true;
                } else if (tile_ok) {
                    dispatch2(p_gemm_f32_tiled_,
                              ((uint32_t)cfg.n_expert + kTileRows - 1u) / kTileRows,
                              ((uint32_t)M + kTileToks - 1u) / kTileToks, g,
                              "pre moe router f32");
                } else {
                    if (!router_old && M >= 8 && E > 2048) {
                        static bool warned = false;
                        if (!warned) {
                            logi("[moe] router tile: cols %d > 2048, using gemm_f32", E);
                            warned = true;
                        }
                    }
                    dispatch2(p_gemm_f32_, (uint32_t)cfg.n_expert, (uint32_t)M, g,
                              "pre moe router f32");
                }
            } else {
            gemm(L.rt_q, L.rt_s, (uint32_t)cfg.n_expert, (uint32_t)E, act_off_.MOE_LOG,
                 (uint32_t)cfg.n_expert, "pre moe router", L.fmt_rt, true);
            }
            if (act_off_.TRACE) { // router logits of the last token (prefill==decode check)
                PC pc{};
                pc.u[0] = act_off_.MOE_LOG;
                pc.u[1] = act_off_.TRACE + (uint32_t)(cfg.n_layers + 1) * (uint32_t)E;
                pc.u[2] = (uint32_t)cfg.n_expert;
                dispatch(p_trace_x_, ((uint32_t)cfg.n_expert + 255) / 256, pc, "pre trace router");
            }
            if (!route_chain_done) {
                PC pc{};
                pc.u[0] = act_off_.MOE_LOG;
                pc.u[1] = (uint32_t)cfg.n_expert;
                pc.u[2] = (uint32_t)cfg.n_expert_used;
                pc.u[3] = (uint32_t)cfg.n_expert;
                pc.u[4] = (caps_.sigmoid_route ? 1u : 0u) | (L.exp_b ? 2u : 0u);
                pc.u[5] = L.exp_b;
                const float rs = cfg.expert_weights_scale;
                memcpy(&pc.u[6], &rs, 4);
                dispatch2(p_moe_route_b_, 1, (uint32_t)M, pc, "pre moe route_b");
            }
            } // AULTRAI_SKIP_MOE_RT
            // Expert grouping: sort the (token,slot) pairs by expert once, then run
            // one grouped pass per matrix. The grouped kernel reads an expert's
            // weights once for all of its tokens instead of once per token.
            // Grouped prefill kernels exist for IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S,
            // IQ1_M, native Q4_K/Q5_K/Q3_K and Q2_K (qwen4exp).
            // AULTRAI_MOE_NO_GROUP_IQ pins the pre-2026-12-06 set (no IQ2_XS/
            // IQ2_S/IQ1_S/IQ1_M grouping) for an A/B of the new kernels.
            const bool no_group_iq = getenv("AULTRAI_MOE_NO_GROUP_IQ") != nullptr;
            const bool old_ge = L.fmt_ge == 7 || L.fmt_ge == 1 || L.fmt_ge == 2 ||
                                L.fmt_ge == 13 || L.fmt_ge == 10;
            // The decode graph is this same batched builder with M=1 ("decode:
            // M=1 grids, batched numerics" in model.cpp), so grouping MUST be
            // gated on M: with one entry per expert the sort + per-entry
            // partial/reduce passes only add work, and they bypass the batched
            // kernels' 4-rows-per-warp wide down (a 16-entry grouped stage
            // underfills completely at one entry per expert). Measured: decode
            // 19.4 -> 18.3 t/s while the fmt 8/9/11/12 layers were grouped at M=1.
            // Small-M verify (M=2..5): at 2-3 tokens across 128-256 experts almost
            // every active expert has 1 entry, so grouping only pays sort + reduce +
            // underfilled 16-entry tiles. Keep M<8 on moe_gemv_b (bit-exact with M=1).
            const int grp_min_m = getenv("AULTRAI_MOE_GROUP_SMALL_M") ? 2 : 8;
            const bool grouped_gu =
                M >= grp_min_m && (L.fmt_ge == L.fmt_ue) &&
                moe_pipe_grouped(L.fmt_ge) != VK_NULL_HANDLE &&
                (no_group_iq ? old_ge : true) &&
                getenv("AULTRAI_MOE_NO_GROUP") == nullptr;
            const bool grouped_dn =
                grouped_gu &&
                (no_group_iq ? (L.fmt_de == L.fmt_ge || (L.fmt_ge == 10 && L.fmt_de == 13))
                             : moe_pipe_grouped(L.fmt_de) != VK_NULL_HANDLE) &&
                getenv("AULTRAI_MOE_NO_GROUP_DN") == nullptr;
            // Compact IQ3_S experts (fmt 22) have no 4-row/subgroup kernel; the
            // wide-row one covers gate/up (4 passes) and down (1 pass). Gated to
            // M>=32 like the IQ2 wide down (a 16-entry stage underfills below it).
            const bool g22 = p_gemm_iq3sc_moe_gwd_ != VK_NULL_HANDLE && M >= 32 &&
                             getenv("AULTRAI_MOE_NO_G22") == nullptr;
            const bool wide22_gu = g22 && L.fmt_ge == 22 && L.fmt_ue == 22;
            const bool wide22_dn = g22 && L.fmt_de == 22;
            auto emit_wide22 = [&](uint64_t q, uint64_t so, uint32_t rows, uint32_t cols,
                                   uint32_t out, uint32_t stride, uint32_t flags,
                                   const char* label) {
                // 9-field PC: wq_off, map_off, sc_off, cols, out_off, rows, flags,
                // nslot, stride (the prefill helpers push all 48 B of PC).
                PC m{};
                m.u[0] = (uint32_t)(q / 16);
                m.u[1] = 16u + 2u * (uint32_t)M * (uint32_t)cfg.n_expert_used; // map_off
                m.u[2] = (uint32_t)(so / 4); // compact side data is u32-indexed
                m.u[3] = cols;
                m.u[4] = out;
                m.u[5] = rows;
                m.u[6] = flags;
                m.u[7] = (uint32_t)cfg.n_expert_used;
                m.u[8] = stride;
                dispatch2(p_gemm_iq3sc_moe_gwd_, egrid, (rows + 255u) / 256u, m, label);
            };
            // The fused M=1 route chain already wrote the sort map.
            bool map_ready = route_chain_done; // sorted (expert -> entries) map written this layer
            // Wave 2b expert-major Q4_K gate/up tile (AULTRAI_MOE_TILE, default
            // OFF). Same guards as the grouped path plus BN=64 and the
            // moe_sort_b 512-expert limit; AULTRAI_NO_MOE_GROUPED wins. A shape
            // that does not fit keeps the old arm and logs once.
            const bool tile_flag = getenv("AULTRAI_MOE_TILE") != nullptr &&
                                   getenv("AULTRAI_NO_MOE_GROUPED") == nullptr;
            const bool tile_layer = tile_flag && M >= 32 && L.fmt_ge == 1 && L.fmt_ue == 1 &&
                                    (nfe % 64u) == 0u && (E % 256u) == 0u &&
                                    (uint32_t)cfg.n_expert <= 512u &&
                                    p_moe_q4k_ema_ != VK_NULL_HANDLE;
            if (tile_flag && !tile_layer && grouped_gu && L.fmt_ge == 1 && L.fmt_ue == 1) {
                static bool tile_warned = false;
                if (!tile_warned) {
                    logi("[moe] AULTRAI_MOE_TILE: Q4_K gate/up shape not tileable "
                         "(M=%d, cols=%d, nfe=%u, experts=%u); using the old arm",
                         M, E, nfe, (uint32_t)cfg.n_expert);
                    tile_warned = true;
                }
            }
            if (grouped_gu || wide22_gu) {
                PC pc{};
                pc.u[0] = 16u + 2u * (uint32_t)M * (uint32_t)cfg.n_expert_used; // map_off
                pc.u[1] = (uint32_t)cfg.n_expert;
                pc.u[2] = (uint32_t)cfg.n_expert_used;
                pc.u[3] = (uint32_t)M;
                dispatch(p_moe_sort_b_, 1, pc, "pre moe sort_b");
                map_ready = true;
                if (!no_gu) {
                VkPipeline ag16 = allg_layer ? g16_pipe(1u, (uint32_t)E, true)
                                              : VK_NULL_HANDLE;
                if (allg_layer && ag16 == VK_NULL_HANDLE) allg_fallback("gate/up");
                if (wide22_gu) {
                    emit_wide22(L.ge_q, L.ge_s, nfe, (uint32_t)E, act_off_.MOE_GU, L.ge_stride,
                                4u, "pre moe g22 gate");
                    emit_wide22(L.ue_q, L.ue_s, nfe, (uint32_t)E, act_off_.MOE_UP, L.ue_stride,
                                4u, "pre moe g22 up");
                } else if (tile_layer) {
                    // Expert-major Q4_K gate/up tile: one workgroup per (expert,
                    // 128-row tile) over the sorted entry list, 32-entry chunks.
                    auto tile_gu = [&](uint64_t q, uint32_t out, uint32_t stride,
                                       const char* label) {
                        PC m{};
                        m.u[0] = (uint32_t)(q / 16);
                        m.u[1] = 16u + 2u * (uint32_t)M * (uint32_t)cfg.n_expert_used;
                        m.u[2] = (uint32_t)E;
                        m.u[3] = out;
                        m.u[4] = nfe;
                        m.u[5] = 4u;
                        m.u[6] = (uint32_t)cfg.n_expert_used;
                        m.u[7] = stride;
                        dispatch2(p_moe_q4k_ema_, (uint32_t)cfg.n_expert,
                                  (nfe + 127u) / 128u, m, label);
                    };
                    tile_gu(L.ge_q, act_off_.MOE_GU, L.ge_stride, "pre moe tile gate");
                    tile_gu(L.ue_q, act_off_.MOE_UP, L.ue_stride, "pre moe tile up");
                } else if (allg_layer && ag16 != VK_NULL_HANDLE) {
                    // AULTRAI_MOE_ALLG: same-format Q4_K gate/up through the
                    // grouped-exact kernel (per-entry output, no routing
                    // weight, exactly the flags the mixed path uses).
                    mg_dispatch(ag16, L.ge_q, L.ge_s, nfe, (uint32_t)E, act_off_.MOE_GU,
                                L.ge_stride, 4u, "pre moe g16 gate");
                    mg_dispatch(ag16, L.ue_q, L.ue_s, nfe, (uint32_t)E, act_off_.MOE_UP,
                                L.ue_stride, 4u, "pre moe g16 up");
                } else if ((coopmat_ || p_moe_q4k_m8_ != VK_NULL_HANDLE) &&
                    !getenv("AULTRAI_NO_MOE_CM") && L.fmt_ge == 1 && L.fmt_ue == 1 &&
                    (nfe % 64) == 0 && getenv("AULTRAI_MOE_CM_NO_GU") == nullptr &&
                    // LFM2.5-8B-A1B: the Q4_K m8/cm gate/up arm drifts from the
                    // grouped-exact kernel at this model's expert shape and flips
                    // the post-prompt top-1; keep the verified grouped arm until
                    // the m8wf numerics are fixed.
                    !caps_.shortconv) {
                    // m8 needs cols%1024==0 (its 64-word passes); otherwise stay on coopmat
                    const bool use_m8 = (p_moe_q4k_m8_ != VK_NULL_HANDLE ||
                                         p_moe_q4k_m8b_ != VK_NULL_HANDLE) &&
                                        (E % 1024u) == 0u;
                    auto moe_cm = [&](uint64_t q, uint32_t out, uint32_t stride) {
                        PC m{};
                        m.u[0] = (uint32_t)(q / 16);
                        m.u[1] = 16u + 2u * (uint32_t)M * (uint32_t)cfg.n_expert_used;
                        m.u[2] = (uint32_t)E;
                        m.u[3] = out;
                        m.u[4] = nfe;
                        m.u[5] = 4u;
                        m.u[6] = (uint32_t)cfg.n_expert_used;
                        m.u[7] = stride;
                        if (p_moe_q4k_m8wf_ != VK_NULL_HANDLE && (nfe % 256u) == 0u &&
                            (E % 1024u) == 0u) {
                            // flat (expert,16-entry tile) worklist from sort_b;
                            // E + total/16 is a safe upper bound on the count.
                            const uint32_t tc = (uint32_t)std::min<size_t>(
                                1024, (size_t)cfg.n_expert +
                                          ((size_t)M * cfg.n_expert_used + 15u) / 16u);
                            dispatch2(p_moe_q4k_m8wf_, tc, (nfe + 255u) / 256u, m,
                                      "pre moe cmf gate");
                        } else if (p_moe_q4k_m8w_ != VK_NULL_HANDLE && (nfe % 256u) == 0u &&
                            (E % 1024u) == 0u)
                            dispatch2(p_moe_q4k_m8w_, egrid, (nfe + 255u) / 256u, m,
                                      "pre moe cm gate");
                        else if (use_m8)
                            dispatch2(p_moe_q4k_m8b_ != VK_NULL_HANDLE ? p_moe_q4k_m8b_
                                                                        : p_moe_q4k_m8_,
                                      egrid, (nfe + 15) / 16, m,
                                      "pre moe cm gate");
                        else if (p_moe_q4k_cmz_ != VK_NULL_HANDLE) {
                            // flat (expert,tile) worklist: gx = descriptor count
                            const uint32_t tc = (uint32_t)std::min<size_t>(
                                512, (size_t)cfg.n_expert +
                                     ((size_t)M * cfg.n_expert_used + 15u) / 16u);
                            dispatch2(p_moe_q4k_cmz_, tc, (nfe + 63) / 64, m,
                                      "pre moe cm gate");
                        }
                        else
                            dispatch2(p_moe_q4k_cm_, egrid, (nfe + 63) / 64, m,
                                      "pre moe cm gate");
                    };
                    moe_cm(L.ge_q, act_off_.MOE_GU, L.ge_stride);
                    moe_cm(L.ue_q, act_off_.MOE_UP, L.ue_stride);
                } else {
                    moe_gemv_g(L.ge_q, nfe, (uint32_t)E, act_off_.MOE_GU, L.ge_stride, 4u, L.fmt_ge);
                    moe_gemv_g(L.ue_q, nfe, (uint32_t)E, act_off_.MOE_UP, L.ue_stride, 4u, L.fmt_ue);
                }
                } // AULTRAI_SKIP_MOE_GU
            } else if (!no_gu) {
                // O2g: group the per-token GEMV layers with the LDS-staged
                // exact kernel (gate and up may have different formats).
                VkPipeline g6 = g16_gu ? g16_pipe(L.fmt_ge, (uint32_t)E, true) : VK_NULL_HANDLE;
                VkPipeline u6 = g16_gu ? g16_pipe(L.fmt_ue, (uint32_t)E, true) : VK_NULL_HANDLE;
                // Mixed gate/up formats (MiniCPM5 L1-L6: Q4_K gate, Q6_K up;
                // L27: Q6_K gate, Q8_0 up) could not use the fmt-equality flat
                // arm, so the Q6_K up ran the per-token batched GEMV. Run each
                // matrix through the flat (expert,16-entry tile) worklist with
                // its own format over the same sorted list: Q4_K through
                // m8wf, Q6_K through q6kwf. A matrix without a flat kernel
                // keeps its g16 / GEMV arm. Default ON after the 2026-12-09
                // A/B (pp512 1320 -> 1124 ms, pp2048 7244 -> 6475 ms);
                // AULTRAI_NO_MOE_MIXED_FLAT restores the grouped/GEMV arm and
                // AULTRAI_NO_MOE_GROUPED wins over it. Gated to M >= 32 like the
                // other wide-row arms: a 16-entry stage underfills below it, so
                // decode/verify rows (M=1,2,7) keep the grouped/GEMV arm.
                const bool mixed_flat = M >= 32 &&
                                        getenv("AULTRAI_NO_MOE_GROUPED") == nullptr &&
                                        getenv("AULTRAI_NO_MOE_CM") == nullptr &&
                                        getenv("AULTRAI_NO_MOE_MIXED_FLAT") == nullptr;
                auto flat_pipe = [&](uint8_t fmt) -> VkPipeline {
                    if (fmt == 1) return p_moe_q4k_m8wf_;
                    if (fmt == 4) return p_moe_q6k_m8wf_;
                    return VK_NULL_HANDLE;
                };
                const bool flat_shape = (nfe % 256u) == 0u && (E % 1024u) == 0u;
                VkPipeline fg = (mixed_flat && flat_shape) ? flat_pipe(L.fmt_ge) : VK_NULL_HANDLE;
                VkPipeline fu = (mixed_flat && flat_shape) ? flat_pipe(L.fmt_ue) : VK_NULL_HANDLE;
                if (mixed_flat && (fg == VK_NULL_HANDLE && fu == VK_NULL_HANDLE)) {
                    static bool flat_warned = false;
                    if (!flat_warned && (p_moe_q4k_m8wf_ == VK_NULL_HANDLE ||
                                         p_moe_q6k_m8wf_ == VK_NULL_HANDLE)) {
                        logi("[moe] AULTRAI_MOE_MIXED_FLAT set but the flat Q4_K/Q6_K "
                             "gate/up kernels or the shape guard are missing; using the old arm");
                        flat_warned = true;
                    }
                }
                // Fused M=1 gate+up+SwiGLU for fmt 20: one dispatch, one dyn/AQ/gtbl
                // pass, gate and up weight fetches in flight. The per-matrix FP
                // expression and the 64-lane subgroupAdd are unchanged; the final
                // FP expression matches swiglu_batch.comp exactly.
                const bool fuse_env = getenv("AULTRAI_NO_MOE_GU_FUSE") == nullptr;
                const bool fuse_gu20 = fuse_env && M == 1 && !no_sw &&
                                       L.fmt_ge == 20u && L.fmt_ue == 20u &&
                                       p_gemv_iq3xxs_c_moe_b_ != VK_NULL_HANDLE;
                const bool fuse_gu22 = fuse_env && M == 1 && !no_sw &&
                                       L.fmt_ge == 22u && L.fmt_ue == 22u &&
                                       p_gemv_iq3s_c_moe_b_ != VK_NULL_HANDLE;
                // AULTRAI_MOE_FUSE_Q8 (default off): the non-IQ3 expert formats
                // fuse gate+up+SwiGLU+Q8 into one dispatch. The activation comes
                // from package A's mirrored XB Q8, so the Q8 output at offset 0
                // cannot race the input.
                static const char* moe_fuse_q8_env = getenv("AULTRAI_MOE_FUSE_Q8");
                static const bool moe_fuse_q8 =
                    moe_fuse_q8_env && moe_fuse_q8_env[0] == '1' && moe_fuse_q8_env[1] == 0;
                const bool fuse_gu_iq2s = moe_fuse_q8 && M == 1 && !no_sw &&
                                          L.fmt_ge == 9u && L.fmt_ue == 9u &&
                                          (nfe % 32u) == 0u && pd.xb_dup_blk != 0u &&
                                          p_gemv_iq2s_moe_b_ != VK_NULL_HANDLE;
                if (fuse_gu_iq2s) {
                    static bool fused_logged = false;
                    if (!fused_logged) {
                        logi("[pre moe] fused=1 fmt=9 rows=%u cols=%u mirror=%u", nfe,
                             (uint32_t)E, pd.xb_dup_blk);
                        fused_logged = true;
                    }
                    PC f{};
                    f.u[0] = (uint32_t)(L.ge_q / 16u); // gate weight (uvec4)
                    f.u[1] = 0u;                       // gate scales (in-record)
                    f.u[2] = (uint32_t)E;              // cols
                    f.u[3] = 0xFFFFFFFFu;              // out (unused: Q8 at 0)
                    f.u[4] = nfe;                      // rows
                    f.u[5] = 4u | 32u | 64u;           // per-slot out + fuse + Q8
                    f.u[6] = (uint32_t)cfg.n_expert_used;
                    f.u[7] = L.ge_stride;
                    f.u[8] = (uint32_t)(L.ue_q / 16u); // up weight (uvec4)
                    f.u[9] = L.ue_stride;
                    f.u[10] = pd.xb_dup_blk * 2u;      // mirrored activation (uvec4)
                    f.u[11] = 0u;
                    dispatch2(p_gemv_iq2s_moe_b_, (uint32_t)cfg.n_expert_used, nfe / 32u, f,
                              "pre moe gu+q8");
                    gu_swiglu_done = true;
                    gu_q8_done = true;
                } else if (fuse_gu20 || fuse_gu22) {
                    PC f{};
                    f.u[0] = (uint32_t)(L.ge_q / 16);
                    f.u[1] = (uint32_t)(L.ge_s / 4);
                    f.u[2] = (uint32_t)E;
                    f.u[3] = act_off_.MOE_GU;
                    f.u[4] = nfe;
                    f.u[5] = 4u | 32u; // per-slot out + fused gate+up+swiglu
                    f.u[6] = (uint32_t)cfg.n_expert_used;
                    f.u[7] = L.ge_stride;
                    f.u[8] = (uint32_t)(L.ue_q / 16);
                    f.u[9] = (uint32_t)(L.ue_s / 4);
                    f.u[10] = L.ue_stride;
                    dispatch2(fuse_gu20 ? p_gemv_iq3xxs_c_moe_b_ : p_gemv_iq3s_c_moe_b_,
                              1u, (nfe + 3u) / 4u, f, "pre moe gu+swiglu");
                    gu_swiglu_done = true;
                } else if (fg != VK_NULL_HANDLE || fu != VK_NULL_HANDLE) {
                    mg_sort();
                    map_ready = true;
                    const uint32_t map_off = 16u + 2u * (uint32_t)M * (uint32_t)cfg.n_expert_used;
                    const uint32_t tc = (uint32_t)std::min<size_t>(
                        1024, (size_t)cfg.n_expert +
                                  ((size_t)M * cfg.n_expert_used + 15u) / 16u);
                    auto emit_flat = [&](uint8_t fmt, VkPipeline pl, uint64_t q, uint64_t so,
                                         uint32_t out, uint32_t stride, const char* lab) {
                        PC m{};
                        if (fmt == 1) {  // moe_gemm_q4k_m8wf PC
                            m.u[0] = (uint32_t)(q / 16);
                            m.u[1] = map_off;
                            m.u[2] = (uint32_t)E;
                            m.u[3] = out;
                            m.u[4] = nfe;
                            m.u[5] = 4u;
                            m.u[6] = (uint32_t)cfg.n_expert_used;
                            m.u[7] = stride;
                        } else {         // moe_gemm_q6k_m8wf PC
                            m.u[0] = (uint32_t)(q / 16);
                            m.u[1] = (uint32_t)(so / 2);
                            m.u[2] = map_off;
                            m.u[3] = (uint32_t)E;
                            m.u[4] = out;
                            m.u[5] = nfe;
                            m.u[6] = 4u;
                            m.u[7] = (uint32_t)cfg.n_expert_used;
                            m.u[8] = stride;
                        }
                        char lb[40];
                        snprintf(lb, sizeof lb, "pre moe flat %s", lab);
                        dispatch2(pl, tc, (nfe + 255u) / 256u, m, lb);
                    };
                    if (fg != VK_NULL_HANDLE)
                        emit_flat(L.fmt_ge, fg, L.ge_q, L.ge_s, act_off_.MOE_GU, L.ge_stride,
                                  "gate");
                    else if (g6 != VK_NULL_HANDLE)
                        mg_dispatch(g6, L.ge_q, L.ge_s, nfe, (uint32_t)E, act_off_.MOE_GU,
                                    L.ge_stride, 4u, "pre moe g16 gate");
                    else
                        moe_gemv_b(L.ge_q, L.ge_s, nfe, (uint32_t)E, act_off_.MOE_GU, L.fmt_ge,
                                   L.ge_stride, 4u, "pre moe gate");
                    if (fu != VK_NULL_HANDLE)
                        emit_flat(L.fmt_ue, fu, L.ue_q, L.ue_s, act_off_.MOE_UP, L.ue_stride,
                                  "up");
                    else if (u6 != VK_NULL_HANDLE)
                        mg_dispatch(u6, L.ue_q, L.ue_s, nfe, (uint32_t)E, act_off_.MOE_UP,
                                    L.ue_stride, 4u, "pre moe g16 up");
                    else
                        moe_gemv_b(L.ue_q, L.ue_s, nfe, (uint32_t)E, act_off_.MOE_UP, L.fmt_ue,
                                   L.ue_stride, 4u, "pre moe up", true);
                } else if (g16_gu && (g6 != VK_NULL_HANDLE || u6 != VK_NULL_HANDLE)) {
                    mg_sort();
                    map_ready = true;
                    if (g6 != VK_NULL_HANDLE)
                        mg_dispatch(g6, L.ge_q, L.ge_s, nfe, (uint32_t)E, act_off_.MOE_GU,
                                    L.ge_stride, 4u, "pre moe g16 gate");
                    else
                        moe_gemv_b(L.ge_q, L.ge_s, nfe, (uint32_t)E, act_off_.MOE_GU, L.fmt_ge,
                                   L.ge_stride, 4u, "pre moe gate");
                    if (u6 != VK_NULL_HANDLE)
                        mg_dispatch(u6, L.ue_q, L.ue_s, nfe, (uint32_t)E, act_off_.MOE_UP,
                                    L.ue_stride, 4u, "pre moe g16 up");
                    else
                        moe_gemv_b(L.ue_q, L.ue_s, nfe, (uint32_t)E, act_off_.MOE_UP, L.fmt_ue,
                                   L.ue_stride, 4u, "pre moe up", true);
                } else {
                // GEMM2: group each expert format on its own (MiniCPM5's mixed
                // gate Q4_K / up Q6_K layers cannot use the fmt-equality grouped
                // arm). Bit-identical to the per-token gemv path it replaces.
                VkPipeline pg = g2gu ? mg_gu_pipe(L.fmt_ge) : VK_NULL_HANDLE;
                VkPipeline pu = g2gu ? mg_gu_pipe(L.fmt_ue) : VK_NULL_HANDLE;
                if (gemm2 && (pg != VK_NULL_HANDLE || pu != VK_NULL_HANDLE) &&
                    (E % 256u) == 0u) {
                    mg_sort();
                    map_ready = true;
                    if (pg != VK_NULL_HANDLE)
                        mg_dispatch(pg, L.ge_q, L.ge_s, nfe, (uint32_t)E, act_off_.MOE_GU,
                                    L.ge_stride, 4u, "pre moe mg gate");
                    else
                        moe_gemv_b(L.ge_q, L.ge_s, nfe, (uint32_t)E, act_off_.MOE_GU, L.fmt_ge,
                                   L.ge_stride, 4u, "pre moe gate");
                    if (pu != VK_NULL_HANDLE)
                        mg_dispatch(pu, L.ue_q, L.ue_s, nfe, (uint32_t)E, act_off_.MOE_UP,
                                    L.ue_stride, 4u, "pre moe mg up");
                    else
                        moe_gemv_b(L.ue_q, L.ue_s, nfe, (uint32_t)E, act_off_.MOE_UP, L.fmt_ue,
                                   L.ue_stride, 4u, "pre moe up", true);
                } else {
                moe_gemv_b(L.ge_q, L.ge_s, nfe, (uint32_t)E, act_off_.MOE_GU, L.fmt_ge, L.ge_stride,
                           4u, "pre moe gate");
                moe_gemv_b(L.ue_q, L.ue_s, nfe, (uint32_t)E, act_off_.MOE_UP, L.fmt_ue, L.ue_stride,
                           4u, "pre moe up", true);
                }
                } // grouped g16
            }
            if (pd.hold_bar) *pd.hold_bar = false;
            if (!no_sw) {
            if (!gu_swiglu_done) {
                PC pc{};
                pc.u[0] = act_off_.MOE_GU;
                pc.u[1] = act_off_.MOE_UP;
                pc.u[2] = nact; // all k expert slices of one token are contiguous
                pc.u[3] = nact;
                pc.u[4] = nact;
                dispatch(p_swiglu_b_, (uint32_t)M * ((nact + 255) / 256), pc, "pre moe swiglu");
            }
            if (!gu_q8_done) quantize(act_off_.MOE_GU, (uint32_t)M * nact);
            } // AULTRAI_SKIP_MOE_SW
            // down accumulates straight into the residual X
            if (!no_dn) {
            // q4k down joins the coopmat grouped path (2026-10-31): the dp4a
            // grouped gemv cost 1148 ms/chunk vs 228 ms for the same shape in
            // q6k cmz - moe_gemm_q4k_cmz gained flags bit3 (rw) for exactly this.
            // Q6_K down also does not need matching GU formats; cm streams the
            // expert once. (Q4_K down is handled by m8wd_dn above.)
            const bool cm_dn = coopmat_ && !getenv("AULTRAI_NO_MOE_CM") &&
                               (E % 64) == 0 && getenv("AULTRAI_MOE_CM_NO_DN") == nullptr &&
                               (L.fmt_de == 4 || (L.fmt_de == 1 && p_moe_q4k_cmz_ != VK_NULL_HANDLE));
            const bool m8_dn = p_moe_q6k_m8_ != VK_NULL_HANDLE && grouped_gu && L.fmt_de == 4 &&
                               getenv("AULTRAI_MOE_DN_M8") != nullptr;
                               // Back to opt-in 2026-11-02 evening: the micro
                               // (NC=128 -> 32 entries/expert) said m8 was 11 %
                               // faster, but the MODEL profile says the opposite
                               // by 1.6x (292 vs ~184 ms for 20 layers) because
                               // cm streams the expert once while m8 re-reads it
                               // per 16-entry block and production routing is
                               // skewed. Model wins over micro here.
            // Q4_K down does not need the gate/up formats to match: the sort
            // map is built by whichever grouped GU arm ran (or mg_sort below).
            // This keeps the 5 mixed Q4_K-down layers off the slow mg16 arm.
            // The wide-row kernel stages full 512-value passes (NW=32 words) and
            // returns without writing anything when K is not a 512 multiple
            // (LFM2.5-8B-A1B down K=1792): the reduce would then sum stale
            // partials. Only dispatch it for shapes it actually covers.
            const bool m8wd_dn = p_moe_q4k_m8wd_ != VK_NULL_HANDLE &&
                                 L.fmt_de == 1 && (nfe % 512u) == 0u &&
                                 getenv("AULTRAI_MOE_NO_DN_M8WD") == nullptr;
            const bool q8_dn = p_moe_q8_m8_ != VK_NULL_HANDLE && grouped_gu && L.fmt_de == 0 &&
                               getenv("AULTRAI_DN_Q8") != nullptr && (nfe % 16u) == 0u;
            // Mixed-format down through the flat (expert,16-entry tile)
            // worklist: Q6_K/Q5_K/Q8_0 each have their own wide-row arm over
            // the same sorted map and per-entry partial contract as m8wd/g16.
            // Same gate as the mixed gate/up flat arm; AULTRAI_NO_MOE_MIXED_FLAT
            // restores the old cm/g16 path. Shape: a 512-value pass, the
            // production ffn_down K. A missing pipe keeps the old arm. Gated to
            // M >= 32 like the mixed gate/up arm above (same 16-entry stage).
            const bool mixed_flat_dn = M >= 32 &&
                                       getenv("AULTRAI_NO_MOE_GROUPED") == nullptr &&
                                       getenv("AULTRAI_NO_MOE_CM") == nullptr &&
                                       getenv("AULTRAI_NO_MOE_MIXED_FLAT") == nullptr;
            auto flat_dn_pipe = [&](uint8_t fmt) -> VkPipeline {
                if (fmt == 4) return p_moe_q6k_m8wdf_;
                if (fmt == 2) return p_moe_q5k_m8wdf_;
                if (fmt == 0) return p_moe_q8_m8wdf_;
                return VK_NULL_HANDLE;
            };
            VkPipeline fd = (mixed_flat_dn && (nfe % 512u) == 0u)
                                ? flat_dn_pipe(L.fmt_de) : VK_NULL_HANDLE;
            // AULTRAI_MOE_ALLG: all-Q4_K down takes the grouped-exact kernel
            // before the m8wd wide arm it currently uses. g16_pipe's cols
            // guard applies; otherwise the m8wd/cm arm runs and we log once.
            VkPipeline ad16 = allg_layer ? g16_pipe(L.fmt_de, nfe, false) : VK_NULL_HANDLE;
            if (allg_layer && ad16 == VK_NULL_HANDLE) allg_fallback("down");
            if (fd != VK_NULL_HANDLE) {
                if (!map_ready) {
                    mg_sort();
                    map_ready = true;
                }
                PC m{};
                m.u[0] = (uint32_t)(L.de_q / 16);
                m.u[1] = (L.fmt_de == 2) ? 0u : (uint32_t)(L.de_s / 2);
                m.u[2] = 16u + 2u * (uint32_t)M * (uint32_t)cfg.n_expert_used;
                m.u[3] = nfe;
                m.u[4] = act_off_.MOE_DNP;
                m.u[5] = (uint32_t)E;
                m.u[6] = 2u | 8u;
                m.u[7] = (uint32_t)cfg.n_expert_used;
                m.u[8] = (uint32_t)L.de_stride;
                const uint32_t tc = (uint32_t)std::min<size_t>(
                    1024, (size_t)cfg.n_expert +
                              ((size_t)M * cfg.n_expert_used + 15u) / 16u);
                const char* lab = L.fmt_de == 4 ? "pre moe q6k wdf down"
                                : L.fmt_de == 2 ? "pre moe q5k wdf down"
                                                : "pre moe q8 wdf down";
                dispatch2(fd, tc, ((uint32_t)E + 255u) / 256u, m, lab);
                PC rp{};
                rp.u[0] = act_off_.MOE_DNP;
                rp.u[1] = act_off_.X;
                rp.u[2] = (uint32_t)E;
                rp.u[3] = (uint32_t)cfg.n_expert_used;
                dispatch(p_moe_reduce_b_, (uint32_t)M * (((uint32_t)E + 255u) / 256u), rp,
                         "pre moe dn sum");
            } else if (q8_dn) {
                // Q8_0-expanded down (AULTRAI_DN_Q8): one coalesced 16-lane row
                // read + 1 dp4a stream, replaces the 13-chunk q6k unpack
                PC m{};
                m.u[0] = (uint32_t)(L.de_q / 16);
                m.u[1] = (uint32_t)(L.de_s / 2);
                m.u[2] = 16u + 2u * (uint32_t)M * (uint32_t)cfg.n_expert_used;
                m.u[3] = act_off_.MOE_DNP;
                m.u[4] = nfe;
                m.u[5] = (uint32_t)E;
                m.u[6] = L.de_stride;
                dispatch2(p_moe_q8_m8_, egrid, ((uint32_t)E + 15u) / 16u, m, "pre moe q8 down");
                PC rp{};
                rp.u[0] = act_off_.MOE_DNP;
                rp.u[1] = act_off_.X;
                rp.u[2] = (uint32_t)E;
                rp.u[3] = (uint32_t)cfg.n_expert_used;
                dispatch(p_moe_reduce_b_, (uint32_t)M * (((uint32_t)E + 255u) / 256u), rp,
                         "pre moe dn sum");
            } else if (allg_layer && ad16 != VK_NULL_HANDLE) {
                // AULTRAI_MOE_ALLG: all-Q4_K down through mg16, same per-entry
                // partial + slot-order reduce as the mixed-format g16 arm.
                if (!map_ready) {
                    mg_sort();
                    map_ready = true;
                }
                mg_dispatch(ad16, L.de_q, L.de_s, (uint32_t)E, nfe, act_off_.MOE_DNP,
                            L.de_stride, 2u | 8u, "pre moe g16 down");
                PC pc{};
                pc.u[0] = act_off_.MOE_DNP;
                pc.u[1] = act_off_.X;
                pc.u[2] = (uint32_t)E;
                pc.u[3] = (uint32_t)cfg.n_expert_used;
                dispatch(p_moe_reduce_b_, (uint32_t)M * (((uint32_t)E + 255u) / 256u), pc,
                         "pre moe dn sum");
            } else if (m8wd_dn) {
                // wide-row dp4a down: 256 rows/wg, 1 lane per row, per-entry
                // partials with the routing weight folded in (flags bit3)
                if (!map_ready) {
                    mg_sort();
                    map_ready = true;
                }
                PC m{};
                m.u[0] = (uint32_t)(L.de_q / 16);
                m.u[1] = 16u + 2u * (uint32_t)M * (uint32_t)cfg.n_expert_used;
                m.u[2] = nfe;
                m.u[3] = act_off_.MOE_DNP;
                m.u[4] = (uint32_t)E;
                m.u[5] = 2u | 8u;
                m.u[6] = (uint32_t)cfg.n_expert_used;
                m.u[7] = (uint32_t)L.de_stride;
                if (p_moe_q4k_m8wdf_ != VK_NULL_HANDLE) {
                    const uint32_t tc = (uint32_t)std::min<size_t>(
                        1024, (size_t)cfg.n_expert +
                                  ((size_t)M * cfg.n_expert_used + 15u) / 16u);
                    dispatch2(p_moe_q4k_m8wdf_, tc, ((uint32_t)E + 255u) / 256u, m,
                              "pre moe m8wdf down");
                } else
                    dispatch2(p_moe_q4k_m8wd_, egrid, ((uint32_t)E + 255u) / 256u, m,
                              "pre moe m8wd down");
                PC rp{};
                rp.u[0] = act_off_.MOE_DNP;
                rp.u[1] = act_off_.X;
                rp.u[2] = (uint32_t)E;
                rp.u[3] = (uint32_t)cfg.n_expert_used;
                dispatch(p_moe_reduce_b_, (uint32_t)M * (((uint32_t)E + 255u) / 256u), rp,
                         "pre moe dn sum");
            } else if (m8_dn) {
                // dp4a grouped down: weights stream once per expert row for ALL
                // routed tokens (the cmz shape re-streams them per 16-token z-chunk)
                PC m{};
                m.u[0] = (uint32_t)(L.de_q / 16);
                m.u[1] = (uint32_t)(L.de_s / 2);
                m.u[2] = 16u + 2u * (uint32_t)M * (uint32_t)cfg.n_expert_used;
                m.u[3] = act_off_.MOE_DNP;
                m.u[4] = nfe;
                m.u[5] = (uint32_t)E;
                m.u[6] = L.de_stride;
                dispatch2(p_moe_q6k_m8_, egrid, ((uint32_t)E + 15u) / 16u, m,
                          "pre moe m8 down");
                PC pc{};
                pc.u[0] = act_off_.MOE_DNP;
                pc.u[1] = act_off_.X;
                pc.u[2] = (uint32_t)E;
                pc.u[3] = (uint32_t)cfg.n_expert_used;
                dispatch(p_moe_reduce_b_, (uint32_t)M * (((uint32_t)E + 255u) / 256u), pc,
                         "pre moe dn sum");
            } else if (cm_dn) {
                // grouped coopmat down: the expert matrix is read once for all
                // routed entries (reference mul_mat_id shape), partials per entry
                // are summed with the routing weights already applied
                if (!map_ready) {
                    mg_sort();
                    map_ready = true;
                }
                if (L.fmt_de == 1) {
                    // Q4_K down on the gate/up kernel + bit1 (activation row per
                    // entry, MOE_GU is entry-major) + bit3 (fold rw into scatter).
                    // Replaces the dp4a grouped gemv which ran 8.6x slower here.
                    PC m{};
                    m.u[0] = (uint32_t)(L.de_q / 16);
                    m.u[1] = 16u + 2u * (uint32_t)M * (uint32_t)cfg.n_expert_used;
                    m.u[2] = nfe;
                    m.u[3] = act_off_.MOE_DNP;
                    m.u[4] = (uint32_t)E;
                    m.u[5] = 2u | 8u;
                    m.u[6] = (uint32_t)cfg.n_expert_used;
                    m.u[7] = (uint32_t)L.de_stride;
                    {   // flat tile worklist (see moe_sort_b): no empty z tiles
                        const uint32_t tc = (uint32_t)std::min<size_t>(
                            512, (size_t)cfg.n_expert +
                                 ((size_t)M * cfg.n_expert_used + 15u) / 16u);
                        dispatch2(p_moe_q4k_cmz_, tc, ((uint32_t)E + 63) / 64, m,
                                  "pre moe q4k cm down");
                    }
                } else {
                // Q6_K down: plain cm (one wg per expert row tile, streams the
                // expert once). Measured 2026-10-31: the z-split cmz RE-READS
                // the wider q6k blocks per 16-entry chunk (228 -> 397 ms);
                // cmz only pays off for q4k (1148 -> 346 ms vs dp4a gemv).
                PC m{};
                m.u[0] = (uint32_t)(L.de_q / 16);
                m.u[1] = 16u + 2u * (uint32_t)M * (uint32_t)cfg.n_expert_used;
                m.u[2] = (uint32_t)(L.de_s / 2);
                m.u[3] = nfe;
                m.u[4] = act_off_.MOE_DNP;
                m.u[5] = (uint32_t)E;
                m.u[6] = L.de_stride;
                if (p_moe_q6k_m8wd_ != VK_NULL_HANDLE && (nfe % 512u) == 0u)
                    dispatch2(p_moe_q6k_m8wd_, egrid, ((uint32_t)E + 255u) / 256u, m,
                              "pre moe q6wd down");
                else if (p_moe_q6k_cm_ != VK_NULL_HANDLE)
                    dispatch2(p_moe_q6k_cm_, egrid, ((uint32_t)E + 63) / 64, m,
                              "pre moe cm down");
                else if (p_moe_q6k_cmz_ != VK_NULL_HANDLE) {
                    const uint32_t tc = (uint32_t)std::min<size_t>(
                        512, (size_t)cfg.n_expert +
                             ((size_t)M * cfg.n_expert_used + 15u) / 16u);
                    dispatch2(p_moe_q6k_cmz_, tc, ((uint32_t)E + 63) / 64, m,
                              "pre moe cm down");
                }
                }
                PC pc{};
                pc.u[0] = act_off_.MOE_DNP;
                pc.u[1] = act_off_.X;
                pc.u[2] = (uint32_t)E;
                pc.u[3] = (uint32_t)cfg.n_expert_used;
                dispatch(p_moe_reduce_b_, (uint32_t)M * (((uint32_t)E + 255u) / 256u), pc,
                         "pre moe dn sum");
            } else if (grouped_dn) {
                // grouped down writes one partial per (token,slot); a reduce pass
                // then sums the k slots into X
                const bool gwd = p_gemm_iq2_moe_gwd_ != VK_NULL_HANDLE && nfe == 512u &&
                                 (L.fmt_de == 7 || L.fmt_de == 8 || L.fmt_de == 9) && M >= 32 &&
                                 getenv("AULTRAI_MOE_NO_GDW") == nullptr;
                if (gwd) {
                    // wide-row down: one lane per output row, 16 staged entries
                    PC m{};
                    m.u[0] = (uint32_t)(L.de_q / 16);
                    m.u[1] = 16u + 2u * (uint32_t)M * (uint32_t)cfg.n_expert_used;
                    m.u[2] = nfe;
                    m.u[3] = act_off_.MOE_DNP;
                    m.u[4] = (uint32_t)E;
                    m.u[5] = 14u | (L.fmt_de == 9 ? 32u : 0u) | (L.fmt_de == 7 ? 64u : 0u);
                    m.u[6] = (uint32_t)cfg.n_expert_used;
                    m.u[7] = (uint32_t)L.de_stride;
                    dispatch2(p_gemm_iq2_moe_gwd_, egrid, ((uint32_t)E + 255u) / 256u, m,
                              "pre moe wd down");
                } else {
                    moe_gemv_g(L.de_q, (uint32_t)E, nfe, act_off_.MOE_DNP, L.de_stride, 14u,
                               L.fmt_de);
                }
                PC pc{};
                pc.u[0] = act_off_.MOE_DNP;
                pc.u[1] = act_off_.X;
                pc.u[2] = (uint32_t)E;
                pc.u[3] = (uint32_t)cfg.n_expert_used;
                dispatch(p_moe_reduce_b_, (uint32_t)M * (((uint32_t)E + 255u) / 256u), pc,
                         "pre moe dn sum");
            } else if (wide22_dn) {
                // compact IQ3_S down through the wide-row kernel (writes one
                // partial per entry, the reduce pass folds the slots into X)
                if (!map_ready) { // gate/up were not grouped for this layer
                    PC pc{};
                    pc.u[0] = 16u + 2u * (uint32_t)M * (uint32_t)cfg.n_expert_used;
                    pc.u[1] = (uint32_t)cfg.n_expert;
                    pc.u[2] = (uint32_t)cfg.n_expert_used;
                    pc.u[3] = (uint32_t)M;
                    dispatch(p_moe_sort_b_, 1, pc, "pre moe sort_b");
                }
                emit_wide22(L.de_q, L.de_s, (uint32_t)E, nfe, act_off_.MOE_DNP, L.de_stride, 14u,
                            "pre moe g22 down");
                PC pc{};
                pc.u[0] = act_off_.MOE_DNP;
                pc.u[1] = act_off_.X;
                pc.u[2] = (uint32_t)E;
                pc.u[3] = (uint32_t)cfg.n_expert_used;
                dispatch(p_moe_reduce_b_, (uint32_t)M * (((uint32_t)E + 255u) / 256u), pc,
                         "pre moe dn sum");
            } else {
                // O2g: grouped-exact down through the LDS-staged kernel; it
                // writes the same per-entry partial the GEMV accumulated and
                // moe_reduce_b folds the slots in slot order.
                VkPipeline d6 = g16_dn ? g16_pipe(L.fmt_de, nfe, false) : VK_NULL_HANDLE;
                if (g16_dn && d6 != VK_NULL_HANDLE) {
                    if (!map_ready) {
                        mg_sort();
                        map_ready = true;
                    }
                    mg_dispatch(d6, L.de_q, L.de_s, (uint32_t)E, nfe, act_off_.MOE_DNP,
                                L.de_stride, 2u | 8u, "pre moe g16 down");
                    PC pc{};
                    pc.u[0] = act_off_.MOE_DNP;
                    pc.u[1] = act_off_.X;
                    pc.u[2] = (uint32_t)E;
                    pc.u[3] = (uint32_t)cfg.n_expert_used;
                    dispatch(p_moe_reduce_b_, (uint32_t)M * (((uint32_t)E + 255u) / 256u), pc,
                             "pre moe dn sum");
                } else {
                // GEMM2: grouped-exact down (same partial per entry the GEMV
                // wrote, then moe_reduce_b adds the slots into X in slot order).
                VkPipeline pd = g2dn ? mg_pipe(L.fmt_de) : VK_NULL_HANDLE;
                if (gemm2 && pd != VK_NULL_HANDLE && (nfe % 256u) == 0u) {
                    if (!map_ready) {
                        mg_sort();
                        map_ready = true;
                    }
                    mg_dispatch(pd, L.de_q, L.de_s, (uint32_t)E, nfe, act_off_.MOE_DNP,
                                L.de_stride, 2u | 8u, "pre moe mg down");
                    PC pc{};
                    pc.u[0] = act_off_.MOE_DNP;
                    pc.u[1] = act_off_.X;
                    pc.u[2] = (uint32_t)E;
                    pc.u[3] = (uint32_t)cfg.n_expert_used;
                    dispatch(p_moe_reduce_b_, (uint32_t)M * (((uint32_t)E + 255u) / 256u), pc,
                             "pre moe dn sum");
                } else
                moe_gemv_b(L.de_q, L.de_s, (uint32_t)E, nfe, act_off_.X, L.fmt_de, L.de_stride, 11u,
                           "pre moe down");
                } // grouped g16
            }
            } // AULTRAI_SKIP_MOE_DN
            if (cfg.n_expert_shared && !no_sh) {
                const uint32_t nfs = (uint32_t)cfg.n_ff_shexp;
                // AULTRAI_Q4_SHEXP_FUSE (default off): the Qwen4 M=1 shared
                // expert reads the mirrored XB Q8 written by hc_mix, so the
                // gate2+up+SwiGLU+Q8 pack is one dispatch and the down folds
                // sigmoid(MOE_SH) into X (gemv_q8_0 accumulate bit1).
                static const char* q4_shexp_fuse_env = getenv("AULTRAI_Q4_SHEXP_FUSE");
                static const bool q4_shexp_fuse =
                    q4_shexp_fuse_env && q4_shexp_fuse_env[0] == '1' &&
                    q4_shexp_fuse_env[1] == 0;
                const bool fuse_q8_shexp =
                    q4_shexp_fuse && pd.xb_dup_blk != 0u && L.fmt_shg == 0 &&
                    L.fmt_she == 0 && L.fmt_shu == 0 && L.fmt_shd == 0 &&
                    (nfs % 32u) == 0u && p_shexp_gu_swiglu_q8_ != VK_NULL_HANDLE;
                if (fuse_q8_shexp) {
                    static bool fused_logged = false;
                    if (!fused_logged) {
                        logi("[pre shexp] fused=1 q8 gu+down rows=%u cols=%u mirror=%u", nfs,
                             (uint32_t)E, pd.xb_dup_blk);
                        fused_logged = true;
                    }
                    PC gu{};
                    gu.u[0] = (uint32_t)(L.she_q / 16u); // gate2 weight (uvec4)
                    gu.u[1] = (uint32_t)(L.she_s / 2u);  // gate2 scales (f16)
                    gu.u[2] = (uint32_t)(L.shu_q / 16u); // up weight (uvec4)
                    gu.u[3] = (uint32_t)(L.shu_s / 2u);  // up scales (f16)
                    gu.u[4] = (uint32_t)(L.shg_q / 16u); // shared gate row (uvec4)
                    gu.u[5] = (uint32_t)(L.shg_s / 2u);  // shared gate scales (f16)
                    gu.u[6] = act_off_.MOE_SH;           // sh_out
                    gu.u[7] = (uint32_t)E;               // cols
                    gu.u[8] = nfs;                       // rows
                    gu.u[9] = pd.xb_dup_blk * 2u;        // aq input (uvec4 units)
                    gu.u[10] = pd.xb_dup_blk;            // asc input (f16 units)
                    gu.u[11] = 0xFFFFFFFFu;              // out (unused)
                    dispatch(p_shexp_gu_swiglu_q8_, nfs / 32u + 1u, gu,
                             "pre shexp gu_swiglu_q8");
                    // DIAG (default off): keep the fused gu (mirror + inline
                    // Q8) but route the down through the classic int8 GEMM +
                    // shexp_scale_b, to bisect gu vs down/fold.
                    if (getenv("AULTRAI_Q4_SHEXP_FUSE_NODOWN")) {
                        const bool force_i8 = !caps_.shexp_add;
                        gemm(L.shd_q, L.shd_s, (uint32_t)E, nfs, act_off_.MOE_SHD,
                             (uint32_t)E, "pre shexp down", L.fmt_shd, force_i8);
                        if (caps_.shexp_add) {
                            PC pc{};
                            pc.u[0] = act_off_.X;
                            pc.u[1] = act_off_.MOE_SHD;
                            pc.u[2] = (uint32_t)E;
                            pc.u[3] = (uint32_t)E;
                            pc.u[4] = (uint32_t)E;
                            dispatch(p_add_b_, (uint32_t)M * (((uint32_t)E + 255) / 256), pc,
                                     "pre shexp add");
                        } else {
                            PC pc{};
                            pc.u[0] = act_off_.X;
                            pc.u[1] = act_off_.MOE_SHD;
                            pc.u[2] = act_off_.MOE_SH;
                            pc.u[3] = (uint32_t)E;
                            pc.u[4] = (uint32_t)E;
                            pc.u[5] = (uint32_t)E;
                            pc.u[6] = 1;
                            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_shexp_b_);
                            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1,
                                                    &vk.ds, 0, nullptr);
                            vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                               (uint32_t)sizeof(PC), pc.u);
                            vkCmdDispatch(cb, ((uint32_t)E + 255) / 256, (uint32_t)M, 1);
                            if (!nobarrier_) vk.barrier(cb);
                        }
                    } else {
                    PC dn{};
                    dn.u[0] = (uint32_t)(L.shd_q / 16u); // down weight (uvec4)
                    dn.u[1] = (uint32_t)(L.shd_s / 2u);  // down scales (f16)
                    dn.u[2] = 0u;                        // aq (fused output)
                    dn.u[3] = 0u;                        // asc
                    dn.u[4] = nfs;                       // cols
                    dn.u[5] = act_off_.X;                // out
                    dn.u[6] = (uint32_t)E;               // rows
                    dn.u[7] = 2u;                        // gated accumulate
                    dn.u[8] = act_off_.MOE_SH;           // gate
                    dispatch(p_gemv_, ((uint32_t)E + 3u) / 4u, dn, "pre shexp down");
                    } // !AULTRAI_Q4_SHEXP_FUSE_NODOWN
                } else {
                if (q4_shexp_fuse) {
                    static bool fallback_logged = false;
                    if (!fallback_logged) {
                        logi("[pre shexp] fused=0 mirror=%u fmt=%u/%u/%u/%u nfs=%u handle=%d",
                             pd.xb_dup_blk, L.fmt_shg, L.fmt_she, L.fmt_shu, L.fmt_shd, nfs,
                             p_shexp_gu_swiglu_q8_ != VK_NULL_HANDLE ? 1 : 0);
                        fallback_logged = true;
                    }
                }
                // aq_ is a single scratch: the expert-down pass quantized MOE_GU into
                // it, so the shared-expert GEMMs must re-quantize the FFN input XB
                // first (decode path does the same via quantize(XB, E) after down).
                quantize(act_off_.XB, (uint32_t)M * E);
                const bool force_i8 = !caps_.shexp_add; // qwen3next needs int8 parity
                // NODE-shexp (default ON since the 2026-12-11 clean run): 4
                // dispatches instead of 7. The ungated shared FFN (shexp_add)
                // only: gate2 + up + swiglu become one r8 kernel (2
                // rows/subgroup), the down is an accumulating Q8_0 GEMV straight
                // into X. The input quantize is kept (folding it is +45 % on the
                // gate/up stream). AULTRAI_NO_SHEXP_FUSE reverts.
                const bool shexp_fuse = M == 1 && caps_.shexp_add && !force_i8 &&
                                        L.fmt_she == 0 && L.fmt_shu == 0 && L.fmt_shd == 0 &&
                                        p_shexp_gu_swiglu_ != VK_NULL_HANDLE &&
                                        getenv("AULTRAI_NO_SHEXP_FUSE") == nullptr;
                if (shexp_fuse) {
                    PC gu{};
                    gu.u[0] = (uint32_t)(L.she_q / 16u);   // gate2 weight (uvec4)
                    gu.u[1] = (uint32_t)(L.she_s / 2u);    // gate2 scales (f16)
                    gu.u[2] = (uint32_t)(L.shu_q / 16u);   // up weight (uvec4)
                    gu.u[3] = (uint32_t)(L.shu_s / 2u);    // up scales (f16)
                    gu.u[4] = act_off_.MOE_SHG;            // y out
                    gu.u[5] = (uint32_t)E;                 // cols
                    gu.u[6] = nfs;                         // rows
                    dispatch(p_shexp_gu_swiglu_, (nfs + 7u) / 8u, gu, "pre shexp gu_swiglu");
                    quantize(act_off_.MOE_SHG, (uint32_t)M * nfs);
                    PC dn{};
                    dn.u[0] = (uint32_t)(L.shd_q / 16u);   // down weight (uvec4)
                    dn.u[1] = (uint32_t)(L.shd_s / 2u);    // down scales (f16)
                    dn.u[2] = 0u;                          // aq
                    dn.u[3] = 0u;                          // asc
                    dn.u[4] = nfs;                         // cols
                    dn.u[5] = act_off_.X;                  // out (accumulate)
                    dn.u[6] = (uint32_t)E;                 // rows
                    dn.u[7] = 1u;                          // accumulate
                    // The down keeps gemv_q8_0's 1-row/warp shape: the r8
                    // 2-row reshape measured 4x slower at cols=512 (half-idle
                    // warp), so only gate2/up take the r8 body (design §3).
                    dispatch(p_gemv_, ((uint32_t)E + 3u) / 4u, dn, "pre shexp down");
                } else {
                if (pd.hold_bar) *pd.hold_bar = true; // shg/she read XB, disjoint outputs
                if (!caps_.shexp_add)
                    gemm(L.shg_q, L.shg_s, 1, (uint32_t)E, act_off_.MOE_SH, 1, "pre shexp gate",
                         L.fmt_shg);
                gemm(L.she_q, L.she_s, nfs, (uint32_t)E, act_off_.MOE_SHG, nfs, "pre shexp gate2",
                     L.fmt_she, force_i8);
                if (pd.hold_bar) *pd.hold_bar = false;
                gemm(L.shu_q, L.shu_s, nfs, (uint32_t)E, act_off_.MOE_SHU, nfs, "pre shexp up",
                     L.fmt_shu, force_i8);
                {
                    PC pc{};
                    pc.u[0] = act_off_.MOE_SHG;
                    pc.u[1] = act_off_.MOE_SHU;
                    pc.u[2] = nfs;
                    pc.u[3] = nfs;
                    pc.u[4] = nfs;
                    dispatch(p_swiglu_b_, (uint32_t)M * ((nfs + 255) / 256), pc, "pre shexp swiglu");
                }
                quantize(act_off_.MOE_SHG, (uint32_t)M * nfs);
                gemm(L.shd_q, L.shd_s, (uint32_t)E, nfs, act_off_.MOE_SHD, (uint32_t)E,
                     "pre shexp down", L.fmt_shd, force_i8);
                if (caps_.shexp_add) {
                    // Flint's shared expert is an ungated FFN: add its output directly
                    PC pc{};
                    pc.u[0] = act_off_.X;
                    pc.u[1] = act_off_.MOE_SHD;
                    pc.u[2] = (uint32_t)E;
                    pc.u[3] = (uint32_t)E;
                    pc.u[4] = (uint32_t)E;
                    dispatch(p_add_b_, (uint32_t)M * (((uint32_t)E + 255) / 256), pc,
                             "pre shexp add");
                } else {
                    PC pc{};
                    pc.u[0] = act_off_.X;
                    pc.u[1] = act_off_.MOE_SHD;
                    pc.u[2] = act_off_.MOE_SH;
                    pc.u[3] = (uint32_t)E;
                    pc.u[4] = (uint32_t)E;
                    pc.u[5] = (uint32_t)E;
                    pc.u[6] = 1;
                    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_shexp_b_);
                    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds,
                                            0, nullptr);
                    vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t)sizeof(PC),
                                       pc.u);
                    vkCmdDispatch(cb, ((uint32_t)E + 255) / 256, (uint32_t)M, 1);
                    if (!nobarrier_) vk.barrier(cb);
                }
                } // !shexp_fuse
                } // !fuse_q8_shexp
            }
            }
}

} // namespace aul
