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
    const bool no_gu = getenv("AULTRAI_SKIP_MOE_GU") != nullptr;
    const bool no_sw = getenv("AULTRAI_SKIP_MOE_SW") != nullptr;
    const bool no_dn = getenv("AULTRAI_SKIP_MOE_DN") != nullptr;
    const bool no_sh = getenv("AULTRAI_SKIP_MOE_SH") != nullptr;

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
                          uint8_t fmt, uint32_t stride, uint32_t flags, const char* label) {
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
        dispatch2(pl, (uint32_t)M, wide ? (rows + 15u) / 16u : (rows + 3u) / 4u, pc, label);
    };
            if (getenv("AULTRAI_SKIP_MOE")) { /* debug bisect: skip the FFN entirely */ }
            else {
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
            gemm(L.rt_q, L.rt_s, (uint32_t)cfg.n_expert, (uint32_t)E, act_off_.MOE_LOG,
                 (uint32_t)cfg.n_expert, "pre moe router", L.fmt_rt, true);
            if (act_off_.TRACE) { // router logits of the last token (prefill==decode check)
                PC pc{};
                pc.u[0] = act_off_.MOE_LOG;
                pc.u[1] = act_off_.TRACE + (uint32_t)(cfg.n_layers + 1) * (uint32_t)E;
                pc.u[2] = (uint32_t)cfg.n_expert;
                dispatch(p_trace_x_, ((uint32_t)cfg.n_expert + 255) / 256, pc, "pre trace router");
            }
            {
                PC pc{};
                pc.u[0] = act_off_.MOE_LOG;
                pc.u[1] = (uint32_t)cfg.n_expert;
                pc.u[2] = (uint32_t)cfg.n_expert_used;
                pc.u[3] = (uint32_t)cfg.n_expert;
                pc.u[4] = (caps_.sigmoid_route ? 1u : 0u) | (L.exp_b ? 2u : 0u);
                pc.u[5] = L.exp_b;
                const float rs = 1.0f;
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
            const bool grouped_gu =
                M >= 2 && (L.fmt_ge == L.fmt_ue) &&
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
            bool map_ready = false; // sorted (expert -> entries) map written this layer
            if (grouped_gu || wide22_gu) {
                PC pc{};
                pc.u[0] = 16u + 2u * (uint32_t)M * (uint32_t)cfg.n_expert_used; // map_off
                pc.u[1] = (uint32_t)cfg.n_expert;
                pc.u[2] = (uint32_t)cfg.n_expert_used;
                pc.u[3] = (uint32_t)M;
                dispatch(p_moe_sort_b_, 1, pc, "pre moe sort_b");
                map_ready = true;
                if (!no_gu) {
                if (wide22_gu) {
                    emit_wide22(L.ge_q, L.ge_s, nfe, (uint32_t)E, act_off_.MOE_GU, L.ge_stride,
                                4u, "pre moe g22 gate");
                    emit_wide22(L.ue_q, L.ue_s, nfe, (uint32_t)E, act_off_.MOE_UP, L.ue_stride,
                                4u, "pre moe g22 up");
                } else if ((coopmat_ || p_moe_q4k_m8_ != VK_NULL_HANDLE) &&
                    !getenv("AULTRAI_NO_MOE_CM") && L.fmt_ge == 1 && L.fmt_ue == 1 &&
                    (nfe % 64) == 0 && getenv("AULTRAI_MOE_CM_NO_GU") == nullptr) {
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
                        if (p_moe_q4k_m8w_ != VK_NULL_HANDLE && (nfe % 256u) == 0u &&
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
                moe_gemv_b(L.ge_q, L.ge_s, nfe, (uint32_t)E, act_off_.MOE_GU, L.fmt_ge, L.ge_stride,
                           4u, "pre moe gate");
                moe_gemv_b(L.ue_q, L.ue_s, nfe, (uint32_t)E, act_off_.MOE_UP, L.fmt_ue, L.ue_stride,
                           4u, "pre moe up");
            }
            if (!no_sw) {
            {
                PC pc{};
                pc.u[0] = act_off_.MOE_GU;
                pc.u[1] = act_off_.MOE_UP;
                pc.u[2] = nact; // all k expert slices of one token are contiguous
                pc.u[3] = nact;
                pc.u[4] = nact;
                dispatch(p_swiglu_b_, (uint32_t)M * ((nact + 255) / 256), pc, "pre moe swiglu");
            }
            quantize(act_off_.MOE_GU, (uint32_t)M * nact);
            } // AULTRAI_SKIP_MOE_SW
            // down accumulates straight into the residual X
            if (!no_dn) {
            // q4k down joins the coopmat grouped path (2026-10-31): the dp4a
            // grouped gemv cost 1148 ms/chunk vs 228 ms for the same shape in
            // q6k cmz - moe_gemm_q4k_cmz gained flags bit3 (rw) for exactly this.
            const bool cm_dn = coopmat_ && !getenv("AULTRAI_NO_MOE_CM") && grouped_gu &&
                               (E % 64) == 0 && getenv("AULTRAI_MOE_CM_NO_DN") == nullptr &&
                               (L.fmt_de == 4 || (L.fmt_de == 1 && p_moe_q4k_cmz_ != VK_NULL_HANDLE));
            // Experiment 1a: IQ2_S expert DOWN on the f16 coopmat kernel
            // (moe_gemm_iq2s_cmz). Same shape/plumbing as the Q4_K cm down:
            // per-entry partials with the routing weight folded in, then
            // moe_reduce_b sums the k slots into X. Gated to M>=64: the f16
            // round-off is not bit-identical to the int8 dp4a path, so decode
            // (M=1) and the MTP verify pass (M=2..5) must stay on int8, and
            // tiny chunks gain nothing.
            // OFF by default since 2026-12-07: it measured neutral-to-slower
            // (pp512 10.7 ms/layer vs 3.8-4.6 per layer for the int8 wide-row
            // down it replaces, and only 9/40 layers use fmt 9). Opt in with
            // AULTRAI_MOE_CM_IQ2S=1 to re-run the experiment; the int8 path is
            // also forced by AULTRAI_MOE_NO_CM_IQ2S.
            const bool cm_iq2s_dn = coopmat_ && !getenv("AULTRAI_NO_MOE_CM") &&
                                    !getenv("AULTRAI_MOE_CM_NO_DN") &&
                                    getenv("AULTRAI_MOE_CM_IQ2S") != nullptr &&
                                    getenv("AULTRAI_MOE_NO_CM_IQ2S") == nullptr &&
                                    grouped_gu && L.fmt_de == 9 && nfe == 512u &&
                                    (E % 64u) == 0u && M >= 64 &&
                                    p_moe_iq2s_cmz_ != VK_NULL_HANDLE;
            // IQ3_XXS (fmt 20) down on the same f16 coopmat shape. The compact
            // format has no grouped gate/up kernel, so this branch builds the
            // sort map itself (like wide22_dn) and stays independent of
            // grouped_gu. Gated to M>=64: f16 rounding is not bit-identical to
            // int8, so decode/MTP verify keep dp4a. Escape hatch:
            // AULTRAI_MOE_NO_CM_IQ3XXS.
            const bool cm_iq3xxs_dn = coopmat_ && !getenv("AULTRAI_NO_MOE_CM") &&
                                      !getenv("AULTRAI_MOE_CM_NO_DN") &&
                                      getenv("AULTRAI_MOE_NO_CM_IQ3XXS") == nullptr &&
                                      L.fmt_de == 20 && nfe == 512u &&
                                      (E % 64u) == 0u && M >= 64 &&
                                      p_moe_iq3xxs_cmz_ != VK_NULL_HANDLE;
            // Compact IQ3_S (fmt 22) down on the same f16 coopmat shape. The
            // baseline is the already-grouped wide-row g22 kernel, so this is
            // an experiment first: opt-in until the per-layer bucket A/B proves
            // a win. M>=64 keeps M=1 decode, the M=2..5 MTP verify pass and
            // cmd_pre_small_ (M=32) on int8.
            // Measured 2026-12-07 (IQ3_XXS file, pp512): 17.7 ms/layer vs
            // 7.1 ms for g22 down, pp512 -11 % -> stays OFF by default
            // (see PREFILL-FMT22-RESULTS.md).
            const bool cm_iq3s_dn = coopmat_ && p_moe_iq3s_cmz_ != VK_NULL_HANDLE &&
                                    !getenv("AULTRAI_NO_MOE_CM") &&
                                    !getenv("AULTRAI_MOE_CM_NO_DN") &&
                                    getenv("AULTRAI_MOE_CM_IQ3S") != nullptr && // phase 1
                                    L.fmt_de == 22 && nfe == 512u && (E % 64u) == 0u &&
                                    M >= 64;
            const bool m8_dn = p_moe_q6k_m8_ != VK_NULL_HANDLE && grouped_gu && L.fmt_de == 4 &&
                               getenv("AULTRAI_MOE_DN_M8") != nullptr;
                               // Back to opt-in 2026-11-02 evening: the micro
                               // (NC=128 -> 32 entries/expert) said m8 was 11 %
                               // faster, but the MODEL profile says the opposite
                               // by 1.6x (292 vs ~184 ms for 20 layers) because
                               // cm streams the expert once while m8 re-reads it
                               // per 16-entry block and production routing is
                               // skewed. Model wins over micro here.
            const bool m8wd_dn = p_moe_q4k_m8wd_ != VK_NULL_HANDLE && grouped_gu &&
                                 L.fmt_de == 1 && (nfe % 16u) == 0u &&
                                 getenv("AULTRAI_MOE_NO_DN_M8WD") == nullptr;
            const bool q8_dn = p_moe_q8_m8_ != VK_NULL_HANDLE && grouped_gu && L.fmt_de == 0 &&
                               getenv("AULTRAI_DN_Q8") != nullptr && (nfe % 16u) == 0u;
            if (q8_dn) {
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
            } else if (m8wd_dn) {
                // wide-row dp4a down: 256 rows/wg, 1 lane per row, per-entry
                // partials with the routing weight folded in (flags bit3)
                PC m{};
                m.u[0] = (uint32_t)(L.de_q / 16);
                m.u[1] = 16u + 2u * (uint32_t)M * (uint32_t)cfg.n_expert_used;
                m.u[2] = nfe;
                m.u[3] = act_off_.MOE_DNP;
                m.u[4] = (uint32_t)E;
                m.u[5] = 2u | 8u;
                m.u[6] = (uint32_t)cfg.n_expert_used;
                m.u[7] = (uint32_t)L.de_stride;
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
                // routed entries (llama.cpp mul_mat_id shape), partials per entry
                // are summed with the routing weights already applied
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
            } else if (cm_iq2s_dn) {
                // IQ2_S down: dequant the native blocks once into the FP16
                // shared tile per (expert, 16-entry tile) workgroup and run the
                // 16x16x16 f16 cooperative-matrix MAC. The per-entry partials
                // carry the routing weight (flags bit3); moe_reduce_b folds the
                // k slots into X exactly like the Q4_K cm down.
                PC m{};
                m.u[0] = (uint32_t)(L.de_q / 16);
                m.u[1] = 16u + 2u * (uint32_t)M * (uint32_t)cfg.n_expert_used;
                m.u[2] = nfe; // K = 512
                m.u[3] = act_off_.MOE_DNP;
                m.u[4] = (uint32_t)E;
                m.u[5] = 2u | 8u; // bit1 per-entry activation row, bit3 fold rw
                m.u[6] = (uint32_t)cfg.n_expert_used;
                m.u[7] = (uint32_t)L.de_stride;
                const uint32_t tc = (uint32_t)std::min<size_t>(
                    512, (size_t)cfg.n_expert +
                             ((size_t)M * cfg.n_expert_used + 15u) / 16u);
                dispatch2(p_moe_iq2s_cmz_, tc, ((uint32_t)E + 63u) / 64u, m,
                          "pre moe iq2s cm down");
                PC pc{};
                pc.u[0] = act_off_.MOE_DNP;
                pc.u[1] = act_off_.X;
                pc.u[2] = (uint32_t)E;
                pc.u[3] = (uint32_t)cfg.n_expert_used;
                dispatch(p_moe_reduce_b_, (uint32_t)M * (((uint32_t)E + 255u) / 256u), pc,
                         "pre moe dn sum");
            } else if (cm_iq3xxs_dn) {
                // Compact IQ3_XXS down: dequant the 96 B records once into the
                // FP16 shared tile and run the f16 coopmat MAC. The gate/up
                // path for fmt 20 is not grouped, so the sorted map/tile
                // worklist may not exist yet; build it here if needed.
                if (!map_ready) {
                    PC pc{};
                    pc.u[0] = 16u + 2u * (uint32_t)M * (uint32_t)cfg.n_expert_used;
                    pc.u[1] = (uint32_t)cfg.n_expert;
                    pc.u[2] = (uint32_t)cfg.n_expert_used;
                    pc.u[3] = (uint32_t)M;
                    dispatch(p_moe_sort_b_, 1, pc, "pre moe sort_b");
                }
                PC m{};
                m.u[0] = (uint32_t)(L.de_q / 16);
                m.u[1] = 16u + 2u * (uint32_t)M * (uint32_t)cfg.n_expert_used;
                m.u[2] = nfe; // K = 512
                m.u[3] = act_off_.MOE_DNP;
                m.u[4] = (uint32_t)E;
                m.u[5] = 2u | 8u; // bit1 per-entry activation row, bit3 fold rw
                m.u[6] = (uint32_t)cfg.n_expert_used;
                m.u[7] = (uint32_t)L.de_stride;
                m.u[8] = (uint32_t)(L.de_s / 4u); // compact side data, u32 units
                const uint32_t tc = (uint32_t)std::min<size_t>(
                    512, (size_t)cfg.n_expert +
                             ((size_t)M * cfg.n_expert_used + 15u) / 16u);
                dispatch2(p_moe_iq3xxs_cmz_, tc, ((uint32_t)E + 63u) / 64u, m,
                          "pre moe iq3xxs cm down");
                PC pc{};
                pc.u[0] = act_off_.MOE_DNP;
                pc.u[1] = act_off_.X;
                pc.u[2] = (uint32_t)E;
                pc.u[3] = (uint32_t)cfg.n_expert_used;
                dispatch(p_moe_reduce_b_, (uint32_t)M * (((uint32_t)E + 255u) / 256u), pc,
                         "pre moe dn sum");
            } else if (cm_iq3s_dn) {
                // Compact IQ3_S down: dequant the 96 B records once into the
                // FP16 shared tile and run the f16 coopmat MAC. fmt22 gate/up
                // produces a sort map for 28/30 layers; layers 13/34 use fmt20
                // gate/up and have no map yet, so build it here (like wide22_dn).
                if (!map_ready) {
                    PC pc{};
                    pc.u[0] = 16u + 2u * (uint32_t)M * (uint32_t)cfg.n_expert_used;
                    pc.u[1] = (uint32_t)cfg.n_expert;
                    pc.u[2] = (uint32_t)cfg.n_expert_used;
                    pc.u[3] = (uint32_t)M;
                    dispatch(p_moe_sort_b_, 1, pc, "pre moe sort_b");
                }
                PC m{};
                m.u[0] = (uint32_t)(L.de_q / 16);
                m.u[1] = 16u + 2u * (uint32_t)M * (uint32_t)cfg.n_expert_used;
                m.u[2] = nfe; // K = 512
                m.u[3] = act_off_.MOE_DNP;
                m.u[4] = (uint32_t)E;
                m.u[5] = 2u | 8u; // bit1 per-entry activation row, bit3 fold rw
                m.u[6] = (uint32_t)cfg.n_expert_used;
                m.u[7] = (uint32_t)L.de_stride;
                m.u[8] = (uint32_t)(L.de_s / 4u); // compact side data, u32 units
                const uint32_t tc = (uint32_t)std::min<size_t>(
                    512, (size_t)cfg.n_expert +
                             ((size_t)M * cfg.n_expert_used + 15u) / 16u);
                dispatch2(p_moe_iq3s_cmz_, tc, ((uint32_t)E + 63u) / 64u, m,
                          "pre moe iq3s cm down");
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
                moe_gemv_b(L.de_q, L.de_s, (uint32_t)E, nfe, act_off_.X, L.fmt_de, L.de_stride, 11u,
                           "pre moe down");
            }
            } // AULTRAI_SKIP_MOE_DN
            if (cfg.n_expert_shared && !no_sh) {
                const uint32_t nfs = (uint32_t)cfg.n_ff_shexp;
                // aq_ is a single scratch: the expert-down pass quantized MOE_GU into
                // it, so the shared-expert GEMMs must re-quantize the FFN input XB
                // first (decode path does the same via quantize(XB, E) after down).
                quantize(act_off_.XB, (uint32_t)M * E);
                const bool force_i8 = !caps_.shexp_add; // qwen3next needs int8 parity
                if (!caps_.shexp_add)
                    gemm(L.shg_q, L.shg_s, 1, (uint32_t)E, act_off_.MOE_SH, 1, "pre shexp gate",
                         L.fmt_shg);
                gemm(L.she_q, L.she_s, nfs, (uint32_t)E, act_off_.MOE_SHG, nfs, "pre shexp gate2",
                     L.fmt_she, force_i8);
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
            }
            }
}

} // namespace aul
