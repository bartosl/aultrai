// Inkling-2 pass-0 MoE block: router (F32) -> top-k (sigmoid, bias, scale 8) ->
// native gate/up GEMV -> SITU -> quantise -> native down GEMV -> post conv.
// Kept in its own file so graph_inkling.cpp stays reviewable.
#include "model.h"
#include "model/internal.h"
#include <algorithm>
#include <cstring>

namespace aul {
namespace {

void moe_gemv(const InklingMoeDesc& d, const PreDispatch& pd, uint64_t q, uint64_t so,
              uint32_t rows, uint32_t cols, uint32_t out, uint8_t fmt, uint32_t stride,
              uint32_t flags, const char* label) {
    PC pc{};
    pc.u[0] = (uint32_t)(q / 16);
    pc.u[1] = (uint32_t)((fmt == 20 || fmt == 22) ? so / 4 : so / 2);
    pc.u[2] = cols;
    pc.u[3] = out;
    pc.u[4] = rows;
    pc.u[5] = flags;
    pc.u[6] = (uint32_t)d.n_expert_used;
    pc.u[7] = stride;
    VkPipeline pl = pd.moe_pipe ? pd.moe_pipe(fmt) : VK_NULL_HANDLE;
    if (pl == VK_NULL_HANDLE) fail("inkling: MoE pipeline for fmt %u is missing", (unsigned)fmt);
    // Compact IQ3 kernels pack several rows into a warp and use WorkGroupID.y
    // for the slot dimension. Every other _moe kernel is one row per wave and
    // already loops slots internally (gy=1): a compact grid there leaves the
    // upper rows unwritten (the old 2304x1152 down bug).
    const bool compact = (fmt == 20 || fmt == 22);
    uint32_t wgs, gy = 1;
    if (compact) {
        uint32_t lpr = std::min<uint32_t>(64u, (cols / 256u) * 8u);
        uint32_t rpw = lpr ? 64u / lpr : 1u;
        wgs = (rows + 4u * rpw - 1u) / (4u * rpw);
        if ((flags & 16u) != 0u) gy = (uint32_t)d.n_expert_used;
    } else {
        wgs = (rows + 3u) / 4u;
        if (wgs * 4u < rows) fail("inkling: %s dispatch covers %u of %u rows", label, wgs * 4u,
                                  rows);
    }
    pd.dispatch3(pl, wgs, gy, 1u, pc, label);
}

} // namespace

void inkling_moe_emit(const InklingMoeDesc& d, const PreDispatch& pd) {
    const uint32_t E = (uint32_t)d.n_embd;
    const uint32_t nfe = (uint32_t)d.n_ff_exp;
    const uint32_t nact = (uint32_t)d.n_expert_used * nfe;
    auto dbg_copy = [&](uint32_t src, uint32_t dst, uint32_t n) {
        if (dst == 0xFFFFFFFFu || d.p_copyf == VK_NULL_HANDLE) return;
        PC pc{};
        pc.u[0] = src;
        pc.u[1] = dst;
        pc.u[2] = n;
        pd.dispatch(d.p_copyf, (n + 255u) / 256u, pc, "inkling moe dbg");
    };

    { // router: F32 [n_expert][E] x cur
        PC pc{};
        pc.u[0] = (uint32_t)d.rt_f32;
        pc.u[1] = d.x_off;
        pc.u[2] = d.log_off;
        pc.u[3] = (uint32_t)d.n_expert;
        pc.u[4] = E;
        pc.u[5] = E;
        pd.dispatch2(d.p_gemv_f32, (uint32_t)d.n_expert, 1u, pc, "inkling router");
    }
    { // top-k: sigmoid, optional expert bias, scale 8
        PC pc{};
        pc.u[0] = d.log_off;
        pc.u[1] = (uint32_t)d.n_expert;
        pc.u[2] = (uint32_t)d.n_expert_used;
        pc.u[3] = 1u | (d.exp_b ? 2u : 0u);
        pc.u[4] = d.exp_b;
        memcpy(&pc.u[5], &d.weights_scale, 4);
        pd.dispatch(d.p_route, 1u, pc, "inkling route");
    }
    pd.quantize(d.x_off, E);
    moe_gemv(d, pd, d.ge_q, d.ge_s, nfe, E, d.gu_off, d.fmt_ge, d.ge_stride, 20u, "inkling gate");
    moe_gemv(d, pd, d.ue_q, d.ue_s, nfe, E, d.up_off, d.fmt_ue, d.ue_stride, 20u, "inkling up");
    dbg_copy(d.gu_off, d.cap_gate, nact);
    {
        PC pc{};
        pc.u[0] = d.gu_off;
        pc.u[1] = d.up_off;
        pc.u[2] = nact;
        memcpy(&pc.u[3], &d.situ_beta, 4);
        memcpy(&pc.u[4], &d.situ_lb, 4);
        pd.dispatch(d.p_situ, (nact + 255u) / 256u, pc, "inkling situ");
    }
    dbg_copy(d.gu_off, d.cap_situ, nact);
    pd.quantize(d.gu_off, nact);
    // down: per-slot activation (bit1) + routing weight (bit3), sum into out
    moe_gemv(d, pd, d.de_q, d.de_s, E, nfe, d.out_off, d.fmt_de, d.de_stride, 10u, "inkling down");
    dbg_copy(d.out_off, d.cap_down, E);
    if (d.cap_down_slots != 0xFFFFFFFFu) {
        // debug: unweighted per-expert down projection [nslot][E], matching
        // the reference ffn_moe_down snapshot (before the routing weight).
        moe_gemv(d, pd, d.de_q, d.de_s, E, nfe, d.cap_down_slots, d.fmt_de, d.de_stride, 6u,
                 "inkling down slots");
    }
    {
        PC pc{};
        pc.u[0] = d.out_off;
        pc.u[1] = d.out_off;
        pc.u[2] = d.ffn_conv_wf;
        pc.u[3] = d.conv_state;
        pc.u[4] = 0xFFFFFFFFu; // no dynamic taps
        pc.u[5] = 1u;          // one token
        pc.u[6] = E;           // channels
        pc.u[7] = 4u;          // k
        pc.u[8] = 0u;          // heads (unused)
        pc.u[9] = 0u;          // head_dim (unused)
        const float scale = 1.0f / 2.2360679775f; // 1/sqrt(k+1), no dynamic taps
        memcpy(&pc.u[10], &scale, 4);
        pc.u[11] = d.conv_state_stride;
        pd.dispatch(d.p_shortconv, (E + 255u) / 256u, pc, "inkling ffn conv");
    }
}

} // namespace aul
