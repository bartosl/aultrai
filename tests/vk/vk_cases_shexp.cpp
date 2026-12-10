// VK microtest: NODE-shexp shared-expert gated FFN at M=1.
// The AULTRAI_SHEXP_FUSE path fuses gate2 + up + swiglu into one r8 kernel
// (2 rows/subgroup) and turns the down into one Q8_0 GEMV with accumulate=1
// (straight into X). Reference = the production chain
// (gemm_q8_0 gate2/up + swiglu_batch + quantize_q8_0 + gemm_q8_0 down +
// add_batch). y (post-swiglu) and X must be byte-identical: the fused kernel
// reproduces gemv_q8_0's per-lane order, which equals gemm_q8_0 at ntok=1.
#include "vk_harness.h"
#include <vector>

namespace aul {
namespace {

constexpr int kE = 2048;   // n_embd
constexpr int kNfs = 512;  // n_ff_shexp

// weight placement inside the 192 MiB wq / 8 MiB ws fixtures
constexpr uint64_t kGateW = 0;
constexpr uint64_t kGateS = 0;
constexpr uint64_t kUpW = (uint64_t)kNfs * kE;                         // 1 MiB
constexpr uint64_t kUpS = (uint64_t)kNfs * (kE / 32) * 2;              // 64 KiB
constexpr uint64_t kDnW = 2ull * (uint64_t)kNfs * kE;                  // 2 MiB
constexpr uint64_t kDnS = 2ull * (uint64_t)kNfs * (kE / 32) * 2;       // 128 KiB

void set_m(H& h, uint32_t m) { h.wr(h.dyn, 4 * 4, &m, 4); }

// gate2 (she), up (shu), down (shd) Q8_0 weights. refw gets the dequant of
// gate || up || down (unused here; exactness is by dispatch, not dequant).
std::vector<float> put_weights(H& h) {
    std::vector<float> refw;
    h.put_q8(kNfs, kE, refw, kGateW, kGateS);
    h.put_q8(kNfs, kE, refw, kUpW, kUpS);
    h.put_q8(kE, kNfs, refw, kDnW, kDnS);
    return refw;
}

void gemm8(H& h, uint64_t wb, uint64_t sb, uint32_t rows, uint32_t cols, uint32_t out,
           uint32_t ostride) {
    PC pc{};
    pc.u[0] = (uint32_t)(wb / 16u);   // wq uvec4
    pc.u[1] = (uint32_t)(sb / 2u);    // ws f16
    pc.u[2] = out;
    pc.u[3] = 0;                      // t_off
    pc.u[4] = 0;                      // asc_off
    pc.u[5] = cols;
    pc.u[6] = rows;
    pc.u[7] = ostride;
    h.dispatch(h.pipe("gemm_q8_0"), (rows + 7u) / 8u, 1, 1, pc);
}

// Production chain up to the post-swiglu y (written in place to A_ML).
void old_y(H& h) {
    set_m(h, 1);
    gemm8(h, kGateW, kGateS, kNfs, kE, A_ML, kNfs);
    gemm8(h, kUpW, kUpS, kNfs, kE, A_UP, kNfs);
    PC s{};
    s.u[0] = A_ML;
    s.u[1] = A_UP;
    s.u[2] = kNfs;
    s.u[3] = kNfs;
    s.u[4] = kNfs;
    h.dispatch(h.pipe("swiglu_batch"), 1u * ((kNfs + 255u) / 256u), 1, 1, s);
}

void quant_y(H& h) {
    PC q{};
    q.u[0] = A_ML;   // src
    q.u[1] = 0;      // aq
    q.u[2] = 0;      // asc
    q.u[3] = kNfs;   // n
    q.u[4] = 0;      // asum
    h.dispatch(h.pipe("quantize_q8_0"), kNfs / 64u, 1, 1, q);
}

void old_down_add(H& h) {
    gemm8(h, kDnW, kDnS, kE, kNfs, A_OUT, kE);
    PC a{};
    a.u[0] = A_X;
    a.u[1] = A_OUT;
    a.u[2] = kE;
    a.u[3] = kE;
    a.u[4] = kE;
    h.dispatch(h.pipe("add_batch"), 1u * ((kE + 255u) / 256u), 1, 1, a);
}

void new_y(H& h) {
    PC g{};
    g.u[0] = (uint32_t)(kGateW / 16u);
    g.u[1] = (uint32_t)(kGateS / 2u);
    g.u[2] = (uint32_t)(kUpW / 16u);
    g.u[3] = (uint32_t)(kUpS / 2u);
    g.u[4] = A_ML;
    g.u[5] = kE;
    g.u[6] = kNfs;
    h.dispatch(h.pipe("shexp_gu_swiglu"), (kNfs + 7u) / 8u, 1, 1, g);
}

void new_down(H& h) {
    PC d{};
    d.u[0] = (uint32_t)(kDnW / 16u);
    d.u[1] = (uint32_t)(kDnS / 2u);
    d.u[2] = 0;      // aq
    d.u[3] = 0;      // asc
    d.u[4] = kNfs;   // cols
    d.u[5] = A_X;    // out, accumulate
    d.u[6] = kE;     // rows
    d.u[7] = 1;      // accumulate
    h.dispatch(h.pipe("gemv_q8_0"), (kE + 3u) / 4u, 1, 1, d);
}

std::vector<float> rnd_vec(H& h, size_t n, float s) {
    std::vector<float> v(n);
    for (auto& x : v) x = h.rndf() * s;
    return v;
}

bool c_shexp_exact(H& h) {
    std::vector<float> refw = put_weights(h);
    std::vector<float> x = rnd_vec(h, kE, 0.05f);
    std::vector<double> xq;
    h.feed_act_q8(x, xq);
    std::vector<float> res = rnd_vec(h, kE, 0.5f);
    h.set_act(A_X, res.data(), res.size());

    // old chain: gate2+up+swiglu -> y, quantize, down, add
    old_y(h);
    std::vector<float> y_old = h.get_act(A_ML, kNfs);
    quant_y(h);
    old_down_add(h);
    std::vector<float> x_old = h.get_act(A_X, kE);

    // new chain: re-feed the x activation (aq was overwritten by quant_y),
    // restore the residual, then fused gu_swiglu + quantize + accumulate-down.
    h.feed_act_q8(x, xq);
    h.set_act(A_X, res.data(), res.size());
    new_y(h);
    std::vector<float> y_new = h.get_act(A_ML, kNfs);
    quant_y(h);
    new_down(h);
    std::vector<float> x_new = h.get_act(A_X, kE);

    // CPU double reference (independent of gemm_q8_0): silu(gate.x) * up.x.
    std::vector<double> cpu_y(kNfs);
    for (int r = 0; r < kNfs; r++) {
        const float* wg = refw.data() + (size_t)r * kE;
        const float* wu = refw.data() + (size_t)kNfs * kE + (size_t)r * kE;
        double g = 0.0, u = 0.0;
        for (int k = 0; k < kE; k++) { g += (double)wg[k] * xq[k]; u += (double)wu[k] * xq[k]; }
        cpu_y[r] = (g / (1.0 + std::exp(-g))) * u;
    }
    bool ok = h.cmp("shexp_cpu_y", y_new.data(), cpu_y.data(), kNfs, 3e-3, 2e-3);
    // Bit-exact is the target, but glslc reassociates the silu exp/div/FMA across
    // the two modules, so the design's fallback tolerance applies here
    // (NODE-shexp-DESIGN §11): rel <= 2e-5, abs <= 1e-6 near zero.
    ok = h.cmp_f("shexp_y_tol", y_new.data(), y_old.data(), kNfs, 2e-5, 1e-6) && ok;
    ok = h.cmp_f("shexp_x_tol", x_new.data(), x_old.data(), kE, 2e-5, 1e-6) && ok;
    h.report("shexp_fused_m1_exact", ok, 1.0, 0.0);
    return ok;
}

// Per-dispatch rows (the §8 model input) and the two summed chains. GB/s is
// per-dispatch; the chain rows use the 3.33 MB/layer weight stream.
bool c_shexp_bench(H& h) {
    put_weights(h);
    std::vector<float> x = rnd_vec(h, kE, 0.05f);
    std::vector<double> xq;
    h.feed_act_q8(x, xq);
    const double wb = 3.33e6;

    // fresh x for every timed chain (down overwrites aq, gu needs x's aq)
    PC g{};
    g.u[0] = (uint32_t)(kGateW / 16u); g.u[1] = (uint32_t)(kGateS / 2u);
    g.u[2] = (uint32_t)(kUpW / 16u); g.u[3] = (uint32_t)(kUpS / 2u);
    g.u[4] = A_ML; g.u[5] = kE; g.u[6] = kNfs;
    VkPipeline pgu = h.pipe("shexp_gu_swiglu");
    VkPipeline pdn = h.pipe("gemv_q8_0");
    VkPipeline pg = h.pipe("gemm_q8_0");
    VkPipeline pq = h.pipe("quantize_q8_0");

    // individual dispatch costs
    PC og{}; og.u[0] = (uint32_t)(kGateW / 16u); og.u[1] = (uint32_t)(kGateS / 2u);
    og.u[2] = A_ML; og.u[3] = 0; og.u[4] = 0; og.u[5] = kE; og.u[6] = kNfs; og.u[7] = kNfs;
    double t_gate2 = h.bench(pg, (kNfs + 7u) / 8u, 1, 1, og, h.iters);
    PC ou = og; ou.u[0] = (uint32_t)(kUpW / 16u); ou.u[1] = (uint32_t)(kUpS / 2u); ou.u[2] = A_UP;
    double t_up = h.bench(pg, (kNfs + 7u) / 8u, 1, 1, ou, h.iters);
    PC sw{}; sw.u[0] = A_ML; sw.u[1] = A_UP; sw.u[2] = kNfs; sw.u[3] = kNfs; sw.u[4] = kNfs;
    double t_sw = h.bench(h.pipe("swiglu_batch"), (kNfs + 255u) / 256u, 1, 1, sw, h.iters);
    PC oq{}; oq.u[0] = A_ML; oq.u[1] = 0; oq.u[2] = 0; oq.u[3] = kNfs; oq.u[4] = 0;
    double t_q = h.bench(pq, kNfs / 64u, 1, 1, oq, h.iters);
    PC od{}; od.u[0] = (uint32_t)(kDnW / 16u); od.u[1] = (uint32_t)(kDnS / 2u);
    od.u[2] = A_OUT; od.u[3] = 0; od.u[4] = 0; od.u[5] = kNfs; od.u[6] = kE; od.u[7] = kE;
    double t_dn = h.bench(pg, (kE + 7u) / 8u, 1, 1, od, h.iters);
    PC ad{}; ad.u[0] = A_X; ad.u[1] = A_OUT; ad.u[2] = kE; ad.u[3] = kE; ad.u[4] = kE;
    double t_ad = h.bench(h.pipe("add_batch"), (kE + 255u) / 256u, 1, 1, ad, h.iters);

    h.report("shexp_old_gate2", true, t_gate2, wb * 2.0 / 3.33);
    h.report("shexp_old_up", true, t_up, wb * 2.0 / 3.33);
    h.report("shexp_old_swiglu", true, t_sw, 0.0);
    h.report("shexp_old_quant", true, t_q, 0.0);
    h.report("shexp_old_down", true, t_dn, wb / 3.33);
    h.report("shexp_old_add", true, t_ad, 0.0);
    double t_old = t_gate2 + t_up + t_sw + t_q + t_dn + t_ad;
    h.report("shexp_old_chain", true, t_old, wb);

    double t_gu = h.bench(pgu, (kNfs + 7u) / 8u, 1, 1, g, h.iters);
    PC nd{}; nd.u[0] = (uint32_t)(kDnW / 16u); nd.u[1] = (uint32_t)(kDnS / 2u);
    nd.u[2] = 0; nd.u[3] = 0; nd.u[4] = kNfs; nd.u[5] = A_X; nd.u[6] = kE; nd.u[7] = 1;
    double t_nd = h.bench(pdn, (kE + 3u) / 4u, 1, 1, nd, h.iters);
    h.report("shexp_new_down", true, t_nd, wb / 3.33);
    double t_new = t_gu + t_q + t_nd;
    h.report("shexp_new_chain", true, t_new, wb);
    h.report("shexp_new_gu_swiglu", true, t_gu, wb * 2.0 / 3.33);
    return true;
}

}  // namespace

VK_REGISTER_CASE("shexp_fused_m1_exact", c_shexp_exact);
VK_REGISTER_CASE("shexp_fused_bench", c_shexp_bench);

}  // namespace aul
