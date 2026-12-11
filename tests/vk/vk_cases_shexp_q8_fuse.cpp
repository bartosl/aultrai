// VK microtest: AULTRAI_Q4_SHEXP_FUSE (Qwen4 M=1 shared expert).
// The fused path = shexp_gu_swiglu_q8 (32-row gate2+up+SwiGLU+inline Q8_0,
// plus the one-row shg gate in the trailing workgroup) followed by gemv_q8_0
// with accumulate bit1 (sigmoid(MOE_SH) fold into X).
//
// Reference = the production chain on the same Q8 input:
//   gemv_q8_0 shg -> MOE_SH
//   gemv_q8_0 gate2/up -> swiglu_batch -> quantize_q8_0 -> gemv_q8_0 down
//   shexp_scale_b (X += sigmoid(MOE_SH) * MOE_SHD)
// The fused Q8 pack (aq/asc/asum) must be byte-identical to quantize_q8_0;
// MOE_SH and X are compared numerically (the sigmoid lives in two modules).
#include "vk_harness.h"
#include <vector>

namespace aul {
namespace {

constexpr int kE = 2048;    // n_embd
constexpr int kNfs = 512;   // n_ff_shexp
constexpr int kDupBlk = 512; // mirror offset in 32-value blocks

// weight placement inside the 192 MiB wq / 8 MiB ws fixtures
constexpr uint64_t kGateW = 0;
constexpr uint64_t kGateS = 0;
constexpr uint64_t kUpW = (uint64_t)kNfs * kE;
constexpr uint64_t kUpS = (uint64_t)kNfs * (kE / 32) * 2;
constexpr uint64_t kDnW = 2ull * (uint64_t)kNfs * kE;
constexpr uint64_t kDnS = 2ull * (uint64_t)kNfs * (kE / 32) * 2;
constexpr uint64_t kShgW = 3ull * (uint64_t)kNfs * kE;
constexpr uint64_t kShgS = 3ull * (uint64_t)kNfs * (kE / 32) * 2;

void set_m(H& h, uint32_t m) { h.wr(h.dyn, 4 * 4, &m, 4); }

void gemv(H& h, uint64_t wb, uint64_t sb, uint32_t rows, uint32_t cols, uint32_t out,
          uint32_t acc, uint32_t gate) {
    PC pc{};
    pc.u[0] = (uint32_t)(wb / 16u);
    pc.u[1] = (uint32_t)(sb / 2u);
    pc.u[2] = 0; // aq
    pc.u[3] = 0; // asc
    pc.u[4] = cols;
    pc.u[5] = out;
    pc.u[6] = rows;
    pc.u[7] = acc;
    pc.u[8] = gate;
    h.dispatch(h.pipe("gemv_q8_0"), (rows + 3u) / 4u, 1, 1, pc);
}

// Copy the Q8 feed at offset 0 to the mirror block (production: hc_mix).
void mirror_q8(H& h) {
    std::vector<char> q(kE), s(kE / 32 * 2), sm(kE / 16 * 4);
    h.rd(h.aq, 0, q.data(), q.size());
    h.rd(h.asc, 0, s.data(), s.size());
    h.rd(h.asum, 0, sm.data(), sm.size());
    h.wr(h.aq, (size_t)kDupBlk * 32, q.data(), q.size());
    h.wr(h.asc, (size_t)kDupBlk * 2, s.data(), s.size());
    h.wr(h.asum, (size_t)kDupBlk * 2 * 4, sm.data(), sm.size());
}

std::vector<float> rnd_vec(H& h, size_t n, float s) {
    std::vector<float> v(n);
    for (auto& x : v) x = h.rndf() * s;
    return v;
}

bool c_shexp_q8_fuse(H& h) {
    std::vector<float> refw;
    const size_t o_shg = refw.size();
    h.put_q8(1, kE, refw, kShgW, kShgS);
    const size_t o_she = refw.size();
    h.put_q8(kNfs, kE, refw, kGateW, kGateS);
    const size_t o_shu = refw.size();
    h.put_q8(kNfs, kE, refw, kUpW, kUpS);
    h.put_q8(kE, kNfs, refw, kDnW, kDnS);

    set_m(h, 1);
    std::vector<float> x = rnd_vec(h, kE, 0.05f);
    std::vector<double> xq;
    std::vector<float> res = rnd_vec(h, kE, 0.5f);

    // Reference chain (all dispatches on the offset-0 Q8 feed).
    h.feed_act_q8(x, xq);
    h.set_act(A_X, res.data(), res.size());
    gemv(h, kShgW, kShgS, 1, kE, A_G, 0, 0);
    gemv(h, kGateW, kGateS, kNfs, kE, A_ML, 0, 0);
    gemv(h, kUpW, kUpS, kNfs, kE, A_UP, 0, 0);
    {
        PC s{};
        s.u[0] = A_ML;
        s.u[1] = A_UP;
        s.u[2] = kNfs;
        s.u[3] = kNfs;
        s.u[4] = kNfs;
        h.dispatch(h.pipe("swiglu_batch"), (kNfs + 255u) / 256u, 1, 1, s);
    }
    {
        PC q{};
        q.u[0] = A_ML;
        q.u[1] = 0;
        q.u[2] = 0;
        q.u[3] = kNfs;
        q.u[4] = 0;
        h.dispatch(h.pipe("quantize_q8_0"), kNfs / 64u, 1, 1, q);
    }
    std::vector<char> rq(kNfs), rs(kNfs / 32 * 2), rm(kNfs / 16 * 4);
    h.rd(h.aq, 0, rq.data(), rq.size());
    h.rd(h.asc, 0, rs.data(), rs.size());
    h.rd(h.asum, 0, rm.data(), rm.size());
    gemv(h, kDnW, kDnS, kE, kNfs, A_OUT, 0, 0);
    {
        PC s{};
        s.u[0] = A_X;
        s.u[1] = A_OUT;
        s.u[2] = A_G;
        s.u[3] = kE;
        s.u[4] = kE;
        s.u[5] = kE;
        s.u[6] = kE;
        h.dispatch(h.pipe("shexp_scale_b"), (kE + 255u) / 256u, 1, 1, s);
    }
    std::vector<float> y_old = h.get_act(A_ML, kNfs);
    std::vector<float> g_old = h.get_act(A_G, 1);
    std::vector<float> x_old = h.get_act(A_X, kE);

    // Fused chain: fresh offset-0 Q8 feed + mirror, then GU + gated down.
    h.feed_act_q8(x, xq);
    mirror_q8(h);
    h.set_act(A_X, res.data(), res.size());
    {
        PC gu{};
        gu.u[0] = (uint32_t)(kGateW / 16u);
        gu.u[1] = (uint32_t)(kGateS / 2u);
        gu.u[2] = (uint32_t)(kUpW / 16u);
        gu.u[3] = (uint32_t)(kUpS / 2u);
        gu.u[4] = (uint32_t)(kShgW / 16u);
        gu.u[5] = (uint32_t)(kShgS / 2u);
        gu.u[6] = A_G;
        gu.u[7] = kE;
        gu.u[8] = kNfs;
        gu.u[9] = (uint32_t)kDupBlk * 2u;
        gu.u[10] = (uint32_t)kDupBlk;
        gu.u[11] = 0xFFFFFFFFu;
        h.dispatch(h.pipe("shexp_gu_swiglu_q8"), kNfs / 32u + 1u, 1, 1, gu);
    }
    std::vector<float> g_new = h.get_act(A_G, 1);
    std::vector<char> nq(kNfs), ns(kNfs / 32 * 2), nm(kNfs / 16 * 4);
    h.rd(h.aq, 0, nq.data(), nq.size());
    h.rd(h.asc, 0, ns.data(), ns.size());
    h.rd(h.asum, 0, nm.data(), nm.size());
    {
        PC dn{};
        dn.u[0] = (uint32_t)(kDnW / 16u);
        dn.u[1] = (uint32_t)(kDnS / 2u);
        dn.u[2] = 0;
        dn.u[3] = 0;
        dn.u[4] = kNfs;
        dn.u[5] = A_X;
        dn.u[6] = kE;
        dn.u[7] = 2;
        dn.u[8] = A_G;
        h.dispatch(h.pipe("gemv_q8_0"), (kE + 3u) / 4u, 1, 1, dn);
    }
    std::vector<float> x_new = h.get_act(A_X, kE);

    bool ok = h.cmp_exact("shexp_q8_aq", nq.data(), rq.data(), rq.size());
    ok = h.cmp_exact("shexp_q8_asc", ns.data(), rs.data(), rs.size()) && ok;
    ok = h.cmp_exact("shexp_q8_asum", nm.data(), rm.data(), rm.size()) && ok;
    ok = h.cmp_exact("shexp_q8_gate", g_new.data(), g_old.data(), 4) && ok;
    // The sigmoid is evaluated in two different modules; allow the design's
    // fallback tolerance (NODE-shexp-DESIGN §11).
    ok = h.cmp_f("shexp_q8_x_tol", x_new.data(), x_old.data(), kE, 2e-5, 1e-6) && ok;

    // Independent CPU double reference for the gate row and post-SwiGLU y.
    std::vector<float> gate_cpu(1);
    {
        double g = 0.0;
        for (int k = 0; k < kE; k++) g += (double)refw[o_shg + k] * xq[k];
        gate_cpu[0] = (float)g;
    }
    std::vector<double> y_cpu(kNfs);
    for (int r = 0; r < kNfs; r++) {
        const float* wg = refw.data() + o_she + (size_t)r * kE;
        const float* wu = refw.data() + o_shu + (size_t)r * kE;
        double g = 0.0, u = 0.0;
        for (int k = 0; k < kE; k++) { g += (double)wg[k] * xq[k]; u += (double)wu[k] * xq[k]; }
        y_cpu[(size_t)r] = (g / (1.0 + std::exp(-g))) * u;
    }
    ok = h.cmp_f("shexp_q8_cpu_gate", g_old.data(), gate_cpu.data(), 1, 2e-3, 2e-3) && ok;
    ok = h.cmp("shexp_q8_cpu_y", y_old.data(), y_cpu.data(), kNfs, 3e-3, 2e-3) && ok;

    h.report("shexp_q8_fuse_m1_exact", ok, 1.0, 0.0);
    return ok;
}

}  // namespace

VK_REGISTER_CASE("shexp_q8_fuse_m1_exact", c_shexp_q8_fuse);

}  // namespace aul
