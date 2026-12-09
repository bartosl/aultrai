// VK microtests for O2b: fused Q8_0 -> FP16 prefill GEMM.
//
// Two properties are asserted against the two-step production path:
//   1. the fused B-tile expansion is bit-identical to q8w_to_f16_rows on the
//      same Q8_0 block (expand-only mode writes the exact f16 tile bytes);
//   2. a small GEMM through gemm_f16_cm_q8w matches convert-then-gemm_f16_cm
//      bit-for-bit (same f16 arithmetic -> identical greedy ids).
#include "vk_harness.h"

namespace aul {
namespace {

// (1) Expansion equality: q8w_to_f16_rows vs the fused kernel's expand-only
// mode. Both write binding 31 (the f16 weight scratch), so read the baseline
// out before the fused run overwrites it.
bool c_prefill_q8w_expand(H& h) {
    const int rows = 128, cols = 2048;
    std::vector<float> refw;
    h.put_q8(rows, cols, refw);  // wq @0, ws @0

    PC d{};
    d.u[0] = 0;  // wq_off (uvec4)
    d.u[1] = 0;  // ws_off (f16)
    d.u[2] = cols;
    d.u[3] = rows;
    d.u[4] = 0;  // dst_off (f16)
    h.dispatch(h.pipe("q8w_to_f16_rows"), (cols / 32u + 63u) / 64u, (uint32_t)rows, 1, d);

    std::vector<uint16_t> want((size_t)rows * cols);
    h.rd(h.wscr, 0, want.data(), want.size() * 2);

    PC f{};
    f.u[0] = 0;  // a_off (unused)
    f.u[1] = 0;  // wq_off
    f.u[2] = 0;  // dst_off (f16)
    f.u[3] = cols;
    f.u[4] = rows;
    f.u[5] = 0;
    f.u[6] = 0;  // ws_off
    f.u[7] = 1;  // expand-only
    h.dispatch(h.pipe("gemm_f16_cm_q8w"), 1, (uint32_t)((rows + 63) / 64), 1, f);

    std::vector<uint16_t> got(want.size());
    h.rd(h.wscr, 0, got.data(), got.size() * 2);
    bool ok = h.cmp_exact("prefill_q8w_expand", got.data(), want.data(), want.size() * 2);
    h.report("prefill_q8w_expand", ok, 0, (double)rows * cols * 2);
    return ok;
}

// (2) Small GEMM: M=64, K=2048, N=256. Reference is q8w_to_f16_rows then
// gemm_f16_cm (the exact production pair the fused kernel replaces); the fused
// output must match it bit-for-bit.
bool c_prefill_q8w_gemm(H& h) {
    const int M = 64, rows = 256, cols = 2048;
    std::vector<float> refw;
    h.put_q8(rows, cols, refw);  // wq @0, ws @0

    std::vector<float> x((size_t)M * cols);
    for (auto& v : x) v = h.rndf();
    std::vector<double> xq;
    h.feed_act_q8(x, xq);  // aq/asc at 0, act rows at A_X

    uint32_t dyn[16] = {0};
    dyn[4] = (uint32_t)M;
    h.wr(h.dyn, 0, dyn, sizeof(dyn));

    // quantized activations -> f16 (shared by both paths)
    PC c{};
    c.u[0] = 0;  // dst f16 offset
    c.u[1] = cols;
    h.dispatch(h.pipe("q8_to_f16"), (uint32_t)(((uint64_t)M * cols + 63) / 64), 1, 1, c);

    // reference: q8w_to_f16_rows + gemm_f16_cm
    PC w{};
    w.u[0] = 0;  // wq_off (uvec4)
    w.u[1] = 0;  // ws_off (f16)
    w.u[2] = cols;
    w.u[3] = rows;
    w.u[4] = 0;  // dst_off (f16)
    h.dispatch(h.pipe("q8w_to_f16_rows"), (cols / 32u + 63u) / 64u, (uint32_t)rows, 1, w);

    PC g{};
    g.u[0] = 0;  // a_off
    g.u[1] = 0;  // w_off (f16 weight scratch)
    g.u[2] = A_OUT;
    g.u[3] = cols;
    g.u[4] = rows;
    g.u[5] = rows;  // ostride
    h.dispatch(h.pipe("gemm_f16_cm"), (uint32_t)((M + 63) / 64), (uint32_t)((rows + 63) / 64), 1, g);

    std::vector<float> ref((size_t)rows * M);
    h.rd(h.act, (size_t)A_OUT * 4, ref.data(), ref.size() * 4);

    std::vector<float> zero(ref.size(), 0.0f);
    h.wr(h.act, (size_t)A_OUT * 4, zero.data(), zero.size() * 4);

    // fused: Q8_0 weights expanded inside the GEMM
    PC f{};
    f.u[0] = 0;  // a_off
    f.u[1] = 0;  // wq_off (uvec4)
    f.u[2] = A_OUT;
    f.u[3] = cols;
    f.u[4] = rows;
    f.u[5] = rows;  // ostride
    f.u[6] = 0;     // ws_off
    f.u[7] = 0;     // GEMM mode
    VkPipeline pf = h.pipe("gemm_f16_cm_q8w");
    h.dispatch(pf, (uint32_t)((M + 63) / 64), (uint32_t)((rows + 63) / 64), 1, f);

    std::vector<float> got(ref.size());
    h.rd(h.act, (size_t)A_OUT * 4, got.data(), got.size() * 4);
    bool ok = h.cmp_exact("prefill_q8w_gemm", got.data(), ref.data(), ref.size() * 4);
    double ns = h.bench(pf, (uint32_t)((M + 63) / 64), (uint32_t)((rows + 63) / 64), 1, f, h.iters);
    h.report("prefill_q8w_gemm", ok, ns, (double)rows * cols + (double)M * cols * 2 + (double)M * rows * 4);
    return ok;
}

}  // namespace

VK_REGISTER_CASE("prefill_q8w_expand", c_prefill_q8w_expand);
VK_REGISTER_CASE("prefill_q8w_gemm", c_prefill_q8w_gemm);

}  // namespace aul
