// VK microtests: tiled F32 router matmul (PREFILL-ROUTER-TILE).
// gemm_f32_tiled blocks 4 expert rows x 64 tokens per workgroup and stages the
// weight rows in LDS, but keeps gemm_f32's per-output lane reduction, so the
// router logits must be byte-for-byte identical. The old kernel is the
// reference (there is no CPU dot in the comparison because both sides run on
// the GPU); a M=1 and a tail (M=13) shape prove the block/tail handling.
#include "vk_harness.h"

namespace aul {

namespace {
constexpr int kRows = 160;   // MiniCPM5 n_expert
constexpr int kCols = 2048;  // MiniCPM5 n_embd (router K)
constexpr int kTileRows = 4;  // must match gemm_f32_tiled.comp
constexpr int kTileToks = 32; // must match gemm_f32_tiled.comp

void fill_mats(H& h, int m, std::vector<float>& w, std::vector<float>& x) {
    w.resize((size_t)kRows * kCols);
    x.resize((size_t)m * kCols);
    for (auto& v : w) v = h.rndf();
    for (auto& v : x) v = h.rndf();
    h.wr(h.wf, 0, w.data(), w.size() * 4);
    h.set_act(A_Q, x.data(), x.size());
}

PC gemm_pc(int m, int ostride, uint32_t out, int toks) {
    PC pc{};
    pc.u[0] = 0;              // wf_off
    pc.u[1] = A_Q;            // x_off
    pc.u[2] = out;            // out_off
    pc.u[3] = (uint32_t)kRows;
    pc.u[4] = (uint32_t)kCols;
    pc.u[5] = (uint32_t)m;
    pc.u[6] = (uint32_t)ostride;
    pc.u[7] = (uint32_t)toks;  // token rows per workgroup
    return pc;
}

void run_old(H& h, int m, uint32_t out) {
    h.dispatch(h.pipe("gemm_f32"), (uint32_t)kRows, (uint32_t)m, 1,
               gemm_pc(m, kRows, out, 0));
}

void run_tiled(H& h, int m, uint32_t out, int toks) {
    h.dispatch(h.pipe("gemm_f32_tiled"), (uint32_t)((kRows + kTileRows - 1) / kTileRows),
               (uint32_t)((m + toks - 1) / toks), 1,
               gemm_pc(m, kRows, out, toks));
}

// Run the production top-k router (moe_route_b) on one logits buffer.
void run_route(H& h, uint32_t logits, int m, int k) {
    const uint32_t mm = (uint32_t)m;
    h.wr(h.dyn, 4 * 4, &mm, 4);  // dyn[4] = token count
    PC pc{};
    pc.u[0] = logits;
    pc.u[1] = (uint32_t)kRows;  // n_exp
    pc.u[2] = (uint32_t)k;
    pc.u[3] = (uint32_t)kRows;
    pc.u[4] = 1;  // sigmoid gating (MiniCPM5 shape)
    pc.u[5] = 0;  // no selection bias
    const float scale = 1.0f;
    memcpy(&pc.u[6], &scale, 4);
    h.dispatch(h.pipe("moe_route_b"), 1, (uint32_t)m, 1, pc);
}

bool exact_case(H& h, const char* name, int m) {
    std::vector<float> w, x;
    fill_mats(h, m, w, x);
    run_old(h, m, A_TMP);
    run_tiled(h, m, A_DNOUT, kTileToks);
    std::vector<float> a((size_t)m * kRows), b((size_t)m * kRows);
    h.rd(h.act, (size_t)A_TMP * 4, a.data(), a.size() * 4);
    h.rd(h.act, (size_t)A_DNOUT * 4, b.data(), b.size() * 4);
    const bool ok = h.cmp_exact(name, b.data(), a.data(), b.size() * 4);
    h.report(name, ok, 1.0, (double)m * kRows * kCols * 4.0 * 2.0);
    return ok;
}

bool c_tile_m512(H& h) {
    const int m = 512;
    std::vector<float> w, x;
    fill_mats(h, m, w, x);
    run_old(h, m, A_TMP);
    run_tiled(h, m, A_DNOUT, kTileToks);
    std::vector<float> a((size_t)m * kRows), b((size_t)m * kRows);
    h.rd(h.act, (size_t)A_TMP * 4, a.data(), a.size() * 4);
    h.rd(h.act, (size_t)A_DNOUT * 4, b.data(), b.size() * 4);
    const bool ok = h.cmp_exact("router_tiled_m512_exact", b.data(), a.data(),
                                b.size() * 4);
    h.report("router_tiled_m512_exact", ok, 1.0,
             (double)m * kRows * kCols * 4.0 * 2.0);

    // Same logical work for both rows so the reported speedup is the kernel
    // delta, not a different byte count.
    const double bytes = (double)m * kRows * kCols * 4.0 * 2.0;
    const double old_ns = h.bench(h.pipe("gemm_f32"), (uint32_t)kRows, (uint32_t)m,
                                  1, gemm_pc(m, kRows, A_TMP, 0), h.iters);
    h.report("router_gemm_f32_bench", true, old_ns, bytes);
    const double new_ns = h.bench(h.pipe("gemm_f32_tiled"),
                                  (uint32_t)((kRows + kTileRows - 1) / kTileRows),
                                  (uint32_t)((m + kTileToks - 1) / kTileToks), 1,
                                  gemm_pc(m, kRows, A_DNOUT, kTileToks), h.iters);
    h.report("router_tiled_bench", true, new_ns, bytes);
    return ok;
}

// Full routing path: old and tiled logits through moe_route_b must give the
// same expert ids and weights. M=256 keeps dyn[16 + 2*M*k] within the harness
// 64 KiB binding at k=16.
bool c_route_parity(H& h) {
    const int m = 256, k = 16;
    std::vector<float> w, x;
    fill_mats(h, m, w, x);

    run_old(h, m, A_TMP);
    run_route(h, A_TMP, m, k);
    std::vector<uint32_t> a((size_t)2 * m * k);
    h.rd(h.dyn, 16 * 4, a.data(), a.size() * 4);

    run_tiled(h, m, A_DNOUT, kTileToks);
    run_route(h, A_DNOUT, m, k);
    std::vector<uint32_t> b((size_t)2 * m * k);
    h.rd(h.dyn, 16 * 4, b.data(), b.size() * 4);

    const bool ok = h.cmp_exact("router_tiled_route_parity", b.data(), a.data(),
                                b.size() * 4);
    h.report("router_tiled_route_parity", ok, 1.0,
             (double)m * kRows * kCols * 4.0 * 2.0);
    return ok;
}

bool c_tile_m1(H& h)  { return exact_case(h, "router_tiled_m1_exact", 1); }
bool c_tile_tail(H& h) { return exact_case(h, "router_tiled_m13_exact", 13); }

}  // namespace

VK_REGISTER_CASE("router_tiled_m512", c_tile_m512);
VK_REGISTER_CASE("router_tiled_route_parity", c_route_parity);
VK_REGISTER_CASE("router_tiled_m1_exact", c_tile_m1);
VK_REGISTER_CASE("router_tiled_m13_exact", c_tile_tail);

}  // namespace aul
