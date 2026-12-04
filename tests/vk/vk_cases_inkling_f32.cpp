// VK microtests: F32 GEMV/GEMM for Inkling router/rel/sink (INK-029).
// CPU reference mirrors the kernel's per-lane float/FMA accumulation and
// 64-lane tree; comparison is rel 1e-5 (GPU FMA association, no quant).
// gemm_f32 must use the same per-row lane reduction as gemv_f32 so M=1 is exact.
#include "vk_harness.h"
#include <algorithm>

namespace aul {

enum class F32Fill { Random, ZeroNeg, Positive };

// Mirror the kernel: each lane accumulates its strided columns in float, then
// a 64-lane xor tree (subgroupAdd order). This keeps the CPU check tight
// (rel < 1e-5) even when a long F32 dot nearly cancels; a double dot would
// diverge by ~1e-4 purely from the GPU's float association.
static float f32_dot_ref(const float* w, const float* x, int cols) {
    float lane[64] = {};
    for (int l = 0; l < 64; l++)
        for (int c = l; c < cols; c += 64) lane[l] = fmaf(w[c], x[c], lane[l]);
    for (int step = 32; step >= 1; step >>= 1)
        for (int l = 0; l < 64; l++) lane[l] += lane[l ^ step];
    return lane[0];
}


static void fill_f32(H& h, std::vector<float>& v, F32Fill mode, size_t valid) {
    for (size_t i = 0; i < v.size(); i++) {
        if (mode == F32Fill::ZeroNeg) {
            v[i] = (i < valid) ? ((i % 3 == 0) ? 0.0f : ((i & 1) ? -0.75f : 0.5f)) : 1.0e9f;
        } else if (mode == F32Fill::Positive) {
            v[i] = (i < valid) ? (0.1f + h.rndpos()) : 1.0e9f;
        } else {
            v[i] = (i < valid) ? h.rndf() : 1.0e9f;
        }
    }
}

static bool run_gemv(H& h, const char* name, int rows, int cols, int stride, F32Fill mode) {
    const size_t wcount = (size_t)rows * (size_t)stride;
    std::vector<float> w(wcount), x((size_t)cols);
    fill_f32(h, w, mode, (size_t)rows * (size_t)cols);
    for (int c = 0; c < cols; c++) {
        if (mode == F32Fill::ZeroNeg) x[c] = (c & 1) ? -0.5f : 0.0f;
        else if (mode == F32Fill::Positive) x[c] = 0.1f + h.rndpos();
        else x[c] = h.rndf();
    }
    h.wr(h.wf, 0, w.data(), w.size() * 4);
    h.set_act(A_Q, x.data(), x.size());

    PC pc{};
    pc.u[0] = 0;                 // wf_off
    pc.u[1] = A_Q;               // x_off
    pc.u[2] = A_TMP;             // out_off
    pc.u[3] = (uint32_t)rows;
    pc.u[4] = (uint32_t)cols;
    pc.u[5] = (uint32_t)stride;
    h.dispatch(h.pipe("gemv_f32"), (uint32_t)rows, 1, 1, pc);

    std::vector<float> got((size_t)rows);
    h.rd(h.act, (size_t)A_TMP * 4, got.data(), got.size() * 4);
    std::vector<double> ref((size_t)rows);
    for (int r = 0; r < rows; r++)
        ref[(size_t)r] = (double)f32_dot_ref(w.data() + (size_t)r * stride, x.data(), cols);
    const bool ok = h.cmp(name, got.data(), ref.data(), (size_t)rows, 1e-5, 1e-6);
    h.report(name, ok, 1.0, (double)rows * cols * 4.0 * 2.0);
    return ok;
}

static bool run_gemm(H& h, const char* name, int rows, int cols, int m, int ostride) {
    std::vector<float> w((size_t)rows * (size_t)cols), x((size_t)m * (size_t)cols);
    fill_f32(h, w, F32Fill::Random, w.size());
    for (auto& v : x) v = h.rndf();
    h.wr(h.wf, 0, w.data(), w.size() * 4);
    h.set_act(A_Q, x.data(), x.size());

    PC pc{};
    pc.u[0] = 0;                 // wf_off
    pc.u[1] = A_Q;               // x_off
    pc.u[2] = A_TMP;             // out_off
    pc.u[3] = (uint32_t)rows;
    pc.u[4] = (uint32_t)cols;
    pc.u[5] = (uint32_t)m;
    pc.u[6] = (uint32_t)ostride;
    h.dispatch(h.pipe("gemm_f32"), (uint32_t)rows, (uint32_t)m, 1, pc);

    std::vector<float> got((size_t)m * (size_t)ostride);
    h.rd(h.act, (size_t)A_TMP * 4, got.data(), got.size() * 4);
    std::vector<float> flat((size_t)m * (size_t)rows);
    std::vector<double> ref((size_t)m * (size_t)rows);
    for (int t = 0; t < m; t++)
        for (int r = 0; r < rows; r++) {
            const size_t j = (size_t)t * (size_t)rows + (size_t)r;
            flat[j] = got[(size_t)t * ostride + r];
            ref[j] = (double)f32_dot_ref(w.data() + (size_t)r * cols,
                                         x.data() + (size_t)t * cols, cols);
        }
    const bool ok = h.cmp(name, flat.data(), ref.data(), flat.size(), 1e-5, 1e-6);
    h.report(name, ok, 1.0, (double)m * rows * cols * 4.0 * 2.0);
    return ok;
}

static bool c_gemv_small(H& h)  { return run_gemv(h, "gemv_f32_small", 3, 17, 22, F32Fill::Random); }
static bool c_gemv_router(H& h) { return run_gemv(h, "gemv_f32_router", 128, 2304, 2304, F32Fill::Random); }
static bool c_gemv_rel(H& h)    { return run_gemv(h, "gemv_f32_rel", 384, 2304, 2304, F32Fill::Positive); }
static bool c_gemv_sink(H& h)   { return run_gemv(h, "gemv_f32_sink", 24, 2304, 2304, F32Fill::Random); }
static bool c_gemv_edges(H& h)  { return run_gemv(h, "gemv_f32_zero_neg", 4, 64, 68, F32Fill::ZeroNeg); }
static bool c_gemm_m512(H& h)   { return run_gemm(h, "gemm_f32_m512", 8, 257, 512, 11); }

// gemm_f32 with M=1 must be bit-identical to gemv_f32 (same lane reduction).
static bool c_gemm_m1_exact(H& h) {
    const int rows = 5, cols = 33, ostride = 5;
    std::vector<float> w((size_t)rows * cols), x((size_t)cols);
    for (auto& v : w) v = h.rndf();
    for (auto& v : x) v = h.rndf();
    h.wr(h.wf, 0, w.data(), w.size() * 4);
    h.set_act(A_Q, x.data(), x.size());

    PC gv{};
    gv.u[0] = 0; gv.u[1] = A_Q; gv.u[2] = A_TMP;
    gv.u[3] = (uint32_t)rows; gv.u[4] = (uint32_t)cols; gv.u[5] = (uint32_t)cols;
    h.dispatch(h.pipe("gemv_f32"), (uint32_t)rows, 1, 1, gv);

    PC gm{};
    gm.u[0] = 0; gm.u[1] = A_Q; gm.u[2] = A_DNOUT;
    gm.u[3] = (uint32_t)rows; gm.u[4] = (uint32_t)cols; gm.u[5] = 1; gm.u[6] = (uint32_t)ostride;
    h.dispatch(h.pipe("gemm_f32"), (uint32_t)rows, 1, 1, gm);

    std::vector<float> a((size_t)rows), b((size_t)rows);
    h.rd(h.act, (size_t)A_TMP * 4, a.data(), a.size() * 4);
    h.rd(h.act, (size_t)A_DNOUT * 4, b.data(), b.size() * 4);
    const bool ok = h.cmp_exact("gemm_f32_m1_exact", b.data(), a.data(), a.size() * 4);
    h.report("gemm_f32_m1_exact", ok, 1.0, (double)rows * cols * 4.0 * 2.0);
    return ok;
}

VK_REGISTER_CASE("gemv_f32_small", c_gemv_small);
VK_REGISTER_CASE("gemv_f32_router", c_gemv_router);
VK_REGISTER_CASE("gemv_f32_rel", c_gemv_rel);
VK_REGISTER_CASE("gemv_f32_sink", c_gemv_sink);
VK_REGISTER_CASE("gemv_f32_zero_neg", c_gemv_edges);
VK_REGISTER_CASE("gemm_f32_m512", c_gemm_m512);
VK_REGISTER_CASE("gemm_f32_m1_exact", c_gemm_m1_exact);

}  // namespace aul
