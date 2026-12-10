// VK microtests: NODE-wo and NODE-attn_gate M=1 group. gemv_q8_0_s3 in
// single-matrix form, plus the fused gate epilogue (GEMV + sigmoid in one
// dispatch) for the Q8_0 and Q4_K bodies. Rate cases replicate the matrix
// L times (>=55x L2); exactness cases memcmp the two-dispatch path.
#include "vk_dense_m1_common.h"

namespace aul {

// ---- wo / attn gate: one matrix, same body ----
static bool single_q8_case(H& h, const char* name, int rows, int cols, int L) {
    std::vector<float> refw;
    h.put_q8(rows, cols, refw);
    layers_q8(h, rows, cols, L);
    std::vector<float> x(cols);
    for (auto& v : x) v = h.rndf();
    std::vector<double> xq;
    h.feed_act_q8(x, xq);
    PC pc{};
    pc.u[4] = cols;
    pc.u[5] = A_OUT;
    pc.u[6] = (uint32_t)(L * rows);
    pc.u[9] = (uint32_t)(L * rows);
    pc.u[11] = 0xFFFFFFFFu;
    VkPipeline p = h.pipe("gemv_q8_0_s3");
    const uint32_t gx = (uint32_t)(L * rows + 3) / 4;
    h.dispatch(p, gx, 1, 1, pc);
    auto got = h.get_act(A_OUT, rows);
    std::vector<double> ref(rows);
    for (int r = 0; r < rows; r++) {
        const float* w = refw.data() + (size_t)r * cols;
        double acc = 0;
        for (int k = 0; k < cols; k++) acc += (double)w[k] * xq[k];
        ref[r] = acc;
    }
    bool ok = h.cmp(name, got.data(), ref.data(), rows, 3e-3, 2e-3);
    double bytes = (double)L * rows * cols + (double)L * rows * (cols / 32) * 2 + cols * 4.0;
    double ns = h.bench(p, gx, 1, 1, pc, 10);
    h.report(name, ok, ns, bytes);
    return ok;
}
static bool wo_q8_s3(H& h) { return single_q8_case(h, "wo_q8_s3", 2048, 4096, 14); }
static bool gate_q8_s3(H& h) { return single_q8_case(h, "gate_q8_s3", 4096, 2048, 14); }

static bool single_q8_tile(H& h, const char* name, int rows, int cols, int L) {
    std::vector<float> refw;
    h.put_q8(rows, cols, refw);
    layers_q8(h, rows, cols, L);
    std::vector<float> x(cols);
    for (auto& v : x) v = h.rndf();
    std::vector<double> xq;
    h.feed_act_q8(x, xq);
    dyn_ntok(h, 1);
    PC pc{};
    pc.u[2] = A_OUT;
    pc.u[5] = cols;
    pc.u[6] = (uint32_t)(L * rows);
    pc.u[7] = (uint32_t)(L * rows);
    VkPipeline p = h.pipe("gemm_q8_0");
    const uint32_t gx = (uint32_t)(L * rows + 7) / 8;
    h.dispatch(p, gx, 1, 1, pc);
    auto got = h.get_act(A_OUT, rows);
    std::vector<double> ref(rows);
    for (int r = 0; r < rows; r++) {
        const float* w = refw.data() + (size_t)r * cols;
        double acc = 0;
        for (int k = 0; k < cols; k++) acc += (double)w[k] * xq[k];
        ref[r] = acc;
    }
    bool ok = h.cmp(name, got.data(), ref.data(), rows, 3e-3, 2e-3);
    double bytes = (double)L * rows * cols + (double)L * rows * (cols / 32) * 2 + cols * 4.0;
    double ns = h.bench(p, gx, 1, 1, pc, 10);
    h.report(name, ok, ns, bytes);
    return ok;
}
static bool wo_q8_tile(H& h) { return single_q8_tile(h, "wo_q8_tile", 2048, 4096, 14); }
static bool gate_q8_tile(H& h) { return single_q8_tile(h, "gate_q8_tile", 4096, 2048, 14); }

// ---- attn-gate fusion: GEMV + sigmoid in one dispatch ----
static bool gate_q8_s3_fused(H& h) {
    const int rows = 4096, cols = 2048, L = 14;
    std::vector<float> refw;
    h.put_q8(rows, cols, refw);
    layers_q8(h, rows, cols, L);
    std::vector<float> x(cols);
    for (auto& v : x) v = h.rndf();
    std::vector<double> xq;
    h.feed_act_q8(x, xq);
    std::vector<float> attn(rows);
    for (auto& v : attn) v = h.rndf();
    h.set_act(A_ATT, attn.data(), rows);
    PC pc{};
    pc.u[4] = cols;
    pc.u[5] = 0;
    pc.u[6] = (uint32_t)(L * rows);
    pc.u[9] = (uint32_t)(L * rows);
    pc.u[11] = A_ATT;
    VkPipeline p = h.pipe("gemv_q8_0_s3");
    const uint32_t gx = (uint32_t)(L * rows + 3) / 4;
    h.dispatch(p, gx, 1, 1, pc);
    auto got = h.get_act(A_ATT, rows);
    std::vector<double> ref(rows);
    for (int r = 0; r < rows; r++) {
        const float* w = refw.data() + (size_t)r * cols;
        double acc = 0;
        for (int k = 0; k < cols; k++) acc += (double)w[k] * xq[k];
        ref[r] = (double)attn[r] * (1.0 / (1.0 + std::exp(-acc)));
    }
    bool ok = h.cmp("gate_q8_s3_fused", got.data(), ref.data(), rows, 3e-3, 2e-3);
    double bytes = (double)L * rows * cols + (double)L * rows * (cols / 32) * 2 +
                   cols * 4.0 + rows * 8.0;
    double ns = h.bench(p, gx, 1, 1, pc, 10);
    h.report("gate_q8_s3_fused", ok, ns, bytes);
    return ok;
}
static bool gate_q4k_r8_fused(H& h) {
    const int rows = 4096, cols = 2048, L = 30;
    std::vector<float> refw;
    h.put_q4k(rows, cols, refw);
    layers_q4k(h, rows, cols, L);
    std::vector<float> x(cols);
    for (auto& v : x) v = h.rndf();
    std::vector<double> xq;
    h.feed_act_q8(x, xq);
    std::vector<float> attn(rows);
    for (auto& v : attn) v = h.rndf();
    h.set_act(A_ATT, attn.data(), rows);
    PC pc{};
    pc.u[1] = 0;
    pc.u[2] = cols;
    pc.u[3] = (uint32_t)(L * rows);
    pc.u[7] = (uint32_t)(L * rows);
    pc.u[8] = A_ATT;
    VkPipeline p = h.pipe("gemv_q4k_r8");
    const uint32_t gx = (uint32_t)(L * rows + 7) / 8;
    h.dispatch(p, gx, 1, 1, pc);
    auto got = h.get_act(A_ATT, rows);
    std::vector<double> ref(rows);
    for (int r = 0; r < rows; r++) {
        const float* w = refw.data() + (size_t)r * cols;
        double acc = 0;
        for (int k = 0; k < cols; k++) acc += (double)w[k] * xq[k];
        ref[r] = (double)attn[r] * (1.0 / (1.0 + std::exp(-acc)));
    }
    bool ok = h.cmp("gate_q4k_r8_fused", got.data(), ref.data(), rows, 3e-3, 2e-3);
    double bytes = (double)L * rows * (cols / 256) * 144 + cols * 4.0 + rows * 8.0;
    double ns = h.bench(p, gx, 1, 1, pc, 10);
    h.report("gate_q4k_r8_fused", ok, ns, bytes);
    return ok;
}

// memcmp against (GEMV -> GATE) + attn_gate: f32 store/reload is lossless and
// the sigmoid expression is the same, so the fused ATTN must be byte-identical.
static bool gate_q8_s3_fused_bitcmp(H& h) {
    const int rows = 4096, cols = 2048;
    std::vector<float> refw;
    h.put_q8(rows, cols, refw);
    std::vector<float> x(cols);
    for (auto& v : x) v = h.rndf();
    std::vector<double> xq;
    h.feed_act_q8(x, xq);
    std::vector<float> attn(rows);
    for (auto& v : attn) v = h.rndf();
    PC g{};
    g.u[4] = cols; g.u[5] = A_G; g.u[6] = rows; g.u[9] = rows; g.u[11] = 0xFFFFFFFFu;
    VkPipeline s3p = h.pipe("gemv_q8_0_s3");
    h.set_act(A_ATT, attn.data(), rows);
    h.dispatch(s3p, (rows + 3) / 4, 1, 1, g);
    PC ap{};
    ap.u[0] = A_ATT; ap.u[1] = A_G; ap.u[2] = rows;
    h.dispatch(h.pipe("attn_gate"), (rows + 255) / 256, 1, 1, ap);
    auto raw = h.get_act(A_ATT, rows);
    h.set_act(A_ATT, attn.data(), rows);
    g.u[5] = 0; g.u[11] = A_ATT;
    h.dispatch(s3p, (rows + 3) / 4, 1, 1, g);
    auto got = h.get_act(A_ATT, rows);
    bool ok = h.cmp_exact("gate_q8_s3_fused_bitcmp", got.data(), raw.data(), rows * 4);
    h.report("gate_q8_s3_fused_bitcmp", ok, 0, 0);
    return ok;
}
static bool gate_q4k_r8_fused_bitcmp(H& h) {
    const int rows = 4096, cols = 2048;
    std::vector<float> refw;
    h.put_q4k(rows, cols, refw);
    std::vector<float> x(cols);
    for (auto& v : x) v = h.rndf();
    std::vector<double> xq;
    h.feed_act_q8(x, xq);
    std::vector<float> attn(rows);
    for (auto& v : attn) v = h.rndf();
    VkPipeline p = h.pipe("gemv_q4k_r8");
    PC g{};
    g.u[1] = A_G; g.u[2] = cols; g.u[3] = rows; g.u[7] = rows;
    h.set_act(A_ATT, attn.data(), rows);
    h.dispatch(p, (rows + 7) / 8, 1, 1, g);
    PC ap{};
    ap.u[0] = A_ATT; ap.u[1] = A_G; ap.u[2] = rows;
    h.dispatch(h.pipe("attn_gate"), (rows + 255) / 256, 1, 1, ap);
    auto raw = h.get_act(A_ATT, rows);
    h.set_act(A_ATT, attn.data(), rows);
    g.u[1] = 0; g.u[8] = A_ATT;
    h.dispatch(p, (rows + 7) / 8, 1, 1, g);
    auto got = h.get_act(A_ATT, rows);
    bool ok = h.cmp_exact("gate_q4k_r8_fused_bitcmp", got.data(), raw.data(), rows * 4);
    h.report("gate_q4k_r8_fused_bitcmp", ok, 0, 0);
    return ok;
}


VK_REGISTER_CASE("wo_q8_s3", wo_q8_s3);
VK_REGISTER_CASE("wo_q8_tile", wo_q8_tile);
VK_REGISTER_CASE("gate_q8_s3", gate_q8_s3);
VK_REGISTER_CASE("gate_q8_tile", gate_q8_tile);
VK_REGISTER_CASE("gate_q8_s3_fused", gate_q8_s3_fused);
VK_REGISTER_CASE("gate_q4k_r8_fused", gate_q4k_r8_fused);
VK_REGISTER_CASE("gate_q8_s3_fused_bitcmp", gate_q8_s3_fused_bitcmp);
VK_REGISTER_CASE("gate_q4k_r8_fused_bitcmp", gate_q4k_r8_fused_bitcmp);

}  // namespace aul
