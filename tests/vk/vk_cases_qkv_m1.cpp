// VK microtests: NODE-qkv M=1 group. gemv_q8_0_s3 merges q|k|v into one
// dispatch (three bases); gemv_q4k_r8 merges the official file's q|k with a
// two-slice select. Rate cases replicate the matrix L times (>=55x L2);
// exactness cases use the real single-layer PC and memcmp the old path.
#include "vk_dense_m1_common.h"

namespace aul {

// ---- qkv (Q8_0): 3-slice select, one dispatch ----
static bool qkv_q8_s3_exact(H& h) {
    const int qr = 4096, kr = 256, vr = 256, cols = 2048;
    const int rows = qr + kr + vr;
    const size_t qb = (size_t)qr * cols, qsb = (size_t)qr * (cols / 32) * 2;
    const size_t kb = (size_t)kr * cols, ksb = (size_t)kr * (cols / 32) * 2;
    std::vector<float> refw;
    h.put_q8(qr, cols, refw, 0, 0);
    h.put_q8(kr, cols, refw, qb, qsb);
    h.put_q8(vr, cols, refw, qb + kb, qsb + ksb);
    std::vector<float> x(cols);
    for (auto& v : x) v = h.rndf();
    std::vector<double> xq;
    h.feed_act_q8(x, xq);
    PC pc{};
    pc.u[0] = 0;
    pc.u[1] = 0;
    pc.u[2] = (uint32_t)(qb / 16);
    pc.u[3] = (uint32_t)(qsb / 2);
    pc.u[4] = cols;
    pc.u[5] = A_OUT;
    pc.u[6] = rows;
    pc.u[7] = (uint32_t)((qb + kb) / 16);
    pc.u[8] = (uint32_t)((qsb + ksb) / 2);
    pc.u[9] = qr;
    pc.u[10] = kr;
    pc.u[11] = 0xFFFFFFFFu;
    VkPipeline p = h.pipe("gemv_q8_0_s3");
    h.dispatch(p, (rows + 3) / 4, 1, 1, pc);
    auto got = h.get_act(A_OUT, rows);
    std::vector<double> ref(rows);
    for (int r = 0; r < rows; r++) {
        const float* w = refw.data() + (size_t)r * cols;
        double acc = 0;
        for (int k = 0; k < cols; k++) acc += (double)w[k] * xq[k];
        ref[r] = acc;
    }
    bool ok = h.cmp("qkv_q8_s3_exact", got.data(), ref.data(), rows, 3e-3, 2e-3);
    h.report("qkv_q8_s3_exact", ok, 0, 0);
    return ok;
}
// memcmp against three gemv_q8_0 calls: same 64-lane subgroup, same K order,
// same scale expression, so the merged write must be byte-identical.
static bool qkv_q8_s3_bitcmp(H& h) {
    const int qr = 4096, kr = 256, vr = 256, cols = 2048;
    const int rows = qr + kr + vr;
    const size_t qb = (size_t)qr * cols, qsb = (size_t)qr * (cols / 32) * 2;
    const size_t kb = (size_t)kr * cols, ksb = (size_t)kr * (cols / 32) * 2;
    std::vector<float> refw;
    h.put_q8(qr, cols, refw, 0, 0);
    h.put_q8(kr, cols, refw, qb, qsb);
    h.put_q8(vr, cols, refw, qb + kb, qsb + ksb);
    std::vector<float> x(cols);
    for (auto& v : x) v = h.rndf();
    std::vector<double> xq;
    h.feed_act_q8(x, xq);
    VkPipeline g0 = h.pipe("gemv_q8_0");
    PC a{};
    a.u[0] = 0; a.u[1] = 0; a.u[4] = cols; a.u[5] = A_OUT; a.u[6] = qr;
    h.dispatch(g0, (qr + 3) / 4, 1, 1, a);
    a.u[0] = (uint32_t)(qb / 16); a.u[1] = (uint32_t)(qsb / 2);
    a.u[5] = A_OUT + qr; a.u[6] = kr;
    h.dispatch(g0, (kr + 3) / 4, 1, 1, a);
    a.u[0] = (uint32_t)((qb + kb) / 16); a.u[1] = (uint32_t)((qsb + ksb) / 2);
    a.u[5] = A_OUT + qr + kr; a.u[6] = vr;
    h.dispatch(g0, (vr + 3) / 4, 1, 1, a);
    PC pc{};
    pc.u[0] = 0; pc.u[1] = 0;
    pc.u[2] = (uint32_t)(qb / 16); pc.u[3] = (uint32_t)(qsb / 2);
    pc.u[4] = cols; pc.u[5] = A_Q; pc.u[6] = rows;
    pc.u[7] = (uint32_t)((qb + kb) / 16); pc.u[8] = (uint32_t)((qsb + ksb) / 2);
    pc.u[9] = qr; pc.u[10] = kr; pc.u[11] = 0xFFFFFFFFu;
    h.dispatch(h.pipe("gemv_q8_0_s3"), (rows + 3) / 4, 1, 1, pc);
    auto raw = h.get_act(A_OUT, rows);
    auto got = h.get_act(A_Q, rows);
    bool ok = h.cmp_exact("qkv_q8_s3_bitcmp", got.data(), raw.data(), rows * 4);
    h.report("qkv_q8_s3_bitcmp", ok, 0, 0);
    return ok;
}
static bool qkv_q8_s3(H& h) {    const int rows = 4608, cols = 2048, L = 12;
    std::vector<float> refw;
    h.put_q8(rows, cols, refw);
    layers_q8(h, rows, cols, L);
    std::vector<float> x(cols);
    for (auto& v : x) v = h.rndf();
    std::vector<double> xq;
    h.feed_act_q8(x, xq);
    PC pc{};
    pc.u[0] = 0; pc.u[1] = 0; pc.u[4] = cols; pc.u[5] = A_OUT;
    pc.u[6] = (uint32_t)(L * rows); pc.u[9] = (uint32_t)(L * rows);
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
    bool ok = h.cmp("qkv_q8_s3", got.data(), ref.data(), rows, 3e-3, 2e-3);
    double bytes = (double)L * rows * cols + (double)L * rows * (cols / 32) * 2 + cols * 4.0;
    double ns = h.bench(p, gx, 1, 1, pc, 10);
    h.report("qkv_q8_s3", ok, ns, bytes);
    printf("{\"m\":\"vk.qkv_q8_s3.l2\",\"layers\":%d,\"mib\":%.1f,\"xl2\":%.1f}\n",
           L, bytes / 1048576.0, bytes / (2.0 * 1048576.0));
    if (bytes / (2.0 * 1048576.0) < 8.0) return false;
    return ok;
}
static bool qkv_q8_tile(H& h) {
    const int rows = 4608, cols = 2048, L = 12;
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
    pc.u[3] = 0;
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
    bool ok = h.cmp("qkv_q8_tile", got.data(), ref.data(), rows, 3e-3, 2e-3);
    double bytes = (double)L * rows * cols + (double)L * rows * (cols / 32) * 2 + cols * 4.0;
    double ns = h.bench(p, gx, 1, 1, pc, 10);
    h.report("qkv_q8_tile", ok, ns, bytes);
    return ok;
}

// ---- qkv (Q4_K): q|k select, v stays its own Q6_K dispatch ----
static bool qkv_q4k_s2_exact(H& h) {
    const int qr = 4096, kr = 256, cols = 2048;
    const int rows = qr + kr;
    const size_t rb = (size_t)cols / 256 * 144;
    std::vector<float> refw;
    h.put_q4k(qr, cols, refw, 0);
    h.put_q4k(kr, cols, refw, (size_t)qr * rb);
    std::vector<float> x(cols);
    for (auto& v : x) v = h.rndf();
    std::vector<double> xq;
    h.feed_act_q8(x, xq);
    PC pc{};
    pc.u[0] = 0;
    pc.u[1] = A_OUT;
    pc.u[2] = cols;
    pc.u[3] = rows;
    pc.u[6] = (uint32_t)((size_t)qr * rb / 16);
    pc.u[7] = qr;
    VkPipeline p = h.pipe("gemv_q4k_r8");
    h.dispatch(p, (rows + 7) / 8, 1, 1, pc);
    auto got = h.get_act(A_OUT, rows);
    std::vector<double> ref(rows);
    for (int r = 0; r < rows; r++) {
        const float* w = refw.data() + (size_t)r * cols;
        double acc = 0;
        for (int k = 0; k < cols; k++) acc += (double)w[k] * xq[k];
        ref[r] = acc;
    }
    bool ok = h.cmp("qkv_q4k_s2_exact", got.data(), ref.data(), rows, 3e-3, 2e-3);
    h.report("qkv_q4k_s2_exact", ok, 0, 0);
    return ok;
}
// memcmp against two gemv_q4k_r8 calls (q then k): the select changes only the
// weight base each row reads, so the merged write must be byte-identical.
static bool qkv_q4k_s2_bitcmp(H& h) {
    const int qr = 4096, kr = 256, cols = 2048;
    const int rows = qr + kr;
    const size_t rb = (size_t)cols / 256 * 144;
    std::vector<float> refw;
    h.put_q4k(qr, cols, refw, 0);
    h.put_q4k(kr, cols, refw, (size_t)qr * rb);
    std::vector<float> x(cols);
    for (auto& v : x) v = h.rndf();
    std::vector<double> xq;
    h.feed_act_q8(x, xq);
    VkPipeline p = h.pipe("gemv_q4k_r8");
    PC a{};
    a.u[0] = 0; a.u[1] = A_OUT; a.u[2] = cols; a.u[3] = qr;
    h.dispatch(p, (qr + 7) / 8, 1, 1, a);
    a.u[0] = (uint32_t)((size_t)qr * rb / 16); a.u[1] = A_OUT + qr; a.u[3] = kr;
    h.dispatch(p, (kr + 7) / 8, 1, 1, a);
    PC pc{};
    pc.u[0] = 0; pc.u[1] = A_Q; pc.u[2] = cols; pc.u[3] = rows;
    pc.u[6] = (uint32_t)((size_t)qr * rb / 16); pc.u[7] = qr;
    h.dispatch(p, (rows + 7) / 8, 1, 1, pc);
    auto raw = h.get_act(A_OUT, rows);
    auto got = h.get_act(A_Q, rows);
    bool ok = h.cmp_exact("qkv_q4k_s2_bitcmp", got.data(), raw.data(), rows * 4);
    h.report("qkv_q4k_s2_bitcmp", ok, 0, 0);
    return ok;
}
static bool qkv_q4k_s2(H& h) {
    const int rows = 4352, cols = 2048, L = 30;
    std::vector<float> refw;
    h.put_q4k(rows, cols, refw);
    layers_q4k(h, rows, cols, L);
    std::vector<float> x(cols);
    for (auto& v : x) v = h.rndf();
    std::vector<double> xq;
    h.feed_act_q8(x, xq);
    PC pc{};
    pc.u[0] = 0; pc.u[1] = A_OUT; pc.u[2] = cols; pc.u[3] = (uint32_t)(L * rows);
    pc.u[7] = (uint32_t)(L * rows);
    VkPipeline p = h.pipe("gemv_q4k_r8");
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
    bool ok = h.cmp("qkv_q4k_s2", got.data(), ref.data(), rows, 3e-3, 2e-3);
    double bytes = (double)L * rows * (cols / 256) * 144 + cols * 4.0;
    double ns = h.bench(p, gx, 1, 1, pc, 10);
    h.report("qkv_q4k_s2", ok, ns, bytes);
    printf("{\"m\":\"vk.qkv_q4k_s2.l2\",\"layers\":%d,\"mib\":%.1f,\"xl2\":%.1f}\n",
           L, bytes / 1048576.0, bytes / (2.0 * 1048576.0));
    if (bytes / (2.0 * 1048576.0) < 8.0) return false;
    return ok;
}
static bool qkv_q4k_tile(H& h) {
    const int rows = 4096, cols = 2048, L = 30;
    std::vector<float> refw;
    h.put_q4k(rows, cols, refw);
    layers_q4k(h, rows, cols, L);
    std::vector<float> x(cols);
    for (auto& v : x) v = h.rndf();
    std::vector<double> xq;
    h.feed_act_q8(x, xq);
    dyn_ntok(h, 1);
    PC pc{};
    pc.u[1] = A_OUT;
    pc.u[2] = cols;
    pc.u[3] = (uint32_t)(L * rows);
    pc.u[4] = (uint32_t)(L * rows);
    VkPipeline p = h.pipe("gemm_q4k");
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
    bool ok = h.cmp("qkv_q4k_tile", got.data(), ref.data(), rows, 3e-3, 2e-3);
    double bytes = (double)L * rows * (cols / 256) * 144 + cols * 4.0;
    double ns = h.bench(p, gx, 1, 1, pc, 10);
    h.report("qkv_q4k_tile", ok, ns, bytes);
    return ok;
}


VK_REGISTER_CASE("qkv_q8_s3_exact", qkv_q8_s3_exact);
VK_REGISTER_CASE("qkv_q8_s3_bitcmp", qkv_q8_s3_bitcmp);
VK_REGISTER_CASE("qkv_q8_s3", qkv_q8_s3);
VK_REGISTER_CASE("qkv_q8_tile", qkv_q8_tile);
VK_REGISTER_CASE("qkv_q4k_s2_exact", qkv_q4k_s2_exact);
VK_REGISTER_CASE("qkv_q4k_s2_bitcmp", qkv_q4k_s2_bitcmp);
VK_REGISTER_CASE("qkv_q4k_s2", qkv_q4k_s2);
VK_REGISTER_CASE("qkv_q4k_tile", qkv_q4k_tile);

}  // namespace aul
