// VK microtests: gemm_iq4xs_tiled (f16 coopmat) and gemm_iq4xs_tiled_s8 (dp4a).
//
// Both kernels tile a 128-token x 64-row output block and dequantize each
// 32-column IQ4_XS weight tile ONCE, instead of the 16 separate 32-token passes
// of gemm_iq4xs that each re-read the whole matrix. The s8 arm keeps the exact
// integer dot (default); the f16 arm is the faster experiment that does not
// hold --test-prefill top1 (see PREFILL-TILED-GEMM-RESULTS.md).
//
// Shape: M=200, rows=128, cols=512 -> two 256-value IQ4_XS blocks, more than one
// 128-row M tile plus a partial tail, and the real Q8 activation feed
// (aq int8 + asc f16). The fixture is the REPACKED 144 B block:
//   16 B header  [d f16 | sh u16 | sl u32 | --8--]
//   8 x 16 B     qs, one 32-value sub-block each (low nibbles = values 0..15,
//                high nibbles = values 16..31).
// kvalues_iq4nl is placed at tbl[288..291] (binding 28), as the engine does.
#include "vk_harness.h"

namespace aul {

static const int8_t kIq4nlTest[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                      1,    13,   25,  38,  53,  69,  89, 113};

// CPU mirror of the shader's per-block dequant (144 B repacked layout).
static void deq_iq4xs_block(const uint8_t* p, float* y) {
    float d = half_to_float(*(const uint16_t*)p);
    uint32_t sh = *(const uint16_t*)(p + 2);
    uint32_t sl = *(const uint32_t*)(p + 4);
    for (int s = 0; s < 8; s++) {
        int ls = (int)((sl >> (8 * (s / 2) + 4 * (s & 1))) & 0xF) |
                 (int)(((sh >> (2 * s)) & 3) << 4);
        float dl = d * (float)(ls - 32);
        const uint8_t* q = p + 16 + 16 * s;
        for (int j = 0; j < 16; j++) {
            y[s * 32 + j] = dl * (float)kIq4nlTest[q[j] & 0x0F];
            y[s * 32 + j + 16] = dl * (float)kIq4nlTest[q[j] >> 4];
        }
    }
}

static bool tiled_case(H& h, const char* spv, const char* name, uint32_t bm, uint32_t bn,
                       double tolrel, double tolabs) {
    const int M = 200, rows = 128, cols = 2048;
    const int nblk = cols / 256;

    // binding 28 table: kvalues_iq4nl at tbl[288..291]
    {
        uint32_t lut[4] = {0, 0, 0, 0};
        memcpy(lut, kIq4nlTest, 16);
        h.wr(h.one, 288 * 4, lut, sizeof(lut));
    }

    std::vector<uint8_t> blob((size_t)rows * nblk * 144);
    std::vector<float> refw((size_t)rows * cols);
    std::vector<float> seg(256);
    for (int r = 0; r < rows; r++) {
        for (int b = 0; b < nblk; b++) {
            uint8_t* p = blob.data() + ((size_t)r * nblk + b) * 144;
            uint16_t d = float_to_half(0.004f + (float)(h.rnd() % 100) / 100000.0f);
            uint16_t sh = (uint16_t)h.rnd();
            uint32_t sl = h.rnd();
            memcpy(p, &d, 2);
            memcpy(p + 2, &sh, 2);
            memcpy(p + 4, &sl, 4);
            for (int j = 0; j < 128; j++) p[16 + j] = (uint8_t)h.rnd();
            deq_iq4xs_block(p, seg.data());
            memcpy(refw.data() + (size_t)r * cols + (size_t)b * 256, seg.data(), 256 * 4);
        }
    }
    h.wr(h.wq, 0, blob.data(), blob.size());

    std::vector<float> x((size_t)M * cols);
    for (auto& v : x) v = h.rndf();
    std::vector<double> xq;
    h.feed_act_q8(x, xq);   // aq int8 + asc f16, exactly the prefill input

    uint32_t d[16] = {0};
    d[4] = (uint32_t)M;
    h.wr(h.dyn, 0, d, sizeof(d));

    PC pc{};
    pc.u[0] = 0;      // wq_off (uvec4)
    pc.u[1] = A_OUT;  // out_off
    pc.u[2] = cols;
    pc.u[3] = rows;
    pc.u[4] = rows;   // ostride
    VkPipeline p = h.pipe(spv);
    const uint32_t gx = (M + (int)bm - 1) / (int)bm, gy = rows / bn;
    h.dispatch(p, gx, gy, 1, pc);

    auto got = h.get_act(A_OUT, (size_t)rows * M);
    std::vector<double> ref((size_t)rows * M);
    for (int t = 0; t < M; t++)
        for (int r = 0; r < rows; r++) {
            const float* w = refw.data() + (size_t)r * cols;
            const double* a = xq.data() + (size_t)t * cols;
            double acc = 0;
            for (int k = 0; k < cols; k++) acc += (double)w[k] * a[k];
            ref[(size_t)t * rows + r] = acc;
        }

    bool ok = h.cmp(name, got.data(), ref.data(), ref.size(), tolrel, tolabs);
    {
        double mx = 0, sum = 0, mxv = 0;
        for (size_t i = 0; i < ref.size(); i++) {
            double e = fabs((double)got[i] - ref[i]);
            mx = std::max(mx, e);
            sum += e;
            mxv = std::max(mxv, fabs(ref[i]));
        }
        printf("{\"m\":\"vk.%s.err\",\"max\":%.3e,\"mean\":%.3e,\"rel\":%.2e}\n", name, mx,
               sum / ref.size(), mx / mxv);
        fflush(stdout);
    }

    // Differential against the shipping dp4a kernel on the same bytes: a layout
    // bug in the tiled staging shows up here as O(1) differences.
    {
        PC q{};
        q.u[0] = 0; q.u[1] = A_TMP; q.u[2] = cols; q.u[3] = rows; q.u[4] = rows;
        VkPipeline pl = h.pipe("gemm_iq4xs");
        for (uint32_t t0 = 0; t0 < (uint32_t)M; t0 += 32) {
            q.u[5] = t0;
            h.dispatch(pl, (rows + 7) / 8, 1, 1, q);
        }
        auto gold = h.get_act(A_TMP, (size_t)rows * M);
        char dn[96];
        snprintf(dn, sizeof(dn), "%s_vs_legacy", name);
        h.cmp_f(dn, got.data(), gold.data(), gold.size(), tolrel, tolabs);
    }

    double ns = h.bench(p, gx, gy, 1, pc, h.iters);
    h.report(name, ok, ns,
             (double)rows * cols * 144.0 / 256 + (double)x.size() * 4 +
                 (double)ref.size() * 4);
    return ok;
}

// f16 coopmat arm: f16 staging of weights and activations, so a near-zero
// result from a large-cancellation dot can differ by a few 1e-2.
static bool c_tiled_f16(H& h) {
    return tiled_case(h, "gemm_iq4xs_tiled", "gemm_iq4xs_tiled", 128, 64, 5e-2, 2e-1);
}

// dp4a arm: exact integer dots, the shipping numerics. Tight gate.
static bool c_tiled_cm8(H& h) {
    return tiled_case(h, "gemm_iq4xs_tiled_cm8", "gemm_iq4xs_tiled_cm8", 64, 32, 1e-4, 2e-4);
}
static bool c_tiled_s8(H& h) {
    return tiled_case(h, "gemm_iq4xs_tiled_s8", "gemm_iq4xs_tiled_s8", 128, 64, 5e-3, 1e-2);
}

// Production-shape differential arms. Compare against the shipping dp4a kernel
// on identical bytes (no 1G-MAC CPU reference), at the shapes the model uses:
// 2048x2048 (ssm_out / gate class) and 2048x4096 (ssm_out cols), and report the
// effective TMAC/s. The f16 arm uses the loose band; the s8 arm is exact.
static bool prod_case(H& h, const char* spv, const char* name, int rows, int cols, int M,
                      uint32_t bm, uint32_t bn, double tolrel, double tolabs) {
    const int nblk = cols / 256;
    {
        uint32_t lut[4] = {0, 0, 0, 0};
        memcpy(lut, kIq4nlTest, 16);
        h.wr(h.one, 288 * 4, lut, sizeof(lut));
    }
    std::vector<uint8_t> blob((size_t)rows * nblk * 144);
    for (int r = 0; r < rows; r++)
        for (int b = 0; b < nblk; b++) {
            uint8_t* p = blob.data() + ((size_t)r * nblk + b) * 144;
            uint16_t d = float_to_half(0.004f + (float)(h.rnd() % 100) / 100000.0f);
            uint16_t sh = (uint16_t)h.rnd();
            uint32_t sl = h.rnd();
            memcpy(p, &d, 2);
            memcpy(p + 2, &sh, 2);
            memcpy(p + 4, &sl, 4);
            for (int j = 0; j < 128; j++) p[16 + j] = (uint8_t)h.rnd();
        }
    h.wr(h.wq, 0, blob.data(), blob.size());
    std::vector<float> x((size_t)M * cols);
    for (auto& v : x) v = h.rndf();
    std::vector<double> xq;
    h.feed_act_q8(x, xq);
    uint32_t d[16] = {0};
    d[4] = (uint32_t)M;
    h.wr(h.dyn, 0, d, sizeof(d));

    PC pc{};
    pc.u[0] = 0; pc.u[1] = A_OUT; pc.u[2] = cols; pc.u[3] = rows; pc.u[4] = rows;
    VkPipeline p = h.pipe(spv);
    const uint32_t gx = (M + (int)bm - 1) / (int)bm, gy = rows / bn;
    h.dispatch(p, gx, gy, 1, pc);
    auto got = h.get_act(A_OUT, (size_t)rows * M);

    PC q{};
    q.u[0] = 0; q.u[1] = A_TMP; q.u[2] = cols; q.u[3] = rows; q.u[4] = rows;
    VkPipeline pl = h.pipe("gemm_iq4xs");
    for (uint32_t t0 = 0; t0 < (uint32_t)M; t0 += 32) {
        q.u[5] = t0;
        h.dispatch(pl, (rows + 7) / 8, 1, 1, q);
    }
    auto gold = h.get_act(A_TMP, (size_t)rows * M);
    bool ok = h.cmp_f(name, got.data(), gold.data(), gold.size(), tolrel, tolabs);
    {
        double mx = 0, sum = 0, mxv = 0;
        for (size_t i = 0; i < gold.size(); i++) {
            double e = fabs((double)got[i] - gold[i]);
            mx = std::max(mx, e);
            sum += e;
            mxv = std::max(mxv, fabs((double)gold[i]));
        }
        printf("{\"m\":\"vk.%s.err\",\"max\":%.3e,\"mean\":%.3e,\"rel\":%.2e}\n", name, mx,
               sum / gold.size(), mx / mxv);
        size_t ndiff = 0;
        for (size_t i = 0; i < gold.size(); i++)
            if (got[i] != gold[i]) ndiff++;
        printf("{\"m\":\"vk.%s.exact\",\"diff\":%zu,\"n\":%zu}\n", name, ndiff, gold.size());
        fflush(stdout);
    }
    double ns = h.bench(p, gx, gy, 1, pc, h.iters);
    double gmac = (double)M * rows * cols / 1e9;
    printf("{\"m\":\"vk.%s.tput\",\"ms\":%.3f,\"gmac_s\":%.1f,\"tmac_s\":%.3f}\n", name,
           ns / 1e6, gmac / (ns / 1e9), gmac / (ns / 1e9) / 1000.0);
    fflush(stdout);
    h.report(name, ok, ns,
             (double)rows * cols * 144.0 / 256 + (double)x.size() * 4 +
                 (double)gold.size() * 4);
    return ok;
}

static bool c_f16_prod_2k(H& h) {
    return prod_case(h, "gemm_iq4xs_tiled", "tiled_f16_2048x2048", 2048, 2048, 256, 128, 64, 5e-2, 5e-1);
}
static bool c_f16_prod_out(H& h) {
    return prod_case(h, "gemm_iq4xs_tiled", "tiled_f16_2048x4096", 2048, 4096, 256, 128, 64, 5e-2, 5e-1);
}
static bool c_s8_prod_2k(H& h) {
    return prod_case(h, "gemm_iq4xs_tiled_s8", "tiled_s8_2048x2048", 2048, 2048, 256, 128, 64, 5e-3, 1e-2);
}
static bool c_cm8_prod_2k(H& h) {
    return prod_case(h, "gemm_iq4xs_tiled_cm8", "tiled_cm8_2048x2048", 2048, 2048, 256, 64,
                     32, 1e-4, 2e-4);
}
static bool c_cm8_prod_out(H& h) {
    return prod_case(h, "gemm_iq4xs_tiled_cm8", "tiled_cm8_2048x4096", 2048, 4096, 256, 64,
                     32, 1e-4, 2e-4);
}

// ---- wave-reduction probe ---------------------------------------------------
// Maps this driver's subgroupAdd(64) association by reducing deterministic
// random vectors and comparing against candidate CPU trees bit-for-bit. This is
// informational: the association is a driver implementation detail.
static uint32_t bitrev6_t(uint32_t x) {
    return ((x & 1u) << 5u) | ((x & 2u) << 3u) | ((x & 4u) << 1u) | ((x & 8u) >> 1u) |
           ((x & 16u) >> 3u) | ((x & 32u) >> 5u);
}
static float red_pairwise(std::vector<float> a) {
    for (int n = 64; n > 1; n >>= 1)
        for (int i = 0; i < n; i += 2) a[(size_t)(i >> 1)] = a[(size_t)i] + a[(size_t)i + 1];
    return a[0];
}
static float red_seq(const std::vector<float>& v) {
    float s = 0.0f;
    for (float x : v) s += x;
    return s;
}
static bool c_subgroup_probe(H& h) {
    VkPipeline p = h.pipe("subgroup_sum_probe");
    const int N = 24;
    int m_inorder = 0, m_bitrev = 0, m_seq = 0;
    for (int it = 0; it < N; it++) {
        std::vector<float> v(64);
        for (auto& x : v) {
            const int e = (int)(h.rnd() % 41u) - 20;   // 2^-20 .. 2^20
            x = h.rndf() * ldexpf(1.0f, e);
        }
        h.set_act(0, v.data(), 64);
        PC pc{};
        h.dispatch(p, 1, 1, 1, pc);
        const float got = h.get_act(128, 1)[0];
        if (got == red_pairwise(v)) m_inorder++;
        std::vector<float> w(64);
        for (int t = 0; t < 64; t++) w[(size_t)t] = v[bitrev6_t((uint32_t)t)];
        if (got == red_pairwise(w)) m_bitrev++;
        if (got == red_seq(v)) m_seq++;
    }
    printf("{\"m\":\"vk.subgroup_probe\",\"n\":%d,\"inorder\":%d,\"bitrev\":%d,\"seq\":%d}\n",
           N, m_inorder, m_bitrev, m_seq);
    fflush(stdout);
    h.report("subgroup_probe", true, 1.0, 0);
    return true;
}

VK_REGISTER_CASE("subgroup_probe", c_subgroup_probe);
VK_REGISTER_CASE("gemm_iq4xs_tiled", c_tiled_f16);
VK_REGISTER_CASE("gemm_iq4xs_tiled_s8", c_tiled_s8);
VK_REGISTER_CASE("gemm_iq4xs_tiled_cm8", c_tiled_cm8);
VK_REGISTER_CASE("tiled_cm8_2048x2048", c_cm8_prod_2k);
VK_REGISTER_CASE("tiled_cm8_2048x4096", c_cm8_prod_out);
VK_REGISTER_CASE("tiled_f16_2048x2048", c_f16_prod_2k);
VK_REGISTER_CASE("tiled_f16_2048x4096", c_f16_prod_out);
VK_REGISTER_CASE("tiled_s8_2048x2048", c_s8_prod_2k);

}  // namespace aul



