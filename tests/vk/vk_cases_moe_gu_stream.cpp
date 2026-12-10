// VK microtests for the AULTRAI_MOE_GU_STREAM gate/up bodies.
// Both kernels are memcmp-compared against the production arms they replace
// (gemv_q4k_moe_b / gemv_q6k_moe_b) on the same synthetic weights, activation
// and routing map, then the same shape is timed for a kernel-only GB/s row.
#include "vk_harness.h"
#include <vector>

namespace aul {
namespace {

struct Shape {
    uint32_t rows, cols;
    bool q4k;
};

static uint32_t sb_bytes(bool q4k) { return q4k ? 144u : 208u; }
static uint32_t sb_uvec(bool q4k) { return q4k ? 9u : 13u; }

static void fill_session(H& h, const Shape& s, uint32_t nslot) {
    const uint32_t nblk = s.cols / 256u;
    std::vector<uint8_t> blob((size_t)16u * s.rows * nblk * sb_bytes(s.q4k));
    for (auto& b : blob) b = (uint8_t)h.rnd();
    h.wr(h.wq, 0, blob.data(), blob.size());
    if (!s.q4k) {
        std::vector<uint16_t> ds((size_t)16u * s.rows * nblk);
        for (auto& d : ds) d = float_to_half(5e-4f + (h.rnd() % 1000u) * 1e-7f);
        h.wr(h.ws, 0, ds.data(), ds.size() * 2);
    }
    std::vector<int8_t> aq((size_t)s.cols);
    for (auto& v : aq) v = (int8_t)((int)(h.rnd() % 255u) - 127);
    h.wr(h.aq, 0, aq.data(), aq.size());
    std::vector<uint16_t> asc((size_t)(s.cols / 32u));
    for (auto& v : asc) v = float_to_half(5e-3f + (h.rnd() % 1000u) * 1e-6f);
    h.wr(h.asc, 0, asc.data(), asc.size() * 2);
    std::vector<int32_t> asum((size_t)(s.cols / 16u) + 4u);
    for (uint32_t g = 0; g < s.cols / 16u; g++) {
        int32_t sum = 0;
        for (uint32_t i = 0; i < 16u; i++) sum += aq[g * 16u + i];
        asum[g] = sum;
    }
    h.wr(h.asum, 0, asum.data(), asum.size() * 4);
    std::vector<uint32_t> map(16u + 2u * nslot, 0u);
    map[4] = 1u;
    for (uint32_t sl = 0; sl < nslot; sl++) {
        map[16u + 2u * sl] = sl;
        map[16u + 2u * sl + 1u] = H::float2u(1.0f);
    }
    h.wr(h.dyn, 0, map.data(), map.size() * 4);
}

static PC make_pc(const Shape& s, uint32_t out_off, uint32_t flags, uint32_t nslot,
                  uint32_t stride_uvec) {
    PC pc{};
    pc.u[0] = 0u;
    pc.u[1] = 0u;
    pc.u[2] = s.cols;
    pc.u[3] = out_off;
    pc.u[4] = s.rows;
    pc.u[5] = flags;
    pc.u[6] = nslot;
    pc.u[7] = stride_uvec;
    return pc;
}

static uint32_t stride_of(const Shape& s) {
    return s.rows * (s.cols / 256u) * sb_uvec(s.q4k);
}

static double weight_bytes(const Shape& s, uint32_t experts) {
    return (double)experts * s.rows * (s.cols / 256u) * sb_bytes(s.q4k);
}

static void zero_region(H& h, uint32_t off, size_t n) {
    std::vector<float> z(n, 0.0f);
    h.wr(h.act, (size_t)off * 4, z.data(), n * 4);
}

// Old vs new on identical input; per-slot output (flags bit2) is memcmp'd.
static bool exact_cmp(H& h, const Shape& s, uint32_t nslot, const char* old_name,
                      const char* new_name) {
    VkPipeline pnew = h.vk.make_pipeline_optional(new_name, (uint32_t)sizeof(PC));
    if (pnew == VK_NULL_HANDLE) {
        printf("{\"m\":\"moe_gu_stream.MISSING\",\"kernel\":\"%s\"}\n", new_name);
        return false;
    }
    VkPipeline pold = h.pipe(old_name);
    fill_session(h, s, nslot);
    const uint32_t outn = nslot * s.rows;
    zero_region(h, A_ML, outn);
    zero_region(h, A_TMP, outn);
    const uint32_t stride = stride_of(s);
    PC po = make_pc(s, A_ML, 4u, nslot, stride);
    PC pn = make_pc(s, A_TMP, 4u, nslot, stride);
    h.dispatch(pold, 1u, (s.rows + 3u) / 4u, 1u, po);
    h.dispatch(pnew, 1u, (s.rows + 3u) / 4u, 1u, pn);
    std::vector<float> a = h.get_act(A_ML, outn);
    std::vector<float> b = h.get_act(A_TMP, outn);
    return h.cmp_exact("moe_gu_stream_exact", b.data(), a.data(), outn * sizeof(float));
}

// Kernel-only GB/s for one pipeline at the gate/up shape.
static void bench_one(H& h, const Shape& s, uint32_t nslot, const char* name,
                      const char* tag) {
    VkPipeline p = h.pipe(name);
    fill_session(h, s, nslot);
    PC pc = make_pc(s, A_ML, 4u, nslot, stride_of(s));
    double ns = h.bench(p, 1u, (s.rows + 3u) / 4u, 1u, pc, h.iters);
    double bytes = weight_bytes(s, nslot);
    printf("{\"m\":\"moe_gu_stream_gbs.%s\",\"gbs\":%.2f}\n", tag, bytes / ns);
}

static bool c_gate_stream(H& h) {
    bool ok = true;
    ok &= exact_cmp(h, Shape{512u, 2048u, true}, 16u, "gemv_q4k_moe_b",
                    "gemv_q4k_moe_stream");
    ok &= exact_cmp(h, Shape{515u, 2048u, true}, 15u, "gemv_q4k_moe_b",
                    "gemv_q4k_moe_stream");
    ok &= exact_cmp(h, Shape{515u, 2048u, true}, 16u, "gemv_q4k_moe_b",
                    "gemv_q4k_moe_stream");
    h.report("moe_gate_stream_exact", ok, 1.0, 0.0);
    bench_one(h, Shape{512u, 2048u, true}, 16u, "gemv_q4k_moe_b", "gate_q4k_old");
    bench_one(h, Shape{512u, 2048u, true}, 16u, "gemv_q4k_moe_stream",
              "gate_q4k_stream");
    return ok;
}

static bool c_up_stream(H& h) {
    bool ok = true;
    ok &= exact_cmp(h, Shape{512u, 2048u, true}, 16u, "gemv_q4k_moe_b",
                    "gemv_q4k_moe_stream");
    ok &= exact_cmp(h, Shape{512u, 2048u, false}, 16u, "gemv_q6k_moe_b",
                    "gemv_q6k_moe_stream");
    ok &= exact_cmp(h, Shape{515u, 2048u, false}, 15u, "gemv_q6k_moe_b",
                    "gemv_q6k_moe_stream");
    ok &= exact_cmp(h, Shape{515u, 2048u, false}, 16u, "gemv_q6k_moe_b",
                    "gemv_q6k_moe_stream");
    h.report("moe_up_stream_exact", ok, 1.0, 0.0);
    bench_one(h, Shape{512u, 2048u, true}, 16u, "gemv_q4k_moe_b", "up_q4k_old");
    bench_one(h, Shape{512u, 2048u, true}, 16u, "gemv_q4k_moe_stream",
              "up_q4k_stream");
    bench_one(h, Shape{512u, 2048u, false}, 16u, "gemv_q6k_moe_b", "up_q6k_old");
    bench_one(h, Shape{512u, 2048u, false}, 16u, "gemv_q6k_moe_stream",
              "up_q6k_stream");
    return ok;
}

}  // namespace

VK_REGISTER_CASE("moe_gate_stream", c_gate_stream);
VK_REGISTER_CASE("moe_up_stream", c_up_stream);

}  // namespace aul
