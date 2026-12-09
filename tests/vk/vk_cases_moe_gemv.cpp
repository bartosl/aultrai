// VK microtests for the MoE expert GEMV bandwidth item (O1 / MCP5-P2).
// Standalone GB/s at the MiniCPM5 expert shapes (gate/up K=2048 rows=512,
// down K=512 rows=2048, 16 experts) for the _b kernels, plus a bit-exact
// old-vs-new comparison of the optional AULTRAI_MOE_GEMV2 kernels on the same
// synthetic input (exact bytes, including rows not a multiple of the
// workgroup size). No CPU reference is needed: both kernels run on identical
// data/maps and their outputs are memcmp'd.
#include "vk_harness.h"
#include <cstring>
#include <vector>

namespace aul {
namespace {

struct Shape {
    uint32_t rows, cols;
    bool q4k;
};

static uint32_t sb_bytes(bool q4k) { return q4k ? 144u : 208u; }
static uint32_t sb_uvec(bool q4k) { return q4k ? 9u : 13u; }

// Fill one expert-block matrix blob (SoA layout: expert-major, row-major
// superblocks; Q6_K block scale in ws, like repack writes it) plus a matching
// activation q8 slice set. Routing map: 16 slots -> experts 0..15, weight 1.
static void fill_session(H& h, const Shape& s, uint32_t nslot, bool per_slot_act) {
    const uint32_t nblk = s.cols / 256u;
    std::vector<uint8_t> blob((size_t)16u * s.rows * nblk * sb_bytes(s.q4k));
    for (auto& b : blob) b = (uint8_t)h.rnd();
    h.wr(h.wq, 0, blob.data(), blob.size());
    if (!s.q4k) {
        std::vector<uint16_t> ds((size_t)16u * s.rows * nblk);
        for (auto& d : ds) d = float_to_half(5e-4f + (h.rnd() % 1000u) * 1e-7f);
        h.wr(h.ws, 0, ds.data(), ds.size() * 2);
    }
    // Activation q8: fill enough for nslot slices (the down path uses per-slot
    // activation; gate/up reuse slice 0).
    const uint32_t slices = per_slot_act ? nslot : 1u;
    std::vector<int8_t> aq((size_t)slices * s.cols);
    for (auto& v : aq) v = (int8_t)((int)(h.rnd() % 255u) - 127);
    h.wr(h.aq, 0, aq.data(), aq.size());
    std::vector<uint16_t> asc((size_t)slices * (s.cols / 32u));
    for (auto& v : asc) v = float_to_half(5e-3f + (h.rnd() % 1000u) * 1e-6f);
    h.wr(h.asc, 0, asc.data(), asc.size() * 2);
    std::vector<int32_t> asum((size_t)slices * (s.cols / 16u) + 4u);
    for (uint32_t sl = 0; sl < slices; sl++) {
        for (uint32_t g = 0; g < s.cols / 16u; g++) {
            int32_t sum = 0;
            for (uint32_t i = 0; i < 16u; i++) sum += aq[(size_t)sl * s.cols + g * 16u + i];
            asum[(size_t)sl * (s.cols / 16u) + g] = sum;
        }
    }
    h.wr(h.asum, 0, asum.data(), asum.size() * 4);
    // Routing map (dyn): 1 token, nslot entries, weights 1.0.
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
    pc.u[0] = 0u;              // wq_off
    pc.u[1] = 0u;              // ws_off (f16) / unused
    pc.u[2] = s.cols;
    pc.u[3] = out_off;
    pc.u[4] = s.rows;
    pc.u[5] = flags;
    pc.u[6] = nslot;
    pc.u[7] = stride_uvec;
    return pc;
}

static uint32_t stride_of(const Shape& s) {
    const uint32_t nblk = s.cols / 256u;
    return s.rows * nblk * sb_uvec(s.q4k);
}

static double weight_bytes(const Shape& s, uint32_t experts) {
    const uint32_t nblk = s.cols / 256u;
    return (double)experts * s.rows * nblk * sb_bytes(s.q4k);
}

// gemv_<fmt>_moe_b at this shape with 16 experts. Returns measured GB/s.
static double bench_old(H& h, const Shape& s, uint32_t out_off, uint32_t flags,
                        uint32_t nslot, const char* pipe_name) {
    fill_session(h, s, nslot, (flags & 2u) != 0u);
    VkPipeline p = h.pipe(pipe_name);
    PC pc = make_pc(s, out_off, flags, nslot, stride_of(s));
    const uint32_t gy = (s.rows + 3u) / 4u;
    double ns = h.bench(p, 1u, gy, 1u, pc, h.iters);
    return weight_bytes(s, 16u) / ns;  // bytes / ns == GB/s
}

// gemv_<fmt>_moe_b2 (when the optional pipeline is embedded) at this shape.
static void bench_v2(H& h, const Shape& s, uint32_t out_off, uint32_t flags,
                     uint32_t nslot, const char* pipe_name, const char* tag) {
    VkPipeline p = h.vk.make_pipeline_optional(pipe_name, (uint32_t)sizeof(PC));
    if (p == VK_NULL_HANDLE) return;
    fill_session(h, s, nslot, (flags & 2u) != 0u);
    PC pc = make_pc(s, out_off, flags, nslot, stride_of(s));
    double ns = h.bench(p, 1u, (s.rows + 3u) / 4u, 1u, pc, h.iters);
    printf("{\"m\":\"moe_gemv_gbs.%s_v2\",\"gbs\":%.2f}\n", tag, weight_bytes(s, 16u) / ns);
}

static bool micro_gate(H& h) {
    Shape s{512u, 2048u, true};
    double gbs = bench_old(h, s, A_ML, 4u, 16u, "gemv_q4k_moe_b");
    h.report("moe_gemv_micro_gate_q4k", true, weight_bytes(s, 16u) / (gbs > 0 ? gbs : 1),
             weight_bytes(s, 16u));
    printf("{\"m\":\"moe_gemv_gbs.gate_q4k\",\"gbs\":%.2f}\n", gbs);
    bench_v2(h, s, A_ML, 4u, 16u, "gemv_q4k_moe_b2", "gate_q4k");
    return true;
}

static bool micro_up(H& h) {
    Shape s{512u, 2048u, false};
    double gbs = bench_old(h, s, A_ML, 4u, 16u, "gemv_q6k_moe_b");
    h.report("moe_gemv_micro_up_q6k", true, weight_bytes(s, 16u) / (gbs > 0 ? gbs : 1),
             weight_bytes(s, 16u));
    printf("{\"m\":\"moe_gemv_gbs.up_q6k\",\"gbs\":%.2f}\n", gbs);
    return true;
}

static bool micro_down(H& h) {
    Shape s{2048u, 512u, false};
    double gbs = bench_old(h, s, A_OUT, 11u, 16u, "gemv_q6k_moe_b");
    h.report("moe_gemv_micro_down_q6k", true, weight_bytes(s, 16u) / (gbs > 0 ? gbs : 1),
             weight_bytes(s, 16u));
    printf("{\"m\":\"moe_gemv_gbs.down_q6k\",\"gbs\":%.2f}\n", gbs);
    bench_v2(h, s, A_OUT, 11u, 16u, "gemv_q6k_moe_b2", "down_q6k");
    return true;
}

// ---- old vs new exact comparison --------------------------------------------
static void zero_region(H& h, uint32_t off, size_t n) {
    std::vector<float> z(n, 0.0f);
    h.wr(h.act, (size_t)off * 4, z.data(), n * 4);
}

// Runs the old and the v2 pipeline on identical input and memcmp's the output.
// Both map one row per warp, so the grid is the same as the old kernel.
static bool exact_one(H& h, const Shape& s, uint32_t flags, uint32_t nslot,
                      uint32_t out_off_old, uint32_t out_off_new,
                      const char* old_name, const char* new_name, bool* present) {
    VkPipeline pnew = h.vk.make_pipeline_optional(new_name, (uint32_t)sizeof(PC));
    *present = pnew != VK_NULL_HANDLE;
    if (!*present) {
        printf("{\"m\":\"moe_gemv_v2.MISSING\",\"kernel\":\"%s\"}\n", new_name);
        return false;  // the v2 kernel must exist once this case ships
    }
    VkPipeline pold = h.pipe(old_name);
    fill_session(h, s, nslot, (flags & 2u) != 0u);
    const uint32_t outn = (flags & 4u) != 0u ? nslot * s.rows : s.rows;
    zero_region(h, out_off_old, outn);
    zero_region(h, out_off_new, outn);
    const uint32_t stride = stride_of(s);
    PC po = make_pc(s, out_off_old, flags, nslot, stride);
    PC pn = make_pc(s, out_off_new, flags, nslot, stride);
    h.dispatch(pold, 1u, (s.rows + 3u) / 4u, 1u, po);
    h.dispatch(pnew, 1u, (s.rows + 3u) / 4u, 1u, pn);
    std::vector<float> a = h.get_act(out_off_old, outn);
    std::vector<float> b = h.get_act(out_off_new, outn);
    return h.cmp_exact("moe_gemv_v2_exact", b.data(), a.data(), outn * sizeof(float));
}

static bool c_exact(H& h) {
    bool present = false, ok = true;
    // gate shape (Q4_K, per-slot output) rows NOT a multiple of 4, even and odd
    // nslot (the fused expert pair must handle the tail).
    ok &= exact_one(h, Shape{515u, 2048u, true}, 4u, 16u, A_ML, A_TMP,
                    "gemv_q4k_moe_b", "gemv_q4k_moe_b2", &present);
    ok &= exact_one(h, Shape{515u, 2048u, true}, 4u, 15u, A_ML, A_TMP,
                    "gemv_q4k_moe_b", "gemv_q4k_moe_b2", &present);
    // down shape (Q6_K, cols=512, per-slot activation + accumulate + rw), odd
    // rows and odd nslot.
    ok &= exact_one(h, Shape{2051u, 512u, false}, 11u, 16u, A_OUT, A_DNOUT,
                    "gemv_q6k_moe_b", "gemv_q6k_moe_b2", &present);
    ok &= exact_one(h, Shape{2051u, 512u, false}, 11u, 15u, A_OUT, A_DNOUT,
                    "gemv_q6k_moe_b", "gemv_q6k_moe_b2", &present);
    h.report("moe_gemv_v2_exact", ok, 1.0, 0.0);
    return ok;
}

}  // namespace

VK_REGISTER_CASE("moe_gemv_micro_gate_q4k", micro_gate);
VK_REGISTER_CASE("moe_gemv_micro_up_q6k", micro_up);
VK_REGISTER_CASE("moe_gemv_micro_down_q6k", micro_down);
VK_REGISTER_CASE("moe_gemv_v2_exact", c_exact);

}  // namespace aul
