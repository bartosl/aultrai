// Wave 2b step 1: moe_gemm_q4k_ema (expert-major Q4_K gate/up tile) vs the
// current grouped-exact moe_gemm_q4k_mg16 kernel on the production shapes.
//
// The two arms decode the same Q4_K superblock and the same Q8 activation but
// split differently: mg16 is an exact integer dot over 64 lanes then f32
// combine; ema dequantizes the weight/activation tiles to f16 in LDS and runs
// 16x16x16 fp16 cooperative-matrix MMAs into f32. Exactness is not a gate
// (avoids the intermittent f16-noise merge gate), but the deviation must stay
// at the f16-rounding level - an O(1) max abs/rel is a wrong-row or wrong-K bug.
//
// Shapes: gate/up rows=n_ff_exp(512) x cols=n_embd(2048); batch 64 (nslot 16)
// and 512 (nslot 8, the harness dyn is 16K u32); 16 and 160 experts. The
// boundary case uses 160 experts so per-expert entry counts are not a multiple
// of ENT=32 (and several experts stay empty).
#include "vk_harness.h"

namespace aul {
namespace {

struct TileChain {
    std::vector<uint32_t> d;
    uint32_t mb = 0, co = 13568, nco = 0, listb = 0, n_exp = 0;
};

// route_b -> sort_b exactly as the prefill graph builds it.
TileChain tile_chain(H& h, int E, int K, int M) {
    TileChain c;
    const int nent = M * K;
    c.mb = 16u + 2u * (uint32_t)nent;
    std::vector<float> lo((size_t)M * E, -50.0f);
    for (int t = 0; t < M; t++)
        for (int j = 0; j < K; j++) {
            int e = (int)(((uint64_t)t * K + j) % (uint32_t)E);
            lo[(size_t)t * E + e] = 5.0f + 0.11f * (float)j + 0.0013f * (float)t;
        }
    h.set_act(A_LOGITS, lo.data(), lo.size());
    c.d.assign(16384, 0);
    c.d[4] = (uint32_t)M;
    c.d[5] = c.co;
    h.wr(h.dyn, 0, c.d.data(), c.d.size() * 4);
    PC pr{};
    pr.u[0] = A_LOGITS; pr.u[1] = E; pr.u[2] = K; pr.u[3] = E;
    h.dispatch(h.pipe("moe_route_b"), 1, M, 1, pr);
    PC ps{};
    ps.u[0] = c.mb; ps.u[1] = E; ps.u[2] = K; ps.u[3] = M;
    h.dispatch(h.pipe("moe_sort_b"), 1, 1, 1, ps);
    h.rd(h.dyn, 0, c.d.data(), c.d.size() * 4);
    c.n_exp = c.d[c.mb];
    c.nco = c.d[c.co];
    c.listb = c.mb + 2u + 2u * c.n_exp;
    return c;
}

// Q4_K expert blob laid out e*rows*nblk*144 (the stride the graph uses).
uint32_t put_q4k_experts(H& h, int rows, int cols, int experts) {
    std::vector<float> refw;
    h.put_q4k(rows * experts, cols, refw);
    return (uint32_t)((size_t)rows * (cols / 256) * 9);
}

bool tile_case(H& h, int rows, int cols, int M, int K, int E, const char* tag) {
    const uint32_t stride = put_q4k_experts(h, rows, cols, E);

    std::vector<float> x((size_t)M * cols);
    for (auto& v : x) v = h.rndf();
    std::vector<double> xq;
    h.feed_act_q8(x, xq);
    TileChain c = tile_chain(h, E, K, M);
    bool ok = c.nco > 0 && c.n_exp == (uint32_t)E && c.nco <= (uint32_t)E;

    const uint32_t ref_out = A_DNOUT;
    const uint32_t got_out = A_TMP;
    const uint32_t n_entries = (uint32_t)M * (uint32_t)K;

    // reference: grouped-exact mg16 (64-lane integer dot, f32 combine)
    PC pm{};
    pm.u[0] = 0; pm.u[1] = 0; pm.u[2] = c.mb; pm.u[3] = (uint32_t)cols;
    pm.u[4] = ref_out; pm.u[5] = (uint32_t)rows; pm.u[6] = 4u;
    pm.u[7] = (uint32_t)K; pm.u[8] = stride;
    h.dispatch(h.pipe("moe_gemm_q4k_mg16"), c.nco,
               ((uint32_t)rows + 15u) / 16u, 1, pm);

    // new: expert-major tile (8-field cmz PC contract)
    PC pe{};
    pe.u[0] = 0; pe.u[1] = c.mb; pe.u[2] = (uint32_t)cols;
    pe.u[3] = got_out; pe.u[4] = (uint32_t)rows; pe.u[5] = 4u;
    pe.u[6] = (uint32_t)K; pe.u[7] = stride;
    h.dispatch(h.pipe("moe_gemm_q4k_ema"), (uint32_t)E,
               ((uint32_t)rows + 63u) / 64u, 1, pe);

    std::vector<float> ref((size_t)n_entries * rows), got((size_t)n_entries * rows);
    h.rd(h.act, (size_t)ref_out * 4, ref.data(), ref.size() * 4);
    h.rd(h.act, (size_t)got_out * 4, got.data(), got.size() * 4);

    double maxabs = 0.0, maxrel = 0.0;
    for (size_t i = 0; i < ref.size(); i++) {
        double dif = fabs((double)got[i] - (double)ref[i]);
        if (dif > maxabs) maxabs = dif;
        // relative only where the reference is substantial; near-zero outputs
        // are covered by the absolute bound (a wrong row/K is O(1) on both).
        if (fabs((double)ref[i]) > 0.5) {
            double rel = dif / fabs((double)ref[i]);
            if (rel > maxrel) maxrel = rel;
        }
    }
    char name[80];
    snprintf(name, sizeof name, "moe_q4k_ema_%s_b%d_e%d", tag, M, E);
    printf("{\"m\":\"vk.%s.dev\",\"maxabs\":%.3g,\"maxrel\":%.3g,\"nent\":%u,"
           "\"nco\":%u}\n", name, maxabs, maxrel, n_entries, c.nco);
    fflush(stdout);
    ok = h.cmp_f(name, got.data(), ref.data(), ref.size(), 1e-2, 5e-2) && ok;
    double ns = h.bench(h.pipe("moe_gemm_q4k_ema"), (uint32_t)E,
                        ((uint32_t)rows + 63u) / 64u, 1, pe, 5);
    h.report(name, ok, ns, (double)E * stride * 16.0);
    return ok;
}

bool tile_boundary(H& h) {
    // 160 experts, 64 tokens x 8 slots = 512 entries: ~3.2 per expert, so most
    // counts are 1-5 (never a multiple of ENT=32) and some experts are empty.
    bool ok = tile_case(h, 512, 2048, 64, 8, 160, "boundary");
    // Even sparser: 32 tokens x 8 slots = 256 entries, 96 empty experts.
    ok = tile_case(h, 512, 2048, 32, 8, 160, "empty") && ok;
    return ok;
}

bool tile_all(H& h) {
    bool ok = true;
    // production shapes: gate/up K=2048, N=512.
    ok = tile_case(h, 512, 2048, 64, 16, 16, "gu") && ok;
    ok = tile_case(h, 512, 2048, 512, 8, 16, "gu") && ok;
    ok = tile_case(h, 512, 2048, 64, 16, 160, "gu") && ok;
    ok = tile_case(h, 512, 2048, 512, 8, 160, "gu") && ok;
    ok = tile_boundary(h) && ok;
    return ok;
}

}  // namespace
VK_REGISTER_CASE("moe_q4k_ema", tile_all);
}  // namespace aul
