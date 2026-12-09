// Mixed-format MoE gate/up: moe_gemm_q6k_m8wf is the Q6_K arm of the flat
// (expert,16-entry tile) worklist used for MiniCPM5's L1-L6 up tensor (Q6_K)
// and L27's gate tensor (Q6_K). The gate keeps the Q4_K flat arm, so the two
// matrices are two flat passes over the same sorted map.
//
// Gate/up shapes: rows = n_ff_exp(512), cols = n_embd(2048). Batch 64 (nslot
// 16) and 512 (nslot 8), 16 and 160 experts, nonzero ws offsets.
//
// Checks:
//  * new kernel vs the per-token gemv_q6k_moe_b it replaces (ULP only; the
//    reduction order differs) - the host tolerance is a few ULP;
//  * new kernel vs a double-precision dequant dot (put_q6k + feed_act_q8).
#include "vk_harness.h"

namespace aul {
namespace {

struct MfChain {
    std::vector<uint32_t> d;
    uint32_t mb = 0, co = 13568, nco = 0, listb = 0, n_exp = 0;
};

MfChain mf_chain(H& h, int E, int K, int M) {
    MfChain c;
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

// Q6_K gate/up fixture built through the production CPU repack (put_q6k), so
// refw is the dequantized weight the double reference uses. Each expert is a
// contiguous rows*nblk*208-byte block + rows*nblk f16 scales.
struct MfFixture {
    std::vector<float> refw;   // E * rows * cols, row-major per expert
    uint32_t stride = 0;       // uvec4 per expert
    uint32_t sstride = 0;      // f16 scales per expert
};

MfFixture make_q6k_fixture(H& h, int rows, int cols, int experts) {
    MfFixture f;
    const int nblk = cols / 256;
    const uint64_t ebytes = (uint64_t)rows * nblk * 208;
    for (int e = 0; e < experts; e++)
        h.put_q6k(rows, cols, f.refw, (uint64_t)e * ebytes,
                  (uint64_t)e * rows * nblk * 2);
    f.stride = (uint32_t)(ebytes / 16u);
    f.sstride = (uint32_t)(rows * nblk);
    return f;
}

// Same layout, random bytes/scales, no dequant reference: for the 160-expert
// model-shaped batch where a 670 MB refw would be wasteful (that case is
// checked against the CPU-validated gemv arm only).
MfFixture make_random_q6k_fixture(H& h, int rows, int cols, int experts) {
    MfFixture f;
    const int nblk = cols / 256;
    const uint64_t ebytes = (uint64_t)rows * nblk * 208;
    std::vector<uint8_t> blob((size_t)experts * ebytes);
    std::vector<uint16_t> sc((size_t)experts * rows * nblk);
    for (size_t i = 0; i < blob.size(); i++) blob[i] = (uint8_t)h.rnd();
    for (auto& v : sc) v = float_to_half(0.002f + (float)(h.rnd() % 1000u) * 1e-5f);
    h.wr(h.wq, 0, blob.data(), blob.size());
    h.wr(h.ws, 0, sc.data(), sc.size() * 2);
    f.stride = (uint32_t)(ebytes / 16u);
    f.sstride = (uint32_t)(rows * nblk);
    return f;
}

bool mf_case(H& h, int E, int M, int K, uint32_t ws_off = 0, bool cpu_ref = true) {
    const int rows = 512, cols = 2048;
    const int nblk = cols / 256;
    MfFixture f = cpu_ref ? make_q6k_fixture(h, rows, cols, E)
                          : make_random_q6k_fixture(h, rows, cols, E);
    if (ws_off) {  // shift the whole scale array to exercise pc.ws_off
        std::vector<uint16_t> sc((size_t)E * f.sstride);
        h.rd(h.ws, 0, sc.data(), sc.size() * 2);
        h.wr(h.ws, (size_t)ws_off * 2, sc.data(), sc.size() * 2);
    }
    const uint32_t ws = ws_off;

    std::vector<float> x((size_t)M * cols);
    for (auto& v : x) v = h.rndf();
    std::vector<double> xq;
    h.feed_act_q8(x, xq);
    MfChain c = mf_chain(h, E, K, M);
    bool ok = c.nco > 0 && c.n_exp == (uint32_t)E;

    const uint32_t old_out = A_DNOUT;
    const uint32_t new_out = A_TMP;
    const uint32_t n_entries = (uint32_t)M * (uint32_t)K;

    // current path for the Q6_K up matrix: per-token batched GEMV.
    PC po{};
    po.u[0] = 0; po.u[1] = ws; po.u[2] = (uint32_t)cols; po.u[3] = old_out;
    po.u[4] = (uint32_t)rows; po.u[5] = 4u; po.u[6] = (uint32_t)K;
    po.u[7] = f.stride;
    h.dispatch(h.pipe("gemv_q6k_moe_b"), (uint32_t)M, ((uint32_t)rows + 3u) / 4u, 1, po);

    // flat Q6_K arm: same PC order as moe_gemm_{q4k_m8wf,mg16}.
    PC pn{};
    pn.u[0] = 0; pn.u[1] = ws; pn.u[2] = c.mb; pn.u[3] = (uint32_t)cols;
    pn.u[4] = new_out; pn.u[5] = (uint32_t)rows; pn.u[6] = 4u;
    pn.u[7] = (uint32_t)K; pn.u[8] = f.stride;
    VkPipeline pnew = h.pipe("moe_gemm_q6k_m8wf");
    const uint32_t gx = c.d[c.co + 512u];
    const uint32_t gy = ((uint32_t)rows + 255u) / 256u;
    h.dispatch(pnew, gx, gy, 1, pn);

    std::vector<float> a((size_t)n_entries * rows), b((size_t)n_entries * rows);
    h.rd(h.act, (size_t)old_out * 4, a.data(), a.size() * 4);
    h.rd(h.act, (size_t)new_out * 4, b.data(), b.size() * 4);

    double maxabs = 0.0, maxrel = 0.0;
    for (size_t i = 0; i < a.size(); i++) {
        double dif = fabs((double)b[i] - (double)a[i]);
        if (dif > maxabs) maxabs = dif;
        if (fabs((double)a[i]) > 1e-3) {
            double rel = dif / fabs((double)a[i]);
            if (rel > maxrel) maxrel = rel;
        }
    }
    char name[64];
    snprintf(name, sizeof name, "moe_mixed_flat_q6k_gu_b%d_e%d", M, E);
    printf("{\"m\":\"vk.%s.dev\",\"maxabs\":%.3g,\"maxrel\":%.3g}\n", name, maxabs, maxrel);
    fflush(stdout);
    // Reassociation only (the flat arm sums the whole K in one lane): a few
    // ULP. A wrong group/scale decode is O(1) here, far above this band.
    ok = h.cmp_f(name, b.data(), a.data(), b.size(), 2e-3, 1e-2) && ok;

    // Double-precision dequant reference for a couple of entries/rows.
    std::vector<uint32_t> ent = {1u, 7u, n_entries / 2u, n_entries - 1u};
    for (uint32_t j : ent) {
        if (!cpu_ref || j >= n_entries) continue;
        uint32_t e = c.d[16u + 2u * j];
        uint32_t aqo = j / (uint32_t)K;
        for (int row : {0, 7, rows - 1}) {
            double ref = 0.0;
            const double* xa = xq.data() + (size_t)aqo * cols;
            const float* wr = f.refw.data() + ((size_t)e * rows + row) * cols;
            for (int k = 0; k < cols; k++) ref += (double)wr[k] * xa[k];
            double got = b[(size_t)j * rows + row];
            if (fabs(got - ref) > 3e-3 + 5e-3 * fabs(ref)) {
                printf("{\"m\":\"vk.%s.MISMATCH\",\"entry\":%u,\"row\":%d,\"got\":%.6g,"
                       "\"ref\":%.6g}\n", name, j, row, got, ref);
                ok = false;
            }
        }
    }

    double ns = h.bench(pnew, gx, gy, 1, pn, 5);
    h.report(name, ok, ns, (double)E * f.stride * 16u + (double)E * f.sstride * 2u);
    return ok;
}

bool mf_all(H& h) {
    bool ok = true;
    ok = mf_case(h, 16, 64, 16) && ok;
    ok = mf_case(h, 16, 512, 8, 1234) && ok;   // nonzero scale offset
    ok = mf_case(h, 160, 512, 8, 0, false) && ok;  // model-shaped expert count
    return ok;
}

}  // namespace
VK_REGISTER_CASE("moe_mixed_flat_q6k", mf_all);
}  // namespace aul
