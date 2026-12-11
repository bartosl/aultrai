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
    pr.u[6] = 0x3F800000u;  // routed scale = 1.0, so the rw fold is exercised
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

// ---------------------------------------------------------------------------
// Mixed-format DOWN: the same flat (expert,16-entry tile) worklist for the
// ffn_down matrices (K = n_ff_exp 512, N = n_embd 2048). Q6_K/Q5_K/Q8_0 each
// have a wide-row arm (moe_gemm_q*_m8wdf) over the sorted map, per-entry
// partials with the routing weight folded in. The reference is the O2g
// grouped-exact kernel the graph currently routes for these formats
// (moe_gemm_q*_mg16, bit-identical to gemv_*_moe_b). The flat arm keeps one
// lane per row and sums the whole K in f32; that is a reassociation of mg16's
// 64-lane split, so the check is a few ULP (not bytes).
struct DnFixture {
    std::vector<float> refw;
    uint32_t stride = 0;
};

DnFixture make_q8_fixture(H& h, int rows, int cols, int experts) {
    DnFixture f;
    for (int e = 0; e < experts; e++)
        h.put_q8(rows, cols, f.refw, (uint64_t)e * rows * cols,
                 (uint64_t)e * rows * (cols / 32) * 2);
    f.stride = (uint32_t)(rows * cols / 16);
    return f;
}

DnFixture make_q5k_fixture(H& h, int rows, int cols, int experts) {
    const int nblk = cols / 256;
    DnFixture f;
    std::vector<uint8_t> blob((size_t)experts * rows * nblk * 176);
    uint64_t rs = 0x1234567890ABCDEFull + (uint64_t)rows;
    for (int e = 0; e < experts; e++)
        for (int r = 0; r < rows; r++)
            for (int b = 0; b < nblk; b++) {
                uint8_t* p = blob.data() + ((size_t)e * rows + r) * nblk * 176 +
                             (size_t)b * 176;
                uint16_t d = float_to_half(0.011f), mn = float_to_half(0.0007f);
                memcpy(p, &d, 2);
                memcpy(p + 2, &mn, 2);
                for (int i = 4; i < 176; i++) p[i] = (uint8_t)(xorshift64(rs) >> 32);
            }
    h.wr(h.wq, 0, blob.data(), blob.size());
    f.stride = (uint32_t)(rows * nblk * 11);
    return f;
}

const char* dn_ref_spv(int fmt) {
    return fmt == 4 ? "moe_gemm_q6k_mg16"
           : fmt == 2 ? "moe_gemm_q5k_mg16"
                      : "moe_gemm_q8_mg16";
}
const char* dn_flat_spv(int fmt) {
    return fmt == 4 ? "moe_gemm_q6k_m8wdf"
           : fmt == 2 ? "moe_gemm_q5k_m8wdf"
                      : "moe_gemm_q8_m8wdf";
}

bool dn_case(H& h, int fmt, int E, int M, int K, uint32_t ws_off = 0, bool cpu_ref = true) {
    const int rows = 2048, cols = 512;
    const int nblk = cols / 256;
    uint32_t stride = 0;
    uint64_t sbytes = 0;   // weight-scale bytes (0 for Q5_K)
    std::vector<float> refw;
    if (fmt == 4) {
        MfFixture f = make_q6k_fixture(h, rows, cols, E);
        refw = std::move(f.refw);
        stride = f.stride;
        sbytes = (uint64_t)E * rows * nblk * 2;
        if (ws_off) {  // shift the whole scale array to exercise pc.ws_off
            std::vector<uint16_t> sc((size_t)E * rows * nblk);
            h.rd(h.ws, 0, sc.data(), sc.size() * 2);
            h.wr(h.ws, (size_t)ws_off * 2, sc.data(), sc.size() * 2);
        }
    } else if (fmt == 2) {
        DnFixture f = make_q5k_fixture(h, rows, cols, E);
        stride = f.stride;
    } else {
        DnFixture f = make_q8_fixture(h, rows, cols, E);
        refw = std::move(f.refw);
        stride = f.stride;
        sbytes = (uint64_t)E * rows * (cols / 32) * 2;
        if (ws_off) {
            std::vector<uint16_t> sc((size_t)E * rows * (cols / 32));
            h.rd(h.ws, 0, sc.data(), sc.size() * 2);
            h.wr(h.ws, (size_t)ws_off * 2, sc.data(), sc.size() * 2);
        }
    }

    const uint32_t n_entries = (uint32_t)M * (uint32_t)K;
    std::vector<float> x((size_t)n_entries * cols);
    for (auto& v : x) v = h.rndf();
    std::vector<double> xq;
    h.feed_act_q8(x, xq);
    MfChain c = mf_chain(h, E, K, M);
    bool ok = c.nco > 0 && c.n_exp == (uint32_t)E;

    const uint32_t ref_out = A_DNOUT;
    const uint32_t flat_out = A_X;   // the activations now live in aq/asc

    // reference: O2g grouped-exact down (per-entry partials + rw fold).
    PC po{};
    po.u[0] = 0; po.u[1] = ws_off; po.u[2] = c.mb; po.u[3] = (uint32_t)cols;
    po.u[4] = ref_out; po.u[5] = (uint32_t)rows; po.u[6] = 2u | 8u;
    po.u[7] = (uint32_t)K; po.u[8] = stride;
    h.dispatch(h.pipe(dn_ref_spv(fmt)), c.nco, ((uint32_t)rows + 15u) / 16u, 1, po);

    // new: flat wide-row down over the same sorted list.
    PC pn{};
    pn.u[0] = 0; pn.u[1] = ws_off; pn.u[2] = c.mb; pn.u[3] = (uint32_t)cols;
    pn.u[4] = flat_out; pn.u[5] = (uint32_t)rows; pn.u[6] = 2u | 8u;
    pn.u[7] = (uint32_t)K; pn.u[8] = stride;
    VkPipeline pnew = h.pipe(dn_flat_spv(fmt));
    const uint32_t gx = c.d[c.co + 512u];
    const uint32_t gy = ((uint32_t)rows + 255u) / 256u;
    h.dispatch(pnew, gx, gy, 1, pn);

    std::vector<float> a((size_t)n_entries * rows), b((size_t)n_entries * rows);
    h.rd(h.act, (size_t)ref_out * 4, a.data(), a.size() * 4);
    h.rd(h.act, (size_t)flat_out * 4, b.data(), b.size() * 4);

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
    snprintf(name, sizeof name, "moe_mixed_flat_%s_dn_b%d_e%d",
             fmt == 4 ? "q6k" : (fmt == 2 ? "q5k" : "q8"), M, E);
    printf("{\"m\":\"vk.%s.dev\",\"maxabs\":%.3g,\"maxrel\":%.3g}\n", name, maxabs, maxrel);
    fflush(stdout);
    // Reassociation only (one lane per row vs mg16's 64-lane split): a few ULP.
    ok = h.cmp_f(name, b.data(), a.data(), b.size(), 2e-3, 1e-2) && ok;

    // Double-precision dequant reference for Q6_K/Q8_0 (no put_q5k helper).
    // Down flags bit1 = per-entry activation slice, so entry j reads xq[j] and
    // expert dyn[16+2j]; flags bit3 folds the routing weight in.
    if (cpu_ref && (fmt == 4 || fmt == 0)) {
        std::vector<uint32_t> ent = {1u, 7u, n_entries / 2u, n_entries - 1u};
        for (uint32_t j : ent) {
            if (j >= n_entries) continue;
            uint32_t e = c.d[16u + 2u * j];
            double rwf = (double)uintBitsToFloat(c.d[17u + 2u * j]);
            for (int row : {0, 7, rows - 1}) {
                double ref = 0.0;
                const double* xa = xq.data() + (size_t)j * cols;
                const float* wr = refw.data() + ((size_t)e * rows + row) * cols;
                for (int k = 0; k < cols; k++) ref += (double)wr[k] * xa[k];
                ref *= rwf;
                double got = b[(size_t)j * rows + row];
                if (fabs(got - ref) > 3e-3 + 5e-3 * fabs(ref)) {
                    printf("{\"m\":\"vk.%s.MISMATCH\",\"entry\":%u,\"row\":%d,"
                           "\"got\":%.6g,\"ref\":%.6g}\n", name, j, row, got, ref);
                    ok = false;
                }
            }
        }
    }

    double ns = h.bench(pnew, gx, gy, 1, pn, 5);
    h.report(name, ok, ns, (double)E * stride * 16u + (double)sbytes);
    return ok;
}

bool dn_all(H& h) {
    bool ok = true;
    for (int fmt : {4, 2, 0}) {
        ok = dn_case(h, fmt, 16, 64, 16) && ok;    // batch 64 (nslot 16)
        ok = dn_case(h, fmt, 16, 512, 8) && ok;    // batch 512 (nslot 8)
    }
    ok = dn_case(h, 4, 16, 512, 8, 1234) && ok;    // nonzero scale offset
    return ok;
}

}  // namespace
VK_REGISTER_CASE("moe_mixed_flat_q6k", mf_all);
VK_REGISTER_CASE("moe_mixed_flat_down", dn_all);
}  // namespace aul
