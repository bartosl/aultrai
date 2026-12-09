// Wide-row flat (expert,16-entry tile) MoE ffn_down arms:
// moe_gemm_{q6k,q5k,q8,q4k}_m8wdf. Production down shape N=2048 rows (n_embd),
// K=512 cols (n_ff_exp), one 512-value pass.
//
// Checks, per quant arm:
//  * the flat arm vs the grouped-exact mg16 arm it must match (reassociation
//    only: one lane per row vs mg16's 64-lane split, so a few ULP);
//  * a double-precision dequant dot from the SAME wq/ws blob at M=1 and M=512
//    (CPU refw from the harness dequant), flags bit1 per-entry activation slice
//    + bit3 routing-weight fold like the production down dispatch.
// Prints ns, GFLOP/s and GB/s per shape, including the M=1 (16 entries, one
// live slot each) shape that the wide-row hoist targets.
#include "vk_harness.h"

namespace aul {
namespace {

struct DnChain {
    std::vector<uint32_t> d;
    uint32_t mb = 0, co = 13568, ndesc = 0, listb = 0, n_exp = 0;
};

DnChain dn_chain(H& h, int E, int K, int M) {
    DnChain c;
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
    pr.u[6] = 0x3F800000u;  // routed scale = 1.0, rw fold exercised
    h.dispatch(h.pipe("moe_route_b"), 1, M, 1, pr);
    PC ps{};
    ps.u[0] = c.mb; ps.u[1] = E; ps.u[2] = K; ps.u[3] = M;
    h.dispatch(h.pipe("moe_sort_b"), 1, 1, 1, ps);
    h.rd(h.dyn, 0, c.d.data(), c.d.size() * 4);
    c.n_exp = c.d[c.mb];
    c.ndesc = c.d[c.co + 512u];
    c.listb = c.mb + 2u + 2u * c.n_exp;
    return c;
}

// Dequantized weights (E * rows * cols, row-major per expert) from the same
// blob the kernel reads; stride = uvec4 per expert, sstride = f16 scales.
struct DnFx {
    std::vector<float> refw;
    uint32_t stride = 0;
    uint32_t sstride = 0;   // f16 scales per expert (0 if inline)
};

DnFx fx_q6k(H& h, int rows, int cols, int E, bool ref) {
    DnFx f;
    const int nblk = cols / 256;
    const uint64_t ebytes = (uint64_t)rows * nblk * 208;
    if (ref) {
        for (int e = 0; e < E; e++)
            h.put_q6k(rows, cols, f.refw, (uint64_t)e * ebytes,
                      (uint64_t)e * rows * nblk * 2);
    } else {  // random blob, no dequant reference (model-shaped expert count)
        std::vector<uint8_t> blob((size_t)E * ebytes);
        std::vector<uint16_t> sc((size_t)E * rows * nblk);
        for (size_t i = 0; i < blob.size(); i++) blob[i] = (uint8_t)h.rnd();
        for (auto& v : sc) v = float_to_half(0.002f + (float)(h.rnd() % 1000u) * 1e-5f);
        h.wr(h.wq, 0, blob.data(), blob.size());
        h.wr(h.ws, 0, sc.data(), sc.size() * 2);
    }
    f.stride = (uint32_t)(ebytes / 16u);
    f.sstride = (uint32_t)(rows * nblk);
    return f;
}

DnFx fx_q5k(H& h, int rows, int cols, int E, bool ref) {
    DnFx f;
    const int nblk = cols / 256;
    const uint64_t ebytes = (uint64_t)rows * nblk * 176;
    std::vector<uint8_t> blob((size_t)E * ebytes);
    uint64_t rs = 0x1234567890ABCDEFull + (uint64_t)rows;
    for (int e = 0; e < E; e++)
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
    if (ref) {
        f.refw.resize((size_t)E * rows * cols);
        for (int e = 0; e < E; e++)
            for (int r = 0; r < rows; r++)
                for (int b = 0; b < nblk; b++)
                    dequant_blocks(13,
                        blob.data() + ((size_t)e * rows + r) * nblk * 176 +
                            (size_t)b * 176,
                        256, f.refw.data() + ((size_t)e * rows + r) * cols +
                                 (size_t)b * 256);
    }
    f.stride = (uint32_t)(ebytes / 16u);
    return f;
}

DnFx fx_q8(H& h, int rows, int cols, int E) {
    DnFx f;
    for (int e = 0; e < E; e++)
        h.put_q8(rows, cols, f.refw, (uint64_t)e * rows * cols,
                 (uint64_t)e * rows * (cols / 32) * 2);
    f.stride = (uint32_t)(rows * cols / 16);
    f.sstride = (uint32_t)(rows * (cols / 32));
    return f;
}

DnFx fx_q4k(H& h, int rows, int cols, int E) {
    DnFx f;
    for (int e = 0; e < E; e++)
        h.put_q4k(rows, cols, f.refw, (uint64_t)e * rows * (cols / 256) * 144);
    f.stride = (uint32_t)(rows * (cols / 256) * 9);
    return f;
}

const char* wdf_spv(int fmt) {
    return fmt == 4 ? "moe_gemm_q6k_m8wdf"
           : fmt == 2 ? "moe_gemm_q5k_m8wdf"
           : fmt == 0 ? "moe_gemm_q8_m8wdf"
                      : "moe_gemm_q4k_m8wdf";
}
const char* mg16_spv(int fmt) {
    return fmt == 4 ? "moe_gemm_q6k_mg16"
           : fmt == 2 ? "moe_gemm_q5k_mg16"
           : fmt == 0 ? "moe_gemm_q8_mg16"
                      : "moe_gemm_q4k_mg16";
}
const char* fmt_name(int fmt) {
    return fmt == 4 ? "q6k" : fmt == 2 ? "q5k" : fmt == 0 ? "q8" : "q4k";
}

// cpu_ref: build the double-precision dequant reference (E must stay small).
bool dn_wdf(H& h, int fmt, int E, int M, int K, bool cpu_ref) {
    const int rows = 2048, cols = 512;
    DnFx f = fmt == 4 ? fx_q6k(h, rows, cols, E, cpu_ref)
            : fmt == 2 ? fx_q5k(h, rows, cols, E, cpu_ref)
            : fmt == 0 ? fx_q8(h, rows, cols, E)
                       : fx_q4k(h, rows, cols, E);

    const uint32_t n_entries = (uint32_t)M * (uint32_t)K;
    std::vector<float> x((size_t)n_entries * cols);
    for (auto& v : x) v = h.rndf();
    std::vector<double> xq;
    h.feed_act_q8(x, xq);
    DnChain c = dn_chain(h, E, K, M);
    bool ok = c.ndesc > 0;

    const uint32_t ref_out = A_DNOUT, flat_out = A_X;

    PC po{};
    po.u[0] = 0; po.u[1] = 0; po.u[2] = c.mb; po.u[3] = (uint32_t)cols;
    po.u[4] = ref_out; po.u[5] = (uint32_t)rows; po.u[6] = 2u | 8u;
    po.u[7] = (uint32_t)K; po.u[8] = f.stride;
    h.dispatch(h.pipe(mg16_spv(fmt)), c.ndesc, ((uint32_t)rows + 15u) / 16u, 1, po);

    PC pn{};
    if (fmt == 3) {  // q4k m8wdf has no ws_off slot: 8-field PC
        pn.u[0] = 0; pn.u[1] = c.mb; pn.u[2] = (uint32_t)cols;
        pn.u[3] = flat_out; pn.u[4] = (uint32_t)rows; pn.u[5] = 2u | 8u;
        pn.u[6] = (uint32_t)K; pn.u[7] = f.stride;
    } else {
        pn.u[0] = 0; pn.u[1] = 0; pn.u[2] = c.mb; pn.u[3] = (uint32_t)cols;
        pn.u[4] = flat_out; pn.u[5] = (uint32_t)rows; pn.u[6] = 2u | 8u;
        pn.u[7] = (uint32_t)K; pn.u[8] = f.stride;
    }
    VkPipeline pnew = h.pipe(wdf_spv(fmt));
    const uint32_t gx = c.ndesc, gy = ((uint32_t)rows + 255u) / 256u;
    h.dispatch(pnew, gx, gy, 1, pn);

    std::vector<float> a((size_t)n_entries * rows), b((size_t)n_entries * rows);
    h.rd(h.act, (size_t)ref_out * 4, a.data(), a.size() * 4);
    h.rd(h.act, (size_t)flat_out * 4, b.data(), b.size() * 4);

    char name[80];
    snprintf(name, sizeof name, "moe_down_wdf_%s_b%d_e%d", fmt_name(fmt), M, E);
    double maxabs = 0.0, maxrel = 0.0;
    for (size_t i = 0; i < a.size(); i++) {
        double dif = fabs((double)b[i] - (double)a[i]);
        if (dif > maxabs) maxabs = dif;
        if (fabs((double)a[i]) > 1e-3) {
            double rel = dif / fabs((double)a[i]);
            if (rel > maxrel) maxrel = rel;
        }
    }
    printf("{\"m\":\"vk.%s.dev\",\"maxabs\":%.3g,\"maxrel\":%.3g}\n", name, maxabs,
           maxrel);
    fflush(stdout);
    // One lane per row vs mg16's 64-lane split: reassociation, a few ULP.
    ok = h.cmp_f(name, b.data(), a.data(), b.size(), 2e-3, 1e-2) && ok;

    // Double-precision dequant dot from the same blob. Down flags bit1 =
    // per-entry activation slice (xq[j]) and bit3 folds the routing weight.
    if (cpu_ref && !f.refw.empty()) {
        for (uint32_t j : {(uint32_t)1, (uint32_t)7, n_entries / 2u, n_entries - 1u}) {
            if (j >= n_entries) continue;
            uint32_t e = c.d[16u + 2u * j];
            double rwf = (double)uintBitsToFloat(c.d[17u + 2u * j]);
            for (int row : {0, 7, rows - 1}) {
                double ref = 0.0;
                const double* xa = xq.data() + (size_t)j * cols;
                const float* wr = f.refw.data() + ((size_t)e * rows + row) * cols;
                for (int k = 0; k < cols; k++) ref += (double)wr[k] * xa[k];
                ref *= rwf;
                double got = b[(size_t)j * rows + row];
                if (fabs(got - ref) > 3e-3 + 5e-3 * fabs(ref)) {
                    printf("{\"m\":\"vk.%s.MISMATCH\",\"entry\":%u,\"row\":%d,"
                           "\"got\":%.6g,\"ref\":%.6g}\n",
                           name, j, row, got, ref);
                    ok = false;
                }
            }
        }
    }

    const double wbytes = (double)c.ndesc * ((double)f.stride * 16u +
                                             (double)f.sstride * 2u);
    const double ns = h.bench(pnew, gx, gy, 1, pn, 5);
    const double gflops = ns > 0 ? 2.0 * (double)c.ndesc * rows * cols / ns : 0.0;
    printf("{\"m\":\"vk.%s.dev2\",\"ns\":%.1f,\"gflops\":%.2f,\"gbs\":%.3f}\n", name, ns,
           gflops, ns > 0 ? wbytes / ns : 0.0);
    fflush(stdout);
    h.report(name, ok, ns, wbytes);
    return ok;
}

bool dn_wdf_all(H& h) {
    bool ok = true;
    // T.1 anomaly shape: 16 entries, one live slot each (M=1, K=16, E=16).
    for (int fmt : {4, 2, 0, 3}) ok = dn_wdf(h, fmt, 16, 1, 16, true) && ok;
    // Batch shapes with the CPU reference.
    for (int fmt : {4, 2, 0, 3}) ok = dn_wdf(h, fmt, 16, 64, 16, true) && ok;
    for (int fmt : {4, 2, 0, 3}) ok = dn_wdf(h, fmt, 16, 512, 8, true) && ok;
    // Model-shaped expert count (mixed down formats actually in the model).
    ok = dn_wdf(h, 4, 160, 1, 8, false) && ok;
    ok = dn_wdf(h, 2, 160, 1, 8, false) && ok;
    ok = dn_wdf(h, 4, 160, 512, 8, false) && ok;
    ok = dn_wdf(h, 2, 160, 512, 8, false) && ok;
    return ok;
}

}  // namespace
VK_REGISTER_CASE("moe_down_wdf", dn_wdf_all);
}  // namespace aul
