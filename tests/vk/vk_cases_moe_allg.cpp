// AULTRAI_MOE_ALLG: the all-Q4_K expert layers (MiniCPM5) move from the fast
// m8w1/m8wd scheduling arm to the O2g grouped-exact moe_gemm_q4k_mg16 kernel.
//
// The two arms do the same Q4_K quantization math (same d/dmin, same integer
// dot, same weight/activation decode) but split K differently: m8w1/m8wd keep
// one lane per row and accumulate the whole K in f32, mg16 splits K over 64
// lanes and subgroupAdds. That is a reassociation, not a semantic change, so
// the per-entry partials must agree to a few ULP - NOT byte-identically.
//
// This case reports the max abs and max rel deviation of mg16 against the
// production m8w arm for the shapes the graph routes:
//   gate/up  rows=n_ff_exp(512)  cols=n_embd(2048)
//   down     rows=n_embd(2048)   cols=n_ff_exp(512)
// batch 64 (nslot 16) and 512 (nslot 8), 16 experts, same sorted map both arms
// read (route_b -> sort_b), production flags (GU 4, DN 2|8).
#include "vk_harness.h"

namespace aul {
namespace {

struct AgChain {
    std::vector<uint32_t> d;
    uint32_t mb = 0, co = 13568, nco = 0, listb = 0, n_exp = 0;
};

// route_b -> sort_b exactly as the prefill graph builds it.
AgChain ag_chain(H& h, int E, int K, int M, bool skew = false) {
    AgChain c;
    const int nent = M * K;
    c.mb = 16u + 2u * (uint32_t)nent;
    std::vector<float> lo((size_t)M * E, -50.0f);
    for (int t = 0; t < M; t++) {
        for (int j = 0; j < K; j++) {
            int e = (int)(((uint64_t)t * K + j) % (uint32_t)E);
            lo[(size_t)t * E + e] = 5.0f + 0.11f * (float)j + 0.0013f * (float)t;
        }
        if (skew) // 4 hot experts on every token: the production 60-128 tail
            for (int j = 0; j < 4 && j < K; j++) lo[(size_t)t * E + j] = 20.0f + (float)j;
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

// Q4_K expert blob: quantize a deterministic row so d/dmin/payload are valid.
struct AgFixture {
    std::vector<uint8_t> wq;
    uint32_t stride = 0;
};

AgFixture make_q4k_fixture(int rows, int cols, int experts) {
    AgFixture f;
    const int nblk = cols / 256;
    uint64_t rs = 0x1234567890ABCDEFull + (uint64_t)rows;
    f.wq.assign((size_t)experts * rows * nblk * 144, 0);
    std::vector<float> xr(256);
    for (int e = 0; e < experts; e++)
        for (int r = 0; r < rows; r++)
            for (int b = 0; b < nblk; b++) {
                for (int i = 0; i < 256; i++)
                    xr[i] = ((float)(int)(xorshift64(rs) % 2000001u) - 1000000.0f) / 1000000.0f;
                quantize_row_q4k(xr.data(), 256,
                                 f.wq.data() + ((size_t)e * rows + r) * nblk * 144 +
                                     (size_t)b * 144);
            }
    f.stride = (uint32_t)(rows * nblk * 9);
    return f;
}

bool allg_case(H& h, int rows, int cols, int M, int K) {
    const int E = 16;
    const bool down = (rows == 2048);
    AgFixture f = make_q4k_fixture(rows, cols, E);
    h.wr(h.wq, 0, f.wq.data(), f.wq.size());

    const size_t nact = (size_t)M * (down ? (size_t)K * cols : (size_t)cols);
    std::vector<float> x(nact);
    for (auto& v : x) v = h.rndf();
    std::vector<double> xq;
    h.feed_act_q8(x, xq);
    AgChain c = ag_chain(h, E, K, M);
    bool ok = c.nco > 0 && c.n_exp == (uint32_t)E;

    const uint32_t old_out = A_DNOUT;
    // DN partials reuse A_X (x is consumed by feed_act_q8); GU uses A_TMP.
    const uint32_t new_out = down ? A_X : A_TMP;
    const uint32_t n_entries = (uint32_t)M * (uint32_t)K;
    const char* old_spv = down ? "moe_gemm_q4k_m8wd" : "moe_gemm_q4k_m8w1";
    VkPipeline pnew = h.pipe("moe_gemm_q4k_mg16");
    VkPipeline pold = h.pipe(old_spv);

    const uint32_t flags = down ? (2u | 8u) : 4u;
    PC po{};
    po.u[0] = 0; po.u[1] = c.mb; po.u[2] = (uint32_t)cols;
    po.u[3] = old_out; po.u[4] = (uint32_t)rows; po.u[5] = flags;
    po.u[6] = (uint32_t)K; po.u[7] = f.stride;
    h.dispatch(pold, c.nco, ((uint32_t)rows + 255u) / 256u, 1, po);

    PC pn{};
    pn.u[0] = 0; pn.u[1] = 0; pn.u[2] = c.mb; pn.u[3] = (uint32_t)cols;
    pn.u[4] = new_out; pn.u[5] = (uint32_t)rows; pn.u[6] = flags;
    pn.u[7] = (uint32_t)K; pn.u[8] = f.stride;
    h.dispatch(pnew, c.nco, ((uint32_t)rows + 15u) / 16u, 1, pn);

    std::vector<float> ref((size_t)n_entries * rows), got((size_t)n_entries * rows);
    h.rd(h.act, (size_t)old_out * 4, ref.data(), ref.size() * 4);
    h.rd(h.act, (size_t)new_out * 4, got.data(), got.size() * 4);

    double maxabs = 0.0, maxrel = 0.0;
    for (size_t i = 0; i < ref.size(); i++) {
        double dif = fabs((double)got[i] - (double)ref[i]);
        if (dif > maxabs) maxabs = dif;
        if (fabs((double)ref[i]) > 1e-3) {
            double rel = dif / fabs((double)ref[i]);
            if (rel > maxrel) maxrel = rel;
        }
    }
    char name[64];
    snprintf(name, sizeof name, "moe_allg_q4k_%s_b%d", down ? "dn" : "gu", M);
    printf("{\"m\":\"vk.%s.dev\",\"maxabs\":%.3g,\"maxrel\":%.3g}\n", name, maxabs, maxrel);
    fflush(stdout);

    // Reassociation only: a few ULP, never a semantic shift. 0.2 % relative
    // (plus 1e-2 abs for near-zero outputs) is far below any real routing
    // difference, which shows up as O(1) here.
    ok = h.cmp_f(name, got.data(), ref.data(), ref.size(), 2e-3, 1e-2) && ok;
    double ns = h.bench(pnew, c.nco, ((uint32_t)rows + 15u) / 16u, 1, pn, 5);
    h.report(name, ok, ns, (double)f.wq.size());
    return ok;
}

bool allg_all(H& h) {
    bool ok = true;
    // gate/up: K=2048 contraction, N=512 rows; down: K=512, N=2048.
    ok = allg_case(h, 512, 2048, 64, 16) && ok;
    ok = allg_case(h, 512, 2048, 512, 8) && ok;
    ok = allg_case(h, 2048, 512, 64, 16) && ok;
    ok = allg_case(h, 2048, 512, 512, 8) && ok;
    return ok;
}

// Timing sweep over the existing wide-row integer arms on the production
// gate/up (512x2048, K=2048) and down (2048x512, K=512) shapes. E=80 with
// 512x8 entries gives 51 entries/expert, the pp512 pass count; GMAC/s is
// area-normalised so the 80-expert fixture compares with the 160-expert graph.
void sweep_one(H& h, const char* pipe, int rows, int cols, int M, int K, int E,
               uint32_t out, uint32_t flags, int gy, const char* tag,
               bool flat = false, bool skew = false) {
    AgChain c = ag_chain(h, E, K, M, skew);
    if (c.nco == 0 || c.nco > (uint32_t)E) return;
    const uint32_t gx = flat ? c.d[c.co + 512u] : c.nco;
    PC p{};
    const bool nine = strcmp(pipe, "moe_gemm_q4k_mg16") == 0;
    if (nine) {
        // mg16: wq_off, ws_off, map_off, cols, out_off, rows, flags, nslot, stride
        p.u[0] = 0; p.u[1] = 0; p.u[2] = c.mb; p.u[3] = (uint32_t)cols;
        p.u[4] = out; p.u[5] = (uint32_t)rows; p.u[6] = flags;
        p.u[7] = (uint32_t)K;
        p.u[8] = (uint32_t)((size_t)rows * (cols / 256) * 9);
    } else {
        // m8/m8b/m8w/m8wd: wq_off, map_off, cols, out_off, rows, flags, nslot, stride
        p.u[0] = 0; p.u[1] = c.mb; p.u[2] = (uint32_t)cols;
        p.u[3] = out; p.u[4] = (uint32_t)rows; p.u[5] = flags;
        p.u[6] = (uint32_t)K;
        p.u[7] = (uint32_t)((size_t)rows * (cols / 256) * 9);
    }
    double ns = h.bench(h.pipe(pipe), gx, (uint32_t)gy, 1, p, 5);
    double gmac = (double)M * K * rows * (double)cols / 1e9;
    printf("{\"m\":\"vk.m8w_sweep_%s_%s\",\"ns\":%.0f,\"ms\":%.3f,\"gmac_s\":%.1f,"
           "\"nco\":%u}\n", tag, pipe, ns, ns / 1e6, ns > 0 ? gmac / (ns / 1e9) : 0.0, c.nco);
    fflush(stdout);
}

bool m8w_sweep(H& h) {
    bool ok = true;
    const int E = 80, M = 512, K = 8;
    // gate/up: rows=n_ff_exp 512, cols=n_embd 2048, flags 4 (per-token A)
    {
        AgFixture f = make_q4k_fixture(512, 2048, E);
        h.wr(h.wq, 0, f.wq.data(), f.wq.size());
        std::vector<float> x((size_t)M * 2048);
        for (auto& v : x) v = h.rndf();
        std::vector<double> xq;
        h.feed_act_q8(x, xq);
        for (int r = 0; r < 3; r++) {
            char tag[16];
            snprintf(tag, sizeof tag, "gu_r%d", r);
            sweep_one(h, "moe_gemm_q4k_m8w1", 512, 2048, M, K, E, A_TMP, 4u, 2, tag);
            sweep_one(h, "moe_gemm_q4k_m8w2", 512, 2048, M, K, E, A_TMP, 4u, 4, tag);
            sweep_one(h, "moe_gemm_q4k_m8w4", 512, 2048, M, K, E, A_TMP, 4u, 8, tag);
            sweep_one(h, "moe_gemm_q4k_m8w16", 512, 2048, M, K, E, A_TMP, 4u, 2, tag);
            sweep_one(h, "moe_gemm_q4k_m8b", 512, 2048, M, K, E, A_TMP, 4u, 32, tag);
            sweep_one(h, "moe_gemm_q4k_m8", 512, 2048, M, K, E, A_TMP, 4u, 32, tag);
            sweep_one(h, "moe_gemm_q4k_m8wd", 512, 2048, M, K, E, A_TMP, 4u, 2, tag);
            sweep_one(h, "moe_gemm_q4k_mg16", 512, 2048, M, K, E, A_TMP, 4u, 32, tag);
        }
        // Flat-worklist kernel must reproduce m8w1 byte-for-byte (same lane
        // math and K order, only the workgroup scheduling changes).
        AgChain cc = ag_chain(h, E, K, M, false);
        PC p1{};
        p1.u[0] = 0; p1.u[1] = cc.mb; p1.u[2] = 2048; p1.u[3] = A_TMP;
        p1.u[4] = 512; p1.u[5] = 4u; p1.u[6] = (uint32_t)K;
        p1.u[7] = (uint32_t)((size_t)512 * (2048 / 256) * 9);
        h.dispatch(h.pipe("moe_gemm_q4k_m8w1"), cc.nco, 2, 1, p1);
        PC p2 = p1;
        p2.u[3] = A_DNOUT;
        h.dispatch(h.pipe("moe_gemm_q4k_m8wf"), cc.d[cc.co + 512u], 2, 1, p2);
        const size_t nout = (size_t)M * K * 512;
        std::vector<float> a(nout), b(nout);
        h.rd(h.act, (size_t)A_TMP * 4, a.data(), nout * 4);
        h.rd(h.act, (size_t)A_DNOUT * 4, b.data(), nout * 4);
        ok = h.cmp_exact("m8wf_vs_m8w1", a.data(), b.data(), nout * 4) && ok;

        // Skewed routing: 4 experts receive every token (production tail).
        for (int r = 0; r < 3; r++) {
            char tag[16];
            snprintf(tag, sizeof tag, "gu_sk_r%d", r);
            sweep_one(h, "moe_gemm_q4k_m8w1", 512, 2048, M, K, E, A_TMP, 4u, 2, tag, false, true);
            sweep_one(h, "moe_gemm_q4k_m8wf", 512, 2048, M, K, E, A_TMP, 4u, 2, tag, true, true);
        }
    }
    // down: rows=n_embd 2048, cols=n_ff_exp 512, flags 2|8 (per-entry + rw)
    {
        AgFixture f = make_q4k_fixture(2048, 512, E);
        h.wr(h.wq, 0, f.wq.data(), f.wq.size());
        std::vector<float> x((size_t)M * K * 512);
        for (auto& v : x) v = h.rndf();
        std::vector<double> xq;
        h.feed_act_q8(x, xq);
        for (int r = 0; r < 3; r++) {
            char tag[16];
            snprintf(tag, sizeof tag, "dn_r%d", r);
            sweep_one(h, "moe_gemm_q4k_m8wd", 2048, 512, M, K, E, A_X, 2u | 8u, 8, tag);
            sweep_one(h, "moe_gemm_q4k_m8wdf", 2048, 512, M, K, E, A_X, 2u | 8u, 8, tag, true, false);
            sweep_one(h, "moe_gemm_q4k_m8w16", 2048, 512, M, K, E, A_X, 2u | 8u, 8, tag);
            sweep_one(h, "moe_gemm_q4k_m8b", 2048, 512, M, K, E, A_X, 2u | 8u, 128, tag);
            sweep_one(h, "moe_gemm_q4k_mg16", 2048, 512, M, K, E, A_X, 2u | 8u, 128, tag);
        }
        // Flat down must reproduce m8wd byte-for-byte.
        AgChain cd = ag_chain(h, E, K, M, false);
        PC d1{};
        d1.u[0] = 0; d1.u[1] = cd.mb; d1.u[2] = 512; d1.u[3] = A_X;
        d1.u[4] = 2048; d1.u[5] = 2u | 8u; d1.u[6] = (uint32_t)K;
        d1.u[7] = (uint32_t)((size_t)2048 * (512 / 256) * 9);
        h.dispatch(h.pipe("moe_gemm_q4k_m8wd"), cd.nco, 8, 1, d1);
        PC d2 = d1;
        d2.u[3] = A_DNOUT;
        h.dispatch(h.pipe("moe_gemm_q4k_m8wdf"), cd.d[cd.co + 512u], 8, 1, d2);
        const size_t ndn = (size_t)M * K * 2048;
        std::vector<float> da(ndn), db(ndn);
        h.rd(h.act, (size_t)A_X * 4, da.data(), ndn * 4);
        h.rd(h.act, (size_t)A_DNOUT * 4, db.data(), ndn * 4);
        ok = h.cmp_exact("m8wdf_vs_m8wd", da.data(), db.data(), ndn * 4) && ok;

        // Skewed down: 4 hot experts on every token.
        for (int r = 0; r < 3; r++) {
            char tag[16];
            snprintf(tag, sizeof tag, "dn_sk_r%d", r);
            sweep_one(h, "moe_gemm_q4k_m8wd", 2048, 512, M, K, E, A_X, 2u | 8u, 8, tag, false, true);
            sweep_one(h, "moe_gemm_q4k_m8wdf", 2048, 512, M, K, E, A_X, 2u | 8u, 8, tag, true, true);
        }
    }
    h.report("m8w_sweep", ok, 0, 0);
    return ok;
}

}  // namespace
VK_REGISTER_CASE("moe_allg_vs_m8w", allg_all);
VK_REGISTER_CASE("m8w_sweep", m8w_sweep);
}  // namespace aul

