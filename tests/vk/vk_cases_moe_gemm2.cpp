// O2f: moe_gemm_{q4k,q5k,q6k,q8}_mg must be BIT-IDENTICAL to the batched GEMV
// arm they replace (gemv_*_moe_b), on the production MiniCPM5 expert shapes.
//
// The mg kernels are a scheduler change only: one workgroup per (expert, 16-row
// tile) walks the sorted entry list instead of one workgroup per token, so an
// expert's weights are read once per chunk of 8 entries. Every output element
// is computed by the same 64-lane split and subgroupAdd, and the down path
// writes the same per-entry partials the GEMV accumulated in place, so
// moe_reduce_b (slot order) reproduces the in-place accumulation.
//
// Shapes: GU rows=n_ff_exp(512) x cols=n_embd(2048); DN rows=n_embd(2048) x
// cols=n_ff_exp(512); 16 experts; batch 64 (nslot 16) and 512 (nslot 8, the
// harness dyn is 16K u32, so 512x16 entries + map would not fit).
//
// Q6_K gate/up is deliberately NOT in this case: the grouped Q6_K GU kernel
// re-associates the 2048-value per-lane sum by 1-4 ULP vs gemv_q6k_moe_b (only
// when a lane accumulates two 1024-value passes), so it is not routed in
// production. Q6_K DOWN (one 512-value pass) is bit-identical and covered.
#include "vk_harness.h"

namespace aul {
namespace {

struct MgChain {
    std::vector<uint32_t> d;
    uint32_t mb = 0, co = 13568, nco = 0, listb = 0, n_exp = 0;
};

// route_b -> sort_b exactly as the prefill graph builds it.
MgChain mg_chain(H& h, int E, int K, int M) {
    MgChain c;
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

// One expert blob for the requested format; ws holds the SoA f16 scales for
// q6k/q8. Returns bytes and the uvec4 stride per expert.
struct Fixture {
    std::vector<uint8_t> wq;
    std::vector<uint16_t> ws;
    uint32_t stride = 0;      // uvec4 per expert
};

Fixture make_fixture(int fmt, int rows, int cols, int experts) {
    Fixture f;
    const int nblk = cols / 256;
    uint64_t rs = 0x1234567890ABCDEFull + (uint64_t)fmt * 7919u + (uint64_t)rows;
    if (fmt == 1) {  // Q4_K: quantize a deterministic row (valid d/dmin)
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
    } else if (fmt == 2) {  // Q5_K: sane f16 d/dmin header, random payload
        f.wq.assign((size_t)experts * rows * nblk * 176, 0);
        for (int e = 0; e < experts; e++)
            for (int r = 0; r < rows; r++)
                for (int b = 0; b < nblk; b++) {
                    uint8_t* p = f.wq.data() + ((size_t)e * rows + r) * nblk * 176 +
                                 (size_t)b * 176;
                    uint16_t d = float_to_half(0.011f), mn = float_to_half(0.0007f);
                    memcpy(p, &d, 2);
                    memcpy(p + 2, &mn, 2);
                    for (int i = 4; i < 176; i++) p[i] = (uint8_t)(xorshift64(rs) >> 32);
                }
        f.stride = (uint32_t)(rows * nblk * 11);
    } else if (fmt == 4) {  // Q6_K: random ql/qh/sc, f16 block scale in ws
        f.wq.assign((size_t)experts * rows * nblk * 208, 0);
        f.ws.assign((size_t)experts * rows * nblk, 0);
        for (int e = 0; e < experts; e++)
            for (int r = 0; r < rows; r++)
                for (int b = 0; b < nblk; b++) {
                    uint8_t* p = f.wq.data() + ((size_t)e * rows + r) * nblk * 208 +
                                 (size_t)b * 208;
                    for (int i = 0; i < 208; i++) p[i] = (uint8_t)(xorshift64(rs) >> 32);
                    f.ws[((size_t)e * rows + r) * nblk + b] =
                        float_to_half(0.002f + (float)(xorshift64(rs) % 1000u) * 1e-5f);
                }
        f.stride = (uint32_t)(rows * nblk * 13);
    } else {  // fmt 0 = Q8_0 (repacked): cols bytes per row, f16 scale per 32 values
        f.wq.assign((size_t)experts * rows * cols, 0);
        f.ws.assign((size_t)experts * rows * (cols / 32), 0);
        for (int e = 0; e < experts; e++)
            for (int r = 0; r < rows; r++) {
                uint8_t* p = f.wq.data() + ((size_t)e * rows + r) * cols;
                for (int i = 0; i < cols; i++) p[i] = (uint8_t)(xorshift64(rs) >> 32);
                for (int b = 0; b < cols / 32; b++)
                    f.ws[((size_t)e * rows + r) * (cols / 32) + b] =
                        float_to_half(0.002f + (float)(xorshift64(rs) % 1000u) * 1e-5f);
            }
        f.stride = (uint32_t)(rows * cols / 16);
    }
    return f;
}

const char* old_spv(int fmt) {
    return fmt == 1 ? "gemv_q4k_moe_b"
           : fmt == 2 ? "gemv_q5k_moe_b"
           : fmt == 4 ? "gemv_q6k_moe_b"
                      : "gemv_q8_moe_b";
}
const char* mg_spv(int fmt) {
    return fmt == 1 ? "moe_gemm_q4k_mg"
           : fmt == 2 ? "moe_gemm_q5k_mg"
           : fmt == 4 ? "moe_gemm_q6k_mg"
                      : "moe_gemm_q8_mg";
}

bool mg_case(H& h, int fmt, int rows, int cols, int M, int K) {
    const int E = 16;
    Fixture f = make_fixture(fmt, rows, cols, E);
    h.wr(h.wq, 0, f.wq.data(), f.wq.size());
    if (!f.ws.empty()) h.wr(h.ws, 0, f.ws.data(), f.ws.size() * 2);

    const bool down = (rows == 2048);
    const size_t nact = (size_t)M * (down ? (size_t)K * cols : (size_t)cols);
    std::vector<float> x(nact);
    for (auto& v : x) v = h.rndf();
    std::vector<double> xq;
    h.feed_act_q8(x, xq);
    MgChain c = mg_chain(h, E, K, M);
    bool ok = c.nco > 0 && c.n_exp == (uint32_t)E;

    const uint32_t wq_off = 0;
    const uint32_t ws_off = 0;  // f16 units, both fixtures start at 0
    const uint32_t old_out = A_DNOUT;
    // DN partials go to A_X: x is consumed by feed_act_q8, and A_TMP would
    // overlap the old X rows at batch 512 x 8 slots.
    const uint32_t new_out = down ? A_X : A_TMP;
    const uint32_t n_entries = (uint32_t)M * (uint32_t)K;

    if (!down) {
        // GU: per-entry outputs, no routing weight (same flags the graph uses).
        PC po{};
        po.u[0] = wq_off; po.u[1] = ws_off; po.u[2] = (uint32_t)cols;
        po.u[3] = old_out; po.u[4] = (uint32_t)rows; po.u[5] = 4u;
        po.u[6] = (uint32_t)K; po.u[7] = f.stride;
        h.dispatch(h.pipe(old_spv(fmt)), (uint32_t)M, ((uint32_t)rows + 3u) / 4u, 1, po);

        PC pn{};
        pn.u[0] = wq_off; pn.u[1] = ws_off; pn.u[2] = c.mb; pn.u[3] = (uint32_t)cols;
        pn.u[4] = new_out; pn.u[5] = (uint32_t)rows; pn.u[6] = 4u;
        pn.u[7] = (uint32_t)K; pn.u[8] = f.stride;
        VkPipeline pnew = h.pipe(mg_spv(fmt));
        h.dispatch(pnew, c.nco, ((uint32_t)rows + 15u) / 16u, 1, pn);

        std::vector<float> a((size_t)n_entries * rows), b((size_t)n_entries * rows);
        h.rd(h.act, (size_t)old_out * 4, a.data(), a.size() * 4);
        h.rd(h.act, (size_t)new_out * 4, b.data(), b.size() * 4);
        ok = h.cmp_exact(mg_spv(fmt), b.data(), a.data(), a.size() * 4) && ok;
        double ns = h.bench(pnew, c.nco, ((uint32_t)rows + 15u) / 16u, 1, pn, 5);
        char name[64];
        snprintf(name, sizeof name, "moe_%s_gu_b%d", mg_spv(fmt), M);
        h.report(name, ok, ns, (double)f.wq.size());
    } else {
        // DN, end to end: the GEMV accumulated into X in slot order; the mg arm
        // writes per-entry partials and moe_reduce_b adds them in slot order.
        std::vector<float> init((size_t)M * rows);
        for (auto& v : init) v = h.rndf();
        h.set_act(old_out, init.data(), init.size());
        h.set_act(A_SSMX, init.data(), init.size());

        PC po{};
        po.u[0] = wq_off; po.u[1] = ws_off; po.u[2] = (uint32_t)cols;
        po.u[3] = old_out; po.u[4] = (uint32_t)rows; po.u[5] = 11u;  // 1|2|8
        po.u[6] = (uint32_t)K; po.u[7] = f.stride;
        h.dispatch(h.pipe(old_spv(fmt)), (uint32_t)M, ((uint32_t)rows + 3u) / 4u, 1, po);

        PC pn{};
        pn.u[0] = wq_off; pn.u[1] = ws_off; pn.u[2] = c.mb; pn.u[3] = (uint32_t)cols;
        pn.u[4] = new_out; pn.u[5] = (uint32_t)rows; pn.u[6] = 2u | 8u;
        pn.u[7] = (uint32_t)K; pn.u[8] = f.stride;
        VkPipeline pnew = h.pipe(mg_spv(fmt));
        h.dispatch(pnew, c.nco, ((uint32_t)rows + 15u) / 16u, 1, pn);
        PC rp{};
        rp.u[0] = new_out; rp.u[1] = A_SSMX; rp.u[2] = (uint32_t)rows; rp.u[3] = (uint32_t)K;
        h.dispatch(h.pipe("moe_reduce_b"), (uint32_t)M * (((uint32_t)rows + 255u) / 256u), 1, 1,
                   rp);

        std::vector<float> a((size_t)M * rows), b((size_t)M * rows);
        h.rd(h.act, (size_t)old_out * 4, a.data(), a.size() * 4);
        h.rd(h.act, (size_t)A_SSMX * 4, b.data(), b.size() * 4);
        ok = h.cmp_exact(mg_spv(fmt), b.data(), a.data(), a.size() * 4) && ok;
        double ns = h.bench(pnew, c.nco, ((uint32_t)rows + 15u) / 16u, 1, pn, 5);
        char name[64];
        snprintf(name, sizeof name, "moe_%s_dn_b%d", mg_spv(fmt), M);
        h.report(name, ok, ns, (double)f.wq.size());
    }
    return ok;
}

bool mg_all(H& h) {
    bool ok = true;
    for (int fmt : {1, 2, 4, 0}) {
        if (fmt != 4) {  // Q6_K gate/up is not routed (see header)
            ok = mg_case(h, fmt, 512, 2048, 64, 16) && ok;
            ok = mg_case(h, fmt, 512, 2048, 512, 8) && ok;
        }
        ok = mg_case(h, fmt, 2048, 512, 64, 16) && ok;
        ok = mg_case(h, fmt, 2048, 512, 512, 8) && ok;
        ok = mg_case(h, fmt, 2048, 512, 11, 8) && ok;   // short prompt chunk
    }
    return ok;
}

}  // namespace
VK_REGISTER_CASE("moe_gemm2_exact", mg_all);
}  // namespace aul
