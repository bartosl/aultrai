// VK microtest: AULTRAI_MOE_FUSE_Q8 for the IQ2_S expert kernel.
// Compares the original gather path (bit7) against the coalesced-load + LDS-grid
// path, and the fused gate+up+SwiGLU+inline-Q8 path against the production
// chain (old gate/up -> swiglu_batch -> quantize_q8_0) on identical synthetic
// weights. Everything must be byte-identical: Q8 words, scales, int sums and
// the down projection's accumulated floats.
#include "vk_harness.h"
#include <cstring>
#include <vector>

namespace aul {
namespace {

constexpr uint32_t kDupBlk = 512;  // mirror, same as package A's hc_mix

// Random but finite IQ2_S expert matrix: 96 B per 8 records of 12 B.
static void fill_iq2s(H& h, uint32_t rows, uint32_t cols, uint32_t nslot, uint64_t wb) {
    const uint32_t nblk = cols / 256u;
    std::vector<uint32_t> blob((size_t)nslot * rows * nblk * 24u);
    size_t idx = 0;
    for (uint32_t e = 0; e < nslot; e++)
        for (uint32_t r = 0; r < rows; r++)
            for (uint32_t k = 0; k < nblk; k++)
                for (uint32_t g = 0; g < 8u; g++) {
                    blob[idx + 0u] = h.rnd();            // idxw
                    blob[idx + 1u] = h.rnd();            // sign bytes
                    uint32_t qh = h.rnd() & 0xFFu;
                    uint32_t code = h.rnd() & 0xFFu;
                    uint16_t d = float_to_half(5e-4f + (h.rnd() % 1000u) * 1e-7f);
                    blob[idx + 2u] = qh | (code << 8u) | ((uint32_t)d << 16u);
                    idx += 3u;
                }
    h.wr(h.wq, wb, blob.data(), blob.size() * 4u);
}

static uint32_t stride_uvec(uint32_t rows, uint32_t cols) {
    return rows * (cols / 256u) * 6u;
}

static void fill_grid(H& h) {
    std::vector<uint32_t> grid(2048u);  // IQ2_S grid = 8 KiB, 2x replicated in LDS
    for (auto& v : grid) v = h.rnd();
    h.wr(h.one, 1828u * 4u, grid.data(), grid.size() * 4u);
}

static void fill_map(H& h, uint32_t nslot) {
    std::vector<uint32_t> map(16u + 2u * nslot, 0u);
    map[4] = 1u;
    for (uint32_t s = 0; s < nslot; s++) {
        map[16u + 2u * s] = s;
        map[16u + 2u * s + 1u] = H::float2u(1.0f);
    }
    h.wr(h.dyn, 0, map.data(), map.size() * 4u);
}

static bool c_moe_iq2s_fuse(H& h) {
    bool ok = true;
    VkPipeline pk = h.pipe("gemv_iq2s_moe_b");
    fill_grid(h);

    // ---- gate/up + SwiGLU + Q8 (cols 2048) --------------------------------
    {
        const uint32_t rows = 512u, cols = 2048u, nslot = 8u;
        const uint32_t stride = stride_uvec(rows, cols);
        fill_iq2s(h, rows, cols, nslot, 0);
        const uint64_t up_bytes = (uint64_t)nslot * rows * (cols / 256u) * 96u;
        fill_iq2s(h, rows, cols, nslot, up_bytes);
        const uint32_t up_uvec = (uint32_t)(up_bytes / 16u);
        fill_map(h, nslot);

        std::vector<int8_t> aq((size_t)cols);
        for (auto& v : aq) v = (int8_t)((int)(h.rnd() % 255u) - 127);
        std::vector<uint16_t> asc(cols / 32u);
        for (auto& v : asc) v = float_to_half(5e-3f + (h.rnd() % 1000u) * 1e-6f);
        h.wr(h.aq, 0, aq.data(), aq.size());
        h.wr(h.asc, 0, asc.data(), asc.size() * 2u);
        // Mirror (package A writes this in hc_mix).
        h.wr(h.aq, (uint64_t)kDupBlk * 2u * 16u, aq.data(), aq.size());
        h.wr(h.asc, (uint64_t)kDupBlk * 2u, asc.data(), asc.size() * 2u);

        PC g{};
        g.u[0] = 0u; g.u[2] = cols; g.u[3] = A_ML; g.u[4] = rows;
        g.u[5] = 4u | 128u; g.u[6] = nslot; g.u[7] = stride;
        h.dispatch(pk, 1u, (rows + 3u) / 4u, 1u, g);
        // New non-fused gate (coalesced load + LDS grid, no legacy bit) must
        // match the legacy gather bit-for-bit at the gate/up shape too.
        PC gn{};
        gn.u[0] = 0u; gn.u[2] = cols; gn.u[3] = A_TMP; gn.u[4] = rows;
        gn.u[5] = 4u; gn.u[6] = nslot; gn.u[7] = stride;
        h.dispatch(pk, 1u, (rows + 3u) / 4u, 1u, gn);
        {
            std::vector<float> a = h.get_act(A_ML, nslot * rows);
            std::vector<float> b = h.get_act(A_TMP, nslot * rows);
            ok = h.cmp_exact("iq2s_gate_old_vs_new", b.data(), a.data(),
                             (size_t)nslot * rows * sizeof(float)) && ok;
        }
        PC u{};
        u.u[0] = up_uvec; u.u[2] = cols; u.u[3] = A_UP; u.u[4] = rows;
        u.u[5] = 4u | 128u; u.u[6] = nslot; u.u[7] = stride;
        h.dispatch(pk, 1u, (rows + 3u) / 4u, 1u, u);

        const uint32_t n = nslot * rows;
        PC sw{};
        sw.u[0] = A_ML; sw.u[1] = A_UP; sw.u[2] = n; sw.u[3] = n; sw.u[4] = n;
        h.dispatch(h.pipe("swiglu_batch"), (n + 255u) / 256u, 1u, 1u, sw);
        PC q{};
        q.u[0] = A_ML; q.u[1] = 0u; q.u[2] = 0u; q.u[3] = n; q.u[4] = 0u;
        h.dispatch(h.pipe("quantize_q8_0"), (n + 63u) / 64u, 1u, 1u, q);

        std::vector<char> rq(n), rs(n / 32u * 2u), rm(n / 16u * 4u);
        h.rd(h.aq, 0, rq.data(), rq.size());
        h.rd(h.asc, 0, rs.data(), rs.size());
        h.rd(h.asum, 0, rm.data(), rm.size());

        PC f{};
        f.u[0] = 0u; f.u[2] = cols; f.u[3] = 0xFFFFFFFFu; f.u[4] = rows;
        f.u[5] = 4u | 32u | 64u; f.u[6] = nslot; f.u[7] = stride;
        f.u[8] = up_uvec; f.u[9] = stride; f.u[10] = kDupBlk * 2u; f.u[11] = 0u;
        h.dispatch(pk, nslot, rows / 32u, 1u, f);

        std::vector<char> nq(n), ns(n / 32u * 2u), nm(n / 16u * 4u);
        h.rd(h.aq, 0, nq.data(), nq.size());
        h.rd(h.asc, 0, ns.data(), ns.size());
        h.rd(h.asum, 0, nm.data(), nm.size());
        ok = h.cmp_exact("iq2s_fuse_q8_words", nq.data(), rq.data(), rq.size()) && ok;
        ok = h.cmp_exact("iq2s_fuse_q8_scales", ns.data(), rs.data(), rs.size()) && ok;
        ok = h.cmp_exact("iq2s_fuse_q8_sums", nm.data(), rm.data(), rm.size()) && ok;
    }

    // ---- down shape (production rows 2048, cols 512, wide mode) ----------
    {
        const uint32_t rows = 2048u, cols = 512u, nslot = 8u;
        const uint32_t stride = stride_uvec(rows, cols);
        fill_iq2s(h, rows, cols, nslot, 0);
        fill_map(h, nslot);

        std::vector<int8_t> aq((size_t)nslot * cols);
        for (auto& v : aq) v = (int8_t)((int)(h.rnd() % 255u) - 127);
        std::vector<uint16_t> asc((size_t)nslot * (cols / 32u));
        for (auto& v : asc) v = float_to_half(5e-3f + (h.rnd() % 1000u) * 1e-6f);
        h.wr(h.aq, 0, aq.data(), aq.size());
        h.wr(h.asc, 0, asc.data(), asc.size() * 2u);

        std::vector<float> z(rows, 0.0f);
        h.wr(h.act, (size_t)A_OUT * 4u, z.data(), z.size() * 4u);
        h.wr(h.act, (size_t)A_DNOUT * 4u, z.data(), z.size() * 4u);

        const uint32_t flags = 11u | 16u;  // acc | per-slot act | rw | wide
        PC o{};
        o.u[0] = 0u; o.u[2] = cols; o.u[3] = A_OUT; o.u[4] = rows;
        o.u[5] = flags | 128u; o.u[6] = nslot; o.u[7] = stride;
        h.dispatch(pk, 1u, (rows + 15u) / 16u, 1u, o);
        PC n{};
        n.u[0] = 0u; n.u[2] = cols; n.u[3] = A_DNOUT; n.u[4] = rows;
        n.u[5] = flags; n.u[6] = nslot; n.u[7] = stride;
        h.dispatch(pk, 1u, (rows + 15u) / 16u, 1u, n);

        std::vector<float> a = h.get_act(A_OUT, rows);
        std::vector<float> b = h.get_act(A_DNOUT, rows);
        ok = h.cmp_exact("iq2s_down_old_vs_new", b.data(), a.data(), rows * sizeof(float)) && ok;
    }

    h.report("moe_iq2s_fuse_q8_exact", ok, 1.0, 0.0);
    return ok;
}

}  // namespace

VK_REGISTER_CASE("moe_iq2s_fuse_q8", c_moe_iq2s_fuse);

}  // namespace aul
