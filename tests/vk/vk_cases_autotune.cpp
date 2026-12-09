// PERF-AUTOTUNE: the dense sweep candidate (fused Q8 BM64 x BN128) must write
// the same bytes as the base fused BM64 x BN64 kernel on the three production
// shapes. This is the exactness gate for the dense candidate table: a variant
// that is not byte-identical is marked non-exact and never selected.
#include "vk_harness.h"
#include "model/autotune.h"

#include <vector>

namespace aul {
namespace {

const AtShape kShapes[] = {{512, 2048, 4096}, {512, 4096, 2048}, {512, 2048, 8192}};

bool c_autotune_dense_exact(H& h) {
    const auto& cands = at_dense_candidates();
    std::vector<double> sum(cands.size(), 0.0);
    int win = -1;
    bool all_ok = true;
    double bytes = 0;

    for (const AtShape& s : kShapes) {
        // Q8_0 weights at wq 0 + block scales at ws 0; f16 A at af16 0.
        std::vector<float> refw;
        h.put_q8(s.N, s.K, refw);
        std::vector<uint16_t> a((size_t)s.M * s.K);
        for (auto& v : a) v = float_to_half(h.rndf());
        h.wr(h.af16, 0, a.data(), a.size() * 2);
        uint32_t d[16] = {0};
        d[4] = (uint32_t)s.M;
        h.wr(h.dyn, 0, d, sizeof(d));

        const uint32_t out = A_BIG; // [M][N] f32 fits the 16..19M float slot
        std::vector<float> ref((size_t)s.M * s.N), got(ref.size());

        auto run = [&](const AtCandidate& c) {
            PC g{};
            g.u[0] = 0; // f16 A offset
            g.u[1] = 0; // Q8 weight bytes (uvec4)
            g.u[2] = out;
            g.u[3] = (uint32_t)s.K;
            g.u[4] = (uint32_t)s.N;
            g.u[5] = (uint32_t)s.N; // ostride
            g.u[6] = 0;             // Q8 scales (f16)
            g.u[7] = 0;             // GEMM mode
            const uint32_t gx = (uint32_t)((s.M + c.BM - 1) / c.BM);
            const uint32_t gy = (uint32_t)((s.N + c.BN - 1) / c.BN);
            VkPipeline p = h.pipe(c.spv);
            h.dispatch(p, gx, gy, 1, g);
            return h.bench(p, gx, gy, 1, g, 3);
        };

        // Base reference output + time.
        const double base_ns = run(cands[0]);
        h.rd(h.act, (size_t)out * 4, ref.data(), ref.size() * 4);
        sum[0] += base_ns / 1e6;

        for (size_t ci = 1; ci < cands.size(); ci++) {
            const double ns = run(cands[ci]);
            sum[ci] += ns / 1e6;
            h.rd(h.act, (size_t)out * 4, got.data(), got.size() * 4);
            char who[80];
            snprintf(who, sizeof(who), "autotune_%s_%dx%dx%d", cands[ci].spv, s.M, s.N, s.K);
            bool ok = h.cmp_exact(who, got.data(), ref.data(), ref.size() * 4);
            all_ok = all_ok && ok;
        }
        bytes += (double)s.M * s.N * 4 * (double)cands.size();
    }

    // Aggregate measured winner (informational; exactness above is the gate).
    win = 0;
    for (size_t ci = 1; ci < cands.size(); ci++)
        if (sum[ci] < sum[(size_t)win]) win = (int)ci;
    char nm[128];
    snprintf(nm, sizeof(nm), "autotune_dense_exact (winner %s, %.3f ms)",
             cands[(size_t)(win < 0 ? 0 : win)].spv, sum[(size_t)(win < 0 ? 0 : win)]);
    h.report(nm, all_ok, 0, bytes);
    return all_ok;
}

} // namespace
VK_REGISTER_CASE("autotune_dense_exact", c_autotune_dense_exact);
} // namespace aul
