// VK microtest for PREFILL-INT8-1 Step 2: BM=128 x BN=128 fused Q8_0 -> FP16
// prefill GEMM.
//
// The wide-row tile (512 invocations, 8 subgroups of 16 tokens) must produce
// bit-identical output to the current fused kernel (BM=64, BN=64) on the
// production prefill shapes. Only the schedule (how many output rows one B tile
// feeds) changes; per-output expansion and accumulation order stay the same,
// so every f32 bit matches.
#include "vk_harness.h"

namespace aul {
namespace {

constexpr int kK = 2048;
constexpr int kMs[] = {128, 256, 512};
constexpr int kNs[] = {2048, 4096, 8192};

bool c_prefill_q8w_bm128_exact(H& h) {
    bool all_ok = true;
    double bytes = 0;
    for (int M : kMs) {
        for (int N : kNs) {
            std::vector<float> refw;
            h.put_q8(N, kK, refw);  // Q8_0 weights @ wq 0, scales @ ws 0

            std::vector<float> x((size_t)M * kK);
            for (auto& v : x) v = h.rndf();
            std::vector<double> xq;
            h.feed_act_q8(x, xq);  // aq/asc, act rows at A_X

            uint32_t dyn[16] = {0};
            dyn[4] = (uint32_t)M;
            h.wr(h.dyn, 0, dyn, sizeof(dyn));

            // quantized activations -> f16 (shared by both kernels)
            PC c{};
            c.u[0] = 0;  // dst f16 offset
            c.u[1] = kK;
            h.dispatch(h.pipe("q8_to_f16"), (uint32_t)(((uint64_t)M * kK + 63) / 64), 1, 1, c);

            // reference: current fused BM64 x BN64
            PC g{};
            g.u[0] = 0;           // a_off
            g.u[1] = 0;           // wq_off (uvec4)
            g.u[2] = A_OUT;
            g.u[3] = kK;
            g.u[4] = N;
            g.u[5] = N;           // ostride
            g.u[6] = 0;           // ws_off
            g.u[7] = 0;           // GEMM mode
            h.dispatch(h.pipe("gemm_f16_cm_q8w"), (uint32_t)((M + 63) / 64),
                       (uint32_t)((N + 63) / 64), 1, g);

            std::vector<float> ref((size_t)N * M);
            h.rd(h.act, (size_t)A_OUT * 4, ref.data(), ref.size() * 4);
            std::vector<float> zero(ref.size(), 0.0f);
            h.wr(h.act, (size_t)A_OUT * 4, zero.data(), zero.size() * 4);

            // BM=128 x BN=128, 8 subgroups of 16 tokens
            h.dispatch(h.pipe("gemm_f16_cm_q8w_bm128"), (uint32_t)((M + 127) / 128),
                       (uint32_t)((N + 127) / 128), 1, g);

            std::vector<float> got(ref.size());
            h.rd(h.act, (size_t)A_OUT * 4, got.data(), got.size() * 4);

            char who[48];
            snprintf(who, sizeof(who), "prefill_q8w_bm128_exact_M%d_N%d", M, N);
            bool ok = h.cmp_exact(who, got.data(), ref.data(), ref.size() * 4);
            all_ok = all_ok && ok;
            bytes += 2.0 * ((double)N * kK + (double)M * kK * 2 + (double)M * N * 4);
        }
    }
    h.report("prefill_q8w_bm128_exact", all_ok, 0, bytes);
    return all_ok;
}

}  // namespace

VK_REGISTER_CASE("prefill_q8w_bm128_exact", c_prefill_q8w_bm128_exact);

}  // namespace aul
