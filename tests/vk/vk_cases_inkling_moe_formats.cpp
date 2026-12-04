// VK microtests: native expert GEMV for the four Inkling gate/up formats.
// Each case builds random-but-valid repacked blocks (the same byte layouts the
// production repack writes), a deterministic grid table in binding 28, feeds
// Q8 activations and top-2 routing in dyn, and compares the GPU result with a
// CPU dequant+dot reference. Tolerance rel 1e-3 (Q8 activation quantisation).
//
// Block layouts (repacked sizes):
//   IQ2_XXS 80 B = 8x[gridw 4][signw 4] + 8 scale nibbles + d(f16)
//   IQ2_XS  96 B = 8x[w0 grid bits][w1 gi3/signs][w2 sign3/scale/d]
//   IQ2_S   96 B = 8x[qs 4][qs2 4][qh][scale][d(f16)]
//   IQ1_S   64 B = 8x[qs 4][qh 2][d 2]
#include "vk_harness.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace aul {
namespace {

static uint32_t rnd_state = 0x1234567u;
static uint32_t rnd() {
    rnd_state = rnd_state * 1664525u + 1013904223u;
    return rnd_state >> 8;
}

static uint32_t f16bits(float v) { return float_to_half(v); }

static int8_t tval(const std::vector<uint32_t>& t, uint32_t base, uint32_t idx, uint32_t k) {
    const uint32_t w = t[base + 2u * idx + (k >> 2u)];
    return (int8_t)((w >> (8u * (k & 3u))) & 0xFFu);
}

// Fill every grid table used by the four kernels (binding 28 = tbl[]).
static std::vector<uint32_t> make_tables() {
    std::vector<uint32_t> t(8192, 0);
    struct T { uint32_t base, count; };
    const T tabs[] = {{292, 256}, {804, 512}, {1828, 1024}, {3876, 2048}};
    for (const T& tab : tabs)
        for (uint32_t i = 0; i < tab.count; i++)
            for (uint32_t w = 0; w < 2; w++) {
                uint32_t word = 0;
                for (uint32_t b = 0; b < 4; b++) {
                    const int v = (int)((i * 7u + (w * 4u + b) * 13u + tab.base) % 19u) - 9;
                    word |= ((uint32_t)(uint8_t)(int8_t)v) << (8u * b);
                }
                t[tab.base + 2u * i + w] = word;
            }
    return t;
}

// ---- block builders ---------------------------------------------------------
// Each writes one expert's rows into `blob` (expert base) and returns the float
// weights [rows][cols] that the GPU is expected to dequantise.
static void build_iq2xxs(uint32_t* blob, float* w, int rows, int cols,
                         const std::vector<uint32_t>& tbl, int seed) {
    const int nblk = cols / 256;
    for (int r = 0; r < rows; r++)
        for (int b = 0; b < nblk; b++) {
            uint32_t* base = blob + (size_t)(r * nblk + b) * 20u;
            const float d = 0.010f + 0.001f * (float)((r + seed) % 4) + 0.0002f * b;
            for (int g = 0; g < 8; g++) {
                const uint32_t gi = (uint32_t)((r * 13 + b * 7 + g * 5 + seed) & 255);
                const uint32_t sg = (uint32_t)((r * 31 + b * 17 + g * 11 + seed * 7) & 255);
                uint32_t gridw = 0, signw = 0;
                for (int l = 0; l < 4; l++) gridw |= (((gi + l) & 255u) << (8 * l));
                for (int l = 0; l < 4; l++) signw |= (sg << (8 * l));
                base[2 * g] = gridw;
                base[2 * g + 1] = signw;
                const uint32_t code = (uint32_t)((r + g + seed) & 0xF);
                base[16 + (g >> 2)] |= code << ((g & 3) * 8);
                const float db = d * (0.5f + (float)code) * 0.25f;
                for (int l = 0; l < 4; l++) {
                    for (int k = 0; k < 8; k++) {
                        int v = tval(tbl, 292, (gi + l) & 255u, (uint32_t)k);
                        if (sg & (1u << k)) v = -v;
                        w[(size_t)r * cols + (size_t)b * 256 + g * 32 + l * 8 + k] =
                            (float)v * db;
                    }
                }
            }
            base[18] = f16bits(d); // low half of word 18; high half unused
        }
}

static void build_iq2xs(uint32_t* blob, float* w, int rows, int cols,
                        const std::vector<uint32_t>& tbl, int seed) {
    const int nblk = cols / 256;
    for (int r = 0; r < rows; r++)
        for (int b = 0; b < nblk; b++) {
            uint32_t* base = blob + (size_t)(r * nblk + b) * 24u;
            const float d = 0.010f + 0.001f * (float)((r + seed) % 4) + 0.0002f * b;
            const uint32_t dh = f16bits(d);
            for (int g = 0; g < 8; g++) {
                uint32_t gi[4], sgb[4];
                for (int l = 0; l < 4; l++) {
                    gi[l] = (uint32_t)((r * 11 + b * 5 + g * 7 + l * 3 + seed) & 511);
                    sgb[l] = (uint32_t)((r * 29 + b * 13 + g * 17 + l * 23 + seed) & 255);
                }
                const uint32_t sc = (uint32_t)(((r + g + seed) & 0xF) |
                                               (((r + g + 3 + seed) & 0xF) << 4));
                uint32_t w0 = gi[0] | (gi[1] << 9) | (gi[2] << 18) | ((gi[3] & 31u) << 27);
                uint32_t w1 = (gi[3] >> 5) | (sgb[0] << 4) | (sgb[1] << 12) | (sgb[2] << 20);
                uint32_t w2 = sgb[3] | (sc << 8) | (dh << 16);
                base[3 * g + 0] = w0;
                base[3 * g + 1] = w1;
                base[3 * g + 2] = w2;
                for (int l = 0; l < 4; l++) {
                    const float db = d * (0.5f + (float)((l < 2) ? (sc & 0xF) : (sc >> 4))) * 0.25f;
                    for (int k = 0; k < 8; k++) {
                        int v = tval(tbl, 804, gi[l], (uint32_t)k);
                        if (sgb[l] & (1u << k)) v = -v;
                        w[(size_t)r * cols + (size_t)b * 256 + g * 32 + l * 8 + k] =
                            (float)v * db;
                    }
                }
            }
        }
}

static void build_iq2s(uint32_t* blob, float* w, int rows, int cols,
                       const std::vector<uint32_t>& tbl, int seed) {
    const int nblk = cols / 256;
    for (int r = 0; r < rows; r++)
        for (int b = 0; b < nblk; b++) {
            uint32_t* base = blob + (size_t)(r * nblk + b) * 24u;
            const float d = 0.010f + 0.001f * (float)((r + seed) % 4) + 0.0002f * b;
            const uint32_t dh = f16bits(d);
            for (int g = 0; g < 8; g++) {
                uint32_t qh = (uint32_t)((r * 9 + b * 3 + g * 5 + seed) & 0xFF);
                uint32_t idxw = 0, sgw = 0;
                uint32_t gi[4];
                for (int l = 0; l < 4; l++) {
                    const uint32_t high = (qh >> (2 * l)) & 3u;
                    gi[l] = (uint32_t)((r * 37 + b * 19 + g * 11 + l * 29 + seed) & 0xFF) |
                            (high << 8);
                    idxw |= (gi[l] & 0xFFu) << (8 * l);
                    sgw |= (uint32_t)((r * 23 + b * 7 + g * 13 + l * 17 + seed) & 0xFF) << (8 * l);
                }
                const uint32_t sc = (uint32_t)(((r + g + seed) & 0xF) |
                                               (((r + g + 5 + seed) & 0xF) << 4));
                uint32_t* rec = base + 3 * g;
                rec[0] = idxw;
                rec[1] = sgw;
                rec[2] = qh | (sc << 8) | (dh << 16);
                for (int l = 0; l < 4; l++) {
                    const float db = d * (0.5f + (float)((l < 2) ? (sc & 0xF) : (sc >> 4))) * 0.25f;
                    for (int k = 0; k < 8; k++) {
                        int v = tval(tbl, 1828, gi[l], (uint32_t)k);
                        if ((sgw >> (8 * l)) & (1u << k)) v = -v;
                        w[(size_t)r * cols + (size_t)b * 256 + g * 32 + l * 8 + k] =
                            (float)v * db;
                    }
                }
            }
        }
}

static void build_iq1s(uint32_t* blob, float* w, int rows, int cols,
                       const std::vector<uint32_t>& tbl, int seed) {
    const int nblk = cols / 256;
    for (int r = 0; r < rows; r++)
        for (int b = 0; b < nblk; b++) {
            uint32_t* base = blob + (size_t)(r * nblk + b) * 16u;
            const float d = 0.010f + 0.001f * (float)((r + seed) % 4) + 0.0002f * b;
            for (int u = 0; u < 8; u++) {
                const uint32_t dlc = (uint32_t)((r + u + seed) & 7);
                const bool neg = (((r + u + seed) & 1) != 0);
                uint32_t qs4 = 0, qh = 0;
                uint32_t idx[4];
                for (int l = 0; l < 4; l++) {
                    const uint32_t low = (uint32_t)((r * 41 + b * 13 + u * 7 + l * 5 + seed) & 0xFF);
                    const uint32_t high = (uint32_t)((r * 11 + b * 3 + u * 19 + l * 23 + seed) & 7);
                    idx[l] = low | (high << 8);
                    qs4 |= low << (8 * l);
                    qh |= high << (3 * l);
                }
                qh |= dlc << 12;
                if (neg) qh |= 0x8000u;
                base[2 * u] = qs4;
                base[2 * u + 1] = qh | (f16bits(d) << 16);
                const float dl = d * (2.0f * (float)dlc + 1.0f);
                const float delta = neg ? -0.125f : 0.125f;
                for (int l = 0; l < 4; l++)
                    for (int k = 0; k < 8; k++) {
                        const int v = tval(tbl, 3876, idx[l], (uint32_t)k);
                        w[(size_t)r * cols + (size_t)b * 256 + u * 32 + l * 8 + k] =
                            (float)v * dl + delta * dl;
                    }
            }
        }
}

// ---- shared runner ----------------------------------------------------------
typedef void (*BuildFn)(uint32_t*, float*, int, int, const std::vector<uint32_t>&, int);

static bool run_case(H& h, const char* name, int cols, int wpb, BuildFn build,
                     const std::vector<uint32_t>& tbl) {
    const int rows = 4, nblk = cols / 256, nslot = 2;
    const uint32_t e0 = 1, e1 = 4;
    const float rw0 = 0.75f, rw1 = -0.5f;
    const uint32_t stride_uvec = (uint32_t)(rows * nblk * wpb / 4);
    const uint32_t wq_off = 8; // uvec4, exercise the base offset
    std::vector<uint32_t> blob((size_t)(wq_off + 6u * stride_uvec) * 4u, 0);
    std::vector<float> w0((size_t)rows * cols), w1((size_t)rows * cols);
    build(blob.data() + (size_t)(wq_off + e0 * stride_uvec) * 4u, w0.data(), rows, cols, tbl,
          7);
    build(blob.data() + (size_t)(wq_off + e1 * stride_uvec) * 4u, w1.data(), rows, cols, tbl,
          19);
    h.wr(h.wq, 0, blob.data(), blob.size() * 4);
    h.wr(h.one, 0, tbl.data(), tbl.size() * 4);

    std::vector<float> x((size_t)cols);
    for (auto& v : x) v = h.rndf();
    std::vector<double> xq;
    h.feed_act_q8(x, xq);

    uint32_t d[24] = {0};
    d[16] = e0; d[17] = h.float2u(rw0);
    d[18] = e1; d[19] = h.float2u(rw1);
    h.wr(h.dyn, 0, d, sizeof(d));

    PC pc{};
    pc.u[0] = wq_off; pc.u[1] = 0; pc.u[2] = (uint32_t)cols; pc.u[3] = A_OUT;
    pc.u[4] = (uint32_t)rows; pc.u[5] = 8u | 4u; pc.u[6] = nslot; pc.u[7] = stride_uvec;
    VkPipeline p = h.pipe(name);
    h.dispatch(p, (uint32_t)((rows + 3) / 4), 1, 1, pc);

    bool ok = true;
    double worst = 0.0;
    auto got = h.get_act(A_OUT, (size_t)nslot * rows);
    for (int slot = 0; slot < nslot; slot++) {
        const float* w = slot == 0 ? w0.data() : w1.data();
        const double rw = slot == 0 ? rw0 : rw1;
        for (int r = 0; r < rows; r++) {
            double ref = 0;
            for (int k = 0; k < cols; k++) ref += (double)w[(size_t)r * cols + k] * xq[(size_t)k];
            ref *= rw;
            const double gv = got[(size_t)slot * rows + r];
            const double absd = std::fabs(gv - ref);
            worst = std::max(worst, absd / (std::fabs(ref) + 1e-3));
            if (absd > 1e-3 + 1e-3 * std::fabs(ref)) ok = false;
        }
    }
    if (!ok) {
        double r0 = 0, r1 = 0;
        for (int k = 0; k < cols; k++) {
            r0 += (double)w0[(size_t)k] * xq[(size_t)k];
            r1 += (double)w0[(size_t)cols + k] * xq[(size_t)k];
        }
        printf("{\"m\":\"vk.%s_b%d.MISMATCH\",\"maxrel\":%.3g,\"got0\":%.6g,\"ref0\":%.6g,"
               "\"got1\":%.6g,\"ref1\":%.6g}\n",
               name, cols, worst, got[0], r0 * rw0, got[1], r1 * rw0);
    }
    h.report(name, ok, 1.0, (double)nslot * rows * cols * 4.0);
    return ok;
}

// Small/edge (one superblock) + two superblocks; per-slot output verifies the
// flag bit2 and the per-expert stride in both runs.
static bool case_iq2xxs(H& h) {
    auto t = make_tables();
    return run_case(h, "gemv_iq2xxs_moe", 256, 20, build_iq2xxs, t) &&
           run_case(h, "gemv_iq2xxs_moe", 512, 20, build_iq2xxs, t);
}
static bool case_iq2xs(H& h) {
    auto t = make_tables();
    return run_case(h, "gemv_iq2xs_moe", 256, 24, build_iq2xs, t) &&
           run_case(h, "gemv_iq2xs_moe", 512, 24, build_iq2xs, t);
}
static bool case_iq2s(H& h) {
    auto t = make_tables();
    return run_case(h, "gemv_iq2s_moe", 256, 24, build_iq2s, t) &&
           run_case(h, "gemv_iq2s_moe", 512, 24, build_iq2s, t);
}
static bool case_iq1s(H& h) {
    auto t = make_tables();
    return run_case(h, "gemv_iq1s_moe", 256, 16, build_iq1s, t) &&
           run_case(h, "gemv_iq1s_moe", 512, 16, build_iq1s, t);
}

} // namespace

VK_REGISTER_CASE("gemv_iq2xxs_moe", case_iq2xxs);
VK_REGISTER_CASE("gemv_iq2xs_moe", case_iq2xs);
VK_REGISTER_CASE("gemv_iq2s_moe", case_iq2s);
VK_REGISTER_CASE("gemv_iq1s_moe", case_iq1s);

} // namespace aul

