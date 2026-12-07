// VK microtest: gemm_iq4xs_tiled (prefill prototype, AULTRAI_TILED_GEMM).
//
// Proves the tiled IQ4_XS kernel against a CPU reference on a shape that
// exercises: multiple K tiles (cols=512 -> 2 super-blocks), more than one
// 128-row M tile plus a partial tail (M=200), and the real Q8 activation feed
// (aq int8 + asc f16) rather than an f16 activation buffer.
//
// The fixture is the REPACKED 144 B IQ4_XS block the engine actually stores:
//   16 B header  [d f16 | sh u16 | sl u32 | --8--]
//   8 x 16 B     qs, one 32-value sub-block each (low nibbles = values 0..15,
//                high nibbles = values 16..31, same order as gemm_iq4xs).
// kvalues_iq4nl must be present at tbl[288..291] (binding 28), exactly as the
// engine's iq3xxs_tbl_ provides it.
#include "vk_harness.h"

namespace aul {

static const int8_t kIq4nlTest[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                      1,    13,   25,  38,  53,  69,  89, 113};

// CPU mirror of the shader's per-block dequant (144 B repacked layout).
static void deq_iq4xs_block(const uint8_t* p, float* y) {
    float d = half_to_float(*(const uint16_t*)p);
    uint32_t sh = *(const uint16_t*)(p + 2);
    uint32_t sl = *(const uint32_t*)(p + 4);
    for (int s = 0; s < 8; s++) {
        int ls = (int)((sl >> (8 * (s / 2) + 4 * (s & 1))) & 0xF) |
                 (int)(((sh >> (2 * s)) & 3) << 4);
        float dl = d * (float)(ls - 32);
        const uint8_t* q = p + 16 + 16 * s;
        for (int j = 0; j < 16; j++) {
            y[s * 32 + j] = dl * (float)kIq4nlTest[q[j] & 0x0F];
            y[s * 32 + j + 16] = dl * (float)kIq4nlTest[q[j] >> 4];
        }
    }
}

static bool c_gemm_iq4xs_tiled(H& h) {
    const int M = 200, rows = 128, cols = 512;
    const int nblk = cols / 256;

    // binding 28 table: kvalues_iq4nl at tbl[288..291]
    {
        uint32_t lut[4] = {0, 0, 0, 0};
        memcpy(lut, kIq4nlTest, 16);
        h.wr(h.one, 288 * 4, lut, sizeof(lut));
    }

    std::vector<uint8_t> blob((size_t)rows * nblk * 144);
    std::vector<float> refw((size_t)rows * cols);
    std::vector<float> seg(256);
    for (int r = 0; r < rows; r++) {
        for (int b = 0; b < nblk; b++) {
            uint8_t* p = blob.data() + ((size_t)r * nblk + b) * 144;
            uint16_t d = float_to_half(0.004f + (float)(h.rnd() % 100) / 100000.0f);
            uint16_t sh = (uint16_t)h.rnd();
            uint32_t sl = h.rnd();
            memcpy(p, &d, 2);
            memcpy(p + 2, &sh, 2);
            memcpy(p + 4, &sl, 4);
            for (int j = 0; j < 128; j++) p[16 + j] = (uint8_t)h.rnd();
            deq_iq4xs_block(p, seg.data());
            memcpy(refw.data() + (size_t)r * cols + (size_t)b * 256, seg.data(), 256 * 4);
        }
    }
    h.wr(h.wq, 0, blob.data(), blob.size());

    std::vector<float> x((size_t)M * cols);
    for (auto& v : x) v = h.rndf();
    std::vector<double> xq;
    h.feed_act_q8(x, xq);   // aq int8 + asc f16, exactly the prefill input

    uint32_t d[16] = {0};
    d[4] = (uint32_t)M;
    h.wr(h.dyn, 0, d, sizeof(d));

    PC pc{};
    pc.u[0] = 0;      // wq_off (uvec4)
    pc.u[1] = A_OUT;  // out_off
    pc.u[2] = cols;
    pc.u[3] = rows;
    pc.u[4] = rows;   // ostride
    VkPipeline p = h.pipe("gemm_iq4xs_tiled");
    const uint32_t gx = (M + 127) / 128, gy = rows / 64;
    if (getenv("AULTRAI_VK_TILED_DEBUG")) {
        PC dd = pc;
        dd.u[1] = A_TMP;
        dd.u[5] = 0xB4DBu;
        std::vector<float> sent(14000, -12345.0f);
        h.set_act(A_TMP, sent.data(), sent.size());
        h.dispatch(p, gx, gy, 1, dd);
        auto dump = h.get_act(A_TMP, 14000);
        // Raw shared layout: sA[i], i = row*KP + k, KP=72 (k 0..63 used).
        int nbada = 0, nsent = 0, first_a = -1, first_sent = -1;
        double ma = 0;
        for (int i = 0; i < 128 * 72; i++) {
            int r = i / 72, k = i % 72;
            if (k >= 64) continue;  // padding
            if (dump[i] == -12345.0f) { nsent++; if (first_sent < 0) first_sent = i; continue; }
            double e = fabs((double)dump[i] - xq[(size_t)r * cols + k]);
            if (e > ma) ma = e;
            if (e > 0.01 && nbada++ < 6)
                printf("{\"m\":\"vk.gemm_iq4xs_tiled.badA\",\"i\":%d,\"r\":%d,\"k\":%d,"
                       "\"dump\":%.6g,\"cpu\":%.6g}\n", i, r, k, dump[i],
                       xq[(size_t)r * cols + k]);
        }
        int nbadb = 0, nsentb = 0, first_b = -1;
        double mb = 0;
        for (int i = 0; i < 64 * 72; i++) {
            int r = i / 72, k = i % 72;
            if (k >= 64) continue;
            int o = 128 * 72 + i;
            if (dump[o] == -12345.0f) { nsentb++; if (first_b < 0) first_b = o; continue; }
            double e = fabs((double)dump[o] - (double)refw[(size_t)r * cols + k]);
            if (e > mb) mb = e;
            if (e > 0.01 && nbadb++ < 6)
                printf("{\"m\":\"vk.gemm_iq4xs_tiled.badB\",\"i\":%d,\"r\":%d,\"k\":%d,"
                       "\"dump\":%.6g,\"cpu\":%.6g}\n", i, r, k, dump[o],
                       refw[(size_t)r * cols + k]);
        }
        printf("{\"m\":\"vk.gemm_iq4xs_tiled.stage\",\"a_max\":%.3e,\"a_bad\":%d,"
               "\"a_sentinel\":%d,\"a_first_sent\":%d,\"b_max\":%.3e,\"b_bad\":%d,"
               "\"b_sentinel\":%d,\"b_first_sent\":%d,\"dumpA0\":%.6g,\"cpuA0\":%.6g,"
               "\"dumpA72\":%.6g,\"cpuA72\":%.6g}\n",
               ma, nbada, nsent, first_sent, mb, nbadb, nsentb, first_b, dump[0], xq[0],
               dump[72], xq[512]);
        fflush(stdout);
    }
    h.dispatch(p, gx, gy, 1, pc);

    auto got = h.get_act(A_OUT, (size_t)rows * M);
    std::vector<double> ref((size_t)rows * M);
    for (int t = 0; t < M; t++)
        for (int r = 0; r < rows; r++) {
            const float* w = refw.data() + (size_t)r * cols;
            const double* a = xq.data() + (size_t)t * cols;
            double acc = 0;
            for (int k = 0; k < cols; k++) acc += (double)w[k] * a[k];
            ref[(size_t)t * rows + r] = acc;
        }
    // Differential against the shipping dp4a kernel on the same bytes: if the
    // two disagree the tiled kernel's staging/layout is wrong, not the reference.
    {
        PC q{};
        q.u[0] = 0; q.u[1] = A_TMP; q.u[2] = cols; q.u[3] = rows; q.u[4] = rows;
        VkPipeline pl = h.pipe("gemm_iq4xs");
        for (uint32_t t0 = 0; t0 < (uint32_t)M; t0 += 32) {
            q.u[5] = t0;
            h.dispatch(pl, (rows + 7) / 8, 1, 1, q);
        }
        auto gold = h.get_act(A_TMP, (size_t)rows * M);
        bool agree = h.cmp_f("gemm_iq4xs_tiled_vs_legacy", got.data(), gold.data(),
                             gold.size(), 2e-2, 1e-2);
        h.cmp("gemm_iq4xs_legacy_vs_ref", gold.data(), ref.data(), ref.size(), 2e-2, 1e-2);
        if (!agree) {
            size_t bad = 0;
            for (size_t i = 0; i < gold.size(); i++)
                if (fabs((double)gold[i] - (double)got[i]) >
                    1e-2 + 2e-2 * fabs((double)gold[i]))
                    bad++;
            printf("{\"m\":\"vk.gemm_iq4xs_tiled.diff\",\"bad\":%zu,\"n\":%zu,"
                   "\"got0\":%.6g,\"gold0\":%.6g}\n", bad, gold.size(), got[0], gold[0]);
        }
    }
    // f16 weights + f16 activation staging, same band as the other f16 arms.
    bool ok = h.cmp("gemm_iq4xs_tiled", got.data(), ref.data(), ref.size(), 2e-2, 1e-2);

    double ns = h.bench(p, gx, gy, 1, pc, h.iters);
    h.report("gemm_iq4xs_tiled", ok, ns,
             (double)rows * cols * 144.0 / 256 + (double)x.size() * 4 +
                 (double)ref.size() * 4);
    return ok;
}

VK_REGISTER_CASE("gemm_iq4xs_tiled", c_gemm_iq4xs_tiled);

}  // namespace aul
