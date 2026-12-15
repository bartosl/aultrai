// VK microtests for the decode optimization kernels:
//   post_rms_q8  - fused sandwich post-norm + residual + next RMSNorm + Q8_0
//   swiglu_q8    - fused SwiGLU + Q8_0 quantizer (byte-identical q8 payload)
//   gemv_iq2xxs_c66 - compact 66 B/block IQ2_XXS mat-vec (16-lane mapping)
//   gemv_q5k_r4  - 4-rows-per-warp Q5_K mat-vec (shared activations)
#include "vk_harness.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace aul {
namespace {

// ---- post_rms_q8 -----------------------------------------------------------
static bool c_post_rms_q8(H& h) {
    const int n = 2048;
    const float eps_post = 1e-8f, eps_next = 1e-5f;
    std::vector<float> x(n), res(n), postw(n), nextw(n);
    for (int i = 0; i < n; i++) {
        x[i] = h.rndf();
        res[i] = h.rndf();
        postw[i] = h.rndpos();
        nextw[i] = h.rndpos();
    }
    h.set_act(A_X, x.data(), n);
    h.set_act(A_RES, res.data(), n);
    h.wr(h.wf, 0, postw.data(), (size_t)n * 4);
    h.wr(h.wf, (size_t)n * 4, nextw.data(), (size_t)n * 4);

    PC pc{};
    pc.u[0] = A_RES;
    pc.u[1] = 0;       // post_w
    memcpy(&pc.u[2], &eps_post, 4);
    pc.u[3] = (uint32_t)n; // next_w
    memcpy(&pc.u[4], &eps_next, 4);
    pc.u[5] = (uint32_t)n;
    pc.u[6] = A_X;
    pc.u[7] = A_XB;
    h.dispatch(h.pipe("post_rms_q8"), 1, 1, 1, pc);

    auto xb = h.get_act(A_XB, n);
    auto xnew = h.get_act(A_X, n);
    double ss = 0;
    for (int i = 0; i < n; i++) ss += (double)res[i] * res[i];
    float rp = 1.0f / std::sqrt((float)(ss / n) + eps_post);
    std::vector<double> xn(n), xbr(n);
    double ss2 = 0;
    for (int i = 0; i < n; i++) {
        xn[i] = (double)x[i] + (double)res[i] * rp * postw[i];
        ss2 += xn[i] * xn[i];
    }
    float rn = 1.0f / std::sqrt((float)(ss2 / n) + eps_next);
    for (int i = 0; i < n; i++) xbr[i] = xn[i] * rn * nextw[i];
    bool ok = h.cmp("post_rms_q8.xb", xb.data(), xbr.data(), n, 2e-5, 2e-6);
    ok = h.cmp("post_rms_q8.x", xnew.data(), xn.data(), n, 2e-5, 2e-6) && ok;

    // q8 payload must be byte-identical to quantize_q8_0 on the same XB.
    std::vector<int8_t> aq_f(n);
    std::vector<uint16_t> asc_f(n / 32);
    std::vector<int32_t> asum_f(n / 16);
    h.rd(h.aq, 0, aq_f.data(), n);
    h.rd(h.asc, 0, asc_f.data(), asc_f.size() * 2);
    h.rd(h.asum, 0, asum_f.data(), asum_f.size() * 4);
    PC q{};
    q.u[0] = A_XB;
    q.u[3] = (uint32_t)n;
    h.dispatch(h.pipe("quantize_q8_0"), (uint32_t)(n / 64), 1, 1, q);
    std::vector<int8_t> aq_c(n);
    std::vector<uint16_t> asc_c(n / 32);
    std::vector<int32_t> asum_c(n / 16);
    h.rd(h.aq, 0, aq_c.data(), n);
    h.rd(h.asc, 0, asc_c.data(), asc_c.size() * 2);
    h.rd(h.asum, 0, asum_c.data(), asum_c.size() * 4);
    ok = h.cmp_exact("post_rms_q8.aq", aq_f.data(), aq_c.data(), n) && ok;
    ok = h.cmp_exact("post_rms_q8.asc", asc_f.data(), asc_c.data(), asc_f.size() * 2) && ok;
    ok = h.cmp_exact("post_rms_q8.asum", asum_f.data(), asum_c.data(), asum_f.size() * 4) && ok;
    double ns = h.bench(h.pipe("post_rms_q8"), 1, 1, 1, pc, h.iters);
    h.report("post_rms_q8", ok, ns, (double)n * 4 * 5 + n);
    return ok;
}

// ---- swiglu_q8 -------------------------------------------------------------
static bool c_swiglu_q8(H& h) {
    const int n = 1024;
    std::vector<float> g(n), u(n);
    for (int i = 0; i < n; i++) { g[i] = h.rndf() * 3.0f; u[i] = h.rndf(); }
    h.set_act(A_ML, g.data(), n);
    h.set_act(A_UP, u.data(), n);
    PC pc{};
    pc.u[0] = A_ML;
    pc.u[1] = A_UP;
    pc.u[2] = (uint32_t)n;
    pc.u[3] = 0; pc.u[4] = 0; pc.u[5] = 0;
    h.dispatch(h.pipe("swiglu_q8"), (uint32_t)(n / 64), 1, 1, pc);
    auto fused = h.get_act(A_ML, n);
    std::vector<int8_t> aq_f(n);
    std::vector<uint16_t> asc_f(n / 32);
    std::vector<int32_t> asum_f(n / 16);
    h.rd(h.aq, 0, aq_f.data(), n);
    h.rd(h.asc, 0, asc_f.data(), asc_f.size() * 2);
    h.rd(h.asum, 0, asum_f.data(), asum_f.size() * 4);
    std::vector<float> ref(n);
    for (int i = 0; i < n; i++) ref[i] = g[i] / (1.0f + expf(-g[i])) * u[i];
    bool ok = h.cmp_f("swiglu_q8.out", fused.data(), ref.data(), n, 2e-5, 2e-6);

    // reference chain: swiglu_batch + quantize_q8_0 on the same inputs.
    h.set_act(A_ML, g.data(), n);
    h.set_act(A_UP, u.data(), n);
    uint32_t d[16] = {0};
    d[4] = 1;
    h.wr(h.dyn, 0, d, sizeof(d));
    PC sb{};
    sb.u[0] = A_ML; sb.u[1] = A_UP; sb.u[2] = (uint32_t)n; sb.u[3] = (uint32_t)n;
    sb.u[4] = (uint32_t)n;
    h.dispatch(h.pipe("swiglu_batch"), (uint32_t)((n + 255) / 256), 1, 1, sb);
    PC q{};
    q.u[0] = A_ML; q.u[3] = (uint32_t)n;
    h.dispatch(h.pipe("quantize_q8_0"), (uint32_t)(n / 64), 1, 1, q);
    std::vector<int8_t> aq_c(n);
    std::vector<uint16_t> asc_c(n / 32);
    std::vector<int32_t> asum_c(n / 16);
    h.rd(h.aq, 0, aq_c.data(), n);
    h.rd(h.asc, 0, asc_c.data(), asc_c.size() * 2);
    h.rd(h.asum, 0, asum_c.data(), asum_c.size() * 4);
    ok = h.cmp_exact("swiglu_q8.aq", aq_f.data(), aq_c.data(), n) && ok;
    ok = h.cmp_exact("swiglu_q8.asc", asc_f.data(), asc_c.data(), asc_f.size() * 2) && ok;
    ok = h.cmp_exact("swiglu_q8.asum", asum_f.data(), asum_c.data(), asum_f.size() * 4) && ok;
    double ns = h.bench(h.pipe("swiglu_q8"), (uint32_t)(n / 64), 1, 1, pc, h.iters);
    h.report("swiglu_q8", ok, ns, (double)n * 4 * 3 + n);
    return ok;
}

// ---- compact IQ2_XXS layout fixture ---------------------------------------
struct Iq2Tables {
    std::vector<uint32_t> words; // 8192 u32, binding 28
    uint8_t gbytes[256][8];
    uint8_t sbytes[128];
};

static Iq2Tables make_iq2_tables() {
    Iq2Tables t;
    t.words.assign(8192, 0);
    for (int i = 0; i < 256; i++) {
        uint32_t w0 = 0, w1 = 0;
        for (int k = 0; k < 8; k++) {
            // positive odd 1..127, the property SWAR negation relies on
            uint8_t v = (uint8_t)(1 + 2 * ((i * 13 + k * 7) % 63));
            t.gbytes[i][k] = v;
            if (k < 4) w0 |= (uint32_t)v << (8 * k);
            else w1 |= (uint32_t)v << (8 * (k - 4));
        }
        t.words[292 + 2 * i] = w0;
        t.words[293 + 2 * i] = w1;
    }
    for (int i = 0; i < 128; i++) {
        uint8_t v = (uint8_t)((i * 37 + 11) & 0xFF);
        t.sbytes[i] = v;
        uint32_t sh = 8u * (uint32_t)(i & 3);
        t.words[256 + (i >> 2)] |= (uint32_t)v << sh;
    }
    return t;
}

static bool c_iq2xxs_c66(H& h) {
    const int rows = 33, cols = 512, nblk = cols / 256;
    Iq2Tables T = make_iq2_tables();
    h.wr(h.one, 0, T.words.data(), T.words.size() * 4);
    const uint64_t wq_byte = 65536;
    std::vector<uint8_t> wq((size_t)rows * nblk * 64, 0);
    std::vector<uint16_t> ws((size_t)rows * nblk, 0);
    std::vector<float> refw((size_t)rows * cols, 0.0f);
    for (int r = 0; r < rows; r++) {
        for (int b = 0; b < nblk; b++) {
            const float d = 0.01f + 0.001f * (float)((r + b) % 5);
            const uint16_t dh = float_to_half(d);
            ws[(size_t)r * nblk + b] = dh;
            uint8_t* blk = wq.data() + ((size_t)r * nblk + b) * 64;
            for (int g = 0; g < 8; g++) {
                uint32_t gridw = 0, auxw = 0;
                const uint32_t scl = (uint32_t)((r + b + g) & 0xF);
                for (int l = 0; l < 4; l++) {
                    const uint32_t gi = (uint32_t)((r * 13 + b * 7 + g * 5 + l * 3) & 255);
                    const uint32_t si = (uint32_t)((r * 31 + b * 17 + g * 11 + l * 5) & 127);
                    gridw |= gi << (8 * l);
                    auxw |= si << (7 * l);
                    const float db = d * (0.5f + (float)scl) * 0.25f;
                    const uint8_t sb = T.sbytes[si];
                    for (int k = 0; k < 8; k++) {
                        int v = (int)T.gbytes[gi][k];
                        if (sb & (1u << k)) v = -v;
                        refw[(size_t)r * cols + (size_t)b * 256 + g * 32 + l * 8 + k] =
                            (float)v * db;
                    }
                }
                auxw |= scl << 28;
                memcpy(blk + g * 8, &gridw, 4);
                memcpy(blk + g * 8 + 4, &auxw, 4);
            }
        }
    }
    h.wr(h.wq, wq_byte, wq.data(), wq.size());
    h.wr(h.ws, 0, ws.data(), ws.size() * 2);
    std::vector<float> x((size_t)cols);
    for (auto& v : x) v = h.rndf();
    std::vector<double> xq;
    h.feed_act_q8(x, xq);
    std::vector<float> xqf(xq.begin(), xq.end());
    std::vector<double> ref(rows);
    ref_matvec(refw.data(), rows, cols, xqf.data(), ref.data());

    PC pc{};
    pc.u[0] = (uint32_t)(wq_byte / 16);
    pc.u[1] = A_OUT;
    pc.u[2] = (uint32_t)cols;
    pc.u[3] = (uint32_t)rows;
    pc.u[4] = 0;
    pc.u[5] = 0; // ws_off f16 units
    h.dispatch(h.pipe("gemv_iq2xxs_c66"), (uint32_t)((rows + 15) / 16), 1, 1, pc);
    auto got = h.get_act(A_OUT, rows);
    bool ok = h.cmp("gemv_iq2xxs_c66", got.data(), ref.data(), rows, 2e-3, 2e-4);
    double ns = h.bench(h.pipe("gemv_iq2xxs_c66"), (uint32_t)((rows + 15) / 16), 1, 1, pc, h.iters);
    h.report("gemv_iq2xxs_c66", ok, ns, (double)rows * nblk * 66 + cols);
    return ok;
}

// ---- Q5_K 4-rows-per-warp --------------------------------------------------
static bool c_q5k_r4(H& h) {
    const int rows = 37, cols = 512, nblk = cols / 256;
    const uint64_t wq_byte = 65536;
    std::vector<uint8_t> raw((size_t)rows * nblk * 176);
    for (size_t i = 0; i < raw.size(); i++) raw[i] = (uint8_t)((i * 73 + 19) & 0xFF);
    // make d/dmin small positive f16 so the dequantized weights stay sane
    for (int r = 0; r < rows; r++)
        for (int b = 0; b < nblk; b++) {
            uint16_t d = float_to_half(0.01f + 0.001f * (float)((r + b) % 4));
            uint16_t dm = float_to_half(0.005f);
            uint8_t* p = raw.data() + ((size_t)r * nblk + b) * 176;
            memcpy(p, &d, 2);
            memcpy(p + 2, &dm, 2);
        }
    h.wr(h.wq, wq_byte, raw.data(), raw.size());
    std::vector<float> refw((size_t)rows * cols);
    for (int r = 0; r < rows; r++)
        for (int b = 0; b < nblk; b++)
            dequant_blocks(13, raw.data() + ((size_t)r * nblk + b) * 176, 256,
                           refw.data() + (size_t)r * cols + (size_t)b * 256);
    std::vector<float> x((size_t)cols);
    for (auto& v : x) v = h.rndf();
    std::vector<double> xq;
    h.feed_act_q8(x, xq);
    std::vector<float> xqf(xq.begin(), xq.end());
    std::vector<double> ref(rows);
    ref_matvec(refw.data(), rows, cols, xqf.data(), ref.data());

    PC pc{};
    pc.u[0] = (uint32_t)(wq_byte / 16);
    pc.u[1] = A_OUT;
    pc.u[2] = (uint32_t)cols;
    pc.u[3] = (uint32_t)rows;
    pc.u[4] = 0;
    h.dispatch(h.pipe("gemv_q5k_r4"), (uint32_t)((rows + 15) / 16), 1, 1, pc);
    auto got = h.get_act(A_OUT, rows);
    bool ok = h.cmp("gemv_q5k_r4", got.data(), ref.data(), rows, 2e-3, 2e-4);
    double ns = h.bench(h.pipe("gemv_q5k_r4"), (uint32_t)((rows + 15) / 16), 1, 1, pc, h.iters);
    h.report("gemv_q5k_r4", ok, ns, (double)rows * nblk * 176 + cols);
    return ok;
}

}  // namespace

VK_REGISTER_CASE("post_rms_q8", c_post_rms_q8);
VK_REGISTER_CASE("swiglu_q8", c_swiglu_q8);
VK_REGISTER_CASE("gemv_iq2xxs_c66", c_iq2xxs_c66);
VK_REGISTER_CASE("gemv_q5k_r4", c_q5k_r4);

}  // namespace aul
