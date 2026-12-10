// VK microtest: attn_prefill3 (GQA-16 tiled prefill attention).
//
// Synthetic MiniCPM5 shape: 32 Q heads / 2 KV heads / head_dim 128, so the
// group is 16 Q heads per KV head. Q and K are fed as already-post-RoPE
// values (the kernel never rotates); the reference therefore consumes the
// same arrays directly. Cases cover the causal mask (p <= pos), GQA
// broadcasting, a sliding window, the learned sink (a zero-valued virtual
// key), and long KV streams that cross Bc=32 tile boundaries and end in a
// partial tile.
//
// Tolerance: max abs <= 2e-3 and max rel <= 1e-3 vs the f64 CPU reference.
// Byte-identical is not expected (online softmax order differs from the
// two-pass reference); the actual max abs/rel errors are printed per case.
#include "vk_harness.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace aul {

// Fill every kv head's first `nrows` positions of [layer][kvh][ctx][hd] with
// deterministic random f16 values; K and V get independent values so a
// K/V mix-up is visible. Also returns the exact f16-decoded floats the GPU
// will read.
static void fill_kv16(H& h, int layer, int nkv, int ctx, int hd, int nrows,
                      std::vector<float>& kf, std::vector<float>& vf) {
    const size_t total = (size_t)nkv * ctx * hd;
    std::vector<uint16_t> kh(total, 0), vh(total, 0);
    kf.assign(total, 0.0f);
    vf.assign(total, 0.0f);
    for (int kv = 0; kv < nkv; kv++)
        for (int p = 0; p < nrows; p++)
            for (int d = 0; d < hd; d++) {
                const uint16_t k16 = float_to_half(h.rndf());
                const uint16_t v16 = float_to_half(h.rndf());
                const size_t i = ((size_t)kv * ctx + p) * hd + d;
                kh[i] = k16;
                vh[i] = v16;
                kf[i] = half_to_float(k16);
                vf[i] = half_to_float(v16);
            }
    const size_t byteoff = (size_t)layer * total * 2;
    h.wr(h.kc, byteoff, kh.data(), total * 2);
    h.wr(h.vc, byteoff, vh.data(), total * 2);
}

static bool run_attn_prefill3(H& h, const char* name, int pos0, int M, int ctx,
                              uint32_t window, bool sink) {
    const int nh = 32, nkv = 2, hd = 128, layer = 0, group = nh / nkv;
    uint32_t d[16] = {0};
    d[0] = (uint32_t)pos0;
    d[4] = (uint32_t)M;
    h.wr(h.dyn, 0, d, sizeof(d));

    std::vector<float> kf, vf;
    fill_kv16(h, layer, nkv, ctx, hd, pos0 + M, kf, vf);

    const int qstride = (nh + 2 * nkv) * hd;
    std::vector<float> q((size_t)M * qstride);
    for (auto& v : q) v = h.rndf();  // post-RoPE Q: the kernel reads it as-is
    h.set_act(A_Q, q.data(), q.size());

    std::vector<float> sinkv((size_t)nh);
    for (auto& v : sinkv) v = h.rndf() * 4.0f;
    if (sink) h.wr(h.wf, 0, sinkv.data(), sinkv.size() * 4);

    PC pc{};
    pc.u[0] = A_Q;
    pc.u[1] = A_ATT;
    pc.u[2] = layer;
    pc.u[3] = nh;
    pc.u[4] = nkv;
    pc.u[5] = hd;
    pc.u[6] = ctx;
    pc.u[7] = 0;  // fused QKV rows
    pc.u[8] = sink ? 0u : 0xFFFFFFFFu;
    pc.u[9] = window;
    pc.u[10] = 0;
    pc.u[11] = 0;

    VkPipeline p = h.pipe("attn_prefill3");
    const uint32_t gx = (uint32_t)((M + 1) / 2) * (uint32_t)nkv;
    h.dispatch(p, gx, 1, 1, pc);
    const auto got = h.get_act(A_ATT, (size_t)M * nh * hd);

    // f64 reference: causal + window + optional zero-valued sink key.
    std::vector<double> ref((size_t)M * nh * hd);
    const double scale = 1.0 / std::sqrt((double)hd);
    for (int t = 0; t < M; t++)
        for (int hh = 0; hh < nh; hh++) {
            const int kvh = hh / group;
            const float* k0 = kf.data() + (size_t)kvh * ctx * hd;
            const float* v0 = vf.data() + (size_t)kvh * ctx * hd;
            const int nkvt = pos0 + t + 1;
            const int pp0 = (window && (uint32_t)nkvt > window)
                                ? nkvt - (int)window
                                : 0;
            std::vector<double> sc((size_t)nkvt);
            double mx = sink ? sinkv[(size_t)hh] : -3.0e38;
            for (int pp = pp0; pp < nkvt; pp++) {
                double s = 0;
                for (int dd = 0; dd < hd; dd++)
                    s += (double)q[(size_t)t * qstride + hh * hd + dd] *
                         (double)k0[(size_t)pp * hd + dd];
                sc[(size_t)pp] = s * scale;
                mx = std::max(mx, sc[(size_t)pp]);
            }
            double sum = sink ? std::exp((double)sinkv[(size_t)hh] - mx) : 0.0;
            for (int pp = pp0; pp < nkvt; pp++) {
                sc[(size_t)pp] = std::exp(sc[(size_t)pp] - mx);
                sum += sc[(size_t)pp];
            }
            for (int dd = 0; dd < hd; dd++) {
                double acc = 0;
                for (int pp = pp0; pp < nkvt; pp++)
                    acc += sc[(size_t)pp] * (double)v0[(size_t)pp * hd + dd];
                ref[((size_t)t * nh + hh) * hd + dd] = acc / sum;
            }
        }

    const double tolabs = 2e-3, tolrel = 1e-3;
    double maxabs = 0, maxrel = 0;
    size_t bad = 0, first = 0;
    for (size_t i = 0; i < ref.size(); i++) {
        const double e = std::fabs((double)got[i] - ref[i]);
        maxabs = std::max(maxabs, e);
        if (std::fabs(ref[i]) > 1e-6) maxrel = std::max(maxrel, e / std::fabs(ref[i]));
        const double lim = tolabs + tolrel * std::fabs(ref[i]);
        if (got[i] != got[i] || e > lim) {
            if (bad == 0) first = i;
            bad++;
        }
    }
    printf("{\"m\":\"vk.%s.err\",\"maxabs\":%.3g,\"maxrel\":%.3g,\"tolabs\":%.0e,"
           "\"tolrel\":%.0e,\"nbad\":%zu}\n",
           name, maxabs, maxrel, tolabs, tolrel, bad);
    if (bad)
        printf("{\"m\":\"vk.%s.MISMATCH\",\"first\":%zu,\"got\":%.6g,\"ref\":%.6g}\n",
               name, first, got[first], ref[first]);
    fflush(stdout);

    const double ns = h.bench(p, gx, 1, 1, pc, h.iters);
    h.report(name, bad == 0, ns, (double)M * nh * hd * 4 * 2);
    return bad == 0;
}

// Optional raw-output dump for manual version-to-version diffs:
// AULTRAI_VK_DUMP=<prefix> writes <prefix>.<case>.bin (f32 LE).
static void maybe_dump(const char* name, const std::vector<float>& v) {
    const char* prefix = getenv("AULTRAI_VK_DUMP");
    if (!prefix || !*prefix) return;
    char path[512];
    snprintf(path, sizeof path, "%s.%s.bin", prefix, name);
    if (FILE* f = fopen(path, "wb")) {
        fwrite(v.data(), sizeof(float), v.size(), f);
        fclose(f);
    }
}

// Production-shaped bench: M=512 chunk, 32 Q / 2 KV heads, hd 128. The reference
// is the independent one-warp-per-head `attn_prefill` kernel (two-pass softmax,
// same contract), so a K/V or mask regression shows up at the real shape that
// the small f64 cases cannot cover.
static bool run_attn_prefill3_prod(H& h, const char* name, int pos0, int M,
                                   int ctx) {
    const int nh = 32, nkv = 2, hd = 128, layer = 0;
    uint32_t d[16] = {0};
    d[0] = (uint32_t)pos0;
    d[4] = (uint32_t)M;
    h.wr(h.dyn, 0, d, sizeof(d));

    std::vector<float> kf, vf;
    fill_kv16(h, layer, nkv, ctx, hd, pos0 + M, kf, vf);

    const int qstride = (nh + 2 * nkv) * hd;
    std::vector<float> q((size_t)M * qstride);
    for (auto& v : q) v = h.rndf();
    h.set_act(A_Q, q.data(), q.size());

    PC pc{};
    pc.u[0] = A_Q;
    pc.u[1] = A_ATT;
    pc.u[2] = layer;
    pc.u[3] = nh;
    pc.u[4] = nkv;
    pc.u[5] = hd;
    pc.u[6] = ctx;
    pc.u[7] = 0;
    pc.u[8] = 0xFFFFFFFFu;  // no sink
    pc.u[9] = 0;            // full causal

    // Reference kernel first (fills A_ATT), then the tiled kernel on the same Q/K/V.
    h.dispatch(h.pipe("attn_prefill"), (uint32_t)M * nh, 1, 1, pc);
    const auto ref = h.get_act(A_ATT, (size_t)M * nh * hd);

    const uint32_t gx = (uint32_t)((M + 1) / 2) * (uint32_t)nkv;
    VkPipeline p = h.pipe("attn_prefill3");
    h.dispatch(p, gx, 1, 1, pc);
    const auto got = h.get_act(A_ATT, (size_t)M * nh * hd);
    maybe_dump(name, got);

    double maxabs = 0, maxrel = 0;
    size_t bad = 0;
    const double tolabs = 3e-3, tolrel = 1e-3;
    for (size_t i = 0; i < ref.size(); i++) {
        const double e = std::fabs((double)got[i] - ref[i]);
        maxabs = std::max(maxabs, e);
        if (std::fabs(ref[i]) > 1e-6) maxrel = std::max(maxrel, e / std::fabs(ref[i]));
        const double lim = tolabs + tolrel * std::fabs(ref[i]);
        if (got[i] != got[i] || e > lim) bad++;
    }
    printf("{\"m\":\"vk.%s.err\",\"maxabs\":%.3g,\"maxrel\":%.3g,"
           "\"nbad\":%zu}\n", name, maxabs, maxrel, bad);
    fflush(stdout);

    const double ns = h.bench(p, gx, 1, 1, pc, h.iters);
    h.report(name, bad == 0, ns, (double)M * nh * hd * 4 * 2);
    return bad == 0;
}

// One registered case runs all three shapes so the filter "attn_prefill3"
// exercises the whole contract.
static bool c_attn_prefill3(H& h) {
    bool ok = true;
    ok &= run_attn_prefill3(h, "attn_prefill3_pos0", 0, 8, 64, 0u, false);
    ok &= run_attn_prefill3(h, "attn_prefill3_pos32_win", 32, 8, 128, 8u, false);
    ok &= run_attn_prefill3(h, "attn_prefill3_long_sink", 2000, 8, 2048, 0u, true);
    ok &= run_attn_prefill3_prod(h, "attn_prefill3_prod512", 0, 512, 512);
    ok &= run_attn_prefill3_prod(h, "attn_prefill3_prod2k", 1024, 512, 2048);
    // M=1 decode shape: the AULTRAI_ATTN_M1_SHAPE16 arm dispatches Br=2 with a
    // single active row (grid = 2) and must match attn_prefill exactly enough.
    ok &= run_attn_prefill3_prod(h, "attn_prefill3_prod_m1", 2000, 1, 2048);
    return ok;
}

VK_REGISTER_CASE("attn_prefill3", c_attn_prefill3);

}  // namespace aul
