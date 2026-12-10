// VK microtests: attention family + the dense prefill matmul chain
// (q4k -> f16 rows -> coopmat hgemm), which together are the remaining
// prefill buckets after MoE ("pre gemm f16 cm" 494 ms, attn/ssm next).
#include "vk_harness.h"

namespace aul {

// fill kc/vc with f16 values from floats [layer][kvh][ctx][hd]
static void fill_cache(H& h, int layer, int nkv, int ctx, int hd, int nfill,
                       std::vector<float>& kvf) {
    size_t total = (size_t)nkv * ctx * hd;
    std::vector<uint16_t> f16(total);
    kvf.assign(total, 0.0f);
    for (size_t i = 0; i < total; i++) {
        float v = (i < (size_t)nfill) ? h.rndf() : 0.0f;
        kvf[i] = v;
        f16[i] = float_to_half(v);
    }
    size_t byteoff = (size_t)layer * total * 2;
    h.wr(h.kc, byteoff, f16.data(), total * 2);
    h.wr(h.vc, byteoff, f16.data(), total * 2);
}

// Fill every kvh's first `nrows` rows (rest of the [kvh][ctx][hd] cache zero);
// the reference uses the exact f16 values the kernel will read.
static void fill_cache_rows(H& h, int layer, int nkv, int ctx, int hd, int nrows,
                            std::vector<float>& kvf) {
    size_t total = (size_t)nkv * ctx * hd;
    std::vector<uint16_t> f16(total, 0);
    kvf.assign(total, 0.0f);
    for (int kv = 0; kv < nkv; kv++)
        for (int p = 0; p < nrows; p++)
            for (int d = 0; d < hd; d++) {
                uint16_t hv = float_to_half(h.rndf());
                size_t i = ((size_t)kv * ctx + p) * hd + d;
                f16[i] = hv;
                kvf[i] = half_to_float(hv);
            }
    size_t byteoff = (size_t)layer * total * 2;
    h.wr(h.kc, byteoff, f16.data(), total * 2);
    h.wr(h.vc, byteoff, f16.data(), total * 2);
}

// one-query-token GQA attention vs CPU float mirror. The kernel streams the
// KV range in 4096-key chunks; seq > 4096 is the shared-memory-overflow
// regression (8192/16384 must match the CPU reference, not just not crash).
static bool decode_case(H& h, int seq, const char* name, uint32_t window = 0,
                        bool sink = false, int hd = 128) {
    const int nh = 8, nkv = 2, layer = 0;
    const int ctx = seq;  // smallest allocation that holds n_kv rows
    uint32_t d[16] = {0};
    d[1] = seq;
    h.wr(h.dyn, 0, d, sizeof(d));
    std::vector<float> kvf;
    fill_cache_rows(h, layer, nkv, ctx, hd, seq, kvf);
    std::vector<float> q((size_t)nh * hd);
    for (auto& v : q) v = h.rndf();
    h.set_act(A_Q, q.data(), q.size());
    std::vector<float> sinkv((size_t)nh);
    for (auto& v : sinkv) v = h.rndf() * 4.0f;
    if (sink) h.wr(h.wf, 0, sinkv.data(), sinkv.size() * 4);
    PC pc{};
    pc.u[0] = A_Q; pc.u[1] = A_ATT; pc.u[2] = layer; pc.u[3] = nh; pc.u[4] = nkv;
    pc.u[5] = hd; pc.u[6] = ctx;
    pc.u[8] = sink ? 0u : 0xFFFFFFFFu;
    pc.u[9] = window;
    VkPipeline p = h.pipe("attn_decode");
    h.dispatch(p, nh, 1, 1, pc);
    auto got = h.get_act(A_ATT, (size_t)nh * hd);
    // CPU: standard GQA softmax(QK^T/sqrt d)V over kvf rows, with the optional
    // learned sink as an extra zero-valued key and the sliding-window p0.
    std::vector<float> ref((size_t)nh * hd);
    const float scale = 1.0f / sqrtf((float)hd);
    const int pp0 = (window && (uint32_t)seq > window) ? seq - (int)window : 0;
    for (int hh = 0; hh < nh; hh++) {
        int kvh = hh / (nh / nkv);
        const float* k0 = kvf.data() + (size_t)kvh * ctx * hd;
        const float* v0 = k0;  // same fill for kc and vc
        std::vector<float> sc(seq);
        float mx = sink ? sinkv[(size_t)hh] : -3e38f;
        for (int pp = pp0; pp < seq; pp++) {
            float s = 0;
            for (int dd = 0; dd < hd; dd++) s += q[(size_t)hh * hd + dd] * k0[(size_t)pp * hd + dd];
            sc[pp] = s * scale;
            mx = std::max(mx, sc[pp]);
        }
        double sum = sink ? expf(sinkv[(size_t)hh] - mx) : 0.0;
        for (int pp = pp0; pp < seq; pp++) { sc[pp] = expf(sc[pp] - mx); sum += sc[pp]; }
        for (int dd = 0; dd < hd; dd++) {
            double acc = 0;
            for (int pp = pp0; pp < seq; pp++) acc += (double)sc[pp] * v0[(size_t)pp * hd + dd];
            ref[(size_t)hh * hd + dd] = (float)(acc / sum);
        }
    }
    bool ok = h.cmp_f(name, got.data(), ref.data(), ref.size(), 5e-4, 5e-5);
    double ns = h.bench(p, nh, 1, 1, pc, h.iters);
    int used = pp0 == 0 ? seq : std::min(seq, (int)window);
    h.report(name, ok, ns, (double)used * hd * 2 * 2 * nkv);
    return ok;
}

static bool c_attn_decode(H& h) { return decode_case(h, 300, "attn_decode"); }
static bool c_attn_decode_8192(H& h) { return decode_case(h, 8192, "attn_decode_8192"); }
static bool c_attn_decode_16384(H& h) { return decode_case(h, 16384, "attn_decode_16384"); }
// chunked path + sliding window (p0 inside the first chunk) + learned sink
static bool c_attn_decode_win16k(H& h) {
    return decode_case(h, 16384, "attn_decode_win16k", 2048u, true);
}
// production-wide head_dim (qwen35/qwen4): 4 accumulators, 2 segments per lane
static bool c_attn_decode_hd256_16k(H& h) {
    return decode_case(h, 16384, "attn_decode_hd256_16k", 0u, false, 256);
}

// causal prefill (legacy attn_prefill): M rows, row t attends 0..pos0+t
static bool prefill_attn_case(H& h, const char* spv, const char* name, int nh, int nkv,
                              int hd, int M) {
    const int ctx = 512, layer = 0, pos0 = 5;
    int group = nh / nkv;
    uint32_t d[16] = {0};
    d[0] = pos0; d[4] = M;
    h.wr(h.dyn, 0, d, sizeof(d));
    std::vector<float> kvf;
    fill_cache(h, layer, nkv, ctx, hd, (pos0 + M) * hd, kvf);
    // fused-qkv layout: row t at A_Q + t*(nh+2*nkv)*hd, q head at h*hd
    int qstride = (nh + 2 * nkv) * hd;
    std::vector<float> q((size_t)M * qstride);
    for (auto& v : q) v = h.rndf();
    h.set_act(A_Q, q.data(), q.size());
    PC pc{};
    pc.u[0] = A_Q; pc.u[1] = A_ATT; pc.u[2] = layer; pc.u[3] = nh; pc.u[4] = nkv;
    pc.u[5] = hd; pc.u[6] = ctx; pc.u[7] = 0;  // _d=0 -> fused stride
    pc.u[8] = 0xFFFFFFFFu;  // no learned sink: legacy path is a pure softmax
    VkPipeline p = h.pipe(spv);
    uint32_t gx = (uint32_t)M * nh;  // prefill rows×heads
    if (std::string(spv) == "attn_prefill2") gx = (uint32_t)M * nkv;  // rows×kvh
    h.dispatch(p, gx, 1, 1, pc);
    auto got = h.get_act(A_ATT, (size_t)M * nh * hd);
    std::vector<float> ref((size_t)M * nh * hd);
    const float scale = 1.0f / sqrtf((float)hd);
    for (int t = 0; t < M; t++)
        for (int hh = 0; hh < nh; hh++) {
            int kvh = hh / group;
            const float* k0 = kvf.data() + (size_t)kvh * ctx * hd;
            int nkvt = pos0 + t + 1;
            std::vector<float> sc(nkvt);
            float mx = -3e38f;
            for (int pp = 0; pp < nkvt; pp++) {
                float s = 0;
                for (int dd = 0; dd < hd; dd++)
                    s += q[(size_t)t * qstride + hh * hd + dd] * k0[(size_t)pp * hd + dd];
                sc[pp] = s * scale;
                mx = std::max(mx, sc[pp]);
            }
            double sum = 0;
            for (float& v : sc) { v = expf(v - mx); sum += v; }
            for (int dd = 0; dd < hd; dd++) {
                double acc = 0;
                for (int pp = 0; pp < nkvt; pp++)
                    acc += (double)sc[pp] * k0[(size_t)pp * hd + dd];  // vc==kc
                ref[(size_t)t * nh * hd + hh * hd + dd] = (float)(acc / sum);
            }
        }
    // tolerance: the kernel folds scale into a per-lane partial and sums in a
    // subgroup tree (f32); softmax then amplifies 1-ulp score diffs ~0.1% at
    // small weights. Layout bugs would show O(1) error, so 2e-2 rel is safe.
    bool ok = h.cmp_f(name, got.data(), ref.data(), ref.size(), 2e-2, 5e-3);
    double ns = h.bench(p, gx, 1, 1, pc, h.iters);
    h.report(name, ok, ns, (double)M * nh * hd * 4 * 2);
    return ok;
}

static bool c_attn_prefill(H& h)  { return prefill_attn_case(h, "attn_prefill", "attn_prefill", 4, 2, 128, 3); }
static bool c_attn_prefill2(H& h) { return prefill_attn_case(h, "attn_prefill2", "attn_prefill2", 4, 2, 128, 3); }
static bool c_attn_prefill2_wide(H& h) { return prefill_attn_case(h, "attn_prefill2", "attn_prefill2_hd256", 2, 1, 256, 3); }

// attn_prefill past the old 4096-key score cap: the key range streams through
// bounded tiles with an online softmax, so n_kv > 4096 must not write past
// scores[] and must still match the CPU reference (these runs used to be UB).
static bool prefill_attn_long(H& h, const char* name, int nh, int nkv, int hd,
                              int seq) {
    const int ctx = seq, layer = 0, pos0 = seq - 1, M = 1;
    const int group = nh / nkv;
    uint32_t d[16] = {0};
    d[0] = (uint32_t)pos0; d[4] = (uint32_t)M;
    h.wr(h.dyn, 0, d, sizeof(d));
    std::vector<float> kvf;
    fill_cache_rows(h, layer, nkv, ctx, hd, seq, kvf);
    const int qstride = (nh + 2 * nkv) * hd;
    std::vector<float> q((size_t)M * qstride);
    for (auto& v : q) v = h.rndf();
    h.set_act(A_Q, q.data(), q.size());
    PC pc{};
    pc.u[0] = A_Q; pc.u[1] = A_ATT; pc.u[2] = layer; pc.u[3] = nh; pc.u[4] = nkv;
    pc.u[5] = hd; pc.u[6] = ctx; pc.u[7] = 0; pc.u[8] = 0xFFFFFFFFu;
    VkPipeline p = h.pipe("attn_prefill");
    h.dispatch(p, (uint32_t)M * nh, 1, 1, pc);
    auto got = h.get_act(A_ATT, (size_t)M * nh * hd);
    std::vector<double> ref((size_t)M * nh * hd);
    const double scale = 1.0 / std::sqrt((double)hd);
    for (int hh = 0; hh < nh; hh++) {
        const int kvh = hh / group;
        const float* k0 = kvf.data() + (size_t)kvh * ctx * hd;
        const float* v0 = k0;  // fill_cache_rows writes the same values to kc/vc
        std::vector<double> sc((size_t)seq);
        double mx = -3.0e38;
        for (int pp = 0; pp < seq; pp++) {
            double s = 0;
            for (int dd = 0; dd < hd; dd++)
                s += (double)q[(size_t)hh * hd + dd] * (double)k0[(size_t)pp * hd + dd];
            sc[(size_t)pp] = s * scale;
            mx = std::max(mx, sc[(size_t)pp]);
        }
        double sum = 0;
        for (int pp = 0; pp < seq; pp++) {
            sc[(size_t)pp] = std::exp(sc[(size_t)pp] - mx);
            sum += sc[(size_t)pp];
        }
        for (int dd = 0; dd < hd; dd++) {
            double acc = 0;
            for (int pp = 0; pp < seq; pp++)
                acc += sc[(size_t)pp] * (double)v0[(size_t)pp * hd + dd];
            ref[(size_t)hh * hd + dd] = acc / sum;
        }
    }
    const bool ok = h.cmp(name, got.data(), ref.data(), ref.size(), 2e-2, 5e-3);
    const double ns = h.bench(p, (uint32_t)M * nh, 1, 1, pc, h.iters);
    h.report(name, ok, ns, (double)seq * hd * 2 * 2 * nkv);
    return ok;
}

static bool c_attn_prefill_long(H& h) {
    // production MiniCPM5 shape (32 Q / 2 KV heads, hd 128), M=1 row; one full
    // tile pair and one partial last tile.
    bool ok = true;
    ok &= prefill_attn_long(h, "attn_prefill_long4353", 32, 2, 128, 4353);
    ok &= prefill_attn_long(h, "attn_prefill_long8192", 32, 2, 128, 8192);
    return ok;
}

// ---- the dense prefill matmul chain (production "pre q4k f16 + gemm f16 cm")
// q4k_to_f16_rows: repacked rows -> f16 scratch (binding 31), exact f16 of
// the CPU-dequantized values; then gemm_f16_cm (coopmat) over staged
// activations (af16 b30) + those weights vs double reference.
static bool c_dense_f16_chain(H& h) {
    const int rows = 128, cols = 1024, M = 64;
    std::vector<float> refw;
    h.put_q4k(rows, cols, refw);
    // stage activations: f16 of x (production q8_to_f16 path keeps int8
    // values; feed plain f16(x) - the gemm itself is what we measure/verify)
    std::vector<float> x((size_t)M * cols);
    for (auto& v : x) v = h.rndf();
    std::vector<uint16_t> a16((size_t)M * cols);
    for (size_t i = 0; i < a16.size(); i++) a16[i] = float_to_half(x[i]);
    h.wr(h.af16, 0, a16.data(), a16.size() * 2);
    uint32_t d[16] = {0};
    d[4] = M;
    h.wr(h.dyn, 0, d, sizeof(d));
    // step 1: dequant rows -> wscr (f16)
    PC dq{};
    dq.u[0] = 0;           // wq_off uvec4
    dq.u[1] = 0;           // ws_off (q4k scales in-block)
    dq.u[2] = cols;
    dq.u[3] = rows;
    dq.u[4] = 0;           // dst f16 offset in wscratch
    VkPipeline p_dq = h.pipe("q4k_to_f16_rows");
    uint32_t gx1 = ((cols / 256) + 7) / 8, gy1 = rows;
    h.dispatch(p_dq, gx1, gy1, 1, dq);
    std::vector<uint16_t> wgot((size_t)rows * cols);
    h.rd(h.wscr, 0, wgot.data(), wgot.size() * 2);
    bool ok = true;
    size_t bad = 0, first = (size_t)-1;
    for (size_t i = 0; i < wgot.size(); i++) {
        uint16_t want = float_to_half(refw[i]);
        if (wgot[i] != want) { if (first == (size_t)-1) first = i; bad++; }
    }
    if (bad) {
        printf("{\"m\":\"vk.q4k_to_f16_rows.MISMATCH\",\"nbad\":%zu,\"first\":%zu,\"got\":%u,"
               "\"want\":%u}\n", bad, first, wgot[first], float_to_half(refw[first]));
        ok = false; ;;
    } else ;;
    double ns1 = h.bench(p_dq, gx1, gy1, 1, dq, h.iters);
    h.report("q4k_to_f16_rows", ok, ns1, (double)rows * cols * (144.0 / 256 + 2));
    // step 2: coopmat f16 gemm over staged a/w
    PC g{};
    g.u[0] = 0;            // a_off f16 (af16)
    g.u[1] = 0;            // w_off f16 (wscratch)
    g.u[2] = A_OUT;        // out floats
    g.u[3] = cols;
    g.u[4] = rows;
    g.u[5] = rows;         // ostride
    VkPipeline p_g = h.pipe("gemm_f16_cm");
    uint32_t gx2 = (M + 63) / 64, gy2 = (rows + 63) / 64;
    h.dispatch(p_g, gx2, gy2, 1, g);
    auto got = h.get_act(A_OUT, (size_t)M * rows);
    std::vector<double> ref((size_t)M * rows);
    for (int t = 0; t < M; t++)
        for (int r = 0; r < rows; r++) {
            double acc = 0;
            for (int k = 0; k < cols; k++)
                acc += (double)half_to_float(a16[(size_t)t * cols + k]) *
                       (double)half_to_float(wgot[(size_t)r * cols + k]);
            ref[(size_t)t * rows + r] = acc;
        }
    bool ok2 = h.cmp("gemm_f16_cm", got.data(), ref.data(), ref.size(), 1e-3, 5e-3);
    double ns2 = h.bench(p_g, gx2, gy2, 1, g, h.iters);
    h.report("gemm_f16_cm", ok2, ns2, (double)rows * cols * 2 + (double)M * cols * 2 + (double)M * rows * 4);
    return ok && ok2;
}

// production-shape dense arm shootout (the 494+91 ms "gemm f16 cm / q4k f16"
// buckets): M=512 x rows=2048 x cols=2048. Correctness = 16 sampled (t,r)
// cells vs double reference over the GPU's own f16 operands (bit-comparable
// to the kernels); timing = full grids for cm (BM64) vs cm128 (BM128).
static bool c_dense_f16_scale(H& h) {
    const int rows = 2048, cols = 2048, M = 512;
    std::vector<float> refw;
    h.put_q4k(rows, cols, refw);                 // wq blob 2.36 MB
    std::vector<float> x((size_t)M * cols);
    for (auto& v : x) v = h.rndf();
    std::vector<uint16_t> a16((size_t)M * cols);
    for (size_t i = 0; i < a16.size(); i++) a16[i] = float_to_half(x[i]);
    h.wr(h.af16, 0, a16.data(), a16.size() * 2);
    uint32_t d[16] = {0};
    d[4] = M;
    h.wr(h.dyn, 0, d, sizeof(d));
    PC dq{};
    dq.u[2] = cols; dq.u[3] = rows;
    VkPipeline p_dq = h.pipe("q4k_to_f16_rows");
    uint32_t gx1 = ((cols / 256) + 7) / 8, gy1 = rows;
    h.dispatch(p_dq, gx1, gy1, 1, dq);
    std::vector<uint16_t> wgot((size_t)rows * cols);
    h.rd(h.wscr, 0, wgot.data(), wgot.size() * 2);
    double ns1 = h.bench(p_dq, gx1, gy1, 1, dq, h.iters);
    h.report("q4k_to_f16_rows_scale", true, ns1, (double)rows * cols * (144.0 / 256 + 2));

    bool ok = true;
    const int NS = 16;
    std::vector<uint16_t> gout;                  // reuse per arm
    static const struct { const char* spv; uint32_t bm, bn; } arms[] = {
        {"gemm_f16_cm", 64u, 64u}, {"gemm_f16_cm128", 128u, 64u}};
    for (int arm = 0; arm < 2 && ok; arm++) {
        const char* spv = arms[arm].spv;
        const uint32_t bm = arms[arm].bm;
        PC g{};
        g.u[2] = A_OUT; g.u[3] = cols; g.u[4] = rows; g.u[5] = rows;
        VkPipeline p = h.pipe(spv);
        uint32_t gx = (M + bm - 1) / bm, gy = (rows + arms[arm].bn - 1) / arms[arm].bn;
        h.dispatch(p, gx, gy, 1, g);
        auto got = h.get_act(A_OUT, (size_t)M * rows);
        for (int si = 0; si < NS && ok; si++) {
            int t = (si * 977 + arm * 31) % M, r = (si * 613 + 7) % rows;
            double acc = 0;
            for (int k = 0; k < cols; k++)
                acc += (double)half_to_float(a16[(size_t)t * cols + k]) *
                       (double)half_to_float(wgot[(size_t)r * cols + k]);
            double err = fabs((double)got[(size_t)t * rows + r] - acc);
            if (err > 1e-2 + 1e-3 * fabs(acc)) {
                printf("{\"m\":\"vk.%s.MISMATCH\",\"t\":%d,\"r\":%d,\"got\":%.6g,"
                       "\"ref\":%.6g}\n", spv, t, r, got[(size_t)t * rows + r], acc);
                ok = false;
            }
        }
        double ns = h.bench(p, gx, gy, 1, g, h.iters);
        char nm[64]; snprintf(nm, sizeof(nm), "%s_scale", spv);
        h.report(nm, ok, ns, (double)rows * cols * 2 + (double)M * cols * 2 + (double)M * rows * 4);
    }
    (void)gout;
    return ok;
}


// O1 ablation: names the dense limiter without RGP. Same fixtures as
// dense_f16_scale (M=512, rows=cols=2048); timing only, so the reference is
// not rechecked per arm (the full arm is verified by dense_f16_scale).
// mode bits: 1=no A load, 2=no weight load, 4=no MMA, 8=no trailing barrier.
static bool c_dense_abl(H& h) {
    const int rows = 2048, cols = 2048, M = 512;
    std::vector<float> refw;
    h.put_q4k(rows, cols, refw);
    std::vector<float> x((size_t)M * cols);
    for (auto& v : x) v = h.rndf();
    std::vector<uint16_t> a16((size_t)M * cols);
    for (size_t i = 0; i < a16.size(); i++) a16[i] = float_to_half(x[i]);
    h.wr(h.af16, 0, a16.data(), a16.size() * 2);
    uint32_t d[16] = {0};
    d[4] = M;
    h.wr(h.dyn, 0, d, sizeof(d));
    PC dq{};
    dq.u[2] = cols; dq.u[3] = rows;
    VkPipeline p_dq = h.pipe("q4k_to_f16_rows");
    h.dispatch(p_dq, ((cols / 256) + 7) / 8, rows, 1, dq);

    VkPipeline p = h.pipe("gemm_f16_cm_abl");
    const uint32_t gx = (M + 63) / 64, gy = (rows + 63) / 64;
    const double a_b = (double)M * cols * 2, b_b = (double)rows * cols * 2;
    struct { const char* nm; uint32_t mode; double bytes; } arms[] = {
        {"dense_abl_full", 0u, a_b + b_b},
        {"dense_abl_noA", 1u, b_b},
        {"dense_abl_noB", 2u, a_b},
        {"dense_abl_noAB", 3u, 0.0},
        {"dense_abl_noAB_noMMA", 7u, 0.0},
        {"dense_abl_full_nobar2", 8u, a_b + b_b},
        {"dense_abl_noB_nobar2", 10u, a_b},
    };
    for (auto& a : arms) {
        PC g{};
        g.u[2] = A_OUT; g.u[3] = cols; g.u[4] = rows; g.u[5] = rows; g.u[6] = a.mode;
        h.dispatch(p, gx, gy, 1, g);   // correctness: full/noA/noB/noAB only
        double ns = h.bench(p, gx, gy, 1, g, h.iters);
        h.report(a.nm, true, ns, a.bytes);
    }
    return true;
}

// O1 production-shape dense matrix (the five shapes cm_gemm actually sees on
// KAT-Ornith pp512): N=512/K=2048 x100, N=2048/K=4096 x40, N=2048/K=512 x40,
// N=8192/K=2048 x40, N=4096/K=2048 x30 per chunk. This is where the dense
// bucket really is - the old 2048x2048 micro is not a production shape.
static bool c_dense_shapes(H& h) {
    const int M = 512;
    struct Shape { int N, K, count; };
    const Shape sh[] = {
        {512, 2048, 100}, {2048, 4096, 40}, {2048, 512, 40},
        {8192, 2048, 40}, {4096, 2048, 30},
    };
    struct Arm { const char* spv; uint32_t bm, bn; const char* tag; };
    const Arm arms[] = {{"gemm_f16_cm", 64u, 64u, "bm64"},
                        {"gemm_f16_cm128", 128u, 64u, "bm128"},
                        {"gemm_f16_cm_bn128", 64u, 128u, "bn128"},
                        {"gemm_f16_cm_bk64", 64u, 64u, "bk64"},
                        {"gemm_f16_cm_v16", 64u, 64u, "v16"},
                        {"gemm_f16_cm_bn128v16", 64u, 128u, "bn128v16"}};
    std::vector<uint16_t> a16, w16;
    for (auto& s : sh) {
        a16.resize((size_t)M * s.K);
        for (auto& v : a16) v = float_to_half(h.rndf());
        h.wr(h.af16, 0, a16.data(), a16.size() * 2);
        w16.resize((size_t)s.N * s.K);
        for (auto& v : w16) v = float_to_half(h.rndf());
        h.wr(h.wscr, 0, w16.data(), w16.size() * 2);
        uint32_t d[16] = {0};
        d[4] = M;
        h.wr(h.dyn, 0, d, sizeof(d));
        for (auto& arm : arms) {
            PC g{};
            g.u[2] = A_OUT; g.u[3] = s.K; g.u[4] = s.N; g.u[5] = s.N;
            VkPipeline p = h.pipe(arm.spv);
            uint32_t gx = (M + arm.bm - 1) / arm.bm, gy = (s.N + arm.bn - 1) / arm.bn;
            double ns = h.bench(p, gx, gy, 1, g, h.iters);
            // real traffic: each wg stages its own A and B tiles
            double bytes = (double)gx * gy *
                           ((double)arm.bm * s.K * 2 + (double)arm.bn * s.K * 2)
                           + (double)M * s.N * 4;
            char nm[64];
            snprintf(nm, sizeof(nm), "dense_%dx%d_%s", s.N, s.K, arm.tag);
            h.report(nm, true, ns, bytes);
            printf("{\"m\":\"vk.%s.meta\",\"count\":%d,\"gmac\":%.3f,\"tmacs\":%.3f}\n",
                   nm, s.count, (double)M * s.N * s.K / 1e9,
                   (double)M * s.N * s.K / ns);
        }
    }
    return true;
}

// Gate for the "direct dense coopmat" plan: the existing gemm_q6k_cm already
// dequantizes Q6_K into LDS and runs mma with no f16 scratch. Measure it at the
// production shape against the current chain (q6k_to_f16_rows + gemm_f16_cm).
// If it is not faster, a Q4_K analogue is not worth writing.
static bool c_dense_q6k_cm_scale(H& h) {
    const int rows = 2048, cols = 2048, M = 512;
    std::vector<float> refw;
    h.put_q6k(rows, cols, refw);                 // wq 3.4 MB + ws scales
    std::vector<float> x((size_t)M * cols);
    for (auto& v : x) v = h.rndf();
    std::vector<double> xq;
    h.feed_act_q8(x, xq);
    std::vector<uint16_t> a16((size_t)M * cols);
    for (size_t i = 0; i < a16.size(); i++) a16[i] = float_to_half(x[i]);
    h.wr(h.af16, 0, a16.data(), a16.size() * 2);
    uint32_t d[16] = {0};
    d[4] = M;
    h.wr(h.dyn, 0, d, sizeof(d));

    // ---- direct Q6_K coopmat ----
    PC p{};
    p.u[0] = 0; p.u[1] = 0; p.u[2] = A_TMP;
    p.u[3] = cols; p.u[4] = rows; p.u[5] = rows;
    VkPipeline pk = h.pipe("gemm_q6k_cm");
    uint32_t kx = (M + 31) / 32, ky = (rows + 15) / 16;
    h.dispatch(pk, kx, ky, 1, p);
    bool ok = true;
    auto got = h.get_act(A_TMP, (size_t)M * rows);
    for (int si = 0; si < 12 && ok; si++) {
        int t = (si * 977 + 13) % M, r = (si * 613 + 7) % rows;
        double acc = 0;
        for (int k = 0; k < cols; k++)
            acc += (double)refw[(size_t)r * cols + k] * xq[(size_t)t * cols + k];
        float g = got[(size_t)t * rows + r];
        if (fabs((double)g - acc) > 1e-2 + 2e-2 * fabs(acc)) {
            printf("{\"m\":\"vk.gemm_q6k_cm_scale.MISMATCH\",\"t\":%d,\"r\":%d,"
                   "\"got\":%.6g,\"ref\":%.6g}\n", t, r, g, acc);
            ok = false;
        }
    }
    double ns_k = h.bench(pk, kx, ky, 1, p, h.iters);
    h.report("gemm_q6k_cm_scale", ok, ns_k, (double)rows * cols * (208.0 / 256) +
             (double)rows * cols * 2 + (double)M * cols * 2 + (double)M * rows * 4);

    // ---- current chain: q6k_to_f16_rows + gemm_f16_cm ----
    PC dq{};
    dq.u[0] = 0; dq.u[1] = 0; dq.u[2] = cols; dq.u[3] = rows; dq.u[4] = 0;
    VkPipeline pdq = h.pipe("q6k_to_f16_rows");
    uint32_t dx = ((cols / 256) + 3) / 4, dy = rows;
    h.dispatch(pdq, dx, dy, 1, dq);
    double ns_dq = h.bench(pdq, dx, dy, 1, dq, h.iters);
    PC g{};
    g.u[0] = 0; g.u[1] = 0; g.u[2] = A_OUT;
    g.u[3] = cols; g.u[4] = rows; g.u[5] = rows;
    VkPipeline pg = h.pipe("gemm_f16_cm");
    uint32_t gx = (M + 63) / 64, gy = (rows + 63) / 64;
    h.dispatch(pg, gx, gy, 1, g);
    double ns_g = h.bench(pg, gx, gy, 1, g, h.iters);
    h.report("dense_f16_chain_scale", true, ns_dq + ns_g,
             (double)rows * cols * 2 + (double)M * cols * 2 + (double)M * rows * 4);
    printf("{\"m\":\"vk.dense_gate\",\"q6k_cm_ms\":%.3f,\"f16_chain_ms\":%.3f,"
           "\"dequant_ms\":%.3f,\"gemm_ms\":%.3f}\n",
           ns_k / 1e6, (ns_dq + ns_g) / 1e6, ns_dq / 1e6, ns_g / 1e6);
    return ok;
}

const std::vector<Case>& cases_attn() {
    static std::vector<Case> v = {
        {"attn_decode", c_attn_decode},
        {"attn_decode_8192", c_attn_decode_8192},
        {"attn_decode_16384", c_attn_decode_16384},
        {"attn_decode_win16k", c_attn_decode_win16k},
        {"attn_decode_hd256_16k", c_attn_decode_hd256_16k},
        {"attn_prefill", c_attn_prefill},
        {"attn_prefill_long", c_attn_prefill_long},
        {"attn_prefill2", c_attn_prefill2},
        {"attn_prefill2_hd256", c_attn_prefill2_wide},
        {"dense_f16_chain", c_dense_f16_chain},
        {"dense_f16_scale", c_dense_f16_scale},
        {"dense_abl", c_dense_abl},
        {"dense_shapes", c_dense_shapes},
        {"dense_q6k_cm_scale", c_dense_q6k_cm_scale},
    };
    return v;
}

}  // namespace aul
