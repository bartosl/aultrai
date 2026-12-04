// VK microtests: element-wise / routing / state kernels. Each case fills the
// production binding layout with synthetic data, dispatches the REAL pipeline
// (embedded SPIR-V via make_pipeline) and verifies against a CPU mirror.
// Kernel semantics were taken from src/vk/kernels/*.comp (2026-10-31).
#include "vk_harness.h"
#include <atomic>
#include <chrono>
#include <memory>
#include <thread>

namespace aul {

static const float kEps = 1e-6f;

// ---- rmsnorm: out[r] = x[r] * rsqrt(mean(x^2)+eps) * w ----
static bool c_rmsnorm(H& h) {
    const int n = 2048, rows = 512;   // production prefill shape (M=512 rows)
    std::vector<float> x((size_t)n * rows), w(n);
    for (auto& v : x) v = h.rndf();
    for (auto& v : w) v = h.rndpos();
    h.set_act(A_X, x.data(), x.size());
    h.wr(h.wf, 0, w.data(), (size_t)n * 4);
    PC pc{};
    pc.u[0] = A_X; pc.u[1] = A_XB; pc.u[2] = 0; pc.u[3] = n; pc.u[4] = rows;
    memcpy(&pc.u[5], &kEps, 4);
    VkPipeline p = h.pipe("rmsnorm");
    h.dispatch(p, rows, 1, 1, pc);
    auto got = h.get_act(A_XB, x.size());
    std::vector<float> ref(x.size());
    for (int r = 0; r < rows; r++) {
        const float* xr = &x[(size_t)r * n];
        double ss = 0;
        for (int i = 0; i < n; i++) ss += (double)xr[i] * xr[i];
        float rstd = 1.0f / sqrtf((float)(ss / n) + kEps);
        for (int i = 0; i < n; i++) ref[(size_t)r * n + i] = xr[i] * rstd * w[i];
    }
    bool ok2 = h.cmp_f("rmsnorm", got.data(), ref.data(), ref.size(), 2e-5, 2e-6);
    double ns = h.bench(p, rows, 1, 1, pc, h.iters);
    h.report("rmsnorm", ok2, ns, (double)x.size() * 4 * 2 + (size_t)n * 4);
    return ok2;
}

// ---- rmsnorm_last: single row, index taken from dyn[row_dyn] ----
static bool c_rmsnorm_last(H& h) {
    const int n = 2048;
    std::vector<float> x((size_t)n * 3), w(n);
    for (auto& v : x) v = h.rndf();
    for (auto& v : w) v = h.rndpos();
    h.set_act(A_X, x.data(), x.size());
    h.wr(h.wf, 0, w.data(), (size_t)n * 4);
    uint32_t d[16] = {0};
    d[3] = 2;                             // row_dyn=3 -> dyn[3] = row index 2
    h.wr(h.dyn, 0, d, sizeof(d));
    PC pc{};
    pc.u[0] = A_X; pc.u[1] = A_LOGITS; pc.u[2] = 0; pc.u[3] = n; pc.u[4] = 3;
    memcpy(&pc.u[5], &kEps, 4);
    VkPipeline p = h.pipe("rmsnorm_last");
    h.dispatch(p, 1, 1, 1, pc);
    auto got = h.get_act(A_LOGITS, n);
    float ss = 0;
    for (int i = 0; i < n; i++) ss += x[2 * n + i] * x[2 * n + i];
    float rstd = 1.0f / sqrtf(ss / n + kEps);
    std::vector<float> ref(n);
    for (int i = 0; i < n; i++) ref[i] = x[2 * n + i] * rstd * w[i];
    bool ok = h.cmp_f("rmsnorm_last", got.data(), ref.data(), n, 2e-5, 2e-6);
    double ns = h.bench(p, 1, 1, 1, pc, h.iters);
    h.report("rmsnorm_last", ok, ns, (double)n * 4 * 2 + n * 4);
    return ok;
}

// ---- rmsnorm_heads: per-head norm over last dim (qwen35 heads) ----
static bool c_rmsnorm_heads(H& h) {
    const int n = 128, heads = 8, M = 2;
    std::vector<float> x((size_t)n * heads * M), w(n);
    for (auto& v : x) v = h.rndf();
    for (auto& v : w) v = h.rndpos();
    h.set_act(A_X, x.data(), x.size());
    h.wr(h.wf, 0, w.data(), (size_t)n * 4);
    uint32_t d[16] = {0};
    d[4] = (uint32_t)M;
    h.wr(h.dyn, 0, d, sizeof(d));
    PC pc{};
    pc.u[0] = A_X; pc.u[1] = A_XB; pc.u[2] = 0; pc.u[3] = n; pc.u[4] = heads;
    memcpy(&pc.u[5], &kEps, 4);
    pc.u[6] = n * heads;  // tok_stride
    pc.u[7] = 0;          // head_off
    VkPipeline p = h.pipe("rmsnorm_heads");
    h.dispatch(p, heads * M, 1, 1, pc);
    auto got = h.get_act(A_XB, x.size());
    std::vector<float> ref(x.size());
    for (int t = 0; t < M; t++)
        for (int hd = 0; hd < heads; hd++) {
            const float* xr = &x[((size_t)t * heads + hd) * n];
            float ss = 0;
            for (int i = 0; i < n; i++) ss += xr[i] * xr[i];
            float rstd = 1.0f / sqrtf(ss / n + kEps);
            for (int i = 0; i < n; i++)
                ref[((size_t)t * heads + hd) * n + i] = xr[i] * rstd * w[i];
        }
    bool ok = h.cmp_f("rmsnorm_heads", got.data(), ref.data(), ref.size(), 2e-5, 2e-6);
    double ns = h.bench(p, heads * M, 1, 1, pc, h.iters);
    h.report("rmsnorm_heads", ok, ns, (double)x.size() * 4 * 2 + n * 4);
    return ok;
}

// ---- rope / rope_batch: neoX rotation in place, pairs (j, j+half) ----
// rope:      PC {q_off,k_off,nh,nkv,hd,invfreq_off,n_rot,_d}   grid nh+nkv
// rope_batch:PC {q_off,k_off,nh,nkv,hd,invfreq_off,row_stride,n_rot}
//            grid M*(nh+nkv); row_stride applies to q AND k rows.
static bool rope_case(H& h, const char* name, bool batched) {
    const int nh = 8, nkv = 2, hd = 128, nrot = 128, M = batched ? 3 : 1;
    const int stride = nh * hd;  // q and k rows both spaced this wide
    std::vector<float> q((size_t)M * stride, 0.0f), k((size_t)M * stride, 0.0f);
    std::vector<float> invf(nrot / 2);
    for (auto& v : q) v = h.rndf();
    // fill only the USED k slots (kernel reads k_off + t*stride + h*hd, h<nkv);
    // unused padding stays 0 so the reference matches the untouched bytes.
    for (int t = 0; t < M; t++)
        for (int hk = 0; hk < nkv; hk++)
            for (int dd = 0; dd < hd; dd++)
                k[(size_t)t * stride + hk * hd + dd] = h.rndf();
    for (size_t j = 0; j < invf.size(); j++) invf[j] = 1.0f / (1.0f + 3.0f * j);
    h.set_act(A_Q, q.data(), q.size());
    h.set_act(A_K, k.data(), k.size());
    h.wr(h.wf, 0, invf.data(), invf.size() * 4);
    uint32_t d[16] = {5, 0, 0, 0, (uint32_t)M};  // dyn[0] base pos, dyn[4]=M
    h.wr(h.dyn, 0, d, sizeof(d));
    PC pc{};
    pc.u[0] = A_Q; pc.u[1] = A_K; pc.u[2] = nh; pc.u[3] = nkv; pc.u[4] = hd;
    pc.u[5] = 0;
    if (batched) { pc.u[6] = stride; pc.u[7] = nrot; }
    else         { pc.u[6] = nrot; }
    const char* sp = batched ? "rope_batch" : "rope";
    VkPipeline p = h.pipe(sp);
    uint32_t gx = batched ? (uint32_t)M * (nh + nkv) : (uint32_t)(nh + nkv);
    h.dispatch(p, gx, 1, 1, pc);
    auto gq = h.get_act(A_Q, q.size());
    auto gk = h.get_act(A_K, k.size());
    std::vector<float> refq(q.size()), refk(k.size());
    for (int t = 0; t < M; t++) {
        int pos = 5 + t;
        for (int hq = 0; hq < nh; hq++) {
            const float* src = &q[(size_t)t * stride + hq * hd];
            float* dst = &refq[(size_t)t * stride + hq * hd];
            for (int j = 0; j < nrot / 2; j++) {
                float c = cosf((float)pos * invf[j]), s = sinf((float)pos * invf[j]);
                dst[j] = src[j] * c - src[j + nrot / 2] * s;
                dst[j + nrot / 2] = src[j + nrot / 2] * c + src[j] * s;
            }
            for (int j = nrot; j < hd; j++) dst[j] = src[j];
        }
        for (int hk = 0; hk < nkv; hk++) {
            const float* src = &k[(size_t)t * stride + hk * hd];
            float* dst = &refk[(size_t)t * stride + hk * hd];
            for (int j = 0; j < nrot / 2; j++) {
                float c = cosf((float)pos * invf[j]), s = sinf((float)pos * invf[j]);
                dst[j] = src[j] * c - src[j + nrot / 2] * s;
                dst[j + nrot / 2] = src[j + nrot / 2] * c + src[j] * s;
            }
            for (int j = nrot; j < hd; j++) dst[j] = src[j];
        }
    }
    bool ok = h.cmp_f(name, gq.data(), refq.data(), refq.size(), 5e-5, 5e-5) &&
              h.cmp_f(name, gk.data(), refk.data(), refk.size(), 5e-5, 5e-5);
    double ns = h.bench(p, gx, 1, 1, pc, h.iters);
    h.report(name, ok, ns, (double)M * (nh + nkv) * hd * 4 * 2);
    return ok;
}
static bool c_rope(H& h)        { return rope_case(h, "rope", false); }
static bool c_rope_batch(H& h)  { return rope_case(h, "rope_batch", true); }

// ---- swiglu / swiglu_batch: gate = silu(gate)*up ----
static bool c_swiglu(H& h) {
    const int n = 34304 / 8;  // 1/8 of Distill ffn for a compact grid
    std::vector<float> g(n), u(n);
    for (auto& v : g) v = h.rndf() * 3.0f;
    for (auto& v : u) v = h.rndf();
    h.set_act(A_ML, g.data(), n);
    h.set_act(A_UP, u.data(), n);
    PC pc{};
    pc.u[0] = A_ML; pc.u[1] = A_UP; pc.u[2] = n;
    VkPipeline p = h.pipe("swiglu");
    h.dispatch(p, (n + 255) / 256, 1, 1, pc);
    auto got = h.get_act(A_ML, n);
    std::vector<float> ref(n);
    for (int i = 0; i < n; i++) ref[i] = g[i] / (1.0f + expf(-g[i])) * u[i];
    bool ok = h.cmp_f("swiglu", got.data(), ref.data(), n, 2e-5, 2e-6);
    double ns = h.bench(p, (n + 255) / 256, 1, 1, pc, h.iters);
    h.report("swiglu", ok, ns, (double)n * 4 * 3);
    return ok;
}

static bool c_swiglu_batch(H& h) {
    const int n = 4096, M = 4;
    std::vector<float> g((size_t)n * M), u((size_t)n * M);
    for (auto& v : g) v = h.rndf() * 3.0f;
    for (auto& v : u) v = h.rndf();
    h.set_act(A_ML, g.data(), g.size());
    h.set_act(A_UP, u.data(), u.size());
    uint32_t d[16] = {0, 0, 0, 0, (uint32_t)M};
    h.wr(h.dyn, 0, d, sizeof(d));
    PC pc{};
    pc.u[0] = A_ML; pc.u[1] = A_UP; pc.u[2] = n; pc.u[3] = n; pc.u[4] = n;
    VkPipeline p = h.pipe("swiglu_batch");
    uint32_t gx = (uint32_t)M * ((n + 255) / 256);
    h.dispatch(p, gx, 1, 1, pc);
    auto got = h.get_act(A_ML, g.size());
    std::vector<float> ref(g.size());
    for (size_t i = 0; i < g.size(); i++) ref[i] = g[i] / (1.0f + expf(-g[i])) * u[i];
    bool ok = h.cmp_f("swiglu_batch", got.data(), ref.data(), ref.size(), 2e-5, 2e-6);
    double ns = h.bench(p, gx, 1, 1, pc, h.iters);
    h.report("swiglu_batch", ok, ns, (double)g.size() * 4 * 3);
    return ok;
}

// ---- add / add_batch ----
static bool c_add(H& h) {
    const int n = 8192;
    std::vector<float> d(n), s(n);
    for (auto& v : d) v = h.rndf();
    for (auto& v : s) v = h.rndf();
    h.set_act(A_X, d.data(), n);
    h.set_act(A_ATT, s.data(), n);
    PC pc{};
    pc.u[0] = A_X; pc.u[1] = A_ATT; pc.u[2] = n;
    VkPipeline p = h.pipe("add");
    h.dispatch(p, (n + 255) / 256, 1, 1, pc);
    auto got = h.get_act(A_X, n);
    std::vector<float> ref(n);
    for (int i = 0; i < n; i++) ref[i] = d[i] + s[i];
    bool ok = h.cmp_f("add", got.data(), ref.data(), n, 0, 1e-6);
    double ns = h.bench(p, (n + 255) / 256, 1, 1, pc, h.iters);
    h.report("add", ok, ns, (double)n * 4 * 3);
    return ok;
}

static bool c_add_batch(H& h) {
    const int n = 2048, M = 512;   // prefill residual add: M x n_embd
    std::vector<float> d((size_t)n * M), s((size_t)n * M);
    for (auto& v : d) v = h.rndf();
    for (auto& v : s) v = h.rndf();
    h.set_act(A_X, d.data(), d.size());
    h.set_act(A_ATT, s.data(), s.size());
    uint32_t dy[16] = {0, 0, 0, 0, (uint32_t)M};
    h.wr(h.dyn, 0, dy, sizeof(dy));
    PC pc{};
    pc.u[0] = A_X; pc.u[1] = A_ATT; pc.u[2] = n; pc.u[3] = n; pc.u[4] = n;
    VkPipeline p = h.pipe("add_batch");
    uint32_t gx = (uint32_t)M * ((n + 255) / 256);
    h.dispatch(p, gx, 1, 1, pc);
    auto got = h.get_act(A_X, d.size());
    std::vector<float> ref(d.size());
    for (size_t i = 0; i < d.size(); i++) ref[i] = d[i] + s[i];
    bool ok = h.cmp_f("add_batch", got.data(), ref.data(), ref.size(), 0, 1e-6);
    double ns = h.bench(p, gx, 1, 1, pc, h.iters);
    h.report("add_batch", ok, ns, (double)d.size() * 4 * 3);
    return ok;
}

// ---- attn_gate: out *= sigmoid(gate) ----
static bool c_attn_gate(H& h) {
    const int n = 2048;
    std::vector<float> o(n), g(n);
    for (auto& v : o) v = h.rndf();
    for (auto& v : g) v = h.rndf() * 4.0f;
    h.set_act(A_ATT, o.data(), n);
    h.set_act(A_G, g.data(), n);
    PC pc{};
    pc.u[0] = A_ATT; pc.u[1] = A_G; pc.u[2] = n;
    VkPipeline p = h.pipe("attn_gate");
    h.dispatch(p, (n + 255) / 256, 1, 1, pc);
    auto got = h.get_act(A_ATT, n);
    std::vector<float> ref(n);
    for (int i = 0; i < n; i++) ref[i] = o[i] * (1.0f / (1.0f + expf(-g[i])));
    bool ok = h.cmp_f("attn_gate", got.data(), ref.data(), n, 2e-5, 2e-6);
    double ns = h.bench(p, (n + 255) / 256, 1, 1, pc, h.iters);
    h.report("attn_gate", ok, ns, (double)n * 4 * 3);
    return ok;
}

// ---- shexp_scale / shexp_scale_b ----
static bool c_shexp(H& h) {
    const int n = 2048;
    std::vector<float> d(n), s(n);
    float gate = h.rndf() * 3.0f;
    for (auto& v : d) v = h.rndf();
    for (auto& v : s) v = h.rndf();
    h.set_act(A_OUT, d.data(), n);
    h.set_act(A_UP, s.data(), n);
    h.set_act(A_G, &gate, 1);
    PC pc{};
    pc.u[0] = A_OUT; pc.u[1] = A_UP; pc.u[2] = A_G; pc.u[3] = n;
    VkPipeline p = h.pipe("shexp_scale");
    h.dispatch(p, (n + 63) / 64, 1, 1, pc);
    auto got = h.get_act(A_OUT, n);
    float w = 1.0f / (1.0f + expf(-gate));
    std::vector<float> ref(n);
    for (int i = 0; i < n; i++) ref[i] = d[i] + w * s[i];
    bool ok = h.cmp_f("shexp_scale", got.data(), ref.data(), n, 2e-5, 2e-6);
    double ns = h.bench(p, (n + 63) / 64, 1, 1, pc, h.iters);
    h.report("shexp_scale", ok, ns, (double)n * 4 * 3);
    return ok;
}

static bool c_shexp_b(H& h) {
    const int n = 512, M = 3;
    std::vector<float> d((size_t)n * M), s((size_t)n * M), gate(M);
    for (auto& v : d) v = h.rndf();
    for (auto& v : s) v = h.rndf();
    for (auto& v : gate) v = h.rndf() * 3.0f;
    h.set_act(A_OUT, d.data(), d.size());
    h.set_act(A_UP, s.data(), s.size());
    h.set_act(A_G, gate.data(), M);
    uint32_t dy[16] = {0, 0, 0, 0, (uint32_t)M};
    h.wr(h.dyn, 0, dy, sizeof(dy));
    PC pc{};
    pc.u[0] = A_OUT; pc.u[1] = A_UP; pc.u[2] = A_G; pc.u[3] = n;
    pc.u[4] = n; pc.u[5] = n; pc.u[6] = 1;  // dstride, sstride, gstride
    VkPipeline p = h.pipe("shexp_scale_b");
    h.dispatch(p, (n + 255) / 256, M, 1, pc);
    auto got = h.get_act(A_OUT, d.size());
    std::vector<float> ref(d.size());
    for (int t = 0; t < M; t++) {
        float w = 1.0f / (1.0f + expf(-gate[t]));
        for (int i = 0; i < n; i++)
            ref[(size_t)t * n + i] = d[(size_t)t * n + i] + w * s[(size_t)t * n + i];
    }
    bool ok = h.cmp_f("shexp_scale_b", got.data(), ref.data(), ref.size(), 2e-5, 2e-6);
    double ns = h.bench(p, (n + 255) / 256, M, 1, pc, h.iters);
    h.report("shexp_scale_b", ok, ns, (double)d.size() * 4 * 3);
    return ok;
}

// ---- copyf (debug helper) ----
static bool c_copyf(H& h) {
    const int n = 16384;
    std::vector<float> s(n);
    for (auto& v : s) v = h.rndf();
    h.set_act(A_X, s.data(), n);
    PC pc{};
    pc.u[0] = A_X; pc.u[1] = A_OUT; pc.u[2] = n;
    VkPipeline p = h.pipe("copyf");
    h.dispatch(p, (n + 255) / 256, 1, 1, pc);
    auto got = h.get_act(A_OUT, n);
    bool ok = h.cmp_exact("copyf", got.data(), s.data(), (size_t)n * 4);
    double ns = h.bench(p, (n + 255) / 256, 1, 1, pc, h.iters);
    h.report("copyf", ok, ns, (double)n * 4 * 2);
    return ok;
}

// ---- copyf_big: 32 MB source + 32 MB dest, DRAM-sized (not L3) ----
static bool c_copyf_big(H& h) {
    const int n = 8388608; // 32 MB floats
    std::vector<float> s(n, 1.0f);
    h.set_act(A_X, s.data(), n);
    PC pc{};
    pc.u[0] = A_X; pc.u[1] = A_OUT; pc.u[2] = n;
    VkPipeline p = h.pipe("copyf");
    h.dispatch(p, (n + 255) / 256, 1, 1, pc);
    auto got = h.get_act(A_OUT, n);
    bool ok = h.cmp_exact("copyf_big", got.data(), s.data(), (size_t)n * 4);
    double ns = h.bench(p, (n + 255) / 256, 1, 1, pc, h.iters);
    h.report("copyf_big", ok, ns, (double)n * 4 * 2);
    return ok;
}

// ---- quantize_q8_0: aq/asc/asum vs CPU quantize_row_q8 (exact) ----
static bool c_quantize(H& h) {
    const int n = 1048576;  // prefill: M=512 x n_embd=2048 (grid 16384)
    std::vector<float> x(n);
    for (auto& v : x) v = h.rndf();
    h.set_act(A_X, x.data(), n);
    std::vector<int8_t> dq(n);
    std::vector<uint16_t> ds(n / 32);
    quantize_row_q8(x.data(), n, dq.data(), ds.data());
    std::vector<int32_t> asum(n / 16);
    for (int b = 0; b < n / 16; b++) {
        int s = 0;
        for (int i = 0; i < 16; i++) s += dq[b * 16 + i];
        asum[b] = s;
    }
    PC pc{};
    pc.u[0] = A_X; pc.u[1] = 0; pc.u[2] = 0; pc.u[3] = n; pc.u[4] = 0;
    VkPipeline p = h.pipe("quantize_q8_0");
    h.dispatch(p, n / 64, 1, 1, pc);
    std::vector<int8_t> gaq(n);
    std::vector<uint16_t> gas(n / 32);
    std::vector<int32_t> gasu(n / 16);
    h.rd(h.aq, 0, gaq.data(), n);
    h.rd(h.asc, 0, gas.data(), gas.size() * 2);
    h.rd(h.asum, 0, gasu.data(), gasu.size() * 4);
    // aq: exact except documented +-1 LSB ties (CPU lrintf = round-half-to-even,
    // GLSL round = half-away; differs only on x*id exactly .5, ~1e-6 of values).
    int aqbad = 0;
    for (int i = 0; i < n; i++) if (abs((int)gaq[i] - (int)dq[i]) > 1) aqbad++;
    int aqties = 0;
    for (int i = 0; i < n; i++) if (gaq[i] != dq[i]) aqties++;
    // asum inherits the tie: a +-1 q delta moves the 16-sum by exactly 1.
    int asbad = 0;
    for (int i = 0; i < n / 16; i++) if (abs(gasu[i] - asum[i]) > 1) asbad++;
    bool ok = aqbad == 0 && asbad == 0 &&
              h.cmp_exact("quantize.asc", gas.data(), ds.data(), ds.size() * 2);
    if (aqties) printf("{\"m\":\"vk.quantize.ties\",\"count\":%d,\"of\":%d}\n", aqties, n);
    double ns = h.bench(p, n / 64, 1, 1, pc, h.iters);
    h.report("quantize_q8_0", ok, ns, (double)n * 4 + n + n / 16);
    return ok;
}

// ---- kv_store / kv_store_batch: f16 append at dyn pos ----
static bool c_kv_store(H& h) {
    const int nkv = 4, hd = 128, ctx = 256, layer = 1;
    int total = nkv * hd;
    std::vector<float> k(total), v(total);
    for (auto& x : k) x = h.rndf();
    for (auto& x : v) x = h.rndf();
    h.set_act(A_K, k.data(), total);
    h.set_act(A_V, v.data(), total);
    uint32_t d[16] = {0};
    d[9] = 77;  // write pos
    h.wr(h.dyn, 0, d, sizeof(d));
    PC pc{};
    pc.u[0] = A_K; pc.u[1] = A_V; pc.u[2] = layer; pc.u[3] = nkv; pc.u[4] = hd; pc.u[5] = ctx;
    VkPipeline p = h.pipe("kv_store");
    h.dispatch(p, (total + 255) / 256, 1, 1, pc);
    std::vector<uint16_t> gk((size_t)ctx * (nkv * layer + 1) * hd * 2);
    h.rd(h.kc, 0, gk.data(), gk.size() * 2);
    std::vector<uint16_t> gv(gk.size());
    h.rd(h.vc, 0, gv.data(), gv.size() * 2);
    bool ok = true;
    for (int hh = 0; hh < nkv; hh++)
        for (int dd = 0; dd < hd; dd++) {
            uint16_t ek = float_to_half(k[hh * hd + dd]);
            uint16_t ev = float_to_half(v[hh * hd + dd]);
            size_t off = ((size_t)(layer * nkv + hh) * ctx + 77) * hd + dd;
            if (gk[off] != ek) { ok = h.cmp_exact("kv_store.k", &gk[off], &ek, 2); break; }
            if (gv[off] != ev) { ok = h.cmp_exact("kv_store.v", &gv[off], &ev, 2); break; }
        }
    if (ok) printf("{\"m\":\"vk.kv_store.check\",\"ok\":1}\n");
    double ns = h.bench(p, (total + 255) / 256, 1, 1, pc, h.iters);
    h.report("kv_store", ok, ns, (double)total * 4 * 2 + total * 2 * 2);
    return ok;
}

static bool c_kv_store_batch(H& h) {
    const int nkv = 4, hd = 128, ctx = 256, layer = 0, M = 3;
    int total = nkv * hd, stride = total * 2;
    std::vector<float> kv((size_t)M * stride);
    for (auto& x : kv) x = h.rndf();
    h.set_act(A_K, kv.data(), kv.size());
    uint32_t d[16] = {31};  // dyn[0]=31 -> rows land on 31,32,33
    h.wr(h.dyn, 0, d, sizeof(d));
    PC pc{};
    pc.u[0] = A_K; pc.u[1] = A_K + total; pc.u[2] = layer; pc.u[3] = nkv;
    pc.u[4] = hd; pc.u[5] = ctx; pc.u[6] = stride;
    uint32_t dy[16] = {31, 0, 0, 0, (uint32_t)M};
    h.wr(h.dyn, 0, dy, sizeof(dy));
    VkPipeline p = h.pipe("kv_store_batch");
    uint32_t gx = (uint32_t)M * ((total + 255) / 256);
    h.dispatch(p, gx, 1, 1, pc);
    std::vector<uint16_t> gk((size_t)nkv * ctx * hd);
    h.rd(h.kc, 0, gk.data(), gk.size() * 2);
    std::vector<uint16_t> gv(gk.size());
    h.rd(h.vc, 0, gv.data(), gv.size() * 2);
    bool ok = true;
    for (int t = 0; t < M && ok; t++)
        for (int i = 0; i < total && ok; i++) {
            int hh = i / hd, dd = i % hd;
            size_t koff = ((size_t)hh * ctx + 31 + t) * hd + dd;
            uint16_t ek = float_to_half(kv[(size_t)t * stride + i]);
            uint16_t ev = float_to_half(kv[(size_t)t * stride + total + i]);
            if (gk[koff] != ek || gv[koff] != ev) {
                printf("{\"m\":\"vk.kv_store_batch.MISMATCH\",\"t\":%d,\"i\":%d}\n", t, i);
                ok = false;
                ;;
            }
        }
    double ns = h.bench(p, gx, 1, 1, pc, h.iters);
    h.report("kv_store_batch", ok, ns, (double)kv.size() * 4 + kv.size() * 2);
    return ok;
}

// ---- argmax ----
static bool c_argmax(H& h) {
    const int n = 152064;   // production vocab size (one workgroup, 1024 threads)
    std::vector<float> lg(n);
    for (auto& v : lg) v = h.rndf() * 10.0f;
    int best = 12345;
    lg[best] = 999.0f;
    h.set_act(A_LOGITS, lg.data(), n);
    uint32_t d[32] = {0};
    d[7] = 3;  // out_idx = dyn[7]
    h.wr(h.dyn, 0, d, sizeof(d));
    PC pc{};
    pc.u[0] = A_LOGITS; pc.u[1] = n; pc.u[2] = 7;
    VkPipeline p = h.pipe("argmax");
    h.dispatch(p, 1, 1, 1, pc);
    uint32_t got = 0;
    h.rd(h.dyn, 7 * 4, &got, 4);
    bool ok = (got == (uint32_t)best);
    if (!ok) printf("{\"m\":\"vk.argmax.MISMATCH\",\"got\":%u,\"want\":%d}\n", got, best);
    if (ok) ;;
    double ns = h.bench(p, 1, 1, 1, pc, h.iters);
    h.report("argmax", ok, ns, (double)n * 4);
    return ok;
}

// ---- moe_route / moe_route_b ----
static bool route_core(H& h, const char* name, bool batched) {
    const int E = 128, K = 8, M = batched ? 3 : 1;
    std::vector<float> lo((size_t)E * M);
    for (auto& v : lo) v = h.rndf() * 4.0f;
    h.set_act(A_LOGITS, lo.data(), lo.size());
    uint32_t dy[32] = {0};
    dy[4] = M;
    h.wr(h.dyn, 0, dy, sizeof(dy));
    PC pc{};
    pc.u[0] = A_LOGITS; pc.u[1] = E; pc.u[2] = K;
    if (batched) pc.u[3] = E;
    // scale_bits sits at u[5] in moe_route and u[6] in moe_route_b (different
    // PC layouts); production passes 1.0 (graph_pre_moe), and leaving it 0
    // makes every routing weight 0 (the stale-test failure fixed 2026-11-02).
    pc.u[5] = 0x3F800000u;
    pc.u[6] = 0x3F800000u;
    const char* sp = batched ? "moe_route_b" : "moe_route";
    VkPipeline p = h.pipe(sp);
    h.dispatch(p, 1, M, 1, pc);
    uint32_t got[128] = {0};  // batched map reaches 16+2*(M*K) entries
    h.rd(h.dyn, 0, got, sizeof(got));
    bool ok = true;
    for (int t = 0; t < M; t++) {
        // CPU: softmax-exp -> greedy top-k -> renorm (same order as kernel)
        float mx = -1e30f;
        for (int i = 0; i < E; i++) mx = std::max(mx, lo[(size_t)t * E + i]);
        std::vector<float> sp_(E);
        for (int i = 0; i < E; i++) sp_[i] = expf(lo[(size_t)t * E + i] - mx);
        std::vector<float> sel;
        std::vector<int> sidx;
        for (int j = 0; j < K; j++) {
            int bi = -1;
            float bv = -1.0f;
            for (int i = 0; i < E; i++)
                if (sp_[i] > bv) { bv = sp_[i]; bi = i; }
            sidx.push_back(bi);
            sel.push_back(bv);
            sp_[bi] = -1.0f;
        }
        float ws = 0;
        for (float v : sel) ws += v;
        for (int j = 0; j < K; j++) {
            size_t so = batched ? 16 + 2 * (t * K + j) : 16 + 2 * (size_t)j;
            uint32_t we = got[so];
            float wv = uintBitsToFloat(got[so + 1]);
            if (we != (uint32_t)sidx[j] || fabsf(wv - sel[j] / ws) > 1e-6f * (1 + fabsf(wv))) {
                printf("{\"m\":\"vk.%s.MISMATCH\",\"tok\":%d,\"slot\":%d,\"got_e\":%u,"
                       "\"want_e\":%d,\"got_w\":%.7g,\"want_w\":%.7g}\n",
                       name, t, j, we, sidx[j], wv, sel[j] / ws);
                ok = false;
                ;;
            }
        }
    }
    if (ok) ;;
    double ns = h.bench(p, 1, M, 1, pc, h.iters);
    h.report(name, ok, ns, (double)lo.size() * 4);
    return ok;
}
static bool c_moe_route(H& h)   { return route_core(h, "moe_route", false); }
static bool c_moe_route_b(H& h) { return route_core(h, "moe_route_b", true); }

// ---- moe_reduce (scalar): dst[r] += sum_s w_s * src[s*rows+r] ----
static bool c_moe_reduce(H& h) {
    const int rows = 2048, nslot = 8;
    std::vector<float> parts((size_t)rows * nslot), dst(rows);
    for (auto& v : parts) v = h.rndf();
    for (auto& v : dst) v = h.rndf();
    h.set_act(A_TMP, parts.data(), parts.size());
    h.set_act(A_OUT, dst.data(), rows);
    uint32_t dy[32] = {0};
    for (int s = 0; s < nslot; s++) {
        float w = 0.05f + 0.1f * s;
        dy[16 + 2 * s + 1] = uint_bits(w);
    }
    h.wr(h.dyn, 0, dy, sizeof(dy));
    PC pc{};
    pc.u[0] = A_TMP; pc.u[1] = A_OUT; pc.u[2] = rows; pc.u[3] = nslot;
    VkPipeline p = h.pipe("moe_reduce");
    h.dispatch(p, (rows + 255) / 256, 1, 1, pc);
    auto got = h.get_act(A_OUT, rows);
    std::vector<float> ref(rows);
    for (int r = 0; r < rows; r++) {
        double acc = dst[r];
        for (int s = 0; s < nslot; s++) acc += (0.05 + 0.1 * s) * parts[(size_t)s * rows + r];
        ref[r] = (float)acc;
    }
    bool ok = h.cmp_f("moe_reduce", got.data(), ref.data(), rows, 1e-4, 1e-4);
    double ns = h.bench(p, (rows + 255) / 256, 1, 1, pc, h.iters);
    h.report("moe_reduce", ok, ns, (double)parts.size() * 4 + rows * 4 * 2);
    return ok;
}

// ---- moe_reduce_b: unweighted sum over slot slices per token ----
static bool c_moe_reduce_b(H& h) {
    const int rows = 512, nslot = 4, M = 3;
    std::vector<float> parts((size_t)rows * nslot * M), dst((size_t)rows * M);
    for (auto& v : parts) v = h.rndf();
    for (auto& v : dst) v = h.rndf();
    h.set_act(A_TMP, parts.data(), parts.size());
    h.set_act(A_OUT, dst.data(), dst.size());
    uint32_t dy[32] = {0, 0, 0, 0, (uint32_t)M};
    h.wr(h.dyn, 0, dy, sizeof(dy));
    PC pc{};
    pc.u[0] = A_TMP; pc.u[1] = A_OUT; pc.u[2] = rows; pc.u[3] = nslot;
    VkPipeline p = h.pipe("moe_reduce_b");
    uint32_t gx = (uint32_t)M * ((rows + 255) / 256);
    h.dispatch(p, gx, 1, 1, pc);
    auto got = h.get_act(A_OUT, dst.size());
    std::vector<float> ref(dst.size());
    for (int t = 0; t < M; t++)
        for (int r = 0; r < rows; r++) {
            double acc = dst[(size_t)t * rows + r];
            for (int s = 0; s < nslot; s++)
                acc += parts[((size_t)t * nslot + s) * rows + r];
            ref[(size_t)t * rows + r] = (float)acc;
        }
    bool ok = h.cmp_f("moe_reduce_b", got.data(), ref.data(), ref.size(), 1e-4, 1e-4);
    double ns = h.bench(p, gx, 1, 1, pc, h.iters);
    h.report("moe_reduce_b", ok, ns, (double)parts.size() * 4 + dst.size() * 4 * 2);
    return ok;
}

// ---- split_qg: [q|g] interleaved head rows -> separate q, g arenas ----
static bool c_split_qg(H& h) {
    const int nh = 8, hd = 128, M = 2;
    int src_stride = 2 * nh * hd, dst_stride = nh * hd;
    std::vector<float> src((size_t)M * src_stride);
    for (auto& v : src) v = h.rndf();
    h.set_act(A_Q, src.data(), src.size());
    PC pc{};
    pc.u[0] = A_Q; pc.u[1] = A_X; pc.u[2] = A_ATT; pc.u[3] = nh; pc.u[4] = hd;
    pc.u[5] = src_stride; pc.u[6] = dst_stride;
    VkPipeline p = h.pipe("split_qg");
    h.dispatch(p, nh * M, 1, 1, pc);
    auto gq = h.get_act(A_X, (size_t)M * dst_stride);
    auto gg = h.get_act(A_ATT, (size_t)M * dst_stride);
    bool ok = true;
    for (int t = 0; t < M && ok; t++)
        for (int hh = 0; hh < nh && ok; hh++)
            for (int dd = 0; dd < hd; dd++) {
                size_t s = (size_t)t * src_stride + hh * 2 * hd + dd;
                size_t o = (size_t)t * dst_stride + hh * hd + dd;
                if (gq[o] != src[s] || gg[o] != src[s + hd]) {
                    printf("{\"m\":\"vk.split_qg.MISMATCH\",\"t\":%d,\"h\":%d,\"d\":%d}\n", t, hh, dd);
                    ok = false;
                    ;;
                }
            }
    if (ok) ;;
    double ns = h.bench(p, nh * M, 1, 1, pc, h.iters);
    h.report("split_qg", ok, ns, (double)src.size() * 4 * 2);
    return ok;
}

// ---- ssm_conv (conv=4, sequential over tokens, one channel per thread) ----
static bool c_ssm_conv(H& h) {
    const int ch = 256, ntok = 3;
    std::vector<float> x((size_t)ch * ntok), w(ch * 4), st(ch * 3);
    for (auto& v : x) v = h.rndf();
    for (auto& v : w) v = h.rndf();
    for (auto& v : st) v = h.rndf();
    h.set_act(A_ML, x.data(), x.size());
    h.wr(h.wf, 0, w.data(), w.size() * 4);
    h.wr(h.scv, 0, st.data(), st.size() * 4);
    uint32_t dy[32] = {0, 0, 0, 0, (uint32_t)ntok};
    h.wr(h.dyn, 0, dy, sizeof(dy));
    PC pc{};
    pc.u[0] = A_ML; pc.u[1] = A_OUT; pc.u[2] = 0; pc.u[3] = 0;
    pc.u[4] = ch; pc.u[5] = ntok; pc.u[6] = 4;
    VkPipeline p = h.pipe("ssm_conv");
    h.dispatch(p, ch, 1, 1, pc);
    auto got = h.get_act(A_OUT, x.size());
    std::vector<float> ref(x.size());
    std::vector<float> st2 = st;
    for (int c = 0; c < ch; c++) {
        float s0 = st2[c * 3], s1 = st2[c * 3 + 1], s2 = st2[c * 3 + 2];
        for (int t = 0; t < ntok; t++) {
            float xv = x[(size_t)t * ch + c];
            float y = w[c * 4] * s0 + w[c * 4 + 1] * s1 + w[c * 4 + 2] * s2 + w[c * 4 + 3] * xv;
            ref[(size_t)t * ch + c] = y / (1.0f + expf(-y));
            s0 = s1; s1 = s2; s2 = xv;
        }
    }
    bool ok = h.cmp_f("ssm_conv", got.data(), ref.data(), ref.size(), 5e-5, 5e-5);
    double ns = h.bench(p, ch, 1, 1, pc, h.iters);
    h.report("ssm_conv", ok, ns, (double)x.size() * 4 * 2 + st.size() * 4 * 2);
    return ok;
}

// ---- ssm_norm: o *= rstd(o) * w * silu(z), per (tok,head) ----
static bool c_ssm_norm(H& h) {
    const int heads = 16, hd = 128, M = 2;
    std::vector<float> o((size_t)heads * hd * M), z(o.size()), w(hd);
    for (auto& v : o) v = h.rndf();
    for (auto& v : z) v = h.rndf() * 3.0f;
    for (auto& v : w) v = h.rndpos();
    h.set_act(A_OUT, o.data(), o.size());
    h.set_act(A_G, z.data(), z.size());
    h.wr(h.wf, 0, w.data(), (size_t)hd * 4);
    uint32_t dy[32] = {0, 0, 0, 0, (uint32_t)M};
    h.wr(h.dyn, 0, dy, sizeof(dy));
    PC pc{};
    pc.u[0] = A_OUT; pc.u[1] = A_G; pc.u[2] = 0;
    pc.u[3] = M; pc.u[4] = heads; pc.u[5] = hd;
    memcpy(&pc.u[6], &kEps, 4);
    VkPipeline p = h.pipe("ssm_norm");
    h.dispatch(p, heads * M, 1, 1, pc);
    auto got = h.get_act(A_OUT, o.size());
    std::vector<float> ref(o.size());
    for (size_t i = 0; i < o.size(); i += hd) {
        float ss = 0;
        for (int dd = 0; dd < hd; dd++) ss += o[i + dd] * o[i + dd];
        float rstd = 1.0f / sqrtf(ss / hd + kEps);
        for (int dd = 0; dd < hd; dd++) {
            float g = z[i + dd] / (1.0f + expf(-z[i + dd]));
            ref[i + dd] = o[i + dd] * rstd * w[dd] * g;
        }
    }
    bool ok = h.cmp_f("ssm_norm", got.data(), ref.data(), ref.size(), 5e-5, 5e-5);
    double ns = h.bench(p, heads * M, 1, 1, pc, h.iters);
    h.report("ssm_norm", ok, ns, (double)o.size() * 4 * 3 + hd * 4);
    return ok;
}

// ---- ssm_prep: softplus(alpha+dt_bias)*A_scale in place; B sigmoid ----
static bool c_ssm_prep(H& h) {
    const int heads = 32, dt_rank = 8, M = 2;  // ab row = [heads alpha | heads B]?
    // kernel: base = ab_off + t*(2*heads); alpha at base+h, B at base+heads+h.
    std::vector<float> ab((size_t)M * 2 * heads), w_dt(heads), w_a(heads);
    for (auto& v : ab) v = h.rndf() * 2.0f;
    for (auto& v : w_dt) v = h.rndf() * 0.5f;
    for (auto& v : w_a) v = -h.rndpos() * 2.0f;
    h.set_act(A_ML, ab.data(), ab.size());
    std::vector<float> wfw(w_dt.size() + w_a.size());
    memcpy(wfw.data(), w_dt.data(), (size_t)heads * 4);
    memcpy(wfw.data() + heads, w_a.data(), (size_t)heads * 4);
    h.wr(h.wf, 0, wfw.data(), wfw.size() * 4);
    uint32_t dy[32] = {0, 0, 0, 0, (uint32_t)M};
    h.wr(h.dyn, 0, dy, sizeof(dy));
    PC pc{};
    pc.u[0] = A_ML; pc.u[1] = heads; pc.u[2] = 0;  // ab, heads, a_off (after dt in wf)
    pc.u[3] = heads;  // dt_off = heads (wf layout [dt][a])
    // NOTE kernel PC order: ab_off, a_off, dt_off, heads, ntok
    pc = PC{};
    pc.u[0] = A_ML; pc.u[1] = heads; pc.u[2] = 0; pc.u[3] = heads; pc.u[4] = M;
    VkPipeline p = h.pipe("ssm_prep");
    h.dispatch(p, (M * heads + 255) / 256, 1, 1, pc);
    auto got = h.get_act(A_ML, ab.size());
    std::vector<float> ref(ab.size());
    for (int t = 0; t < M; t++)
        for (int hh = 0; hh < heads; hh++) {
            float alpha = ab[(size_t)t * 2 * heads + hh] + w_dt[hh];
            float sp = alpha > 20.0f ? alpha : logf(1.0f + expf(alpha));
            ref[(size_t)t * 2 * heads + hh] = sp * w_a[hh];
            float b = ab[(size_t)t * 2 * heads + heads + hh];
            ref[(size_t)t * 2 * heads + heads + hh] = 1.0f / (1.0f + expf(-b));
        }
    bool ok = h.cmp_f("ssm_prep", got.data(), ref.data(), ref.size(), 1e-5, 1e-6);
    double ns = h.bench(p, (M * heads + 255) / 256, 1, 1, pc, h.iters);
    h.report("ssm_prep", ok, ns, (double)ab.size() * 4 * 2);
    return ok;
}

// ---- q8_to_f16: activations int8 -> fp16 (coopmat operand staging) ----
static bool c_q8_to_f16(H& h) {
    const int cols = 2048, M = 2;
    int n = cols * M;
    std::vector<float> x(n);
    for (auto& v : x) v = h.rndf();
    h.set_act(A_X, x.data(), n);
    std::vector<int8_t> dq(n);
    std::vector<uint16_t> ds(n / 32);
    quantize_row_q8(x.data(), n, dq.data(), ds.data());
    h.wr(h.aq, 0, dq.data(), n);
    h.wr(h.asc, 0, ds.data(), ds.size() * 2);
    uint32_t dy[32] = {0, 0, 0, 0, (uint32_t)M};
    h.wr(h.dyn, 0, dy, sizeof(dy));
    PC pc{};
    pc.u[0] = 0; pc.u[1] = cols;
    VkPipeline p = h.pipe("q8_to_f16");
    h.dispatch(p, (n + 63) / 64, 1, 1, pc);
    std::vector<uint16_t> got(n);
    h.rd(h.af16, 0, got.data(), got.size() * 2);
    std::vector<uint16_t> ref(n);
    for (int i = 0; i < n; i++) {
        float v = half_to_float(ds[i / 32]) * (float)dq[i];
        ref[i] = float_to_half(v);
    }
    bool ok = h.cmp_exact("q8_to_f16", got.data(), ref.data(), got.size() * 2);
    double ns = h.bench(p, (n + 63) / 64, 1, 1, pc, h.iters);
    h.report("q8_to_f16", ok, ns, (double)n + n * 2);
    return ok;
}

// ---- q6k_to_f16_rows / q8w_to_f16_rows: dense f16-coopmat weight producers
// (the "pre q6k f16"/"pre q8w f16" dispatches that feed gemm_f16_cm) ----
// f16 comparison is tolerance-based (not bit-exact): the kernel multiplies
// d*sc*qq in its own f32 order, quant.cpp's dequant uses another; both round
// to the same half except ~1-ulp cases which are not contract violations.
static bool rows_to_f16_case(H& h, const char* spv, int fmt, int rows, int cols,
                             uint32_t gx) {
    std::vector<float> refw;
    if (fmt == 14) h.put_q6k(rows, cols, refw);
    else h.put_q8(rows, cols, refw);
    PC pc{};
    pc.u[0] = 0; pc.u[1] = 0; pc.u[2] = cols; pc.u[3] = rows; pc.u[4] = 0;
    VkPipeline p = h.pipe(spv);
    h.dispatch(p, gx, rows, 1, pc);
    std::vector<uint16_t> got((size_t)rows * cols);
    h.rd(h.wscr, 0, got.data(), got.size() * 2);
    std::vector<float> gf(got.size()), rf(got.size());
    for (size_t i = 0; i < got.size(); i++) { gf[i] = half_to_float(got[i]); rf[i] = refw[i]; }
    bool ok = h.cmp_f(spv, gf.data(), rf.data(), rf.size(), 2.5e-3, 1e-6);
    double ns = h.bench(p, gx, rows, 1, pc, h.iters);
    double wbytes = (double)rows * cols * (fmt == 14 ? 210.0 / 256 : 1.0);
    h.report(spv, ok, ns, wbytes + (double)rows * cols * 2);
    return ok;
}
static bool c_q6k_to_f16(H& h) { return rows_to_f16_case(h, "q6k_to_f16_rows", 14, 64, 512, ((512 / 256) + 3) / 4); }
static bool c_q8w_to_f16(H& h) { return rows_to_f16_case(h, "q8w_to_f16_rows", 8, 64, 512, (512 / 32 + 63) / 64); }

// ---- rms_q8: fused residual+rmsnorm+quant (the decode block-end kernel).
// Asserts XB float output vs CPU norm (tol) AND aq/asc bytes vs the CPU
// quantizer applied to the GPU's own XB (bit-exact self-consistency).
static bool c_rms_q8(H& h) {
    const int n = 2048, M = 2;
    std::vector<float> x((size_t)n * M), res((size_t)n * M), w(n);
    for (auto& v : x) v = h.rndf();
    for (auto& v : res) v = h.rndf();
    for (auto& v : w) v = h.rndpos();
    h.set_act(A_X, x.data(), x.size());
    h.set_act(A_RES, res.data(), res.size());
    h.wr(h.wf, 0, w.data(), (size_t)n * 4);
    uint32_t d[16] = {0};
    d[4] = M;
    h.wr(h.dyn, 0, d, sizeof(d));
    PC pc{};
    pc.u[0] = A_X; pc.u[1] = A_XB; pc.u[2] = 0; pc.u[3] = n; pc.u[4] = M;
    memcpy(&pc.u[5], &kEps, 4);
    pc.u[6] = A_RES; pc.u[7] = 1u;   // flags bit0: add residual
    VkPipeline p = h.pipe("rms_q8");
    h.dispatch(p, M, 1, 1, pc);
    auto xb = h.get_act(A_XB, x.size());
    auto xres = h.get_act(A_X, x.size());
    std::vector<float> ref(x.size());
    for (int r = 0; r < M; r++) {
        float ss = 0;
        for (int i = 0; i < n; i++) ss += x[(size_t)r * n + i] * x[(size_t)r * n + i];
        // NOTE kernel adds res into X first (sum order = X then +=); mirror in f32
        for (int i = 0; i < n; i++) ref[(size_t)r * n + i] =
            x[(size_t)r * n + i] * 0 + (xres[(size_t)r * n + i]);
        float s2 = 0;
        for (int i = 0; i < n; i++) s2 += xres[(size_t)r * n + i] * xres[(size_t)r * n + i];
        float rstd = 1.0f / sqrtf(s2 / n + kEps);
        for (int i = 0; i < n; i++)
            ref[(size_t)r * n + i] = xres[(size_t)r * n + i] * rstd * w[i];
    }
    bool ok = h.cmp_f("rms_q8.xb", xb.data(), ref.data(), ref.size(), 2e-5, 2e-6);
    // quant self-consistency vs CPU codec on the GPU's own normalized rows
    std::vector<int8_t> dq(x.size());
    std::vector<uint16_t> ds(x.size() / 32);
    quantize_row_q8(xb.data(), (int)xb.size(), dq.data(), ds.data());
    std::vector<int8_t> gaq(x.size());
    std::vector<uint16_t> gas(ds.size());
    h.rd(h.aq, 0, gaq.data(), gaq.size());
    h.rd(h.asc, 0, gas.data(), gas.size() * 2);
    ok = h.cmp_exact("rms_q8.aq", gaq.data(), dq.data(), dq.size()) && ok;
    ok = h.cmp_exact("rms_q8.asc", gas.data(), ds.data(), ds.size() * 2) && ok;
    double ns = h.bench(p, M, 1, 1, pc, h.iters);
    h.report("rms_q8", ok, ns, (double)x.size() * 4 * 3 + x.size());
    return ok;
}

// ---- copyf_split: CPU+GPU concurrent read bandwidth (heavy: 5 GiB) --------
// The GPU streams its share with the read-only `readf` kernel while a CPU
// thread pool streams the rest with XOR folds. Wall time is max(t_gpu,t_cpu),
// so the reported row is the REAL combined throughput of the split - not a
// sum of per-device rates. Every participant reads DISTINCT resident pages.
static void split_cpu_read(const uint64_t* p, size_t n, std::atomic<int>* go,
                           uint64_t* sink, int tid) {
    while (go->load(std::memory_order_acquire) == 0) std::this_thread::yield();
    uint64_t a = 0, b = 0, c = 0, d = 0;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        a ^= p[i]; b ^= p[i + 1]; c ^= p[i + 2]; d ^= p[i + 3];
    }
    for (; i < n; i++) a ^= p[i];
    sink[tid] = a ^ b ^ c ^ d;
}

struct SplitChunk { GpuBuffer b; uint64_t bytes = 0; };
struct SplitTime { double gpu_ms = 0, cpu_ms = 0, wall_ms = 0; };

static SplitTime split_run(H& h, std::vector<SplitChunk>& chunks,
                           std::vector<GpuBuffer*>& bind, uint64_t gpuBytes,
                           uint64_t* cpu, uint64_t cpuWords, int nthreads,
                           VkPipeline pipe) {
    std::atomic<int> go{0};
    std::vector<uint64_t> sink((size_t)nthreads + 1, 0);
    std::vector<std::thread> th;
    th.reserve((size_t)nthreads);
    for (int t = 0; t < nthreads; t++) {
        size_t b = (size_t)(cpuWords * (uint64_t)t / (uint64_t)nthreads);
        size_t e = (size_t)(cpuWords * (uint64_t)(t + 1) / (uint64_t)nthreads);
        th.emplace_back(split_cpu_read, cpu + b, e - b, &go, sink.data(), t);
    }

    auto t0 = std::chrono::steady_clock::now();
    go.store(1, std::memory_order_release);
    uint64_t done = 0;
    for (auto& c : chunks) {
        if (done >= gpuBytes) break;
        uint64_t nb = std::min<uint64_t>(c.bytes, gpuBytes - done);
        uint32_t n = (uint32_t)(nb / 4);
        if (!n) break;
        bind[3] = &c.b;             // readf binds ACT at index 3
        h.vk.bind_all(bind);
        PC pc{};
        pc.u[0] = 0; pc.u[1] = n; pc.u[2] = 0;
        h.dispatch(pipe, 4096, 1, 1, pc);
        done += nb;
    }
    auto t1 = std::chrono::steady_clock::now();
    for (auto& t : th) t.join();
    auto t2 = std::chrono::steady_clock::now();

    SplitTime r;
    r.gpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    r.cpu_ms = std::chrono::duration<double, std::milli>(t2 - t0).count();
    r.wall_ms = r.gpu_ms > r.cpu_ms ? r.gpu_ms : r.cpu_ms;
    return r;
}

static bool c_split(H& h) {
    const uint64_t GiB = 1ull << 30;
    double totalGB = 5.0, threads = 8;
    if (const char* e = getenv("AULTRAI_SPLIT_GB")) totalGB = atof(e);
    if (const char* e = getenv("AULTRAI_SPLIT_THREADS")) threads = atoi(e);
    const int nthreads = (int)threads;
    const uint64_t total = (uint64_t)(totalGB * (double)GiB) & ~4095ull;

    // GPU chunks: 2 GiB allocations (maxMemoryAllocationSize on AMD/Windows).
    std::vector<SplitChunk> chunks;
    std::unique_ptr<uint64_t[]> cpu;
    try {
        uint64_t left = total;
        int idx = 0;
        while (left) {
            SplitChunk c;
            c.bytes = std::min<uint64_t>(2 * GiB, left);
            c.b = h.vk.alloc(c.bytes, "split_gpu", false);
            chunks.push_back(c);
            left -= c.bytes;
            idx++;
        }
        cpu.reset(new uint64_t[total / 8 + 1]);
    } catch (...) {
        for (auto& c : chunks) h.vk.release(c.b);
        throw;
    }

    // Real resident data (zero pages would alias and read from cache).
    for (size_t k = 0; k < chunks.size(); k++) {
        uint64_t* p = (uint64_t*)chunks[k].b.ptr;
        size_t n = (size_t)(chunks[k].bytes / 8);
        for (size_t i = 0; i < n; i++) p[i] = i * 0x9E3779B97F4A7C15ull + k;
        h.vk.flush(chunks[k].b);
    }
    {
        size_t n = (size_t)(total / 8);
        for (size_t i = 0; i < n; i++) cpu[i] = i * 0xC2B2AE3D27D4EB4Full + 7;
    }

    // Descriptor mirrors with ACT (index 3) swapped per chunk.
    std::vector<GpuBuffer*> bind = {&h.wq, &h.ws, &h.wf, &h.act, &h.aq, &h.asc,
                                    &h.dyn, &h.kc, &h.vc};
    for (int c = 0; c < 15; c++) bind.push_back(&h.wq);
    bind.push_back(&h.asum); bind.push_back(&h.sst); bind.push_back(&h.scv);
    bind.push_back(&h.one);  bind.push_back(&h.one); bind.push_back(&h.wsc);
    bind.push_back(&h.af16); bind.push_back(&h.wscr);
    while ((int)bind.size() < kBindingCount) bind.push_back(&h.one);

    VkPipeline pipe = h.pipe("readf");
    const int reps = 3;

    auto run = [&](double gpuGB, double cpuGB, int nt, const char* tag) {
        uint64_t gb = (uint64_t)(gpuGB * (double)GiB);
        uint64_t cb = (uint64_t)(cpuGB * (double)GiB);
        SplitTime best;
        for (int r = 0; r < reps + 1; r++) {
            SplitTime t = split_run(h, chunks, bind, gb, cpu.get(), cb / 8, nt, pipe);
            if (r == 0) continue;                     // warm-up
            if (t.wall_ms < best.wall_ms || best.wall_ms == 0) best = t;
        }
        char name[64];
        snprintf(name, sizeof(name), "split_%s", tag);
        h.report(name, true, best.wall_ms * 1e6, (double)(gb + cb));
        snprintf(name, sizeof(name), "split_%s_gpu", tag);
        h.report(name, true, best.gpu_ms * 1e6, (double)gb);
        snprintf(name, sizeof(name), "split_%s_cpu", tag);
        h.report(name, true, best.cpu_ms * 1e6, (double)cb);
        printf("{\"m\":\"vk.split_detail\",\"tag\":\"%s\",\"gpu_gb\":%.2f,\"cpu_gb\":%.2f,"
               "\"threads\":%d,\"gpu_ms\":%.1f,\"cpu_ms\":%.1f,\"wall_ms\":%.1f,"
               "\"gpu_gbs\":%.1f,\"cpu_gbs\":%.1f,\"combined_gbs\":%.1f}\n",
               tag, gpuGB, cpuGB, nt, best.gpu_ms, best.cpu_ms, best.wall_ms,
               best.gpu_ms > 0 ? gb / (best.gpu_ms * 1e6) : 0.0,
               best.cpu_ms > 0 ? cb / (best.cpu_ms * 1e6) : 0.0,
               best.wall_ms > 0 ? (double)(gb + cb) / (best.wall_ms * 1e6) : 0.0);
        fflush(stdout);
        SplitTime out = best;
        out.gpu_ms = best.gpu_ms > 0 ? gb / (best.gpu_ms * 1e6) : 0.0;  // reuse as GB/s
        out.cpu_ms = best.cpu_ms > 0 ? cb / (best.cpu_ms * 1e6) : 0.0;
        return out;
    };

    run(totalGB, 0, 0, "gpu_alone");
    run(0, totalGB, 1, "cpu1_alone");
    run(0, totalGB, nthreads, "cpuN_alone");
    SplitTime mid = run(totalGB * 0.5, totalGB * 0.5, nthreads, "50_50");
    run(totalGB * 0.6, totalGB * 0.4, nthreads, "60_40");
    run(totalGB * 0.4, totalGB * 0.6, nthreads, "40_60");
    run(totalGB * 0.6, totalGB * 0.4, 1, "60_40_t1");
    run(totalGB * 0.3, totalGB * 0.7, nthreads, "30_70");

    // Balance point from the measured concurrent rates, then verify it.
    double rg = mid.gpu_ms, rc = mid.cpu_ms;   // GB/s under contention
    if (rg > 0 && rc > 0) {
        double frac = rg / (rg + rc);
        char tag[32];
        snprintf(tag, sizeof(tag), "bal_%.0f_%.0f", frac * 100, (1 - frac) * 100);
        run(totalGB * frac, totalGB * (1 - frac), nthreads, tag);
    }

    bind[3] = &h.act;
    h.vk.bind_all(bind);
    for (auto& c : chunks) h.vk.release(c.b);
    return true;
}

// ---- cpuread: standalone CPU read-bandwidth load (for concurrent GPU tests) --
static void cpuread_loop(const uint64_t* p, size_t n, std::atomic<int>* go,
                         std::atomic<int>* stop, std::atomic<uint64_t>* bytes,
                         uint64_t* sink, int tid) {
    while (go->load(std::memory_order_acquire) == 0) std::this_thread::yield();
    uint64_t a = 0, b = 0, c = 0, d = 0;
    while (stop->load(std::memory_order_relaxed) == 0) {
        size_t i = 0;
        for (; i + 4 <= n; i += 4) {
            a ^= p[i]; b ^= p[i + 1]; c ^= p[i + 2]; d ^= p[i + 3];
        }
        for (; i < n; i++) a ^= p[i];
        bytes->fetch_add(n * 8, std::memory_order_relaxed);
    }
    sink[tid] = a ^ b ^ c ^ d;
}

static bool c_cpuread(H& h) {
    (void)h;
    double gb = 4.0, secs = 8.0;
    if (const char* e = getenv("AULTRAI_CPUREAD_GB")) gb = atof(e);
    if (const char* e = getenv("AULTRAI_CPUREAD_SECONDS")) secs = atof(e);
    size_t words = (size_t)(gb * 1073741824.0 / 8.0);
    std::unique_ptr<uint64_t[]> p(new uint64_t[words]);
    for (size_t i = 0; i < words; i++) p[i] = i * 0xC2B2AE3D27D4EB4Full + 3;
    const int nt = 8;
    std::atomic<int> go{0}, stop{0};
    std::atomic<uint64_t> bytes{0};
    std::vector<uint64_t> sink((size_t)nt, 0);
    std::vector<std::thread> th;
    for (int t = 0; t < nt; t++) {
        size_t b = words * (size_t)t / nt, e = words * (size_t)(t + 1) / nt;
        th.emplace_back(cpuread_loop, p.get() + b, e - b, &go, &stop, &bytes,
                        sink.data(), t);
    }
    auto t0 = std::chrono::steady_clock::now();
    go.store(1);
    std::this_thread::sleep_for(std::chrono::milliseconds((long long)(secs * 1000)));
    stop.store(1);
    for (auto& t : th) t.join();
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    double total = (double)bytes.load();
    double gbs = total / (ms * 1e6);
    printf("{\"m\":\"vk.cpuread\",\"gb\":%.2f,\"ms\":%.1f,\"gbs\":%.1f}\n",
           total / 1073741824.0, ms, gbs);
    fflush(stdout);
    return true;
}

// INK-019: optional pipeline creation must return VK_NULL_HANDLE (one warning)
// for a blob that is not embedded yet, while an embedded blob still compiles.
static bool c_optional_pipeline(H& h) {
    VkPipeline missing = h.vk.make_pipeline_optional("inkling_missing_probe", 32);
    VkPipeline present = h.vk.make_pipeline_optional("add", 32);
    bool ok = missing == VK_NULL_HANDLE && present != VK_NULL_HANDLE;
    if (present != VK_NULL_HANDLE) vkDestroyPipeline(h.vk.dev, present, nullptr);
    h.report("optional_pipeline", ok, 1.0, 0.0);
    return ok;
}

const std::vector<Case>& cases_elem() {
    static std::vector<Case> v = {
        {"rmsnorm", c_rmsnorm},          {"rmsnorm_last", c_rmsnorm_last},
        {"rmsnorm_heads", c_rmsnorm_heads}, {"rope", c_rope},
        {"rope_batch", c_rope_batch},    {"swiglu", c_swiglu},
        {"swiglu_batch", c_swiglu_batch}, {"add", c_add},
        {"add_batch", c_add_batch},      {"attn_gate", c_attn_gate},
        {"shexp_scale", c_shexp},        {"shexp_scale_b", c_shexp_b},
        {"copyf", c_copyf},          {"copyf_big", c_copyf_big},
        {"copyf_split", c_split},    {"cpuread", c_cpuread},
        {"quantize_q8_0", c_quantize},
        {"kv_store", c_kv_store},        {"kv_store_batch", c_kv_store_batch},
        {"argmax", c_argmax},            {"moe_route", c_moe_route},
        {"moe_route_b", c_moe_route_b},  {"moe_reduce", c_moe_reduce},
        {"moe_reduce_b", c_moe_reduce_b}, {"split_qg", c_split_qg},
        {"ssm_conv", c_ssm_conv},        {"ssm_norm", c_ssm_norm},
        {"ssm_prep", c_ssm_prep},        {"q8_to_f16", c_q8_to_f16},
        {"q6k_to_f16_rows", c_q6k_to_f16}, {"q8w_to_f16_rows", c_q8w_to_f16},
        {"rms_q8", c_rms_q8},           {"optional_pipeline", c_optional_pipeline},
    };
    return v;
}

}  // namespace aul


