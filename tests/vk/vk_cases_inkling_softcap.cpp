// INK-027: final logit softcap (softcap.comp) vs a CPU reference:
//   out = cap * tanh(x / cap), cap = 30, in place.
// Covers zero, +/-1, +/-cap, +/-1e3, +/-1e6, +/-1e30, n=1/odd/200058, and
// verifies the padded columns after n are untouched.
#include "vk_harness.h"
#include <algorithm>
#include <cmath>

namespace aul {

static const int kCap = 30;
static const float kCapF = 30.0f;

static std::vector<double> ref_softcap(const std::vector<float>& x) {
    std::vector<double> r(x.size());
    for (size_t i = 0; i < x.size(); i++)
        r[i] = (double)(kCapF * tanhf(x[i] / kCapF));
    return r;
}

static PC softcap_pc(uint32_t n) {
    PC pc{};
    pc.u[0] = A_LOGITS;
    pc.u[1] = n;
    pc.u[2] = H::float2u(kCapF);
    return pc;
}

static void run_softcap(H& h, uint32_t n) {
    h.dispatch(h.pipe("softcap"), (n + 255u) / 256u, 1, 1, softcap_pc(n));
}

static bool check_out(H& h, const char* name, const std::vector<float>& x) {
    std::vector<float> got = h.get_act(A_LOGITS, x.size());
    const std::vector<double> ref = ref_softcap(x);
    bool ok = h.cmp(name, got.data(), ref.data(), got.size(), 1e-6, 1e-7);
    bool fin = true;
    for (float v : got) {
        if (!std::isfinite(v) || std::fabs(v) > kCapF + 1e-5f) fin = false;
    }
    if (!fin) {
        printf("{\"m\":\"vk.%s.BOUNDS\",\"bad\":1}\n", name);
        ok = false;
    }
    return ok;
}

// ---- n=1, huge positive ----------------------------------------------------
static bool c_softcap_single(H& h) {
    std::vector<float> x = {1.0e30f};
    h.set_act(A_LOGITS, x.data(), x.size());
    run_softcap(h, 1);
    bool ok = check_out(h, "softcap_single", x);
    h.set_act(A_LOGITS, x.data(), x.size());
    const double ns = h.bench(h.pipe("softcap"), 1, 1, 1, softcap_pc(1), h.iters);
    h.report("softcap_single", ok, ns, 8.0);
    return ok;
}

// ---- edge values, odd n ----------------------------------------------------
static bool c_softcap_edges(H& h) {
    const std::vector<float> x = {0.0f,  1.0f,   -1.0f,  30.0f,  -30.0f,
                                  1e3f,  -1e3f,  1e6f,   -1e6f,  1e30f,
                                  -1e30f, 0.5f,  -0.5f}; // 13 = odd
    h.set_act(A_LOGITS, x.data(), x.size());
    run_softcap(h, (uint32_t)x.size());
    bool ok = check_out(h, "softcap_edges", x);
    h.set_act(A_LOGITS, x.data(), x.size());
    const uint32_t n = (uint32_t)x.size();
    const double ns = h.bench(h.pipe("softcap"), (n + 255) / 256, 1, 1, softcap_pc(n), h.iters);
    h.report("softcap_edges", ok, ns, (double)n * 8.0);
    return ok;
}

// ---- production n=200058, mixed values, padded tail untouched --------------
static bool c_softcap_vocab(H& h) {
    const uint32_t n = 200058;
    std::vector<float> x(n);
    for (uint32_t i = 0; i < n; i++) {
        x[i] = ((float)(i % 4001) - 2000.0f) * 0.25f;
        if (i % 50000 == 0) x[i] = (i & 1) ? 1e30f : -1e30f; // include extremes
    }
    std::vector<float> tail(8, 12345.0f);
    h.set_act(A_LOGITS, x.data(), x.size());
    h.set_act(A_LOGITS + n, tail.data(), tail.size());
    run_softcap(h, n);
    bool ok = check_out(h, "softcap_vocab", x);
    std::vector<float> gotTail = h.get_act(A_LOGITS + n, tail.size());
    if (!std::equal(tail.begin(), tail.end(), gotTail.begin())) {
        printf("{\"m\":\"vk.softcap_vocab.PADDED_TOUCHED\",\"bad\":1}\n");
        ok = false;
    }
    h.set_act(A_LOGITS, x.data(), x.size());
    const double ns = h.bench(h.pipe("softcap"), (n + 255) / 256, 1, 1, softcap_pc(n), h.iters);
    h.report("softcap_vocab", ok, ns, (double)n * 8.0);
    return ok;
}

// ---- odd n, padded tail untouched -----------------------------------------
static bool c_softcap_odd(H& h) {
    const uint32_t n = 200059; // odd
    std::vector<float> x(n);
    for (uint32_t i = 0; i < n; i++) x[i] = ((float)(i % 997) - 498.0f) * 1.5f;
    x[n - 1] = -1e6f;
    std::vector<float> tail(8, -777.0f);
    h.set_act(A_LOGITS, x.data(), x.size());
    h.set_act(A_LOGITS + n, tail.data(), tail.size());
    run_softcap(h, n);
    bool ok = check_out(h, "softcap_odd", x);
    std::vector<float> gotTail = h.get_act(A_LOGITS + n, tail.size());
    if (!std::equal(tail.begin(), tail.end(), gotTail.begin())) {
        printf("{\"m\":\"vk.softcap_odd.PADDED_TOUCHED\",\"bad\":1}\n");
        ok = false;
    }
    const double ns = h.bench(h.pipe("softcap"), (n + 255) / 256, 1, 1, softcap_pc(n), h.iters);
    h.report("softcap_odd", ok, ns, (double)n * 8.0);
    return ok;
}

// ---- all zeros -------------------------------------------------------------
static bool c_softcap_zeros(H& h) {
    const uint32_t n = 200058;
    std::vector<float> x(n, 0.0f);
    h.set_act(A_LOGITS, x.data(), x.size());
    run_softcap(h, n);
    bool ok = check_out(h, "softcap_zeros", x);
    h.set_act(A_LOGITS, x.data(), x.size());
    const double ns = h.bench(h.pipe("softcap"), (n + 255) / 256, 1, 1, softcap_pc(n), h.iters);
    h.report("softcap_zeros", ok, ns, (double)n * 8.0);
    return ok;
}

VK_REGISTER_CASE("softcap_single", c_softcap_single);
VK_REGISTER_CASE("softcap_edges", c_softcap_edges);
VK_REGISTER_CASE("softcap_vocab", c_softcap_vocab);
VK_REGISTER_CASE("softcap_odd", c_softcap_odd);
VK_REGISTER_CASE("softcap_zeros", c_softcap_zeros);

} // namespace aul
