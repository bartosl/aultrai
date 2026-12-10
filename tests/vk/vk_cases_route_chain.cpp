// VK microtests: M=1 fused MoE routing chain (DEC-ROUTER-TOPK).
// route_chain.comp has two modes in one pipeline:
//   mode 0: f32 router matmul, 2 expert rows per 64-lane subgroup (8/wg)
//   mode 1: probabilities + bias + top-k + renormalise/scale + the moe_sort_b
//           expert->list map, in one workgroup.
// The reference is the three production dispatches (gemm_f32 -> moe_route_b ->
// moe_sort_b) on the same weights/logits; the fused chain must write the same
// dyn words (ids, weight bits, map prefix, total, list, compact/flat lists).
// A CPU double reference checks that mode 1 still applies the exact rule:
// top-k of (p + bias), renormalise at 6.103515625e-5, routed scale.
#include "vk_harness.h"
#include <algorithm>
#include <cmath>

namespace aul {

namespace {
constexpr int kRows = 160;   // MiniCPM5 n_expert
constexpr int kCols = 2048;  // MiniCPM5 n_embd (router K)
constexpr int kTop = 16;

struct Fixture {
    int m = 1;
    int n_exp = kRows;
    int k = kTop;
    int cols = kCols;
    bool sigmoid = true;
    bool bias = false;
    float scale = 1.0f;
    std::vector<float> w, b, x;
};

uint32_t map_off(const Fixture& f) { return 16u + 2u * (uint32_t)f.m * (uint32_t)f.k; }
uint32_t compact_off(const Fixture& f) {
    return map_off(f) + 2u + 2u * (uint32_t)f.n_exp + (uint32_t)f.m * (uint32_t)f.k + 64u;
}

void fill(H& h, Fixture& f) {
    f.w.resize((size_t)f.n_exp * f.cols);
    for (auto& v : f.w) v = h.rndf();
    h.wr(h.wf, 0, f.w.data(), f.w.size() * 4);
    f.b.resize((size_t)f.n_exp);
    for (auto& v : f.b) v = h.rndf() * 0.5f;
    h.wr(h.wf, f.w.size() * 4, f.b.data(), f.b.size() * 4);
    // Scaled input keeps router logits in a top-k-stable range (a saturated
    // sigmoid would make many probabilities tie at 1.0).
    f.x.resize((size_t)f.m * f.cols);
    for (auto& v : f.x) v = h.rndf() * 0.05f;
    h.set_act(A_Q, f.x.data(), f.x.size());
    uint32_t mm = (uint32_t)f.m;
    h.wr(h.dyn, 4 * 4, &mm, 4);
    uint32_t co = compact_off(f);
    h.wr(h.dyn, 5 * 4, &co, 4);
}

uint32_t flags_of(const Fixture& f) {
    return (f.sigmoid ? 1u : 0u) | (f.bias ? 2u : 0u);
}
uint32_t bias_off(const Fixture& f) {
    return f.bias ? (uint32_t)f.w.size() : 0u;
}

void run_old(H& h, const Fixture& f, uint32_t logits) {
    PC g{};
    g.u[0] = 0;                                  // wf_off
    g.u[1] = A_Q;                                // x_off
    g.u[2] = logits;                             // out_off
    g.u[3] = (uint32_t)f.n_exp;
    g.u[4] = (uint32_t)f.cols;
    g.u[5] = (uint32_t)f.m;
    g.u[6] = (uint32_t)f.n_exp;
    h.dispatch(h.pipe("gemm_f32"), (uint32_t)f.n_exp, (uint32_t)f.m, 1, g);

    PC r{};
    r.u[0] = logits;
    r.u[1] = (uint32_t)f.n_exp;
    r.u[2] = (uint32_t)f.k;
    r.u[3] = (uint32_t)f.n_exp;
    r.u[4] = flags_of(f);
    r.u[5] = bias_off(f);
    memcpy(&r.u[6], &f.scale, 4);
    h.dispatch(h.pipe("moe_route_b"), 1, (uint32_t)f.m, 1, r);

    if (f.n_exp <= 512) {
        PC s{};
        s.u[0] = map_off(f);
        s.u[1] = (uint32_t)f.n_exp;
        s.u[2] = (uint32_t)f.k;
        s.u[3] = (uint32_t)f.m;
        h.dispatch(h.pipe("moe_sort_b"), 1, 1, 1, s);
    }
}

// Production path: one dispatch (mode 2), router + last-workgroup top-k/map.
// mode 3 is the AULTRAI_ROUTE_FAST path: 40-WG retile + rank top-k + shuffle
// scans, same PC layout, must write the same dyn bytes.
void run_new_mode(H& h, const Fixture& f, uint32_t logits, uint32_t mode) {
    PC r{};
    r.u[0] = mode;
    r.u[1] = 0;                                  // wf_off
    r.u[2] = A_Q;                                // x_off
    r.u[3] = logits;                             // logits_off
    r.u[4] = (uint32_t)f.n_exp;                  // rows
    r.u[5] = (uint32_t)f.cols;                   // cols
    r.u[6] = (uint32_t)f.m;                      // ntok
    r.u[7] = (uint32_t)f.k;                      // k == nslot
    r.u[8] = flags_of(f);
    r.u[9] = bias_off(f);
    memcpy(&r.u[10], &f.scale, 4);
    r.u[11] = map_off(f);
    const uint32_t rpw = (mode == 3u) ? 4u : 8u;
    h.dispatch(h.pipe("route_chain"), ((uint32_t)f.n_exp + rpw - 1u) / rpw,
               (uint32_t)f.m, 1, r);
}
void run_new(H& h, const Fixture& f, uint32_t logits) { run_new_mode(h, f, logits, 2u); }

// Same chain split into the two non-fused modes (matmul, then chain).
void run_new_split(H& h, const Fixture& f, uint32_t logits) {
    PC r{};
    r.u[0] = 0; r.u[1] = 0; r.u[2] = A_Q; r.u[3] = logits;
    r.u[4] = (uint32_t)f.n_exp; r.u[5] = (uint32_t)f.cols; r.u[6] = (uint32_t)f.m;
    r.u[7] = (uint32_t)f.n_exp;
    h.dispatch(h.pipe("route_chain"), ((uint32_t)f.n_exp + 7u) / 8u, (uint32_t)f.m, 1, r);

    PC c{};
    c.u[0] = 1; c.u[1] = logits; c.u[2] = (uint32_t)f.n_exp; c.u[3] = (uint32_t)f.k;
    c.u[4] = (uint32_t)f.k; c.u[5] = flags_of(f); c.u[6] = bias_off(f);
    memcpy(&c.u[7], &f.scale, 4); c.u[8] = map_off(f);
    h.dispatch(h.pipe("route_chain"), 1, 1, 1, c);
}

std::vector<uint32_t> read_dyn(H& h, const Fixture& f) {
    const size_t words = (size_t)compact_off(f) + 1032u;
    std::vector<uint32_t> d(words);
    h.rd(h.dyn, 0, d.data(), words * 4);
    return d;
}

// Compare the fused chain against the old three dispatches. ids/weights, the
// map prefix (start/cursor/total) and the compact/flat worklists must match
// exactly. The list *order inside one expert* is the old sort_b's atomicAdd
// order (not defined by the algorithm), so compare it as a multiset; the
// grouped consumers index the interval per expert and are order-independent.
bool cmp_chain(H& h, const char* name, const Fixture& f,
               const std::vector<uint32_t>& got, const std::vector<uint32_t>& ref) {
    const uint32_t mo = map_off(f);
    const uint32_t n = (uint32_t)f.n_exp;
    const uint32_t co = compact_off(f);
    bool ok = true;
    ok = h.cmp_exact((std::string(name) + "_dyn_ids").c_str(), got.data() + 16,
                     ref.data() + 16, (mo - 16u) * 4u) && ok;
    ok = h.cmp_exact((std::string(name) + "_dyn_map").c_str(), got.data() + mo,
                     ref.data() + mo, (2u + 2u * n) * 4u) && ok;
    ok = h.cmp_exact((std::string(name) + "_dyn_work").c_str(), got.data() + co,
                     ref.data() + co, 1032u * 4u) && ok;
    const uint32_t lb = mo + 2u + 2u * n;
    int bad = 0;
    for (uint32_t e = 0; e < n; e++) {
        const uint32_t s0 = ref[mo + 1u + e];
        const uint32_t s1 = (e + 1u < n) ? ref[mo + 2u + e] : ref[mo + 1u + n];
        std::vector<uint32_t> ea(got.begin() + lb + s0, got.begin() + lb + s1);
        std::vector<uint32_t> eb(ref.begin() + lb + s0, ref.begin() + lb + s1);
        std::sort(ea.begin(), ea.end());
        std::sort(eb.begin(), eb.end());
        if (ea != eb) {
            if (!bad++) printf("{\"m\":\"vk.%s_list.MISMATCH\",\"expert\":%u,\"got\":%u,\"ref\":%u}\n",
                               name, e, ea.empty() ? 0u : ea[0], eb.empty() ? 0u : eb[0]);
        }
    }
    if (bad) printf("{\"m\":\"vk.%s_list.MISMATCH\",\"nbad\":%d}\n", name, bad);
    return ok && bad == 0;
}

// CPU double reference for the rule, run on the GPU's own logits.
bool cpu_topk(const Fixture& f, const std::vector<float>& logits,
              const std::vector<uint32_t>& ids, const std::vector<uint32_t>& wbits) {
    std::vector<double> p((size_t)f.n_exp);
    if (f.sigmoid) {
        for (int i = 0; i < f.n_exp; i++) p[i] = 1.0 / (1.0 + std::exp(-(double)logits[i]));
    } else {
        // route_b's softmax is unnormalised: p_i = exp(logit_i - max), and the
        // weight divides by the sum of the *selected* p. Match that rule.
        double mx = -1e30;
        for (int i = 0; i < f.n_exp; i++) mx = std::max(mx, (double)logits[i]);
        for (int i = 0; i < f.n_exp; i++) p[i] = std::exp((double)logits[i] - mx);
    }
    std::vector<std::pair<double, int>> sel((size_t)f.n_exp);
    for (int i = 0; i < f.n_exp; i++)
        sel[i] = {p[i] + (f.bias ? (double)f.b[i] : 0.0), i};
    std::stable_sort(sel.begin(), sel.end(),
                     [](const auto& a, const auto& b) { return a.first > b.first; });
    double ws = 0.0;
    for (int j = 0; j < f.k; j++) ws += p[sel[j].second];
    ws = std::max(ws, 6.103515625e-5);
    int bad = 0;
    for (int j = 0; j < f.k; j++) {
        const int want = sel[j].second;
        const int got = (int)ids[(size_t)j];
        if (got != want) {
            if (!bad++) printf("{\"m\":\"vk.route_chain_cpu_id\",\"slot\":%d,\"got\":%d,\"ref\":%d}\n",
                               j, got, want);
        }
        const double rw = p[want] / ws * f.scale;
        const float gw = uintBitsToFloat(wbits[(size_t)j]);
        if (std::fabs((double)gw - rw) > 2e-6 + 1e-5 * std::fabs(rw)) {
            if (!bad++) printf("{\"m\":\"vk.route_chain_cpu_w\",\"slot\":%d,\"got\":%.9g,\"ref\":%.9g}\n",
                               j, gw, rw);
        }
    }
    if (bad) printf("{\"m\":\"vk.route_chain_cpu.MISMATCH\",\"nbad\":%d}\n", bad);
    return bad == 0;
}

bool chain_case(H& h, const char* name, const Fixture& in, uint32_t mode = 2u) {
    Fixture f = in;
    fill(h, f);
    run_old(h, f, A_LOGITS);
    std::vector<float> old_logits((size_t)f.m * f.n_exp);
    h.rd(h.act, (size_t)A_LOGITS * 4, old_logits.data(), old_logits.size() * 4);
    std::vector<uint32_t> old_dyn = read_dyn(h, f);

    run_new_mode(h, f, A_LOGITS, mode);
    std::vector<float> new_logits((size_t)f.m * f.n_exp);
    h.rd(h.act, (size_t)A_LOGITS * 4, new_logits.data(), new_logits.size() * 4);
    std::vector<uint32_t> new_dyn = read_dyn(h, f);

    bool ok = h.cmp_exact((std::string(name) + "_logits").c_str(), new_logits.data(),
                          old_logits.data(), new_logits.size() * 4);
    ok = cmp_chain(h, name, f, new_dyn, old_dyn) && ok;

    // CPU rule check on the first token (all tokens for m=1).
    std::vector<uint32_t> ids((size_t)f.k), wbits((size_t)f.k);
    for (int j = 0; j < f.k; j++) { ids[(size_t)j] = new_dyn[(size_t)16 + 2 * j]; wbits[(size_t)j] = new_dyn[(size_t)16 + 2 * j + 1]; }
    std::vector<float> tok0(new_logits.begin(), new_logits.begin() + f.n_exp);
    ok = cpu_topk(f, tok0, ids, wbits) && ok;

    // R2 assertion: every selected expert claims a unique rank/slot. A
    // collision means the tie-break rule was mis-transcribed.
    int collisions = 0;
    for (int a = 0; a < f.k; a++)
        for (int b = a + 1; b < f.k; b++)
            if (ids[(size_t)a] == ids[(size_t)b]) collisions++;
    if (collisions) printf("{\"m\":\"vk.%s_rank_collision\",\"n\":%d}\n", name, collisions);
    ok = (collisions == 0) && ok;

    h.report(name, ok, 1.0, (double)f.m * f.n_exp * f.cols * 4.0);
    return ok;
}

bool c_m1(H& h) {
    Fixture f; f.m = 1;
    return chain_case(h, "route_chain_m1_exact", f);
}
bool c_m2(H& h) {
    Fixture f; f.m = 2;
    return chain_case(h, "route_chain_m2_exact", f);
}
bool c_m7(H& h) {
    Fixture f; f.m = 7;
    return chain_case(h, "route_chain_m7_exact", f);
}
bool c_m32(H& h) {
    Fixture f; f.m = 32;
    return chain_case(h, "route_chain_m32_exact", f);
}
bool c_bias_softmax(H& h) {
    Fixture f; f.m = 1; f.sigmoid = false; f.bias = true; f.scale = 2.5f;
    return chain_case(h, "route_chain_bias_softmax_exact", f);
}
bool c_scale(H& h) {
    Fixture f; f.m = 1; f.scale = 3.0f;
    return chain_case(h, "route_chain_scale_bits_exact", f);
}

// AULTRAI_ROUTE_FAST (mode 3): R1 40-WG retile + R2 rank + R3 shuffle scans.
// Must be byte-identical to the three production dispatches (run_old).
bool cf_m1(H& h) { Fixture f; f.m = 1; return chain_case(h, "route_chain_fast_m1_exact", f, 3u); }
bool cf_m2(H& h) { Fixture f; f.m = 2; return chain_case(h, "route_chain_fast_m2_exact", f, 3u); }
bool cf_m7(H& h) { Fixture f; f.m = 7; return chain_case(h, "route_chain_fast_m7_exact", f, 3u); }
bool cf_m32(H& h) { Fixture f; f.m = 32; return chain_case(h, "route_chain_fast_m32_exact", f, 3u); }
bool cf_bias_softmax(H& h) {
    Fixture f; f.m = 1; f.sigmoid = false; f.bias = true; f.scale = 2.5f;
    return chain_case(h, "route_chain_fast_bias_softmax_exact", f, 3u);
}
bool cf_scale(H& h) {
    Fixture f; f.m = 1; f.scale = 3.0f;
    return chain_case(h, "route_chain_fast_scale_bits_exact", f, 3u);
}

// n_exp > 512 keeps the old two dispatches (the map's 512-slot limit); the
// fallback's top-k must still match the CPU rule.
bool c_n1024_fallback(H& h) {
    Fixture f; f.m = 1; f.n_exp = 1024; f.cols = 256; f.k = kTop;
    fill(h, f);
    run_old(h, f, A_LOGITS);
    std::vector<float> logits((size_t)f.n_exp);
    h.rd(h.act, (size_t)A_LOGITS * 4, logits.data(), logits.size() * 4);
    std::vector<uint32_t> dyn = read_dyn(h, f);
    std::vector<uint32_t> ids((size_t)f.k), wbits((size_t)f.k);
    for (int j = 0; j < f.k; j++) { ids[(size_t)j] = dyn[(size_t)16 + 2 * j]; wbits[(size_t)j] = dyn[(size_t)16 + 2 * j + 1]; }
    const bool ok = cpu_topk(f, logits, ids, wbits);
    h.report("route_chain_n1024_fallback", ok, 1.0, (double)f.n_exp * f.cols * 4.0);
    return ok;
}

// Per-dispatch timing of the five pieces (the profile label split). Not part
// of the baseline gate; informational for the A/B report.
bool c_bench(H& h) {
    Fixture f; f.m = 1;
    fill(h, f);
    const double router_bytes = (double)f.n_exp * f.cols * 4.0 * 2.0;
    const uint32_t logits = A_LOGITS;

    PC g{};
    g.u[0] = 0; g.u[1] = A_Q; g.u[2] = logits; g.u[3] = (uint32_t)f.n_exp;
    g.u[4] = (uint32_t)f.cols; g.u[5] = 1; g.u[6] = (uint32_t)f.n_exp;
    h.report("route_chain_bench_old_router", true,
             h.bench(h.pipe("gemm_f32"), (uint32_t)f.n_exp, 1, 1, g, h.iters), router_bytes);

    PC r{};
    r.u[0] = logits; r.u[1] = (uint32_t)f.n_exp; r.u[2] = (uint32_t)f.k;
    r.u[3] = (uint32_t)f.n_exp; r.u[4] = flags_of(f); r.u[5] = bias_off(f);
    memcpy(&r.u[6], &f.scale, 4);
    h.report("route_chain_bench_old_route_b", true,
             h.bench(h.pipe("moe_route_b"), 1, 1, 1, r, h.iters), 0.0);

    PC s{};
    s.u[0] = map_off(f); s.u[1] = (uint32_t)f.n_exp; s.u[2] = (uint32_t)f.k; s.u[3] = 1;
    h.report("route_chain_bench_old_sort_b", true,
             h.bench(h.pipe("moe_sort_b"), 1, 1, 1, s, h.iters), 0.0);

    PC m0{};
    m0.u[0] = 0; m0.u[1] = 0; m0.u[2] = A_Q; m0.u[3] = logits;
    m0.u[4] = (uint32_t)f.n_exp; m0.u[5] = (uint32_t)f.cols; m0.u[6] = 1;
    m0.u[7] = (uint32_t)f.n_exp;
    h.report("route_chain_bench_new_router", true,
             h.bench(h.pipe("route_chain"), ((uint32_t)f.n_exp + 7u) / 8u, 1, 1, m0, h.iters),
             router_bytes);

    PC c{};
    c.u[0] = 1; c.u[1] = logits; c.u[2] = (uint32_t)f.n_exp; c.u[3] = (uint32_t)f.k;
    c.u[4] = (uint32_t)f.k; c.u[5] = flags_of(f); c.u[6] = bias_off(f);
    memcpy(&c.u[7], &f.scale, 4); c.u[8] = map_off(f);
    h.report("route_chain_bench_new_chain", true,
             h.bench(h.pipe("route_chain"), 1, 1, 1, c, h.iters), 0.0);

    PC fz{};
    fz.u[0] = 2; fz.u[1] = 0; fz.u[2] = A_Q; fz.u[3] = logits;
    fz.u[4] = (uint32_t)f.n_exp; fz.u[5] = (uint32_t)f.cols; fz.u[6] = 1;
    fz.u[7] = (uint32_t)f.k; fz.u[8] = flags_of(f); fz.u[9] = bias_off(f);
    memcpy(&fz.u[10], &f.scale, 4); fz.u[11] = map_off(f);
    h.report("route_chain_bench_fused", true,
             h.bench(h.pipe("route_chain"), ((uint32_t)f.n_exp + 7u) / 8u, 1, 1, fz, h.iters),
             router_bytes);

    PC fz3 = fz;
    fz3.u[0] = 3;
    h.report("route_chain_bench_fast", true,
             h.bench(h.pipe("route_chain"), ((uint32_t)f.n_exp + 3u) / 4u, 1, 1, fz3, h.iters),
             router_bytes);
    return true;
}

// The two-mode split and the fused single dispatch must agree.
bool c_split(H& h) {
    Fixture f; f.m = 1;
    fill(h, f);
    run_new_split(h, f, A_LOGITS);
    std::vector<uint32_t> split = read_dyn(h, f);
    run_new(h, f, A_LOGITS);
    std::vector<uint32_t> fused = read_dyn(h, f);
    const bool ok = cmp_chain(h, "route_chain_split", f, fused, split);
    h.report("route_chain_split_exact", ok, 1.0, (double)f.n_exp * f.cols * 4.0);
    return ok;
}

}  // namespace

VK_REGISTER_CASE("route_chain_bench", c_bench);
VK_REGISTER_CASE("route_chain_split_exact", c_split);
VK_REGISTER_CASE("route_chain_m1_exact", c_m1);
VK_REGISTER_CASE("route_chain_m2_exact", c_m2);
VK_REGISTER_CASE("route_chain_m7_exact", c_m7);
VK_REGISTER_CASE("route_chain_m32_exact", c_m32);
VK_REGISTER_CASE("route_chain_bias_softmax_exact", c_bias_softmax);
VK_REGISTER_CASE("route_chain_scale_bits_exact", c_scale);
VK_REGISTER_CASE("route_chain_n1024_fallback", c_n1024_fallback);
VK_REGISTER_CASE("route_chain_fast_m1_exact", cf_m1);
VK_REGISTER_CASE("route_chain_fast_m2_exact", cf_m2);
VK_REGISTER_CASE("route_chain_fast_m7_exact", cf_m7);
VK_REGISTER_CASE("route_chain_fast_m32_exact", cf_m32);
VK_REGISTER_CASE("route_chain_fast_bias_softmax_exact", cf_bias_softmax);
VK_REGISTER_CASE("route_chain_fast_scale_bits_exact", cf_scale);

}  // namespace aul
