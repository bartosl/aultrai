// VK microtests: Inkling MoE routing (INK-026). Verifies the production
// moe_route.comp path with 128 experts, sigmoid + exp_probs_b bias, top-8,
// normalize (sum + 1e-20 equivalent), expert_weights_scale=8, and the
// route -> gate/up -> SITU -> down chain against a CPU reference.
#include "vk_harness.h"
#include <algorithm>
#include <cmath>

namespace aul {

static const int kE = 128, kK = 8, kH = 32, kD = 8;

static void cpu_route(const std::vector<float>& logits, const std::vector<float>& bias,
                      std::vector<int>& ids, std::vector<float>& weights) {
    std::vector<float> p(kE), score(kE);
    for (int i = 0; i < kE; i++) {
        p[i] = 1.0f / (1.0f + expf(-logits[i]));
        score[i] = p[i] + bias[i];
    }
    ids.assign(kK, 0);
    weights.assign(kK, 0.0f);
    float sum = 0.0f;
    for (int j = 0; j < kK; j++) {
        float best = -1.0e30f;
        int bi = 0;
        for (int i = 0; i < kE; i++)
            if (score[i] > best) { best = score[i]; bi = i; }
        ids[j] = bi;
        sum += p[bi];
        score[bi] = -1.0e30f;
    }
    const float ws = std::max(sum, 6.103515625e-5f);
    for (int j = 0; j < kK; j++) weights[j] = p[ids[j]] / ws * 8.0f;
}

static void dispatch_route(H& h, const std::vector<float>& logits, const std::vector<float>& bias,
                           std::vector<int>& ids, std::vector<float>& weights) {
    h.wr(h.wf, 0, bias.data(), bias.size() * 4);
    h.set_act(A_LOGITS, logits.data(), logits.size());
    PC pc{};
    pc.u[0] = A_LOGITS;
    pc.u[1] = (uint32_t)kE;
    pc.u[2] = (uint32_t)kK;
    pc.u[3] = 3u;                       // sigmoid + selection bias
    pc.u[4] = 0;                        // bias at wf[0]
    pc.u[5] = H::float2u(8.0f);         // expert_weights_scale
    h.dispatch(h.pipe("moe_route"), 1, 1, 1, pc);
    uint32_t r[2 * kK] = {};
    h.rd(h.dyn, 16 * 4, r, sizeof(r));
    ids.assign(kK, 0);
    weights.assign(kK, 0.0f);
    for (int j = 0; j < kK; j++) {
        ids[j] = (int)r[2 * j];
        weights[j] = uintBitsToFloat(r[2 * j + 1]);
    }
}

static bool run_route_case(H& h, const char* name) {
    std::vector<float> logits(kE), bias(kE);
    for (auto& v : logits) v = h.rndf();
    for (auto& v : bias) v = h.rndf() * 0.25f;
    std::vector<int> want_ids, got_ids;
    std::vector<float> want_w, got_w;
    cpu_route(logits, bias, want_ids, want_w);
    dispatch_route(h, logits, bias, got_ids, got_w);
    bool ok = true;
    for (int j = 0; j < kK; j++)
        if (got_ids[j] != want_ids[j]) { ok = false; break; }
    if (ok) {
        for (int j = 0; j < kK; j++) {
            const float d = fabsf(got_w[j] - want_w[j]);
            if (d > 1e-5f * std::max(1.0f, fabsf(want_w[j]))) { ok = false; break; }
        }
    }
    h.report(name, ok, 1.0, (double)kE * 4.0 * 2.0);
    return ok;
}

static bool c_route(H& h) { return run_route_case(h, "moe_route_inkling"); }

// All logits/bias equal: the selected set must be 8 distinct experts with
// weight 8/8 = 1.0. Tie order is implementation-defined (the reduction tree),
// so require determinism and validity rather than a specific order.
static bool c_ties(H& h) {
    std::vector<float> logits(kE, 0.0f), bias(kE, 0.0f);
    std::vector<int> ids, ids2;
    std::vector<float> w, w2;
    dispatch_route(h, logits, bias, ids, w);
    dispatch_route(h, logits, bias, ids2, w2);
    bool seen[kE] = {};
    bool ok = ids == ids2;
    for (int j = 0; j < kK; j++) {
        if (ids[j] < 0 || ids[j] >= kE || seen[ids[j]]) ok = false;
        else seen[ids[j]] = true;
        if (fabsf(w[j] - 1.0f) > 1e-5f) ok = false;
    }
    h.report("moe_route_inkling_ties", ok, 1.0, (double)kE * 4.0 * 2.0);
    return ok;
}

static float situ_ref(float g, float u) {
    const double beta = 4.0, lb = 25.0;
    return (float)((beta * tanh((double)g / beta) * (1.0 / (1.0 + exp(-(double)g)))) *
                   (lb * tanh((double)u / lb)));
}

// Full chain: route (GPU) -> gate/up (CPU fixtures) -> SITU (GPU) -> down (CPU).
static bool c_chain(H& h) {
    std::vector<float> logits(kE), bias(kE), x(kH);
    std::vector<float> wg((size_t)kE * kH), wu((size_t)kE * kH), wd((size_t)kE * kD * kH);
    for (auto& v : logits) v = h.rndf();
    for (auto& v : bias) v = h.rndf() * 0.25f;
    for (auto& v : x) v = h.rndf();
    for (auto& v : wg) v = h.rndf();
    for (auto& v : wu) v = h.rndf();
    for (auto& v : wd) v = h.rndf();

    std::vector<int> cid, gid;
    std::vector<float> cw, gw;
    cpu_route(logits, bias, cid, cw);
    dispatch_route(h, logits, bias, gid, gw);

    // GPU-selected experts feed the SITU kernel; CPU-selected ones the reference.
    std::vector<float> gate((size_t)kK * kH), up((size_t)kK * kH);
    for (int j = 0; j < kK; j++) {
        const int e = gid[j];
        for (int i = 0; i < kH; i++) {
            double g = 0.0, u = 0.0;
            for (int c = 0; c < kH; c++) {
                g += (double)wg[(size_t)e * kH + c] * (double)x[c];
                u += (double)wu[(size_t)e * kH + c] * (double)x[c];
            }
            gate[(size_t)j * kH + i] = (float)g;
            up[(size_t)j * kH + i] = (float)u;
        }
    }
    h.set_act(A_ML, gate.data(), gate.size());
    h.set_act(A_UP, up.data(), up.size());
    PC sp{};
    sp.u[0] = A_ML;
    sp.u[1] = A_UP;
    sp.u[2] = (uint32_t)(kK * kH);
    sp.u[3] = H::float2u(4.0f);
    sp.u[4] = H::float2u(25.0f);
    h.dispatch(h.pipe("situ"), (uint32_t)((kK * kH + 255) / 256), 1, 1, sp);
    std::vector<float> got((size_t)kK * kH);
    h.rd(h.act, (size_t)A_ML * 4, got.data(), got.size() * 4);

    bool ok = true;
    for (int d = 0; d < kD && ok; d++) {
        double want = 0.0, gpu = 0.0;
        for (int j = 0; j < kK; j++) {
            // reference: CPU route + CPU gate/up + CPU SITU + CPU down
            const int e = cid[j];
            double g = 0.0, u = 0.0;
            for (int c = 0; c < kH; c++) {
                g += (double)wg[(size_t)e * kH + c] * (double)x[c];
                u += (double)wu[(size_t)e * kH + c] * (double)x[c];
            }
            const double act = situ_ref((float)g, (float)u);
            double dn = 0.0;
            for (int c = 0; c < kH; c++)
                dn += (double)wd[((size_t)e * kD + d) * kH + c] * act;
            want += cw[j] * dn;

            // GPU: kernel route weight + GPU SITU output + CPU down
            const int ge = gid[j];
            double dg = 0.0;
            for (int c = 0; c < kH; c++)
                dg += (double)wd[((size_t)ge * kD + d) * kH + c] * got[(size_t)j * kH + c];
            gpu += gw[j] * dg;
        }
        if (fabs(gpu - want) > 1e-5 * std::max(1.0, fabs(want))) ok = false;
    }
    h.report("moe_route_inkling_chain", ok, 1.0, 1024.0);
    return ok;
}

VK_REGISTER_CASE("moe_route_inkling", c_route);
VK_REGISTER_CASE("moe_route_inkling_ties", c_ties);
VK_REGISTER_CASE("moe_route_inkling_chain", c_chain);

}  // namespace aul
