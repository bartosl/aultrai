// VK microtests: clip_l2 (Inkling Q/K/R per-head L2 clip + optional scale).
// Reference order: y = x * scale, then y * min(1, t/||y||). The CPU reference
// must use that same order; scale is indexed [head][dim]. Shapes mirror the
// model: Q 24x128 (scale), K 8x128 (no scale), R 24x16 (scale); plus generic,
// multi-token batch, zero/1e6 edges and an explicit scale-before-norm case.
#include "vk_harness.h"
#include <algorithm>

namespace aul {

enum class ClipFill { Random, Zero, Large };

static bool run_clip(H& h, const char* name, int n, int heads, bool use_scale,
                     bool inplace, float threshold, ClipFill fill, int tokens = 1,
                     const std::vector<float>* fixed_x = nullptr,
                     const std::vector<float>* fixed_scale = nullptr) {
    const int rows = tokens * heads;
    const int stride = n + 3; // explicit padded row stride
    const size_t count = (size_t)rows * (size_t)n;
    std::vector<float> x((size_t)rows * stride), scale(use_scale ? (size_t)heads * n : 0);
    if (fixed_x) {
        if (fixed_x->size() != x.size()) {
            h.report(name, false, 1.0, 0.0);
            return false;
        }
        x = *fixed_x;
    } else {
        for (int r = 0; r < rows; r++) {
            for (int i = 0; i < stride; i++) {
                float v = 0.0f;
                if (fill == ClipFill::Random) v = h.rndf();
                else if (fill == ClipFill::Large) v = (i & 1) ? -1e6f : 1e6f;
                x[(size_t)r * stride + i] = v;
            }
        }
    }
    if (use_scale) {
        if (fixed_scale) {
            if (fixed_scale->size() != scale.size()) {
                h.report(name, false, 1.0, 0.0);
                return false;
            }
            scale = *fixed_scale;
        } else {
            for (auto& v : scale) v = 0.5f + h.rndpos();
        }
    }

    const uint32_t x_off = A_Q;
    const uint32_t out_off = inplace ? A_Q : A_TMP;
    h.set_act(x_off, x.data(), x.size());
    if (use_scale) h.wr(h.wf, 0, scale.data(), scale.size() * 4);

    PC pc{};
    pc.u[0] = x_off;
    pc.u[1] = out_off;
    pc.u[2] = use_scale ? 0u : 0xFFFFFFFFu;
    pc.u[3] = (uint32_t)rows;
    pc.u[4] = (uint32_t)n;
    pc.u[5] = (uint32_t)stride;
    pc.u[6] = H::float2u(threshold);
    pc.u[7] = (uint32_t)heads;
    h.dispatch(h.pipe("clip_l2"), (uint32_t)rows, 1, 1, pc);

    std::vector<float> got((size_t)rows * (size_t)stride);
    h.rd(h.act, (size_t)out_off * 4, got.data(), got.size() * 4);
    std::vector<float> flat(count);
    std::vector<double> ref(count);
    const double t = (double)threshold;
    for (int r = 0; r < rows; r++) {
        const int head = r % heads;
        // Scale first: the reference normalizes the scaled vector.
        double ss = 0.0;
        for (int i = 0; i < n; i++) {
            const double s = use_scale ? (double)scale[(size_t)head * (size_t)n + (size_t)i] : 1.0;
            const double y = (double)x[(size_t)r * stride + i] * s;
            ss += y * y;
        }
        const double normy = sqrt(ss);
        const double denom = std::max(normy, t);
        const double k = denom > 0.0 ? std::min(1.0, t / denom) : 1.0;
        for (int i = 0; i < n; i++) {
            const size_t j = (size_t)r * (size_t)n + (size_t)i;
            flat[j] = got[(size_t)r * stride + i];
            const double s = use_scale ? (double)scale[(size_t)head * (size_t)n + (size_t)i] : 1.0;
            ref[j] = (double)x[(size_t)r * stride + i] * s * k;
        }
    }
    const bool ok = h.cmp(name, flat.data(), ref.data(), count, 1e-5, 1e-6);
    h.report(name, ok, 1.0, (double)count * 4.0 * 2.0);
    return ok;
}

static bool c_clip_q(H& h)      { return run_clip(h, "clip_q", 128, 24, true, false, 22.627416610717773f, ClipFill::Random); }
static bool c_clip_k(H& h)      { return run_clip(h, "clip_k", 128, 8, false, true, 22.627416610717773f, ClipFill::Random); }
static bool c_clip_r(H& h)      { return run_clip(h, "clip_r", 16, 24, true, false, 8.0f, ClipFill::Random); }
static bool c_clip_generic(H& h){ return run_clip(h, "clip_generic", 64, 3, true, true, 5.0f, ClipFill::Random); }
static bool c_clip_batch(H& h)  { return run_clip(h, "clip_batch", 32, 4, true, false, 7.0f, ClipFill::Random, 3); }
static bool c_clip_zero(H& h)   { return run_clip(h, "clip_zero", 32, 2, false, true, 22.627416610717773f, ClipFill::Zero); }
static bool c_clip_large(H& h)  { return run_clip(h, "clip_large", 32, 2, false, false, 22.627416610717773f, ClipFill::Large); }

// Explicit counterexample: x=[1,0], scale=[2,1], t=1.5.
// Scale-before-norm -> [1.5, 0]; the old scale-after-norm kernel gives [2, 0].
static bool c_clip_order(H& h) {
    std::vector<float> x(5, 0.0f); // one row, stride = 2 + 3
    x[0] = 1.0f;
    std::vector<float> s = {2.0f, 1.0f};
    return run_clip(h, "clip_order", 2, 1, true, false, 1.5f, ClipFill::Random, 1, &x, &s);
}

// Mixed Q/R with deterministic non-uniform scales (the real Q/R path).
static bool c_clip_mixed(H& h) {
    std::vector<float> sq((size_t)24 * 128), sr((size_t)24 * 16);
    for (size_t i = 0; i < sq.size(); i++) sq[i] = (i % 3 == 0) ? 2.0f : ((i % 3 == 1) ? 0.5f : 1.25f);
    for (size_t i = 0; i < sr.size(); i++) sr[i] = (i % 2) ? 3.0f : 0.25f;
    const bool q = run_clip(h, "clip_mixed_q", 128, 24, true, false, 22.627416610717773f,
                            ClipFill::Random, 1, nullptr, &sq);
    const bool r = run_clip(h, "clip_mixed_r", 16, 24, true, true, 8.0f,
                            ClipFill::Random, 1, nullptr, &sr);
    return q && r;
}

VK_REGISTER_CASE("clip_q", c_clip_q);
VK_REGISTER_CASE("clip_k", c_clip_k);
VK_REGISTER_CASE("clip_r", c_clip_r);
VK_REGISTER_CASE("clip_generic", c_clip_generic);
VK_REGISTER_CASE("clip_batch", c_clip_batch);
VK_REGISTER_CASE("clip_zero", c_clip_zero);
VK_REGISTER_CASE("clip_large", c_clip_large);
VK_REGISTER_CASE("clip_order", c_clip_order);
VK_REGISTER_CASE("clip_mixed", c_clip_mixed);

}  // namespace aul
