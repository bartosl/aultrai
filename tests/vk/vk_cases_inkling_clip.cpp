// VK microtests: clip_l2 (Inkling Q/K/R per-head L2 clip + optional scale).
// CPU reference uses the same formula: x * t / max(||x||, t), with scale
// indexed [head][dim]. Shapes mirror the model: Q 24x128 (scale),
// K 8x128 (no scale), R 24x16 (scale); plus a generic n and zero/1e6 edges.
#include "vk_harness.h"
#include <algorithm>

namespace aul {

enum class ClipFill { Random, Zero, Large };

static bool run_clip(H& h, const char* name, int n, int heads, bool use_scale,
                     bool inplace, float threshold, ClipFill fill, int tokens = 1) {
    const int rows = tokens * heads;
    const int stride = n + 3; // explicit padded row stride
    const size_t count = (size_t)rows * (size_t)n;
    std::vector<float> x((size_t)rows * stride), scale(use_scale ? (size_t)heads * n : 0);
    for (int r = 0; r < rows; r++) {
        for (int i = 0; i < stride; i++) {
            float v = 0.0f;
            if (fill == ClipFill::Random) v = h.rndf();
            else if (fill == ClipFill::Large) v = (i & 1) ? -1e6f : 1e6f;
            x[(size_t)r * stride + i] = v;
        }
    }
    if (use_scale)
        for (auto& v : scale) v = 0.5f + h.rndpos();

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
        double ss = 0.0;
        for (int i = 0; i < n; i++) {
            const double v = x[(size_t)r * stride + i];
            ss += v * v;
        }
        const double absx = sqrt(ss);
        const double denom = std::max(absx, t);
        const double k = denom > 0.0 ? std::min(1.0, t / denom) : 1.0;
        const int head = r % heads;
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

VK_REGISTER_CASE("clip_q", c_clip_q);
VK_REGISTER_CASE("clip_k", c_clip_k);
VK_REGISTER_CASE("clip_r", c_clip_r);
VK_REGISTER_CASE("clip_generic", c_clip_generic);
VK_REGISTER_CASE("clip_batch", c_clip_batch);
VK_REGISTER_CASE("clip_zero", c_clip_zero);
VK_REGISTER_CASE("clip_large", c_clip_large);

}  // namespace aul
