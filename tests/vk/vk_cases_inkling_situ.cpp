// VK microtest: SITU activation (design §5.5)
//   out = (beta*tanh(g/beta)*sigmoid(g)) * (lb*tanh(u/lb))
// in-place on the gate rows, beta/linear_beta in push constants as f32 bits.
// Reference is evaluated in double; tolerance rel < 1e-5 (abs 1e-6).
#include "vk_harness.h"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace aul {
namespace {

static uint32_t bits(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}

static float situ_ref(float g, float u, float beta, float lb) {
    // float math, same association as the kernel (GPU tanh/exp are ~ulp-accurate)
    const float gate = beta * tanhf(g / beta) * (1.0f / (1.0f + expf(-g)));
    const float up = lb * tanhf(u / lb);
    return gate * up;
}

// Runs one shape/parameter set. `mode`: 0 = random, 1 = saturated/zero pattern.
static bool run_situ(H& h, const char* name, int n, float beta, float lb, int mode) {
    std::vector<float> g((size_t)n), u((size_t)n);
    const float pattern[] = {0.0f,    -0.0f,  1e-6f, -1e-6f, 0.5f,  -0.5f,
                             1.0f,    -1.0f,  8.0f,  -8.0f,  100.0f, -100.0f,
                             1000.0f, -1000.0f};
    for (int i = 0; i < n; i++) {
        if (mode == 0) {
            g[(size_t)i] = h.rndf() * 12.0f;
            u[(size_t)i] = h.rndf() * 12.0f;
        } else {
            g[(size_t)i] = pattern[i % (int)(sizeof(pattern) / sizeof(pattern[0]))];
            u[(size_t)i] = pattern[(i * 7 + 3) % (int)(sizeof(pattern) / sizeof(pattern[0]))];
        }
    }
    h.set_act(A_ML, g.data(), g.size());
    h.set_act(A_UP, u.data(), u.size());

    PC pc{};
    pc.u[0] = A_ML;
    pc.u[1] = A_UP;
    pc.u[2] = (uint32_t)n;
    pc.u[3] = bits(beta);
    pc.u[4] = bits(lb);
    VkPipeline p = h.pipe("situ");
    const uint32_t wg = ((uint32_t)n + 255u) / 256u;
    h.dispatch(p, wg, 1, 1, pc);
    std::vector<float> got = h.get_act(A_ML, (size_t)n);
    std::vector<double> ref((size_t)n);
    for (int i = 0; i < n; i++) ref[(size_t)i] = situ_ref(g[(size_t)i], u[(size_t)i], beta, lb);
    bool ok = h.cmp(name, got.data(), ref.data(), (size_t)n, 1e-5, 1e-6);
    double ns = n >= 4096 ? h.bench(p, wg, 1, 1, pc, h.iters) : 1.0;
    h.report(name, ok, ns, (double)n * 4.0 * 3.0);
    return ok;
}

bool c_situ_m1(H& h) { return run_situ(h, "situ_m1", 1152, 4.0f, 25.0f, 0); }
bool c_situ_m512(H& h) { return run_situ(h, "situ_m512", 1152 * 512, 4.0f, 25.0f, 0); }
bool c_situ_extremes(H& h) { return run_situ(h, "situ_extremes", 1024, 4.0f, 25.0f, 1); }
bool c_situ_beta(H& h) { return run_situ(h, "situ_beta", 4096, 2.5f, 7.0f, 0); }

}  // namespace

VK_REGISTER_CASE("situ_m1", c_situ_m1);
VK_REGISTER_CASE("situ_m512", c_situ_m512);
VK_REGISTER_CASE("situ_extremes", c_situ_extremes);
VK_REGISTER_CASE("situ_beta", c_situ_beta);

}  // namespace aul
