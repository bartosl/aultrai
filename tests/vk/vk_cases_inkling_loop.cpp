// INK-025: Inkling loop-control gate vs a CPU reference written from
// Reference graph::control():
//   g = rms_norm(concat(cur, msg), eps)   // one norm over 2E, no weight
//   d = down @ g                          // [rank]
//   gain = tanh(gain_proj @ d), forget = tanh(forget_proj @ d)
//   out = cur - forget*cur + gain*msg
// Weights: down [2E][rank] (dim0=2E), gain/forget [rank][E] (dim0=rank).
#include "vk_harness.h"
#include <algorithm>
#include <cmath>

namespace aul {

static const int kE = 2304;
static const int kRank = 64;
static const int kGE = 2 * kE;
static const uint32_t kDownOff = 0;
static const uint32_t kGainOff = (uint32_t)kGE * kRank;
static const uint32_t kForgetOff = kGainOff + (uint32_t)kRank * kE;
static const float kEps = 1e-6f;

struct CtrlW {
    std::vector<float> down, gain, forget;
};

static void fill_ctrl_w(H& h, CtrlW& w, float gain_scale, int ctrl) {
    // Sparse, deterministic weights: down[r] reads gate[r] (tests the [2E][rank]
    // layout and the rank loop), gain/forget read one rank element per channel
    // (tests the [rank][E] layout). This keeps the reference tight; dense random
    // dot association is covered by the F32 GEMV/GEMM cases.
    w.down.assign((size_t)kGE * kRank, 0.0f);
    w.gain.assign((size_t)kRank * kE, 0.0f);
    w.forget.assign((size_t)kRank * kE, 0.0f);
    for (int r = 0; r < kRank; r++) w.down[(size_t)r * kGE + r] = 1.0f;
    for (int e = 0; e < kE; e++) {
        const int r = (e + ctrl * 7) % kRank;
        w.gain[(size_t)e * kRank + r] = gain_scale;
        w.forget[(size_t)e * kRank + r] = -0.5f * gain_scale;
    }
    (void)h;
}

static void upload_ctrl_w(H& h, const CtrlW& w) {
    h.wr(h.wf, (size_t)kDownOff * 4, w.down.data(), w.down.size() * 4);
    h.wr(h.wf, (size_t)kGainOff * 4, w.gain.data(), w.gain.size() * 4);
    h.wr(h.wf, (size_t)kForgetOff * 4, w.forget.data(), w.forget.size() * 4);
}

static PC ctrl_pc(uint32_t M) {
    PC pc{};
    pc.u[0] = A_X;          // cur
    pc.u[1] = A_TMP;        // msg
    pc.u[2] = kDownOff;
    pc.u[3] = kGainOff;
    pc.u[4] = kForgetOff;
    pc.u[5] = A_OUT;        // out
    pc.u[6] = (uint32_t)kE;
    pc.u[7] = (uint32_t)kRank;
    pc.u[8] = M;
    pc.u[9] = H::float2u(kEps);
    return pc;
}

static void dispatch48(H& h, VkPipeline p, const PC& pc, uint32_t gx) {
    VkCommandBuffer cb = h.vk.begin(true);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, h.vk.pl, 0, 1, &h.vk.ds, 0,
                            nullptr);
    vkCmdPushConstants(cb, h.vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 48, pc.u);
    vkCmdDispatch(cb, gx, 1, 1);
    h.vk.end(cb);
    h.vk.submit(cb);
    h.vk.wait();
    vkFreeCommandBuffers(h.vk.dev, h.vk.cmdpool, 1, &cb);
}

static double bench48(H& h, VkPipeline p, const PC& pc, uint32_t gx, int iters) {
    dispatch48(h, p, pc, gx); // warm
    VkCommandBuffer cb = h.vk.begin(true);
    for (int i = 0; i < iters; i++) {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, h.vk.pl, 0, 1, &h.vk.ds, 0,
                                nullptr);
        vkCmdPushConstants(cb, h.vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 48, pc.u);
        vkCmdDispatch(cb, gx, 1, 1);
        h.vk.barrier(cb);
    }
    h.vk.end(cb);
    const double t0 = now_ms();
    h.vk.submit(cb);
    h.vk.wait();
    const double ns = ((now_ms() - t0) * 1e6 - h.overhead_ns) / iters;
    vkFreeCommandBuffers(h.vk.dev, h.vk.cmdpool, 1, &cb);
    return ns;
}

// Mirror the kernel's 64-lane subgroup reduction (AMD butterfly/xor tree). The
// F32 test uses the same mirror, which keeps a long float dot within rel 1e-5.
static float sub_sum64(float lane[64]) {
    float tmp[64];
    for (int step = 32; step >= 1; step >>= 1) {
        for (int l = 0; l < 64; l++) tmp[l] = lane[l] + lane[l ^ step];
        for (int l = 0; l < 64; l++) lane[l] = tmp[l];
    }
    return lane[0];
}

// CPU reference in float: mirrors the shader's 256-lane norm reduction, the
// 64-lane subgroup down dot, and the sequential rank loop in gain/forget.
static void ref_ctrl(const std::vector<float>& cur, const std::vector<float>& msg,
                     const CtrlW& w, int M, std::vector<double>& out,
                     double* min_keep = nullptr, double* max_keep = nullptr,
                     double* max_tanh = nullptr) {
    out.assign((size_t)M * kE, 0.0);
    for (int row = 0; row < M; row++) {
        const size_t cb = (size_t)row * kE;
        const size_t mb = (size_t)row * kE;
        std::vector<float> v((size_t)kGE);
        for (int i = 0; i < kGE; i++)
            v[(size_t)i] = (i < kE) ? cur[cb + i] : msg[mb + i - kE];

        // one RMS norm over 2E: 256 lanes, 4 groups of 64, sum groups in order
        float lane_acc[256] = {};
        for (int l = 0; l < 256; l++)
            for (int i = l; i < kGE; i += 256) lane_acc[l] = fmaf(v[(size_t)i], v[(size_t)i], lane_acc[l]);
        float total = 0.0f;
        for (int sg = 0; sg < 4; sg++) {
            float a[64];
            for (int l = 0; l < 64; l++) a[l] = lane_acc[sg * 64 + l];
            total += sub_sum64(a);
        }
        const float rstd = 1.0f / std::sqrt(total / (float)kGE + kEps);
        std::vector<float> g((size_t)kGE);
        for (int i = 0; i < kGE; i++) g[(size_t)i] = v[(size_t)i] * rstd;

        // down: one 64-lane subgroup dot per rank row
        float d[64];
        for (int r = 0; r < kRank; r++) {
            float a[64] = {};
            const size_t wrow = (size_t)r * kGE;
            for (int l = 0; l < 64; l++)
                for (int i = l; i < kGE; i += 64)
                    a[l] = fmaf(w.down[wrow + i], g[(size_t)i], a[l]);
            d[r] = sub_sum64(a);
        }

        // gain/forget: sequential rank loop, then the output formula
        for (int e = 0; e < kE; e++) {
            float ge = 0.0f, fe = 0.0f;
            const size_t grow = (size_t)e * kRank;
            for (int r = 0; r < kRank; r++) {
                ge = fmaf(w.gain[grow + r], d[r], ge);
                fe = fmaf(w.forget[grow + r], d[r], fe);
            }
            const float gain = tanhf(ge);
            const float forget = tanhf(fe);
            const float y = cur[cb + e] * (1.0f - forget) + msg[mb + e] * gain;
            out[cb + e] = (double)y;
            if (min_keep) *min_keep = std::min(*min_keep, (double)(1.0f - forget));
            if (max_keep) *max_keep = std::max(*max_keep, (double)(1.0f - forget));
            if (max_tanh) *max_tanh = std::max(*max_tanh, (double)std::max(std::fabs(gain), std::fabs(forget)));
        }
    }
}

static bool run_ctrl(H& h, const char* name, int M, float gain_scale, bool zero_msg,
                     bool zero_gf, bool exact_cur, bool check_stats, int ctrl = 0) {
    std::vector<float> cur((size_t)M * kE), msg((size_t)M * kE);
    for (float& x : cur) x = 0.1f + h.rndpos();
    for (float& x : msg) x = zero_msg ? 0.0f : (0.1f + h.rndpos());

    CtrlW w;
    fill_ctrl_w(h, w, gain_scale, ctrl);
    if (zero_gf) {
        std::fill(w.gain.begin(), w.gain.end(), 0.0f);
        std::fill(w.forget.begin(), w.forget.end(), 0.0f);
    }
    upload_ctrl_w(h, w);
    h.set_act(A_X, cur.data(), cur.size());
    h.set_act(A_TMP, msg.data(), msg.size());

    const PC pc = ctrl_pc((uint32_t)M);
    dispatch48(h, h.pipe("loop_ctrl"), pc, (uint32_t)M);
    std::vector<float> got = h.get_act(A_OUT, (size_t)M * kE);

    std::vector<double> ref;
    double min_keep = 1e30, max_keep = -1e30, max_tanh = 0.0;
    ref_ctrl(cur, msg, w, M, ref, &min_keep, &max_keep, &max_tanh);
    bool ok;
    if (exact_cur) {
        ok = h.cmp_exact(name, got.data(), cur.data(), got.size() * 4);
    } else {
        ok = h.cmp(name, got.data(), ref.data(), got.size(), 1e-5, 1e-5);
    }
    if (check_stats) {
        // tanh saturates to exactly +/-1 for large |gate|, so allow the endpoints.
        if (!(min_keep >= -1e-6 && max_keep <= 2.0 + 1e-6)) {
            printf("{\"m\":\"vk.%s.KEEP_BAD\",\"min\":%.6g,\"max\":%.6g}\n", name, min_keep,
                   max_keep);
            ok = false;
        }
        if (gain_scale >= 10.0f && max_tanh < 0.99) {
            printf("{\"m\":\"vk.%s.NOT_SATURATED\",\"max_tanh\":%.6g}\n", name, max_tanh);
            ok = false;
        }
    }
    const double ns = bench48(h, h.pipe("loop_ctrl"), pc, (uint32_t)M, h.iters);
    const double bytes = (double)M * kE * 4.0 * 3.0 +
                         (double)M * ((double)kGE * kRank + 2.0 * kRank * kE) * 4.0;
    h.report(name, ok, ns, bytes);
    return ok;
}

// ---- four controllers, M=1 -------------------------------------------------
static bool c_loop_ctrl(H& h) {
    bool ok = true;
    for (int ctrl = 0; ctrl < 4; ctrl++) {
        char name[48];
        snprintf(name, sizeof(name), "loop_ctrl_c%d_m1", ctrl);
        ok = run_ctrl(h, name, 1, 1.0f, false, false, false, true, ctrl) && ok;
    }
    return ok;
}

// ---- M=12 rows -------------------------------------------------------------
static bool c_loop_ctrl_m12(H& h) {
    return run_ctrl(h, "loop_ctrl_m12", 12, 0.01f, false, false, false, true);
}

// ---- tanh saturation -------------------------------------------------------
static bool c_loop_ctrl_sat(H& h) {
    return run_ctrl(h, "loop_ctrl_sat", 12, 50.0f, false, false, false, true);
}

// ---- zero message and zero gain/forget -------------------------------------
static bool c_loop_ctrl_zero(H& h) {
    bool ok = run_ctrl(h, "loop_ctrl_zero_gf", 4, 0.01f, false, true, true, true);
    ok = run_ctrl(h, "loop_ctrl_zero_msg", 4, 0.01f, true, false, false, true) && ok;
    return ok;
}

VK_REGISTER_CASE("loop_ctrl_m1", c_loop_ctrl);
VK_REGISTER_CASE("loop_ctrl_m12", c_loop_ctrl_m12);
VK_REGISTER_CASE("loop_ctrl_sat", c_loop_ctrl_sat);
VK_REGISTER_CASE("loop_ctrl_zero", c_loop_ctrl_zero);

} // namespace aul
