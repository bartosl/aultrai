// VK microtests: Inkling relative bias, log-scale and attention extension.
//   rel_bias  : bias[row][head][j] = tau*dot(table[j], R[row][head]) - sink
//   logscale  : tau = 1 + alpha*log(max(1,(pos+1)/floor))
//   attn_bias : additive per-key bias, min(distance,extent) index, SWA mask,
//               and the legacy path when rel_bias_off == NONE.
#include "vk_harness.h"
#include <algorithm>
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

static float halff(float v) { return half_to_float(float_to_half(v)); }

// The shared H::dispatch pushes 32 B; the Inkling shaders use the full 48 B PC
// block (rel_bias_off/rel_extent live at u[10]/u[11]). Push 48 explicitly here
// without touching the shared harness.
static void dispatch48(H& h, VkPipeline p, uint32_t gx, const PC& pc) {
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

// ---- rel_bias ---------------------------------------------------------------
bool c_rel_bias(H& h) {
    const int rows = 2, nh = 4, nrel = 16, extent = 8;
    const int rbuckets = extent + 1;
    const uint32_t rel_off = A_X;   // act: per-token R [rows][nh][nrel]
    const uint32_t table_off = 1024; // wf: static table
    const uint32_t sink_off = A_TMP + (uint32_t)(rows * (int)nh * (extent + 1)); // act: per-row sink
    const uint32_t tau_off = A_G;   // act: per-row tau
    const uint32_t out_off = A_TMP; // act: bias output

    std::vector<float> rel((size_t)rows * nh * nrel), table((size_t)rbuckets * nrel),
        sink((size_t)rows * nh), tau((size_t)rows);
    for (auto& v : rel) v = h.rndf();
    for (auto& v : table) v = h.rndf();
    for (int j = 0; j < nrel; j++) table[(size_t)extent * nrel + j] = 0.0f; // far bucket
    for (auto& v : sink) v = h.rndf() * 0.5f;
    tau[0] = 1.0f;
    tau[1] = 2.5f;
    h.set_act(rel_off, rel.data(), rel.size());
    h.wr(h.wf, (size_t)table_off * 4, table.data(), table.size() * 4);
    h.set_act(sink_off, sink.data(), sink.size());
    h.set_act(tau_off, tau.data(), tau.size());

    PC pc{};
    pc.u[0] = rel_off; pc.u[1] = table_off; pc.u[2] = sink_off; pc.u[3] = out_off;
    pc.u[4] = rows; pc.u[5] = nh; pc.u[6] = nrel; pc.u[7] = extent; pc.u[8] = tau_off;
    const size_t total = (size_t)rows * nh * rbuckets;
    VkPipeline p = h.pipe("rel_bias");
    dispatch48(h, p, (uint32_t)((total + 255) / 256), pc);
    auto got = h.get_act(out_off, total);
    std::vector<double> ref(total);
    for (int row = 0; row < rows; row++)
        for (int head = 0; head < nh; head++)
            for (int j = 0; j < rbuckets; j++) {
                double d = 0;
                for (int k = 0; k < nrel; k++)
                    d += (double)table[(size_t)j * nrel + k] *
                         (double)rel[((size_t)row * nh + head) * nrel + k] * tau[row];
                ref[((size_t)row * nh + head) * rbuckets + j] =
                    d - sink[(size_t)row * nh + head];
            }
    bool ok = h.cmp("rel_bias", got.data(), ref.data(), total, 1e-5, 1e-6);
    h.report("rel_bias", ok, 1.0,
             (double)total * 4.0 * (1.0 + nrel));
    return ok;
}

// ---- logscale ---------------------------------------------------------------
bool c_logscale(H& h) {
    const float alpha = 0.1f;
    const uint32_t floor_val = 8192;
    const uint32_t out_off = A_TMP;
    const int pos_list[] = {0, 8191, 8192, 16384};
    bool ok = true;
    VkPipeline p = h.pipe("logscale");
    double ns = 1.0;
    for (int pos : pos_list) {
        uint32_t d[16] = {0};
        d[0] = (uint32_t)pos;
        d[4] = 1;
        h.wr(h.dyn, 0, d, sizeof(d));
        PC pc{};
        pc.u[0] = out_off; pc.u[1] = bits(alpha); pc.u[2] = floor_val; pc.u[3] = 1;
        dispatch48(h, p, 1, pc);
        float got = h.get_act(out_off, 1)[0];
        double x = std::max(1.0, (double)(pos + 1) / (double)floor_val);
        double ref = 1.0 + (double)alpha * std::log(x);
        if (std::fabs((double)got - ref) > 1e-5 + 1e-5 * std::fabs(ref)) {
            printf("{\"m\":\"logscale.MISMATCH\",\"pos\":%d,\"got\":%.9g,\"ref\":%.9g}\n", pos,
                   (double)got, ref);
            ok = false;
        }
        ns = 1.0;
    }
    h.report("logscale", ok, ns, 4.0);
    return ok;
}

// ---- attention extension ----------------------------------------------------
// nh=4 query heads share one KV head (group 4), q=0 so scores are 0; the softmax
// weights come purely from the bias table. p=1 has distance 0 (bucket 0),
// p=0 has distance 1 (bucket 1), so it exercises the min(distance,extent) index.
// `legacy_sink` also covers the pre-existing virtual-key sink path, which must
// behave exactly as before when rel_bias_off == NONE.
bool attn_bias_case(H& h, const char* name, int window, bool use_bias, bool legacy_sink) {
    const int nh = 4, nkv = 1, hd = 128, ctx = 8, layer = 0, pos0 = 1, M = 1, extent = 4;
    const uint32_t sink_off = 512;
    const int qstride = (nh + 2 * nkv) * hd;
    uint32_t d[16] = {0};
    d[0] = pos0; d[4] = M;
    h.wr(h.dyn, 0, d, sizeof(d));

    std::vector<uint16_t> k16((size_t)ctx * hd, 0); // slot 0, kv head 0
    std::vector<float> v0(hd), v1(hd);
    for (int i = 0; i < hd; i++) {
        v0[(size_t)i] = 0.01f * (float)(i + 1);
        v1[(size_t)i] = -0.02f * (float)(i + 1);
    }
    for (int i = 0; i < hd; i++) {
        k16[(size_t)i] = float_to_half(v0[(size_t)i]);
        k16[(size_t)hd + i] = float_to_half(v1[(size_t)i]);
    }
    h.wr(h.kc, 0, k16.data(), k16.size() * 2);
    h.wr(h.vc, 0, k16.data(), k16.size() * 2);

    std::vector<float> q((size_t)M * qstride, 0.0f);
    h.set_act(A_Q, q.data(), q.size());

    const int rbuckets = extent + 1;
    std::vector<float> bias((size_t)M * nh * rbuckets, 0.0f);
    for (int head = 0; head < nh; head++) {
        bias[(size_t)head * rbuckets + 0] = 0.2f * (float)head;      // distance 0
        bias[(size_t)head * rbuckets + 1] = -0.3f + 0.1f * (float)head; // distance 1
    }
    h.set_act(A_TMP, bias.data(), bias.size());

    std::vector<float> sinks((size_t)nh);
    for (int head = 0; head < nh; head++) sinks[(size_t)head] = 0.1f * (float)head;
    h.wr(h.wf, (size_t)sink_off * 4, sinks.data(), sinks.size() * 4);

    PC pc{};
    pc.u[0] = A_Q; pc.u[1] = A_ATT; pc.u[2] = layer; pc.u[3] = nh; pc.u[4] = nkv;
    pc.u[5] = hd; pc.u[6] = ctx; pc.u[7] = 0;
    pc.u[8] = legacy_sink ? sink_off : 0xFFFFFFFFu;
    pc.u[9] = (uint32_t)window;
    pc.u[10] = use_bias ? A_TMP : 0xFFFFFFFFu;
    pc.u[11] = (uint32_t)extent;
    VkPipeline p = h.pipe("attn_prefill2");
    dispatch48(h, p, (uint32_t)M * nkv, pc);
    auto got = h.get_act(A_ATT, (size_t)M * nh * hd);

    std::vector<float> ref((size_t)M * nh * hd);
    const int n_kv = pos0 + 1;
    const int p0 = (window != 0 && n_kv > window) ? n_kv - window : 0;
    for (int head = 0; head < nh; head++) {
        double w0 = 0, w1 = 0;
        if (p0 <= 0) {
            const int idx = std::min(pos0 - 0, extent);
            w0 = use_bias ? std::exp((double)bias[(size_t)head * rbuckets + idx]) : 1.0;
        }
        const int idx1 = std::min(pos0 - 1, extent);
        w1 = use_bias ? std::exp((double)bias[(size_t)head * rbuckets + idx1]) : 1.0;
        // legacy sink = virtual zero-valued key; with relative bias the engine
        // always keeps the reference's zero-logit sink in the denominator.
        const double wsink = use_bias ? 1.0
                                      : (legacy_sink ? std::exp((double)sinks[(size_t)head]) : 0.0);
        const double sum = w0 + w1 + wsink;
        for (int dim = 0; dim < hd; dim++) {
            const double acc = w0 * (double)halff(v0[(size_t)dim]) +
                               w1 * (double)halff(v1[(size_t)dim]);
            ref[((size_t)head) * hd + dim] = (float)(acc / sum);
        }
    }
    bool ok = h.cmp_f(name, got.data(), ref.data(), ref.size(), 1e-5, 1e-6);
    h.report(name, ok, 1.0,
             (double)M * nh * hd * 4 * 2);
    return ok;
}

bool c_attn_bias_full(H& h) { return attn_bias_case(h, "attn_bias_full", 0, true, false); }
bool c_attn_bias_swa(H& h) { return attn_bias_case(h, "attn_bias_swa", 1, true, false); }
bool c_attn_bias_none(H& h) { return attn_bias_case(h, "attn_bias_none", 0, false, false); }
bool c_attn_sink_legacy(H& h) { return attn_bias_case(h, "attn_sink_legacy", 0, false, true); }

}  // namespace

VK_REGISTER_CASE("rel_bias", c_rel_bias);
VK_REGISTER_CASE("logscale", c_logscale);
VK_REGISTER_CASE("attn_bias_full", c_attn_bias_full);
VK_REGISTER_CASE("attn_bias_swa", c_attn_bias_swa);
VK_REGISTER_CASE("attn_bias_none", c_attn_bias_none);
VK_REGISTER_CASE("attn_sink_legacy", c_attn_sink_legacy);

}  // namespace aul

