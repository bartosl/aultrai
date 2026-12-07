// LFM2.5 micro-tests: shortconv kernel, MoE routing (sigmoid+bias+top-k) and
// the native IQ4_XS MoE GEMV, each checked against a CPU reference.
// Run with: aultrai.exe --selftest --model <lfm2moe model>
#include "model.h"
#include "model/internal.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace aul {

namespace {

// kvalues_iq4nl (IQ4_NL) - the 4-bit codebook of IQ4_XS
const int8_t kIq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                           1,    13,   25,  38,  53,  69,  89,  113};

inline int lut_iq4(uint8_t v) { return (int)kIq4nl[v & 0xF]; }

// Decode one repacked IQ4_XS superblock (144 B: 16 B header + 128 B qs) into 256
// floats. This is the layout the GPU kernels consume, not the GGUF 136 B one.
void decode_iq4xs_block(const uint8_t* b, float* out) {
    const float d = half_to_float(*(const uint16_t*)b);
    const uint16_t sh = *(const uint16_t*)(b + 2);
    const uint32_t sl = *(const uint32_t*)(b + 4);
    const uint8_t* qs = b + 16;
    for (int s = 0; s < 8; s++) {
        const uint32_t ls = ((sl >> (8 * (s / 2) + 4 * (s & 1))) & 0xF) |
                            (((sh >> (2 * s)) & 3u) << 4);
        const float dl = d * (float)((int)ls - 32);
        for (int j = 0; j < 16; j++) {
            const uint8_t q = qs[s * 16 + j];
            out[s * 32 + j] = dl * (float)lut_iq4(q & 0xF);
            out[s * 32 + j + 16] = dl * (float)lut_iq4(q >> 4);
        }
    }
}

} // namespace

// ---------------------------------------------------------------------------
// 1) shortconv: GPU vs CPU, then chunk-continuity (M rows == M x one row)
// ---------------------------------------------------------------------------
void Engine::selftest_lfm_shortconv() {
    const int E = cfg.n_embd, K = cfg.shortconv;
    if (!caps_.shortconv || K < 2) return;
    const Layer* L = nullptr;
    for (const auto& l : layers_)
        if (l.is_conv) { L = &l; break; }
    if (!L) return;
    const int M = 12;
    const float* w = (const float*)wf_.ptr + L->sc_w;

    std::vector<float> in((size_t)M * 3 * E), ref((size_t)M * E);
    for (size_t i = 0; i < in.size(); i++) in[i] = sinf((float)i * 0.017f) * 1.3f + 0.11f;
    // CPU reference
    std::vector<float> st((size_t)E * (K - 1), 0.0f);
    for (int ch = 0; ch < E; ch++) {
        std::vector<float> s((size_t)(K - 1), 0.0f);
        for (int t = 0; t < M; t++) {
            const float b = in[(size_t)t * 3 * E + ch];
            const float c = in[(size_t)t * 3 * E + E + ch];
            const float x = in[(size_t)t * 3 * E + 2 * E + ch];
            const float cur = b * x;
            float y = cur * w[ch * K + K - 1];
            for (int j = 0; j < K - 1; j++) y += s[(size_t)j] * w[ch * K + j];
            ref[(size_t)t * E + ch] = c * y;
            for (int j = 0; j + 1 < K - 1; j++) s[(size_t)j] = s[(size_t)j + 1];
            s[(size_t)K - 2] = cur;
        }
        for (int j = 0; j < K - 1; j++) st[(size_t)ch * (K - 1) + j] = s[(size_t)j];
    }

    auto run = [&](int rows, uint32_t in_off, uint32_t out_off) {
        float* a = (float*)act_.ptr;
        memcpy(a + in_off, in.data(), in.size() * 4);
        memset(a + act_off_.SC_STATE + L->cst, 0,
               (size_t)E * (K - 1) * 4);
        vk.flush(act_);
        VkCommandBuffer cb = vk.begin(true);
        PC pc{};
        pc.u[0] = in_off;
        pc.u[1] = out_off;
        pc.u[2] = L->sc_w;
        pc.u[3] = act_off_.SC_STATE + L->cst;
        pc.u[4] = (uint32_t)rows;
        pc.u[5] = (uint32_t)E;
        pc.u[6] = (uint32_t)K;
        ((uint32_t*)dyn_.ptr)[4] = (uint32_t)rows;
        vk.flush(dyn_);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_shortconv_);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0, nullptr);
        vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, pc.u);
        vkCmdDispatch(cb, ((uint32_t)E + 255u) / 256u, 1, 1);
        vk.end(cb);
        vk.submit(cb);
        vk.wait();
        vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cb);
        vk.invalidate(act_);
    };

    run(M, act_off_.SC_IN, act_off_.SC_OUT);
    const float* got = (const float*)act_.ptr + act_off_.SC_OUT;
    double num = 0, den = 0;
    for (size_t i = 0; i < ref.size(); i++) {
        const double d = (double)got[i] - (double)ref[i];
        num += d * d;
        den += (double)ref[i] * (double)ref[i];
    }
    const double rel = sqrt(num / std::max(1e-12, den));
    logi("[test] shortconv M=%d K=%d | rel %.3e %s", M, K, rel, rel < 2e-3 ? "OK" : "MISMATCH");

    // chunk continuity: one M=12 call vs 12 single-row calls (state must carry)
    std::vector<float> whole((size_t)M * E);
    run(M, act_off_.SC_IN, act_off_.SC_OUT);
    memcpy(whole.data(), (const float*)act_.ptr + act_off_.SC_OUT, whole.size() * 4);

    std::vector<float> step((size_t)M * E);
    float* a = (float*)act_.ptr;
    memcpy(a + act_off_.SC_IN, in.data(), in.size() * 4);
    memset(a + act_off_.SC_STATE + L->cst, 0, (size_t)E * (K - 1) * 4);
    vk.flush(act_);
    for (int t = 0; t < M; t++) {
        // reuse the same buffer but offset the row window by feeding it as row 0
        float* row = (float*)act_.ptr + act_off_.SC_IN;
        memcpy(row, in.data() + (size_t)t * 3 * E, (size_t)3 * E * 4);
        vk.flush(act_);
        ((uint32_t*)dyn_.ptr)[4] = 1;
        vk.flush(dyn_);
        VkCommandBuffer cb = vk.begin(true);
        PC pc{};
        pc.u[0] = act_off_.SC_IN;
        pc.u[1] = act_off_.SC_OUT;
        pc.u[2] = L->sc_w;
        pc.u[3] = act_off_.SC_STATE + L->cst;
        pc.u[4] = 1;
        pc.u[5] = (uint32_t)E;
        pc.u[6] = (uint32_t)K;
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_shortconv_);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0, nullptr);
        vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, pc.u);
        vkCmdDispatch(cb, ((uint32_t)E + 255u) / 256u, 1, 1);
        vk.end(cb);
        vk.submit(cb);
        vk.wait();
        vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cb);
        vk.invalidate(act_);
        memcpy(step.data() + (size_t)t * E, (const float*)act_.ptr + act_off_.SC_OUT,
               (size_t)E * 4);
    }
    double mx = 0;
    for (size_t i = 0; i < whole.size(); i++)
        mx = std::max(mx, (double)fabs((double)whole[i] - (double)step[i]));
    logi("[test] shortconv chunk continuity | max|d| %.3e %s", mx, mx < 1e-4 ? "OK" : "MISMATCH");
}

// ---------------------------------------------------------------------------
// 2) MoE routing: sigmoid / softmax, expert bias, top-k, renormalise
// ---------------------------------------------------------------------------
void Engine::selftest_lfm_route() {
    if (!cfg.n_expert) return;
    const Layer* L = nullptr;
    for (const auto& l : layers_)
        if (l.is_moe) { L = &l; break; }
    if (!L) return;
    const int E = cfg.n_expert, K = cfg.n_expert_used;
    const int TOK = 3;
    std::vector<float> logits((size_t)TOK * E);
    for (size_t i = 0; i < logits.size(); i++)
        logits[i] = sinf((float)i * 0.37f) * 3.1f + 0.2f * (float)(i % 7);
    float* a = (float*)act_.ptr;
    memcpy(a + act_off_.MOE_LOG, logits.data(), logits.size() * 4);
    // a bias that actually changes the selection order
    std::vector<float> bias((size_t)E);
    for (int i = 0; i < E; i++) bias[(size_t)i] = 0.35f * cosf((float)i * 0.61f);
    std::vector<float> bias_save((size_t)E);
    memcpy(bias_save.data(), (const float*)wf_.ptr + L->exp_b, (size_t)E * 4);
    memcpy((float*)wf_.ptr + L->exp_b, bias.data(), bias.size() * 4);
    vk.flush(act_);
    vk.flush(wf_);

    struct Case { const char* name; uint32_t flags; bool sigmoid; bool use_bias; };
    const Case cases[] = {
        {"softmax (qwen semantics)", 0u, false, false},
        {"sigmoid + bias (lfm2moe)", 3u, true, true},
    };
    for (const Case& cs : cases) {
        ((uint32_t*)dyn_.ptr)[4] = (uint32_t)TOK;
        memset((uint32_t*)dyn_.ptr + 16, 0, (size_t)TOK * K * 2 * 4);
        vk.flush(dyn_);
        VkCommandBuffer cb = vk.begin(true);
        PC pc{};
        pc.u[0] = act_off_.MOE_LOG;
        pc.u[1] = (uint32_t)E;
        pc.u[2] = (uint32_t)K;
        pc.u[3] = (uint32_t)E;
        pc.u[4] = cs.flags;
        pc.u[5] = L->exp_b;
        const float one = 1.0f;
        memcpy(&pc.u[6], &one, 4);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_moe_route_b_);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0, nullptr);
        vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, pc.u);
        vkCmdDispatch(cb, 1, (uint32_t)TOK, 1);
        vk.end(cb);
        vk.submit(cb);
        vk.wait();
        vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cb);
        vk.invalidate(dyn_);
        const uint32_t* d = (const uint32_t*)dyn_.ptr;

        bool ok = true;
        double wmax = 0;
        for (int t = 0; t < TOK; t++) {
            // CPU reference
            std::vector<double> p((size_t)E);
            if (cs.sigmoid) {
                for (int i = 0; i < E; i++) p[(size_t)i] = 1.0 / (1.0 + exp(-(double)logits[(size_t)t * E + i]));
            } else {
                double mx = -1e30, sum = 0;
                for (int i = 0; i < E; i++) mx = std::max(mx, (double)logits[(size_t)t * E + i]);
                for (int i = 0; i < E; i++) {
                    p[(size_t)i] = exp((double)logits[(size_t)t * E + i] - mx);
                    sum += p[(size_t)i];
                }
                for (int i = 0; i < E; i++) p[(size_t)i] /= sum;
            }
            std::vector<double> sel = p;
            if (cs.use_bias)
                for (int i = 0; i < E; i++) sel[(size_t)i] += bias[(size_t)i];
            std::vector<int> want;
            for (int j = 0; j < K; j++) {
                int bi = 0;
                for (int i = 1; i < E; i++)
                    if (sel[(size_t)i] > sel[(size_t)bi]) bi = i;
                want.push_back(bi);
                sel[(size_t)bi] = -1e30;
            }
            double ws = 0;
            for (int j = 0; j < K; j++) ws += p[(size_t)want[(size_t)j]];
            ws = std::max(ws, 6.103515625e-5);
            for (int j = 0; j < K; j++) {
                const int got_e = (int)d[16 + 2 * (t * K + j)];
                const float got_w = *(const float*)&d[16 + 2 * (t * K + j) + 1];
                if (got_e != want[(size_t)j]) ok = false;
                wmax = std::max(wmax, fabs((double)got_w - p[(size_t)want[(size_t)j]] / ws));
            }
        }
        logi("[test] route %-26s | experts %s, max weight|d| %.2e %s", cs.name,
             ok ? "OK" : "MISMATCH", wmax, ok && wmax < 1e-5 ? "OK" : "MISMATCH");
    }
    memcpy((float*)wf_.ptr + L->exp_b, bias_save.data(), (size_t)E * 4);
    vk.flush(wf_);
}

// ---------------------------------------------------------------------------
// 3) IQ4_XS MoE GEMV (batched, one token, 4 experts) vs CPU dequant reference
// ---------------------------------------------------------------------------
void Engine::selftest_lfm_moe() {
    const int E = cfg.n_embd;
    if (!cfg.n_expert) return;
    const Layer* L = nullptr;
    for (const auto& l : layers_)
        if (l.is_moe && l.fmt_ge == 5) { L = &l; break; }
    if (!L) {
        logi("[test] iq4xs moe gemv | skipped (no IQ4_XS experts in this model)");
        return;
    }
    const int nfe = cfg.n_ff_exp, nblk = E / 256;
    const uint32_t row_uvec = (uint32_t)nblk * 9u;

    // activation + Q8 quantisation exactly like the graph does
    std::vector<float> x((size_t)E);
    for (int i = 0; i < E; i++) x[(size_t)i] = sinf((float)i * 0.021f) * 1.9f + 0.05f * (float)(i % 11);
    float* a = (float*)act_.ptr;
    memcpy(a + act_off_.XB, x.data(), x.size() * 4);
    vk.flush(act_);
    {
        VkCommandBuffer cb = vk.begin(true);
        PC pc{};
        pc.u[0] = act_off_.XB;
        pc.u[3] = (uint32_t)E;
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_quant_);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0, nullptr);
        vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, pc.u);
        vkCmdDispatch(cb, (uint32_t)E / 64, 1, 1);
        vk.end(cb);
        vk.submit(cb);
        vk.wait();
        vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cb);
        vk.invalidate(aq_);
        vk.invalidate(asc_);
    }
    const int8_t* qa = (const int8_t*)aq_.ptr;
    const uint16_t* da = (const uint16_t*)asc_.ptr;

    // four experts, in a shuffled order (the kernel must follow dyn)
    const uint32_t experts[4] = {3u, 17u, 42u, 61u};
    ((uint32_t*)dyn_.ptr)[4] = 1;
    for (int j = 0; j < 4; j++) {
        ((uint32_t*)dyn_.ptr)[16 + 2 * j] = experts[j];
        ((uint32_t*)dyn_.ptr)[16 + 2 * j + 1] = 0x3F800000u; // 1.0f
    }
    vk.flush(dyn_);

    // run the batched kernel: 1 token, 4 slots, per-slot output (flag 4)
    {
        VkCommandBuffer cb = vk.begin(true);
        PC pc{};
        pc.u[0] = (uint32_t)(L->ge_q / 16);
        pc.u[1] = 0;
        pc.u[2] = (uint32_t)E;
        pc.u[3] = act_off_.MOE_GU;
        pc.u[4] = (uint32_t)nfe; // N (rows of the expert matrix)
        pc.u[5] = 4u;
        pc.u[6] = 4u;
        pc.u[7] = L->ge_stride;
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_gemv_iq4xs_moe_b_);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0, nullptr);
        vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, pc.u);
        vkCmdDispatch(cb, 1, ((uint32_t)nfe + 3u) / 4u, 1);
        vk.end(cb);
        vk.submit(cb);
        vk.wait();
        vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cb);
        vk.invalidate(act_);
    }
    const float* out = (const float*)act_.ptr + act_off_.MOE_GU;

    const int rows[] = {0, 1, 7, 33, nfe - 1};
    double worst = 0, worst_abs = 0;
    for (int slot = 0; slot < 4; slot++) {
        const uint64_t base = L->ge_q + (uint64_t)experts[slot] * L->ge_stride * 16ull;
        for (int r : rows) {
            std::vector<uint8_t> row((size_t)nblk * 144u);
            wq_read(row.data(), base + (uint64_t)r * row_uvec * 16ull, row.size());
            double ref = 0;
            std::vector<float> blk(256);
            for (int b = 0; b < nblk; b++) {
                decode_iq4xs_block(row.data() + (size_t)b * 144u, blk.data());
                for (int s = 0; s < 8; s++) {
                    double acc = 0;
                    for (int i = 0; i < 32; i++)
                        acc += (double)blk[(size_t)(s * 32 + i)] *
                               (double)qa[(size_t)b * 256 + s * 32 + i];
                    ref += acc * half_to_float(da[(size_t)b * 8 + s]);
                }
            }
            const float gpu = out[slot * (uint32_t)nfe + (uint32_t)r];
            const double rel = fabs((double)gpu - ref) / std::max(1e-6, fabs(ref));
            worst = std::max(worst, rel);
            worst_abs = std::max(worst_abs, fabs((double)gpu - ref));
            logi("[test] iq4xs moe e=%u row=%d | gpu %+.6f ref %+.6f abs %.2e rel %.2e", experts[slot],
                 r, gpu, ref, fabs((double)gpu - ref), rel);
        }
    }
    logi("[test] iq4xs moe gemv | 4 experts x 5 rows, worst rel %.3e abs %.3e %s", worst,
         worst_abs, (worst < 3e-3 || worst_abs < 2e-3) ? "OK" : "MISMATCH");
}

void Engine::selftest_lfm() {
    selftest_lfm_shortconv();
    selftest_lfm_route();
    selftest_lfm_moe();
    // the following (existing) self-tests assume a single-token decode row
    ((uint32_t*)dyn_.ptr)[4] = 1;
    vk.flush(dyn_);
}

} // namespace aul
