// Engine self-tests: embedding/head/rope GPU vs CPU reference.
#include "model.h"
#include "model/internal.h"
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace aul {
// Verifies the lm_head GEMV (native format) against the reference dequantization.
void Engine::selftest_head() {
    const GGUFTensor* t = gguf.find("output.weight");
    if (!t || !head_fmt_) return;
    const int cols = cfg.n_embd, rows = (int)t->ne[1];
    const size_t rbytes = (size_t)(cols / gguf_type_block_elems(t->type)) * gguf_type_block_bytes(t->type);
    const int8_t* qa = (const int8_t*)aq_.ptr;
    const uint16_t* da = (const uint16_t*)asc_.ptr;
    std::vector<float> w((size_t)cols);
    const uint32_t scratch = act_off_.LOGITS + (uint32_t)cfg.n_vocab + 256;
    { // fresh non-zero activations, quantized exactly like a real token
        float* xb = (float*)act_.ptr + act_off_.XB;
        for (int i = 0; i < cols; i++) xb[i] = sinf((float)i * 0.013f) * 1.7f + 0.02f * (float)(i % 37);
        vk.flush(act_);
        VkCommandBuffer cb = vk.begin(true);
        PC pc{};
        pc.u[0] = act_off_.XB;
        pc.u[3] = (uint32_t)cols;
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_quant_);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0, nullptr);
        vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, pc.u);
        vkCmdDispatch(cb, (uint32_t)cols / 64, 1, 1);
        vk.end(cb);
        vk.submit(cb);
        vk.wait();
        vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cb);
        vk.invalidate(aq_);
        vk.invalidate(asc_);
    }
    const int probes[] = {0, 12345, rows / 2, rows - 1};
    for (int row : probes) {
        if (!dll_dequant((int)t->type, gguf.tensor_data(*t) + (size_t)row * rbytes, cols, w.data())) return;
        double ref = 0;
        for (int b = 0; b < cols / 32; b++) {
            double acc = 0;
            for (int i = 0; i < 32; i++) acc += (double)w[(size_t)(b * 32 + i)] * (double)qa[(size_t)b * 32 + i];
            ref += acc * half_to_float(da[b]);
        }
        VkCommandBuffer cb = vk.begin(true);
        PC pc{};
        pc.u[0] = (uint32_t)(head_q_ / 16 + (uint64_t)row * (uint64_t)(cols / 256) * fmt_row_uvec(head_fmt_));
        pc.u[1] = scratch;
        pc.u[2] = (uint32_t)cols;
        pc.u[3] = 1;
        pc.u[4] = 0;
        // Q6_K keeps its block scale in the SoA array
        pc.u[5] = (uint32_t)((head_s_ + (uint64_t)row * (cols / 256) * 2u) / 2u);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, gemv_pipe(head_fmt_));
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0, nullptr);
        vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, pc.u);
        vkCmdDispatch(cb, 1, 1, 1);
        vk.end(cb);
        vk.submit(cb);
        vk.wait();
        vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cb);
        vk.invalidate(act_);
        float gpu = ((const float*)act_.ptr)[scratch];
        double rel = fabs((double)gpu - ref) / std::max(1e-6, fabs(ref));
        logi("[test] head row %6d fmt %d | gpu %+.6f ref %+.6f rel %.2e %s", row, (int)head_fmt_, gpu, ref, rel,
             rel < 1e-3 ? "OK" : "MISMATCH");
    }
}

// Compares the CPU embedding lookup against the reference dequantization of the
// same token row. Catches layout/format errors in the Q8 fallback embed table.
void Engine::selftest_embed() {
    const GGUFTensor* t = gguf.find("token_embd.weight");
    if (!t || !cfg.n_embd) return;
    const int E = cfg.n_embd;
    const int nrows = (int)t->ne[1];
    const size_t belem = gguf_type_block_elems(t->type);
    const size_t bbytes = gguf_type_block_bytes(t->type);
    if (!belem || !bbytes) return;
    const size_t rbytes = (size_t)(E / belem) * bbytes;
    std::vector<float> ref((size_t)E);
    const int probes[] = {0, 1, 17, 220, nrows / 2, nrows - 1};
    for (int tok : probes) {
        if (!dll_dequant((int)t->type, gguf.tensor_data(*t) + (size_t)tok * rbytes, E, ref.data())) return;
        embed_row(tok, 0);
        const float* got = (const float*)act_.ptr + act_off_.X;
        double num = 0, den = 0;
        for (int i = 0; i < E; i++) {
            double d = (double)got[i] - (double)ref[i];
            num += d * d;
            den += (double)ref[i] * (double)ref[i];
        }
        double rel = sqrt(num / std::max(1e-12, den));
        const double tol = emb_fmt_ == 2 ? 1e-6 : 5e-3;
        logi("[test] embed tok %6d fmt %d | rel %.3e %s", tok, (int)emb_fmt_, rel, rel < tol ? "OK" : "MISMATCH");
    }
}

void Engine::selftest() {
    if (const char* vt = getenv("AULTRAI_VERIFY_TENSOR")) {
        selftest_embed();
        // Comma-separated list so one model load can verify several expert
        // formats (e.g. IQ2_XS + IQ2_S + IQ1_S + IQ1_M grouped).
        std::string list = vt;
        size_t pos = 0;
        while (pos <= list.size()) {
            size_t c = list.find(',', pos);
            std::string one =
                list.substr(pos, c == std::string::npos ? std::string::npos : c - pos);
            if (!one.empty()) selftest_full_tensor(one);
            if (c == std::string::npos) break;
            pos = c + 1;
        }
        return;
    }
    selftest_embed();
    selftest_head();
    if (caps_.inkling) {
        // Kernel-level Inkling rows; the graph rows (INK-030) are hooked separately.
        selftest_inkling();
        return;
    }
    if (caps_.shortconv) selftest_lfm();
    const int E = cfg.n_embd;
    const int rows = 4;
    if (emb_fmt_ != 2) { // raw host-mapped embedding has no GPU Q8 table
    std::vector<float> x((size_t)E);
    for (int i = 0; i < E; i++) x[(size_t)i] = sinf((float)i * 0.01f) * 2.0f + 0.3f;
    float* a = (float*)act_.ptr;
    memcpy(a + act_off_.X, x.data(), (size_t)E * 4);
    vk.flush(act_);

    VkCommandBuffer cb = vk.begin(true);
    PC pc{};
    pc.u[0] = act_off_.X;
    pc.u[3] = (uint32_t)E;
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_quant_);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0, nullptr);
    vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, pc.u);
    vkCmdDispatch(cb, (uint32_t)E / 64, 1, 1);
    vk.barrier(cb);

    PC g{};
    g.u[0] = (uint32_t)(emb_q_ / 16);
    g.u[1] = (uint32_t)(emb_s_ / 2);
    g.u[4] = (uint32_t)E;
    g.u[5] = act_off_.LOGITS;
    g.u[6] = (uint32_t)rows;
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_gemv_);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0, nullptr);
    vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, g.u);
    vkCmdDispatch(cb, (uint32_t)((rows + 3) / 4), 1, 1);
    vk.barrier(cb);
    // same thing through the batched GEMM kernel (1 token row) - must match gemv exactly
    {
        const uint32_t gm_off = act_off_.LOGITS + 64;
        PC q{};
        q.u[0] = g.u[0];
        q.u[1] = g.u[1];
        q.u[2] = gm_off;
        q.u[3] = 0;
        q.u[4] = 0;
        q.u[5] = (uint32_t)E;
        q.u[6] = (uint32_t)rows;
        q.u[7] = 0;
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_gemm_);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0, nullptr);
        vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, q.u);
        vkCmdDispatch(cb, (uint32_t)((rows + 7) / 8), 1, 1);
        uint32_t* dyn = (uint32_t*)dyn_.ptr;
        dyn[4] = 1;
        vk.flush(dyn_);
    }
    vk.end(cb);
    vk.submit(cb);
    vk.wait();
    vk.invalidate(act_);
    vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cb);

    // ---- CPU reference: quantize activations, then dot with rows 0..3 ----
    const int blocks = E / 32;
    std::vector<float> da((size_t)blocks);
    std::vector<int> qa((size_t)E);
    for (int b = 0; b < blocks; b++) {
        float amax = 0;
        for (int i = 0; i < 32; i++) amax = std::max(amax, fabsf(x[(size_t)(b * 32 + i)]));
        float d = amax / 127.0f;
        da[(size_t)b] = d;
        float id = d > 0 ? 1.0f / d : 0.0f;
        for (int i = 0; i < 32; i++) {
            float v = x[(size_t)(b * 32 + i)] * id;
            qa[(size_t)(b * 32 + i)] = (int)lrintf(std::max(-127.0f, std::min(127.0f, v)));
        }
    }
    const int8_t* wq = (const int8_t*)wq_ptr(emb_q_);
    const uint16_t* ws = (const uint16_t*)((const uint8_t*)ws_.ptr + emb_s_);
    const int8_t* gq = (const int8_t*)aq_.ptr;
    const uint16_t* gs = (const uint16_t*)asc_.ptr;
    for (int r = 0; r < rows; r++) {
        double ref = 0;
        for (int b = 0; b < blocks; b++) {
            int s = 0;
            for (int i = 0; i < 32; i++)
                s += (int)wq[(size_t)r * E + (size_t)(b * 32 + i)] * qa[(size_t)(b * 32 + i)];
            ref += (double)s * half_to_float(ws[(size_t)r * blocks + b]) * (double)da[(size_t)b];
        }
        logi("[test] row %d: gpu %.6f | cpu %.6f | dq_ok=%d | amp_gpu=%d amp_cpu=%d", r,
             a[act_off_.LOGITS + r], ref, (int)(gq[0] == qa[0] && gq[1] == qa[1]),
             (int)gq[0], (int)qa[0]);
        logi("       gemm %.6f | d(gemm-gemv) %.3e", a[act_off_.LOGITS + 64 + r],
             (double)a[act_off_.LOGITS + 64 + r] - a[act_off_.LOGITS + r]);
        logi("       scale: gpu_d0=%.8f cpu_d0=%.8f | gpu_scale0=%.8f", (double)gs[0], da[0],
             half_to_float(gs[0]));
    }
    } // emb_fmt_ != 2
    // Native Q4_K path: compare the 4-bit GEMV with a CPU dequant reference
    selftest_q4k((int)E);

    // RoPE: full (qwen3) and partial (qwen35, only half the dims rotate)
    selftest_rope(cfg.head_dim, cfg.n_rot, 3);
    if (cfg.n_rot == cfg.head_dim) selftest_rope(cfg.head_dim, cfg.head_dim / 2, 3);
}

} // namespace aul
