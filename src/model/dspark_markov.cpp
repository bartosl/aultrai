// DSpark markov head (MCP5-P4.4).
//
// Vanilla low-rank transition head from the reference (rank r = 256):
//   bias_k   = W2 @ W1[prev],  logits_k += bias_k,  sample,  prev = sampled
// with prev starting at the anchor token. W1 is a token -> state table gathered
// on the host (one F16 row per block position) and W2 is a 256 -> vocab Q8_0
// matvec run on the existing narrow-cols GEMV.
//
// W2 is repacked into the draft's own dspark_w_ buffer at load (see
// dspark_weights.cpp). The GEMV kernel reads weights from the target weight
// blob bindings, so the two bindings it needs (quant bytes, scales) are pointed
// at dspark_w_ only for the duration of this synchronous pass and restored
// before any target dispatch. dspark_w_ is still bound at binding 31, so no
// target buffer is ever written.
#include "model.h"
#include "model/internal.h"
#include "model/dspark_graph.h"

#include <cstdlib>
#include <cstring>

namespace aul {

int Engine::dspark_sample_block(const float* base_logits, int32_t anchor, int32_t out[7],
                                float temp) {
    constexpr int R = dspark::kMarkovRank;
    if (!dspark_ || !act_.ptr || !dspark_w_.ptr || !base_logits) return 0;
    const dspark::Layout& l = dspark_l_;
    const int V = cfg.n_vocab;
    const float* act_base = (const float*)act_.ptr;
    const size_t lg_off = (size_t)(base_logits - act_base);
    if (base_logits < act_base || lg_off + (size_t)7 * (size_t)V > (size_t)act_.size / 4 ||
        V <= 0 || anchor < 0 || anchor >= V)
        return 0;

    const uint16_t* w1 =
        (const uint16_t*)((const uint8_t*)dspark_w_.ptr + (size_t)l.w_mw1 * 2);
    float* x = (float*)act_.ptr + l.MARKX;
    int8_t q[R];
    uint16_t s[R / 32];

    // Point the GEMV's weight/scale bindings at the draft's Q8_0 W2 regions.
    // (Same direct descriptor update pattern as Engine::bench_*).
    const VkDeviceSize qoff = (VkDeviceSize)l.w_mw2q * 2;
    const VkDeviceSize soff = (VkDeviceSize)l.w_mw2s * 2;
    VkDescriptorBufferInfo bi[2] = {
        {dspark_w_.buf, qoff, (VkDeviceSize)V * R},
        {dspark_w_.buf, soff, (VkDeviceSize)V * (R / 32) * 2},
    };
    VkWriteDescriptorSet wd[2]{};
    for (int i = 0; i < 2; i++) {
        wd[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wd[i].dstSet = vk.ds;
        wd[i].dstBinding = (uint32_t)i; // 0 = WQ, 1 = WS
        wd[i].descriptorCount = 1;
        wd[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wd[i].pBufferInfo = &bi[i];
    }
    vkUpdateDescriptorSets(vk.dev, 2, wd, 0, nullptr);

    const bool n16 = p_gemv_q8_n16_ != VK_NULL_HANDLE;
    VkPipeline p = n16 ? p_gemv_q8_n16_ : p_gemv_;
    uint32_t gx;
    if (n16) {
        const uint32_t rpw = 8u / (uint32_t)(R / 256);
        gx = (uint32_t)(((uint64_t)V + 4u * rpw - 1u) / (4u * rpw));
    } else {
        gx = (uint32_t)(((uint64_t)V + 3u) / 4u);
    }

    const double t0 = now_ms();
    uint64_t rng = 0x9E3779B97F4A7C15ull ^ (uint64_t)(anchor + 1) * 0xD1B54A32D192ED03ull;
    int32_t prev = anchor;
    for (int k = 0; k < 7; k++) {
        // W1[prev] -> f32 row, then the same Q8_0 quantizer the GPU kernel uses.
        for (int c = 0; c < R; c++) x[c] = half_to_float(w1[(size_t)prev * R + (size_t)c]);
        vk.flush_range(act_, (uint64_t)l.MARKX * 4, (uint64_t)R * 4);
        quantize_row_q8(x, R, q, s);
        memcpy(aq_.ptr, q, (size_t)R);
        memcpy(asc_.ptr, s, (size_t)(R / 32) * 2);
        vk.flush_range(aq_, 0, (uint64_t)R);
        vk.flush_range(asc_, 0, (uint64_t)(R / 32) * 2);

        VkCommandBuffer cb = vk.begin(true);
        PC pc{};
        pc.u[0] = 0; // wq_off (relative to the W2 binding)
        pc.u[1] = 0; // ws_off (relative to the W2 scale binding)
        pc.u[2] = 0; // aq_off
        pc.u[3] = 0; // asc_off
        pc.u[4] = (uint32_t)R;
        pc.u[5] = (uint32_t)(lg_off + (size_t)k * (size_t)V);
        pc.u[6] = (uint32_t)V;
        pc.u[7] = 1; // accumulate: logits_k += W2 @ W1[prev]
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0,
                                nullptr);
        vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t)sizeof(PC), pc.u);
        vkCmdDispatch(cb, gx, 1, 1);
        vk.end(cb);
        vk.submit(cb);
        vk.wait();
        vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cb);

        const size_t row_off = lg_off + (size_t)k * (size_t)V;
        vk.invalidate_range(act_, (uint64_t)row_off * 4, (uint64_t)V * 4);
        out[k] = sample_row(base_logits + (size_t)k * (size_t)V, temp, 0, 1.0f, rng);
        prev = out[k];
    }
    dspark_markov_ms_ = now_ms() - t0;

    // Restore the target weight bindings exactly as model.cpp bound them.
    VkDescriptorBufferInfo ri[2] = {
        {wq_.buf, 0, VK_WHOLE_SIZE},
        {ws_.buf, 0, VK_WHOLE_SIZE},
    };
    for (int i = 0; i < 2; i++) {
        wd[i].pBufferInfo = &ri[i];
    }
    vkUpdateDescriptorSets(vk.dev, 2, wd, 0, nullptr);

    if (getenv("AULTRAI_DSPARK_TIME"))
        logi("[dspark] markov: %.2f ms for 7 rows (W2 %.1f MB/row, %s)", dspark_markov_ms_,
             (double)V * R / 1048576.0, n16 ? "n16" : "gemv_q8_0");
    return 7;
}

} // namespace aul
