// DSpark markov head (MCP5-P4.4, batched in O3.1).
//
// Vanilla low-rank transition head from the reference (rank r = 256):
//   bias_k   = W2 @ W1[prev],  logits_k += bias_k,  sample,  prev = sampled
// with prev starting at the anchor token. W1 is a token -> state table gathered
// on the host and W2 is a 256 -> vocab Q8_0 matvec.
//
// O3.1 batching (kept as an A/B escape hatch): a single gemv_q8_0_x7 dispatch
// computes all 7 bias rows, streaming W2 once (33 MB) instead of seven times
// (231 MB). Its state rows are the base (pre-bias) argmax of each block row,
// i.e. row k's bias uses argmax_{k-1} instead of the token actually sampled at
// k-1. Measured 2026-12-09 on 8 fixed prompts: that approximation drops leading
// prefix acceptance to 1.64/7; the exact sequential loop is 2.80/7 with the
// same block cost (~+1 ms). Default is therefore the exact P4.4 left-to-right
// loop; AULTRAI_DSPARK_MARKOV_BATCH=1 restores the O3.1 batched variant for A/B.
// AULTRAI_DSPARK_MARKOV_SEQ=1 is accepted as an explicit alias for the default.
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

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace aul {

// Top1 minus top2 over one logits row; also returns the argmax. One pass, so
// the adaptive controller's confidence signal adds no extra read.
static float argmax_margin(const float* row, int n, int32_t* tok) {
    int b = 0;
    float bv = row[0], sv = -3.0e38f;
    for (int i = 1; i < n; i++) {
        const float v = row[i];
        if (v > bv) {
            sv = bv;
            b = i;
            bv = v;
        } else if (v > sv) {
            sv = v;
        }
    }
    *tok = b;
    return bv - sv;
}

int Engine::dspark_sample_block(const float* base_logits, int32_t anchor, int32_t out[7],
                                float temp) {
    constexpr int R = dspark::kMarkovRank;
    constexpr int MAXROW = dspark::kBlockRows;
    const int NROW = std::min(std::max(dspark_ndraft_, 1), MAXROW);
    if (!dspark_ || !act_.ptr || !dspark_w_.ptr || !base_logits) return 0;
    const dspark::Layout& l = dspark_l_;
    const int V = cfg.n_vocab;
    const float* act_base = (const float*)act_.ptr;
    const size_t lg_off = (size_t)(base_logits - act_base);
    if (base_logits < act_base || lg_off + (size_t)NROW * (size_t)V > (size_t)act_.size / 4 ||
        V <= 0 || anchor < 0 || anchor >= V)
        return 0;

    const uint16_t* w1 =
        (const uint16_t*)((const uint8_t*)dspark_w_.ptr + (size_t)l.w_mw1 * 2);
    float* x = (float*)act_.ptr + l.MARKX;
    int8_t q[R];
    uint16_t s[R / 32];

    // Point the GEMV's weight/scale bindings at the draft's Q8_0 W2 regions.
    // (Same direct descriptor update pattern as Engine::bench_*.)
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
    VkPipeline pseq = n16 ? p_gemv_q8_n16_ : p_gemv_;
    uint32_t gx_seq;
    if (n16) {
        const uint32_t rpw = 8u / (uint32_t)(R / 256);
        gx_seq = (uint32_t)(((uint64_t)V + 4u * rpw - 1u) / (4u * rpw));
    } else {
        gx_seq = (uint32_t)(((uint64_t)V + 3u) / 4u);
    }

    const double t0 = now_ms();
    uint64_t rng = 0x9E3779B97F4A7C15ull ^ (uint64_t)(anchor + 1) * 0xD1B54A32D192ED03ull;
    float margins[7] = {0};

    // One sequential W2 row: gather W1[prev], quantize, GEMV-add into logits k,
    // then sample. This is the P4.4 path and the exact fallback.
    auto seq_row = [&](int k, int32_t prev, int32_t* tok) {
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
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pseq);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0,
                                nullptr);
        vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t)sizeof(PC), pc.u);
        vkCmdDispatch(cb, gx_seq, 1, 1);
        vk.end(cb);
        vk.submit(cb);
        vk.wait();
        vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cb);

        const size_t row_off = lg_off + (size_t)k * (size_t)V;
        vk.invalidate_range(act_, (uint64_t)row_off * 4, (uint64_t)V * 4);
        const float* row = base_logits + (size_t)k * (size_t)V;
        if (temp <= 0.0f) {
            int32_t best = 0;
            margins[k] = argmax_margin(row, V, &best);
            *tok = best;
        } else {
            *tok = sample_row(row, temp, 0, 1.0f, rng);
        }
    };

    // Exact left-to-right state is the reference. The batched W2 pass (one
    // 33 MB stream instead of 4 x 33 MB) uses pre-bias argmax states; we then
    // recompute sequentially from the first row where that state diverged, so
    // the result stays identical to the sequential loop.
    // AULTRAI_DSPARK_MARKOV_SEQ=1 forces the plain sequential path.
    const bool want_seq = getenv("AULTRAI_DSPARK_MARKOV_SEQ") != nullptr || temp > 0.0f;
    bool done = false;
    if (!want_seq && p_gemv_q8_x7_ != VK_NULL_HANDLE && R == 256) {
        // Base logits are already resident (dspark_draft_block invalidated the
        // block output). Pre-bias argmax per row = the state token of the next.
        const float* base = act_base + lg_off;
        int32_t arg[MAXROW], state[MAXROW];
        state[0] = anchor;
        bool valid = true;
        for (int k = 0; k < NROW; k++) {
            int best = 0;
            const float* row = base + (size_t)k * (size_t)V;
            for (int v = 1; v < V; v++)
                if (row[v] > row[best]) best = v;
            arg[k] = best;
            if (k > 0) state[k] = arg[k - 1];
        }
        for (int k = 0; k < NROW; k++)
            if (state[k] < 0 || state[k] >= V) valid = false;

        if (valid) {
            // Gather + quantize the 7 W1 states into one contiguous aq/asc set.
            std::vector<int8_t> allq((size_t)NROW * R);
            std::vector<uint16_t> alls((size_t)NROW * (R / 32));
            for (int k = 0; k < NROW; k++) {
                for (int c = 0; c < R; c++)
                    x[c] = half_to_float(w1[(size_t)state[k] * R + (size_t)c]);
                quantize_row_q8(x, R, &allq[(size_t)k * R], &alls[(size_t)k * (R / 32)]);
            }
            memcpy(aq_.ptr, allq.data(), allq.size());
            memcpy(asc_.ptr, alls.data(), alls.size() * 2);
            vk.flush_range(aq_, 0, (uint64_t)allq.size());
            vk.flush_range(asc_, 0, (uint64_t)alls.size() * 2);

            VkCommandBuffer cb = vk.begin(true);
            PC pc{};
            pc.u[0] = 0; // wq_off
            pc.u[1] = 0; // ws_off
            pc.u[2] = 0; // aq_off (row 0)
            pc.u[3] = 0; // asc_off (row 0)
            pc.u[4] = (uint32_t)R;
            pc.u[5] = l.DMBIAS; // out row 0
            pc.u[6] = (uint32_t)V;
            pc.u[7] = (uint32_t)V; // out stride between activation rows
            pc.u[8] = (uint32_t)NROW;
            pc.u[9] = 0; // accumulate = 0: pure bias rows
            const uint32_t gx = (uint32_t)(((uint64_t)V + 31u) / 32u);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_gemv_q8_x7_);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0,
                                    nullptr);
            vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t)sizeof(PC),
                               pc.u);
            vkCmdDispatch(cb, gx, 1, 1);
            vk.end(cb);
            vk.submit(cb);
            vk.wait();
            vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cb);

            vk.invalidate_range(act_, (uint64_t)l.DMBIAS * 4, (uint64_t)NROW * V * 4);
            const float* bias = act_base + l.DMBIAS;
            if (temp <= 0.0f) {
                // Greedy only needs argmax(base + bias): no per-row copy.
                for (int k = 0; k < NROW; k++) {
                    const float* b = bias + (size_t)k * (size_t)V;
                    const float* g = base + (size_t)k * (size_t)V;
                    int best = 0;
                    float bv = g[0] + b[0], sv = -3.0e38f;
                    for (int v = 1; v < V; v++) {
                        const float x = g[v] + b[v];
                        if (x > bv) {
                            sv = bv;
                            bv = x;
                            best = v;
                        } else if (x > sv) {
                            sv = x;
                        }
                    }
                    out[k] = best;
                    margins[k] = bv - sv;
                }
            } else {
                std::vector<float> row((size_t)V);
                for (int k = 0; k < NROW; k++) {
                    const float* b = bias + (size_t)k * (size_t)V;
                    const float* g = base + (size_t)k * (size_t)V;
                    for (int v = 0; v < V; v++) row[(size_t)v] = g[v] + b[v];
                    out[k] = sample_row(row.data(), temp, 0, 1.0f, rng);
                }
            }
            // The batched pass used arg[k-1] (pre-bias) as the next state; if
            // the sampled token differs, recompute that row and the rest exactly.
            if (temp <= 0.0f) {
                int fix_from = NROW;
                for (int k = 1; k < NROW; k++) {
                    if (out[k - 1] != state[k]) { fix_from = k; break; }
                }
                for (int k = fix_from; k < NROW; k++) seq_row(k, out[k - 1], &out[k]);
            }
            done = true;
        }
    }

    if (!done) {
        int32_t prev = anchor;
        for (int k = 0; k < NROW; k++) {
            seq_row(k, prev, &out[k]);
            prev = out[k];
        }
    }
    // Tail confidence = mean margin over the later block positions (rows 2..k-1);
    // the first two positions are predictable on prose too, so they are not the
    // signal. With k < 3 fall back to the last available row.
    float csum = 0;
    for (int k = 2; k < NROW; k++) csum += margins[k];
    dspark_conf_ = (NROW > 2) ? csum / (float)(NROW - 2) : margins[NROW - 1];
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
        logi("[dspark] markov: %.2f ms for %d rows (W2 %.1f MB, %s)",
             dspark_markov_ms_, NROW, (double)V * R / 1048576.0,
             (want_seq || p_gemv_q8_x7_ == VK_NULL_HANDLE) ? "seq" : "batched");
    return 7;
}

} // namespace aul
