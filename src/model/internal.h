// Internal plumbing shared by the engine modules (split from model.cpp, 2026-10-31).
// Nothing here is public API: engine users go through model.h.
#pragma once
#include <cstdint>
#include <cstdlib>

// Measurement-only sliding-window override. AULTRAI_ATTN_WINDOW=N forces a
// window for every attention layer (0 / unset = keep the model's own per-layer
// choice, i.e. no behaviour change by default). Both graphs read it so one env
// var window-tests the whole run.
inline uint32_t attn_window(bool sliding_layer, int cfg_window) {
    if (const char* e = getenv("AULTRAI_ATTN_WINDOW")) {
        int w = atoi(e);
        if (w > 0) return (uint32_t)w;
    }
    return sliding_layer ? (uint32_t)cfg_window : 0u;
}
#include <functional>
#include <vulkan/vulkan.h>

namespace aul {

// Push-constant block shared by every compute kernel: 8 common u32 slots plus
// 4 optional slots (attention sinks / sliding window). The pipeline layout
// reserves 48 B; kernels that only declare 32 B simply ignore the tail.
struct PC {
    uint32_t u[12];
};

// ---- quantization codecs (model/quant.cpp) - pure CPU, unit-tested ----
float half_to_float(uint16_t h);
uint16_t float_to_half(float v);
uint64_t xorshift64(uint64_t& s);
void k_scale_min(int j, const uint8_t* q, uint8_t* d, uint8_t* m);
uint32_t native_row_bytes(uint32_t type);
uint8_t native_fmt_of(uint32_t type);
uint32_t fmt_row_uvec(uint8_t fmt);
bool dll_dequant(int type, const uint8_t* src, int n, float* out);
void dequant_blocks(uint32_t type, const uint8_t* src, int n, float* out);
void quantize_row_q8(const float* x, int n, int8_t* dq, uint16_t* ds);
void quantize_row_q4k(const float* x, int n, uint8_t* out);

// The batched graph's dispatch plumbing, passed into per-block emitters so a
// block can live in its own file without re-deriving the graph context.
struct PreDispatch {
    std::function<void(VkPipeline, uint32_t, const PC&, const char*)> dispatch;
    std::function<void(VkPipeline, uint32_t, uint32_t, const PC&, const char*)> dispatch2;
    std::function<void(VkPipeline, uint32_t, uint32_t, uint32_t, const PC&, const char*)> dispatch3;
    std::function<void(uint64_t, uint64_t, uint32_t, uint32_t, uint32_t, uint32_t, const char*, int,
                       bool)>
        gemm;
    std::function<void(uint32_t, uint32_t)> quantize;
    std::function<VkPipeline(uint8_t)> moe_pipe; // Inkling: per-format expert GEMV
    bool* hold_bar = nullptr; // sibling barrier elision (graph_pre): defer one barrier
    // Q8 mirror of the FFN input XB written by hc_mix (AULTRAI_Q4_SHEXP_FUSE),
    // in 32-value block units. 0 = no mirror / fused shexp disabled.
    uint32_t xb_dup_blk = 0;
};

// Inkling-2 pass-0 MoE block (model/graph_inkling_moe.cpp). The descriptor keeps
// the emitter independent of Engine's private layout; the graph passes the
// same dispatch/quantize lambdas it uses for every other node.
struct InklingMoeDesc {
    int n_embd = 0, n_ff_exp = 0, n_expert = 0, n_expert_used = 0;
    uint64_t rt_f32 = 0;   // wf router [n_expert][E]
    uint32_t exp_b = 0;    // wf expert bias offset
    uint64_t ge_q = 0, ge_s = 0, ue_q = 0, ue_s = 0, de_q = 0, de_s = 0;
    uint8_t fmt_ge = 0, fmt_ue = 0, fmt_de = 0;
    uint32_t ge_stride = 0, ue_stride = 0, de_stride = 0;
    float situ_beta = 0, situ_lb = 0, weights_scale = 1.0f;
    uint32_t x_off = 0;     // act: normalized FFN input (float)
    uint32_t log_off = 0;   // act: router logits [n_expert]
    uint32_t gu_off = 0;    // act: gate slots [k][n_ff]
    uint32_t up_off = 0;    // act: up slots [k][n_ff]
    uint32_t out_off = 0;   // act: MoE output [E]
    uint32_t ffn_conv_wf = 0, conv_state = 0, conv_state_stride = 0;
    uint32_t cap_gate = 0xFFFFFFFFu, cap_situ = 0xFFFFFFFFu, cap_down = 0xFFFFFFFFu;
    uint32_t cap_down_slots = 0xFFFFFFFFu; // act: [n_expert_used][E] unweighted down
    VkPipeline p_copyf = VK_NULL_HANDLE;
    VkPipeline p_gemv_f32 = VK_NULL_HANDLE;
    VkPipeline p_route = VK_NULL_HANDLE, p_situ = VK_NULL_HANDLE,
               p_shortconv = VK_NULL_HANDLE;
};
void inkling_moe_emit(const InklingMoeDesc& d, const PreDispatch& pd);

} // namespace aul
