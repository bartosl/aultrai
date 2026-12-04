// Internal plumbing shared by the engine modules (split from model.cpp, 2026-10-31).
// Nothing here is public API: engine users go through model.h.
#pragma once
#include <cstdint>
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
};

} // namespace aul
