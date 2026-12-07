// Tiled IQ4_XS GEMM emitter (prefill prototype, AULTRAI_TILED_GEMM=1).
//
// The kernel (src/vk/kernels/gemm_iq4xs_tiled.comp) dequantizes each weight tile
// once per 128 activation rows. This module owns the host-side decision so the
// batched-graph emitter (graph_pre.cpp) only gets a single call. Everything here
// is opt-in and default-off; the existing 32-token dp4a passes remain the path
// whenever the flag is unset or the shape/format does not qualify.
//
// Kept out of graph_pre.cpp deliberately: that file is grandfathered over the
// 500-line rule and new emitter logic belongs in its own module (AGENTS.md 1).
#pragma once
#include <vulkan/vulkan.h>

#include <cstdlib>
#include <functional>

#include "internal.h"

namespace aul {

inline bool tiled_gemm_requested() {
    static const bool on = getenv("AULTRAI_TILED_GEMM") != nullptr;
    return on;
}

// Emits one dispatch for the whole M and returns true, or returns false and
// leaves the caller's existing fallback chain untouched.
//
// Guards:
//   fmt == 5        IQ4_XS only (the pilot format)
//   coopmat         f16 cooperative-matrix pipe
//   M >= 64         excludes the M=1 decode graph and the M=2..5 MTP verify
//                   graph; the M=32 short-prompt graph also stays on dp4a
//   n_rows % 64     64-row workgroup tile
//   cols % 256      whole IQ4_XS super-blocks
//   ostride >= N    output rows are written contiguously per token row
inline bool emit_tiled_iq4xs_gemm(
    VkPipeline pipe, bool coopmat, int fmt, int M, uint64_t wq_off, uint32_t n_rows,
    uint32_t cols, uint32_t out_off, uint32_t ostride,
    const std::function<void(VkPipeline, uint32_t, uint32_t, const PC&, const char*)>&
        dispatch2) {
    if (!tiled_gemm_requested() || !coopmat || fmt != 5 || pipe == VK_NULL_HANDLE) return false;
    if (M < 64 || (n_rows % 64u) != 0u || (cols % 256u) != 0u || ostride < n_rows) return false;
    PC g{};
    g.u[0] = (uint32_t)(wq_off / 16);  // wq offset in uvec4 units
    g.u[1] = out_off;
    g.u[2] = cols;
    g.u[3] = n_rows;
    g.u[4] = ostride;
    dispatch2(pipe, (uint32_t)((M + 127) / 128), n_rows / 64u, g, "pre gemm iq4xs tiled");
    return true;
}

}  // namespace aul
