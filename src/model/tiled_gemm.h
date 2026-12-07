// Tiled IQ4_XS GEMM emitter (prefill prototype, AULTRAI_TILED_GEMM=1).
//
// The kernels dequantize each 32-column weight tile once per BM activation rows
// instead of the 16 separate 32-token passes of gemm_iq4xs. This module owns the
// host-side decision so the batched-graph emitter (graph_pre.cpp) only gets one
// call. Everything is opt-in and default-off; the existing path remains when the
// flag is unset or the shape/format does not qualify.
//
// Arms (fastest first):
//   gemm_iq4xs_tiled_cm8  s8 x s8 -> s32 coopmat, per-32 scales in f32 after the
//                         sub-block. Exact integer dot at tensor-pipe speed.
//   gemm_iq4xs_tiled_s8   dp4a fallback (same numerics, compute-bound).
//   gemm_iq4xs_tiled      f16 coopmat (AULTRAI_TILED_GEMM_F16=1): ~14 % faster
//                         than the old path but folds the scale into f16 and
//                         fails --test-prefill top1. Kept for the record.
//
// Kept out of graph_pre.cpp deliberately: that file is grandfathered over the
// 500-line rule and new emitter logic belongs in its own module (AGENTS.md 1).
#pragma once
#include <vulkan/vulkan.h>

#include <cstdio>
#include <cstdlib>
#include <functional>

#include "internal.h"

namespace aul {

struct TiledGemmArm {
    VkPipeline pipe = VK_NULL_HANDLE;
    uint32_t bm = 128;  // token rows per workgroup tile
    uint32_t bn = 64;   // weight rows per workgroup tile
};

inline bool tiled_gemm_requested() {
    static const bool on = getenv("AULTRAI_TILED_GEMM") != nullptr;
    return on;
}

// Emits one dispatch for the whole M and returns true, or returns false and
// leaves the caller's existing fallback chain untouched.
//
// Guards:
//   fmt == 5        IQ4_XS only (the pilot format)
//   M >= 64         excludes the M=1 decode graph and the M=2..5 MTP verify
//                   graph; the M=32 short-prompt graph also stays on dp4a
//   n_rows % 64     64-row workgroup tile
//   cols % 256      whole IQ4_XS super-blocks
//   ostride >= N    output rows are written contiguously per token row
inline bool emit_tiled_iq4xs_gemm(
    const TiledGemmArm& f16_arm, const TiledGemmArm& dp4a_arm, const TiledGemmArm& cm8_arm,
    int fmt, int M, uint64_t wq_off, uint32_t n_rows, uint32_t cols, uint32_t out_off,
    uint32_t ostride,
    const std::function<void(VkPipeline, uint32_t, uint32_t, const PC&, const char*)>&
        dispatch2) {
    if (!tiled_gemm_requested() || fmt != 5) return false;
    if (M < 64 || (n_rows % 64u) != 0u || (cols % 256u) != 0u || ostride < n_rows) return false;
    // Debug bisection: AULTRAI_TILED_GEMM_SKIP=<cols> keeps that K width on the
    // old path (e.g. 4096 isolates GDN ssm_out, 2048 the qkv/gate class).
    if (const char* skip = getenv("AULTRAI_TILED_GEMM_SKIP"))
        if ((uint32_t)atoi(skip) == cols) return false;
    TiledGemmArm arm = cm8_arm.pipe != VK_NULL_HANDLE ? cm8_arm : dp4a_arm;
    if (getenv("AULTRAI_TILED_GEMM_F16") && f16_arm.pipe != VK_NULL_HANDLE) arm = f16_arm;
    if (getenv("AULTRAI_TILED_GEMM_DP4A") && dp4a_arm.pipe != VK_NULL_HANDLE) arm = dp4a_arm;
    if (arm.pipe == VK_NULL_HANDLE) return false;
    if ((n_rows % arm.bn) != 0u) return false;
    if (getenv("AULTRAI_TILED_GEMM_LOG")) {
        const char* an = arm.pipe == cm8_arm.pipe ? "cm8"
                         : arm.pipe == dp4a_arm.pipe ? "s8"
                                                     : "f16";
        fprintf(stderr, "[tiled] arm=%s M=%d rows=%u cols=%u ostride=%u out=%u\n", an, M,
                n_rows, cols, ostride, out_off);
    }

    PC g{};
    g.u[0] = (uint32_t)(wq_off / 16);  // wq offset in uvec4 units
    g.u[1] = out_off;
    g.u[2] = cols;
    g.u[3] = n_rows;
    g.u[4] = ostride;
    dispatch2(arm.pipe, (uint32_t)((M + (int)arm.bm - 1) / (int)arm.bm), n_rows / arm.bn, g,
              "pre gemm iq4xs tiled");
    return true;
}

}  // namespace aul
