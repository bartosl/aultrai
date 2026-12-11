// Explicit-context memory budget check (MEM-DIET).
//
// weights.cpp knows the target weight blob, the KV stride, the activation arena
// and the (windowed) draft cache before it allocates. This header owns the pure
// arithmetic and the user-facing message so the decision can be unit-tested
// without a GPU, and so --ctx / /api/load refuse a configuration that would
// otherwise only surface later as a bare vkAllocateMemory -2 or a device loss.
#pragma once
#include <cstdint>
#include <cstdio>
#include <string>

namespace aul {

// Headroom kept free so a fitting ctx does not sit one allocation from failure
// (the desktop and the driver also hold part of the same host-visible heap).
constexpr uint64_t kCtxBudgetMarginBytes = 512ull << 20;

struct CtxBudget {
    uint64_t weights = 0; // target weight blob + norms/ssm sidecars
    uint64_t kv = 0;      // K/V pair for the requested ctx
    uint64_t act = 0;     // activation arena (includes the windowed draft cache)
    uint64_t draft = 0;   // draft weight blob (0 when no draft)
    uint64_t heap = 0;    // usable Vulkan heap size (0 = unknown: skip)
    uint64_t margin = kCtxBudgetMarginBytes;

    uint64_t needed() const { return weights + kv + act + draft; }
    uint64_t available() const { return heap > margin ? heap - margin : 0; }
    bool fits() const { return heap == 0 || needed() <= available(); }
};

struct CtxBudgetVerdict {
    bool ok = true;
    int suggest_ctx = 0; // largest ctx that fits, rounded down to 1K (0 = none)
    std::string message;
};

// `ctx` is the requested context, `kv_per_token` its K/V bytes per token, and
// `alloc_cap` the per-buffer maxMemoryAllocationSize ctx cap (0 = none).
inline CtxBudgetVerdict ctx_budget_check(const CtxBudget& b, int ctx, uint64_t kv_per_token,
                                         uint64_t alloc_cap) {
    CtxBudgetVerdict v;
    if (b.fits()) return v;
    const uint64_t other = b.weights + b.act + b.draft;
    uint64_t max_ctx = 0;
    if (kv_per_token && b.available() > other)
        max_ctx = (b.available() - other) / kv_per_token;
    if (alloc_cap && max_ctx > alloc_cap) max_ctx = alloc_cap;
    max_ctx &= ~1023ull; // round down to 1K
    v.ok = false;
    v.suggest_ctx = (int)max_ctx;
    char msg[640];
    if (max_ctx >= 1024) {
        snprintf(msg, sizeof(msg),
                 "ctx %d does not fit the Vulkan heap: needs %.1f GB (weights %.1f + KV %.1f + "
                 "act %.1f + draft %.1f), only %.1f GB available (heap %.1f - margin %.1f). "
                 "Use --ctx %d or smaller.",
                 ctx, (double)b.needed() / 1e9, (double)b.weights / 1e9, (double)b.kv / 1e9,
                 (double)b.act / 1e9, (double)b.draft / 1e9, (double)b.available() / 1e9,
                 (double)b.heap / 1e9, (double)b.margin / 1e9, v.suggest_ctx);
    } else {
        snprintf(msg, sizeof(msg),
                 "ctx %d does not fit the Vulkan heap: needs %.1f GB (weights %.1f + KV %.1f + "
                 "act %.1f + draft %.1f), only %.1f GB available (heap %.1f - margin %.1f). "
                 "No --ctx fits; reduce weights or the activation arena.",
                 ctx, (double)b.needed() / 1e9, (double)b.weights / 1e9, (double)b.kv / 1e9,
                 (double)b.act / 1e9, (double)b.draft / 1e9, (double)b.available() / 1e9,
                 (double)b.heap / 1e9, (double)b.margin / 1e9);
    }
    v.message = msg;
    return v;
}

} // namespace aul
