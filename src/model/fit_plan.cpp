#include "model/fit_plan.h"

#include <algorithm>
#include <cstdio>

namespace aul {
namespace {

constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kGiB = 1ull << 30;
constexpr uint64_t kChunk = 2ull * kGiB;     // weights are allocated in chunks
constexpr uint64_t kDriverMargin = 512ull * kMiB;

std::string gb(uint64_t bytes) {
    char buf[64];
    snprintf(buf, sizeof(buf), "%.1f GB", (double)bytes / 1e9);
    return buf;
}

uint64_t device_need(const FitInput& in, int ctx, uint64_t weights_on_device) {
    return weights_on_device + in.kv_bytes_per_token * (uint64_t)ctx + in.act_bytes +
           in.scratch_bytes + kDriverMargin;
}

uint64_t chunk_for(uint64_t weights) { return std::min(weights, kChunk); }

bool alloc_ok(const FitInput& in, uint64_t largest) {
    return in.max_alloc == 0 || largest <= in.max_alloc;
}

// Largest ctx in [min_ctx, ctx_requested] whose device need fits `limit`.
// The need is monotonic in ctx, so a binary search is exact.
int clamp_ctx(const FitInput& in, uint64_t weights_on_device, uint64_t limit) {
    if (device_need(in, in.ctx_requested, weights_on_device) <= limit) return in.ctx_requested;
    int lo = in.min_ctx, hi = in.ctx_requested, best = 0;
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        if (device_need(in, mid, weights_on_device) <= limit) {
            best = mid;
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    return best;
}

void note_ctx_change(FitPlan& p, const FitInput& in, int ctx) {
    if (ctx > 0 && ctx != in.ctx_requested) {
        p.changes.push_back("context " + std::to_string(in.ctx_requested) + " -> " +
                            std::to_string(ctx));
        p.warnings.push_back("shorter context: long prompts will be truncated");
    }
}

} // namespace

const char* placement_name(Placement p) {
    switch (p) {
    case Placement::Vram: return "vram";
    case Placement::HostImport: return "host-import";
    case Placement::Stream: return "stream";
    case Placement::Partial: return "partial";
    case Placement::Refuse: return "refuse";
    }
    return "refuse";
}

FitPlan plan_fit(const FitInput& in) {
    FitPlan p;
    if (in.weights_bytes == 0 || in.device_budget == 0) {
        p.reason = "no model or no device budget";
        return p;
    }

    // 1. Everything on the device.
    if (alloc_ok(in, chunk_for(in.weights_bytes)) &&
        device_need(in, in.ctx_requested, in.weights_bytes) <= in.device_budget) {
        p.placement = Placement::Vram;
        p.ctx = in.ctx_requested;
        p.estimated_bytes = device_need(in, p.ctx, in.weights_bytes);
        return p;
    }

    // 2. Same, with the context clamped.
    const int ctx_vram = clamp_ctx(in, in.weights_bytes, in.device_budget);
    if (ctx_vram > 0 && alloc_ok(in, chunk_for(in.weights_bytes))) {
        p.placement = Placement::Vram;
        p.ctx = ctx_vram;
        p.estimated_bytes = device_need(in, p.ctx, in.weights_bytes);
        note_ctx_change(p, in, ctx_vram);
        return p;
    }

    // 3. Weights in host memory (imported), KV/act on the device.
    if (in.host_import) {
        const bool host_fits = in.host_budget == 0 || in.weights_bytes <= in.host_budget;
        if (host_fits && alloc_ok(in, chunk_for(in.weights_bytes))) {
            const uint64_t limit = in.device_budget;
            int ctx = clamp_ctx(in, 0, limit);
            if (ctx > 0) {
                p.placement = Placement::HostImport;
                p.ctx = ctx;
                p.estimated_bytes = device_need(in, ctx, 0);
                p.changes.push_back("weights imported from system RAM (" +
                                    gb(in.weights_bytes) + ")");
                note_ctx_change(p, in, ctx);
                return p;
            }
        }
    }

    // 4. Weights streamed from disk: same host requirement, no residency.
    if (in.host_budget == 0 || in.weights_bytes <= in.host_budget) {
        int ctx = clamp_ctx(in, 0, in.device_budget);
        if (ctx > 0 && alloc_ok(in, kChunk)) {
            p.placement = Placement::Stream;
            p.ctx = ctx;
            p.weights_ram_pct = 0;
            p.estimated_bytes = device_need(in, ctx, 0);
            p.changes.push_back("weights streamed from disk, " + gb(in.weights_bytes) +
                                " stays on the SSD");
            p.warnings.push_back("disk streaming: much slower decode than a RAM load");
            note_ctx_change(p, in, ctx);
            return p;
        }
    }

    // 5. Partial layers: scale the weights by the fraction we keep.
    if (in.layers_total > 1) {
        for (int keep = in.layers_total - 1; keep >= 1; keep--) {
            const uint64_t w = (uint64_t)((double)in.weights_bytes * keep / in.layers_total);
            const int ctx = clamp_ctx(in, w, in.device_budget);
            if (ctx <= 0) continue;
            if (!alloc_ok(in, chunk_for(w))) continue;
            p.placement = Placement::Partial;
            p.ctx = ctx;
            p.layers = keep;
            p.estimated_bytes = device_need(in, ctx, w);
            p.changes.push_back("layers " + std::to_string(in.layers_total) + " -> " +
                                std::to_string(keep));
            p.warnings.push_back("partial layers change the output; treat it as a fallback");
            note_ctx_change(p, in, ctx);
            return p;
        }
    }

    // 6. Refuse with the numbers the user needs to act on.
    p.placement = Placement::Refuse;
    p.reason = "model " + gb(in.weights_bytes) + " + KV/act do not fit " +
               gb(in.device_budget) + " of device memory, and system RAM (" +
               gb(in.host_budget) + ") cannot hold the weights either";
    return p;
}

} // namespace aul
