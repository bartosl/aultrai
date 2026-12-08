// Pure placement planner: model + device -> a plan that fits. No Vulkan, no I/O.
//
// The engine calls this before it allocates anything, so a device that cannot
// hold the model produces a readable plan (or a refusal with numbers) instead
// of an allocation failure. Everything here is deterministic and unit-tested.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace aul {

struct FitInput {
    uint64_t weights_bytes = 0;      // packed weights (Q8 blob estimate)
    uint64_t kv_bytes_per_token = 0; // layers * kv_heads * head_dim * 2 * 2
    uint64_t act_bytes = 0;          // activation arena for the prefill chunk
    uint64_t scratch_bytes = 0;      // scales, wscratch, quantize scratch
    int ctx_requested = 16384;
    int min_ctx = 512;               // never plan below this
    int layers_total = 0;            // 0 = unknown; disables PARTIAL
    uint64_t device_budget = 0;      // memory we may use on the device
    uint64_t host_budget = 0;        // system RAM we may use for the weights
    uint64_t max_alloc = 0;          // maxMemoryAllocationSize
    bool uma = false;                // device memory is system memory
    bool host_import = false;        // VK_EXT_external_memory_host available
};

enum class Placement {
    Vram,       // weights + KV + activations on the device
    HostImport, // weights imported from host memory, KV/act on the device
    Stream,     // weights stay on disk, streamed through the device
    Partial,    // only a prefix of the layers (output changes)
    Refuse
};

struct FitPlan {
    Placement placement = Placement::Refuse;
    int ctx = 0;
    int layers = 0;          // 0 = all layers
    int weights_ram_pct = 100;
    uint64_t estimated_bytes = 0; // device-side footprint of the plan
    std::vector<std::string> changes;  // human-readable, one per decision
    std::vector<std::string> warnings; // quality/behaviour consequences
    std::string reason;                // populated for Refuse
};

// Plan a placement. Never throws, never allocates more than a few strings.
FitPlan plan_fit(const FitInput& in);

const char* placement_name(Placement p);

} // namespace aul
