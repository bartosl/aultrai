// PORT-4: turn a model file + the current device into a FitInput for the pure
// planner (model/fit_plan.h) without loading any weights. Header-only JSON
// helpers keep the server unit test free of the engine/Vulkan link.
#pragma once
#include "model/fit_plan.h"
#include "model/load_error.h"

#include <cstdio>
#include <string>
#include <vector>

namespace aul {

struct VkCtx; // fwd: callers already include vk_ctx.h; the test does not

struct AutoFitDevice {
    uint64_t heap_bytes = 0; // usable device budget (heap, PORT-3 cap applied)
    uint64_t max_alloc = 0;  // maxMemoryAllocationSize
    bool uma = false;
    bool host_import = false; // VK_EXT_external_memory_host
};

struct AutoFitResult {
    FitInput input;
    FitPlan plan;
    std::string error; // non-empty: the header could not be read
    bool ok() const { return error.empty(); }
};

// Read the GGUF header (metadata + tensor sizes only), estimate the packed
// weights / KV / act / scratch, and call plan_fit. No Vulkan calls.
AutoFitResult autofit_plan(const std::string& model_path, const AutoFitDevice& dev,
                           int ctx_requested, int prefill_chunk);

// The same fields the engine already probes in VkCtx::init.
AutoFitDevice autofit_device_from_vk(const VkCtx& vk);

// One paste-able line: placement, every change and the reason.
std::string autofit_log_line(const FitPlan& p, const FitInput& in);

// JSON fragments shared by /api/load and the unit test.
inline std::string autofit_json_list(const std::vector<std::string>& v) {
    std::string o = "[";
    for (size_t i = 0; i < v.size(); i++) {
        if (i) o += ',';
        o += '"' + load_error_escape(v[i]) + '"';
    }
    o += ']';
    return o;
}

// {"ctx":..,"layers":..,"placement":"..","weights_ram":..,"changes":[..],"warnings":[..]}
inline std::string autofit_applied_json(const FitPlan& p, int applied_weights_ram) {
    char nums[160];
    snprintf(nums, sizeof(nums), "\"ctx\":%d,\"layers\":%d,\"placement\":\"%s\",\"weights_ram\":%d",
             p.ctx, p.layers, placement_name(p.placement), applied_weights_ram);
    return std::string("{") + nums + ",\"changes\":" + autofit_json_list(p.changes) +
           ",\"warnings\":" + autofit_json_list(p.warnings) + "}";
}

// Same diagnosis keys as the PORT-3 load error (error/stage/needed_bytes/
// budget_bytes/code), so the UI can show a refusal with the existing handler.
inline std::string autofit_refuse_json(const FitPlan& p, const FitInput& in) {
    LoadError e;
    e.code = "autofit_refuse";
    e.stage = "plan";
    e.message = p.reason.empty() ? "the model does not fit this device" : p.reason;
    const uint64_t ctx = (uint64_t)(in.ctx_requested > 0 ? in.ctx_requested : 1);
    e.needed_bytes = in.weights_bytes + in.kv_bytes_per_token * ctx + in.act_bytes +
                     in.scratch_bytes;
    e.budget_bytes = in.device_budget;
    return "{\"ok\":false,\"state\":\"error\"," + load_error_fields(e) + "}";
}

} // namespace aul
