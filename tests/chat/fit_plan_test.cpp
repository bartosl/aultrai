// Fit planner unit tests. No model, no GPU, no Vulkan.
#include "model/fit_plan.h"

#include <cstdint>
#include <cstdio>
#include <string>

using namespace aul;

namespace {

int g_pass = 0, g_fail = 0;

void check(bool ok, const char* what) {
    if (ok) {
        g_pass++;
    } else {
        g_fail++;
        printf("  FAIL: %s\n", what);
    }
}

constexpr uint64_t MiB = 1ull << 20;
constexpr uint64_t GiB = 1ull << 30;

FitInput base_input() {
    FitInput in;
    in.weights_bytes = 9776ull * 1000 * 1000;      // ~9.78 GB MiniCPM5 Q4_K_M
    in.kv_bytes_per_token = 28672;                 // 28 layers * 2 kv * 128 * 2 * 2
    in.act_bytes = 200ull * MiB;
    in.scratch_bytes = 100ull * MiB;
    in.ctx_requested = 16384;
    in.min_ctx = 512;
    in.layers_total = 28;
    in.device_budget = 15900ull * 1000 * 1000;     // 16 GB carveout minus margin
    in.host_budget = 60ull * GiB;
    in.max_alloc = 2ull * GiB;
    in.uma = true;
    in.host_import = true;
    return in;
}

uint64_t need(const FitInput& in, int ctx, uint64_t weights) {
    return weights + in.kv_bytes_per_token * (uint64_t)ctx + in.act_bytes + in.scratch_bytes +
           512ull * MiB;
}

void test_all_fits() {
    FitInput in = base_input();
    FitPlan p = plan_fit(in);
    check(p.placement == Placement::Vram, "fits: vram");
    check(p.ctx == in.ctx_requested, "fits: ctx unchanged");
    check(p.changes.empty(), "fits: no changes");
    check(p.estimated_bytes <= in.device_budget, "fits: under budget");
}

void test_ctx_clamp() {
    FitInput in = base_input();
    in.device_budget = need(in, 8192, in.weights_bytes); // exactly enough for 8k
    FitPlan p = plan_fit(in);
    check(p.placement == Placement::Vram, "clamp: still vram");
    check(p.ctx == 8192, "clamp: ctx == 8192");
    check(!p.changes.empty(), "clamp: change reported");
    check(p.estimated_bytes <= in.device_budget, "clamp: under budget");
}

void test_host_import() {
    FitInput in = base_input();
    in.device_budget = 3ull * GiB; // weights cannot live here
    FitPlan p = plan_fit(in);
    check(p.placement == Placement::HostImport, "host: imported");
    check(p.ctx > 0, "host: ctx chosen");
    check(p.estimated_bytes <= in.device_budget, "host: device part fits");
    check(!p.changes.empty(), "host: change reported");
}

void test_stream_no_host_import() {
    FitInput in = base_input();
    in.device_budget = 3ull * GiB;
    in.host_import = false;
    FitPlan p = plan_fit(in);
    check(p.placement == Placement::Stream, "stream: chosen");
    check(p.weights_ram_pct == 0, "stream: nothing resident");
    check(p.estimated_bytes <= in.device_budget, "stream: fits");
}

void test_partial_layers() {
    FitInput in = base_input();
    in.device_budget = 6ull * GiB;
    in.host_import = false;
    in.host_budget = 4ull * GiB; // cannot hold the full weights either
    FitPlan p = plan_fit(in);
    check(p.placement == Placement::Partial, "partial: chosen");
    check(p.layers > 0 && p.layers < in.layers_total, "partial: fewer layers");
    check(!p.warnings.empty(), "partial: warning present");
    check(p.estimated_bytes <= in.device_budget, "partial: fits");
}

void test_refuse() {
    FitInput in = base_input();
    in.device_budget = 1ull * GiB;
    in.host_budget = 1ull * GiB;
    in.host_import = false;
    in.layers_total = 0;
    FitPlan p = plan_fit(in);
    check(p.placement == Placement::Refuse, "refuse: chosen");
    check(!p.reason.empty(), "refuse: reason present");
}

void test_max_alloc_forces_fallback() {
    FitInput in = base_input();
    in.max_alloc = 256ull * MiB; // smaller than a 2 GiB weights chunk
    FitPlan p = plan_fit(in);
    check(p.placement != Placement::Vram, "maxalloc: no vram plan");
    check(p.placement != Placement::Refuse || !p.reason.empty(), "maxalloc: explainable");
}

void test_zero_inputs() {
    FitInput in;
    FitPlan p = plan_fit(in);
    check(p.placement == Placement::Refuse, "zero: refuse");
    check(!p.reason.empty(), "zero: reason");
}

void test_budget_property() {
    // 200 pseudo-random budgets: a plan never claims more than the device has.
    uint64_t seed = 12345;
    int bad = 0;
    for (int i = 0; i < 200; i++) {
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        FitInput in = base_input();
        in.device_budget = (seed >> 20) % (16ull * GiB) + 512ull * MiB;
        in.host_budget = (seed >> 13) % (64ull * GiB) + 1ull * GiB;
        in.host_import = (seed & 1) != 0;
        FitPlan p = plan_fit(in);
        if (p.placement != Placement::Refuse && p.estimated_bytes > in.device_budget) bad++;
    }
    check(bad == 0, "property: every plan fits its budget");
}

void test_placement_names() {
    check(std::string(placement_name(Placement::Vram)) == "vram", "name: vram");
    check(std::string(placement_name(Placement::Refuse)) == "refuse", "name: refuse");
}

} // namespace

int main() {
    printf("fit_plan tests\n");
    test_all_fits();
    test_ctx_clamp();
    test_host_import();
    test_stream_no_host_import();
    test_partial_layers();
    test_refuse();
    test_max_alloc_forces_fallback();
    test_zero_inputs();
    test_budget_property();
    test_placement_names();
    printf("FIT PLAN TEST %s: %d passed, %d failed\n", g_fail ? "FAIL" : "PASS", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
