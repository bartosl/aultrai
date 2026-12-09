// PERF-AUTOTUNE: device-side sweep. Times the real dense f16 GEMM pipelines on
// the engine's own buffers, feeds the pure selection logic in autotune.cpp, and
// applies/caches the choice. Kept apart from autotune.cpp so the selection
// logic stays free of Vulkan and unit-testable.
#include "model.h"
#include "model/autotune.h"
#include "platform.h"

#if __has_include("build_id.h")
#include "build_id.h"
#endif
#ifndef AULTRAI_BUILD_NO
#define AULTRAI_BUILD_NO 0
#endif

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace aul {
namespace {

// AMD shader-core properties (CU count) when the device exposes them. The
// extension does not need to be enabled just to query its properties.
uint32_t amd_cu_count(VkPhysicalDevice gpu, VkInstance inst) {
    uint32_t n = 0;
    if (vkEnumerateDeviceExtensionProperties(gpu, nullptr, &n, nullptr) != VK_SUCCESS) return 0;
    std::vector<VkExtensionProperties> e(n);
    if (vkEnumerateDeviceExtensionProperties(gpu, nullptr, &n, e.data()) != VK_SUCCESS) return 0;
    bool has = false;
    for (auto& x : e)
        if (!strcmp(x.extensionName, VK_AMD_SHADER_CORE_PROPERTIES_EXTENSION_NAME)) has = true;
    if (!has) return 0;
    auto fn = (PFN_vkGetPhysicalDeviceProperties2)vkGetInstanceProcAddr(
        inst, "vkGetPhysicalDeviceProperties2");
    if (!fn) return 0;
    VkPhysicalDeviceShaderCorePropertiesAMD sc{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_PROPERTIES_AMD};
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    p2.pNext = &sc;
    fn(gpu, &p2);
    return sc.shaderEngineCount * sc.shaderArraysPerEngineCount * sc.computeUnitsPerShaderArray;
}

std::string driver_string(const VkPhysicalDeviceProperties& p) {
    char b[64];
    snprintf(b, sizeof(b), "%u.%u.%u.%u", (p.driverVersion >> 22) & 0x3ff,
             (p.driverVersion >> 12) & 0x3ff, (p.driverVersion >> 2) & 0x3ff,
             p.driverVersion & 0x3);
    return b;
}

} // namespace

void Engine::autotune_load() {
    at_dense_pipe_ = VK_NULL_HANDLE;
    at_dense_bm_ = at_dense_bn_ = 0;

    const char* env = getenv("AULTRAI_AUTOTUNE");
    const bool opt_in = at_env_opt_in(env);
    const bool force = at_env_force(env);
    // An explicit AULTRAI_DENSE_TILE is a deliberate override; autotune only
    // owns the "auto" decision.
    const char* dt = getenv("AULTRAI_DENSE_TILE");
    if (dt && strcmp(dt, "off") && strcmp(dt, "auto")) {
        logi("[hw] autotune: explicit AULTRAI_DENSE_TILE=%s wins; no sweep", dt);
        return;
    }
    if (dt && !strcmp(dt, "off")) {
        logi("[hw] autotune: dense tiling disabled by AULTRAI_DENSE_TILE=off");
        return;
    }
    if (getenv("AULTRAI_PREFILL_TILES")) {
        logi("[hw] autotune: AULTRAI_PREFILL_TILES is an explicit override; no sweep");
        return;
    }
    if (!p_gemm_f16_cm_q8w_) {
        logi("[hw] autotune: fused Q8 prefill disabled; keeping today's dense tiles");
        return;
    }

    const std::string device = vk.props.deviceName;
    const std::string driver = driver_string(vk.props);
    const std::string commit = std::to_string(AULTRAI_BUILD_NO);
    const std::string path = at_cache_path(device, driver, commit);

    // Default-off gate (owner decision 2026-12-09): default-on measured 16-21 %
    // slower than today's rule in the real graph, so a sweep selection is not
    // trusted until it is proven end-to-end. A cached profile still logs once
    // and is not applied.
    AtCache cached;
    const bool has_cache = at_cache_read(path, cached);
    if (!opt_in) {
        const bool explicit_off = env && env[0] == '0' && env[1] == 0;
        logi("[hw] autotune: %s - using today's dense tiles%s%s",
             explicit_off ? "disabled (AULTRAI_AUTOTUNE=0)"
                          : "off by default (AULTRAI_AUTOTUNE=1 opts in)",
             has_cache ? "; cached profile ignored: " : "",
             has_cache ? at_log_body(cached, true).c_str() : "");
        return;
    }

    auto pipeline_for = [&](const char* spv) -> VkPipeline {
        if (!strcmp(spv, "gemm_f16_cm_q8w")) return p_gemm_f16_cm_q8w_;
        if (!strcmp(spv, "gemm_f16_cm_q8w_bn128")) {
            if (!p_gemm_f16_cm_q8w_bn128_)
                p_gemm_f16_cm_q8w_bn128_ = vk.make_pipeline_optional("gemm_f16_cm_q8w_bn128", 32);
            return p_gemm_f16_cm_q8w_bn128_;
        }
        if (!strcmp(spv, "gemm_f16_cm_q8w_bm128")) {
            if (!p_gemm_f16_cm_q8w_bm128_)
                p_gemm_f16_cm_q8w_bm128_ = vk.make_pipeline_optional("gemm_f16_cm_q8w_bm128", 32);
            return p_gemm_f16_cm_q8w_bm128_;
        }
        return VK_NULL_HANDLE;
    };

    // Apply a cached/selected variant to the dispatch fields. Returns false if
    // the pipeline is missing, in which case the legacy rule stays in charge.
    auto apply = [&](const AtCache& c) -> bool {
        if (c.dense.empty() || c.dense == "heuristic") return true;
        VkPipeline p = pipeline_for(c.dense.c_str());
        if (!p) return false;
        at_dense_pipe_ = p;
        at_dense_bm_ = c.dense_bm;
        at_dense_bn_ = c.dense_bn;
        return at_dense_bm_ > 0 && at_dense_bn_ > 0;
    };

    if (!force) {
        if (has_cache && cached.device == device && cached.driver == driver &&
            cached.engine == commit && apply(cached)) {
            logi("[hw] autotune: %s", at_log_body(cached, true).c_str());
            return;
        }
    }

    if (!vk.coopmat) {
        logi("[hw] autotune: no cooperative matrix; keeping today's dense tiles");
        return;
    }

    AtLimits lim;
    lim.max_shared = vk.props.limits.maxComputeSharedMemorySize;
    lim.max_invocations = vk.props.limits.maxComputeWorkGroupInvocations;
    lim.cu_count = amd_cu_count(vk.gpu, vk.inst);
    lim.coopmat = vk.coopmat;
    lim.cm_m = vk.cm_m;
    lim.cm_n = vk.cm_n;
    lim.cm_k = vk.cm_k;

    const std::vector<AtShape> shapes = {{512, 2048, 4096}, {512, 4096, 2048}, {512, 2048, 8192}};

    // Empty-submit overhead, subtracted from every timed batch (submit+wait is
    // a fixed cost that would otherwise dominate the small-K shapes).
    double overhead_ms = 0.0;
    {
        std::vector<double> s;
        for (int i = 0; i < 5; i++) {
            VkCommandBuffer cb = vk.begin(true);
            vk.end(cb);
            double t0 = now_ms();
            vk.submit(cb);
            vk.wait();
            s.push_back(now_ms() - t0);
            vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cb);
        }
        std::sort(s.begin(), s.end());
        overhead_ms = s[2];
    }

    // Zero the synthetic A (f16) region so the timing is never polluted by
    // uninitialised/NaN bytes. The Q8 weights are real repacked bytes at wq_ 0
    // (valid, in-bounds) and their contents do not affect the schedule.
    uint64_t a_max = 0;
    for (auto& sh : shapes) a_max = std::max<uint64_t>(a_max, (uint64_t)sh.M * sh.K * 2);
    if (a_max <= af16_.size) { memset(af16_.ptr, 0, (size_t)a_max); vk.flush(af16_); }

    auto measure = [&](const AtCandidate& c, const AtShape& s) -> double {
        VkPipeline p = pipeline_for(c.spv);
        if (!p) return -1.0;
        // Fused Q8: weights are N*K bytes in wq_ + N*K/32 f16 scales in ws_;
        // activations are M*K f16 in af16_; output M*N f32 in act_.
        if ((uint64_t)s.M * s.K * 2 > af16_.size || (uint64_t)s.N * s.K > wq_.size ||
            (uint64_t)s.N * s.K / 32 * 2 > ws_.size || (uint64_t)s.M * s.N * 4 > act_.size)
            return -1.0;
        uint32_t* dyn = (uint32_t*)dyn_.ptr;
        dyn[4] = (uint32_t)s.M;
        vk.flush(dyn_);
        PC g{};
        g.u[0] = 0; // A f16 offset
        g.u[1] = 0; // Q8 weight bytes (uvec4 units)
        g.u[2] = 0; // out f32 offset
        g.u[3] = (uint32_t)s.K;
        g.u[4] = (uint32_t)s.N;
        g.u[5] = (uint32_t)s.N; // ostride
        g.u[6] = 0;             // Q8 block scales (f16 units)
        g.u[7] = 0;             // GEMM mode
        const uint32_t gx = (uint32_t)((s.M + c.BM - 1) / c.BM);
        const uint32_t gy = (uint32_t)((s.N + c.BN - 1) / c.BN);
        auto record = [&](int iters) -> double {
            VkCommandBuffer cb = vk.begin(true);
            for (int it = 0; it < iters; it++) {
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p);
                vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds,
                                        0, nullptr);
                vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t)sizeof(PC),
                                   g.u);
                vkCmdDispatch(cb, gx, gy, 1);
                vk.barrier(cb);
            }
            vk.end(cb);
            double t0 = now_ms();
            vk.submit(cb);
            vk.wait();
            double ms = (now_ms() - t0) / iters - overhead_ms;
            vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cb);
            return ms > 0 ? ms : 0.0001;
        };
        record(1); // warm
        return record(2);
    };

    // Today's fused-Q8 default is the BM64/BN64 kernel for every shape (the
    // wide BN128 tile is opt-in via AULTRAI_PREFILL_TILES, which we skip above).
    // The >= 2% baseline is therefore the base variant aggregate.
    const std::vector<AtCandidate>& dc = at_dense_candidates();
    int i_base = 0;
    for (int i = 0; i < (int)dc.size(); i++)
        if (dc[(size_t)i].base) i_base = i;
    auto heuristic = [i_base](int) { return i_base; };

    AtResult r;
    const double t0 = now_ms();
    try {
        r = at_sweep(AtFamily::Dense, lim, shapes, measure, heuristic);
    } catch (const std::exception& e) {
        r.ok = false;
        r.error = e.what();
    }
    const double sweep_ms = now_ms() - t0;

    AtCache out;
    out.device = device;
    out.driver = driver;
    out.engine = commit;
    out.dense = "heuristic";
    out.moe = "mg16";
    if (r.ok && r.winner >= 0) {
        const AtCandidate& w = dc[(size_t)r.winner];
        out.dense_bm = w.BM;
        out.dense_bn = w.BN;
    }
    out.winner_ms = r.winner_ms;
    out.base_ms = r.base_ms;

    if (r.ok) {
        if (!r.keep_base && r.winner >= 0) out.dense = dc[(size_t)r.winner].spv;
        if (!apply(out)) out.dense = "heuristic";
        at_cache_write(path, out);
        if (const char* rep = getenv("AULTRAI_AUTOTUNE_REPORT")) {
            FILE* f = fopen(rep, "wb");
            if (f) {
                fprintf(f, "# PERF-AUTOTUNE sweep\n\n");
                fprintf(f, "device: %s\ndriver: %s\nengine: build %s\nshapes: 512x2048x4096, "
                           "512x4096x2048, 512x2048x8192\n\n",
                        device.c_str(), driver.c_str(), commit.c_str());
                fprintf(f, "| candidate | shape | ms | validity |\n|---|---|---|---|\n");
                for (auto& pt : r.points) {
                    const AtCandidate& c = dc[(size_t)pt.cand];
                    const AtShape& s = shapes[(size_t)pt.shape];
                    char nm[96];
                    snprintf(nm, sizeof(nm), "%s", c.name);
                    char sm[48];
                    snprintf(sm, sizeof(sm), "%dx%dx%d", s.M, s.N, s.K);
                    if (pt.valid == AtValid::Ok && pt.ms >= 0)
                        fprintf(f, "| %s | %s | %.3f | %s |\n", nm, sm, pt.ms, "measured");
                    else if (pt.valid == AtValid::Ok)
                        fprintf(f, "| %s | %s | - | %s |\n", nm, sm, "not measured");
                    else
                        fprintf(f, "| %s | %s | - | %s |\n", nm, sm,
                                at_valid_reason(pt.valid));
                }
                fprintf(f, "\nwinner: %s (%.3f ms) | base: %.3f ms | heuristic: %.3f ms\n",
                        r.winner >= 0 ? dc[(size_t)r.winner].name : "none", r.winner_ms, r.base_ms,
                        r.have_heuristic ? r.heuristic_ms : -1.0);
                fclose(f);
            }
        }
        logi("[hw] autotune: %s (sweep %.0f ms)", at_log_body(out, false).c_str(), sweep_ms);
    } else {
        const char* err = r.error.empty() ? "unknown" : r.error.c_str();
        logi("[hw] autotune: sweep failed (%s); keeping today's dense tiles", err);
    }
}

} // namespace aul
