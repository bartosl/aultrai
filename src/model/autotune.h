// PERF-AUTOTUNE: per-device GEMM tile selection.
//
// The selection logic here is PURE (no Vulkan, no filesystem writes beyond the
// explicit cache helpers) so the hierarchical sweep, validity filter and cache
// format are unit-testable on the CPU. The engine supplies the one impure piece
// - a `AtMeasure` callback that times a real pipeline on the device.
#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace aul {

enum class AtFamily { Dense, Moe };

// One candidate GEMM variant. `exact` means the vk suite already proves it
// writes the same bytes as `base` on the production shapes; only exact variants
// are ever measured or selected. `available` means the pipeline exists and is
// wired into a dispatch path.
struct AtCandidate {
    const char* name; // display, e.g. "BM64/BN128/BK32/v16"
    const char* spv;  // embedded SPIR-V / pipeline name
    AtFamily family;
    uint16_t BM, BN, BK;
    uint16_t local;   // local_size_x (workgroup invocations)
    bool base;        // reference variant (the "vs base" denominator)
    bool coarse;      // phase 1 point
    bool refine;      // phase 2 point
    bool fine;        // phase 3 point
    bool exact;       // byte-identical to base, proven by tests/vk
    bool available;   // pipeline compiled + wired
};

const std::vector<AtCandidate>& at_dense_candidates();
const std::vector<AtCandidate>& at_moe_candidates();

// Device facts the validity filter needs (from VkPhysicalDeviceLimits + the
// cooperative-matrix properties + the AMD shader-core properties when present).
struct AtLimits {
    uint32_t max_shared = 32768;
    uint32_t max_invocations = 1024;
    uint32_t cu_count = 0; // 0 = unknown (AMD property absent)
    bool coopmat = false;
    uint32_t cm_m = 0, cm_n = 0, cm_k = 0;
};

enum class AtValid {
    Ok,
    Unavailable, // no compiled/wired variant
    NotExact,    // not proven byte-identical to base
    NoLds,       // (BM+BN)*BK*2 exceeds maxComputeSharedMemorySize
    NoInv,       // local_size exceeds maxComputeWorkGroupInvocations
    FewWorkgroups,
    NoCoopmat,
};
const char* at_valid_reason(AtValid v);

AtValid at_candidate_valid(const AtCandidate& c, const AtLimits& lim, int M, int N, int K);

struct AtShape {
    int M, N, K;
};

// One timing sample for one candidate on one shape, in milliseconds. Returning
// a value < 0 signals a failed dispatch (device loss, OOM, ...).
using AtMeasure = std::function<double(const AtCandidate&, const AtShape&)>;

struct AtPoint {
    int cand = -1;
    int shape = -1;
    double ms = -1.0;
    AtValid valid = AtValid::Ok;
};

struct AtResult {
    bool ok = false;
    std::string error;
    int winner = -1; // index into the candidate vector, -1 = none
    double winner_ms = 0;
    int base_index = -1;
    double base_ms = 0;
    double heuristic_ms = 0; // aggregate time of today's per-shape auto rule
    bool have_heuristic = false;
    bool keep_base = false; // winner is not >= 2% faster than the baseline
    std::vector<AtPoint> points;
};

// Hierarchical sweep:
//   phase 1: all valid `coarse` candidates (median of 3 runs per shape),
//   flat landscape (spread < 2%) -> keep the coarse winner, stop,
//   phase 2: valid `refine` candidates; phase 3 (`fine`) only if phase 2 beat
//            phase 1 by >= 2%.
// `heuristic(shape_index)` returns the candidate index today's auto rule picks
// for that shape (aggregated into the >= 2% baseline).
AtResult at_sweep(AtFamily fam, const AtLimits& lim, const std::vector<AtShape>& shapes,
                  const AtMeasure& measure, const std::function<int(int)>& heuristic);

// ---- cache (device-<hash>.json), still no Vulkan -------------------------
struct AtCache {
    std::string device, driver, engine;
    std::string dense; // spv name, or "heuristic" when the legacy rule is kept
    std::string moe;
    int dense_bm = 0, dense_bn = 0;
    double winner_ms = 0, base_ms = 0;
};

// Autotune policy. Default OFF (owner decision 2026-12-09): the sweep times
// kernels in isolation and its selection has not been proven end-to-end on the
// real graph. Only "1" and "force" opt in; unset/""/"0"/anything else keeps
// today's dense tiles.
bool at_env_opt_in(const char* env);
bool at_env_force(const char* env);

std::string at_device_hash(const std::string& device, const std::string& driver,
                           const std::string& engine);
std::string at_cache_path(const std::string& device, const std::string& driver,
                          const std::string& engine);
bool at_cache_read(const std::string& path, AtCache& out);  // false if missing/corrupt
bool at_cache_write(const std::string& path, const AtCache& in); // atomic replace

// Body of the single `[hw] autotune: ...` log line (no prefix/newline).
std::string at_log_body(const AtCache& c, bool from_cache);

} // namespace aul
