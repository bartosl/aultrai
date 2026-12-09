// PERF-AUTOTUNE: pure candidate table, validity filter, hierarchical sweep,
// cache. No Vulkan includes - the engine's device I/O lives in autotune_gpu.cpp.
#include "model/autotune.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>

namespace aul {
namespace {

// Dense prefill GEMM family: the fused Q8_0 -> f16 cooperative-matrix GEMM
// (gemm_f16_cm_q8w*), which is what the fmt-0 dense tensors use on MiniCPM5.
// Both listed variants do the same per-output f16 expansion/accumulation; only
// the output-row tile width changes, and the vk suite proves byte equality on
// the production shapes. BM128/BN256/BK64 fused variants do not exist in the
// tree, so they are not listed (the report records them as unavailable rather
// than inventing kernels).
const std::vector<AtCandidate> kDense = {
    {"BM64/BN64/BK32", "gemm_f16_cm_q8w", AtFamily::Dense, 64, 64, 32, 256, true, true,
     false, false, true, true},
    {"BM64/BN128/BK32", "gemm_f16_cm_q8w_bn128", AtFamily::Dense, 64, 128, 32, 256, false,
     true, false, false, true, true},
    // PREFILL-INT8-1 Step 2: 512 invocations = 8 subgroups of 16 tokens. Exact
    // vs BM64 (tests/vk prefill_q8w_bm128_exact); validity filter checks LDS
    // and the 512-invocation workgroup.
    {"BM128/BN128/BK32", "gemm_f16_cm_q8w_bm128", AtFamily::Dense, 128, 128, 32, 512,
     false, true, false, false, true, true},
};

// MoE expert GEMM family. Production routes the order-preserving grouped form
// (mg16) for the MiniCPM5 formats; the dp4a `_m8*` arms are NOT byte-identical
// for gate/up and the 8-entry `mg` variant is exact but not wired into the
// grouped dispatch in this pass, so neither is selectable.
const std::vector<AtCandidate> kMoe = {
    {"mg16", "moe_gemm_q4k_mg16", AtFamily::Moe, 64, 16, 0, 256, true, true, false, false,
     true, true},
    {"mg(8)", "moe_gemm_q4k_mg", AtFamily::Moe, 64, 16, 0, 256, false, false, false,
     false, true, false},
    {"m8", "moe_gemm_q4k_m8", AtFamily::Moe, 64, 16, 0, 256, false, false, false, false,
     false, false},
};

double median3(double a, double b, double c) {
    if (a > b) std::swap(a, b);
    if (b > c) std::swap(b, c);
    if (a > b) std::swap(a, b);
    return b;
}

uint64_t fnv1a(const std::string& s) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ull;
    }
    return h;
}

std::string esc(const std::string& s) {
    std::string o;
    for (char c : s) {
        if (c == '"' || c == '\\') o += '\\';
        o += c;
    }
    return o;
}

bool find_str(const std::string& s, const char* key, std::string& out) {
    const std::string pat = std::string("\"") + key + "\":\"";
    size_t p = s.find(pat);
    if (p == std::string::npos) return false;
    p += pat.size();
    size_t e = s.find('"', p);
    if (e == std::string::npos) return false;
    out = s.substr(p, e - p);
    return true;
}

bool find_int(const std::string& s, const char* key, int& out) {
    const std::string pat = std::string("\"") + key + "\":";
    size_t p = s.find(pat);
    if (p == std::string::npos) return false;
    out = (int)strtol(s.c_str() + p + pat.size(), nullptr, 10);
    return true;
}

bool find_dbl(const std::string& s, const char* key, double& out) {
    const std::string pat = std::string("\"") + key + "\":";
    size_t p = s.find(pat);
    if (p == std::string::npos) return false;
    out = strtod(s.c_str() + p + pat.size(), nullptr);
    return true;
}

std::string cache_dir() {
#ifdef _WIN32
    const char* h = getenv("USERPROFILE");
#else
    const char* h = getenv("HOME");
#endif
    std::string d = h && *h ? h : ".";
    d += "/.aultrai";
    return d;
}

} // namespace

const std::vector<AtCandidate>& at_dense_candidates() { return kDense; }
const std::vector<AtCandidate>& at_moe_candidates() { return kMoe; }

const char* at_valid_reason(AtValid v) {
    switch (v) {
        case AtValid::Ok: return "ok";
        case AtValid::Unavailable: return "unavailable";
        case AtValid::NotExact: return "not exact";
        case AtValid::NoLds: return "LDS too small";
        case AtValid::NoInv: return "workgroup invocations";
        case AtValid::FewWorkgroups: return "too few workgroups";
        case AtValid::NoCoopmat: return "no cooperative matrix";
    }
    return "?";
}

AtValid at_candidate_valid(const AtCandidate& c, const AtLimits& lim, int M, int N, int K) {
    if (!c.available) return AtValid::Unavailable;
    if (!c.exact) return AtValid::NotExact;
    if (!lim.coopmat) return AtValid::NoCoopmat;
    if (c.local > lim.max_invocations) return AtValid::NoInv;
    // f16 A + B tile, padded like the kernels' KP stride is irrelevant: the raw
    // (BM+BN)*BK*2 bound is what must fit maxComputeSharedMemorySize.
    const uint64_t lds = ((uint64_t)c.BM + c.BN) * c.BK * 2ull;
    if (lds > lim.max_shared) return AtValid::NoLds;
    // Enough workgroups to fill the device. With the AMD shader-core property
    // available use CUs x 4 waves; otherwise the conservative floor of 12.
    const uint64_t need = lim.cu_count ? (uint64_t)lim.cu_count * 4ull : 12ull;
    const uint64_t have = (uint64_t)((M + c.BM - 1) / c.BM) *
                          (uint64_t)((N + c.BN - 1) / c.BN);
    if (have < need) return AtValid::FewWorkgroups;
    (void)K;
    return AtValid::Ok;
}

AtResult at_sweep(AtFamily fam, const AtLimits& lim, const std::vector<AtShape>& shapes,
                  const AtMeasure& measure, const std::function<int(int)>& heuristic) {
    const std::vector<AtCandidate>& cands =
        fam == AtFamily::Dense ? at_dense_candidates() : at_moe_candidates();
    AtResult r;
    const int nc = (int)cands.size();
    const int ns = (int)shapes.size();
    if (nc == 0 || ns == 0) {
        r.error = "no candidates or shapes";
        return r;
    }
    std::vector<std::vector<double>> t((size_t)nc, std::vector<double>((size_t)ns, -1.0));
    std::vector<std::vector<AtValid>> v((size_t)nc,
                                        std::vector<AtValid>((size_t)ns, AtValid::Ok));
    for (int ci = 0; ci < nc; ci++)
        for (int j = 0; j < ns; j++)
            v[(size_t)ci][(size_t)j] = at_candidate_valid(cands[(size_t)ci], lim,
                                                          shapes[(size_t)j].M,
                                                          shapes[(size_t)j].N,
                                                          shapes[(size_t)j].K);

    auto all_valid = [&](int ci) {
        for (int j = 0; j < ns; j++)
            if (at_candidate_valid(cands[(size_t)ci], lim, shapes[(size_t)j].M,
                                   shapes[(size_t)j].N, shapes[(size_t)j].K) != AtValid::Ok)
                return false;
        return true;
    };
    // Measure one candidate on every shape (median of 3 runs per shape).
    auto measure_cand = [&](int ci) {
        for (int j = 0; j < ns; j++) {
            const AtShape& s = shapes[(size_t)j];
            AtValid va = at_candidate_valid(cands[(size_t)ci], lim, s.M, s.N, s.K);
            v[(size_t)ci][(size_t)j] = va;
            if (va != AtValid::Ok) continue;
            double run[3];
            bool ok = true;
            for (int k = 0; k < 3 && ok; k++) {
                try {
                    run[k] = measure(cands[(size_t)ci], s);
                } catch (...) {
                    run[k] = -1.0;
                }
                if (run[k] < 0) ok = false;
            }
            if (!ok) {
                v[(size_t)ci][(size_t)j] = AtValid::Unavailable;
                t[(size_t)ci][(size_t)j] = -1.0;
                continue;
            }
            t[(size_t)ci][(size_t)j] = median3(run[0], run[1], run[2]);
        }
    };
    auto aggregate = [&](int ci) {
        double sum = 0;
        for (int j = 0; j < ns; j++) {
            if (v[(size_t)ci][(size_t)j] != AtValid::Ok || t[(size_t)ci][(size_t)j] < 0)
                return -1.0;
            sum += t[(size_t)ci][(size_t)j];
        }
        return sum;
    };

    // Phase 1: coarse.
    std::vector<int> measured;
    double best_coarse = -1;
    int coarse_winner = -1;
    double coarse_min = -1, coarse_max = 0;
    for (int ci = 0; ci < nc; ci++) {
        if (!cands[(size_t)ci].coarse || !all_valid(ci)) continue;
        measure_cand(ci);
        measured.push_back(ci);
        double a = aggregate(ci);
        if (a < 0) continue;
        if (coarse_winner < 0 || a < best_coarse) { best_coarse = a; coarse_winner = ci; }
        if (coarse_min < 0 || a < coarse_min) coarse_min = a;
        if (a > coarse_max) coarse_max = a;
    }
    if (coarse_winner < 0) {
        r.error = "no coarse candidate passed the validity filter";
        return r;
    }

    // Flat landscape: everything within 2% -> keep the coarse winner, stop.
    const bool flat = coarse_min > 0 && (coarse_max - coarse_min) / coarse_min < 0.02;
    int winner = coarse_winner;
    double winner_agg = best_coarse;
    if (!flat) {
        double best_refine = -1;
        int refine_winner = -1;
        for (int ci = 0; ci < nc; ci++) {
            if (!cands[(size_t)ci].refine || !all_valid(ci)) continue;
            measure_cand(ci);
            measured.push_back(ci);
            double a = aggregate(ci);
            if (a < 0) continue;
            if (refine_winner < 0 || a < best_refine) { best_refine = a; refine_winner = ci; }
        }
        if (refine_winner >= 0 && best_refine < winner_agg) {
            // Phase 3 only when phase 2 gave a real (>= 2%) gain.
            if (best_refine < best_coarse * 0.98) {
                for (int ci = 0; ci < nc; ci++) {
                    if (!cands[(size_t)ci].fine || !all_valid(ci)) continue;
                    measure_cand(ci);
                    measured.push_back(ci);
                    double a = aggregate(ci);
                    if (a >= 0 && a < best_refine) { best_refine = a; refine_winner = ci; }
                }
            }
            winner = refine_winner;
            winner_agg = best_refine;
        }
    }

    // Base + baseline (today's per-shape auto rule) aggregates.
    for (int ci = 0; ci < nc; ci++)
        if (cands[(size_t)ci].base) { r.base_index = ci; break; }
    if (r.base_index >= 0 && std::find(measured.begin(), measured.end(), r.base_index) ==
                                 measured.end())
        measure_cand(r.base_index);
    r.base_ms = r.base_index >= 0 ? aggregate(r.base_index) : -1.0;
    if (r.base_ms < 0) r.base_ms = winner_agg; // base failed somehow: bracket it

    if (heuristic) {
        double hsum = 0;
        bool hok = true;
        for (int j = 0; j < ns && hok; j++) {
            int hi = heuristic(j);
            if (hi < 0 || hi >= nc) { hok = false; break; }
            const AtCandidate& hc = cands[(size_t)hi];
            const AtShape& s = shapes[(size_t)j];
            if (at_candidate_valid(hc, lim, s.M, s.N, s.K) != AtValid::Ok) { hok = false; break; }
            if (t[(size_t)hi][(size_t)j] < 0) {
                if (std::find(measured.begin(), measured.end(), hi) == measured.end())
                    measure_cand(hi);
            }
            if (t[(size_t)hi][(size_t)j] < 0) { hok = false; break; }
            hsum += t[(size_t)hi][(size_t)j];
        }
        if (hok) { r.have_heuristic = true; r.heuristic_ms = hsum; }
    }

    const double baseline = r.have_heuristic ? r.heuristic_ms : r.base_ms;
    r.winner = winner;
    r.winner_ms = winner_agg;
    r.keep_base = !(baseline > 0 && winner_agg < baseline * 0.98);
    r.ok = true;

    // Emit every (candidate, shape) point for the report.
    for (int ci = 0; ci < nc; ci++)
        for (int j = 0; j < ns; j++) {
            AtPoint p;
            p.cand = ci;
            p.shape = j;
            p.ms = t[(size_t)ci][(size_t)j];
            p.valid = v[(size_t)ci][(size_t)j];
            r.points.push_back(p);
        }
    return r;
}

bool at_env_opt_in(const char* env) {
    if (!env) return false;
    if (env[0] == '1' && env[1] == 0) return true;
    return strcmp(env, "force") == 0;
}

bool at_env_force(const char* env) { return env && strcmp(env, "force") == 0; }

std::string at_device_hash(const std::string& device, const std::string& driver,
                           const std::string& engine) {
    char buf[32];
    snprintf(buf, sizeof(buf), "%016llx", (unsigned long long)fnv1a(device + "|" + driver + "|" + engine));
    return buf;
}

std::string at_cache_path(const std::string& device, const std::string& driver,
                          const std::string& engine) {
    return cache_dir() + "/device-" + at_device_hash(device, driver, engine) + ".json";
}

bool at_cache_read(const std::string& path, AtCache& out) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    std::string s;
    char buf[4096];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), f)) > 0) s.append(buf, n);
    fclose(f);
    AtCache c;
    if (!find_str(s, "device", c.device) || !find_str(s, "driver", c.driver) ||
        !find_str(s, "engine", c.engine) || !find_str(s, "dense", c.dense) ||
        !find_str(s, "moe", c.moe))
        return false;
    find_int(s, "dense_bm", c.dense_bm);
    find_int(s, "dense_bn", c.dense_bn);
    find_dbl(s, "winner_ms", c.winner_ms);
    find_dbl(s, "base_ms", c.base_ms);
    out = c;
    return true;
}

bool at_cache_write(const std::string& path, const AtCache& in) {
    std::error_code ec;
    std::filesystem::path p(path);
    std::filesystem::create_directories(p.parent_path(), ec);
    const std::string tmp = path + ".tmp";
    FILE* f = fopen(tmp.c_str(), "wb");
    if (!f) return false;
    char nums[160];
    snprintf(nums, sizeof(nums), "\"dense_bm\":%d,\"dense_bn\":%d,\"winner_ms\":%.6f,\"base_ms\":%.6f",
             in.dense_bm, in.dense_bn, in.winner_ms, in.base_ms);
    std::string js = "{\"device\":\"" + esc(in.device) + "\",\"driver\":\"" + esc(in.driver) +
                     "\",\"engine\":\"" + esc(in.engine) + "\",\"dense\":\"" + esc(in.dense) +
                     "\",\"moe\":\"" + esc(in.moe) + "\"," + nums + "}\n";
    bool ok = fwrite(js.data(), 1, js.size(), f) == js.size();
    ok = (fclose(f) == 0) && ok;
    if (!ok) { remove(tmp.c_str()); return false; }
    // Atomic replace: rename over the old file where the OS allows it, else
    // remove + rename (a reader that races the gap just re-runs the sweep).
    std::filesystem::rename(tmp, p, ec);
    if (ec) {
        std::filesystem::remove(p, ec);
        ec.clear();
        std::filesystem::rename(tmp, p, ec);
    }
    return !ec;
}

std::string at_log_body(const AtCache& c, bool from_cache) {
    const std::string moe = c.moe.empty() ? "none" : c.moe;
    const std::string suffix = from_cache ? " [cache]" : "";
    char buf[512];
    if (c.dense.empty() || c.dense == "heuristic") {
        snprintf(buf, sizeof(buf), "dense legacy-heuristic (kept today's profile); moe %s%s",
                 moe.c_str(), suffix.c_str());
    } else {
        const double sp = (c.winner_ms > 0 && c.base_ms > 0) ? c.base_ms / c.winner_ms : 0.0;
        snprintf(buf, sizeof(buf), "dense %s (%.2fx vs base); moe %s%s", c.dense.c_str(), sp,
                 moe.c_str(), suffix.c_str());
    }
    return buf;
}

} // namespace aul
