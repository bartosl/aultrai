// PERF-AUTOTUNE CPU unit test: env policy (default off), candidate validity,
// hierarchical selection (coarse -> refine -> optional third pass, flat
// landscape, >= 2% rule) and the cache format. No Vulkan: at_sweep takes
// measured times from a fake callback.
#include "model/autotune.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace aul;

static int g_fail = 0;
#define CHECK(cond, what)                                                        \
    do {                                                                         \
        if (!(cond)) {                                                           \
            printf("FAIL: %s\n", what);                                          \
            g_fail++;                                                            \
        }                                                                        \
    } while (0)

static AtLimits lim() {
    AtLimits l;
    l.max_shared = 32768;
    l.max_invocations = 1024;
    l.cu_count = 12;
    l.coopmat = true;
    l.cm_m = l.cm_n = l.cm_k = 16;
    return l;
}

static const std::vector<AtShape> shapes() { return {{512, 2048, 4096}, {512, 4096, 2048}}; }

// Fake timing: per-candidate multiplier applied to a 1 ms base per shape.
static AtMeasure fake_measure(const std::vector<double>& mult, int* calls) {
    const auto& c = at_dense_candidates();
    return [&c, mult, calls](const AtCandidate& cand, const AtShape&) {
        for (size_t i = 0; i < c.size(); i++)
            if (&cand == &c[i]) {
                (*calls)++;
                return mult[i];
            }
        return -1.0;
    };
}

static void test_validity() {
    const auto& c = at_dense_candidates();
    AtLimits l = lim();
    CHECK(at_candidate_valid(c[0], l, 512, 2048, 4096) == AtValid::Ok, "base valid");
    l.coopmat = false;
    CHECK(at_candidate_valid(c[0], l, 512, 2048, 4096) == AtValid::NoCoopmat, "no coopmat");
    l = lim();
    l.max_shared = 4096;
    CHECK(at_candidate_valid(c[0], l, 512, 2048, 4096) == AtValid::NoLds, "lds bound");
    l = lim();
    l.cu_count = 5000; // absurd CU count -> too few workgroups
    CHECK(at_candidate_valid(c[0], l, 512, 2048, 4096) == AtValid::FewWorkgroups,
          "workgroup bound");
    AtCandidate ne = c[0];
    ne.exact = false;
    CHECK(at_candidate_valid(ne, lim(), 512, 2048, 4096) == AtValid::NotExact, "non-exact");
    AtCandidate un = c[0];
    un.available = false;
    CHECK(at_candidate_valid(un, lim(), 512, 2048, 4096) == AtValid::Unavailable,
          "unavailable");
}

static void test_select() {
    // Dense table: 0 = base (fused BN64, coarse), 1 = fused BN128 (coarse).
    int calls = 0;
    // (A) BN128 20% faster than base -> not flat -> replace.
    {
        std::vector<double> m = {1.0, 0.8};
        AtResult r = at_sweep(AtFamily::Dense, lim(), shapes(), fake_measure(m, &calls),
                              [](int) { return 0; });
        CHECK(r.ok, "A ok");
        CHECK(r.winner == 1, "A winner bn128");
        CHECK(!r.keep_base, "A replaces");
    }
    // (B) equal -> flat -> keep the coarse winner (base), no extra passes.
    {
        calls = 0;
        std::vector<double> m = {1.0, 1.0};
        AtResult r = at_sweep(AtFamily::Dense, lim(), shapes(), fake_measure(m, &calls),
                              [](int) { return 0; });
        CHECK(r.ok, "B ok");
        CHECK(r.winner == 0, "B coarse winner base");
        CHECK(r.keep_base, "B keeps base (flat)");
        // 2 coarse candidates x 2 shapes x 3 runs = 12.
        CHECK(calls == 12, "B no extra passes");
    }
    // (C) BN128 only ~1% faster -> flat -> keep base profile.
    {
        std::vector<double> m = {1.0, 0.99};
        AtResult r = at_sweep(AtFamily::Dense, lim(), shapes(), fake_measure(m, &calls),
                              [](int) { return 0; });
        CHECK(r.ok, "C ok");
        CHECK(r.keep_base, "C keeps base (below 2%)");
    }
    // (D) BN128 5% faster -> replace.
    {
        std::vector<double> m = {1.0, 0.95};
        AtResult r = at_sweep(AtFamily::Dense, lim(), shapes(), fake_measure(m, &calls),
                              [](int) { return 0; });
        CHECK(r.ok, "D ok");
        CHECK(r.winner == 1, "D winner bn128");
        CHECK(!r.keep_base, "D replaces");
    }
}

static void test_cache() {
    AtCache c;
    c.device = "AMD Radeon 780M";
    c.driver = "1.2.3.4";
    c.engine = "1234";
    c.dense = "gemm_f16_cm_bn128";
    c.dense_bm = 64;
    c.dense_bn = 128;
    c.moe = "mg16";
    c.winner_ms = 2.4;
    c.base_ms = 3.0;
    std::string path = "at_test_cache_1234.json";
    CHECK(at_cache_write(path, c), "cache write");
    AtCache got;
    CHECK(at_cache_read(path, got), "cache read");
    CHECK(got.device == c.device && got.dense == c.dense && got.dense_bn == 128 &&
              got.moe == "mg16",
          "cache fields");
    CHECK(at_cache_path("d", "v", "e") == at_cache_path("d", "v", "e"), "cache path stable");
    FILE* f = fopen(path.c_str(), "wb");
    if (f) { fputs("{corrupt", f); fclose(f); }
    AtCache bad;
    CHECK(!at_cache_read(path, bad), "corrupt cache rejected");
    remove(path.c_str());
}

static void test_env_policy() {
    // Default OFF (owner decision): only "1" and "force" opt in.
    CHECK(!at_env_opt_in(nullptr), "unset -> off");
    CHECK(!at_env_opt_in(""), "empty -> off");
    CHECK(!at_env_opt_in("0"), "=0 -> off");
    CHECK(!at_env_opt_in("2"), "unknown -> off");
    CHECK(at_env_opt_in("1"), "=1 -> on");
    CHECK(at_env_opt_in("force"), "force -> on");
    CHECK(at_env_force("force"), "force recognized");
    CHECK(!at_env_force("1"), "=1 is not force");
    CHECK(!at_env_force(nullptr), "unset is not force");
}

int main() {
    test_validity();
    test_select();
    test_cache();
    test_env_policy();
    printf("autotune unit: %s (%d failures)\n", g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}
