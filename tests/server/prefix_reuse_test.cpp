// MCP5-PX1: unit tests for the pure prefix LCP / floor logic and the single
// slot. No GPU, no engine. Included by server_chat_test.cpp (--unit-only).
#include "server/prefix_reuse.h"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace aul;

static std::vector<int32_t> seq(size_t n) {
    std::vector<int32_t> v;
    v.reserve(n);
    for (size_t i = 0; i < n; i++) v.push_back((int32_t)i);
    return v;
}

void run_prefix_reuse_tests(int& g_pass, int& g_fail) {
    auto check = [&](bool ok, const std::string& name) {
        if (ok) {
            g_pass++;
            printf("[ OK ] %s\n", name.c_str());
            return;
        }
        g_fail++;
        printf("[FAIL] %s\n", name.c_str());
    };

    // ---- LCP ---------------------------------------------------------------
    check(prefix_lcp({}, {}) == 0, "lcp: empty/empty");
    check(prefix_lcp({}, seq(4)) == 0, "lcp: empty vs 4");
    check(prefix_lcp(seq(5), seq(5)) == 5, "lcp: equal 5");
    check(prefix_lcp({9, 8, 7}, {1, 2, 3}) == 0, "lcp: no match");
    check(prefix_lcp(seq(10), {0, 1, 2, 3, 4, 5, 100, 200}) == 6, "lcp: partial 6");
    check(prefix_lcp({42}, {42}) == 1, "lcp: one-token overlap");
    check(prefix_lcp({42}, {42, 43}) == 1, "lcp: one-token overlap, prev longer");
    check(prefix_lcp({7, 8, 9}, {7, 8, 9, 10}) == 3, "lcp: prefix is fully shared");

    // ---- floor to the chunk grid ------------------------------------------
    check(prefix_floor(0, 512) == 0, "floor: 0");
    check(prefix_floor(511, 512) == 0, "floor: 511");
    check(prefix_floor(512, 512) == 512, "floor: 512");
    check(prefix_floor(513, 512) == 512, "floor: 513");
    check(prefix_floor(1023, 512) == 512, "floor: 1023");
    check(prefix_floor(1024, 512) == 1024, "floor: 1024");
    check(prefix_floor(700, 256) == 512, "floor: 700 chunk 256");
    check(prefix_floor(100, 0) == 0, "floor: chunk 0");

    // ---- resume length ----------------------------------------------------
    check(prefix_resume_len({}, seq(600), 600, 512) == 0, "resume: empty prompt");
    check(prefix_resume_len(seq(600), {}, 0, 512) == 0, "resume: empty previous");
    check(prefix_resume_len({42}, {42}, 1, 512) == 0, "resume: one-token overlap < chunk");
    check(prefix_resume_len(seq(4), {9, 9, 9, 9}, 4, 512) == 0, "resume: no match");
    // 300 shared of a 700-token prompt: below one chunk -> cold.
    {
        std::vector<int32_t> p = seq(300);
        p.push_back(-7);
        p.resize(700, -1);
        check(prefix_resume_len(p, seq(600), 600, 512) == 0, "resume: partial below chunk");
    }
    // 520 shared -> 512.
    {
        std::vector<int32_t> p = seq(520);
        p.push_back(-7);
        check(prefix_resume_len(p, seq(600), 600, 512) == 512, "resume: partial 520 -> 512");
    }
    // Identical 513-token prompt: leave one token so logits are fresh -> 512.
    check(prefix_resume_len(seq(513), seq(513), 513, 512) == 512,
          "resume: identical 513 -> 512");
    // Previous 512, new prompt extends it: exactly one full chunk reused.
    {
        std::vector<int32_t> p = seq(512);
        p.push_back(-7);
        check(prefix_resume_len(p, seq(512), 512, 512) == 512, "resume: multiple of 512");
    }
    // Previous 1024, new prompt extends it: 1024 reused.
    {
        std::vector<int32_t> p = seq(1024);
        p.push_back(-7);
        check(prefix_resume_len(p, seq(1024), 1024, 512) == 1024, "resume: 1024 reused");
    }
    // Identical 1024: the leave-one-token guard floors to 512.
    check(prefix_resume_len(seq(1024), seq(1024), 1024, 512) == 512,
          "resume: identical 1024 -> 512");
    // Cap at the previous prefill-written length, not at the shared ids.
    {
        std::vector<int32_t> p = seq(2000);
        p.push_back(-7);
        check(prefix_resume_len(p, seq(2000), 600, 512) == 512, "resume: cap at prefill length");
    }
    check(prefix_resume_len(seq(1024), seq(1024), 1024, 0) == 0, "resume: chunk 0");
    // 700 shared with chunk 256 -> 512.
    {
        std::vector<int32_t> p = seq(700);
        p.push_back(-7);
        check(prefix_resume_len(p, seq(700), 700, 256) == 512, "resume: chunk 256");
    }

    // ---- single slot ------------------------------------------------------
    PrefixCache c;
    check(c.prepare(seq(600), 512, "k").resume == 0, "cache: empty slot is cold");
    c.remember(seq(600), 600, 512, "k");
    {
        const PrefixMatch m = c.prepare(seq(600), 512, "k");
        check(m.matched == 600 && m.resume == 512, "cache: hit floors to 512");
    }
    {
        std::vector<int32_t> p = seq(600);
        p.push_back(-7);
        const PrefixMatch m = c.prepare(p, 512, "k");
        check(m.matched == 600 && m.resume == 512, "cache: extended prompt reuses 512");
    }
    check(c.prepare(seq(600), 512, "other-key").resume == 0 && c.empty(),
          "cache: model/ctx key change resets");
    c.remember(seq(600), 600, 512, "k");
    check(c.prepare(seq(600), 256, "k").resume == 0 && c.empty(), "cache: chunk change resets");
    c.remember(seq(600), 600, 512, "k");
    c.remember(seq(700), 700, 512, "k2");
    check(c.empty() == false && c.stored_len() == 700, "cache: new key replaces slot");
    c.clear();
    check(c.empty() && c.stored_len() == 0, "cache: clear");
}
