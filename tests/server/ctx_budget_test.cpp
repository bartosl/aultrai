// Unit tests for the explicit-ctx memory budget (MEM-DIET).
// No engine, no GPU: included by server_chat_test.cpp --unit-only.
#include "model/ctx_budget.h"
#include "model/dspark_graph.h"

#include <cstdio>
#include <cstdlib>
#include <string>

using namespace aul;

// Portable environment setter: _putenv_s on Windows, setenv/unsetenv elsewhere.
static void set_env(const char* k, const char* v) {
#ifdef _WIN32
    _putenv_s(k, v);
#else
    if (v && *v)
        setenv(k, v, 1);
    else
        unsetenv(k);
#endif
}

void run_ctx_budget_tests(int& g_pass, int& g_fail) {
    auto check = [&](bool ok, const std::string& name) {
        if (ok) {
            g_pass++;
            printf("[ OK ] %s\n", name.c_str());
            return;
        }
        g_fail++;
        printf("[FAIL] %s\n", name.c_str());
    };
    const uint64_t GB = 1000ull * 1000 * 1000;
    const uint64_t kv_per_tok = 28672; // MiniCPM5 f16 K+V bytes/token (28 KB)
    const uint64_t MB = 1024ull * 1024;

    // A fitting ctx: same shape as the 780M at ctx 131072 after the draft cache
    // is windowed (weights + KV + act + draft below the heap minus the margin).
    {
        CtxBudget b;
        b.weights = 8516 * MB;
        b.kv = kv_per_tok * 131072;
        b.act = 340 * MB;
        b.draft = 884 * MB;
        b.heap = 16226 * MB;
        b.margin = 512 * MB;
        check(b.fits(), "ctx budget: 128K fits with the windowed draft");
        check(b.needed() == b.weights + b.kv + b.act + b.draft, "ctx budget: needed is the sum");
        check(b.available() == b.heap - b.margin, "ctx budget: available = heap - margin");
        const CtxBudgetVerdict v = ctx_budget_check(b, 131072, kv_per_tok, 0);
        check(v.ok && v.suggest_ctx == 0, "ctx budget: fitting verdict is quiet");
    }

    // An impossible ctx (requested 262144) must be refused with the numbers and
    // a suggestion that itself fits.
    {
        CtxBudget b;
        b.weights = 8516 * MB;
        b.kv = kv_per_tok * 262144; // 7.5 GB
        b.act = 340 * MB;
        b.draft = 884 * MB;
        b.heap = 16226 * MB;
        b.margin = 512 * MB;
        check(!b.fits(), "ctx budget: 256K does not fit");
        const CtxBudgetVerdict v = ctx_budget_check(b, 262144, kv_per_tok, 149504);
        check(!v.ok, "ctx budget: 256K verdict ok=false");
        check(v.message.find("does not fit the Vulkan heap") != std::string::npos,
              "ctx budget: message names the reason");
        check(v.message.find("Use --ctx") != std::string::npos,
              "ctx budget: message suggests a smaller ctx");
        check(v.suggest_ctx > 0 && v.suggest_ctx <= 149504,
              "ctx budget: suggestion respects the per-buffer cap");
        // The suggested ctx must fit the same heap/margin when re-evaluated.
        CtxBudget s = b;
        s.kv = kv_per_tok * (uint64_t)v.suggest_ctx;
        check(s.fits(), "ctx budget: suggested ctx actually fits");
    }

    // A budget that could grow past the allocation cap is clamped to it.
    {
        CtxBudget b;
        b.weights = 2000 * MB;
        b.kv = kv_per_tok * 1200000; // 34 GB, far past the heap
        b.act = 100 * MB;
        b.draft = 0;
        b.heap = 16226 * MB;
        b.margin = 512 * MB;
        const CtxBudgetVerdict v = ctx_budget_check(b, 1200000, kv_per_tok, 149504);
        check(!v.ok && v.suggest_ctx == 149504, "ctx budget: suggestion clamps to max alloc");
    }

    // Unknown heap (0) disables the check rather than refusing everything.
    {
        CtxBudget b;
        b.weights = 8516 * MB;
        b.kv = kv_per_tok * 262144;
        b.act = 340 * MB;
        b.draft = 884 * MB;
        b.heap = 0;
        check(b.fits(), "ctx budget: unknown heap skips the check");
    }

    // Nothing fits at all: no bogus ctx suggestion.
    {
        CtxBudget b;
        b.weights = 20000 * MB;
        b.kv = kv_per_tok * 131072;
        b.act = 340 * MB;
        b.draft = 0;
        b.heap = 16226 * MB;
        b.margin = 512 * MB;
        const CtxBudgetVerdict v = ctx_budget_check(b, 131072, kv_per_tok, 0);
        check(!v.ok && v.suggest_ctx == 0, "ctx budget: no-fit suggests no ctx");
        check(v.message.find("No --ctx fits") != std::string::npos,
              "ctx budget: no-fit message is explicit");
    }

    // 1K rounding of the suggestion: never suggest more than actually fits.
    {
        CtxBudget b;
        b.weights = 13000 * MB;
        b.kv = kv_per_tok * 131072;
        b.act = 340 * MB;
        b.draft = 0;
        b.heap = 16226 * MB;
        b.margin = 512 * MB;
        // available - other = 16226-512-13000-340 = 2374 MB -> ~82K tokens
        const CtxBudgetVerdict v = ctx_budget_check(b, 131072, kv_per_tok, 0);
        check(!v.ok, "ctx budget: heavy weights still refuses 128K");
        check(v.suggest_ctx > 0 && v.suggest_ctx % 1024 == 0 && v.suggest_ctx < 131072,
              "ctx budget: suggestion rounds down to 1K and is smaller");
    }

    // Draft ctx window: default is bounded, never above the target ctx, and the
    // AULTRAI_DSPARK_CTX_WINDOW override wins.
    {
        const char* saved = std::getenv("AULTRAI_DSPARK_CTX_WINDOW");
        const std::string saved_s = saved ? saved : "";
        set_env("AULTRAI_DSPARK_CTX_WINDOW", ""); // remove
        check(dspark::ctx_window_for(131072) == 8192, "dspark window: default 8192");
        check(dspark::ctx_window_for(4096) == 4096, "dspark window: never above target ctx");
        set_env("AULTRAI_DSPARK_CTX_WINDOW", "2048");
        check(dspark::ctx_window_for(131072) == 2048, "dspark window: env override");
        set_env("AULTRAI_DSPARK_CTX_WINDOW", "1");
        check(dspark::ctx_window_for(131072) >= dspark::kBlockRows + 1,
              "dspark window: floor is one block");
        set_env("AULTRAI_DSPARK_CTX_WINDOW", saved_s.c_str()); // restore
    }
}
