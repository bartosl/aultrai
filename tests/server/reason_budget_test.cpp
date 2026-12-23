// Unit tests for the reasoning-budget decision (pure: no engine, no GPU).
// Included by server_chat_test.cpp --unit-only.
#include "server/reason_budget.h"

#include <cstdio>
#include <string>

using namespace aul;

void run_reason_budget_tests(int& g_pass, int& g_fail) {
    auto check = [&](bool ok, const std::string& name) {
        if (ok) {
            g_pass++;
            printf("[ OK ] %s\n", name.c_str());
            return;
        }
        g_fail++;
        printf("[FAIL] %s\n", name.c_str());
    };

    // ---- starts inside: counts tokens, forces exactly at the budget ---------
    {
        ReasonBudget rb(true, true, 3);
        check(!rb.on_token("a") && !rb.on_token("b"), "reason: no force before budget");
        check(rb.used() == 2 && rb.inside(), "reason: inside after 2/3 tokens");
        check(rb.on_token("c"), "reason: force at budget");
        check(!rb.on_token("d") && !rb.on_token(think_close_tag()), "reason: force exactly once");
        check(!rb.inside() && rb.forced(), "reason: latched closed after force");
    }

    // ---- the model closes the block itself: disarm, no force ----------------
    {
        ReasonBudget rb(true, true, 2);
        check(!rb.on_token("x"), "reason: first token counted");
        check(!rb.on_token(think_close_tag()), "reason: closing think disarms");
        check(!rb.on_token("y") && !rb.on_token("z"), "reason: no force after close");
        check(!rb.forced() && !rb.inside(), "reason: closed without forcing");
    }

    // ---- a close split across tokens is still detected ---------------------
    {
        ReasonBudget rb(true, true, 2);
        rb.on_token("\x3C/thi");
        check(!rb.on_token("nk\x3E") && !rb.forced(), "reason: split close detected");
        check(!rb.on_token("a") && !rb.forced(), "reason: stays disarmed after split close");
    }

    // ---- tools off: never fires, even inside think past the budget ---------
    {
        ReasonBudget rb(false, true, 1);
        check(!rb.on_token("a") && !rb.on_token("b"), "reason: no force when tools off");
        check(!rb.forced(), "reason: tools off never latches");
    }

    // ---- prompt does not open think (thinking off): never fires ------------
    {
        ReasonBudget rb(true, false, 1);
        check(!rb.on_token("a") && !rb.on_token("b"), "reason: no force when prompt not inside think");
        check(!rb.forced(), "reason: starts outside never latches");
    }

    // ---- budget formula: max(512, min(8192, max_tokens / 2)) --------------
    check(reason_budget_tokens(64) == 512, "reason budget: small max_tokens floors at 512");
    check(reason_budget_tokens(1024) == 512, "reason budget: max_tokens/2 below floor");
    check(reason_budget_tokens(2048) == 1024, "reason budget: max_tokens/2 in range");
    check(reason_budget_tokens(16384) == 8192, "reason budget: caps at 8192");
    check(reason_budget_tokens(50000) == 8192, "reason budget: large max_tokens capped");

    // ---- prompt think-state detection --------------------------------------
    // Tags are built from pieces: a literal tag in the source may be treated as
    // markup by tooling.
    const std::string kOpen = "<" "think" ">";
    const std::string kClose = think_close_tag();
    const std::string kAsst = "<|im_start|>assistant\n";
    check(starts_inside_think(kAsst + kOpen + "\n"),
          "reason: generation prompt opening think starts inside");
    check(!starts_inside_think(kAsst + kOpen + "\n\n" + kClose + "\n\n"),
          "reason: closed think block starts outside");
    check(!starts_inside_think("plain prompt"), "reason: prompt without think starts outside");
    check(starts_inside_think("a " + kClose + " b " + kOpen + " c"),
          "reason: reopened think after a close starts inside");
}
