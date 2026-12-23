// Reasoning budget for thinking models with tools enabled: a model can reason
// until max_tokens and never reach the answer or a tool call. The tracker reads
// the decoded generation text, knows whether the prompt opened a think block,
// and reports exactly once when the budget is spent so the engine can force the
// model's own close token. Pure: no engine, no GPU, unit-tested in
// tests/server/reason_budget_test.cpp.
#pragma once
#include <algorithm>
#include <string>

namespace aul {

// The think-close marker. Escaped so the source never carries literal markup.
inline const char* think_close_tag() { return "\x3C/think\x3E"; }

// Default reasoning budget for a request that may spend `max_tokens`:
// max(512, min(8192, max_tokens / 2)). The old cap of 1024 forced the close
// tag mid-thought on reasoning-heavy models (Qwen4), so the rest of the
// reasoning leaked into the answer channel.
inline int reason_budget_tokens(int max_tokens) {
    return std::max(512, std::min(8192, max_tokens / 2));
}

// True when the prompt text ends inside an open think block (a thinking model's
// generation prompt opens one). The last think-open wins over the last
// think-close: a closed block (thinking off) never starts inside. The open tag
// is matched without its optional leading space (templates emit both forms).
inline bool starts_inside_think(const std::string& prompt) {
    const size_t open = prompt.rfind("\x3Cthink\x3E");
    if (open == std::string::npos) return false;
    const size_t close = prompt.rfind(think_close_tag());
    return close == std::string::npos || close < open;
}

// Counts generated tokens while inside the think block and latches once when the
// budget is exhausted. The close may be split across tokens, so a short carry is
// kept between calls.
class ReasonBudget {
public:
    ReasonBudget(bool enabled, bool starts_inside, int budget)
        : enabled_(enabled), inside_(enabled && starts_inside), budget_(std::max(1, budget)) {}

    // Feed the decoded text of one generated token. Returns true exactly once,
    // when the budget is spent while still inside think: the caller must force
    // the think-close token next. Never fires when disabled (no tools), after the
    // model closed the block itself, or a second time.
    bool on_token(const std::string& text) {
        if (!enabled_ || forced_ || !inside_) return false;
        const std::string scan = carry_ + text;
        if (scan.find(think_close_tag()) != std::string::npos) {
            inside_ = false;
            carry_.clear();
            return false;
        }
        if (++used_ >= budget_) {
            forced_ = true;
            inside_ = false;
            return true;
        }
        // Longest suffix that may still become a split close token.
        carry_ = scan.size() > 7 ? scan.substr(scan.size() - 7) : scan;
        return false;
    }

    bool inside() const { return inside_; }
    bool forced() const { return forced_; }
    int used() const { return used_; }
    int budget() const { return budget_; }

private:
    bool enabled_;
    bool inside_;
    bool forced_ = false;
    int budget_;
    int used_ = 0;
    std::string carry_;
};

} // namespace aul
