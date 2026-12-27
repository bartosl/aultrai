// Reasoning budget + hesitation-loop breaker for thinking models:
// a thinking model can burn max_tokens or stall in a short-phrase loop
// ("Now. Write. Yes. Ok. Done. Output.") inside <think> and never emit
// </think> or a tool call. The tracker reads decoded generation text,
// tracks think boundaries, and reports exactly once when the budget is
// spent OR a hesitation loop is detected so the engine can force </think>.
// Pure: no engine, no GPU, unit-tested in tests/server/reason_budget_test.cpp.
#pragma once
#include <algorithm>
#include <cctype>
#include <deque>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace aul {

// The think-open / think-close markers. Escaped so the source never carries literal markup.
inline const char* think_open_tag() { return "\x3Cthink\x3E"; }
inline const char* think_close_tag() { return "\x3C/think\x3E"; }

// Default reasoning budget for a request that may spend `max_tokens`:
// max(512, min(8192, max_tokens / 2)).
inline int reason_budget_tokens(int max_tokens) {
    return std::max(512, std::min(8192, max_tokens / 2));
}

// True when the prompt text ends inside an open think block (a thinking model's
// generation prompt opens one). The last think-open wins over the last
// think-close: a closed block (thinking off) never starts inside. The open tag
// is matched without its optional leading space (templates emit both forms).
inline bool starts_inside_think(const std::string& prompt) {
    const size_t open = prompt.rfind(think_open_tag());
    if (open == std::string::npos) return false;
    const size_t close = prompt.rfind(think_close_tag());
    return close == std::string::npos || close < open;
}

// Counts generated tokens while inside the think block and detects hesitation
// loops ("Now. / Write. / Yes. / Ok. / Done. / Let me write."). Latches once
// so the caller forces the think-close token next and lets generation continue
// directly into tool calls or the final answer.
class ReasonBudget {
public:
    ReasonBudget(bool enabled, bool starts_inside, int budget, bool loop_guard = true)
        : enabled_(enabled),
          inside_(enabled && starts_inside),
          loop_guard_(loop_guard),
          budget_(std::max(1, budget)) {}

    // Feed the decoded text of one generated token. Returns true exactly once,
    // when either the budget is spent or a hesitation loop is detected while
    // still inside think.
    bool on_token(const std::string& text) {
        if (!enabled_ || forced_) return false;
        const std::string scan = carry_ + text;
        if (!inside_) {
            // Track dynamically opened <think> blocks as well (e.g. when the
            // prompt template did not pre-open <think>).
            const size_t op = scan.find(think_open_tag());
            if (op != std::string::npos) {
                const size_t cl = scan.find(think_close_tag(), op + 7);
                if (cl == std::string::npos) {
                    inside_ = true;
                    carry_ = scan.size() > 7 ? scan.substr(scan.size() - 7) : scan;
                } else {
                    carry_.clear();
                }
                return false;
            }
            carry_ = scan.size() > 7 ? scan.substr(scan.size() - 7) : scan;
            return false;
        }
        if (scan.find(think_close_tag()) != std::string::npos) {
            inside_ = false;
            carry_.clear();
            return false;
        }
        if (loop_guard_) {
            feed_loop_tracker(text);
            if (check_loop()) {
                forced_ = true;
                loop_detected_ = true;
                inside_ = false;
                return true;
            }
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
    bool loop_detected() const { return loop_detected_; }
    const char* stop_reason() const { return loop_detected_ ? loop_reason_ : "budget"; }
    int used() const { return used_; }
    int budget() const { return budget_; }

private:
    void feed_loop_tracker(const std::string& text) {
        for (unsigned char uc : text) {
            const char c = (char)uc;
            if (std::isalnum(uc) || c == '_') {
                if (word_buf_.size() < 48u) word_buf_.push_back((char)std::tolower(uc));
            } else {
                if (!word_buf_.empty()) {
                    words_.push_back(std::move(word_buf_));
                    word_buf_.clear();
                    if (words_.size() > 64u) words_.pop_front();
                }
            }
            if (c == '\n') {
                std::string norm;
                bool in_sp = true;
                for (unsigned char lc : cur_line_) {
                    if (std::isspace(lc)) {
                        if (!in_sp) {
                            norm.push_back(' ');
                            in_sp = true;
                        }
                    } else {
                        norm.push_back((char)std::tolower(lc));
                        in_sp = false;
                    }
                }
                while (!norm.empty() && norm.back() == ' ') norm.pop_back();
                if (!norm.empty()) {
                    lines_.push_back(std::move(norm));
                    if (lines_.size() > 16u) lines_.pop_front();
                }
                cur_line_.clear();
            } else if (cur_line_.size() < 256u) {
                cur_line_.push_back(c);
            }
        }
    }

    bool check_loop() {
        // Tier A & B: short-line hesitation stutter ("Now. / Write. / Yes. / Ok. / Let me write.")
        if (lines_.size() == 16u) {
            size_t total_len = 0;
            std::unordered_map<std::string, int> freq;
            freq.reserve(24u);
            int max_freq = 0;
            for (const std::string& ln : lines_) {
                total_len += ln.size();
                const int f = ++freq[ln];
                if (f > max_freq) max_freq = f;
            }
            const double avg_len = (double)total_len / 16.0;
            if (avg_len <= 32.0 && max_freq >= 5) {
                loop_reason_ = "line-stutter";
                return true;
            }
            if (avg_len <= 24.0 && freq.size() <= 8u) {
                loop_reason_ = "short-line-loop";
                return true;
            }
        }
        // Tier C: 64-word lexical collapse (catches no-newline prose loops)
        if (words_.size() == 64u) {
            std::unordered_set<std::string> uniq;
            uniq.reserve(64u);
            for (const std::string& w : words_) uniq.insert(w);
            if (uniq.size() <= 18u) {
                loop_reason_ = "word-collapse";
                return true;
            }
        }
        return false;
    }

    bool enabled_;
    bool inside_;
    bool loop_guard_ = true;
    bool forced_ = false;
    bool loop_detected_ = false;
    const char* loop_reason_ = "budget";
    int budget_;
    int used_ = 0;
    std::string carry_;
    std::string cur_line_;
    std::string word_buf_;
    std::deque<std::string> words_;
    std::deque<std::string> lines_;
};

} // namespace aul
