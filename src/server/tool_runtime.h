#pragma once
#include "server/json.h"
#include "server/tools.h"
#include <cstddef>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace aul {

// ---- Schema registry shared by ALL model families ----

struct ToolParamSchema {
    bool allow_string = false;
    bool allow_integer = false;
    bool allow_number = false;
    bool allow_boolean = false;
    bool allow_array = false;
    bool allow_object = false;
    bool allow_null = false;
    bool any_type = true;
};

struct ToolSchemaEntry {
    std::string client_name;
    std::vector<std::pair<std::string, ToolParamSchema>> properties;
    std::vector<std::string> required;
    bool has_schema = false;
};

struct ToolRegistry {
    std::vector<ToolSchemaEntry> tools;
    bool strict_mode = false; // AULTRAI_STRICT_TOOLS=1 or AULTRAI_MUSE_STRICT_TOOLS=1
    bool debug_log = false;   // AULTRAI_LOG_TOOLS=1

    static ToolRegistry build(const std::vector<ToolSpec>* specs);

    // Resolve a model-emitted wire name (e.g. "execute", "execute.execute",
    // "functions.execute", "default.execute", "call:execute", "ns.execute")
    // to the exact client-declared tool schema. Returns nullptr if unknown.
    const ToolSchemaEntry* resolve(const std::string& wire_name) const;

    const ToolParamSchema* find_param(const ToolSchemaEntry* ts, const std::string& key) const;

    // Coerce raw text value (from XML/ATEM/DSML/param tags) into valid JSON text
    // respecting `schema`. Explicitly declared string-only params stay verbatim strings.
    bool coerce_raw_param(const std::string& raw, const ToolParamSchema* schema,
                          std::string& json_out) const;

    // Normalize and validate a parsed ToolCallOut produced by ANY family parser
    // (Qwen XML/JSON, MiniCPM5, Muse ATEM, DS41 DSML, LFM2, Inkling, Gemma4, R1).
    bool normalize_call(ToolCallOut& tc, const std::string& fallback_name = std::string(),
                        std::string* reject_reason = nullptr) const;
};

using MuseAtemParamSchema = ToolParamSchema;
using MuseAtemToolSchema = ToolSchemaEntry;
using MuseAtemRegistry = ToolRegistry;

// ---- Markdown code-fence tracker ----

struct MarkdownFenceTracker {
    bool in_fence = false;
    char fence_ch = 0;
    size_t fence_len = 0;
    bool at_line_start = true;
    std::string line_prefix;

    void advance(const std::string& text, size_t start, size_t len);
    void reset();
};

using MuseFenceTracker = MarkdownFenceTracker;

// ---- Unified streaming <think>...</think> splitter ----
class ThinkStreamSplitter {
public:
    enum class State { DETECT, IN_THINK, ANSWER };

    ThinkStreamSplitter(bool enabled, bool starts_inside)
        : enabled_(enabled),
          state_(!enabled ? State::ANSWER : (starts_inside ? State::IN_THINK : State::DETECT)) {}

    void feed(const std::string& chunk,
              const std::function<void(const std::string&)>& on_reason,
              const std::function<void(const std::string&)>& on_answer);

    void finish(const std::function<void(const std::string&)>& on_reason,
                const std::function<void(const std::string&)>& on_answer);

    bool in_think() const { return state_ == State::IN_THINK; }
    bool in_answer() const { return state_ == State::ANSWER; }

private:
    bool enabled_ = false;
    State state_ = State::ANSWER;
    std::string carry_;
    bool eat_leading_nl_after_close_ = false;
};

// ---- Muse Glimmer Onyx / ATEM parser (meta-models/muse-inference parity) ----

struct MuseHeaderInfo {
    std::string recipient;
    std::string constrain;
    bool valid = false;
};

MuseHeaderInfo parse_muse_header(const std::string& hdr);
std::string strip_muse_stray_specials(const std::string& s);

bool parse_muse_atem_calls_schema(const std::string& s, const std::string& fallback_name,
                                  const ToolRegistry& reg, std::vector<ToolCallOut>& out,
                                  std::string* reject_reason = nullptr);

size_t find_muse_atem_open_unmasked(const std::string& s, const MarkdownFenceTracker& initial_fence,
                                    bool& is_wrapper);

size_t held_muse_atem_tag(const std::string& s, size_t n);

// ---- Gemma 4 native tool call parser & history renderer ----
bool parse_gemma4_tool_call(const std::string& body, const ToolRegistry& reg,
                            ToolCallOut& out, std::string* reject_reason = nullptr);
std::string render_assistant_tool_calls_gemma4(const JV& tcs);

// ---- Fence-aware generic tag finders for Qwen / MiniCPM5 / DS41 / LFM2 ----
size_t find_unmasked_literal(const std::string& s, const char* needle,
                             const MarkdownFenceTracker& initial_fence);
size_t find_unmasked_fn_open(const std::string& s, const MarkdownFenceTracker& initial_fence);

} // namespace aul
