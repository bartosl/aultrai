#include "model/hy_v3_chat.h"
#include "model/ds41_chat.h"
#include <string>
#include <vector>

namespace aul {

namespace {

// UTF-8 for U+FF5C (fullwidth vertical line) and U+2581 (lower one eighth
// block): the two characters every Hunyuan special token is built from.
#define HY_BAR "\xEF\xBD\x9C"
#define HY_SP  "\xE2\x96\x81"

const char kHyBos[]          = "<" HY_BAR "hy_begin" HY_SP "of" HY_SP "sentence" HY_BAR ">";
const char kHyEos[]          = "<eos:6124c78e>";
const char kHyUser[]         = "<" HY_BAR "hy_User" HY_BAR ">";
const char kHyAsst[]         = "<" HY_BAR "hy_Assistant" HY_BAR ">";
// HYTK is empty in this model, so the template uses the plain tags (not the
// vocab's single-token " thinking"/"</think>" entries).
const char kHyThinkBegin[]   = "<think>";
const char kHyThinkEnd[]     = "</think>";
const char kHyReasoningMode[] = "<" HY_BAR "reasoning_mode" HY_BAR ">";

// jinja `visible_text(content)`: a string is used as-is; a list of parts keeps
// only the text/input_text entries (media parts render nothing in the template).
std::string hy3_visible_text(const ChatMsg& m) {
    if (m.parts.empty()) return m.content;
    std::string t;
    for (const ChatPart& p : m.parts) {
        if (p.type.empty() || p.type == "text" || p.type == "input_text") t += p.text;
    }
    return t;
}

} // namespace

std::string chat_prompt_hy_v3(const std::vector<ChatMsg>& msgs,
                              bool add_generation_prompt,
                              bool enable_thinking,
                              const std::string& system_block,
                              const std::vector<ChatTool>& tools,
                              const std::string& reasoning_effort) {
    (void)tools; // tool declarations/calls are the T11 follow-up
    // The jinja defaults any effort outside high|low|no_think to no_think; an
    // empty effort is the engine's "unset" and follows enable_thinking.
    std::string effort = reasoning_effort;
    if (effort.empty()) effort = enable_thinking ? "high" : "no_think";
    else if (effort != "high" && effort != "low" && effort != "no_think") effort = "no_think";

    // System messages are concatenated as plain text right after BOS (no role
    // token) and never emitted again in the turn loop. A caller-rendered
    // system_block replaces them.
    std::string sys = system_block;
    if (sys.empty()) {
        for (const ChatMsg& m : msgs)
            if (m.role == "system" || m.role == "developer") sys += hy3_visible_text(m);
    }
    if (!effort.empty())
        sys += std::string(kHyReasoningMode) + "reasoning_effort:" + effort;

    std::string out = kHyBos;
    out += sys;
    for (size_t i = 0; i < msgs.size(); i++) {
        const ChatMsg& m = msgs[i];
        if (m.role == "system" || m.role == "developer") continue;
        if (m.role == "user") {
            out += kHyUser + hy3_visible_text(m);
        } else if (m.role == "assistant") {
            out += kHyAsst;
            // interleaved_thinking=false without tools: the history always
            // renders think_begin + think_end and drops reasoning_content.
            out += kHyThinkBegin;
            out += kHyThinkEnd;
            out += hy3_visible_text(m);
            if (i + 1 != msgs.size()) out += kHyEos;
        }
        // role "tool" belongs to the tools rendering (T11) and is dropped here.
    }
    const bool last_is_assistant = !msgs.empty() && msgs.back().role == "assistant";
    if (add_generation_prompt && !last_is_assistant) {
        out += kHyAsst;
        if (effort == "low" || effort == "high") {
            out += kHyThinkBegin;
        } else if (effort == "no_think") {
            out += kHyThinkBegin;
            out += kHyThinkEnd;
        }
    }
    return out;
}

} // namespace aul
