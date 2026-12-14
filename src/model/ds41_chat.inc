#include "model/ds41_chat.h"
#include "server/json.h"
#include "unicode_tables.h"
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace aul {

// Pure-ASCII UTF-8 escapes for U+FF5C (fullwidth vertical line) and U+2581.
#define DS_BAR "\xEF\xBD\x9C"
#define DS_SP  "\xE2\x96\x81"

namespace {

static const char kBos[]        = "<" DS_BAR "begin" DS_SP "of" DS_SP "sentence" DS_BAR ">";
static const char kEos[]        = "<" DS_BAR "end" DS_SP "of" DS_SP "sentence" DS_BAR ">";
static const char kSys[]        = "<" DS_BAR "System" DS_BAR ">";
static const char kUser[]       = "<" DS_BAR "User" DS_BAR ">";
static const char kAsst[]       = "<" DS_BAR "Assistant" DS_BAR ">";
static const char kReminder[]   = "<" DS_BAR "latest_reminder" DS_BAR ">";
static const char kImgTok[]     = "<" DS_BAR "deepseek_image" DS_BAR ">";
static const char kCallsOpen[]  = "<" DS_BAR "DSML" DS_BAR " calls>";
static const char kCallsClose[] = "</" DS_BAR "DSML" DS_BAR " calls>";
static const char kInvOpen[]    = "<" DS_BAR "DSML" DS_BAR " invoke";
static const char kInvClose[]   = "</" DS_BAR "DSML" DS_BAR " invoke>";
static const char kParOpen[]    = "<" DS_BAR "DSML" DS_BAR " parameter";
static const char kParClose[]   = "</" DS_BAR "DSML" DS_BAR " parameter>";

inline bool in_ranges_ds(uint32_t cp, const CharRange* r, uint32_t n) {
    uint32_t lo = 0, hi = n;
    while (lo < hi) {
        uint32_t mid = (lo + hi) / 2;
        if (cp < r[mid].lo) hi = mid;
        else if (cp > r[mid].hi) lo = mid + 1;
        else return true;
    }
    return false;
}
inline bool is_letter_ds(uint32_t cp) { return in_ranges_ds(cp, kLetterRanges, kLetterRanges_count); }
inline bool is_number_ds(uint32_t cp) { return in_ranges_ds(cp, kNumberRanges, kNumberRanges_count); }
inline bool is_ds_cjk(uint32_t cp) {
    return (cp >= 0x4E00 && cp <= 0x9FA5) || (cp >= 0x3040 && cp <= 0x309F) ||
           (cp >= 0x30A0 && cp <= 0x30FF);
}
inline bool is_crlf_ds(uint32_t cp) { return cp == '\r' || cp == '\n'; }
inline bool is_space_ds(uint32_t cp) {
    if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f') return true;
    if (cp == 0x85 || cp == 0xA0 || cp == 0x1680) return true;
    if (cp >= 0x2000 && cp <= 0x200A) return true;
    return cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}
inline bool is_mark_ds(uint32_t cp) {
    return (cp >= 0x0300 && cp <= 0x036F) || (cp >= 0x0483 && cp <= 0x0489) ||
           (cp >= 0x0591 && cp <= 0x05C7) || (cp >= 0x0610 && cp <= 0x06ED) ||
           (cp >= 0x0900 && cp <= 0x0DFF) && !is_letter_ds(cp) && !is_number_ds(cp) && !is_space_ds(cp) ||
           (cp >= 0x1AB0 && cp <= 0x1AFF) || (cp >= 0x1DC0 && cp <= 0x1DFF) ||
           (cp >= 0x20D0 && cp <= 0x20F0) || (cp >= 0x302A && cp <= 0x302F) ||
           (cp == 0x3099 || cp == 0x309A) || (cp >= 0xFE00 && cp <= 0xFE2F) ||
           (cp >= 0xE0100 && cp <= 0xE01EF);
}
inline bool is_letter_or_mark_ds(uint32_t cp) { return is_letter_ds(cp) || is_mark_ds(cp); }
inline bool is_punct_or_sym_ds(uint32_t cp) {
    return !is_space_ds(cp) && !is_letter_ds(cp) && !is_number_ds(cp) && !is_mark_ds(cp);
}
inline bool is_ascii_punct_ds(uint32_t cp) {
    return (cp >= 0x21 && cp <= 0x2F) || (cp >= 0x3A && cp <= 0x40) ||
           (cp >= 0x5B && cp <= 0x60) || (cp >= 0x7B && cp <= 0x7E);
}
inline bool is_ascii_alpha_ds(uint32_t cp) {
    return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
}

struct DsCP { uint32_t c; uint32_t off; };

void pass3_slice(const std::vector<DsCP>& cps, size_t b, size_t e,
                 std::vector<std::pair<size_t, size_t>>& spans) {
    size_t i = b;
    while (i < e) {
        size_t start = i;
        uint32_t c0 = cps[i].c;
        size_t end = SIZE_MAX;

        // 1) [!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~][A-Za-z]+
        if (is_ascii_punct_ds(c0) && i + 1 < e && is_ascii_alpha_ds(cps[i + 1].c)) {
            size_t j = i + 2;
            while (j < e && is_ascii_alpha_ds(cps[j].c)) j++;
            end = j;
        }
        // 2) [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
        if (end == SIZE_MAX) {
            if (is_letter_or_mark_ds(c0)) {
                size_t j = i + 1;
                while (j < e && is_letter_or_mark_ds(cps[j].c)) j++;
                end = j;
            } else if (!is_crlf_ds(c0) && !is_punct_or_sym_ds(c0) &&
                       i + 1 < e && is_letter_or_mark_ds(cps[i + 1].c)) {
                size_t j = i + 2;
                while (j < e && is_letter_or_mark_ds(cps[j].c)) j++;
                end = j;
            }
        }
        // 3)  ?[\p{P}\p{S}]+[\r\n]*
        if (end == SIZE_MAX) {
            size_t j = (c0 == ' ') ? i + 1 : i;
            if (j < e && is_punct_or_sym_ds(cps[j].c)) {
                j++;
                while (j < e && is_punct_or_sym_ds(cps[j].c)) j++;
                while (j < e && is_crlf_ds(cps[j].c)) j++;
                end = j;
            }
        }
        // 4) \s*[\r\n]+
        if (end == SIZE_MAX) {
            size_t j = i, last_nl = SIZE_MAX;
            while (j < e && is_space_ds(cps[j].c)) {
                if (is_crlf_ds(cps[j].c)) last_nl = j;
                j++;
            }
            if (last_nl != SIZE_MAX) end = last_nl + 1;
        }
        // 5) \s+(?!\S)
        if (end == SIZE_MAX) {
            size_t j = i;
            while (j < e && is_space_ds(cps[j].c)) j++;
            size_t run = j - i;
            if (j == e && run > 0) end = j;
            else if (run >= 2) end = i + run - 1;
        }
        // 6) \s+
        if (end == SIZE_MAX) {
            size_t j = i;
            while (j < e && is_space_ds(cps[j].c)) j++;
            if (j > i) end = j;
        }
        if (end == SIZE_MAX) end = i + 1;
        i = end;
        spans.emplace_back((size_t)cps[start].off, (size_t)cps[i].off);
    }
}

int parse_ds41_budget(const std::string& effort) {
    std::string s = trim_ws(effort);
    if (s.empty() || s == "high") return 75;
    if (s == "low" || s == "minimal") return 50;
    if (s == "medium") return 60;
    if (s == "max" || s == "xhigh") return 100;
    if (s == "none") return 1;
    char* end = nullptr;
    long v = std::strtol(s.c_str(), &end, 10);
    if (end && end != s.c_str() && *end == '\0' && v >= 1 && v <= 100) return (int)v;
    return 75;
}

std::string extract_attr(const std::string& hdr, const char* attr) {
    size_t p = hdr.find(attr);
    if (p == std::string::npos) return {};
    size_t eq = hdr.find('=', p + std::strlen(attr));
    if (eq == std::string::npos) return {};
    std::string v = trim_ws(hdr.substr(eq + 1));
    if (v.size() >= 2 && (v.front() == '"' || v.front() == '\'')) {
        char q = v.front();
        size_t e = v.find(q, 1);
        return e == std::string::npos ? v.substr(1) : v.substr(1, e - 1);
    }
    size_t sp = v.find_first_of(" \t\r\n>");
    return v.substr(0, sp);
}

} // namespace

void pre_tokenize_ds3(const std::string& text,
                      std::vector<std::pair<size_t, size_t>>& spans) {
    std::vector<DsCP> cps;
    cps.reserve(text.size() + 1);
    for (size_t i = 0; i < text.size();) {
        uint32_t cp = 0;
        int n = utf8_decode(text, i, &cp);
        cps.push_back({cp, (uint32_t)i});
        i += (size_t)(n > 0 ? n : 1);
    }
    cps.push_back({0, (uint32_t)text.size()});
    const size_t n = cps.size() - 1;
    size_t i = 0;
    while (i < n) {
        if (is_number_ds(cps[i].c)) {
            size_t s = i++;
            int take = 1;
            while (take < 3 && i < n && is_number_ds(cps[i].c)) { i++; take++; }
            spans.emplace_back((size_t)cps[s].off, (size_t)cps[i].off);
        } else if (is_ds_cjk(cps[i].c)) {
            size_t s = i++;
            while (i < n && is_ds_cjk(cps[i].c)) i++;
            spans.emplace_back((size_t)cps[s].off, (size_t)cps[i].off);
        } else {
            size_t s = i++;
            while (i < n && !is_number_ds(cps[i].c) && !is_ds_cjk(cps[i].c)) i++;
            pass3_slice(cps, s, i, spans);
        }
    }
}

std::string render_ds41_tools_block(const std::vector<ChatTool>& tools) {
    if (tools.empty()) return {};
    std::string o =
        "## Tools\n\nYou have access to a set of tools to help answer the user's question. "
        "You can invoke tools by writing a \"" + std::string(kCallsOpen) +
        "\" block like the following:\n\n" + kCallsOpen + "\n" + kInvOpen +
        " name=\"$TOOL_NAME\">\n" + kParOpen +
        " name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE" + kParClose +
        "\n...\n" + kInvClose + "\n" + kInvOpen + " name=\"$TOOL_NAME2\">\n...\n" +
        kInvClose + "\n" + kCallsClose +
        "\n\nString parameters should be specified as is and set `string=\"true\"`. "
        "For all other types (numbers, booleans, arrays, objects), pass the value in JSON "
        "format and set `string=\"false\"`.\n\n"
        "If thinking_mode is enabled (triggered by <think>), you MUST output your complete "
        "reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\n"
        "Otherwise, output directly after </think> with tool calls or final response.\n\n"
        "### Available Tool Schemas\n\n";
    for (size_t i = 0; i < tools.size(); i++) {
        if (i) o += "\n";
        const ChatTool& t = tools[i];
        o += "{\"name\": " + jstr(t.name);
        if (!t.description.empty()) o += ", \"description\": " + jstr(t.description);
        o += ", \"parameters\": " + (t.parameters_json.empty() ? std::string("{}") : t.parameters_json) + "}";
    }
    o += "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";
    return o;
}

std::string render_assistant_tool_calls_ds41(const JV& tcs) {
    if (tcs.type != JV::ARR || tcs.arr.empty()) return {};
    std::string lines;
    for (const auto& tc : tcs.arr) {
        const JV* fn = tc.get("function");
        if (!fn) fn = &tc;
        const JV* nm = fn->get("name");
        if (!nm || nm->s().empty()) continue;
        JV args;
        args.type = JV::OBJ;
        if (const JV* a = fn->get("arguments")) {
            if (a->type == JV::STR) {
                JV p;
                if (json_parse_full(trim_ws(a->str), p) && p.type == JV::OBJ) args = p;
            } else if (a->type == JV::OBJ) {
                args = *a;
            }
        }
        if (!lines.empty()) lines += "\n";
        lines += std::string(kInvOpen) + " name=\"" + nm->s() + "\">\n";
        for (size_t k = 0; k < args.obj.size(); k++) {
            if (k) lines += "\n";
            const auto& kv = args.obj[k];
            const bool is_s = (kv.second.type == JV::STR);
            lines += std::string(kParOpen) + " name=\"" + kv.first + "\" string=\"" +
                     (is_s ? "true" : "false") + "\">" +
                     (is_s ? kv.second.str : jv_json(kv.second)) + kParClose;
        }
        lines += std::string("\n") + kInvClose;
    }
    if (lines.empty()) return {};
    return std::string("\n\n") + kCallsOpen + "\n" + lines + "\n" + kCallsClose;
}

std::string chat_prompt_ds41(const std::vector<ChatMsg>& raw_msgs,
                             bool add_generation_prompt,
                             bool enable_thinking,
                             const std::string& system_block,
                             const std::vector<ChatTool>& tools,
                             const std::string& reasoning_effort) {
    const bool is_thinking = enable_thinking;
    const int budget = parse_ds41_budget(reasoning_effort);
    const bool has_tools = !tools.empty() || !system_block.empty();
    const bool effective_drop = !has_tools;

    struct Turn {
        std::string role;
        std::string content;
        std::string reasoning;
        std::string tool_calls;
        bool has_real_user = false;
    };
    std::vector<Turn> msgs;
    for (const auto& m : raw_msgs) {
        std::string role = (m.role == "developer") ? "system" : m.role;
        if (role == "tool") {
            std::string blk = "<tool_result>" + m.content + "</tool_result>";
            if (!msgs.empty() && msgs.back().role == "user") {
                msgs.back().content += "\n\n" + blk;
            } else {
                msgs.push_back({"user", blk, {}, {}, false});
            }
        } else if (role == "user") {
            std::string text;
            if (!m.parts.empty()) {
                for (const auto& p : m.parts) {
                    std::string piece = (p.type == "image" || p.type == "input_image" || p.type == "image_url")
                                            ? std::string(kImgTok)
                                            : p.text;
                    if (!text.empty()) text += "\n\n";
                    text += piece;
                }
            } else {
                text = m.content;
            }
            if (!msgs.empty() && msgs.back().role == "user") {
                msgs.back().content += "\n\n" + text;
                msgs.back().has_real_user = true;
            } else {
                msgs.push_back({"user", text, {}, {}, true});
            }
        } else {
            std::string c = m.content, r = m.reasoning_content;
            if (role == "assistant" && r.empty()) {
                size_t tp = c.find("</think>");
                if (tp != std::string::npos) {
                    r = c.substr(0, tp);
                    size_t tq = r.find("<think>");
                    if (tq != std::string::npos) r.erase(0, tq + 7);
                    c = c.substr(tp + 8);
                }
            }
            msgs.push_back({role, c, r, m.tool_calls, false});
        }
    }

    std::string tools_rendered = !tools.empty() ? render_ds41_tools_block(tools) : system_block;
    if (!tools_rendered.empty()) {
        if (msgs.empty() || msgs[0].role != "system")
            msgs.insert(msgs.begin(), Turn{"system", "", {}, {}, false});
    }

    int last_user = -1;
    for (int i = 0; i < (int)msgs.size(); i++) {
        if ((msgs[(size_t)i].role == "user" && msgs[(size_t)i].has_real_user) ||
            (msgs[(size_t)i].role == "system" && i > 0))
            last_user = i;
    }

    std::string out = kBos;
    for (int i = 0; i < (int)msgs.size(); i++) {
        const Turn& m = msgs[(size_t)i];
        if (i == 0) {
            if (is_thinking || m.role == "system") out += kSys;
            if (is_thinking) {
                out += "Reasoning Effort: " + std::to_string(budget) +
                       " (range 1-100, the higher the value, the more thorough the reasoning)\n\n";
            }
        }
        if (m.role == "system") {
            if (i > 0) out += kSys;
            out += m.content;
            if (i == 0 && !tools_rendered.empty()) out += "\n\n" + tools_rendered;
        } else if (m.role == "user") {
            out += kUser + m.content;
        } else if (m.role == "latest_reminder") {
            out += kReminder + m.content;
        } else if (m.role == "assistant") {
            if (is_thinking && (!effective_drop || i > last_user))
                out += m.reasoning + "</think>";
            out += m.content;
            if (!m.tool_calls.empty()) out += m.tool_calls;
            out += kEos;
        }

        const bool is_last = (i + 1 == (int)msgs.size());
        const bool next_asst = !is_last &&
                               (msgs[(size_t)(i + 1)].role == "assistant" ||
                                msgs[(size_t)(i + 1)].role == "latest_reminder");
        if (is_last || next_asst) {
            if ((m.role == "user" || (m.role == "system" && i > 0)) &&
                (add_generation_prompt || !is_last)) {
                out += kAsst;
                out += (is_thinking && (!effective_drop || i >= last_user)) ? "<think>" : "</think>";
            }
        }
    }
    return out;
}

size_t find_ds41_calls_open(const std::string& s) { return s.find(kCallsOpen); }
size_t find_ds41_calls_close(const std::string& s, size_t from) {
    size_t p = s.find(kCallsClose, from);
    return p == std::string::npos ? std::string::npos : p + std::strlen(kCallsClose);
}
size_t held_ds41_tag(const std::string& s, size_t n) {
    const size_t tlen = std::strlen(kCallsOpen);
    for (size_t k = std::min<size_t>(tlen - 1, n); k > 0; k--)
        if (s.compare(n - k, k, kCallsOpen, k) == 0) return k;
    return 0;
}

bool parse_ds41_tool_calls(const std::string& block, std::vector<ToolCallOut>& out) {
    size_t p = 0;
    const size_t inv_open_len = std::strlen(kInvOpen);
    const size_t inv_close_len = std::strlen(kInvClose);
    const size_t par_open_len = std::strlen(kParOpen);
    const size_t par_close_len = std::strlen(kParClose);
    while ((p = block.find(kInvOpen, p)) != std::string::npos) {
        size_t gt = block.find('>', p + inv_open_len);
        if (gt == std::string::npos) break;
        std::string hdr = block.substr(p + inv_open_len, gt - (p + inv_open_len));
        std::string fn_name = trim_ws(extract_attr(hdr, "name"));
        size_t inv_end = block.find(kInvClose, gt + 1);
        std::string body = block.substr(gt + 1, inv_end == std::string::npos
                                                    ? std::string::npos
                                                    : inv_end - (gt + 1));
        if (!fn_name.empty()) {
            std::string args = "{";
            bool first = true;
            size_t q = 0;
            while ((q = body.find(kParOpen, q)) != std::string::npos) {
                size_t pgt = body.find('>', q + par_open_len);
                if (pgt == std::string::npos) break;
                std::string phdr = body.substr(q + par_open_len, pgt - (q + par_open_len));
                std::string pkey = extract_attr(phdr, "name");
                std::string pstr = extract_attr(phdr, "string");
                size_t pend = body.find(kParClose, pgt + 1);
                std::string pval = body.substr(pgt + 1, pend == std::string::npos
                                                            ? std::string::npos
                                                            : pend - (pgt + 1));
                if (!pkey.empty()) {
                    if (!first) args += ",";
                    first = false;
                    if (pstr == "false") args += jstr(pkey) + ":" + jvalue_or_string(trim_ws(pval));
                    else args += jstr(pkey) + ":" + jstr(pval);
                }
                if (pend == std::string::npos) break;
                q = pend + par_close_len;
            }
            args += "}";
            ToolCallOut tc;
            tc.name = fn_name;
            tc.arguments = args;
            out.push_back(std::move(tc));
        }
        if (inv_end == std::string::npos) break;
        p = inv_end + inv_close_len;
    }
    return !out.empty();
}

void compute_ds41_engram_rows(const int32_t* history_4,
                              int n_engram_layers,
                              int ngram_size,
                              int heads_per_ngram,
                              const int64_t* layer_multipliers,
                              const uint32_t* head_vocabs,
                              const uint32_t* head_offsets,
                              uint64_t* out_rows) {
    const int heads_per_layer = (ngram_size - 1) * heads_per_ngram;
    for (int li = 0; li < n_engram_layers; li++) {
        const int64_t* mult = layer_multipliers + li * ngram_size;
        uint64_t rolling = (uint64_t)((int64_t)history_4[0] * mult[0]);
        for (int s = 1; s < ngram_size; s++) {
            uint64_t prod = (uint64_t)((int64_t)history_4[s] * mult[s]);
            rolling ^= prod;
            for (int h = 0; h < heads_per_ngram; h++) {
                const int col = li * heads_per_layer + (s - 1) * heads_per_ngram + h;
                out_rows[col] = (rolling % (uint64_t)head_vocabs[col]) + (uint64_t)head_offsets[col];
            }
        }
    }
}

} // namespace aul
