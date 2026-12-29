#include "server/tool_runtime.h"
#include "common.h"
#include "server/json.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <unordered_set>

namespace aul {

namespace {

std::string lower_ascii(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    }
    return s;
}

std::string trim_ws_local(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (unsigned char)s[a] <= ' ') a++;
    while (b > a && (unsigned char)s[b - 1] <= ' ') b--;
    return s.substr(a, b - a);
}

bool env_flag_on(const char* name) {
    const char* v = std::getenv(name);
    if (!v || !*v) return false;
    return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 && std::strcmp(v, "off") != 0;
}

bool is_ident_start(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}

bool is_ident_char(char c) {
    return is_ident_start(c) || (c >= '0' && c <= '9') || c == '-';
}

void apply_schema_type_str(const std::string& t, ToolParamSchema& ps) {
    const std::string lo = lower_ascii(t);
    if (lo == "string") { ps.allow_string = true; ps.any_type = false; }
    else if (lo == "integer") { ps.allow_integer = true; ps.any_type = false; }
    else if (lo == "number") { ps.allow_number = true; ps.any_type = false; }
    else if (lo == "boolean") { ps.allow_boolean = true; ps.any_type = false; }
    else if (lo == "array") { ps.allow_array = true; ps.any_type = false; }
    else if (lo == "object") { ps.allow_object = true; ps.any_type = false; }
    else if (lo == "null") { ps.allow_null = true; ps.any_type = false; }
}

void parse_param_schema(const JV& prop, ToolParamSchema& ps) {
    if (prop.type != JV::OBJ) return;
    if (auto* t = prop.get("type")) {
        if (t->type == JV::STR) {
            apply_schema_type_str(t->str, ps);
        } else if (t->type == JV::ARR) {
            for (const JV& item : t->arr) {
                if (item.type == JV::STR) apply_schema_type_str(item.str, ps);
            }
        }
    }
    for (const char* comb : {"anyOf", "oneOf"}) {
        if (auto* arr = prop.get(comb); arr && arr->type == JV::ARR) {
            for (const JV& sub : arr->arr) parse_param_schema(sub, ps);
        }
    }
    if (prop.get("properties") != nullptr) {
        ps.allow_object = true;
        ps.any_type = false;
    }
    if (prop.get("items") != nullptr) {
        ps.allow_array = true;
        ps.any_type = false;
    }
}

bool is_valid_json_number_str(const std::string& s, bool require_integer) {
    if (s.empty()) return false;
    size_t i = 0;
    if (s[i] == '-') i++;
    if (i >= s.size()) return false;
    if (s[i] == '0') {
        i++;
        if (i < s.size() && s[i] >= '0' && s[i] <= '9') return false;
    } else if (s[i] >= '1' && s[i] <= '9') {
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') i++;
    } else {
        return false;
    }
    bool has_frac_or_exp = false;
    if (i < s.size() && s[i] == '.') {
        has_frac_or_exp = true;
        i++;
        if (i >= s.size() || s[i] < '0' || s[i] > '9') return false;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') i++;
    }
    if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
        has_frac_or_exp = true;
        i++;
        if (i < s.size() && (s[i] == '+' || s[i] == '-')) i++;
        if (i >= s.size() || s[i] < '0' || s[i] > '9') return false;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') i++;
    }
    if (i != s.size()) return false;
    char* end = nullptr;
    double dv = std::strtod(s.c_str(), &end);
    if (!std::isfinite(dv)) return false;
    if (require_integer && has_frac_or_exp) {
        if (std::floor(dv) != dv) return false;
    }
    return true;
}

bool is_pure_string_schema(const ToolParamSchema* s) {
    return s != nullptr && !s->any_type && s->allow_string &&
           !s->allow_null && !s->allow_boolean && !s->allow_integer &&
           !s->allow_number && !s->allow_array && !s->allow_object;
}

std::string atem_extract_name_attr(const std::string& tag) {
    size_t p = tag.find("name");
    while (p != std::string::npos) {
        const bool ok_left = (p == 0 || !is_ident_char(tag[p - 1]));
        size_t q = p + 4;
        if (ok_left) {
            while (q < tag.size() && (tag[q] == ' ' || tag[q] == '\t' || tag[q] == '\r' || tag[q] == '\n'))
                q++;
            if (q < tag.size() && tag[q] == '=') {
                q++;
                while (q < tag.size() && (tag[q] == ' ' || tag[q] == '\t' || tag[q] == '\r' || tag[q] == '\n'))
                    q++;
                if (q < tag.size() && (tag[q] == '\"' || tag[q] == '\'')) {
                    const char quote = tag[q++];
                    const size_t end = tag.find(quote, q);
                    if (end != std::string::npos) return tag.substr(q, end - q);
                }
            }
        }
        p = tag.find("name", p + 4);
    }
    return {};
}

struct GemmaDslParser {
    const std::string& s;
    size_t i = 0;

    void skip_ws() {
        while (i < s.size() && (unsigned char)s[i] <= ' ') i++;
    }
    bool starts(const char* tok) const {
        const size_t len = std::strlen(tok);
        return i + len <= s.size() && s.compare(i, len, tok) == 0;
    }
    bool parse_string(std::string& out) {
        static const char kGemmaQ[] = "<|\"|>";
        if (starts(kGemmaQ)) {
            i += 5;
            size_t end = s.find(kGemmaQ, i);
            if (end == std::string::npos) return false;
            out = s.substr(i, end - i);
            i = end + 5;
            return true;
        }
        if (i < s.size() && (s[i] == '\"' || s[i] == '\'')) {
            const char q = s[i++];
            out.clear();
            while (i < s.size()) {
                char c = s[i++];
                if (c == q) return true;
                if (c == '\\' && i < s.size()) {
                    char n = s[i++];
                    if (n == 'n') out.push_back('\n');
                    else if (n == 'r') out.push_back('\r');
                    else if (n == 't') out.push_back('\t');
                    else out.push_back(n);
                } else {
                    out.push_back(c);
                }
            }
            return false;
        }
        return false;
    }
    bool parse_value(std::string& json_out) {
        skip_ws();
        if (i >= s.size()) return false;
        if (starts("<|\"|>") || s[i] == '\"' || s[i] == '\'') {
            std::string str;
            if (!parse_string(str)) return false;
            json_out = jstr(str);
            return true;
        }
        if (s[i] == '{') return parse_object(json_out);
        if (s[i] == '[') return parse_array(json_out);
        size_t st = i;
        while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' && (unsigned char)s[i] > ' ')
            i++;
        std::string tok = s.substr(st, i - st);
        if (tok.empty()) return false;
        std::string lo = lower_ascii(tok);
        if (lo == "true" || lo == "false" || lo == "null") {
            json_out = lo;
            return true;
        }
        if (is_valid_json_number_str(tok, false)) {
            json_out = tok;
            return true;
        }
        json_out = jstr(tok);
        return true;
    }
    bool parse_array(std::string& json_out) {
        if (i >= s.size() || s[i] != '[') return false;
        i++;
        json_out = "[";
        bool first = true;
        skip_ws();
        if (i < s.size() && s[i] == ']') { i++; json_out += "]"; return true; }
        while (i < s.size()) {
            std::string item;
            if (!parse_value(item)) return false;
            if (!first) json_out += ",";
            first = false;
            json_out += item;
            skip_ws();
            if (i < s.size() && s[i] == ',') {
                i++;
                skip_ws();
                if (i < s.size() && s[i] == ']') { i++; break; }
                continue;
            }
            if (i < s.size() && s[i] == ']') { i++; break; }
            return false;
        }
        json_out += "]";
        return true;
    }
    bool parse_object(std::string& json_out) {
        if (i >= s.size() || s[i] != '{') return false;
        i++;
        json_out = "{";
        bool first = true;
        skip_ws();
        if (i < s.size() && s[i] == '}') { i++; json_out += "}"; return true; }
        while (i < s.size()) {
            skip_ws();
            std::string key;
            if (starts("<|\"|>") || s[i] == '\"' || s[i] == '\'') {
                if (!parse_string(key)) return false;
            } else {
                size_t kst = i;
                while (i < s.size() && s[i] != ':' && (unsigned char)s[i] > ' ') i++;
                key = s.substr(kst, i - kst);
            }
            if (key.empty()) return false;
            skip_ws();
            if (i >= s.size() || s[i] != ':') return false;
            i++;
            std::string val;
            if (!parse_value(val)) return false;
            if (!first) json_out += ",";
            first = false;
            json_out += jstr(key) + ":" + val;
            skip_ws();
            if (i < s.size() && s[i] == ',') {
                i++;
                skip_ws();
                if (i < s.size() && s[i] == '}') { i++; break; }
                continue;
            }
            if (i < s.size() && s[i] == '}') { i++; break; }
            return false;
        }
        json_out += "}";
        return true;
    }
};

void render_gemma4_value(const JV& v, std::string& o) {
    switch (v.type) {
        case JV::NUL: o += "null"; break;
        case JV::BOOL: o += v.b ? "true" : "false"; break;
        case JV::NUM: o += jv_json(v); break;
        case JV::STR: o += "<|\"|>" + v.str + "<|\"|>"; break;
        case JV::ARR:
            o += "[";
            for (size_t i = 0; i < v.arr.size(); i++) {
                if (i) o += ",";
                render_gemma4_value(v.arr[i], o);
            }
            o += "]";
            break;
        case JV::OBJ:
            o += "{";
            for (size_t i = 0; i < v.obj.size(); i++) {
                if (i) o += ",";
                o += v.obj[i].first + ":";
                render_gemma4_value(v.obj[i].second, o);
            }
            o += "}";
            break;
    }
}

} // namespace

// ---- ToolRegistry ----

ToolRegistry ToolRegistry::build(const std::vector<ToolSpec>* specs) {
    ToolRegistry reg;
    reg.strict_mode = env_flag_on("AULTRAI_STRICT_TOOLS") || env_flag_on("AULTRAI_MUSE_STRICT_TOOLS");
    reg.debug_log = env_flag_on("AULTRAI_LOG_TOOLS");
    if (!specs) return reg;
    reg.tools.reserve(specs->size());
    for (const ToolSpec& ts : *specs) {
        ToolSchemaEntry ms;
        ms.client_name = ts.name;
        if (!ts.params.empty()) {
            JV root;
            if (json_parse_full(ts.params, root) && root.type == JV::OBJ) {
                ms.has_schema = true;
                if (auto* props = root.get("properties"); props && props->type == JV::OBJ) {
                    for (const auto& kv : props->obj) {
                        ToolParamSchema ps;
                        parse_param_schema(kv.second, ps);
                        ms.properties.push_back({kv.first, ps});
                    }
                }
                if (auto* req = root.get("required"); req && req->type == JV::ARR) {
                    for (const JV& r : req->arr) {
                        if (r.type == JV::STR && !r.str.empty()) ms.required.push_back(r.str);
                    }
                }
            }
        }
        reg.tools.push_back(std::move(ms));
    }
    return reg;
}

const ToolSchemaEntry* ToolRegistry::resolve(const std::string& wire_raw) const {
    if (tools.empty()) return nullptr;
    std::string wire = trim_ws_local(wire_raw);
    if (wire.empty()) return nullptr;

    if (wire.size() > 5 && lower_ascii(wire.substr(0, 5)) == "call:") {
        wire = wire.substr(5);
    }

    for (const auto& t : tools) {
        if (t.client_name == wire) return &t;
    }

    const size_t dot = wire.find('.');
    if (dot != std::string::npos) {
        const std::string lhs = wire.substr(0, dot);
        const std::string rhs = wire.substr(dot + 1);
        if (!lhs.empty() && lhs == rhs) {
            for (const auto& t : tools) {
                if (t.client_name == lhs) return &t;
            }
        }
        const std::string lhs_lo = lower_ascii(lhs);
        if (lhs_lo == "functions" || lhs_lo == "default" || lhs_lo == "tools" || lhs_lo == "tool") {
            for (const auto& t : tools) {
                if (t.client_name == rhs) return &t;
            }
        }
        const size_t rdot = wire.rfind('.');
        const std::string tail = wire.substr(rdot + 1);
        const ToolSchemaEntry* unique_hit = nullptr;
        int hits = 0;
        for (const auto& t : tools) {
            if (t.client_name == tail) {
                unique_hit = &t;
                hits++;
            }
        }
        if (hits == 1) return unique_hit;
    }

    const std::string wire_lo = lower_ascii(wire);
    const ToolSchemaEntry* ci_hit = nullptr;
    int ci_hits = 0;
    for (const auto& t : tools) {
        const std::string cl_lo = lower_ascii(t.client_name);
        if (cl_lo == wire_lo || (cl_lo + "." + cl_lo) == wire_lo) {
            ci_hit = &t;
            ci_hits++;
        }
    }
    if (ci_hits == 1) return ci_hit;
    return nullptr;
}

const ToolParamSchema* ToolRegistry::find_param(const ToolSchemaEntry* ts,
                                                const std::string& key) const {
    if (!ts) return nullptr;
    for (const auto& kv : ts->properties) {
        if (kv.first == key) return &kv.second;
    }
    return nullptr;
}

bool ToolRegistry::coerce_raw_param(const std::string& raw, const ToolParamSchema* schema,
                                    std::string& json_out) const {
    const bool known_schema = (schema != nullptr && !schema->any_type);
    const std::string trimmed = trim_ws_local(raw);
    const std::string lo = lower_ascii(trimmed);

    if (is_pure_string_schema(schema)) {
        json_out = jstr(raw);
        return true;
    }

    if (known_schema) {
        if (schema->allow_null && (lo == "null" || (!schema->allow_string && trimmed.empty()))) {
            json_out = "null";
            return true;
        }
        if (schema->allow_boolean) {
            if (lo == "true") { json_out = "true"; return true; }
            if (lo == "false") { json_out = "false"; return true; }
        }
        if (schema->allow_integer && is_valid_json_number_str(trimmed, true)) {
            JV parsed;
            if (json_parse_full(trimmed, parsed) && parsed.type == JV::NUM) {
                json_out = trimmed;
                return true;
            }
        }
        if (schema->allow_number && is_valid_json_number_str(trimmed, false)) {
            JV parsed;
            if (json_parse_full(trimmed, parsed) && parsed.type == JV::NUM) {
                json_out = trimmed;
                return true;
            }
        }
        if (schema->allow_array || schema->allow_object) {
            JV parsed;
            if (json_parse_full(trimmed, parsed)) {
                if ((schema->allow_array && parsed.type == JV::ARR) ||
                    (schema->allow_object && parsed.type == JV::OBJ)) {
                    json_out = jv_json(parsed);
                    return true;
                }
            }
        }
        if (schema->allow_string) {
            json_out = jstr(raw);
            return true;
        }
        if (strict_mode) return false;
        JV parsed;
        if (json_parse_full(trimmed, parsed)) json_out = jv_json(parsed);
        else json_out = jstr(raw);
        return true;
    }

    if (lo == "true" || lo == "false" || lo == "null") {
        json_out = lo;
        return true;
    }
    if (is_valid_json_number_str(trimmed, false)) {
        json_out = trimmed;
        return true;
    }
    if (!trimmed.empty() && (trimmed.front() == '{' || trimmed.front() == '[')) {
        JV parsed;
        if (json_parse_full(trimmed, parsed) &&
            (parsed.type == JV::OBJ || parsed.type == JV::ARR)) {
            json_out = jv_json(parsed);
            return true;
        }
    }
    json_out = jstr(raw);
    return true;
}

bool ToolRegistry::normalize_call(ToolCallOut& tc, const std::string& fallback_name,
                                  std::string* reject_reason) const {
    std::string wire_name = trim_ws_local(tc.name);
    if (wire_name.empty()) wire_name = trim_ws_local(fallback_name);
    if (wire_name.empty()) {
        if (reject_reason) *reject_reason = "empty_tool_name";
        return false;
    }
    for (unsigned char c : wire_name) {
        if (c <= ' ' || c == 0x7f) {
            if (reject_reason) *reject_reason = "invalid_tool_name_chars";
            return false;
        }
    }

    const ToolSchemaEntry* schema = resolve(wire_name);
    std::string final_name = schema ? schema->client_name : wire_name;
    if (!schema && !tools.empty()) {
        if (strict_mode) {
            if (reject_reason) *reject_reason = "undefined_tool:" + wire_name;
            logi("[tool-rt] strict reject undefined tool '%s'", wire_name.c_str());
            return false;
        }
        if (final_name.size() > 5 && lower_ascii(final_name.substr(0, 5)) == "call:")
            final_name = final_name.substr(5);
        const size_t dot = final_name.find('.');
        if (dot != std::string::npos && final_name.substr(0, dot) == final_name.substr(dot + 1)) {
            final_name = final_name.substr(0, dot);
        }
    }

    std::string raw_args = trim_ws_local(tc.arguments);
    if (raw_args.empty()) raw_args = "{}";
    JV parsed;
    if (!json_parse_full(raw_args, parsed) || parsed.type != JV::OBJ) {
        if (reject_reason) *reject_reason = "invalid_arguments_json";
        return false;
    }

    std::vector<std::pair<std::string, std::string>> kv_out;
    std::unordered_set<std::string> seen;
    for (const auto& kv : parsed.obj) {
        if (kv.first.empty()) continue;
        if (seen.count(kv.first)) {
            if (strict_mode) {
                if (reject_reason) *reject_reason = "duplicate_parameter:" + kv.first;
                return false;
            }
        }
        const ToolParamSchema* ps = find_param(schema, kv.first);
        std::string val_json;
        if (kv.second.type == JV::NUM && !std::isfinite(kv.second.num)) {
            if (reject_reason) *reject_reason = "non_finite_number:" + kv.first;
            return false;
        }
        if (ps && !ps->any_type) {
            if (is_pure_string_schema(ps)) {
                if (kv.second.type == JV::STR) val_json = jstr(kv.second.str);
                else val_json = jstr(jv_json(kv.second));
            } else if (kv.second.type == JV::STR) {
                if (!coerce_raw_param(kv.second.str, ps, val_json)) {
                    if (reject_reason) *reject_reason = "schema_coercion_failed:" + kv.first;
                    return false;
                }
            } else {
                val_json = jv_json(kv.second);
            }
        } else {
            val_json = jv_json(kv.second);
        }

        if (seen.count(kv.first)) {
            for (auto& existing : kv_out) {
                if (existing.first == kv.first) { existing.second = std::move(val_json); break; }
            }
        } else {
            seen.insert(kv.first);
            kv_out.push_back({kv.first, std::move(val_json)});
        }
    }

    if (strict_mode && schema && !schema->required.empty()) {
        for (const std::string& req_k : schema->required) {
            if (!seen.count(req_k)) {
                if (reject_reason) *reject_reason = "missing_required:" + req_k;
                logi("[tool-rt] strict reject missing required '%s' in '%s'",
                     req_k.c_str(), final_name.c_str());
                return false;
            }
        }
    }

    std::string rebuilt = "{";
    for (size_t i = 0; i < kv_out.size(); i++) {
        if (i) rebuilt += ",";
        rebuilt += jstr(kv_out[i].first) + ":" + kv_out[i].second;
    }
    rebuilt += "}";

    if (debug_log) {
        logi("[tool-rt] ok name=%s wire=%s params=%zu args_bytes=%zu",
             final_name.c_str(), wire_name.c_str(), kv_out.size(), rebuilt.size());
    }

    tc.name = std::move(final_name);
    tc.arguments = std::move(rebuilt);
    return true;
}

// ---- MarkdownFenceTracker ----

void MarkdownFenceTracker::reset() {
    in_fence = false;
    fence_ch = 0;
    fence_len = 0;
    at_line_start = true;
    line_prefix.clear();
}

void MarkdownFenceTracker::advance(const std::string& text, size_t start, size_t len) {
    const size_t end = std::min(text.size(), start + len);
    for (size_t i = start; i < end; i++) {
        const char c = text[i];
        if (c == '\n') {
            size_t p = 0;
            while (p < line_prefix.size() && p < 3 && line_prefix[p] == ' ') p++;
            if (p < line_prefix.size() && (line_prefix[p] == '`' || line_prefix[p] == '~')) {
                const char ch = line_prefix[p];
                size_t run = 0;
                while (p + run < line_prefix.size() && line_prefix[p + run] == ch) run++;
                if (run >= 3) {
                    if (!in_fence) {
                        in_fence = true;
                        fence_ch = ch;
                        fence_len = run;
                    } else if (ch == fence_ch && run >= fence_len) {
                        bool only_ws = true;
                        for (size_t k = p + run; k < line_prefix.size(); k++) {
                            if (line_prefix[k] != ' ' && line_prefix[k] != '\t' && line_prefix[k] != '\r') {
                                only_ws = false;
                                break;
                            }
                        }
                        if (only_ws) {
                            in_fence = false;
                            fence_ch = 0;
                            fence_len = 0;
                        }
                    }
                }
            }
            line_prefix.clear();
            at_line_start = true;
        } else if (at_line_start) {
            if (line_prefix.size() < 64) line_prefix.push_back(c);
        }
    }
}

// ---- ThinkStreamSplitter ----

void ThinkStreamSplitter::feed(const std::string& chunk,
                               const std::function<void(const std::string&)>& on_reason,
                               const std::function<void(const std::string&)>& on_answer) {
    if (chunk.empty()) return;
    if (!enabled_ || state_ == State::ANSWER) {
        if (eat_leading_nl_after_close_) {
            size_t i = 0;
            while (i < chunk.size() && (chunk[i] == '\r' || chunk[i] == '\n')) i++;
            if (i < chunk.size()) {
                eat_leading_nl_after_close_ = false;
                on_answer(chunk.substr(i));
            }
            return;
        }
        on_answer(chunk);
        return;
    }

    carry_ += chunk;

    if (state_ == State::DETECT) {
        static const std::string kOpen = "<think>";
        size_t ws = 0;
        while (ws < carry_.size() && (carry_[ws] == ' ' || carry_[ws] == '\t' ||
                                      carry_[ws] == '\r' || carry_[ws] == '\n')) {
            ws++;
        }
        if (ws == carry_.size()) {
            if (carry_.size() > 64) {
                state_ = State::ANSWER;
                std::string out = std::move(carry_);
                carry_.clear();
                on_answer(out);
            }
            return;
        }
        const size_t rem = carry_.size() - ws;
        if (rem < kOpen.size()) {
            if (kOpen.compare(0, rem, carry_, ws, rem) == 0) return;
            state_ = State::ANSWER;
            std::string out = std::move(carry_);
            carry_.clear();
            on_answer(out);
            return;
        }
        if (carry_.compare(ws, kOpen.size(), kOpen) == 0) {
            carry_.erase(0, ws + kOpen.size());
            state_ = State::IN_THINK;
        } else {
            state_ = State::ANSWER;
            std::string out = std::move(carry_);
            carry_.clear();
            on_answer(out);
            return;
        }
    }

    if (state_ == State::IN_THINK) {
        static const std::string kClose = "</think>";
        const size_t p = carry_.find(kClose);
        if (p != std::string::npos) {
            std::string r = carry_.substr(0, p);
            size_t dup = r.find("<think>");
            if (dup != std::string::npos) r.erase(dup, 7);
            if (!r.empty()) on_reason(r);
            std::string rest = carry_.substr(p + kClose.size());
            carry_.clear();
            state_ = State::ANSWER;
            eat_leading_nl_after_close_ = true;
            if (!rest.empty()) {
                size_t i = 0;
                while (i < rest.size() && (rest[i] == '\r' || rest[i] == '\n')) i++;
                if (i < rest.size()) {
                    eat_leading_nl_after_close_ = false;
                    on_answer(rest.substr(i));
                }
            }
            return;
        }
        const size_t hold = std::min<size_t>(kClose.size() - 1, carry_.size());
        size_t emit_n = carry_.size() - hold;
        while (emit_n > 0 && ((unsigned char)carry_[emit_n] & 0xC0) == 0x80) emit_n--;
        if (emit_n > 0) {
            std::string r = carry_.substr(0, emit_n);
            carry_.erase(0, emit_n);
            on_reason(r);
        }
    }
}

void ThinkStreamSplitter::finish(const std::function<void(const std::string&)>& on_reason,
                                 const std::function<void(const std::string&)>& on_answer) {
    if (carry_.empty()) return;
    if (state_ == State::IN_THINK) {
        static const std::string kClose = "</think>";
        const size_t p = carry_.find(kClose);
        if (p != std::string::npos) {
            if (p > 0) on_reason(carry_.substr(0, p));
            std::string rest = carry_.substr(p + kClose.size());
            carry_.clear();
            state_ = State::ANSWER;
            size_t i = 0;
            while (i < rest.size() && (rest[i] == '\r' || rest[i] == '\n')) i++;
            if (i < rest.size()) on_answer(rest.substr(i));
            return;
        }
        on_reason(carry_);
        carry_.clear();
        return;
    }
    state_ = State::ANSWER;
    std::string out = std::move(carry_);
    carry_.clear();
    on_answer(out);
}

// ---- Muse Glimmer Onyx / ATEM ----

MuseHeaderInfo parse_muse_header(const std::string& hdr) {
    MuseHeaderInfo info;
    size_t p = hdr.find("to=");
    while (p != std::string::npos) {
        const bool ok_left = (p == 0 || hdr[p - 1] == ' ' || hdr[p - 1] == '\t' ||
                              hdr[p - 1] == '\r' || hdr[p - 1] == '\n' || hdr[p - 1] == '>');
        if (ok_left) break;
        p = hdr.find("to=", p + 3);
    }
    if (p == std::string::npos) return info;

    size_t i = p + 3;
    if (i >= hdr.size() || !is_ident_start(hdr[i])) return info;
    size_t start = i;
    while (i < hdr.size()) {
        if (is_ident_char(hdr[i])) {
            i++;
        } else if (hdr[i] == '.' && i + 1 < hdr.size() && is_ident_start(hdr[i + 1])) {
            i++;
        } else {
            break;
        }
    }
    info.recipient = hdr.substr(start, i - start);
    info.valid = !info.recipient.empty();

    const size_t cp = hdr.find("constrain=", i);
    if (cp != std::string::npos) {
        size_t ci = cp + 10;
        size_t cstart = ci;
        while (ci < hdr.size() && is_ident_char(hdr[ci])) ci++;
        if (ci > cstart) info.constrain = hdr.substr(cstart, ci - cstart);
    }
    return info;
}

std::string strip_muse_stray_specials(const std::string& s) {
    static const char* kTokens[] = {"<|start|>", "<|message|>", "<|eom|>", "<|eot|>"};
    std::string out = s;
    for (const char* tok : kTokens) {
        const size_t tlen = std::strlen(tok);
        size_t p = 0;
        while ((p = out.find(tok, p)) != std::string::npos) {
            out.erase(p, tlen);
        }
    }
    return out;
}

bool parse_muse_atem_calls_schema(const std::string& s, const std::string& fallback_name,
                                  const ToolRegistry& reg, std::vector<ToolCallOut>& out,
                                  std::string* reject_reason) {
    static const std::string kInvOpen = "<atem:invoke";
    static const std::string kInvClose = "</atem:invoke>";
    static const std::string kParOpen = "<atem:parameter";
    static const std::string kParClose = "</atem:parameter>";

    std::vector<ToolCallOut> parsed_calls;
    size_t pos = 0;
    while ((pos = s.find(kInvOpen, pos)) != std::string::npos) {
        const size_t gt = s.find('>', pos + kInvOpen.size());
        if (gt == std::string::npos) {
            if (reject_reason) *reject_reason = "truncated_invoke_tag";
            return false;
        }
        const bool self_closing = (gt > pos + kInvOpen.size() && s[gt - 1] == '/');
        const size_t tag_len = (self_closing ? (gt - 1) : gt) - (pos + kInvOpen.size());
        const std::string tag = s.substr(pos + kInvOpen.size(), tag_len);

        std::string wire_name = atem_extract_name_attr(tag);
        if (wire_name.empty()) wire_name = fallback_name;
        wire_name = trim_ws_local(wire_name);

        std::string body;
        if (self_closing) {
            pos = gt + 1;
        } else {
            const size_t iend = s.find(kInvClose, gt + 1);
            if (iend == std::string::npos) {
                if (reject_reason) *reject_reason = "truncated_invoke_body";
                return false;
            }
            body = s.substr(gt + 1, iend - (gt + 1));
            pos = iend + kInvClose.size();
        }

        if (wire_name.empty()) {
            if (reject_reason) *reject_reason = "missing_tool_name";
            return false;
        }

        const ToolSchemaEntry* schema = reg.resolve(wire_name);
        std::string final_name = schema ? schema->client_name : wire_name;
        if (!schema && !reg.tools.empty()) {
            if (reg.strict_mode) {
                if (reject_reason) *reject_reason = "undefined_tool:" + wire_name;
                logi("[muse-atem] strict reject undefined tool '%s'", wire_name.c_str());
                return false;
            }
            const size_t dot = wire_name.find('.');
            if (dot != std::string::npos && wire_name.substr(0, dot) == wire_name.substr(dot + 1)) {
                final_name = wire_name.substr(0, dot);
            }
        }

        std::vector<std::pair<std::string, std::string>> kv_json;
        std::unordered_set<std::string> seen_keys;
        size_t ppos = 0;
        while ((ppos = body.find(kParOpen, ppos)) != std::string::npos) {
            const size_t pgt = body.find('>', ppos + kParOpen.size());
            if (pgt == std::string::npos) {
                if (reject_reason) *reject_reason = "truncated_parameter_tag";
                return false;
            }
            const bool p_self_closing = (pgt > ppos + kParOpen.size() && body[pgt - 1] == '/');
            const size_t ptag_len = (p_self_closing ? (pgt - 1) : pgt) - (ppos + kParOpen.size());
            const std::string ptag = body.substr(ppos + kParOpen.size(), ptag_len);
            const std::string pkey = atem_extract_name_attr(ptag);

            std::string pval;
            if (p_self_closing) {
                ppos = pgt + 1;
            } else {
                const size_t pend = body.find(kParClose, pgt + 1);
                if (pend == std::string::npos) {
                    if (reject_reason) *reject_reason = "truncated_parameter_body";
                    return false;
                }
                pval = body.substr(pgt + 1, pend - (pgt + 1));
                ppos = pend + kParClose.size();
            }

            if (pkey.empty()) continue;

            if (seen_keys.count(pkey)) {
                if (reg.strict_mode) {
                    if (reject_reason) *reject_reason = "duplicate_parameter:" + pkey;
                    logi("[muse-atem] strict reject duplicate parameter '%s' in '%s'",
                         pkey.c_str(), final_name.c_str());
                    return false;
                }
                logi("[muse-atem] duplicate parameter '%s' in '%s' -> keeping latest value",
                     pkey.c_str(), final_name.c_str());
            }

            const ToolParamSchema* pschema = reg.find_param(schema, pkey);
            std::string coerced;
            if (!reg.coerce_raw_param(pval, pschema, coerced)) {
                if (reject_reason) *reject_reason = "schema_coercion_failed:" + pkey;
                return false;
            }

            if (seen_keys.count(pkey)) {
                for (auto& kv : kv_json) {
                    if (kv.first == pkey) { kv.second = std::move(coerced); break; }
                }
            } else {
                seen_keys.insert(pkey);
                kv_json.push_back({pkey, std::move(coerced)});
            }
        }

        if (reg.strict_mode && schema && !schema->required.empty()) {
            for (const std::string& req_k : schema->required) {
                if (!seen_keys.count(req_k)) {
                    if (reject_reason) *reject_reason = "missing_required:" + req_k;
                    return false;
                }
            }
        }

        std::string args = "{";
        for (size_t i = 0; i < kv_json.size(); i++) {
            if (i > 0) args += ",";
            args += jstr(kv_json[i].first) + ":" + kv_json[i].second;
        }
        args += "}";

        if (reg.debug_log) {
            logi("[muse-atem] parsed call name=%s wire=%s params=%zu args_bytes=%zu",
                 final_name.c_str(), wire_name.c_str(), kv_json.size(), args.size());
        }

        ToolCallOut tc;
        tc.name = std::move(final_name);
        tc.arguments = std::move(args);
        parsed_calls.push_back(std::move(tc));
    }

    if (parsed_calls.empty()) {
        if (reject_reason) *reject_reason = "no_invocations";
        return false;
    }
    for (auto& tc : parsed_calls) out.push_back(std::move(tc));
    return true;
}

size_t find_muse_atem_open_unmasked(const std::string& s, const MarkdownFenceTracker& initial_fence,
                                    bool& is_wrapper) {
    static const char kWrap[] = "<atem:function_calls>";
    static const char kBareWrap[] = "atem:function_calls";
    static const char kInv[] = "<atem:invoke";

    MarkdownFenceTracker ft = initial_fence;
    size_t scan_pos = 0;
    while (scan_pos < s.size()) {
        size_t best = std::string::npos;
        bool best_wrap = false;

        const size_t p1 = s.find(kWrap, scan_pos);
        if (p1 != std::string::npos) { best = p1; best_wrap = true; }
        const size_t p2 = s.find(kBareWrap, scan_pos);
        if (p2 != std::string::npos && (p2 == 0 || s[p2 - 1] != '<') && p2 < best) {
            best = p2;
            best_wrap = true;
        }
        const size_t p3 = s.find(kInv, scan_pos);
        if (p3 != std::string::npos && p3 < best) { best = p3; best_wrap = false; }
        if (best == std::string::npos) return std::string::npos;

        ft.advance(s, scan_pos, best - scan_pos);
        if (!ft.in_fence) {
            is_wrapper = best_wrap;
            return best;
        }
        const size_t skip = best_wrap ? 19u : 12u;
        const size_t next_pos = std::min(s.size(), best + skip);
        ft.advance(s, best, next_pos - best);
        scan_pos = next_pos;
    }
    return std::string::npos;
}

size_t held_muse_atem_tag(const std::string& s, size_t n) {
    static const char* kTags[] = {
        "<atem:function_calls>",
        "atem:function_calls",
        "<atem:invoke",
        "<|start|>",
        "<|message|>",
        "<|eom|>",
        "<|eot|>"
    };
    size_t best = 0;
    for (const char* tag : kTags) {
        const size_t tlen = std::strlen(tag);
        for (size_t k = std::min<size_t>(tlen - 1, n); k > best; k--) {
            if (s.compare(n - k, k, tag, k) == 0) {
                best = k;
                break;
            }
        }
    }
    return best;
}

// ---- Gemma 4 native tool call parser & renderer ----

bool parse_gemma4_tool_call(const std::string& raw_body, const ToolRegistry& reg,
                            ToolCallOut& out, std::string* reject_reason) {
    out = ToolCallOut{};
    std::string body = trim_ws_local(raw_body);
    static const std::string kOpen = "<|tool_call>";
    static const std::string kClose = "<tool_call|>";
    if (body.rfind(kOpen, 0) == 0) body.erase(0, kOpen.size());
    if (body.size() >= kClose.size() &&
        body.compare(body.size() - kClose.size(), kClose.size(), kClose) == 0) {
        body.erase(body.size() - kClose.size());
    }
    body = trim_ws_local(body);
    if (body.empty()) {
        if (reject_reason) *reject_reason = "empty_gemma4_call";
        return false;
    }

    if (body.front() == '{') {
        if (!parse_json_tool_call(body, out)) {
            if (reject_reason) *reject_reason = "invalid_gemma4_json";
            return false;
        }
        return reg.normalize_call(out, "", reject_reason);
    }

    if (body.size() > 5 && lower_ascii(body.substr(0, 5)) == "call:") {
        body = trim_ws_local(body.substr(5));
    }
    const size_t brace = body.find('{');
    if (brace == std::string::npos) {
        if (reject_reason) *reject_reason = "missing_gemma4_brace";
        return false;
    }
    out.name = trim_ws_local(body.substr(0, brace));
    if (out.name.empty()) {
        if (reject_reason) *reject_reason = "missing_gemma4_name";
        return false;
    }
    GemmaDslParser p{body, brace};
    std::string args_json;
    if (!p.parse_object(args_json)) {
        if (reject_reason) *reject_reason = "invalid_gemma4_dsl_args";
        return false;
    }
    out.arguments = std::move(args_json);
    return reg.normalize_call(out, "", reject_reason);
}

std::string render_assistant_tool_calls_gemma4(const JV& tcs) {
    if (tcs.type != JV::ARR || tcs.arr.empty()) return {};
    std::string o;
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
                if (json_parse_full(trim_ws_local(a->str), p) && p.type == JV::OBJ) args = p;
            } else if (a->type == JV::OBJ) {
                args = *a;
            }
        }
        o += "<|tool_call>call:" + nm->s();
        render_gemma4_value(args, o);
        o += "<tool_call|>";
    }
    return o;
}

// ---- Fence-aware generic tag finders ----

size_t find_unmasked_literal(const std::string& s, const char* needle,
                             const MarkdownFenceTracker& initial_fence) {
    const size_t nlen = std::strlen(needle);
    if (nlen == 0) return std::string::npos;
    MarkdownFenceTracker ft = initial_fence;
    size_t scan = 0;
    while (scan < s.size()) {
        const size_t p = s.find(needle, scan);
        if (p == std::string::npos) return std::string::npos;
        ft.advance(s, scan, p - scan);
        if (!ft.in_fence) return p;
        const size_t next = std::min(s.size(), p + nlen);
        ft.advance(s, p, next - p);
        scan = next;
    }
    return std::string::npos;
}

size_t find_unmasked_fn_open(const std::string& s, const MarkdownFenceTracker& initial_fence) {
    static const std::string k = "<function";
    MarkdownFenceTracker ft = initial_fence;
    size_t scan = 0;
    while (scan < s.size()) {
        const size_t p = s.find(k, scan);
        if (p == std::string::npos) return std::string::npos;
        ft.advance(s, scan, p - scan);
        const size_t j = p + k.size();
        if (!ft.in_fence && j < s.size()) {
            const char c = s[j];
            if (c == '=' || c == ' ' || c == '>' || c == '\t' || c == '\r' || c == '\n')
                return p;
        }
        const size_t next = std::min(s.size(), j);
        ft.advance(s, p, next - p);
        scan = next;
    }
    return std::string::npos;
}

} // namespace aul
