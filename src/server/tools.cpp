// Generated module split from server.cpp (2026-10-31 refactor); edit as a normal module.
#include "server/tools.h"
#include "server/tool_runtime.h"
#include <unordered_set>
#include "server/json.h"
#include <algorithm>
#include <cstdlib>
#include <initializer_list>

namespace aul {

namespace {

bool json_ws(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

std::string strip_code_fence(std::string s) {
    s = trim_ws(s);
    if (s.size() >= 3 && s.compare(0, 3, "```") == 0) {
        size_t nl = s.find('\n');
        if (nl != std::string::npos) s.erase(0, nl + 1);
        size_t end = s.rfind("```");
        if (end != std::string::npos) s.erase(end);
        s = trim_ws(s);
    }
    return s;
}

// Models routinely paste JSON with literal newlines/tabs inside string values.
// That is invalid JSON, so escape the control characters that appear while
// inside a string literal before retrying the parse.
std::string escape_controls_in_strings(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 16);
    bool in_str = false, esc = false;
    for (char c : s) {
        if (in_str) {
            if (esc) { o += c; esc = false; continue; }
            if (c == '\\') { o += c; esc = true; continue; }
            if (c == '"') { o += c; in_str = false; continue; }
            if (c == '\n') { o += "\\n"; continue; }
            if (c == '\r') { o += "\\r"; continue; }
            if (c == '\t') { o += "\\t"; continue; }
            o += c;
            continue;
        }
        if (c == '"') in_str = true;
        o += c;
    }
    return o;
}

// Drop commas that directly precede a closing brace/bracket (trailing commas
// are not valid JSON but very common in model output).
std::string strip_trailing_commas(const std::string& s) {
    std::string o;
    o.reserve(s.size());
    bool in_str = false, esc = false;
    for (size_t i = 0; i < s.size(); i++) {
        const char c = s[i];
        if (in_str) {
            o += c;
            if (esc) esc = false;
            else if (c == '\\') esc = true;
            else if (c == '"') in_str = false;
            continue;
        }
        if (c == '"') { in_str = true; o += c; continue; }
        if (c == ',') {
            size_t j = i + 1;
            while (j < s.size() && json_ws(s[j])) j++;
            if (j < s.size() && (s[j] == '}' || s[j] == ']')) continue;
        }
        o += c;
    }
    return o;
}

bool parse_json_object(const std::string& raw, JV& out) {
    std::string t = strip_code_fence(raw);
    if (json_parse_full(t, out) && out.type == JV::OBJ) return true;
    t = strip_trailing_commas(escape_controls_in_strings(t));
    if (json_parse_full(t, out) && out.type == JV::OBJ) return true;
    // last resort: first {...} block inside surrounding prose
    const size_t b = t.find('{');
    const size_t e = t.rfind('}');
    if (b != std::string::npos && e != std::string::npos && e > b) {
        std::string u = t.substr(b, e - b + 1);
        if (json_parse_full(u, out) && out.type == JV::OBJ) return true;
    }
    return false;
}

const JV* first_of(const JV& v, std::initializer_list<const char*> keys) {
    for (const char* k : keys)
        if (const JV* p = v.get(k)) return p;
    return nullptr;
}

bool is_structural_tag(const std::string& t) {
    static const char* kSkip[] = {"function", "tool_call", "tool_calls", "parameter", "parameters",
                                  "name", "type", "description", "required", "properties",
                                  "arguments", "args", "input", "tool_input", "params"};
    for (const char* s : kSkip)
        if (t == s) return true;
    return false;
}

// <function=NAME>, <function name="NAME"> or <name>NAME</name>
std::string xml_function_name(const std::string& body, size_t& pos) {
    size_t f = body.find("<function=");
    if (f != std::string::npos) {
        // Some models (qwen35moe) omit the '>' after the name and go straight to
        // the first parameter: "<function=write_file<parameter=path>". Stop the
        // name at either delimiter so it does not absorb the parameter tag.
        size_t fe = body.find_first_of("><", f + 10);
        if (fe == std::string::npos) return {};
        std::string name = trim_ws(body.substr(f + 10, fe - f - 10));
        if (name.empty()) return {};
        pos = (body[fe] == '>') ? fe + 1 : fe;
        return name;
    }
    f = body.find("<function");
    if (f != std::string::npos) {
        size_t fe = body.find('>', f);
        if (fe == std::string::npos) return {};
        std::string hdr = body.substr(f + 9, fe - f - 9);
        pos = fe + 1;
        size_t np = hdr.find("name");
        size_t eq = np == std::string::npos ? std::string::npos : hdr.find('=', np);
        if (eq == std::string::npos) return {};
        std::string v = trim_ws(hdr.substr(eq + 1));
        if (v.size() >= 2 && (v.front() == '"' || v.front() == '\'')) {
            char q = v.front();
            size_t e = v.find(q, 1);
            return e == std::string::npos ? v.substr(1) : v.substr(1, e - 1);
        }
        size_t sp = v.find_first_of(" \t\r\n");
        return trim_ws(v.substr(0, sp));
    }
    f = body.find("<name>");
    if (f != std::string::npos) {
        size_t fe = body.find("</name>", f);
        if (fe == std::string::npos) return {};
        pos = fe + 7;
        return trim_ws(body.substr(f + 6, fe - f - 6));
    }
    return {};
}

struct XmlArgAcc {
    std::vector<std::pair<std::string, std::string>> kv;
    std::unordered_set<std::string> seen;
    const ToolRegistry* reg = nullptr;
    const ToolSchemaEntry* schema = nullptr;
    bool ok = true;
    std::string reject_reason;

    void add(const std::string& key, const std::string& raw, bool strip_newlines = true) {
        std::string val = raw;
        if (strip_newlines) {
            if (!val.empty() && val.front() == '\n') val.erase(0, 1);
            if (!val.empty() && val.back() == '\n') val.pop_back();
        }
        if (seen.count(key) && reg && reg->strict_mode) {
            ok = false;
            reject_reason = "duplicate_parameter:" + key;
            return;
        }
        std::string val_json;
        if (reg) {
            const ToolParamSchema* ps = reg->find_param(schema, key);
            if (!reg->coerce_raw_param(val, ps, val_json)) {
                ok = false;
                reject_reason = "schema_coercion_failed:" + key;
                return;
            }
        } else {
            val_json = jvalue_or_string(val);
        }
        if (seen.count(key)) {
            for (auto& e : kv) {
                if (e.first == key) { e.second = std::move(val_json); return; }
            }
        }
        seen.insert(key);
        kv.push_back({key, std::move(val_json)});
    }

    std::string finish() const {
        std::string out = "{";
        for (size_t i = 0; i < kv.size(); i++) {
            if (i) out += ",";
            out += jstr(kv[i].first) + ":" + kv[i].second;
        }
        out += "}";
        return out;
    }
};

bool xml_parameters(const std::string& body, size_t pos, std::string& out_args,
                    const ToolRegistry* reg = nullptr, const ToolSchemaEntry* schema = nullptr,
                    std::string* reject_reason = nullptr) {
    XmlArgAcc acc;
    acc.reg = reg;
    acc.schema = schema;
    size_t p = pos;
    const size_t fn_end = body.find("</function>", pos);
    const size_t scan_lim = fn_end == std::string::npos ? body.size() : fn_end;
    for (;;) {
        p = body.find("<parameter", p);
        if (p == std::string::npos || p >= scan_lim) break;
        const char nxt = p + 10 < body.size() ? body[p + 10] : '\0';
        if (nxt != '=' && nxt != '>' && !json_ws(nxt) && nxt != ' ') { p += 10; continue; }
        size_t pe = body.find('>', p);
        if (pe == std::string::npos) break;
        std::string hdr = trim_ws(body.substr(p + 10, pe - p - 10));
        std::string key;
        if (!hdr.empty() && hdr.front() == '=') {
            key = trim_ws(hdr.substr(1));
        } else {
            size_t eq = hdr.find('=');
            if (eq != std::string::npos) key = trim_ws(hdr.substr(eq + 1));
        }
        if (key.size() >= 2 && (key.front() == '"' || key.front() == '\'')) {
            char q = key.front();
            size_t e = key.find(q, 1);
            key = e == std::string::npos ? key.substr(1) : key.substr(1, e - 1);
        }
        if (key.empty()) { p = pe + 1; continue; }
        const size_t close_p = body.find("</parameter>", pe + 1);
        const size_t nxt_p = body.find("<parameter", pe + 1);
        const size_t fin = body.find("</function>", pe + 1);
        const size_t bound = std::min(nxt_p == std::string::npos ? body.size() : nxt_p,
                                      fin == std::string::npos ? body.size() : fin);
        if (close_p != std::string::npos && close_p <= bound) {
            acc.add(key, body.substr(pe + 1, close_p - pe - 1));
            if (!acc.ok) break;
            p = close_p + 12;
        } else {
            std::string val = body.substr(pe + 1, bound - pe - 1);
            if (nxt_p != std::string::npos && bound == nxt_p) val = trim_ws(val);
            acc.add(key, val);
            if (!acc.ok) break;
            p = bound;
            if (fin != std::string::npos && bound == fin) break;
            if (bound >= body.size()) break;
        }
    }
    if (!acc.ok) {
        if (reject_reason) *reject_reason = acc.reject_reason;
        return false;
    }
    if (acc.kv.empty()) return false;
    out_args = acc.finish();
    return true;
}

bool xml_named_params(const std::string& body, size_t pos, std::string& out_args,
                      const ToolRegistry* reg = nullptr, const ToolSchemaEntry* schema = nullptr,
                      std::string* reject_reason = nullptr) {
    auto undata = [](std::string v) {
        const size_t b = v.find("<![CDATA[");
        if (b != std::string::npos) {
            const size_t e = v.rfind("]]>");
            if (e != std::string::npos && e > b) {
                v = v.substr(b + 9, e - b - 9);
                static const std::string kSplit = "]]]]><![CDATA[>";
                size_t sp = 0;
                while ((sp = v.find(kSplit, sp)) != std::string::npos) {
                    v.replace(sp, kSplit.size(), "]]>");
                    sp += 3;
                }
            }
        }
        return v;
    };
    XmlArgAcc acc;
    acc.reg = reg;
    acc.schema = schema;
    size_t p = pos;
    const size_t fn_end = body.find("</function>", pos);
    const size_t scan_lim = fn_end == std::string::npos ? body.size() : fn_end;
    for (;;) {
        p = body.find("<param", p);
        if (p == std::string::npos || p >= scan_lim) break;
        const char nxt = p + 6 < body.size() ? body[p + 6] : '\0';
        if (nxt != '>' && nxt != '=' && nxt != ' ' && nxt != '\t' && nxt != '\r' && nxt != '\n') {
            p += 6;
            continue;
        }
        size_t pe = body.find('>', p);
        if (pe == std::string::npos) break;
        std::string hdr = trim_ws(body.substr(p + 6, pe - p - 6));
        std::string key;
        if (!hdr.empty() && hdr.front() == '=') {
            key = trim_ws(hdr.substr(1));
        } else {
            size_t np = hdr.find("name");
            size_t eq = np == std::string::npos ? std::string::npos : hdr.find('=', np);
            if (eq != std::string::npos) key = trim_ws(hdr.substr(eq + 1));
        }
        if (key.size() >= 2 && (key.front() == '"' || key.front() == '\'')) {
            char q = key.front();
            size_t e = key.find(q, 1);
            key = e == std::string::npos ? key.substr(1) : key.substr(1, e - 1);
        }
        if (key.empty()) { p = pe + 1; continue; }
        size_t end = body.find("</param>", pe + 1);
        if (end == std::string::npos) {
            size_t nxt_p = body.find("<param", pe + 1);
            size_t fin = body.find("</function>", pe + 1);
            end = std::min(nxt_p == std::string::npos ? body.size() : nxt_p,
                           fin == std::string::npos ? body.size() : fin);
            acc.add(key, undata(body.substr(pe + 1, end - pe - 1)), false);
            break;
        }
        acc.add(key, undata(body.substr(pe + 1, end - pe - 1)), false);
        if (!acc.ok) break;
        p = end + 8;
    }
    if (!acc.ok) {
        if (reject_reason) *reject_reason = acc.reject_reason;
        return false;
    }
    if (acc.kv.empty()) return false;
    out_args = acc.finish();
    return true;
}

bool xml_plain_tags(const std::string& body, size_t pos, std::string& out_args,
                    const ToolRegistry* reg = nullptr, const ToolSchemaEntry* schema = nullptr,
                    std::string* reject_reason = nullptr) {
    XmlArgAcc acc;
    acc.reg = reg;
    acc.schema = schema;
    size_t i = pos;
    while (i < body.size()) {
        i = body.find('<', i);
        if (i == std::string::npos) break;
        if (i + 1 < body.size() && (body[i + 1] == '/' || body[i + 1] == '!' || body[i + 1] == '?')) {
            i++;
            continue;
        }
        size_t gt = body.find('>', i);
        if (gt == std::string::npos) break;
        std::string tag = trim_ws(body.substr(i + 1, gt - i - 1));
        if (tag.empty() || tag.find_first_of(" \t\r\n=") != std::string::npos) { i = gt + 1; continue; }
        std::string close = "</" + tag + ">";
        size_t ce = body.find(close, gt + 1);
        if (ce == std::string::npos) { i = gt + 1; continue; }
        if (!is_structural_tag(tag)) {
            acc.add(tag, body.substr(gt + 1, ce - gt - 1));
            if (!acc.ok) break;
        }
        i = ce + close.size();
    }
    if (!acc.ok) {
        if (reject_reason) *reject_reason = acc.reject_reason;
        return false;
    }
    if (acc.kv.empty()) return false;
    out_args = acc.finish();
    return true;
}

// ---- streaming JSON tool-call detection ---------------------------------

bool is_ws(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

bool ieq(const std::string& a, const std::string& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); i++) {
        char x = a[i], y = b[i];
        if (x >= 'A' && x <= 'Z') x = (char)(x - 'A' + 'a');
        if (y >= 'A' && y <= 'Z') y = (char)(y - 'A' + 'a');
        if (x != y) return false;
    }
    return true;
}

// case-insensitive: is `s` a prefix of `word`?
bool iprefix(const std::string& word, const std::string& s) {
    if (s.size() > word.size()) return false;
    for (size_t i = 0; i < s.size(); i++) {
        char x = word[i], y = s[i];
        if (x >= 'A' && x <= 'Z') x = (char)(x - 'A' + 'a');
        if (y >= 'A' && y <= 'Z') y = (char)(y - 'A' + 'a');
        if (x != y) return false;
    }
    return true;
}

// Offset just past the '}' matching the '{' at `start`, or npos if the object
// is not closed yet. Tracks double-quoted strings and escapes so braces inside
// string values do not affect nesting; JSON has no single-quote strings.
size_t json_object_end(const std::string& s, size_t start) {
    int depth = 0;
    bool in_str = false, esc = false;
    for (size_t i = start; i < s.size(); i++) {
        const char c = s[i];
        if (in_str) {
            if (esc) esc = false;
            else if (c == '\\') esc = true;
            else if (c == '"') in_str = false;
            continue;
        }
        if (c == '"') { in_str = true; continue; }
        if (c == '{') depth++;
        else if (c == '}') { if (--depth == 0) return i + 1; }
    }
    return std::string::npos;
}

// A "```" fence whose info string is empty or json and whose body starts with
// '{'. Sets `obj` to that brace. `pending` when the buffer ends before the
// info string / first body byte is known.
bool fence_body_start(const std::string& s, size_t f, size_t& obj, bool& pending) {
    pending = false;
    const size_t after = f + 3;
    const size_t nl = s.find('\n', after);
    const size_t line_end = nl == std::string::npos ? s.size() : nl;
    const size_t brace = s.find('{', after);
    if (brace != std::string::npos && brace < line_end) {
        const std::string info = trim_ws(s.substr(after, brace - after));
        if (info.empty() || ieq(info, "json")) { obj = brace; return true; }
        return false;
    }
    if (nl == std::string::npos) {
        const std::string info = trim_ws(s.substr(after));
        if (info.empty() || iprefix("json", info)) pending = true;
        return false;
    }
    const std::string info = trim_ws(s.substr(after, nl - after));
    if (!(info.empty() || ieq(info, "json"))) return false;
    size_t j = nl + 1;
    while (j < s.size() && is_ws(s[j])) j++;
    if (j >= s.size()) { pending = true; return false; }
    if (s[j] != '{') return false;
    obj = j;
    return true;
}

// Strict gate: only a non-empty call name plus an arguments/parameters/args/
// input key makes a JSON object a call. A plain {"name":"Alice","age":3} in
// prose must stay text, so the flattened-arguments fallback is not enough here.
bool object_is_json_tool_call(const std::string& obj, ToolCallOut& tc) {
    JV v;
    if (!parse_json_object(obj, v)) return false;
    const JV* src = &v;
    if (const JV* f = v.get("function"); f && f->type == JV::OBJ) src = f;
    const JV* n = first_of(*src, {"name", "tool", "tool_name"});
    if (!n && src != &v) n = first_of(v, {"name", "tool", "tool_name"});
    if (!n || trim_ws(n->s()).empty()) return false;
    static const char* kArgKeys[] = {"arguments", "parameters", "args", "input"};
    bool has = false;
    for (const char* k : kArgKeys)
        if (src->get(k) || v.get(k)) { has = true; break; }
    if (!has) return false;
    return parse_tool_call(obj, tc);
}

} // namespace

JsonToolScan scan_json_tool_call(const std::string& s, bool final) {
    JsonToolScan r;
    // earliest JSON code fence
    size_t fence = std::string::npos, fence_obj = std::string::npos;
    bool fence_pending = false;
    for (size_t f = s.find("```"); f != std::string::npos; f = s.find("```", f + 3)) {
        size_t obj = 0;
        bool pend = false;
        if (fence_body_start(s, f, obj, pend)) { fence = f; fence_obj = obj; break; }
        if (pend) { fence = f; fence_pending = true; break; }
    }
    // earliest plausible bare '{': the next non-space byte is a JSON key quote,
    // or we are at the end of the buffer and cannot decide yet.
    size_t brace = std::string::npos;
    for (size_t i = s.find('{'); i != std::string::npos; i = s.find('{', i + 1)) {
        size_t j = i + 1;
        while (j < s.size() && is_ws(s[j])) j++;
        if (j >= s.size()) { brace = i; break; }
        if (s[j] == '"') { brace = i; break; }
    }
    const bool use_fence =
        fence != std::string::npos && (brace == std::string::npos || fence <= brace);
    if (!use_fence) {
        if (brace == std::string::npos) return r;
        r.start = brace;
        const size_t end = json_object_end(s, brace);
        if (end == std::string::npos) {
            if (!final) { r.pending = true; return r; }
            r.end = s.size();
            ToolCallOut tc;
            if (object_is_json_tool_call(s.substr(brace), tc)) { r.is_call = true; r.call = tc; }
            return r;
        }
        r.end = end;
        ToolCallOut tc;
        if (object_is_json_tool_call(s.substr(brace, end - brace), tc)) { r.is_call = true; r.call = tc; }
        return r;
    }
    r.start = fence;
    if (fence_pending) { r.pending = true; return r; }
    const size_t end = json_object_end(s, fence_obj);
    if (end == std::string::npos) {
        if (!final) { r.pending = true; return r; }
        r.end = s.size();
        return r; // no complete object: stays text
    }
    size_t k = end;
    while (k < s.size() && is_ws(s[k])) k++;
    if (s.compare(k, 3, "```") == 0) {
        r.end = k + 3;
    } else if (k >= s.size() && !final) {
        // object complete but the closing fence may still arrive: hold so the
        // trailing backticks are not leaked as text or a second call
        r.end = end;
        r.pending = true;
        return r;
    } else {
        r.end = end;
    }
    ToolCallOut tc;
    if (object_is_json_tool_call(s.substr(fence_obj, end - fence_obj), tc)) {
        r.is_call = true;
        r.call = tc;
    }
    return r;
}

bool parse_xml_tool_call(const std::string& body, ToolCallOut& out) {
    size_t pos = 0;
    out.name = xml_function_name(body, pos);
    if (out.name.empty()) return false;
    out.arguments = "{}";
    if (xml_parameters(body, pos, out.arguments)) return true;
    // MiniCPM5 uses <param name="k">v</param> instead of <parameter=k>.
    if (xml_named_params(body, pos, out.arguments)) return true;
    // <function=name>{"key": ...}</function>
    size_t fin = body.find("</function>", pos);
    std::string inner = body.substr(pos, fin == std::string::npos ? std::string::npos : fin - pos);
    JV v;
    if (parse_json_object(inner, v)) {
        out.arguments = jv_json(v);
        return true;
    }
    if (xml_plain_tags(body, pos, out.arguments)) return true;
    // Name found but nothing we could turn into arguments. Returning "{}" here
    // used to hand clients a tool call with every required field undefined;
    // fail instead so the caller can show the raw text and the model retries.
    if (!trim_ws(inner).empty()) return false;
    out.arguments = "{}";
    return true;
}

// Qwen3 dense: <tool_call>{"name": "...", "arguments": {...}}</tool_call>
// Also accepts the variants models actually produce: "parameters"/"args"/"input"
// instead of "arguments", arguments as a JSON string, code fences, trailing
// commas, literal newlines inside strings, and flattened argument keys.
bool parse_json_tool_call(const std::string& body, ToolCallOut& out) {
    JV v;
    if (!parse_json_object(body, v)) return false;
    const JV* src = &v;
    if (const JV* f = v.get("function"); f && f->type == JV::OBJ) src = f;

    const JV* n = first_of(*src, {"name", "tool", "tool_name"});
    if (!n && src != &v) n = first_of(v, {"name", "tool", "tool_name"});
    if (!n || n->s().empty()) return false;
    out.name = n->s();
    out.arguments = "{}";

    static const char* kArgKeys[] = {"arguments", "parameters", "args", "input", "tool_input", "params"};
    const JV* a = nullptr;
    for (const char* k : kArgKeys)
        if ((a = src->get(k))) break;
    if (!a && src != &v)
        for (const char* k : kArgKeys)
            if ((a = v.get(k))) break;

    if (a) {
        if (a->type == JV::OBJ || a->type == JV::ARR) {
            out.arguments = jv_json(*a);
            return true;
        }
        if (a->type == JV::STR) {
            std::string s = strip_code_fence(a->str);
            if (trim_ws(s).empty() || trim_ws(s) == "{}") return true;
            JV p;
            if (parse_json_object(s, p)) {
                out.arguments = jv_json(p);
                return true;
            }
            // An unparsable arguments string must not become an empty call.
            return false;
        }
        if (a->type == JV::NUL) return true;
    }

    // Flattened: {"name": "x", "path": "...", "content": "..."}
    JV flat;
    flat.type = JV::OBJ;
    for (const auto& kv : src->obj) {
        if (kv.first == "name" || kv.first == "tool" || kv.first == "tool_name" || kv.first == "type" ||
            kv.first == "id" || kv.first == "function")
            continue;
        bool is_arg_key = false;
        for (const char* k : kArgKeys)
            if (kv.first == k) { is_arg_key = true; break; }
        if (is_arg_key) continue;
        flat.obj.push_back(kv);
    }
    if (!flat.obj.empty()) {
        out.arguments = jv_json(flat);
        return true;
    }
    return true;
}

bool parse_tool_call(const std::string& body, ToolCallOut& out) {
    out = ToolCallOut{};
    const std::string t = trim_ws(body);
    bool ok = false;
    if (!t.empty() && (t[0] == '{' || t[0] == '`'))
        ok = parse_json_tool_call(t, out);
    else
        ok = parse_xml_tool_call(body, out) || parse_json_tool_call(t, out);
    if (!ok) return false;
    // A call with a missing/blank name is not a call: the XML parser used to
    // return the raw quoted name, so <function name=" "> reached the client as
    // an empty-name tool call and swallowed the rest of the answer.
    out.name = trim_ws(out.name);
    if (out.name.empty()) return false;
    for (unsigned char c : out.name)
        if (c <= ' ' || c == 0x7f) return false;
    if (out.arguments.empty()) return false;
    return true;
}

bool parse_tool_call_schema(const std::string& body, const ToolRegistry& reg, ToolCallOut& out,
                            std::string* reject_reason) {
    out = ToolCallOut{};
    const std::string t = trim_ws(body);
    bool parsed = false;

    auto try_xml_schema = [&]() -> bool {
        size_t pos = 0;
        std::string raw_name = xml_function_name(body, pos);
        if (raw_name.empty()) return false;
        const ToolSchemaEntry* schema = reg.resolve(raw_name);
        out.name = raw_name;
        out.arguments = "{}";
        std::string xml_err;
        if (xml_parameters(body, pos, out.arguments, &reg, schema, &xml_err)) return true;
        if (!xml_err.empty()) { if (reject_reason) *reject_reason = xml_err; return false; }
        if (xml_named_params(body, pos, out.arguments, &reg, schema, &xml_err)) return true;
        if (!xml_err.empty()) { if (reject_reason) *reject_reason = xml_err; return false; }
        size_t fin = body.find("</function>", pos);
        std::string inner = body.substr(pos, fin == std::string::npos ? std::string::npos : fin - pos);
        JV v;
        if (parse_json_object(inner, v)) {
            out.arguments = jv_json(v);
            return true;
        }
        if (xml_plain_tags(body, pos, out.arguments, &reg, schema, &xml_err)) return true;
        if (!xml_err.empty()) { if (reject_reason) *reject_reason = xml_err; return false; }
        if (!trim_ws(inner).empty()) return false;
        out.arguments = "{}";
        return true;
    };

    if (!t.empty() && (t[0] == '{' || t[0] == '`')) {
        parsed = parse_json_tool_call(t, out);
    } else {
        parsed = try_xml_schema();
        if (!parsed && (!reject_reason || reject_reason->empty())) {
            parsed = parse_json_tool_call(t, out);
        }
    }
    if (!parsed) return false;
    return reg.normalize_call(out, "", reject_reason);
}

bool parse_tool_calls_schema(const std::string& body, const ToolRegistry& reg,
                             std::vector<ToolCallOut>& out,
                             std::string* reject_reason) {
    const size_t before = out.size();
    const std::string t = trim_ws(body);
    if (t.empty()) return false;

    auto find_fn_open_at = [&](size_t from) -> size_t {
        size_t pos = from;
        while ((pos = body.find("<function", pos)) != std::string::npos) {
            const size_t j = pos + 9;
            if (j < body.size()) {
                const char c = body[j];
                if (c == '=' || c == ' ' || c == '>' || c == '\t' || c == '\r' || c == '\n')
                    return pos;
            }
            pos += 9;
        }
        return std::string::npos;
    };

    const size_t first_fn = find_fn_open_at(0);
    if (first_fn != std::string::npos) {
        size_t cur = first_fn;
        while (cur != std::string::npos) {
            const size_t close_fn = body.find("</function>", cur + 9);
            const size_t next_fn = find_fn_open_at(cur + 9);
            size_t seg_end = body.size();
            size_t next_cur = std::string::npos;
            if (close_fn != std::string::npos &&
                (next_fn == std::string::npos || close_fn < next_fn)) {
                seg_end = close_fn + 11;
                next_cur = find_fn_open_at(seg_end);
            } else if (next_fn != std::string::npos) {
                seg_end = next_fn;
                next_cur = next_fn;
            }
            ToolCallOut tc;
            std::string why;
            if (parse_tool_call_schema(body.substr(cur, seg_end - cur), reg, tc, &why))
                out.push_back(std::move(tc));
            else if (reject_reason && reject_reason->empty() && !why.empty())
                *reject_reason = why;
            cur = next_cur;
        }
        return out.size() > before;
    }

    if (t.front() == '[') {
        JV arr;
        if (json_parse_full(t, arr) && arr.type == JV::ARR) {
            for (const JV& item : arr.arr) {
                if (item.type != JV::OBJ) continue;
                ToolCallOut tc;
                if (parse_tool_call_schema(jv_json(item), reg, tc, reject_reason))
                    out.push_back(std::move(tc));
            }
            if (out.size() > before) return true;
        }
    }

    ToolCallOut single;
    if (parse_tool_call_schema(body, reg, single, reject_reason)) {
        out.push_back(std::move(single));
        return true;
    }
    return false;
}

// Inkling: <|message_model|>{name}<|content_invoke_tool_json|>{"name":..,"args":{..}}.
// The control markers are hidden by decode_stream(), so the visible tail can be
// "get_weather{"name":"get_weather","args":{...}}"; accept the optional bare
// function-name prefix. Arguments must be a JSON object; malformed input fails
// instead of becoming an empty call.
bool parse_inkling_tool_call(const std::string& body, ToolCallOut& out) {
    const std::string t = trim_ws(body);
    const size_t b = t.find('{');
    if (b == std::string::npos) return false;
    const std::string prefix = trim_ws(t.substr(0, b));
    for (unsigned char c : prefix)
        if (!(isalnum(c) || c == '_' || c == '-' || c == '.' || c == ':')) return false;
    const size_t e = t.rfind('}');
    if (e == std::string::npos || e < b) return false;
    const std::string json = t.substr(b, e - b + 1);
    if (!parse_json_tool_call(json, out)) return false;
    if (out.name.empty()) return false;
    if (!prefix.empty() && prefix != out.name) return false;
    JV args;
    if (!json_parse_full(out.arguments, args) || args.type != JV::OBJ) return false;
    return true;
}

// The two tool syntaxes of the Qwen3 family (see the models' chat templates).
std::string render_tools_xml(const std::vector<ToolSpec>& tools) {
    static const char* kInstr =
        "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
        "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
        "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n"
        "</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the "
        "specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> "
        "XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function "
        "call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, "
        "answer the question like normal with your current knowledge and do not tell the user about function calls\n"
        "</IMPORTANT>";
    std::string o = "\n\n# Tools\n\nYou have access to the following functions:\n\n<tools>";
    for (const auto& t : tools) {
        o += "\n<function>\n<name>" + t.name + "</name>";
        if (!t.desc.empty()) o += "\n<description>" + trim_ws(t.desc) + "</description>";
        o += "\n<parameters>";
        JV p;
        if (!t.params.empty() && json_parse_full(t.params, p) && p.type == JV::OBJ) {
            if (const JV* props = p.get("properties"); props && props->type == JV::OBJ) {
                for (const auto& kv : props->obj) {
                    o += "\n<parameter>\n<name>" + kv.first + "</name>";
                    if (const JV* ty = kv.second.get("type"))
                        o += "\n<type>" + jv_type_str(*ty) + "</type>";
                    if (const JV* d = kv.second.get("description"))
                        o += "\n<description>" + trim_ws(d->s()) + "</description>";
                    for (const auto& ek : kv.second.obj) {
                        if (ek.first == "name" || ek.first == "type" || ek.first == "description") continue;
                        o += "\n<" + ek.first + ">" +
                             (ek.second.type == JV::STR ? ek.second.str : jv_json(ek.second)) + "</" + ek.first +
                             ">";
                    }
                    o += "\n</parameter>";
                }
            }
            for (const auto& ek : p.obj) {
                if (ek.first == "type" || ek.first == "properties") continue;
                o += "\n<" + ek.first + ">" +
                     (ek.second.type == JV::STR ? ek.second.str : jv_json(ek.second)) + "</" + ek.first + ">";
            }
        }
        o += "\n</parameters>\n</function>";
    }
    o += "\n</tools>";
    o += kInstr;
    return o;
}

std::string render_tools_json(const std::vector<ToolSpec>& tools) {
    std::string o =
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n<tools>";
    for (const auto& t : tools) {
        o += "\n{\"type\":\"function\",\"function\":{\"name\":" + jstr(t.name);
        if (!t.desc.empty()) o += ",\"description\":" + jstr(t.desc);
        if (!t.params.empty()) o += ",\"parameters\":" + t.params;
        o += "}}";
    }
    o += "\n</tools>\n\nFor each function call, return a json object with function name and arguments within "
         "<tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": "
         "<args-json-object>}\n</tool_call>\n";
    // Small models answer file requests in prose instead of calling the tool.
    // One hard rule + one compact example (only when ws_write is offered).
    for (const auto& t : tools) {
        if (t.name == "ws_write") {
            o += "Hard rule: when the user asks you to create or change files, call ws_write in this turn with a "
                 "relative path and the full content. Do not paste file contents in chat.\n"
                 "Example: <tool_call>{\"name\":\"ws_write\",\"arguments\":{\"path\":\"index.html\","
                 "\"content\":\"<!doctype html><h1>Hello</h1>\"}}</tool_call>\n";
            break;
        }
    }
    o += "<|im_end|>\n";
    return o;
}

std::string render_tools_plain_block(const std::string& sys, const std::vector<ToolSpec>& tools) {
    std::string o = trim_ws(sys);
    if (!tools.empty()) {
        if (!o.empty()) o += "\n\n";
        std::string tb = render_tools_json(tools);
        const std::string tail = "<|im_end|>\n";
        if (tb.size() >= tail.size() &&
            tb.compare(tb.size() - tail.size(), tail.size(), tail) == 0) {
            tb.resize(tb.size() - tail.size());
        }
        o += trim_ws(tb);
    }
    return o;
}

std::string system_block_with_tools(const std::string& sys, const std::vector<ToolSpec>& tools, bool xml) {
    if (xml) {
        std::string o = "<|im_start|>system\n";
        o += sys.empty() ? std::string("You are Qwen, a helpful AI assistant that can interact with a computer to "
                                      "solve tasks.")
                         : sys;
        o += render_tools_xml(tools);
        // Small models answer file requests in prose instead of calling the
        // tool. One hard rule + one compact example (only when ws_write is
        // offered).
        for (const auto& t : tools) {
            if (t.name == "ws_write") {
                o += "\n\nHard rule: when the user asks you to create or change files, call ws_write in this "
                     "turn with a relative path and the full content. Do not paste file contents in chat.\n"
                     "Example: <tool_call>\n<function=ws_write>\n<parameter=path>\nindex.html\n</parameter>\n"
                     "<parameter=content>\n<!doctype html><h1>Hello</h1>\n</parameter>\n</function>\n</tool_call>";
                break;
            }
        }
        return o + "<|im_end|>\n";
    }
    std::string o = "<|im_start|>system\n";
    if (!sys.empty()) o += sys + "\n\n";
    return o + render_tools_json(tools); // ends with <|im_end|>\n
}

std::string system_block_qwen35moe(const std::string& sys, const std::vector<ToolSpec>& tools) {
    std::string o =
        "<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>";
    for (const auto& t : tools) {
        o += "\n";
        if (!t.raw.empty()) { o += t.raw; continue; }
        // fallback (client dict not captured): same HF-sorted shape
        o += "{\"function\": {";
        bool first = true;
        auto add = [&](const char* k, const std::string& val) {
            if (!first) o += ", ";
            first = false;
            jstr_hf(k, o);
            o += ": ";
            o += val;
        };
        if (!t.desc.empty()) {
            std::string s; jstr_hf(t.desc, s); add("description", s);
        }
        {
            std::string s; jstr_hf(t.name, s); add("name", s);
        }
        if (!t.params.empty()) {
            JV p;
            if (json_parse_full(t.params, p)) add("parameters", tojson_hf_str(p));
        }
        o += "}, \"type\": \"function\"}";
    }
    o += "\n</tools>";
    o +=
        "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
        "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
        "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n"
        "</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the "
        "specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> "
        "XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function "
        "call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, "
        "answer the question like normal with your current knowledge and do not tell the user about function calls\n"
        "</IMPORTANT>";
    // Workspace file tools: Qwen4 otherwise happily pastes whole files into
    // the chat ("snake.js:" + code) and nothing is ever written. Make the
    // ws_write path mandatory for file-creation requests in the same block.
    for (const auto& t : tools) {
        if (t.name == "ws_write") {
            o += "\n\nIf the user asks you to create or build files, a game, an app or a website, you MUST "
                 "create each file by calling ws_write right away with its relative path and full content. "
                 "Do not paste file contents into the chat and do not merely describe the files.";
            break;
        }
    }
    if (!sys.empty()) o += "\n\n" + trim_ws(sys);
    return o + "<|im_end|>\n";
}

std::string system_block_minicpm5(const std::string& sys, const std::vector<ToolSpec>& tools) {
    std::string defs =
        "# Tools\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>";
    for (const auto& t : tools) {
        defs += "\n";
        if (!t.raw.empty()) { defs += t.raw; continue; }
        // fallback (client dict not captured): same HF-sorted shape
        defs += "{\"function\": {";
        bool first = true;
        auto add = [&](const char* k, const std::string& val) {
            if (!first) defs += ", ";
            first = false;
            jstr_hf(k, defs);
            defs += ": ";
            defs += val;
        };
        if (!t.desc.empty()) {
            std::string s; jstr_hf(t.desc, s); add("description", s);
        }
        {
            std::string s; jstr_hf(t.name, s); add("name", s);
        }
        if (!t.params.empty()) {
            JV p;
            if (json_parse_full(t.params, p)) add("parameters", tojson_hf_str(p));
        }
        defs += "}, \"type\": \"function\"}";
    }
    defs +=
        "\n</tools>\n\nTool usage guidelines:\n"
        "- You may call zero or more functions. If no function calls are needed, just answer normally "
        "and do not include any <function ... </function>.\n"
        "- When calling a function, return an XML object within <function ... </function> using:\n"
        "<function name=\"function-name\"><param name=\"param-name\">param-value</param></function>\n"
        "- param-value may be multi-line. If it contains <, & or newline characters, wrap it in a "
        "CDATA block: <param name=\"param-name\"><![CDATA[...multi-line value...]]></param>";
    std::string o = "<|im_start|>system\n";
    if (!sys.empty()) o += sys + "\n\n";
    o += defs;
    return o + "<|im_end|>\n";
}

// MiniCPM5 assistant history: <function name="x"><param name="k">v</param></function>
std::string render_assistant_tool_calls_minicpm5(const JV& tcs) {
    if (tcs.type != JV::ARR) return {};
    std::string o;
    bool first_call = true;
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
        if (!first_call) o += "\n";
        first_call = false;
        o += "<function name=\"" + nm->s() + "\">";
        for (const auto& kv : args.obj) {
            const std::string val = kv.second.type == JV::STR ? kv.second.str : jv_json(kv.second);
            o += "<param name=\"" + kv.first + "\">";
            if (val.find('<') != std::string::npos || val.find('&') != std::string::npos ||
                val.find('\n') != std::string::npos || val.find("]]>") != std::string::npos) {
                std::string safe = val;
                size_t sp = 0;
                while ((sp = safe.find("]]>", sp)) != std::string::npos) {
                    safe.replace(sp, 3, "]]]]><![CDATA[>");
                    sp += 15;
                }
                o += "<![CDATA[" + safe + "]]>";
            }
            else
                o += val;
            o += "</param>";
        }
        o += "</function>";
    }
    return o;
}

// Re-render an assistant message's tool_calls for the prompt history.
std::string render_assistant_tool_calls(const JV& tcs, bool xml) {
    std::string o;
    if (tcs.type != JV::ARR) return o;
    for (const auto& tc : tcs.arr) {
        const JV* fn = tc.get("function");
        if (!fn) fn = &tc;
        const JV* nm = fn->get("name");
        if (!nm) continue;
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
        if (xml) {
            o += "\n<tool_call>\n<function=" + nm->s() + ">\n";
            for (const auto& kv : args.obj)
                o += "<parameter=" + kv.first + ">\n" +
                     (kv.second.type == JV::STR ? kv.second.str : jv_json(kv.second)) + "\n</parameter>\n";
            o += "</function>\n</tool_call>";
        } else {
            o += "\n<tool_call>\n{\"name\": " + jstr(nm->s()) + ", \"arguments\": " + jv_json(args) +
                 "}\n</tool_call>";
        }
    }
    return o;
}

// ------------------------------------------------------------- model files

namespace {

// split on `sep` at the top level, ignoring separators inside quotes or brackets
std::vector<std::string> split_top(const std::string& s, char sep) {
    std::vector<std::string> out;
    int depth = 0;
    char q = 0;
    bool esc = false;
    std::string cur;
    for (char c : s) {
        if (q) {
            cur += c;
            if (esc) esc = false;
            else if (c == '\\') esc = true;
            else if (c == q) q = 0;
            continue;
        }
        if (c == '\'' || c == '"') { q = c; cur += c; continue; }
        if (c == '(' || c == '[' || c == '{') depth++;
        else if (c == ')' || c == ']' || c == '}') depth--;
        if (c == sep && depth == 0) {
            out.push_back(cur);
            cur.clear();
        } else {
            cur += c;
        }
    }
    if (!trim_ws(cur).empty()) out.push_back(cur);
    return out;
}

// find the top-level '=' of `key=value`
size_t find_top_eq(const std::string& s) {
    int depth = 0;
    char q = 0;
    bool esc = false;
    for (size_t i = 0; i < s.size(); i++) {
        char c = s[i];
        if (q) {
            if (esc) esc = false;
            else if (c == '\\') esc = true;
            else if (c == q) q = 0;
            continue;
        }
        if (c == '\'' || c == '"') { q = c; continue; }
        if (c == '(' || c == '[' || c == '{') depth++;
        else if (c == ')' || c == ']' || c == '}') depth--;
        else if (c == '=' && depth == 0) return i;
    }
    return std::string::npos;
}

// LFM's template renders a string argument as a single-quoted escaped literal;
// everything else (numbers, bools, dicts, lists) is JSON/to-string.
std::string lfm_value_json(const std::string& raw0) {
    const std::string raw = trim_ws(raw0);
    if (raw.empty()) return "null";
    if (raw.front() == '\'') {
        std::string s;
        for (size_t i = 1; i < raw.size(); i++) {
            char c = raw[i];
            if (c == '\\' && i + 1 < raw.size()) {
                char n = raw[++i];
                if (n == 'n') s += '\n';
                else if (n == 'r') s += '\r';
                else if (n == 't') s += '\t';
                else s += n;
            } else if (c == '\'') {
                break;
            } else {
                s += c;
            }
        }
        return jstr(s);
    }
    if (raw.front() == '"' || raw.front() == '[' || raw.front() == '{') {
        JV v;
        if (json_parse_full(raw, v)) return jv_json(v);
    }
    if (raw == "true" || raw == "True") return "true";
    if (raw == "false" || raw == "False") return "false";
    if (raw == "null" || raw == "None") return "null";
    char* end = nullptr;
    const double d = strtod(raw.c_str(), &end);
    if (end && end != raw.c_str() && *end == '\0') return raw; // keep the literal
    (void)d;
    return jstr(raw); // bare word -> string
}

std::string lfm_arg_value(const JV& v) {
    if (v.type == JV::STR) {
        std::string s;
        for (char c : v.str) {
            if (c == '\\') s += "\\\\";
            else if (c == '\'') s += "\\'";
            else if (c == '\n') s += "\\n";
            else if (c == '\r') s += "\\r";
            else s += c;
        }
        return "'" + s + "'";
    }
    return jv_json(v);
}

} // namespace

bool looks_like_lfm_tool_body(const std::string& body) {
    const std::string t = trim_ws(body);
    if (t.empty()) return false;
    const size_t lp = t.find('(');
    if (lp == std::string::npos) return false;
    // a call name is a bare identifier (allow dots/dashes from MCP names)
    for (size_t i = 0; i < lp; i++) {
        const char c = t[i];
        if (!(isalnum((unsigned char)c) || c == '_' || c == '-' || c == '.' || c == ':')) return false;
    }
    return lp > 0;
}

bool parse_lfm_tool_call(const std::string& body, std::vector<ToolCallOut>& out) {
    std::string t = trim_ws(body);
    if (t.size() >= 2 && t.front() == '[' && t.back() == ']') t = t.substr(1, t.size() - 2);
    t = trim_ws(t);
    if (t.empty()) return false;
    if (t.front() == '{') { // JSON fallback (some models still emit the Qwen shape)
        ToolCallOut tc;
        if (!parse_tool_call(t, tc)) return false;
        out.push_back(tc);
        return true;
    }
    for (const auto& c : split_top(t, ',')) {
        const std::string cs = trim_ws(c);
        if (cs.empty()) continue;
        const size_t lp = cs.find('(');
        const size_t rp = cs.rfind(')');
        if (lp == std::string::npos || rp == std::string::npos || rp < lp) return false;
        ToolCallOut tc;
        tc.name = trim_ws(cs.substr(0, lp));
        if (tc.name.size() >= 2 && (tc.name.front() == '\'' || tc.name.front() == '"'))
            tc.name = tc.name.substr(1, tc.name.size() - 2);
        if (tc.name.empty()) return false;
        std::string args = "{";
        bool first = true;
        for (const auto& a : split_top(cs.substr(lp + 1, rp - lp - 1), ',')) {
            const std::string as = trim_ws(a);
            if (as.empty()) continue;
            const size_t eq = find_top_eq(as);
            if (eq == std::string::npos) return false; // no half-parsed calls with {}
            std::string key = trim_ws(as.substr(0, eq));
            if (key.size() >= 2 && (key.front() == '\'' || key.front() == '"'))
                key = key.substr(1, key.size() - 2);
            if (key.empty()) return false;
            if (!first) args += ",";
            first = false;
            args += jstr(key) + ":" + lfm_value_json(as.substr(eq + 1));
        }
        args += "}";
        tc.arguments = args;
        out.push_back(tc);
    }
    return !out.empty();
}

std::string render_assistant_tool_calls_lfm(const JV& tcs) {
    if (tcs.type != JV::ARR || tcs.arr.empty()) return {};
    std::string o = "<|tool_call_start|>[";
    bool first = true;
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
        if (!first) o += ", ";
        first = false;
        o += nm->s() + "(";
        bool f2 = true;
        for (const auto& kv : args.obj) {
            if (!f2) o += ", ";
            f2 = false;
            o += kv.first + "=" + lfm_arg_value(kv.second);
        }
        o += ")";
    }
    o += "]<|tool_call_end|>";
    return o;
}

std::string system_block_lfm(const std::string& sys, const std::vector<ToolSpec>& tools,
                             const char* instructions) {
    std::string body;
    if (instructions && *instructions) {
        body = std::string("CRITICAL INSTRUCTIONS (follow exactly):\n\n") + instructions;
        if (!trim_ws(sys).empty()) body += "\n\n" + trim_ws(sys);
    } else {
        body = trim_ws(sys);
    }
    if (!tools.empty()) {
        if (!body.empty()) body += "\n";
        body += "List of tools: [";
        bool first = true;
        for (const auto& t : tools) {
            if (!first) body += ", ";
            first = false;
            if (!t.raw.empty()) {
                body += t.raw;
            } else {
                body += "{\"function\": {";
                bool f2 = true;
                auto add = [&](const char* k, const std::string& val) {
                    if (!f2) body += ", ";
                    f2 = false;
                    jstr_hf(k, body);
                    body += ": ";
                    body += val;
                };
                if (!t.desc.empty()) {
                    std::string s; jstr_hf(t.desc, s); add("description", s);
                }
                { std::string s; jstr_hf(t.name, s); add("name", s); }
                if (!t.params.empty()) {
                    JV p;
                    if (json_parse_full(t.params, p)) add("parameters", tojson_hf_str(p));
                }
                body += "}, \"type\": \"function\"}";
            }
        }
        body += "]";
    }
    if (body.empty()) return {};
    return "<|im_start|>system\n" + body + "<|im_end|>\n";
}

} // namespace aul
