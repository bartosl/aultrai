// Generated module split from server.cpp (2026-10-31 refactor); edit as a normal module.
#include "server/json.h"
#include "common.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace aul {

struct JParser {
    const char* p = nullptr;
    const char* e = nullptr;

    void ws() {
        while (p < e && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) p++;
    }
    bool lit(const char* s) {
        size_t n = strlen(s);
        if ((size_t)(e - p) < n || strncmp(p, s, n) != 0) return false;
        p += n;
        return true;
    }
    static void put_utf8(std::string& o, uint32_t cp) { utf8_append(o, cp); }
    bool string(std::string& out) {
        if (p >= e || *p != '"') return false;
        p++;
        while (p < e && *p != '"') {
            if (*p == '\\') {
                p++;
                if (p >= e) return false;
                char c = *p++;
                switch (c) {
                    case '"': out += '"'; break;
                    case '\\': out += '\\'; break;
                    case '/': out += '/'; break;
                    case 'b': out += '\b'; break;
                    case 'f': out += '\f'; break;
                    case 'n': out += '\n'; break;
                    case 'r': out += '\r'; break;
                    case 't': out += '\t'; break;
                    case 'u': {
                        if (e - p < 4) return false;
                        char hex[5] = {p[0], p[1], p[2], p[3], 0};
                        uint32_t cp = (uint32_t)strtoul(hex, nullptr, 16);
                        p += 4;
                        if (cp >= 0xD800 && cp <= 0xDBFF && e - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                            char hex2[5] = {p[2], p[3], p[4], p[5], 0};
                            uint32_t lo = (uint32_t)strtoul(hex2, nullptr, 16);
                            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                                p += 6;
                            }
                        }
                        put_utf8(out, cp);
                        break;
                    }
                    default: return false;
                }
            } else {
                out += *p++;
            }
        }
        if (p >= e) return false;
        p++; // closing quote
        return true;
    }
    bool value(JV& v) {
        ws();
        if (p >= e) return false;
        switch (*p) {
            case '{': {
                v.type = JV::OBJ;
                p++;
                ws();
                if (p < e && *p == '}') { p++; return true; }
                for (;;) {
                    ws();
                    std::string k;
                    if (!string(k)) return false;
                    ws();
                    if (p >= e || *p != ':') return false;
                    p++;
                    JV cv;
                    if (!value(cv)) return false;
                    v.obj.emplace_back(std::move(k), std::move(cv));
                    ws();
                    if (p < e && *p == ',') { p++; continue; }
                    if (p < e && *p == '}') { p++; return true; }
                    return false;
                }
            }
            case '[': {
                v.type = JV::ARR;
                p++;
                ws();
                if (p < e && *p == ']') { p++; return true; }
                for (;;) {
                    JV cv;
                    if (!value(cv)) return false;
                    v.arr.push_back(std::move(cv));
                    ws();
                    if (p < e && *p == ',') { p++; continue; }
                    if (p < e && *p == ']') { p++; return true; }
                    return false;
                }
            }
            case '"': v.type = JV::STR; return string(v.str);
            case 't': v.type = JV::BOOL; v.b = true; return lit("true");
            case 'f': v.type = JV::BOOL; v.b = false; return lit("false");
            case 'n': v.type = JV::NUL; return lit("null");
            default: {
                char* end = nullptr;
                double d = strtod(p, &end);
                if (end == p) return false;
                v.type = JV::NUM;
                v.num = d;
                p = end;
                return true;
            }
        }
    }
};
std::string jesc(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (c < 0x20) {
                    char b[8];
                    snprintf(b, sizeof(b), "\\u%04x", c);
                    o += b;
                } else {
                    o += (char)c;
                }
        }
    }
    return o;
}

std::string jstr(const std::string& s) { return "\"" + jesc(s) + "\""; }

// Longest prefix of `s` that ends on a UTF-8 code point boundary. Byte-level BPE
// tokens frequently end in the middle of a multi-byte character; streaming those
// bytes raw makes the browser show U+FFFD, so the tail is held back until the
// next token completes it.
size_t utf8_safe_len(const std::string& s) {
    size_t n = s.size(), i = 0, last = 0;
    while (i < n) {
        const unsigned char c = (unsigned char)s[i];
        size_t len = c < 0x80 ? 1 : ((c >> 5) == 0x06 ? 2 : ((c >> 4) == 0x0E ? 3 : ((c >> 3) == 0x1E ? 4 : 0)));
        if (len == 0) { i++; last = i; continue; } // stray byte: pass it through
        if (i + len > n) break;                    // incomplete sequence: hold back
        i += len;
        last = i;
    }
    return last;
}

// Drop bytes that cannot form a valid UTF-8 sequence (stray continuation bytes
// from broken byte-level tokens). Keeps the page free of U+FFFD glyphs.
std::string utf8_clean(const std::string& s) {
    std::string o;
    o.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = (unsigned char)s[i];
        size_t len = c < 0x80 ? 1 : ((c >> 5) == 0x06 ? 2 : ((c >> 4) == 0x0E ? 3 : ((c >> 3) == 0x1E ? 4 : 0)));
        if (len == 0) { i++; continue; }
        if (i + len > s.size()) break;
        bool ok = true;
        for (size_t k = 1; k < len; k++)
            if (((unsigned char)s[i + k] >> 6) != 0x02) ok = false;
        if (!ok) { i++; continue; }
        o.append(s, i, len);
        i += len;
    }
    return o;
}

// ---------------------------------------------------------------- http client (tools)
bool json_parse(const std::string& text, JV& out) {
    JParser jp{text.data(), text.data() + text.size()};
    if (!jp.value(out)) return false;
    jp.ws();
    return true;
}

// same, but the whole string must be one value (no trailing garbage)
bool json_parse_full(const std::string& text, JV& out) {
    JParser jp{text.data(), text.data() + text.size()};
    if (!jp.value(out)) return false;
    jp.ws();
    return jp.p == jp.e;
}

std::string trim_ws(const std::string& s) {
    size_t b = 0, e = s.size();
    while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) b++;
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) e--;
    return s.substr(b, e - b);
}

// HF-transformers-compatible `tojson`: object keys sorted, ": " / ", "
// separators, ensure_ascii escapes. The official chat_template renders tools
// with `tool | tojson` and the model was TRAINED on those bytes - our compact
// key-order variant changes every token boundary of the 300+ token tool block
// and (measured 2026-10-30, Distill) collapses greedy decoding to ",".
void jstr_hf(const std::string& s, std::string& o) {
    o += '"';
    size_t i = 0, n = s.size();
    while (i < n) {
        unsigned char c = (unsigned char)s[i];
        if (c < 0x80) {
            switch (c) {
                case '"': o += "\\\""; break;
                case '\\': o += "\\\\"; break;
                case '\n': o += "\\n"; break;
                case '\r': o += "\\r"; break;
                case '\t': o += "\\t"; break;
                default:
                    if (c < 0x20 || c == 0x7f) {
                        char b[8];
                        snprintf(b, sizeof(b), "\\u%04x", c);
                        o += b;
                    } else {
                        o += (char)c;
                    }
            }
            i++;
            continue;
        }
        uint32_t cp = 0xFFFD;
        int len = 1;
        if ((c >> 5) == 0x6 && i + 1 < n) {
            cp = (uint32_t)(c & 0x1F) << 6 | ((unsigned char)s[i + 1] & 0x3F);
            len = 2;
        } else if ((c >> 4) == 0xE && i + 2 < n) {
            cp = (uint32_t)(c & 0x0F) << 12 | (uint32_t)((unsigned char)s[i + 1] & 0x3F) << 6 |
                 ((unsigned char)s[i + 2] & 0x3F);
            len = 3;
        } else if ((c >> 3) == 0x1E && i + 3 < n) {
            cp = (uint32_t)(c & 0x07) << 18 | (uint32_t)((unsigned char)s[i + 1] & 0x3F) << 12 |
                 (uint32_t)((unsigned char)s[i + 2] & 0x3F) << 6 |
                 ((unsigned char)s[i + 3] & 0x3F);
            len = 4;
        }
        if (cp < 0x10000) {
            char b[8];
            snprintf(b, sizeof(b), "\\u%04x", cp);
            o += b;
        } else {
            cp -= 0x10000;
            char b[14];
            snprintf(b, sizeof(b), "\\u%04x\\u%04x", 0xD800 + (cp >> 10), 0xDC00 + (cp & 0x3FF));
            o += b;
        }
        i += len;
    }
    o += '"';
}
void tojson_hf(const JV& v, std::string& o);
void tojson_hf(const JV& v, std::string& o) {
    switch (v.type) {
        case JV::NUL: o += "null"; break;
        case JV::BOOL: o += v.b ? "true" : "false"; break;
        case JV::NUM: {
            char b[40];
            if (v.num == (double)(long long)v.num)
                snprintf(b, sizeof(b), "%lld", (long long)v.num);
            else
                snprintf(b, sizeof(b), "%.15g", v.num);
            o += b;
            break;
        }
        case JV::STR: jstr_hf(v.str, o); break;
        case JV::ARR:
            o += "[";
            for (size_t i = 0; i < v.arr.size(); i++) {
                if (i) o += ", ";
                tojson_hf(v.arr[i], o);
            }
            o += "]";
            break;
        case JV::OBJ: {
            std::vector<const std::pair<std::string, JV>*> kv;
            for (const auto& p : v.obj) kv.push_back(&p);
            std::sort(kv.begin(), kv.end(),
                      [](const auto* a, const auto* b) { return a->first < b->first; });
            o += "{";
            for (size_t i = 0; i < kv.size(); i++) {
                if (i) o += ", ";
                jstr_hf(kv[i]->first, o);
                o += ": ";
                tojson_hf(kv[i]->second, o);
            }
            o += "}";
            break;
        }
    }
}
std::string tojson_hf_str(const JV& v) {
    std::string s;
    tojson_hf(v, s);
    return s;
}

// JSON value -> text (used to re-emit tool arguments and JSON schemas)
std::string jv_json(const JV& v) {
    switch (v.type) {
        case JV::NUL: return "null";
        case JV::BOOL: return v.b ? "true" : "false";
        case JV::NUM: {
            char b[40];
            snprintf(b, sizeof(b), "%.15g", v.num);
            return b;
        }
        case JV::STR: return jstr(v.str);
        case JV::ARR: {
            std::string o = "[";
            for (size_t i = 0; i < v.arr.size(); i++) {
                if (i) o += ",";
                o += jv_json(v.arr[i]);
            }
            return o + "]";
        }
        case JV::OBJ: {
            std::string o = "{";
            for (size_t i = 0; i < v.obj.size(); i++) {
                if (i) o += ",";
                o += jstr(v.obj[i].first) + ":" + jv_json(v.obj[i].second);
            }
            return o + "}";
        }
    }
    return "null";
}

std::string jv_type_str(const JV& v) {
    if (v.type == JV::STR) return v.str;
    if (v.type == JV::ARR) {
        std::string o;
        for (size_t i = 0; i < v.arr.size(); i++) {
            if (i) o += ",";
            o += v.arr[i].s();
        }
        return o;
    }
    return jv_json(v);
}

// ---------------------------------------------------------------- tool calls
std::string jvalue_or_string(const std::string& raw) {
    const std::string t = trim_ws(raw);
    if (!t.empty()) {
        const char c = t[0];
        const bool maybe = c == '{' || c == '[' || c == '"' || c == 't' || c == 'f' || c == 'n' || c == '-' ||
                           (c >= '0' && c <= '9');
        if (maybe) {
            JV v;
            if (json_parse_full(t, v)) return jv_json(v);
        }
    }
    return jstr(raw);
}

// Qwen3-Coder-Next: <function=name><parameter=k>v</parameter>...</function>
} // namespace aul
