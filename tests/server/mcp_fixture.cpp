// Minimal MCP stdio fixture server used by mcp_test.cpp. Speaks newline-delimited
// JSON-RPC 2.0 by default and LSP Content-Length framing with --lsp. Implements
// "echo" (returns text) and "env" (reads one environment variable), and exits on
// EOF. Build: CMake target aultrai_mcp_fixture.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

static bool g_lsp = false;

static bool read_exact(char* dst, size_t n) {
    size_t off = 0;
    while (off < n) {
        const size_t got = fread(dst + off, 1, n - off, stdin);
        if (got == 0) return false;
        off += got;
    }
    return true;
}

static bool read_line(std::string& out) {
    out.clear();
    int c = 0;
    while ((c = fgetc(stdin)) != EOF) {
        if (c == '\n') return true;
        out.push_back((char)c);
    }
    return false;
}

// Reads one message. Newline-delimited by default; --lsp accepts either
// framing on input.
static bool read_message(std::string& out) {
    if (!g_lsp) {
        for (;;) {
            if (!read_line(out)) return false;
            if (!out.empty() && out.back() == '\r') out.pop_back();
            if (!out.empty()) return true; // tolerate blank keep-alive lines
        }
    }
    // --lsp: emit Content-Length responses, but accept either request framing
    // (the client writes newline-delimited JSON).
    std::string first;
    for (;;) {
        if (!read_line(first)) return false;
        if (!first.empty() && first.back() == '\r') first.pop_back();
        if (!first.empty()) break;
    }
    if (first.rfind("Content-Length:", 0) != 0) {
        out = first;
        return true;
    }
    // Header block: the first line is Content-Length; consume the blank line.
    std::string line;
    for (;;) {
        if (!read_line(line)) return false;
        if (line.empty() || line == "\r") break;
    }
    size_t v = std::strlen("Content-Length:");
    while (v < first.size() && (first[v] == ' ' || first[v] == '\t')) v++;
    size_t len = 0;
    bool any = false;
    while (v < first.size() && first[v] >= '0' && first[v] <= '9') {
        len = len * 10 + (size_t)(first[v] - '0');
        v++;
        any = true;
    }
    if (!any || len > (16u << 20)) return false;
    out.resize(len);
    return len == 0 || read_exact(out.data(), len);
}

static void send_message(const std::string& body) {
    std::string f = body + "\n";
    if (g_lsp)
        f = "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
    fwrite(f.data(), 1, f.size(), stdout);
    fflush(stdout);
}

static std::string json_escape(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if ((unsigned char)c < 0x20) {
                    char b[8];
                    std::snprintf(b, sizeof(b), "\\u%04x", (unsigned)(unsigned char)c);
                    o += b;
                } else {
                    o.push_back(c);
                }
        }
    }
    return o;
}

static std::string unescape(const std::string& s) {
    std::string o;
    o.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (c != '\\') {
            o.push_back(c);
            continue;
        }
        if (++i >= s.size()) break;
        switch (s[i]) {
            case 'n': o += '\n'; break;
            case 't': o += '\t'; break;
            case 'r': o += '\r'; break;
            case '"': o += '"'; break;
            case '\\': o += '\\'; break;
            case '/': o += '/'; break;
            case 'b': o += '\b'; break;
            case 'f': o += '\f'; break;
            case 'u':
                if (i + 4 < s.size()) {
                    i += 4;
                    o += '?'; // ASCII-only fixture; non-ASCII is not exercised
                }
                break;
            default: o += s[i];
        }
    }
    return o;
}

// First string value for "key" anywhere in the message.
static bool string_member(const std::string& msg, const char* key, std::string& out) {
    const std::string pat = "\"" + std::string(key) + "\"";
    size_t p = msg.find(pat);
    if (p == std::string::npos) return false;
    p = msg.find(':', p + pat.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < msg.size() && (msg[p] == ' ' || msg[p] == '\t')) ++p;
    if (p >= msg.size() || msg[p] != '"') return false;
    ++p;
    std::string raw;
    while (p < msg.size()) {
        const char c = msg[p];
        if (c == '\\' && p + 1 < msg.size()) {
            raw.push_back(c);
            raw.push_back(msg[p + 1]);
            p += 2;
            continue;
        }
        if (c == '"') break;
        raw.push_back(c);
        ++p;
    }
    out = unescape(raw);
    return true;
}

// Raw id token (numeric or quoted string); "null" when absent.
static std::string id_of(const std::string& msg) {
    size_t p = msg.find("\"id\"");
    if (p == std::string::npos) return "null";
    p = msg.find(':', p + 4);
    if (p == std::string::npos) return "null";
    ++p;
    while (p < msg.size() && (msg[p] == ' ' || msg[p] == '\t')) ++p;
    if (p >= msg.size()) return "null";
    const size_t start = p;
    if (msg[p] == '"') {
        ++p;
        while (p < msg.size()) {
            if (msg[p] == '"' && msg[p - 1] != '\\') {
                ++p;
                break;
            }
            ++p;
        }
    } else {
        while (p < msg.size() && msg[p] != ',' && msg[p] != '}' && msg[p] != ' ' &&
               msg[p] != '\t' && msg[p] != '\r' && msg[p] != '\n')
            ++p;
    }
    if (p == start) return "null";
    return msg.substr(start, p - start);
}

static std::string text_result(const std::string& id, const std::string& text) {
    return "{\"jsonrpc\":\"2.0\",\"id\":" + id +
           ",\"result\":{\"content\":[{\"type\":\"text\",\"text\":\"" + json_escape(text) +
           "\"}]}}";
}

int main(int argc, char** argv) {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "--crash") == 0) return 2; // immediate exit
        if (std::strcmp(argv[i], "--lsp") == 0) g_lsp = true;
    }

    std::string msg;
    while (read_message(msg)) {
        std::string method;
        if (!string_member(msg, "method", method)) continue;
        if (method == "notifications/initialized") continue; // notification: no reply
        const std::string id = id_of(msg);

        if (method == "initialize") {
            send_message("{\"jsonrpc\":\"2.0\",\"id\":" + id +
                         ",\"result\":{\"protocolVersion\":\"2024-11-05\",\"capabilities\":{},"
                         "\"serverInfo\":{\"name\":\"fixture\",\"version\":\"0\"}}}");
        } else if (method == "tools/list") {
            send_message(
                "{\"jsonrpc\":\"2.0\",\"id\":" + id +
                ",\"result\":{\"tools\":["
                "{\"name\":\"echo\",\"description\":\"echo text\",\"inputSchema\":{\"type\":"
                "\"object\",\"properties\":{\"text\":{\"type\":\"string\"}},\"required\":["
                "\"text\"]}},"
                "{\"name\":\"env\",\"description\":\"read an env variable\",\"inputSchema\":{"
                "\"type\":\"object\",\"properties\":{\"var\":{\"type\":\"string\"}},"
                "\"required\":[\"var\"]}}]}}");
        } else if (method == "tools/call") {
            std::string name;
            string_member(msg, "name", name);
            if (name == "echo") {
                std::string text;
                string_member(msg, "text", text);
                send_message(text_result(id, text));
            } else if (name == "env") {
                std::string var;
                string_member(msg, "var", var);
                std::string v;
                if (!var.empty()) {
                    const char* e = std::getenv(var.c_str());
                    if (e) v = e;
                }
                send_message(text_result(id, v));
            } else {
                send_message("{\"jsonrpc\":\"2.0\",\"id\":" + id +
                             ",\"error\":{\"code\":-32602,\"message\":\"unknown tool\"}}");
            }
        } else {
            send_message("{\"jsonrpc\":\"2.0\",\"id\":" + id +
                         ",\"error\":{\"code\":-32601,\"message\":\"method not found\"}}");
        }
        msg.clear();
    }
    return 0;
}
