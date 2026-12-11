// Minimal MCP stdio fixture server used by mcp_test.cpp. Speaks
// Content-Length framed JSON-RPC 2.0 on stdin/stdout, implements one "echo"
// tool, and exits on EOF. Build: CMake target aultrai_mcp_fixture.
#include <cstdio>
#include <cstring>
#include <string>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

static bool read_exact(char* dst, size_t n) {
    size_t off = 0;
    while (off < n) {
        const size_t got = fread(dst + off, 1, n - off, stdin);
        if (got == 0) return false;
        off += got;
    }
    return true;
}

// Reads one Content-Length frame. False on EOF/truncated header.
static bool read_frame(std::string& out) {
    std::string hdr;
    char c = 0;
    while (hdr.size() < 8192) {
        if (fread(&c, 1, 1, stdin) != 1) return false;
        hdr.push_back(c);
        if (hdr.size() >= 4 && hdr.compare(hdr.size() - 4, 4, "\r\n\r\n") == 0) break;
        if (hdr.size() >= 2 && hdr.compare(hdr.size() - 2, 2, "\n\n") == 0) break;
    }
    const size_t pos = hdr.find("Content-Length:");
    if (pos == std::string::npos) return false;
    size_t v = pos + std::strlen("Content-Length:");
    while (v < hdr.size() && (hdr[v] == ' ' || hdr[v] == '\t')) v++;
    size_t len = 0;
    bool any = false;
    while (v < hdr.size() && hdr[v] >= '0' && hdr[v] <= '9') {
        len = len * 10 + (size_t)(hdr[v] - '0');
        v++;
        any = true;
    }
    if (!any || len > (16u << 20)) return false;
    out.resize(len);
    return len == 0 || read_exact(out.data(), len);
}

static void send_frame(const std::string& body) {
    std::string f = "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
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

int main(int argc, char** argv) {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    if (argc > 1 && std::strcmp(argv[1], "--crash") == 0) return 2; // immediate exit

    std::string msg;
    while (read_frame(msg)) {
        std::string method;
        if (!string_member(msg, "method", method)) continue;
        if (method == "notifications/initialized") continue; // notification: no reply
        const std::string id = id_of(msg);

        if (method == "initialize") {
            send_frame("{\"jsonrpc\":\"2.0\",\"id\":" + id +
                       ",\"result\":{\"protocolVersion\":\"2024-11-05\",\"capabilities\":{},"
                       "\"serverInfo\":{\"name\":\"fixture\",\"version\":\"0\"}}}");
        } else if (method == "tools/list") {
            send_frame("{\"jsonrpc\":\"2.0\",\"id\":" + id +
                       ",\"result\":{\"tools\":[{\"name\":\"echo\",\"description\":\"echo text\","
                       "\"inputSchema\":{\"type\":\"object\",\"properties\":{\"text\":{\"type\":"
                       "\"string\"}},\"required\":[\"text\"]}}]}}");
        } else if (method == "tools/call") {
            std::string name, text;
            string_member(msg, "name", name);
            string_member(msg, "text", text);
            if (name == "echo") {
                send_frame("{\"jsonrpc\":\"2.0\",\"id\":" + id +
                           ",\"result\":{\"content\":[{\"type\":\"text\",\"text\":\"" +
                           json_escape(text) + "\"}]}}");
            } else {
                send_frame("{\"jsonrpc\":\"2.0\",\"id\":" + id +
                           ",\"error\":{\"code\":-32602,\"message\":\"unknown tool\"}}");
            }
        } else {
            send_frame("{\"jsonrpc\":\"2.0\",\"id\":" + id +
                       ",\"error\":{\"code\":-32601,\"message\":\"method not found\"}}");
        }
        msg.clear();
    }
    return 0;
}
