// Process + JSON-RPC framing implementation (see mcp_proc.h).
#include "server/mcp_proc.h"

#include <cctype>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
extern char** environ;
#endif

namespace aul {
namespace mcp_detail {

void kill_proc(Proc& p) {
#ifdef _WIN32
    if (p.child) {
        TerminateProcess(p.child, 0);
        CloseHandle(p.child);
        p.child = nullptr;
    }
    if (p.pi) CloseHandle(p.pi);
    if (p.po) CloseHandle(p.po);
    if (p.pe) CloseHandle(p.pe);
    p.pi = p.po = p.pe = nullptr;
#else
    if (p.child > 0) {
        kill(p.child, SIGTERM);
        int st = 0;
        waitpid(p.child, &st, 0);
        p.child = -1;
    }
    if (p.pi >= 0) close(p.pi);
    if (p.po >= 0) close(p.po);
    if (p.pe >= 0) close(p.pe);
    p.pi = p.po = p.pe = -1;
#endif
    p.alive = false;
}

static std::string quote_win(const std::string& s) {
    // CommandLineToArgvW rules, simplified for a regular path/argument.
    if (s.find_first_of(" \t\"") == std::string::npos) return s;
    std::string o = "\"";
    for (char c : s) {
        if (c == '"') o += "\\\"";
        else o += c;
    }
    o += "\"";
    return o;
}

bool start_proc(const std::string& command, const std::string& args_json,
                const std::vector<std::string>& env, Proc& p, std::string* err) {
    std::vector<std::string> args;
    args.push_back(command);
    JV av;
    if (json_parse(args_json, av) && av.type == JV::ARR)
        for (auto& a : av.arr) args.push_back(a.s());
#ifdef _WIN32
    SECURITY_ATTRIBUTES sa{sizeof(sa), nullptr, TRUE};
    HANDLE in_r = nullptr, out_w = nullptr, err_w = nullptr;
    if (!CreatePipe(&in_r, &p.pi, &sa, 0) || !CreatePipe(&p.po, &out_w, &sa, 0) ||
        !CreatePipe(&p.pe, &err_w, &sa, 0)) {
        if (err) *err = "CreatePipe failed";
        return false;
    }
    SetHandleInformation(p.pi, HANDLE_FLAG_INHERIT, 0);
    SetHandleInformation(p.po, HANDLE_FLAG_INHERIT, 0);
    SetHandleInformation(p.pe, HANDLE_FLAG_INHERIT, 0);
    std::string cl;
    for (auto& a : args) cl += (cl.empty() ? "" : " ") + quote_win(a);
    // Minimal environment: only the allowlist plus the configured from_env
    // references, never the whole parent environment.
    std::string env_block;
    for (auto& e : env) {
        env_block += e;
        env_block.push_back('\0');
    }
    env_block.push_back('\0');
    STARTUPINFOA si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = in_r;
    si.hStdOutput = out_w;
    si.hStdError = err_w;
    PROCESS_INFORMATION pi{};
    std::string cmdline = cl;
    if (!CreateProcessA(nullptr, cmdline.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW,
                        env_block.data(), nullptr, &si, &pi)) {
        if (err) *err = "cannot start '" + command + "' (error " + std::to_string(GetLastError()) + ")";
        CloseHandle(in_r);
        CloseHandle(out_w);
        CloseHandle(err_w);
        return false;
    }
    CloseHandle(pi.hThread);
    p.child = pi.hProcess;
    CloseHandle(in_r);
    CloseHandle(out_w);
    CloseHandle(err_w);
#else
    int in_p[2], out_p[2], err_p[2];
    if (pipe(in_p) || pipe(out_p) || pipe(err_p)) {
        if (err) *err = "pipe failed";
        return false;
    }
    pid_t pid = fork();
    if (pid < 0) {
        if (err) *err = "fork failed";
        return false;
    }
    if (pid == 0) {
        dup2(in_p[0], 0);
        dup2(out_p[1], 1);
        dup2(err_p[1], 2);
        close(in_p[0]); close(in_p[1]);
        close(out_p[0]); close(out_p[1]);
        close(err_p[0]); close(err_p[1]);
        // Minimal environment for the child: replace environ instead of
        // inheriting the parent's.
        std::vector<char*> envp;
        for (auto& e : env) envp.push_back(const_cast<char*>(e.c_str()));
        envp.push_back(nullptr);
        environ = envp.data();
        std::vector<char*> av2;
        for (auto& a : args) av2.push_back(const_cast<char*>(a.c_str()));
        av2.push_back(nullptr);
        execvp(av2[0], av2.data());
        _exit(127);
    }
    close(in_p[0]);
    close(out_p[1]);
    close(err_p[1]);
    p.pi = in_p[1];
    p.po = out_p[0];
    p.pe = err_p[0];
    p.child = pid;
    fcntl(p.po, F_SETFL, fcntl(p.po, F_GETFL, 0) | O_NONBLOCK);
    fcntl(p.pe, F_SETFL, fcntl(p.pe, F_GETFL, 0) | O_NONBLOCK);
#endif
    p.alive = true;
    return true;
}

bool proc_write(Proc& p, const std::string& data) {
    size_t off = 0;
#ifdef _WIN32
    while (off < data.size()) {
        DWORD w = 0;
        if (!WriteFile(p.pi, data.data() + off, (DWORD)(data.size() - off), &w, nullptr)) return false;
        if (!w) return false;
        off += w;
    }
#else
    while (off < data.size()) {
        ssize_t w = write(p.pi, data.data() + off, data.size() - off);
        if (w <= 0) return false;
        off += (size_t)w;
    }
#endif
    return true;
}

// Reads whatever is available into p.rbuf; returns false when the pipe dies.
bool proc_pump(Proc& p) {
    char buf[8192];
#ifdef _WIN32
    DWORD avail = 0;
    if (!PeekNamedPipe(p.po, nullptr, 0, nullptr, &avail, nullptr)) return false;
    while (avail) {
        DWORD got = 0;
        DWORD want = avail > sizeof(buf) ? (DWORD)sizeof(buf) : avail;
        if (!ReadFile(p.po, buf, want, &got, nullptr) || !got) break;
        p.rbuf.append(buf, got);
        avail -= got;
    }
    DWORD eav = 0;
    if (PeekNamedPipe(p.pe, nullptr, 0, nullptr, &eav, nullptr) && eav) {
        DWORD got = 0;
        DWORD want = eav > sizeof(buf) ? (DWORD)sizeof(buf) : eav;
        if (ReadFile(p.pe, buf, want, &got, nullptr) && got) {
            p.stderr_tail.append(buf, got);
            if (p.stderr_tail.size() > 4000) p.stderr_tail.erase(0, p.stderr_tail.size() - 4000);
        }
    }
#else
    bool eof = false;
    for (;;) {
        ssize_t n = read(p.po, buf, sizeof(buf));
        if (n > 0) {
            p.rbuf.append(buf, (size_t)n);
            continue;
        }
        // A pipe with no data is EAGAIN (non-blocking); 0 means every write end
        // is closed, i.e. the child has exited. Without this rpc_wait would spin
        // until its full timeout instead of reporting "mcp server exited".
        if (n == 0) eof = true;
        break;
    }
    for (;;) {
        ssize_t n = read(p.pe, buf, sizeof(buf));
        if (n > 0) {
            p.stderr_tail.append(buf, (size_t)n);
            if (p.stderr_tail.size() > 4000) p.stderr_tail.erase(0, p.stderr_tail.size() - 4000);
        } else break;
    }
    if (eof) return false;
#endif
    return true;
}

// One newline-delimited JSON-RPC message. A line that starts with
// "Content-Length:" is treated as an LSP-framed header/body pair (fallback for
// proxies that still speak the old framing).
bool take_frame(Proc& p, std::string& msg) {
    const std::string key = "Content-Length:";
    for (;;) {
        const size_t nl = p.rbuf.find('\n');
        if (nl == std::string::npos) return false;
        std::string line = p.rbuf.substr(0, nl);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) {
            p.rbuf.erase(0, nl + 1);
            continue;
        }
        bool is_cl = line.size() >= key.size();
        for (size_t i = 0; is_cl && i < key.size(); i++)
            if (std::tolower((unsigned char)line[i]) !=
                std::tolower((unsigned char)key[i]))
                is_cl = false;
        if (is_cl) {
            size_t eol = p.rbuf.find("\r\n\r\n");
            size_t sep = 4;
            if (eol == std::string::npos) {
                eol = p.rbuf.find("\n\n");
                sep = 2;
            }
            if (eol == std::string::npos) return false;
            size_t v = key.size();
            while (v < line.size() && (line[v] == ' ' || line[v] == '\t')) v++;
            size_t len = 0;
            bool any = false;
            while (v < line.size() && line[v] >= '0' && line[v] <= '9') {
                len = len * 10 + (size_t)(line[v] - '0');
                v++;
                any = true;
            }
            if (!any || len > (16u << 20)) return false;
            const size_t start = eol + sep;
            if (p.rbuf.size() < start + len) return false;
            msg = p.rbuf.substr(start, len);
            p.rbuf.erase(0, start + len);
            return true;
        }
        msg = line;
        p.rbuf.erase(0, nl + 1);
        return true;
    }
}

std::string rpc_frame(const std::string& body) { return body + "\n"; }

std::string jrpc(int id, const char* method, const std::string& params) {
    std::string o = "{\"jsonrpc\":\"2.0\",\"id\":" + std::to_string(id) + ",\"method\":" +
                    jstr(method);
    if (!params.empty()) o += ",\"params\":" + params;
    o += "}";
    return o;
}

} // namespace mcp_detail
} // namespace aul
