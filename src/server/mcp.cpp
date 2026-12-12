// MCP stdio client (see mcp.h). One child process per enabled server, lazily
// started, JSON-RPC 2.0 over newline-delimited stdio (Content-Length accepted
// as a fallback for proxies).
#include "server/mcp.h"
#include "common.h"
#include "platform.h"
#include "server/profile.h"

#include <cctype>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#endif

#include "server/mcp_proc.h"

namespace fs = std::filesystem;

namespace aul {

namespace {

using mcp_detail::Proc;
using mcp_detail::kill_proc;
using mcp_detail::proc_pump;
using mcp_detail::proc_write;
using mcp_detail::rpc_frame;
using mcp_detail::jrpc;
using mcp_detail::take_frame;

static std::mutex g_mu;

struct Conn {
    std::string id, name, command, transport = "stdio", args_json = "[]", env_json = "{}";
    bool enabled = false;
    bool started = false;
    int next_id = 1;
    std::string status = "idle", error;
    std::vector<std::pair<std::string, std::string>> tools; // name, schema json
    Proc proc;
};

static std::map<std::string, Conn> g_conns;

static std::string mcp_path() {
    if (const char* p = std::getenv("AULTRAI_MCP_CONFIG"))
        if (*p) return p;
    std::string dir = plat::config_dir();
    if (dir.empty()) dir = ".";
    return (fs::path(dir) / "mcp.json").string();
}

static bool read_file(const std::string& p, std::string& out) {
    std::error_code ec;
    if (!fs::is_regular_file(p, ec)) return false;
    const uintmax_t n = fs::file_size(p, ec);
    if (ec || n > (4u << 20)) return false;
    std::ifstream f(p, std::ios::binary);
    if (!f) return false;
    out.resize((size_t)n);
    if (n) f.read(out.data(), (std::streamsize)n);
    return (bool)f;
}

static bool env_value(const std::string& name, std::string& value) {
#ifdef _WIN32
    char buf[32768];
    const DWORD n = GetEnvironmentVariableA(name.c_str(), buf, (DWORD)sizeof(buf));
    if (n == 0 || n >= sizeof(buf)) return false;
    value.assign(buf, n);
    return true;
#else
    const char* v = std::getenv(name.c_str());
    if (!v) return false;
    value = v;
    return true;
#endif
}

// env entries are references only: {"NAME":{"from_env":"ENV_NAME"}}.
static bool validate_env(const JV* env, std::string* err) {
    if (!env) return true;
    if (env->type != JV::OBJ) {
        if (err) *err = "env must be a JSON object";
        return false;
    }
    for (auto& kv : env->obj) {
        const JV* f = kv.second.type == JV::OBJ ? kv.second.get("from_env") : nullptr;
        if (kv.second.type != JV::OBJ || kv.second.obj.size() != 1 || !f ||
            f->type != JV::STR || f->str.empty()) {
            if (err)
                *err = "env." + kv.first +
                       " must be {\"from_env\":\"NAME\"} (literal values are not allowed)";
            return false;
        }
    }
    return true;
}

// Minimal child environment: a fixed allowlist plus the configured references.
static std::vector<std::string> spawn_env(const std::string& env_json) {
    static const char* const kAllow[] = {
        "PATH", "PATHEXT", "SYSTEMROOT", "WINDIR", "COMSPEC", "TEMP", "TMP",
        "HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "LANG", "LC_ALL", "TMPDIR"};
    std::vector<std::string> out;
    std::set<std::string> seen;
    auto add = [&](const std::string& name) {
        if (name.empty()) return;
        std::string key = name;
        for (auto& c : key) c = (char)std::tolower((unsigned char)c);
        if (seen.count(key)) return;
        std::string value;
        if (!env_value(name, value)) return;
        seen.insert(key);
        out.push_back(name + "=" + value);
    };
    for (const char* n : kAllow) add(n);
    JV ev;
    if (json_parse(env_json, ev) && ev.type == JV::OBJ)
        for (auto& kv : ev.obj) {
            const JV* f = kv.second.get("from_env");
            if (f && f->type == JV::STR) add(f->str);
        }
    return out;
}

static std::string config_json_locked() {
    std::string o = "{\"servers\":[";
    bool first = true;
    for (auto& kv : g_conns) {
        const Conn& c = kv.second;
        if (!first) o += ",";
        first = false;
        o += "{\"id\":" + jstr(c.id) + ",\"name\":" + jstr(c.name) + ",\"command\":" +
             jstr(c.command) + ",\"args\":" + c.args_json + ",\"env\":" + c.env_json +
             ",\"enabled\":" + (c.enabled ? "true" : "false") + "}";
    }
    o += "]}";
    return o;
}

static bool save_config_locked(std::string* err) {
    return atomic_write_file(mcp_path(), config_json_locked(), err);
}

// Waits for the response with the given id. Returns false on timeout/exit.
static bool rpc_wait(Conn& c, int id, JV& out, std::string* err, int timeout_ms) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    for (;;) {
        std::string msg;
        while (take_frame(c.proc, msg)) {
            JV v;
            if (!json_parse(msg, v) || v.type != JV::OBJ) continue;
            const JV* rid = v.get("id");
            if (!rid || rid->type != JV::NUM || (int)rid->num != id) continue; // notification
            if (const JV* e = v.get("error")) {
                std::string m = "mcp error";
                if (const JV* em = e->get("message")) m = em->s();
                if (err) *err = m;
                return false;
            }
            if (const JV* r = v.get("result")) {
                out = *r;
                return true;
            }
            if (err) *err = "mcp: response without result";
            return false;
        }
        if (std::chrono::steady_clock::now() > deadline) {
            if (err) *err = "mcp timeout";
            return false;
        }
        if (!proc_pump(c.proc)) {
            if (err) *err = "mcp server exited";
            c.started = false;
            kill_proc(c.proc);
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
}

static bool rpc_send(Conn& c, int id, const char* method, const std::string& params, JV& out,
                     std::string* err, int timeout_ms) {
    if (!proc_write(c.proc, rpc_frame(jrpc(id, method, params)))) {
        if (err) *err = "mcp write failed";
        return false;
    }
    return rpc_wait(c, id, out, err, timeout_ms);
}

// ---------------------------------------------------------------- registry ---

static std::string tools_json(const Conn& c) {
    std::string o = "[";
    bool first = true;
    for (auto& t : c.tools) {
        if (!first) o += ",";
        first = false;
        o += "{\"server\":" + jstr(c.id) + ",\"name\":" + jstr(t.first) +
             ",\"schema\":" + (t.second.empty() ? "null" : t.second) + "}";
    }
    o += "]";
    return o;
}

static bool ensure_started(Conn& c, std::string* err) {
    if (c.started && c.proc.alive) return true;
    if (!c.enabled) {
        if (err) *err = "server is disabled";
        return false;
    }
    c.tools.clear();
    if (!mcp_detail::start_proc(c.command, c.args_json, spawn_env(c.env_json), c.proc, err)) {
        c.status = "error";
        c.error = err ? *err : "";
        return false;
    }
    JV r;
    std::string e;
    const int id0 = c.next_id++;
    if (!rpc_send(c, id0, "initialize",
                  "{\"protocolVersion\":\"2024-11-05\",\"capabilities\":{},\"clientInfo\":{"
                  "\"name\":\"aultrai\",\"version\":\"1.0\"}}",
                  r, &e, 20000)) {
        c.status = "error";
        c.error = e;
        kill_proc(c.proc);
        if (err) *err = e;
        return false;
    }
    // initialized notification (no id, no response)
    proc_write(c.proc,
               rpc_frame("{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}"));
    const int id1 = c.next_id++;
    if (!rpc_send(c, id1, "tools/list", "", r, &e, 20000)) {
        c.status = "error";
        c.error = e;
        if (err) *err = e;
        return false;
    }
    c.tools.clear();
    if (const JV* ts = r.get("tools"))
        if (ts->type == JV::ARR)
            for (auto& t : ts->arr) {
                const JV* n = t.get("name");
                if (!n || n->type != JV::STR) continue;
                std::string schema = "{}";
                if (const JV* s = t.get("inputSchema")) schema = jv_json(*s);
                c.tools.emplace_back(n->str, schema);
            }
    c.started = true;
    c.status = "ready";
    c.error.clear();
    return true;
}

} // namespace

bool mcp_enabled_for(const std::string& host, bool allow_flag, bool deny_flag) {
    if (deny_flag) return false;
    if (allow_flag) return true;
    return host == "127.0.0.1" || host == "localhost" || host == "::1";
}

void mcp_configure(const JV& doc) {
    std::lock_guard<std::mutex> lk(g_mu);
    const JV* sv = doc.get("servers");
    if (!sv || sv->type != JV::ARR) {
        for (auto& kv : g_conns) kill_proc(kv.second.proc);
        g_conns.clear();
        return;
    }
    // Preserve live connections for ids that still exist and are unchanged.
    std::map<std::string, Conn> next;
    for (auto& s : sv->arr) {
        if (s.type != JV::OBJ) continue;
        Conn c;
        if (const JV* v = s.get("id")) c.id = v->s();
        if (c.id.empty()) continue;
        if (!validate_env(s.get("env"), nullptr)) continue; // never accept literals
        if (const JV* v = s.get("name")) c.name = v->s(c.id.c_str());
        if (const JV* v = s.get("command")) c.command = v->s();
        if (const JV* v = s.get("args")) c.args_json = jv_json(*v);
        if (const JV* v = s.get("env")) c.env_json = jv_json(*v);
        if (const JV* v = s.get("enabled")) c.enabled = v->flag(false);
        auto it = g_conns.find(c.id);
        if (it != g_conns.end() && it->second.started && it->second.enabled && c.enabled &&
            it->second.command == c.command && it->second.args_json == c.args_json &&
            it->second.env_json == c.env_json) {
            next[c.id] = std::move(it->second);
            g_conns.erase(it);
        } else {
            next[c.id] = std::move(c);
        }
    }
    for (auto& kv : g_conns) kill_proc(kv.second.proc);
    g_conns = std::move(next);
}

bool mcp_load(std::string* err) {
    std::string raw;
    if (!read_file(mcp_path(), raw)) {
        JV empty;
        mcp_configure(empty);
        return true;
    }
    JV v;
    if (!json_parse(raw, v) || v.type != JV::OBJ) {
        if (err) *err = "mcp.json is not a JSON object";
        return false;
    }
    const JV* sv = v.get("servers");
    if (sv) {
        if (sv->type != JV::ARR) {
            if (err) *err = "mcp.json servers must be an array";
            return false;
        }
        for (auto& s : sv->arr) {
            if (s.type != JV::OBJ) {
                if (err) *err = "mcp.json server entry must be an object";
                return false;
            }
            const JV* id = s.get("id");
            if (!id || id->type != JV::STR || id->str.empty()) {
                if (err) *err = "mcp.json server id is required";
                return false;
            }
            if (!validate_env(s.get("env"), err)) return false;
        }
    }
    mcp_configure(v);
    return true;
}

std::string mcp_servers_json() {
    std::lock_guard<std::mutex> lk(g_mu);
    std::string o = "[";
    bool first = true;
    for (auto& kv : g_conns) {
        const Conn& c = kv.second;
        if (!first) o += ",";
        first = false;
        o += "{\"id\":" + jstr(c.id) + ",\"name\":" + jstr(c.name) +
             ",\"command\":" + jstr(c.command) + ",\"args\":" + c.args_json +
             ",\"env\":" + c.env_json + ",\"enabled\":" + (c.enabled ? "true" : "false") +
             ",\"status\":" + jstr(c.status) + ",\"error\":" + jstr(c.error) +
             ",\"tools\":" + std::to_string(c.tools.size()) + "}";
    }
    o += "]";
    return o;
}

bool mcp_upsert(const std::string& id, const std::string& body_json, std::string* err) {
    JV v;
    if (!json_parse(body_json, v) || v.type != JV::OBJ) {
        if (err) *err = "body must be a JSON object";
        return false;
    }
    if (id.empty()) {
        if (err) *err = "id is required";
        return false;
    }
    if (!validate_env(v.get("env"), err)) return false;
    std::lock_guard<std::mutex> lk(g_mu);
    Conn c;
    c.id = id;
    c.name = id;
    if (const JV* x = v.get("name")) c.name = x->s(id.c_str());
    if (const JV* x = v.get("command")) c.command = x->s();
    if (const JV* x = v.get("args")) c.args_json = jv_json(*x);
    if (const JV* x = v.get("env")) c.env_json = jv_json(*x);
    if (const JV* x = v.get("enabled")) c.enabled = x->flag(false);
    if (c.command.empty()) {
        if (err) *err = "command is required";
        return false;
    }
    // Persist before replacing the live entry so a disk error changes nothing.
    Conn old;
    bool had = false;
    auto it = g_conns.find(id);
    if (it != g_conns.end()) {
        old = std::move(it->second);
        g_conns.erase(it);
        had = true;
    }
    g_conns[id] = std::move(c);
    if (!save_config_locked(err)) {
        g_conns.erase(id);
        if (had) g_conns[id] = std::move(old);
        return false;
    }
    kill_proc(old.proc); // no-op when the id did not exist
    return true;
}

bool mcp_remove(const std::string& id, std::string* err) {
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_conns.find(id);
    if (it == g_conns.end()) {
        if (err) *err = "not found";
        return false;
    }
    Conn old = std::move(it->second);
    g_conns.erase(it);
    if (!save_config_locked(err)) {
        g_conns[id] = std::move(old);
        return false;
    }
    kill_proc(old.proc);
    return true;
}

bool mcp_test(const std::string& id, std::string& out, std::string* err) {
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_conns.find(id);
    if (it == g_conns.end()) {
        if (err) *err = "not found";
        return false;
    }
    Conn& c = it->second;
    const bool was = c.enabled;
    c.enabled = true; // a test is an explicit request even for a disabled entry
    std::string e;
    const bool ok = ensure_started(c, &e);
    c.enabled = was;
    if (!ok) {
        if (err) *err = e;
        return false;
    }
    out = "{\"ok\":true,\"tools\":" + tools_json(c) + ",\"stderr\":" + jstr(c.proc.stderr_tail) + "}";
    return true;
}

std::string mcp_tools_json() {
    std::lock_guard<std::mutex> lk(g_mu);
    std::string o = "[";
    bool first = true;
    for (auto& kv : g_conns) {
        Conn& c = kv.second;
        if (!c.enabled) continue;
        std::string e;
        if (!ensure_started(c, &e)) continue;
        for (auto& t : c.tools) {
            if (!first) o += ",";
            first = false;
            o += "{\"server\":" + jstr(c.id) + ",\"name\":" + jstr(t.first) +
                 ",\"schema\":" + (t.second.empty() ? "null" : t.second) + "}";
        }
    }
    o += "]";
    return o;
}

bool mcp_call(const std::string& server, const std::string& tool, const std::string& args_json,
              std::string& out, std::string* err) {
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_conns.find(server);
    if (it == g_conns.end()) {
        if (err) *err = "unknown server";
        return false;
    }
    Conn& c = it->second;
    std::string e;
    if (!ensure_started(c, &e)) {
        if (err) *err = e;
        return false;
    }
    std::string args = args_json.empty() ? "{}" : args_json;
    JV av;
    if (!json_parse(args, av) || av.type != JV::OBJ) args = "{}";
    const int id = c.next_id++;
    JV r;
    if (!rpc_send(c, id, "tools/call",
                  "{\"name\":" + jstr(tool) + ",\"arguments\":" + args + "}", r, &e, 60000)) {
        if (err) *err = e;
        return false;
    }
    out = jv_json(r);
    return true;
}

void mcp_shutdown() {
    std::lock_guard<std::mutex> lk(g_mu);
    for (auto& kv : g_conns) kill_proc(kv.second.proc);
    g_conns.clear();
}

} // namespace aul
