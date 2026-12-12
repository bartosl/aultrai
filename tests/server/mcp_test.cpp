// Integration test for the MCP stdio client (src/server/mcp.cpp): spawns the
// mcp_fixture server in newline and --lsp framing modes, lists its tools, calls
// "echo", checks the env allowlist/from_env rules, and the crash path.
// No engine, no GPU, no HTTP server.
//
// Build: CMake target aultrai_mcp (fixture built first via add_dependencies)
// Run:   build/<preset>/tests/aultrai_mcp
#include "server/mcp.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

#ifndef _WIN32
#include <csignal>
#include <dirent.h>
#include <unistd.h>
#endif

using namespace aul;
namespace fs = std::filesystem;

static std::string g_exe_dir;

static void check(bool ok, const char* name, int& pass, int& fail) {
    if (ok) {
        pass++;
        printf("[ OK ] %s\n", name);
        return;
    }
    fail++;
    printf("[FAIL] %s\n", name);
}

static void set_env(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

static void unset_env(const char* name) {
#ifdef _WIN32
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
}

static bool contains(const std::string& hay, const std::string& needle) {
    return hay.find(needle) != std::string::npos;
}

static std::string fixture_path() {
    if (const char* p = std::getenv("AULTRAI_MCP_FIXTURE"))
        if (*p) return p;
#ifdef AULTRAI_MCP_FIXTURE
    if (*AULTRAI_MCP_FIXTURE) return AULTRAI_MCP_FIXTURE;
#endif
    fs::path p = fs::path(g_exe_dir) / "aultrai_mcp_fixture";
#ifdef _WIN32
    p += ".exe";
#endif
    return p.string();
}

static std::string server_obj(const std::string& id, const std::string& fixture,
                              const std::string& args, const std::string& env) {
    return "{\"id\":" + jstr(id) + ",\"name\":" + jstr(id) + ",\"command\":" +
           jstr(fixture) + ",\"args\":" + args + ",\"env\":" + env +
           ",\"enabled\":true}";
}

static std::string servers_doc(const std::string& fixture) {
    return "{\"servers\":[" + server_obj("fixture", fixture, "[]", "{}") + "," +
           server_obj("fixture_lsp", fixture, "[\"--lsp\"]", "{}") + "," +
           server_obj("fixture_env", fixture, "[]",
                      "{\"val\":{\"from_env\":\"AULTRAI_MCP_TEST_VALUE\"}}") +
           "," + server_obj("crash", fixture, "[\"--crash\"]", "{}") + "]}";
}

#ifndef _WIN32
// Live processes whose executable is the fixture. Returns -1 without /proc.
static int live_fixture_procs(const std::string& fixture) {
    DIR* d = opendir("/proc");
    if (!d) return -1;
    int n = 0;
    while (dirent* e = readdir(d)) {
        if (e->d_name[0] < '0' || e->d_name[0] > '9') continue;
        const std::string link = std::string("/proc/") + e->d_name + "/exe";
        char buf[4096];
        const ssize_t r = readlink(link.c_str(), buf, sizeof(buf) - 1);
        if (r <= 0) continue;
        buf[r] = 0;
        std::error_code ec;
        if (fs::equivalent(buf, fixture, ec) && !ec) n++;
    }
    closedir(d);
    return n;
}
#endif

void run_mcp_tests(int& pass, int& fail) {
    // ---- startup policy (pure, no socket) ---------------------------------
    check(mcp_enabled_for("127.0.0.1", false, false), "policy: loopback on by default", pass,
          fail);
    check(mcp_enabled_for("127.0.0.1", true, false), "policy: loopback + --allow-mcp", pass,
          fail);
    check(!mcp_enabled_for("127.0.0.1", false, true), "policy: --no-mcp wins on loopback", pass,
          fail);
    check(mcp_enabled_for("0.0.0.0", true, false), "policy: network + --allow-mcp", pass, fail);
    check(!mcp_enabled_for("0.0.0.0", false, false), "policy: network off without flag", pass,
          fail);
    check(mcp_enabled_for("localhost", false, false) &&
              mcp_enabled_for("::1", false, false),
          "policy: localhost and ::1 are loopback", pass, fail);

    const std::string fixture = fixture_path();
    if (fixture.empty() || !fs::exists(fixture)) {
        printf("[FAIL] fixture not found: %s\n", fixture.c_str());
        fail++;
        return;
    }

    std::error_code ec;
    const fs::path tmp = fs::temp_directory_path(ec) /
                         ("aultrai_mcp_test_" + std::to_string(
                              (long long)fs::file_time_type::clock::now().time_since_epoch().count()));
    fs::create_directories(tmp, ec);
    const std::string mcp_file = (tmp / "mcp.json").string();
    set_env("AULTRAI_MCP_CONFIG", mcp_file.c_str());
    set_env("AULTRAI_MCP_TEST_VALUE", "secret123");

    // ---- initialize -> tools/list -> tools/call (newline + LSP) -----------
    JV doc;
    check(json_parse(servers_doc(fixture), doc) && doc.type == JV::OBJ, "config parses", pass, fail);
    mcp_configure(doc);

    const std::string tools = mcp_tools_json();
    check(contains(tools, "\"echo\""), "tools/list includes echo", pass, fail);
    check(contains(tools, "\"env\""), "tools/list includes env", pass, fail);

    std::string out, err;
    const bool nl_ok = mcp_call("fixture", "echo", "{\"text\":\"hello newline\"}", out, &err);
    check(nl_ok && contains(out, "hello newline"), "newline framing echo", pass, fail);
    if (!nl_ok) printf("       error: %s\n", err.c_str());

    const bool lsp_ok = mcp_call("fixture_lsp", "echo", "{\"text\":\"hello lsp\"}", out, &err);
    check(lsp_ok && contains(out, "hello lsp"), "Content-Length fallback echo", pass, fail);
    if (!lsp_ok) printf("       error: %s\n", err.c_str());

    // ---- minimal env: not inherited, only from_env references -------------
    const std::string env_args = "{\"var\":\"AULTRAI_MCP_TEST_VALUE\"}";
    bool ok = mcp_call("fixture", "env", env_args, out, &err);
    check(ok && !contains(out, "secret123"), "unreferenced env var is not inherited", pass, fail);

    ok = mcp_call("fixture_env", "env", env_args, out, &err);
    check(ok && contains(out, "secret123"), "from_env reference is passed", pass, fail);

    const std::string servers = mcp_servers_json();
    check(contains(servers, "\"from_env\":\"AULTRAI_MCP_TEST_VALUE\""),
          "servers JSON shows from_env reference", pass, fail);
    check(!contains(servers, "secret123"), "servers JSON never resolves values", pass, fail);

    // Literal env values are rejected before anything is stored.
    std::string uerr;
    check(!mcp_upsert("bad", "{\"command\":" + jstr(fixture) +
                                 ",\"env\":{\"X\":\"y\"}}", &uerr) &&
              contains(uerr, "from_env"),
          "literal env is rejected", pass, fail);

#ifndef _WIN32
    const int alive_before = live_fixture_procs(fixture);
    check(alive_before >= 2, "fixture children are running", pass, fail);
#endif

    // ---- a crashing server reports an error quickly -----------------------
    const auto t0 = std::chrono::steady_clock::now();
    std::string crash_out, crash_err;
    const bool crash_ok = mcp_test("crash", crash_out, &crash_err);
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
    check(!crash_ok && !crash_err.empty(), "crash server reports an error", pass, fail);
    check(ms < 5000, "crash server does not hang", pass, fail);
    if (crash_ok || ms >= 5000)
        printf("       crash ok=%d err='%s' elapsed=%lld ms\n", crash_ok ? 1 : 0,
               crash_err.c_str(), (long long)ms);

    // ---- shutdown clears the registry and is idempotent -------------------
    mcp_shutdown();
#ifndef _WIN32
    const int alive_after = live_fixture_procs(fixture);
    check(alive_after == 0, "no fixture child survives shutdown", pass, fail);
#endif
    check(mcp_servers_json() == "[]", "registry empty after shutdown", pass, fail);
    mcp_shutdown();
    check(mcp_servers_json() == "[]", "second shutdown is a no-op", pass, fail);
    check(!mcp_call("fixture", "echo", "{\"text\":\"x\"}", out, &err) && err == "unknown server",
          "call after shutdown fails", pass, fail);

    // ---- mcp.json persistence (upsert + load + remove) --------------------
    check(mcp_upsert("persisted", "{\"name\":\"persisted\",\"command\":" + jstr(fixture) +
                                      ",\"args\":[],\"env\":{},\"enabled\":true}", nullptr),
          "valid upsert succeeds", pass, fail);
    std::string saved;
    {
        std::ifstream f(mcp_file, std::ios::binary);
        saved.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    }
    check(contains(saved, "\"persisted\"") && contains(saved, "\"servers\""),
          "mcp.json was written", pass, fail);
    std::string lerr;
    check(mcp_load(&lerr) && contains(mcp_servers_json(), "\"persisted\""),
          "mcp_load reads the stored server", pass, fail);
    std::string rerr;
    const bool removed = mcp_remove("persisted", &rerr);
    const std::string after_remove = mcp_servers_json();
    if (!removed || contains(after_remove, "\"persisted\""))
        printf("       remove=%d err='%s' after='%s'\n", removed ? 1 : 0, rerr.c_str(),
               after_remove.c_str());
    check(removed && !contains(after_remove, "\"persisted\""),
          "mcp_remove persists removal", pass, fail);

    mcp_shutdown();
    unset_env("AULTRAI_MCP_CONFIG");
    unset_env("AULTRAI_MCP_TEST_VALUE");
    fs::remove_all(tmp, ec);
}

int main(int argc, char** argv) {
#ifndef _WIN32
    std::signal(SIGPIPE, SIG_IGN); // a dying child must not kill the test
#endif
    if (argc > 0) {
        std::error_code ec;
        g_exe_dir = fs::absolute(fs::path(argv[0]), ec).parent_path().string();
    }
    int pass = 0, fail = 0;
    run_mcp_tests(pass, fail);
    printf("\n%d passed, %d failed\n", pass, fail);
    return fail ? 1 : 0;
}
