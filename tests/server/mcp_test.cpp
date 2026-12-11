// Integration test for the MCP stdio client (src/server/mcp.cpp): spawns the
// mcp_fixture server, lists its tools, calls "echo", and checks the crash path.
// No engine, no GPU, no HTTP server.
//
// Build: CMake target aultrai_mcp (fixture built first via add_dependencies)
// Run:   build/<preset>/tests/aultrai_mcp
#include "server/mcp.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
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

static bool parse_profile(const std::string& body, JV& out) {
    return json_parse(body, out) && out.type == JV::OBJ;
}

static std::string profile_json(const std::string& fixture, bool with_crash) {
    std::string s = "{\"mcp\":{\"servers\":[{\"id\":\"fixture\",\"name\":\"fixture\","
                    "\"command\":" + jstr(fixture) +
                    ",\"args\":[],\"env\":{},\"enabled\":true}";
    if (with_crash)
        s += ",{\"id\":\"crash\",\"name\":\"crash\",\"command\":" + jstr(fixture) +
             ",\"args\":[\"--crash\"],\"env\":{},\"enabled\":true}";
    s += "]}}";
    return s;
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
    const std::string fixture = fixture_path();
    if (fixture.empty() || !fs::exists(fixture)) {
        printf("[FAIL] fixture not found: %s\n", fixture.c_str());
        fail++;
        return;
    }

    // ---- initialize -> tools/list -> tools/call ---------------------------
    JV doc;
    check(parse_profile(profile_json(fixture, false), doc), "profile parses", pass, fail);
    mcp_configure(doc);

    const std::string tools = mcp_tools_json();
    check(tools.find("\"echo\"") != std::string::npos, "tools/list includes echo", pass, fail);

    std::string out, err;
    const bool called = mcp_call("fixture", "echo", "{\"text\":\"hello mcp\"}", out, &err);
    check(called && out.find("hello mcp") != std::string::npos,
          "tools/call echo returns the text", pass, fail);
    if (!called) printf("       call error: %s\n", err.c_str());

#ifndef _WIN32
    const int alive_before = live_fixture_procs(fixture);
    check(alive_before >= 1, "fixture child is running", pass, fail);
#endif

    // ---- a crashing server reports an error quickly -----------------------
    JV crash_doc;
    check(parse_profile(profile_json(fixture, true), crash_doc), "crash profile parses", pass,
          fail);
    mcp_configure(crash_doc);
    const auto t0 = std::chrono::steady_clock::now();
    std::string crash_out, crash_err;
    const bool crash_ok = mcp_test("crash", crash_out, &crash_err);
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
    check(!crash_ok && !crash_err.empty(), "crash server reports an error", pass, fail);
    check(ms < 5000, "crash server does not hang", pass, fail);
    if (crash_ok || ms >= 5000)
        printf("       crash result=%d err='%s' elapsed=%lld ms\n", crash_ok ? 1 : 0,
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
