// Unit tests for the server extensions: sandboxed workspace (src/server/
// workspace.cpp) and the persistent profile (src/server/profile.cpp).
// No engine, no GPU, no HTTP server: pure filesystem + JSON.
//
// Build: CMake target aultrai_ext (tests/CMakeLists.txt)
// Run:   build/<preset>/tests/aultrai_ext
#include "server/profile.h"
#include "server/workspace.h"
#include "server/chats.h"
#include "server/ws_static.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

using namespace aul;
namespace fs = std::filesystem;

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

void run_ext_tests(int& pass, int& fail) {
    std::error_code ec;
    const fs::path base = fs::temp_directory_path(ec);
    if (ec) {
        printf("[FAIL] temp directory: %s\n", ec.message().c_str());
        fail++;
        return;
    }
    const fs::path root =
        base / ("aultrai_ext_test_" +
                std::to_string((long long)fs::file_time_type::clock::now().time_since_epoch().count()));
    const fs::path ws = root / "ws";
    fs::create_directories(ws, ec);
    workspace_set_root(ws.string());

    // ---- ws_abs: reject traversal/absolute, accept nested relative --------
    {
        const char* bad[] = {"../x", "/abs", "C:\\x", "a/../../b", "a\\..\\b"};
        for (const char* b : bad) {
            std::string out;
            check(!ws_abs(b, out, nullptr), b, pass, fail);
        }
        std::string out;
        check(ws_abs("a/b.txt", out, nullptr) && !out.empty(), "accept a/b.txt", pass, fail);
        check(ws_abs("dir/", out, nullptr) && !out.empty(), "accept dir/", pass, fail);
        // The trash is reserved: only its dedicated endpoints may touch it.
        check(!ws_abs(".trash", out, nullptr), "reject .trash", pass, fail);
        check(!ws_abs(".trash/x", out, nullptr), "reject .trash/x", pass, fail);
        check(!ws_write(".trash/y", "x", nullptr), "ws_write inside .trash rejected", pass, fail);
    }

    // ---- write/read, mkdir, list ------------------------------------------
    {
        check(ws_write("note.txt", "hello", nullptr), "ws_write", pass, fail);
        std::string data;
        bool binary = true;
        check(ws_read("note.txt", data, binary, nullptr) && data == "hello" && !binary,
              "ws_read roundtrip", pass, fail);
        check(ws_mkdir("sub/deep", nullptr), "ws_mkdir", pass, fail);
        check(fs::is_directory(ws / "sub" / "deep", ec), "ws_mkdir created dir", pass, fail);

        std::vector<WsEntry> entries;
        check(ws_list("", entries, nullptr), "ws_list", pass, fail);
        bool saw_file = false, saw_dir = false;
        for (auto& e : entries) {
            if (e.path == "note.txt" && !e.dir) saw_file = true;
            if (e.path == "sub" && e.dir) saw_dir = true;
        }
        check(saw_file && saw_dir, "ws_list sees file and dir", pass, fail);
    }

    // ---- delete -> trash -> restore -> list -------------------------------
    {
        check(ws_write("gone.txt", "x", nullptr), "ws_write gone.txt", pass, fail);
        check(ws_delete("gone.txt", nullptr), "ws_delete", pass, fail);
        std::vector<WsEntry> trash;
        check(ws_trash_list(trash, nullptr) && !trash.empty(), "ws_trash_list", pass, fail);
        std::string entry = trash.empty() ? std::string() : trash.front().path;
        check(!entry.empty() && ws_restore(entry, nullptr), "ws_restore", pass, fail);

        std::vector<WsEntry> entries;
        check(ws_list("", entries, nullptr), "ws_list after restore", pass, fail);
        bool restored = false;
        for (auto& e : entries) {
            if (!e.dir && e.path.size() >= 8 &&
                e.path.compare(e.path.size() - 8, 8, "gone.txt") == 0)
                restored = true;
        }
        check(restored, "ws_list sees restored file", pass, fail);
    }

    // ---- store-only zip: local header, EOCD, member name ------------------
    {
        const std::string lh("PK\x03\x04", 4);
        const std::string eocd("PK\x05\x06", 4);
        check(ws_mkdir("zipdir", nullptr), "ws_mkdir zipdir", pass, fail);
        check(ws_write("zipdir/hello.txt", "zip body", nullptr), "ws_write zip member", pass, fail);
        std::string zip;
        check(ws_zip("zipdir", zip, nullptr), "ws_zip", pass, fail);
        check(zip.size() >= 22 && zip.compare(0, 4, lh) == 0, "zip starts with PK\\x03\\x04", pass,
              fail);
        check(zip.size() >= 22 && zip.compare(zip.size() - 22, 4, eocd) == 0,
              "zip ends with EOCD PK\\x05\\x06", pass, fail);
        check(zip.find("zipdir/hello.txt") != std::string::npos, "zip contains member name", pass,
              fail);
    }

    // ---- workspace quota (test override of the 2 GiB default) -------------
    {
        const uint64_t base = ws_usage_bytes();
        set_env("AULTRAI_WS_QUOTA_BYTES", std::to_string(base + 10).c_str());
        check(ws_write("quota_a.txt", "123456", nullptr), "quota: first write fits", pass, fail);
        check(!ws_write("quota_b.txt", "123456", nullptr), "quota: second write rejected", pass,
              fail);
        unset_env("AULTRAI_WS_QUOTA_BYTES");
    }

    // ---- conversations on disk: <root>/<date-time>/chat.json + workspace/ ----
    {
        const std::string id = "2026-12-24_06-15-42";
        const std::string doc = "{\"id\":\"" + id + "\",\"title\":\"t\",\"msgs\":[]}";
        std::string err;
        check(chat_save(id, doc, &err), "chat_save", pass, fail);
        check(fs::is_regular_file(ws / id / "chat.json", ec), "chat.json written in date-time folder",
              pass, fail);
        check(fs::is_directory(ws / id / "workspace", ec), "workspace/ created next to chat.json", pass,
              fail);
        std::vector<std::string> list;
        check(chat_list(list, &err) && list.size() == 1 && list[0] == doc,
              "chat_list returns the saved document", pass, fail);
        check(!chat_save("../bad", doc, &err), "chat_save rejects traversal id", pass, fail);
        check(!chat_save(id, "{\"id\":\"other\"}", &err), "chat_save rejects mismatched id", pass, fail);
        check(!chat_save(id, "not json", &err), "chat_save rejects invalid JSON", pass, fail);
        std::vector<WsEntry> centries;
        check(ws_list(id + "/workspace", centries, &err), "workspace folder lists by <id>/workspace",
              pass, fail);
        check(chat_delete(id, &err) && !fs::exists(ws / id, ec), "chat_delete removes chat.json + workspace",
              pass, fail);
        check(chat_list(list, &err) && list.empty(), "chat_list empty after delete", pass, fail);
    }

    // ---- profile: rev counter, stale write, force -------------------------
    {
        const fs::path profile = root / "profile.json";
        set_env("AULTRAI_PROFILE_PATH", profile.string().c_str());
        std::string json, err;
        uint64_t rev = 99;
        check(profile_load(json, rev, nullptr) && rev == 0, "profile_load fresh rev 0", pass, fail);

        uint64_t nrev = 0;
        check(profile_store("{\"a\":1}", 0, nrev, nullptr) && nrev == 1,
              "profile_store rev 1", pass, fail);
        check(!profile_store("{\"a\":2}", 0, nrev, &err) && err == "revision mismatch",
              "profile_store stale rev rejected", pass, fail);
        check(profile_store("{\"a\":3}", UINT64_MAX, nrev, nullptr) && nrev == 2,
              "profile_store force (UINT64_MAX)", pass, fail);

        // 16 MiB cap (checked before parsing/writing).
        const std::string big = "{\"x\":\"" + std::string(16u << 20, 'a') + "\"}";
        std::string cerr;
        uint64_t caprev = 0;
        check(!profile_store(big, UINT64_MAX, caprev, &cerr) && contains(cerr, "too large"),
              "profile 16 MiB cap", pass, fail);

        // A profile write can keep only mcpEnabled, never a command.
        const std::string evil =
            "{\"mcp\":{\"servers\":[{\"id\":\"x\",\"command\":\"evil\"}],\"mcpEnabled\":true}}";
        check(profile_store(evil, UINT64_MAX, nrev, nullptr), "profile mcp sanitized store", pass,
              fail);

        rev = 0;
        check(profile_load(json, rev, nullptr) && rev == 3, "profile_load sees rev 3", pass, fail);
        check(contains(json, "mcpEnabled") && !contains(json, "evil") && !contains(json, "servers"),
              "profile keeps only mcpEnabled", pass, fail);
        unset_env("AULTRAI_PROFILE_PATH");
    }

    // ---- static /ws/<path> content types -----------------------------------
    {
        std::string t; bool at = true;
        auto mime = [&](const char* p) { at = false; return ws_mime_type(p, t, at); };
        check(mime("chats/a/index.html") && t.rfind("text/html", 0) == 0 && !at,
              "mime html", pass, fail);
        check(mime("a/game.js") && t.rfind("text/javascript", 0) == 0, "mime js", pass, fail);
        check(mime("a/game.mjs") && t.rfind("text/javascript", 0) == 0, "mime mjs", pass, fail);
        check(mime("a/style.css") && t.rfind("text/css", 0) == 0, "mime css", pass, fail);
        check(mime("a/data.json") && t.rfind("application/json", 0) == 0, "mime json", pass, fail);
        check(mime("a/logo.svg") && t == "image/svg+xml", "mime svg", pass, fail);
        check(mime("a/pic.png") && t == "image/png", "mime png", pass, fail);
        check(mime("a/pic.jpeg") && t == "image/jpeg", "mime jpeg", pass, fail);
        check(mime("a/pic.webp") && t == "image/webp", "mime webp", pass, fail);
        check(mime("a/pic.ico") && t == "image/x-icon", "mime ico", pass, fail);
        check(mime("a/note.md") && t.rfind("text/plain", 0) == 0, "mime markdown", pass, fail);
        check(mime("a/mod.wasm") && t == "application/wasm", "mime wasm", pass, fail);
        check(mime("a/PAGE.HTML") && t.rfind("text/html", 0) == 0, "mime extension is case-insensitive", pass, fail);
        check(!mime("a/blob.bin") && t == "application/octet-stream" && at,
              "mime unknown is an attachment", pass, fail);
        check(!mime("a/noext") && t == "application/octet-stream" && at,
              "mime missing extension is an attachment", pass, fail);
    }

    fs::remove_all(root, ec);
}

int main() {
    int pass = 0, fail = 0;
    run_ext_tests(pass, fail);
    printf("\n%d passed, %d failed\n", pass, fail);
    return fail ? 1 : 0;
}
