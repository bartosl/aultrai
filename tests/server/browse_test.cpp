// Unit tests for /api/browse's read-only directory listing (src/server/browse.cpp).
// No engine, no GPU, no server: pure filesystem + JSON.
//
// Build: tests\server\build_browse.bat
// Run:   build\server\browse_test.exe
#include "server/browse.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

using namespace aul;
namespace fs = std::filesystem;

static int g_pass = 0, g_fail = 0;

static void check(bool ok, const char* name) {
    if (ok) {
        g_pass++;
        printf("[ OK ] %s\n", name);
        return;
    }
    g_fail++;
    printf("[FAIL] %s\n", name);
}

int main() {
    std::error_code ec;
    const fs::path base = fs::temp_directory_path(ec);
    if (ec) {
        printf("[FAIL] temp directory: %s\n", ec.message().c_str());
        return 1;
    }
    const fs::path root = base / ("aultrai_browse_test_" + std::to_string((long long)fs::file_time_type::clock::now().time_since_epoch().count()));
    fs::create_directories(root / "zdir", ec);
    fs::create_directories(root / "adir", ec);
    std::ofstream(root / "a.gguf") << "x";
    std::ofstream(root / "b.gguf") << "x";
    std::ofstream(root / "note.txt") << "x";

    {
        const BrowseResult r = browse_dir(root.string());
        check(r.ok(), "existing dir: ok");
        check(r.path == root.lexically_normal().string(), "existing dir: normalized path");
        check(r.dirs.size() == 2 && fs::path(r.dirs[0]).filename() == "adir" &&
                  fs::path(r.dirs[1]).filename() == "zdir",
              "existing dir: subdirectories sorted");
        check(r.files.size() == 2 && fs::path(r.files[0]).filename() == "a.gguf" &&
                  fs::path(r.files[1]).filename() == "b.gguf",
              "existing dir: only *.gguf, sorted");
    }
    {
        const BrowseResult r = browse_dir((root / "missing").string());
        check(!r.ok(), "missing dir: rejected");
        check(r.error.find("not found") != std::string::npos, "missing dir: clear error");
    }
    {
        const BrowseResult r = browse_dir((root / "a.gguf").string());
        check(!r.ok(), "file path: rejected");
        check(r.error.find("not a directory") != std::string::npos, "file path: clear error");
    }
    {
        const BrowseResult r = browse_dir("");
        check(r.ok() && r.path == fs::current_path().lexically_normal().string(),
              "empty path: current working directory");
    }
    {
        const BrowseResult r = browse_dir(root.string());
        const std::string j = browse_json(r);
        check(j.find("\"path\":") != std::string::npos && j.find("\"dirs\":[") != std::string::npos &&
                  j.find("\"files\":[") != std::string::npos,
              "json: has path/dirs/files");
        check(j.find("a.gguf") != std::string::npos && j.find("note.txt") == std::string::npos,
              "json: contains gguf, excludes txt");
    }

    fs::remove_all(root, ec);
    printf("\n%d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
