#include "server/browse.h"

#include "server/json.h"

#include <algorithm>
#include <cctype>
#include <filesystem>

namespace aul {
namespace fs = std::filesystem;

static bool is_gguf(const fs::path& p) {
    std::string ext = p.extension().string();
    for (char& c : ext) c = (char)std::tolower((unsigned char)c);
    return ext == ".gguf";
}

BrowseResult browse_dir(const std::string& path) {
    BrowseResult r;
    std::error_code ec;
    fs::path p = path.empty() ? fs::current_path(ec) : fs::path(path);
    if (ec) {
        r.error = "cannot resolve current directory: " + ec.message();
        return r;
    }
    if (!fs::exists(p, ec) || ec) {
        r.error = "path not found: " + p.string();
        return r;
    }
    if (!fs::is_directory(p, ec) || ec) {
        r.error = "not a directory: " + p.string();
        return r;
    }
    r.path = p.lexically_normal().string();

    fs::directory_iterator it(p, fs::directory_options::skip_permission_denied, ec);
    const fs::directory_iterator end;
    while (!ec && it != end) {
        const fs::directory_entry de = *it;
        std::error_code tec;
        if (de.is_directory(tec) && !tec) {
            r.dirs.push_back(de.path().string());
        } else if (de.is_regular_file(tec) && !tec && is_gguf(de.path())) {
            r.files.push_back(de.path().string());
        }
        it.increment(ec);
    }
    if (ec) {
        r.error = "cannot read directory: " + p.string() + ": " + ec.message();
        r.dirs.clear();
        r.files.clear();
        return r;
    }

    const auto by_name = [](const std::string& a, const std::string& b) {
        return fs::path(a).filename().string() < fs::path(b).filename().string();
    };
    std::sort(r.dirs.begin(), r.dirs.end(), by_name);
    std::sort(r.files.begin(), r.files.end(), by_name);
    return r;
}

std::string browse_json(const BrowseResult& b) {
    std::string o = "{\"path\":" + jstr(b.path) + ",\"dirs\":[";
    for (size_t i = 0; i < b.dirs.size(); i++) {
        if (i) o += ',';
        o += jstr(b.dirs[i]);
    }
    o += "],\"files\":[";
    for (size_t i = 0; i < b.files.size(); i++) {
        if (i) o += ',';
        o += jstr(b.files[i]);
    }
    o += "]}";
    return o;
}

} // namespace aul
