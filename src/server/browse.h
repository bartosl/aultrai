// Read-only directory browser for the web UI (/api/browse).
// Lists immediate subdirectories and *.gguf files; no shell, no globbing.
#pragma once
#include <string>
#include <vector>

namespace aul {

struct BrowseResult {
    std::string path;  // normalized directory that was listed
    std::string error; // empty = ok
    std::vector<std::string> dirs;  // full paths, sorted by name
    std::vector<std::string> files; // full paths of *.gguf, sorted by name
    bool ok() const { return error.empty(); }
};

// path empty = current working directory. Read-only; never creates or writes.
BrowseResult browse_dir(const std::string& path);

// {"path":...,"dirs":[...],"files":[...]}
std::string browse_json(const BrowseResult& b);

} // namespace aul
