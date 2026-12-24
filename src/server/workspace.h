// Sandboxed file workspace served to the UI and to model tools.
// Root: --workspace DIR, default <exe_dir>/chats.
// Each conversation lives in <root>/<date-time>/ with chat.json and workspace/.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace aul {

struct WsEntry {
    std::string path; // relative, '/' separators
    bool dir = false;
    uint64_t size = 0;
    int64_t mtime = 0;
};

void workspace_set_root(const std::string& dir);
std::string workspace_root();

// Resolve a relative path inside the root. Rejects absolute paths, drive
// letters, "..", and anything that escapes the root after canonicalisation.
bool ws_abs(const std::string& rel, std::string& out, std::string* err);

bool ws_list(const std::string& rel, std::vector<WsEntry>& out, std::string* err);
bool ws_read(const std::string& rel, std::string& data, bool& binary, std::string* err);
bool ws_write(const std::string& rel, const std::string& data, std::string* err);
bool ws_mkdir(const std::string& rel, std::string* err);
bool ws_delete(const std::string& rel, std::string* err); // moves into .trash/<stamp>/
bool ws_trash_list(std::vector<WsEntry>& out, std::string* err);
bool ws_restore(const std::string& trash_entry, std::string* err);
bool ws_zip(const std::string& rel, std::string& out, std::string* err); // store-only

uint64_t ws_usage_bytes();

} // namespace aul
