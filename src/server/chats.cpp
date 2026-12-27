// Server-side conversation storage (see chats.h).
#include "server/chats.h"
#include "server/json.h"
#include "server/profile.h"
#include "server/workspace.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>

namespace fs = std::filesystem;

namespace aul {

static constexpr size_t kMaxChat = 32u << 20; // 32 MiB per conversation

bool chat_id_valid(const std::string& id) {
    if (id.empty() || id.size() > 64) return false;
    auto alnum = [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
    };
    if (!alnum(id[0])) return false;
    for (char c : id)
        if (!alnum(c) && c != '_' && c != '-') return false;
    return true;
}

std::string chat_dir(const std::string& id) {
    if (!chat_id_valid(id)) return "";
    return (fs::path(workspace_root()) / id).string();
}

std::string chat_workspace_dir(const std::string& id) {
    const std::string dir = chat_dir(id);
    return dir.empty() ? "" : (fs::path(dir) / "workspace").string();
}

std::string chat_context_path(const std::string& id, bool with_tools) {
    const std::string dir = chat_dir(id);
    if (dir.empty()) return "";
    std::error_code ec;
    fs::create_directories(fs::path(dir), ec);
    return (fs::path(dir) / (with_tools ? "context.bin" : "context_notools.bin")).string();
}

std::string context_api_path(const std::string& model, const std::string& basis,
                              bool with_tools) {
    if (getenv("AULTRAI_NO_API_CONTEXT") != nullptr) return "";
    std::string s = model;
    s.push_back('\n');
    s.append(basis.data(), std::min<size_t>(basis.size(), 8192u));
    uint64_t h = 1469598103934665603ull;
    for (unsigned char ch : s) {
        h ^= ch;
        h *= 1099511628211ull;
    }
    char name[64];
    std::snprintf(name, sizeof(name), "%016llx_%s.bin", (unsigned long long)h,
                  with_tools ? "tools" : "notools");
    std::error_code ec;
    const fs::path cdir = fs::path(workspace_root()) / ".context";
    fs::create_directories(cdir, ec);
    return (cdir / name).string();
}

static bool read_chat_file(const fs::path& p, std::string& out) {
    std::error_code ec;
    if (!fs::is_regular_file(p, ec)) return false;
    const uintmax_t n = fs::file_size(p, ec);
    if (ec || n > kMaxChat) return false;
    std::ifstream f(p, std::ios::binary);
    if (!f) return false;
    out.resize((size_t)n);
    if (n) f.read(out.data(), (std::streamsize)n);
    return (bool)f;
}

bool chat_list(std::vector<std::string>& out, std::string* err) {
    out.clear();
    std::error_code ec;
    const fs::path root(workspace_root());
    fs::create_directories(root, ec);
    if (ec) {
        if (err) *err = "cannot create chats folder: " + ec.message();
        return false;
    }
    std::vector<std::string> ids;
    for (auto it = fs::directory_iterator(root, fs::directory_options::skip_permission_denied, ec);
         !ec && it != fs::directory_iterator(); it.increment(ec)) {
        if (!it->is_directory(ec)) continue;
        const std::string id = it->path().filename().string();
        if (!chat_id_valid(id)) continue; // skips .trash and other hidden entries
        ids.push_back(id);
    }
    std::sort(ids.begin(), ids.end());
    for (const std::string& id : ids) {
        std::string raw;
        if (!read_chat_file(fs::path(root) / id / "chat.json", raw)) continue;
        JV doc;
        if (!json_parse_full(raw, doc) || doc.type != JV::OBJ) continue;
        out.push_back(std::move(raw));
    }
    return true;
}

bool chat_save(const std::string& id, const std::string& json, std::string* err) {
    if (!chat_id_valid(id)) {
        if (err) *err = "invalid conversation id";
        return false;
    }
    if (json.size() > kMaxChat) {
        if (err) *err = "conversation too large (max 32 MiB)";
        return false;
    }
    JV doc;
    if (!json_parse_full(json, doc) || doc.type != JV::OBJ) {
        if (err) *err = "chat body must be a JSON object";
        return false;
    }
    if (const JV* jid = doc.get("id")) {
        if (jid->type != JV::STR || jid->str != id) {
            if (err) *err = "chat id does not match the path";
            return false;
        }
    }
    const fs::path dir = fs::path(workspace_root()) / id;
    std::error_code ec;
    fs::create_directories(dir / "workspace", ec);
    if (ec) {
        if (err) *err = "cannot create conversation folder: " + ec.message();
        return false;
    }
    return atomic_write_file((dir / "chat.json").string(), json, err);
}

bool chat_delete(const std::string& id, std::string* err) {
    if (!chat_id_valid(id)) {
        if (err) *err = "invalid conversation id";
        return false;
    }
    const fs::path dir = fs::path(workspace_root()) / id;
    std::error_code ec;
    if (!fs::exists(dir, ec)) return true;
    fs::remove_all(dir, ec);
    if (ec) {
        if (err) *err = "cannot delete conversation folder: " + ec.message();
        return false;
    }
    return true;
}

} // namespace aul
