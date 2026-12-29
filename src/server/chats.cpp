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

std::string model_context_slug(const std::string& model) {
    if (model.empty()) return "";
    // Take basename (handles both '/' and '\')
    size_t slash = model.find_last_of("/\\");
    std::string base = (slash == std::string::npos) ? model : model.substr(slash + 1);
    // Strip trailing ".gguf" (case-insensitive)
    if (base.size() > 5) {
        std::string tail = base.substr(base.size() - 5);
        for (char& c : tail)
            if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
        if (tail == ".gguf") base.resize(base.size() - 5);
    }
    std::string slug;
    slug.reserve(std::min<size_t>(base.size(), 64u));
    bool prev_us = false;
    for (unsigned char ch : base) {
        const bool ok = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
                        (ch >= '0' && ch <= '9') || ch == '-' || ch == '.' || ch == '_';
        if (ok) {
            if (ch == '_' && prev_us) continue;
            slug.push_back((char)ch);
            prev_us = (ch == '_');
        } else if (!slug.empty() && !prev_us) {
            slug.push_back('_');
            prev_us = true;
        }
        if (slug.size() >= 64u) break;
    }
    while (!slug.empty() && (slug.back() == '_' || slug.back() == '.' || slug.back() == '-'))
        slug.pop_back();
    while (!slug.empty() && (slug.front() == '_' || slug.front() == '.' || slug.front() == '-'))
        slug.erase(0, 1);
    return slug;
}

std::string chat_context_path(const std::string& id, bool with_tools, const std::string& model) {
    const std::string dir = chat_dir(id);
    if (dir.empty()) return "";
    std::error_code ec;
    fs::create_directories(fs::path(dir), ec);
    const std::string slug = model_context_slug(model);
    std::string fname;
    if (!slug.empty()) {
        fname = "context_" + slug + (with_tools ? "_tools.bin" : "_notools.bin");
    } else {
        fname = with_tools ? "context.bin" : "context_notools.bin";
    }
    return (fs::path(dir) / fname).string();
}

std::string context_cache_dir() {
    if (const char* env = getenv("AULTRAI_CONTEXT_DIR")) {
        if (*env) return std::string(env);
    }
    return (fs::path(workspace_root()) / ".context").string();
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
    char hash_buf[32];
    std::snprintf(hash_buf, sizeof(hash_buf), "%016llx", (unsigned long long)h);
    const std::string slug = model_context_slug(model);
    std::string name;
    if (!slug.empty()) {
        name = slug + "__" + hash_buf + (with_tools ? "_tools.bin" : "_notools.bin");
    } else {
        name = std::string(hash_buf) + (with_tools ? "_tools.bin" : "_notools.bin");
    }
    std::error_code ec;
    const fs::path cdir(context_cache_dir());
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
