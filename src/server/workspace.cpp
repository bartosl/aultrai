// Sandboxed workspace implementation (see workspace.h).
#include "server/workspace.h"
#include "common.h"
#include "platform.h"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <mutex>

namespace fs = std::filesystem;

namespace aul {

static std::mutex g_mu;
static std::string g_root;
static constexpr uint64_t kMaxFile = 8ull << 20;   // 8 MB per file
static constexpr uint64_t kMaxZip = 512ull << 20;  // 512 MB per archive
static constexpr uint64_t kMaxWorkspace = 2ull << 30; // 2 GiB total

static uint64_t workspace_quota() {
    // Test hook: keep the production default unless explicitly overridden.
    const char* e = std::getenv("AULTRAI_WS_QUOTA_BYTES");
    if (e && *e) {
        char* end = nullptr;
        const unsigned long long v = std::strtoull(e, &end, 10);
        if (end && *end == '\0' && v > 0) return (uint64_t)v;
    }
    return kMaxWorkspace;
}
static constexpr int kMaxDepth = 4;
static constexpr size_t kMaxEntries = 2000;

std::string workspace_root() {
    std::lock_guard<std::mutex> lk(g_mu);
    if (!g_root.empty()) return g_root;
    // Everything chat-related lives next to the executable:
    //   <exe_dir>/chats/<date-time>/chat.json
    //   <exe_dir>/chats/<date-time>/workspace/...
    // --workspace DIR overrides the chats root (workspace_set_root below).
    std::string dir = plat::exe_dir();
    if (dir.empty()) dir = ".";
    g_root = (fs::path(dir) / "chats").string();
    std::error_code ec;
    fs::create_directories(g_root, ec);
    return g_root;
}

void workspace_set_root(const std::string& dir) {
    std::lock_guard<std::mutex> lk(g_mu);
    g_root = dir;
    std::error_code ec;
    fs::create_directories(g_root, ec);
}

static std::string lower(std::string s) {
    for (auto& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

static bool under_root(const fs::path& root, const fs::path& p) {
    std::string r = root.string(), q = p.string();
#ifdef _WIN32
    r = lower(r);
    q = lower(q);
#endif
    if (q == r) return true;
    if (q.size() <= r.size()) return false;
    if (q.compare(0, r.size(), r) != 0) return false;
    char sep = q[r.size()];
    return sep == '/' || sep == '\\';
}

bool ws_abs(const std::string& rel, std::string& out, std::string* err) {
    std::string r = rel;
    for (auto& c : r)
        if (c == '\\') c = '/';
    if (r.find('\0') != std::string::npos || r.find(':') != std::string::npos) {
        if (err) *err = "invalid path";
        return false;
    }
    if (!r.empty() && r[0] == '/') {
        if (err) *err = "absolute path";
        return false;
    }
    // segment check
    size_t i = 0;
    while (i <= r.size()) {
        size_t j = r.find('/', i);
        if (j == std::string::npos) j = r.size();
        const std::string seg = r.substr(i, j - i);
        if (seg == "..") {
            if (err) *err = "path escapes the workspace";
            return false;
        }
        i = j + 1;
    }
    // The trash is server-managed; only its dedicated endpoints may touch it.
    const size_t slash = r.find('/');
    if (r.substr(0, slash) == ".trash") {
        if (err) *err = "reserved path";
        return false;
    }
    std::error_code ec;
    const fs::path root = fs::weakly_canonical(fs::path(workspace_root()), ec);
    fs::path p = fs::weakly_canonical(root / fs::path(r), ec);
    if (!under_root(root, p)) {
        if (err) *err = "path escapes the workspace";
        return false;
    }
    out = p.string();
    return true;
}

uint64_t ws_usage_bytes() {
    std::error_code ec;
    uint64_t total = 0;
    const fs::path root = fs::weakly_canonical(fs::path(workspace_root()), ec);
    for (auto it = fs::recursive_directory_iterator(
             root, fs::directory_options::skip_permission_denied, ec);
         !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
        if (!it->is_regular_file(ec)) continue;
        if (it->path().generic_string().find("/.trash/") != std::string::npos) continue;
        total += (uint64_t)it->file_size(ec);
    }
    return total;
}

static void walk(const fs::path& root, const fs::path& dir, int depth, std::vector<WsEntry>& out,
                 std::string* err) {
    std::error_code ec;
    std::vector<WsEntry> level;
    for (auto it = fs::directory_iterator(dir, fs::directory_options::skip_permission_denied, ec);
         !ec && it != fs::directory_iterator(); it.increment(ec)) {
        if (out.size() + level.size() >= kMaxEntries) break;
        const fs::path p = it->path();
        const std::string name = p.filename().string();
        if (name == ".trash") continue;
        WsEntry e;
        e.path = fs::relative(p, root, ec).generic_string();
        e.dir = it->is_directory(ec);
        if (!e.dir) e.size = (uint64_t)it->file_size(ec);
        const auto ft = it->last_write_time(ec);
        e.mtime = (int64_t)ft.time_since_epoch().count();
        level.push_back(std::move(e));
    }
    std::sort(level.begin(), level.end(), [](const WsEntry& a, const WsEntry& b) {
        if (a.dir != b.dir) return a.dir > b.dir;
        return a.path < b.path;
    });
    for (auto& e : level) {
        const bool is_dir = e.dir;
        out.push_back(e);
        if (is_dir && depth + 1 < kMaxDepth)
            walk(root, fs::path(root) / fs::path(e.path), depth + 1, out, err);
    }
}

bool ws_list(const std::string& rel, std::vector<WsEntry>& out, std::string* err) {
    std::string abs;
    if (!ws_abs(rel, abs, err)) return false;
    std::error_code ec;
    if (!fs::is_directory(abs, ec)) {
        // Conversation workspace folders (chats/<id>/workspace) are created
        // on demand too, so the panel shows the (empty) folder instead of an
        // error even before the first file or chat.json write lands.
        std::string r = rel;
        for (auto& c : r) if (c == '\\') c = '/';
        while (!r.empty() && r.front() == '/') r.erase(r.begin());
        while (!r.empty() && r.back() == '/') r.pop_back();
        bool conv_root = false;
        const size_t sep = r.find('/');
        if (sep != std::string::npos && r.compare(sep + 1, std::string::npos, "workspace") == 0) {
            const std::string id = r.substr(0, sep);
            conv_root = !id.empty() && id != ".." && id != "." && id[0] != '.';
        }
        if (conv_root) {
            fs::create_directories(abs, ec);
            if (!ec && fs::is_directory(abs, ec)) { out.clear(); return true; }
        }
        if (err) *err = "not a directory";
        return false;
    }
    out.clear();
    const fs::path root = fs::weakly_canonical(fs::path(workspace_root()), ec);
    walk(root, fs::path(abs), 0, out, err);
    return true;
}

bool ws_read(const std::string& rel, std::string& data, bool& binary, std::string* err) {
    std::string abs;
    if (!ws_abs(rel, abs, err)) return false;
    std::error_code ec;
    if (!fs::is_regular_file(abs, ec)) {
        if (err) *err = "not a file";
        return false;
    }
    const uintmax_t n = fs::file_size(abs, ec);
    if (ec || n > kMaxFile) {
        if (err) *err = "file too large";
        return false;
    }
    std::ifstream f(abs, std::ios::binary);
    if (!f) {
        if (err) *err = "cannot open";
        return false;
    }
    data.resize((size_t)n);
    if (n) f.read(data.data(), (std::streamsize)n);
    if (!f) {
        if (err) *err = "read failed";
        return false;
    }
    binary = false;
    for (size_t i = 0; i < data.size() && i < 4096; i++)
        if (data[i] == '\0') binary = true;
    return true;
}

bool ws_write(const std::string& rel, const std::string& data, std::string* err) {
    if (data.size() > kMaxFile) {
        if (err) *err = "file too large";
        return false;
    }
    std::string abs;
    if (!ws_abs(rel, abs, err)) return false;
    std::error_code ec;
    uint64_t usage = ws_usage_bytes();
    uint64_t old = 0;
    if (fs::is_regular_file(abs, ec)) old = (uint64_t)fs::file_size(abs, ec);
    usage = usage >= old ? usage - old : 0;
    if (usage + data.size() > workspace_quota()) {
        if (err) *err = "workspace quota exceeded (2 GiB)";
        return false;
    }
    fs::path parent = fs::path(abs).parent_path();
    if (!parent.empty()) fs::create_directories(parent, ec);
    const std::string tmp = abs + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) {
            if (err) *err = "cannot create file";
            return false;
        }
        f.write(data.data(), (std::streamsize)data.size());
        f.flush();
        if (!f) {
            if (err) *err = "write failed";
            return false;
        }
    }
    fs::rename(tmp, abs, ec);
    if (ec) {
        fs::remove(abs, ec);
        ec.clear();
        fs::rename(tmp, abs, ec);
        if (ec) {
            if (err) *err = "rename failed";
            return false;
        }
    }
    return true;
}

bool ws_mkdir(const std::string& rel, std::string* err) {
    std::string abs;
    if (!ws_abs(rel, abs, err)) return false;
    std::error_code ec;
    fs::create_directories(abs, ec);
    if (ec) {
        if (err) *err = "mkdir failed";
        return false;
    }
    return true;
}

bool ws_delete(const std::string& rel, std::string* err) {
    std::string abs;
    if (!ws_abs(rel, abs, err)) return false;
    std::error_code ec;
    if (!fs::exists(abs, ec)) {
        if (err) *err = "not found";
        return false;
    }
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::system_clock::now().time_since_epoch())
                        .count();
    const fs::path trash = fs::path(workspace_root()) / ".trash" / std::to_string(ms);
    fs::create_directories(trash, ec);
    const fs::path dst = trash / fs::path(rel).filename();
    fs::rename(abs, dst, ec);
    if (ec) {
        // Cross-device or a directory in use: copy is not worth it here.
        if (err) *err = "delete failed: " + ec.message();
        return false;
    }
    return true;
}

bool ws_trash_list(std::vector<WsEntry>& out, std::string* err) {
    std::error_code ec;
    out.clear();
    const fs::path trash = fs::path(workspace_root()) / ".trash";
    if (!fs::is_directory(trash, ec)) return true;
    for (auto it = fs::directory_iterator(trash, fs::directory_options::skip_permission_denied, ec);
         !ec && it != fs::directory_iterator(); it.increment(ec)) {
        WsEntry e;
        e.path = it->path().filename().string();
        e.dir = it->is_directory(ec);
        if (!e.dir) e.size = (uint64_t)it->file_size(ec);
        out.push_back(std::move(e));
        if (out.size() >= 200) break;
    }
    return true;
}

bool ws_restore(const std::string& trash_entry, std::string* err) {
    if (trash_entry.empty() || trash_entry.find("..") != std::string::npos ||
        trash_entry.find('/') != std::string::npos ||
        trash_entry.find('\\') != std::string::npos) {
        if (err) *err = "invalid trash entry";
        return false;
    }
    // The trash root is resolved explicitly; ws_abs() deliberately rejects it.
    const fs::path src = fs::path(workspace_root()) / ".trash" / trash_entry;
    std::error_code ec;
    if (!fs::exists(src, ec)) {
        if (err) *err = "not found";
        return false;
    }
    fs::path dst = fs::path(workspace_root()) / src.filename();
    for (int i = 1; fs::exists(dst, ec) && i < 100; i++)
        dst = fs::path(workspace_root()) / (src.filename().string() + "." + std::to_string(i));
    fs::rename(src, dst, ec);
    if (ec) {
        if (err) *err = "restore failed";
        return false;
    }
    return true;
}

// ---- store-only ZIP writer -------------------------------------------------

static uint32_t crc_table[256];
static bool crc_ready = false;

static void crc_init() {
    if (crc_ready) return;
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = i;
        for (int k = 0; k < 8; k++) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
        crc_table[i] = c;
    }
    crc_ready = true;
}

static uint32_t crc32_of(const std::string& s) {
    crc_init();
    uint32_t c = 0xFFFFFFFFu;
    for (unsigned char ch : s) c = crc_table[(c ^ ch) & 0xFF] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

static void put16(std::string& o, uint16_t v) {
    o.push_back((char)(v & 0xFF));
    o.push_back((char)((v >> 8) & 0xFF));
}
static void put32(std::string& o, uint32_t v) {
    for (int i = 0; i < 4; i++) o.push_back((char)((v >> (8 * i)) & 0xFF));
}

bool ws_zip(const std::string& rel, std::string& out, std::string* err) {
    std::string abs;
    if (!ws_abs(rel, abs, err)) return false;
    std::error_code ec;
    if (!fs::exists(abs, ec)) {
        if (err) *err = "not found";
        return false;
    }
    struct Item {
        std::string name;
        std::string data;
        uint32_t crc;
        uint32_t off;
    };
    std::vector<Item> items;
    uint64_t total = 0;
    const fs::path root = fs::weakly_canonical(fs::path(workspace_root()), ec);
    auto add_file = [&](const fs::path& p) -> bool {
        const uintmax_t n = fs::file_size(p, ec);
        if (ec) return true;
        if (total + (uint64_t)n > kMaxZip) {
            if (err) *err = "workspace too large for one archive";
            return false;
        }
        std::ifstream f(p, std::ios::binary);
        if (!f) return true;
        Item it;
        it.data.resize((size_t)n);
        if (n) f.read(it.data.data(), (std::streamsize)n);
        if (!f) return true;
        it.name = fs::relative(p, root, ec).generic_string();
        it.crc = crc32_of(it.data);
        total += (uint64_t)n;
        items.push_back(std::move(it));
        return true;
    };
    if (fs::is_regular_file(abs, ec)) {
        if (!add_file(fs::path(abs))) return false;
    } else {
        for (auto it = fs::recursive_directory_iterator(
                 abs, fs::directory_options::skip_permission_denied, ec);
             !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
            if (it->is_regular_file(ec) && it->path().generic_string().find("/.trash/") == std::string::npos)
                if (!add_file(it->path())) return false;
            if (items.size() > 4096) break;
        }
    }
    out.clear();
    const uint16_t tm = 0, dt = 0x21; // constant timestamp (1980-01-01)
    for (auto& it : items) {
        it.off = (uint32_t)out.size();
        put32(out, 0x04034b50u);
        put16(out, 20);
        put16(out, 0);
        put16(out, 0); // store
        put16(out, tm);
        put16(out, dt);
        put32(out, it.crc);
        put32(out, (uint32_t)it.data.size());
        put32(out, (uint32_t)it.data.size());
        put16(out, (uint16_t)it.name.size());
        put16(out, 0);
        out += it.name;
        out += it.data;
    }
    const uint32_t cd_off = (uint32_t)out.size();
    for (auto& it : items) {
        put32(out, 0x02014b50u);
        put16(out, 20);
        put16(out, 20);
        put16(out, 0);
        put16(out, 0);
        put16(out, tm);
        put16(out, dt);
        put32(out, it.crc);
        put32(out, (uint32_t)it.data.size());
        put32(out, (uint32_t)it.data.size());
        put16(out, (uint16_t)it.name.size());
        put16(out, 0);
        put16(out, 0);
        put16(out, 0);
        put16(out, 0);
        put32(out, 0);
        put32(out, it.off);
        out += it.name;
    }
    const uint32_t cd_size = (uint32_t)out.size() - cd_off;
    put32(out, 0x06054b50u);
    put16(out, 0);
    put16(out, 0);
    put16(out, (uint16_t)items.size());
    put16(out, (uint16_t)items.size());
    put32(out, cd_size);
    put32(out, cd_off);
    put16(out, 0);
    return true;
}

} // namespace aul
