// Server-side profile storage (see profile.h).
#include "server/profile.h"
#include "common.h"
#include "platform.h"
#include "server/json.h"

#include <filesystem>
#include <fstream>
#include <mutex>

namespace fs = std::filesystem;

namespace aul {

static std::mutex g_mu;
static std::string g_json = "{}";
static uint64_t g_rev = 0;
static bool g_loaded = false;
static constexpr size_t kMaxProfile = 32u << 20; // 32 MB

std::string profile_path() {
    // Test/config override: point the store at an explicit file.
    if (const char* p = std::getenv("AULTRAI_PROFILE_PATH"))
        if (*p) return p;
    std::string dir = plat::config_dir();
    if (dir.empty()) dir = ".";
    return (fs::path(dir) / "profile.json").string();
}

static bool read_all(const std::string& p, std::string& out) {
    std::error_code ec;
    if (!fs::is_regular_file(p, ec)) return false;
    const uintmax_t n = fs::file_size(p, ec);
    if (ec || n > kMaxProfile) return false;
    std::ifstream f(p, std::ios::binary);
    if (!f) return false;
    out.resize((size_t)n);
    if (n) f.read(out.data(), (std::streamsize)n);
    return (bool)f;
}

static bool write_atomic(const std::string& p, const std::string& data, std::string* err) {
    std::error_code ec;
    fs::path parent = fs::path(p).parent_path();
    if (!parent.empty()) fs::create_directories(parent, ec);
    const std::string tmp = p + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) {
            if (err) *err = "cannot open " + tmp;
            return false;
        }
        f.write(data.data(), (std::streamsize)data.size());
        f.flush();
        if (!f) {
            if (err) *err = "write failed";
            return false;
        }
    }
    fs::rename(tmp, p, ec);
    if (ec) {
        fs::remove(p, ec);
        ec.clear();
        fs::rename(tmp, p, ec);
        if (ec) {
            if (err) *err = "rename failed: " + ec.message();
            return false;
        }
    }
    return true;
}

bool profile_load(std::string& json, uint64_t& rev, std::string* err) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (!g_loaded) {
        std::string raw;
        if (!read_all(profile_path(), raw)) {
            g_json = "{}";
            g_rev = 0;
        } else {
            JV v;
            if (!json_parse(raw, v) || v.type != JV::OBJ) {
                if (err) *err = "profile.json is not a JSON object";
                return false;
            }
            if (const JV* r = v.get("rev"))
                if (r->type == JV::NUM && r->num > 0) g_rev = (uint64_t)r->num;
            g_json = raw;
        }
        g_loaded = true;
    }
    json = g_json;
    rev = g_rev;
    return true;
}

bool profile_store(const std::string& json, uint64_t expected_rev, uint64_t& new_rev,
                   std::string* err) {
    JV v;
    if (!json_parse(json, v) || v.type != JV::OBJ) {
        if (err) *err = "body must be a JSON object";
        return false;
    }
    std::lock_guard<std::mutex> lk(g_mu);
    if (!g_loaded) {
        // Load once so a stale client cannot clobber an existing file.
        std::string raw;
        if (read_all(profile_path(), raw)) {
            JV old;
            if (json_parse(raw, old) && old.type == JV::OBJ) {
                if (const JV* r = old.get("rev"))
                    if (r->type == JV::NUM && r->num > 0) g_rev = (uint64_t)r->num;
            }
        }
        g_loaded = true;
    }
    // UINT64_MAX means "force": /api/profile?force=1 skips the revision check.
    if (expected_rev != UINT64_MAX && expected_rev != g_rev) {
        if (err) *err = "revision mismatch";
        return false;
    }
    const uint64_t next = g_rev + 1;
    // Replace/insert the revision field.
    bool seen = false;
    for (auto& kv : v.obj) {
        if (kv.first == "rev") {
            kv.second.type = JV::NUM;
            kv.second.num = (double)next;
            seen = true;
        }
    }
    if (!seen) {
        JV r;
        r.type = JV::NUM;
        r.num = (double)next;
        v.obj.emplace_back("rev", std::move(r));
    }
    const std::string out = jv_json(v);
    if (!write_atomic(profile_path(), out, err)) return false;
    g_json = out;
    g_rev = next;
    new_rev = next;
    return true;
}

bool profile_export_to(const std::string& dst, std::string* err) {
    std::lock_guard<std::mutex> lk(g_mu);
    return write_atomic(dst, g_json, err);
}

bool profile_import_from(const std::string& src, std::string* err) {
    std::string raw;
    if (!read_all(src, raw)) {
        if (err) *err = "cannot read " + src;
        return false;
    }
    JV v;
    if (!json_parse(raw, v) || v.type != JV::OBJ) {
        if (err) *err = "not a JSON object";
        return false;
    }
    std::lock_guard<std::mutex> lk(g_mu);
    if (!g_loaded) {
        std::string cur;
        if (read_all(profile_path(), cur)) {
            JV old;
            if (json_parse(cur, old) && old.type == JV::OBJ) {
                if (const JV* r = old.get("rev"))
                    if (r->type == JV::NUM && r->num > 0) g_rev = (uint64_t)r->num;
            }
        }
        g_loaded = true;
    }
    const uint64_t next = g_rev + 1;
    bool seen = false;
    for (auto& kv : v.obj) {
        if (kv.first == "rev") {
            kv.second.type = JV::NUM;
            kv.second.num = (double)next;
            seen = true;
        }
    }
    if (!seen) {
        JV r;
        r.type = JV::NUM;
        r.num = (double)next;
        v.obj.emplace_back("rev", std::move(r));
    }
    const std::string out = jv_json(v);
    if (!write_atomic(profile_path(), out, err)) return false;
    g_json = out;
    g_rev = next;
    return true;
}

} // namespace aul
