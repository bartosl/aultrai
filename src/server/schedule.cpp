// Recurring scheduled tasks, part 1b (see schedule.h): the schedules.json
// store. One JSON document {"rev":N,"tasks":[...]}; every mutation bumps the
// revision under one mutex and replaces the file atomically (profile.cpp style).
#include "server/schedule.h"
#include "common.h"
#include "platform.h"
#include "server/profile.h"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>

namespace fs = std::filesystem;

namespace aul {

// ------------------------------------------------------------------ store ---
static std::mutex g_mu;
static std::string g_json;
static uint64_t g_rev = 0;
static bool g_loaded = false;
static constexpr size_t kMaxDoc = 4u << 20; // 4 MB

std::string schedules_path() {
    if (const char* p = std::getenv("AULTRAI_SCHEDULES_PATH"))
        if (*p) return p;
    std::string dir = plat::config_dir();
    if (dir.empty()) dir = ".";
    return (fs::path(dir) / "schedules.json").string();
}

static bool read_all(const std::string& p, std::string& out) {
    std::error_code ec;
    if (!fs::is_regular_file(p, ec)) return false;
    const uintmax_t n = fs::file_size(p, ec);
    if (ec || n > kMaxDoc) return false;
    std::ifstream f(p, std::ios::binary);
    if (!f) return false;
    out.resize((size_t)n);
    if (n) f.read(out.data(), (std::streamsize)n);
    return (bool)f;
}

std::string sched_safe_name(const std::string& s, const std::string& fallback) {
    std::string o;
    for (char c : s) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
                        c == '-' || c == '_';
        if (ok) o += c;
        if (o.size() >= 64) break;
    }
    return o.empty() ? fallback : o;
}

// Assumes g_mu is held. A missing file is an empty document; a corrupt one is
// an error (never silently overwritten), same policy as profile.json.
static bool load_locked(JV& doc, std::string* err) {
    if (!g_loaded) {
        std::string raw;
        if (!read_all(schedules_path(), raw)) {
            g_json = "{\"rev\":0,\"tasks\":[]}";
            g_rev = 0;
        } else {
            JV v;
            if (!json_parse(raw, v) || v.type != JV::OBJ) {
                if (err) *err = "schedules.json is not a JSON object";
                return false;
            }
            if (const JV* r = v.get("rev"))
                if (r->type == JV::NUM && r->num > 0) g_rev = (uint64_t)r->num;
            if (!v.get("tasks") || v.get("tasks")->type != JV::ARR) {
                JV a;
                a.type = JV::ARR;
                bool has = false;
                for (auto& kv : v.obj)
                    if (kv.first == "tasks") {
                        kv.second = a;
                        has = true;
                    }
                if (!has) v.obj.emplace_back("tasks", std::move(a));
            }
            g_json = jv_json(v);
        }
        g_loaded = true;
    }
    if (!json_parse(g_json, doc) || doc.type != JV::OBJ) {
        if (err) *err = "schedules.json is not a JSON object";
        return false;
    }
    return true;
}

static void put_num(JV& o, const char* k, double n) {
    for (auto& kv : o.obj)
        if (kv.first == k) {
            kv.second = JV{};
            kv.second.type = JV::NUM;
            kv.second.num = n;
            return;
        }
    JV v;
    v.type = JV::NUM;
    v.num = n;
    o.obj.emplace_back(k, std::move(v));
}

// Assumes g_mu is held and the current document was loaded.
static bool store_doc_locked(JV& doc, std::string* err) {
    const uint64_t next = g_rev + 1;
    put_num(doc, "rev", (double)next);
    const std::string out = jv_json(doc);
    if (out.size() > kMaxDoc) {
        if (err) *err = "schedules.json too large (max 4 MiB)";
        return false;
    }
    if (!atomic_write_file(schedules_path(), out, err)) return false;
    g_json = out;
    g_rev = next;
    g_loaded = true;
    return true;
}

bool schedules_load(std::string& json, uint64_t& rev, std::string* err) {
    std::lock_guard<std::mutex> lk(g_mu);
    JV doc;
    if (!load_locked(doc, err)) return false;
    json = g_json;
    rev = g_rev;
    return true;
}

bool schedules_store(const std::string& json, uint64_t expected_rev, uint64_t& new_rev,
                     std::string* err) {
    JV in;
    if (!json_parse(json, in) || in.type != JV::OBJ) {
        if (err) *err = "body must be a JSON object";
        return false;
    }
    std::lock_guard<std::mutex> lk(g_mu);
    JV cur;
    if (!load_locked(cur, err)) return false;
    if (expected_rev != UINT64_MAX && expected_rev != g_rev) {
        if (err) *err = "revision mismatch";
        return false;
    }
    if (!store_doc_locked(in, err)) return false;
    new_rev = g_rev;
    return true;
}

static int find_task(const JV& doc, const std::string& id) {
    const JV* ts = doc.get("tasks");
    if (!ts || ts->type != JV::ARR) return -1;
    for (size_t i = 0; i < ts->arr.size(); i++)
        if (const JV* v = ts->arr[i].get("id"))
            if (v->s() == id) return (int)i;
    return -1;
}

static void put(JV& o, const char* k, JV v) {
    for (auto& kv : o.obj)
        if (kv.first == k) {
            kv.second = std::move(v);
            return;
        }
    o.obj.emplace_back(k, std::move(v));
}

static JV vstr(const std::string& s) {
    JV v;
    v.type = JV::STR;
    v.str = s;
    return v;
}

static JV vnum(double n) {
    JV v;
    v.type = JV::NUM;
    v.num = n;
    return v;
}

static JV vbool(bool b) {
    JV v;
    v.type = JV::BOOL;
    v.b = b;
    return v;
}

static const char* const kRuntimeKeys[] = {"last_run", "last_status", "last_ms", "last_slot",
                                          "last_file"};

static bool is_runtime_key(const std::string& k) {
    for (const char* r : kRuntimeKeys)
        if (k == r) return true;
    return false;
}

static std::string gen_id(const JV& doc) {
    const SchedLocal now = sched_local_now();
    char base[48];
    snprintf(base, sizeof(base), "task-%04d%02d%02d-%02d%02d%02d", now.year, now.month, now.day,
             now.hour, now.minute, now.second);
    std::string id = base;
    for (int n = 2; find_task(doc, id) >= 0; n++) id = std::string(base) + "-" + std::to_string(n);
    return id;
}

// Validates and canonicalizes one task in place. Runtime fields come from
// `runtime_src` (update) or default to empty (create).
static bool normalize_task(JV& t, bool create, const JV* runtime_src, std::string* err) {
    auto fail = [&](const char* e) {
        if (err) *err = e;
        return false;
    };
    if (t.type != JV::OBJ) return fail("task must be a JSON object");
    std::string id = sched_safe_name(t.get("id") ? t.get("id")->s() : "", "");
    if (id.empty() && !create) return fail("missing id");
    if (!id.empty()) put(t, "id", vstr(id));
    std::string name = t.get("name") ? trim_ws(t.get("name")->s()) : "";
    if (name.empty()) name = "Scheduled task";
    if (name.size() > 120) name.resize(120);
    put(t, "name", vstr(name));
    std::string prompt = t.get("prompt") ? t.get("prompt")->s() : "";
    if (trim_ws(prompt).empty()) return fail("prompt is required");
    if (prompt.size() > (64u << 10)) return fail("prompt too large (max 64 KiB)");
    put(t, "prompt", vstr(prompt));
    SchedCron cron;
    const JV* cv = t.get("cron");
    if (!cv) return fail("cron is required");
    if (!sched_cron_parse(*cv, cron, err)) return false;
    put(t, "cron", sched_cron_jv(cron));
    put(t, "conv", vstr(sched_safe_name(t.get("conv") ? t.get("conv")->s() : "", "scheduled")));
    put(t, "model", vstr(t.get("model") ? t.get("model")->s() : ""));
    put(t, "tools", vbool(t.get("tools") ? t.get("tools")->flag(true) : true));
    put(t, "mcp", vbool(t.get("mcp") ? t.get("mcp")->flag(true) : true));
    put(t, "enabled", vbool(t.get("enabled") ? t.get("enabled")->flag(true) : true));
    for (const char* k : kRuntimeKeys) {
        const JV* src = runtime_src ? runtime_src->get(k) : nullptr;
        if (src) put(t, k, *src);
        else put(t, k, std::string(k) == "last_ms" ? vnum(0) : vstr(""));
    }
    // Drop unknown/extra keys: the store only holds fields the server knows.
    static const char* const kKeep[] = {"id", "name", "prompt", "cron", "conv", "model",
                                       "tools", "mcp", "enabled", "last_run", "last_status",
                                       "last_ms", "last_slot", "last_file"};
    std::vector<std::pair<std::string, JV>> kept;
    for (const char* k : kKeep)
        if (const JV* v = t.get(k)) kept.emplace_back(k, *v);
    t.obj = std::move(kept);
    return true;
}

bool schedules_create(const JV& task, std::string& id, uint64_t& rev, std::string* err) {
    std::lock_guard<std::mutex> lk(g_mu);
    JV doc;
    if (!load_locked(doc, err)) return false;
    JV t = task;
    if (t.type != JV::OBJ) {
        if (err) *err = "task must be a JSON object";
        return false;
    }
    id = sched_safe_name(t.get("id") ? t.get("id")->s() : "", "");
    if (id.empty()) id = gen_id(doc);
    if (find_task(doc, id) >= 0) {
        if (err) *err = "task id already exists";
        return false;
    }
    put(t, "id", vstr(id));
    if (!normalize_task(t, true, nullptr, err)) return false;
    for (auto& kv : doc.obj)
        if (kv.first == "tasks") kv.second.arr.push_back(t);
    if (!store_doc_locked(doc, err)) return false;
    rev = g_rev;
    return true;
}

bool schedules_update(const std::string& id, const JV& task, uint64_t expect_rev, uint64_t& rev,
                      std::string* err) {
    if (task.type != JV::OBJ) {
        if (err) *err = "task must be a JSON object";
        return false;
    }
    std::lock_guard<std::mutex> lk(g_mu);
    JV doc;
    if (!load_locked(doc, err)) return false;
    if (expect_rev != UINT64_MAX && expect_rev != g_rev) {
        if (err) *err = "revision mismatch";
        return false;
    }
    const int idx = find_task(doc, id);
    if (idx < 0) {
        if (err) *err = "not found";
        return false;
    }
    JV cur = doc.get("tasks")->arr[(size_t)idx];
    JV merged = cur;
    for (const auto& kv : task.obj) {
        if (kv.first == "rev" || is_runtime_key(kv.first) || kv.first == "id") continue;
        put(merged, kv.first.c_str(), kv.second);
    }
    if (!normalize_task(merged, false, &cur, err)) return false;
    put(merged, "id", vstr(id));
    for (auto& kv : doc.obj)
        if (kv.first == "tasks") kv.second.arr[(size_t)idx] = merged;
    if (!store_doc_locked(doc, err)) return false;
    rev = g_rev;
    return true;
}

bool schedules_delete(const std::string& id, uint64_t& rev, std::string* err) {
    std::lock_guard<std::mutex> lk(g_mu);
    JV doc;
    if (!load_locked(doc, err)) return false;
    if (find_task(doc, id) < 0) {
        if (err) *err = "not found";
        return false;
    }
    for (auto& kv : doc.obj) {
        if (kv.first != "tasks") continue;
        auto& a = kv.second.arr;
        a.erase(std::remove_if(a.begin(), a.end(),
                               [&](const JV& t) {
                                   const JV* v = t.get("id");
                                   return v && v->s() == id;
                               }),
                a.end());
    }
    if (!store_doc_locked(doc, err)) return false;
    rev = g_rev;
    return true;
}

bool schedules_get(const std::string& id, JV& task, std::string* err) {
    std::lock_guard<std::mutex> lk(g_mu);
    JV doc;
    if (!load_locked(doc, err)) return false;
    const int idx = find_task(doc, id);
    if (idx < 0) {
        if (err) *err = "not found";
        return false;
    }
    task = doc.get("tasks")->arr[(size_t)idx];
    return true;
}

bool schedules_patch(const std::string& id, const JV& patch, std::string* err) {
    if (patch.type != JV::OBJ) {
        if (err) *err = "patch must be a JSON object";
        return false;
    }
    for (const auto& kv : patch.obj)
        if (!is_runtime_key(kv.first)) {
            if (err) *err = "only last_* fields can be patched: " + kv.first;
            return false;
        }
    std::lock_guard<std::mutex> lk(g_mu);
    JV doc;
    if (!load_locked(doc, err)) return false;
    const int idx = find_task(doc, id);
    if (idx < 0) {
        if (err) *err = "not found";
        return false;
    }
    for (auto& kv : doc.obj) {
        if (kv.first != "tasks") continue;
        JV& t = kv.second.arr[(size_t)idx];
        for (const auto& p : patch.obj) put(t, p.first.c_str(), p.second);
    }
    return store_doc_locked(doc, err);
}

} // namespace aul
