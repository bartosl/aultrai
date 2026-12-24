// Server-side scheduler (see sched_run.h and schedule.h).
//
// One thread ticks every 15 s. A due task runs through the normal chat pipeline
// by driving route_v1_chat() with a synthetic request/response pair - the same
// prompt building, sampling defaults, tool parsing and routing as a real
// /v1/chat/completions call, so the two paths can never drift. Tool rounds
// (MCP tools merged when the task has `mcp` on) execute here, and every run is
// written to <chats root>/<conv>/.schedules/<task-id>/<yyyy-mm-dd_HHMM>.md
// (i.e. <exe_dir>/chats/<conv>/.schedules/... by default).
#include "server/sched_run.h"
#include "server/app.h"
#include "server/json.h"
#include "server/mcp.h"
#include "server/routes.h"
#include "server/schedule.h"
#include "server/workspace.h"
#include "common.h"

#include <httplib.h>
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <set>
#include <thread>
#include <vector>

namespace aul {
namespace {

constexpr int kTickSeconds = 15;
constexpr int kWaitSeconds = 600; // engine busy: wait this long, then "missed"
constexpr int kMaxRounds = 12;    // same tool-round budget as the web agent loop
constexpr int kMaxTokens = 1024;
constexpr size_t kMaxToolResult = 8000;

std::mutex g_ctl;
std::condition_variable g_cv;
std::thread g_thread;
bool g_started = false, g_halt = false;
std::set<std::string> g_run_now;

long long epoch_now() {
    using namespace std::chrono;
    return (long long)duration_cast<seconds>(system_clock::now().time_since_epoch()).count();
}

JV vstr(const std::string& s) {
    JV v;
    v.type = JV::STR;
    v.str = s;
    return v;
}

JV vnum(double n) {
    JV v;
    v.type = JV::NUM;
    v.num = n;
    return v;
}

JV vbool(bool b) {
    JV v;
    v.type = JV::BOOL;
    v.b = b;
    return v;
}

bool task_enabled(const JV& t) {
    return t.get("enabled") ? t.get("enabled")->flag(true) : true;
}

std::string task_id(const JV& t) { return t.get("id") ? t.get("id")->s() : ""; }

// ------------------------------------------------------------------ tools ---
struct ToolBind {
    std::string server;
    std::string name, params;
};

// The engine's MCP tools as bindings. Duplicate names across servers keep the
// first server (the model can only call one tool by name).
std::vector<ToolBind> mcp_tool_bindings() {
    std::vector<ToolBind> out;
    JV v;
    if (!json_parse(mcp_tools_json(), v) || v.type != JV::ARR) return out;
    std::set<std::string> seen;
    for (const JV& t : v.arr) {
        const std::string server = t.get("server") ? t.get("server")->s() : "";
        const std::string name = t.get("name") ? t.get("name")->s() : "";
        if (server.empty() || name.empty() || !seen.insert(name).second) continue;
        ToolBind b;
        b.server = server;
        b.name = name;
        const JV* schema = t.get("schema");
        b.params = schema && schema->type == JV::OBJ ? jv_json(*schema)
                                                    : "{\"type\":\"object\",\"properties\":{}}";
        out.push_back(std::move(b));
    }
    return out;
}

JV tools_request_json(const std::vector<ToolBind>& binds) {
    JV arr;
    arr.type = JV::ARR;
    for (const auto& b : binds) {
        JV fn;
        fn.type = JV::OBJ;
        fn.obj.emplace_back("name", vstr(b.name));
        fn.obj.emplace_back("description", vstr("MCP tool from server " + b.server));
        JV params;
        if (!json_parse(b.params, params) || params.type != JV::OBJ) {
            params = JV{};
            params.type = JV::OBJ;
        }
        fn.obj.emplace_back("parameters", std::move(params));
        JV tool;
        tool.type = JV::OBJ;
        tool.obj.emplace_back("type", vstr("function"));
        tool.obj.emplace_back("function", std::move(fn));
        arr.arr.push_back(std::move(tool));
    }
    return arr;
}

JV msg_user(const std::string& text) {
    JV m;
    m.type = JV::OBJ;
    m.obj.emplace_back("role", vstr("user"));
    m.obj.emplace_back("content", vstr(text));
    return m;
}

JV msg_tool(const std::string& id, const std::string& content) {
    JV m;
    m.type = JV::OBJ;
    m.obj.emplace_back("role", vstr("tool"));
    m.obj.emplace_back("tool_call_id", vstr(id));
    m.obj.emplace_back("content", vstr(content));
    return m;
}

std::string abbreviate(std::string s, size_t max) {
    if (s.size() <= max) return s;
    size_t n = max;
    while (n > 0 && ((unsigned char)s[n] & 0xC0) == 0x80) n--; // keep UTF-8 whole
    s.resize(n);
    s += "\n…[truncated]";
    return s;
}

// ------------------------------------------------------------- one round ----
// Drives the real /v1 chat handler. The synthetic Request carries only the
// body (the handler reads nothing else) and the Response body is the JSON a
// normal client would receive.
bool chat_round(App& app, const JV& req, int lock_wait_s, JV& message, std::string& err) {
    httplib::Request hreq;
    hreq.method = "POST";
    hreq.path = "/v1/chat/completions";
    hreq.body = jv_json(req);
    httplib::Response hres;
    route_v1_chat(app, hreq, hres, lock_wait_s);
    // A direct handler call leaves the status unset (-1) on success; errors are
    // always explicit 4xx/5xx codes.
    if (hres.status >= 400) {
        JV e;
        if (json_parse(hres.body, e)) {
            if (const JV* er = e.get("error")) {
                const JV* m = er->get("message");
                err = m ? m->s() : er->s();
            }
        }
        if (err.empty()) err = "HTTP " + std::to_string(hres.status);
        return false;
    }
    JV doc;
    if (!json_parse(hres.body, doc)) {
        err = "invalid response JSON";
        return false;
    }
    const JV* ch = doc.get("choices");
    if (!ch || ch->type != JV::ARR || ch->arr.empty()) {
        err = "empty response";
        return false;
    }
    const JV* m = ch->arr[0].get("message");
    if (!m || m->type != JV::OBJ) {
        err = "response has no message";
        return false;
    }
    message = *m;
    return true;
}

// --------------------------------------------------------------- one task ---
static void patch_status(const std::string& id, const std::string& status, const std::string& run,
                         double ms, const std::string& slot, const std::string& file) {
    JV p;
    p.type = JV::OBJ;
    p.obj.emplace_back("last_run", vstr(run));
    p.obj.emplace_back("last_status", vstr(status));
    p.obj.emplace_back("last_ms", vnum(ms));
    if (!slot.empty()) p.obj.emplace_back("last_slot", vstr(slot));
    if (!file.empty()) p.obj.emplace_back("last_file", vstr(file));
    schedules_patch(id, p, nullptr);
}

static std::string output_rel(const std::string& conv, const std::string& id,
                              const SchedLocal& at) {
    char stamp[32];
    snprintf(stamp, sizeof(stamp), "%04d-%02d-%02d_%02d%02d", at.year, at.month, at.day, at.hour,
             at.minute);
    std::string rel = conv + "/.schedules/" + id + "/" + stamp + ".md";
    std::string data;
    bool bin = false;
    for (int n = 2; n < 100 && ws_read(rel, data, bin, nullptr); n++)
        rel = conv + "/.schedules/" + id + "/" + stamp + "-" + std::to_string(n) + ".md";
    return rel;
}

static std::string format_output(const JV& task, const SchedLocal& started,
                                 const std::string& model, const std::string& status,
                                 const std::string& errmsg, const std::string& answer,
                                 const std::string& trace, double ms, int rounds) {
    const std::string name = task.get("name") ? task.get("name")->s() : "Scheduled task";
    const std::string prompt = task.get("prompt") ? task.get("prompt")->s() : "";
    char d[32];
    snprintf(d, sizeof(d), "%.0f", ms);
    std::string md = "# " + name + "\n\n";
    md += "- task: " + task_id(task) + "\n";
    md += "- started: " + sched_local_iso(started) + "\n";
    md += "- model: " + model + "\n";
    md += "- status: " + status + "\n";
    md += "- duration: " + std::string(d) + " ms\n";
    md += "- rounds: " + std::to_string(rounds) + "\n";
    if (!errmsg.empty()) md += "- error: " + errmsg + "\n";
    md += "\n## Prompt\n\n" + prompt + "\n\n## Answer\n\n" + answer + "\n";
    if (!trace.empty()) md += "\n## Tool trace\n\n" + trace;
    return md;
}

static void run_task(App& app, const JV& task, bool manual, const std::string& slot_key,
                     int lock_wait_s) {
    const std::string id = task_id(task);
    if (id.empty()) return;
    const double t0 = now_ms();
    const SchedLocal started = sched_local_now();
    const std::string prompt = task.get("prompt") ? task.get("prompt")->s() : "";
    const std::string conv = task.get("conv") ? task.get("conv")->s("scheduled") : "scheduled";
    const bool use_tools = task.get("tools") ? task.get("tools")->flag(true) : true;
    const bool use_mcp = task.get("mcp") ? task.get("mcp")->flag(true) : true;
    const std::string want_model = task.get("model") ? task.get("model")->s() : "";
    const std::string model = app.current_model();

    std::string status = "error", errmsg, answer, trace;
    int rounds = 0;
    if (app.load_state.load() == 1) {
        status = "missed";
        errmsg = "model is still loading";
    } else if (!app.engine) {
        status = manual ? "error" : "missed";
        errmsg = "no model loaded";
    } else if (!want_model.empty() && want_model != model) {
        status = "error";
        errmsg = "requested model is not loaded: " + want_model;
    } else {
        std::vector<ToolBind> binds;
        if (use_tools && use_mcp) binds = mcp_tool_bindings();
        const JV tools = tools_request_json(binds);
        JV msgs;
        msgs.type = JV::ARR;
        msgs.arr.push_back(msg_user(prompt));
        std::string last_fp;
        status = "ok";
        for (int round = 0; round < kMaxRounds; round++) {
            rounds = round + 1;
            JV req;
            req.type = JV::OBJ;
            req.obj.emplace_back("messages", msgs);
            req.obj.emplace_back("max_tokens", vnum(kMaxTokens));
            req.obj.emplace_back("stream", vbool(false));
            if (!binds.empty()) req.obj.emplace_back("tools", tools);
            JV message;
            std::string err;
            if (!chat_round(app, req, lock_wait_s, message, err)) {
                status = err == "engine busy" ? "missed" : "error";
                errmsg = err;
                break;
            }
            msgs.arr.push_back(message);
            if (const JV* c = message.get("content"))
                if (c->type == JV::STR) answer += c->str;
            const JV* calls = message.get("tool_calls");
            if (!calls || calls->type != JV::ARR || calls->arr.empty()) break;
            bool no_progress = false;
            for (const JV& tc : calls->arr) {
                const std::string call_id = tc.get("id") ? tc.get("id")->s() : "";
                const JV* f = tc.get("function");
                if (!f) f = &tc;
                const std::string name = f->get("name") ? f->get("name")->s() : "";
                std::string args = "{}";
                if (const JV* a = f->get("arguments"))
                    args = a->type == JV::STR ? a->str : jv_json(*a);
                std::string out, err2;
                bool ok = false;
                for (const auto& b : binds)
                    if (b.name == name) {
                        ok = mcp_call(b.server, name, args, out, &err2);
                        break;
                    }
                if (!ok && out.empty())
                    out = "error: " + (err2.empty() ? "unknown tool " + name : err2);
                const std::string fp = name + "|" + args + "|" + (ok ? "ok" : "error");
                if (!ok && fp == last_fp) no_progress = true;
                last_fp = ok ? std::string() : fp;
                trace += "### round " + std::to_string(round + 1) + " · " + name + " · " +
                         (ok ? "ok" : "error") + "\n\narguments:\n```json\n" + abbreviate(args, 2000) +
                         "\n```\n\nresult:\n```\n" + abbreviate(out, kMaxToolResult) + "\n```\n\n";
                msgs.arr.push_back(msg_tool(call_id, abbreviate(out, kMaxToolResult)));
            }
            if (no_progress) {
                status = "error";
                errmsg = "no progress: the same tool call failed twice";
                break;
            }
            if (round + 1 >= kMaxRounds) {
                status = "error";
                errmsg = "tool-round budget exhausted";
            }
        }
    }

    const double ms = now_ms() - t0;
    std::string file;
    if (rounds > 0) {
        const std::string md = format_output(task, started, model, status, errmsg, answer, trace, ms,
                                            rounds);
        const std::string rel = output_rel(conv, id, started);
        std::string werr;
        if (ws_write(rel, md, &werr)) file = rel;
        else logi("[sched] %s: cannot write %s: %s", id.c_str(), rel.c_str(), werr.c_str());
    }
    patch_status(id, status, sched_local_iso(started), ms, manual ? "" : slot_key, file);
    logi("[sched] %s (%s): %s%s%s %.0f ms", id.c_str(), manual ? "run now" : "scheduled",
         status.c_str(), errmsg.empty() ? "" : " - ", errmsg.c_str(), ms);
}

// -------------------------------------------------------------------- tick ---
static void tick(App& app, const SchedLocal& now, long long now_epoch, long long now_wall,
                 long long prev_wall) {
    std::string doc;
    uint64_t rev = 0;
    if (!schedules_load(doc, rev, nullptr)) return;
    JV d;
    if (!json_parse(doc, d)) return;
    const JV* ts = d.get("tasks");
    if (!ts || ts->type != JV::ARR) return;
    const std::vector<JV> tasks = ts->arr;

    std::set<std::string> manual;
    {
        std::lock_guard<std::mutex> lk(g_ctl);
        manual.swap(g_run_now);
    }
    for (const auto& t : tasks)
        if (manual.count(task_id(t))) run_task(app, t, true, "", kWaitSeconds);

    for (const auto& t : tasks) {
        if (!task_enabled(t)) continue;
        SchedCron c;
        const JV* cv = t.get("cron");
        if (!cv || !sched_cron_parse(*cv, c, nullptr)) continue;
        const SchedSlot slot = sched_slot(c, now, now_epoch);
        const std::string last_slot = t.get("last_slot") ? t.get("last_slot")->s() : "";
        if (slot.key.empty() || slot.key == last_slot) continue;
        const SlotState st = sched_slot_state(slot, now_wall, prev_wall, kWaitSeconds);
        if (st == SlotState::NotDue) continue;
        const std::string id = task_id(t);
        if (id.empty()) continue;
        const std::string iso = sched_local_iso(now);
        if (st == SlotState::Missed) {
            patch_status(id, "missed", iso, 0, slot.key, "");
            logi("[sched] %s: missed (slot %s is older than %d s)", id.c_str(), slot.key.c_str(),
                 kWaitSeconds);
            continue;
        }
        if (app.load_state.load() == 1) continue; // loading: keep waiting inside the window
        if (!app.engine) {
            patch_status(id, "missed", iso, 0, slot.key, "");
            logi("[sched] %s: missed (no model loaded)", id.c_str());
            continue;
        }
        {
            // Busy engine: leave the task pending; the next tick retries until
            // the wait window closes.
            std::unique_lock<std::timed_mutex> lk(app.eng, std::defer_lock);
            if (!lk.try_lock_for(std::chrono::milliseconds(0))) continue;
        }
        // Claim the slot before the run: a crash cannot fire it twice.
        patch_status(id, "running", iso, 0, slot.key, "");
        const int wait = std::max(1, kWaitSeconds - (int)(now_wall - slot.wall));
        run_task(app, t, false, slot.key, wait);
    }
}

// -------------------------------------------------------------------- loop ---
static void loop(App& app) {
    long long prev_wall = sched_local_epoch(sched_local_now());
    bool first = true;
    for (;;) {
        {
            std::unique_lock<std::mutex> lk(g_ctl);
            g_cv.wait_for(lk, std::chrono::seconds(kTickSeconds));
            if (g_halt) return;
        }
        const SchedLocal now = sched_local_now();
        const long long now_epoch = epoch_now();
        const long long now_wall = sched_local_epoch(now);
        if (first) {
            prev_wall = now_wall; // startup: an old slot is judged by the wait policy
            first = false;
        }
        tick(app, now, now_epoch, now_wall, prev_wall);
        prev_wall = now_wall;
    }
}

} // namespace

void sched_start(App& app) {
    std::lock_guard<std::mutex> lk(g_ctl);
    if (g_started) return;
    g_halt = false;
    g_started = true;
    g_thread = std::thread([&app] { loop(app); });
    logi("[sched] scheduler started (tick %d s)", kTickSeconds);
}

void sched_stop() {
    std::thread t;
    {
        std::lock_guard<std::mutex> lk(g_ctl);
        if (!g_started) return;
        g_halt = true;
        g_cv.notify_all();
        t = std::move(g_thread);
        g_started = false;
    }
    if (t.joinable()) t.join();
}

bool sched_active() {
    std::lock_guard<std::mutex> lk(g_ctl);
    return g_started;
}

void sched_wake() {
    std::lock_guard<std::mutex> lk(g_ctl);
    g_cv.notify_all();
}

bool sched_request_run(const std::string& id) {
    if (id.empty()) return false;
    std::lock_guard<std::mutex> lk(g_ctl);
    if (!g_started) return false;
    g_run_now.insert(id);
    g_cv.notify_all();
    return true;
}

} // namespace aul
