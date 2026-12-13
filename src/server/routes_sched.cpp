// Scheduled-task API (see routes_sched.h): CRUD on schedules.json, "Run now"
// and the last-run output. Runs happen on the scheduler thread, never in the
// HTTP worker, so a long generation cannot hold the request open.
#include "server/routes_sched.h"
#include "server/app.h"
#include "server/json.h"
#include "server/sched_run.h"
#include "server/schedule.h"
#include "server/workspace.h"

#include <cstdint>

namespace aul {
namespace {

void deny_remote(httplib::Response& res) {
    res.status = 403;
    res.set_content(
        "{\"error\":\"local requests only; set AULTRAI_ALLOW_REMOTE_TOOLS=1 to override\"}",
        "application/json");
}

void fail(httplib::Response& res, int code, const std::string& e) {
    res.status = code;
    res.set_content("{\"error\":" + jstr(e) + "}", "application/json");
}

void ok_rev(httplib::Response& res, uint64_t rev) {
    res.set_content("{\"ok\":true,\"rev\":" + std::to_string(rev) + "}", "application/json");
}

} // namespace

void register_sched_routes(httplib::Server& svr, App& app, bool tools_local) {
    svr.Get("/api/schedules", [tools_local, &app](const httplib::Request&, httplib::Response& res) {
        if (!tools_local) {
            deny_remote(res);
            return;
        }
        std::string doc, err;
        uint64_t rev = 0;
        if (!schedules_load(doc, rev, &err)) {
            fail(res, 500, err);
            return;
        }
        // Advertise whether a run is even possible right now; the UI must say
        // "server must be running with a loaded model" honestly.
        JV v;
        if (!json_parse(doc, v) || v.type != JV::OBJ) v = JV{};
        v.type = JV::OBJ;
        JV s;
        s.type = JV::OBJ;
        {
            JV m;
            m.type = JV::STR;
            m.str = app.current_model();
            s.obj.emplace_back("model", std::move(m));
        }
        auto flag = [&s](const char* k, bool b) {
            JV x;
            x.type = JV::BOOL;
            x.b = b;
            s.obj.emplace_back(k, std::move(x));
        };
        flag("model_loaded", app.engine != nullptr);
        flag("loading", app.load_state.load() == 1);
        flag("scheduler", sched_active());
        bool has = false;
        for (auto& kv : v.obj)
            if (kv.first == "server") {
                kv.second = s;
                has = true;
            }
        if (!has) v.obj.emplace_back("server", std::move(s));
        res.set_header("Cache-Control", "no-store");
        res.set_content(jv_json(v), "application/json");
    });

    svr.Post("/api/schedules", [tools_local](const httplib::Request& req,
                                             httplib::Response& res) {
        if (!tools_local) {
            deny_remote(res);
            return;
        }
        JV task;
        if (!json_parse(req.body, task) || task.type != JV::OBJ) {
            fail(res, 400, "body must be a JSON object");
            return;
        }
        std::string id, err;
        uint64_t rev = 0;
        if (!schedules_create(task, id, rev, &err)) {
            fail(res, err == "task id already exists" ? 409 : 400, err);
            return;
        }
        sched_wake();
        res.set_content(
            "{\"ok\":true,\"id\":" + jstr(id) + ",\"rev\":" + std::to_string(rev) + "}",
            "application/json");
    });

    svr.Put(R"(/api/schedules/([^/]+))", [tools_local](const httplib::Request& req,
                                                      httplib::Response& res) {
        if (!tools_local) {
            deny_remote(res);
            return;
        }
        JV task;
        if (!json_parse(req.body, task) || task.type != JV::OBJ) {
            fail(res, 400, "body must be a JSON object");
            return;
        }
        // Optional optimistic concurrency: a body "rev" must match the store.
        uint64_t expect = UINT64_MAX;
        if (const JV* r = task.get("rev"))
            if (r->type == JV::NUM) expect = (uint64_t)r->num;
        uint64_t rev = 0;
        std::string err;
        if (!schedules_update(req.matches[1], task, expect, rev, &err)) {
            fail(res, err == "not found" ? 404 : (err == "revision mismatch" ? 409 : 400), err);
            return;
        }
        sched_wake();
        ok_rev(res, rev);
    });

    svr.Delete(R"(/api/schedules/([^/]+))", [tools_local](const httplib::Request& req,
                                                         httplib::Response& res) {
        if (!tools_local) {
            deny_remote(res);
            return;
        }
        uint64_t rev = 0;
        std::string err;
        if (!schedules_delete(req.matches[1], rev, &err)) {
            fail(res, err == "not found" ? 404 : 400, err);
            return;
        }
        sched_wake();
        ok_rev(res, rev);
    });

    svr.Post(R"(/api/schedules/([^/]+)/run)", [tools_local](const httplib::Request& req,
                                                           httplib::Response& res) {
        if (!tools_local) {
            deny_remote(res);
            return;
        }
        JV t;
        std::string err;
        if (!schedules_get(req.matches[1], t, &err)) {
            fail(res, 404, err);
            return;
        }
        if (!sched_request_run(req.matches[1])) {
            fail(res, 409, "scheduler is not running");
            return;
        }
        res.set_content("{\"ok\":true,\"queued\":true}", "application/json");
    });

    svr.Get(R"(/api/schedules/([^/]+)/last)", [tools_local, &app](const httplib::Request& req,
                                                                 httplib::Response& res) {
        if (!tools_local) {
            deny_remote(res);
            return;
        }
        JV t;
        std::string err;
        if (!schedules_get(req.matches[1], t, &err)) {
            fail(res, 404, err);
            return;
        }
        auto field = [&t](const char* k, const char* d) {
            return t.get(k) ? t.get(k)->s(d) : std::string(d);
        };
        const std::string file = field("last_file", "");
        std::string out = "{\"id\":" + jstr(req.matches[1]) +
                          ",\"last_run\":" + jstr(field("last_run", "")) +
                          ",\"last_status\":" + jstr(field("last_status", "")) +
                          ",\"last_slot\":" + jstr(field("last_slot", "")) +
                          ",\"last_file\":" + jstr(file) +
                          ",\"last_ms\":" + std::to_string((long long)(t.get("last_ms") ? t.get("last_ms")->n(0) : 0)) +
                          ",\"model\":" + jstr(app.current_model()) +
                          ",\"model_loaded\":" + (app.engine ? "true" : "false");
        if (!file.empty()) {
            std::string data, werr;
            bool binary = false;
            if (ws_read(file, data, binary, &werr))
                out += ",\"output\":" + jstr(data);
            else
                out += ",\"output_error\":" + jstr(werr);
        }
        out += "}";
        res.set_header("Cache-Control", "no-store");
        res.set_content(out, "application/json");
    });
}

} // namespace aul
