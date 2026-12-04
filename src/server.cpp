// HTTP server + web UI (README 6.8): chat over SSE, model picker, /metrics.
#include "server.h"
#include "model.h"
#include "gguf.h"
#include "server/json.h"
#include "server/web.h"
#include "server/tools.h"
#include "server/models.h"
#include "server/app.h"
#include "server/gen.h"
#include "server/routes.h"
#include "server/webui_html.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winhttp.h>

#if defined(_MSC_VER)
#pragma warning(push, 0)
#endif
#include <httplib.h>
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <thread>
#include <chrono>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <unordered_map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace aul {

std::atomic<bool> g_stop{false};

namespace fs = std::filesystem;

// Standalone web/ directory next to the executable (or the CWD). The release
// ships it, so editing web/ does not require rebuilding the engine; the bundled
// kIndexHtml remains the fallback for a lone .exe.
static std::string web_dir() {
    std::error_code ec;
    if (fs::exists("web/index.html", ec)) return "web";
    char buf[MAX_PATH];
    DWORD n = GetModuleFileNameA(nullptr, buf, MAX_PATH);
    if (n > 0 && n < MAX_PATH) {
        fs::path p = fs::path(buf).parent_path() / "web";
        if (fs::exists(p / "index.html", ec)) return p.string();
    }
    return "";
}

static bool send_web_file(const std::string& dir, const char* name, const char* mime,
                          httplib::Response& res) {
    std::ifstream f(fs::path(dir) / name, std::ios::binary);
    if (!f) return false;
    std::string data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    res.set_header("Cache-Control", "no-cache");
    res.set_content(data, mime);
    return true;
}

// Hedgehog extension shipped next to the executable (or in the CWD). The
// extension polls /api/extension/version and can copy this folder over the one
// Chrome loaded, then call chrome.runtime.reload().
static std::string ext_dir() {
    std::error_code ec;
    if (fs::exists("extension/manifest.json", ec)) return "extension";
    char buf[MAX_PATH];
    DWORD n = GetModuleFileNameA(nullptr, buf, MAX_PATH);
    if (n > 0 && n < MAX_PATH) {
        fs::path p = fs::path(buf).parent_path() / "extension";
        if (fs::exists(p / "manifest.json", ec)) return p.string();
    }
    return "";
}

static std::string read_small(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return "";
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

static std::string ext_version(const std::string& dir) {
    if (dir.empty()) return "";
    JV j;
    if (!json_parse(read_small(fs::path(dir) / "manifest.json"), j)) return "";
    auto* v = j.get("version");
    return v ? v->s() : "";
}

static bool is_hedgehog_dir(const std::string& dir) {
    if (dir.empty()) return false;
    return read_small(fs::path(dir) / "manifest.json").find("aultrai hedgehog") !=
           std::string::npos;
}

// ---------------------------------------------------------------- mini JSON



// A parameter value stays a JSON scalar/object when it parses as one (numbers,
// true/false/null, quoted strings, nested objects), otherwise it is a string.
int serve(const ServeOptions& opt_in) {
    App app;
    app.opt = opt_in;
    app.models_dir = opt_in.models_dir;

    // pick the model: explicit path, else the best supported one in models/
    std::string path = opt_in.model;
    if (path.empty()) {
        auto models = list_models(app.models_dir);
        double best = -1;
        for (auto& m : models) {
            if (!m.supported) continue;
            if (m.gb > best) {
                best = m.gb;
                path = m.path;
            }
        }
        if (path.empty()) {
            logi("[serve] no supported model found in '%s'", app.models_dir.c_str());
            for (auto& m : models)
                logi("[serve]   %s: %s", m.name.c_str(), m.supported ? "ok" : m.reason.c_str());
            fail("no supported GGUF model found");
        }
    }
    std::string err;
    if (!app.load(path, &err)) fail("cannot load model '%s': %s", path.c_str(), err.c_str());

    httplib::Server svr;
    // The standalone web/ UI runs from file:// or another port.
    svr.set_default_headers({{"Access-Control-Allow-Origin", "*"}});
    svr.set_read_timeout(60, 0);
    svr.set_write_timeout(0, 0);
    svr.set_payload_max_length(4 * 1024 * 1024);
    svr.new_task_queue = [] { return new httplib::ThreadPool(8); };

    svr.Get("/", [](const httplib::Request&, httplib::Response& res) {
        // Prefer the web/ folder shipped next to the exe (edits apply without a
        // rebuild); fall back to the copy bundled into the binary.
        res.set_header("Cache-Control", "no-cache");
        const std::string dir = web_dir();
        if (!dir.empty() && send_web_file(dir, "index.html", "text/html; charset=utf-8", res))
            return;
        res.set_content(kIndexHtml, "text/html; charset=utf-8");
    });
    svr.Get("/style.css", [](const httplib::Request&, httplib::Response& res) {
        const std::string dir = web_dir();
        if (dir.empty() || !send_web_file(dir, "style.css", "text/css; charset=utf-8", res))
            res.status = 404;
    });
    svr.Get("/app.js", [](const httplib::Request&, httplib::Response& res) {
        const std::string dir = web_dir();
        if (dir.empty() ||
            !send_web_file(dir, "app.js", "application/javascript; charset=utf-8", res))
            res.status = 404;
    });
    svr.Get("/logo.svg", [](const httplib::Request&, httplib::Response& res) {
        const std::string dir = web_dir();
        if (dir.empty() || !send_web_file(dir, "logo.svg", "image/svg+xml", res))
            res.status = 404;
    });

    svr.Get("/health", [&app](const httplib::Request&, httplib::Response& res) {
        res.set_content("{\"ok\":true,\"model\":" + jstr(app.model_name) + "}", "application/json");
    });

    svr.Get("/metrics", [&app](const httplib::Request&, httplib::Response& res) {
        res.set_content(app.metrics_json(), "application/json");
    });

    // Tools for the standalone UI: internet access through the server.
    svr.Get("/api/fetch", [](const httplib::Request& req, httplib::Response& res) {
        std::string url = req.get_param_value("url");
        if (url.empty()) { res.status = 400; res.set_content("missing url", "text/plain"); return; }
        std::string body;
        bool hit = cache_get("f:" + url, body);
        if (!hit) {
            body = win_http_get(url, 200 * 1024);
            if (!body.empty()) cache_put("f:" + url, body);
        }
        if (body.empty()) { res.status = 502; res.set_content("fetch failed", "text/plain; charset=utf-8"); return; }
        res.set_header("X-Cache", hit ? "hit" : "miss");
        res.set_content(body, "text/plain; charset=utf-8");
    });
    svr.Get("/api/search", [](const httplib::Request& req, httplib::Response& res) {
        std::string q = req.get_param_value("q");
        if (q.empty()) { res.status = 400; res.set_content("missing q", "text/plain"); return; }
        std::string body;
        std::string key = "s:" + q;
        bool hit = cache_get(key, body);
        if (!hit) {
            body = win_http_get("https://html.duckduckgo.com/html/?q=" + q, 400 * 1024);
            if (!body.empty()) {
                body = html_to_text(body, 12000);
                cache_put(key, body);
            }
        }
        if (body.empty()) { res.status = 502; res.set_content("search failed", "text/plain; charset=utf-8"); return; }
        res.set_header("X-Cache", hit ? "hit" : "miss");
        res.set_content(body, "text/plain; charset=utf-8");
    });

    svr.Get("/api/models", [&app](const httplib::Request&, httplib::Response& res) {
        auto models = list_models(app.models_dir);
        std::string out = "{\"current\":" + jstr(app.model_name) + ",\"ctx\":" +
                          std::to_string(app.opt.ctx) + ",\"models\":[";
        for (size_t i = 0; i < models.size(); i++) {
            auto& m = models[i];
            char gb[32];
            snprintf(gb, sizeof(gb), "%.2f", m.gb);
            if (i) out += ",";
            out += "{\"name\":" + jstr(m.name) + ",\"arch\":" + jstr(m.arch) + ",\"quant\":" +
                   jstr(m.quant) + ",\"mixed\":" + (m.mixed ? "true" : "false") + ",\"mix\":" +
                   jstr(m.mix) + ",\"gb\":" + gb + ",\"supported\":" + (m.supported ? "true" : "false") +
                   ",\"reason\":" + jstr(m.reason) + "}";
        }
        out += "]}";
        res.set_content(out, "application/json");
    });

    // ---------------- hedgehog extension: version + self-update ----------------
    // The extension compares this with its own manifest version. An unpacked
    // Chrome extension cannot update itself, but it CAN ask this server to copy
    // the newer files over its folder and then call chrome.runtime.reload().
    svr.Get("/api/extension/version", [](const httplib::Request&, httplib::Response& res) {
        std::string ver = ext_version(ext_dir());
        if (const char* o = getenv("AULTRAI_EXT_VERSION")) ver = o;  // test hook
        if (ver.empty()) {
            res.status = 404;
            res.set_content("{\"ok\":false,\"error\":\"extension folder not found next to the engine\"}",
                            "application/json");
            return;
        }
        res.set_header("Cache-Control", "no-cache");
        res.set_content("{\"ok\":true,\"name\":\"aultrai hedgehog\",\"version\":" + jstr(ver) + "}",
                        "application/json");
    });

    svr.Post("/api/extension/update", [](const httplib::Request& req, httplib::Response& res) {
        // Writing files from HTTP is only acceptable for the local machine.
        if (req.remote_addr != "127.0.0.1" && req.remote_addr != "::1") {
            res.status = 403;
            res.set_content("{\"ok\":false,\"error\":\"update must run on the engine PC\"}",
                            "application/json");
            return;
        }
        const std::string src = ext_dir();
        if (src.empty()) {
            res.status = 404;
            res.set_content("{\"ok\":false,\"error\":\"extension folder not found next to the engine\"}",
                            "application/json");
            return;
        }
        JV j;
        std::string target;
        if (json_parse(req.body, j)) {
            if (auto* d = j.get("dir")) target = d->s();
        }
        if (target.empty()) target = src;
        if (!is_hedgehog_dir(target)) {
            res.status = 400;
            res.set_content("{\"ok\":false,\"error\":\"target folder does not contain the hedgehog extension\"}",
                            "application/json");
            return;
        }
        std::error_code ec;
        bool same = fs::equivalent(fs::path(src), fs::path(target), ec);
        if (!same || ec) {
            fs::copy(fs::path(src), fs::path(target),
                     fs::copy_options::overwrite_existing | fs::copy_options::recursive, ec);
            if (ec) {
                res.status = 500;
                res.set_content("{\"ok\":false,\"error\":" + jstr(ec.message()) + "}", "application/json");
                return;
            }
        }
        res.set_header("Cache-Control", "no-cache");
        res.set_content("{\"ok\":true,\"version\":" + jstr(ext_version(src)) + "}", "application/json");
    });

    svr.Post("/api/stop", [](const httplib::Request&, httplib::Response& res) {
        g_stop = true;
        res.set_content("{\"ok\":true}", "application/json");
    });

    svr.Post("/api/load", [&app](const httplib::Request& req, httplib::Response& res) {
        JV j;
        std::string name;
        int want_ctx = 0;
        if (json_parse(req.body, j)) {
            auto* m = j.get("model");
            if (m) name = m->s();
            if (auto* c = j.get("ctx")) want_ctx = (int)c->n(0);
        }
        if (name.empty()) {
            res.set_content("{\"ok\":false,\"error\":\"missing model\"}", "application/json");
            return;
        }
        std::string path = (fs::path(name).is_absolute()) ? name
                                                          : (fs::path(app.models_dir) / name).string();
        std::string err;
        std::lock_guard<std::timed_mutex> lk(app.eng);
        // A bigger context only takes effect on reload (the KV/SSM buffers are
        // sized at init), so ctx is applied before load().
        if (want_ctx >= 1024 && want_ctx <= 131072) app.opt.ctx = want_ctx;
        bool ok = app.load(path, &err);
        res.set_content(std::string("{\"ok\":") + (ok ? "true" : "false") + ",\"ctx\":" +
                            std::to_string(app.opt.ctx) + ",\"error\":" + jstr(err) + "}",
                        "application/json");
    });

    svr.Post("/api/chat", [&app](const httplib::Request& req, httplib::Response& res) { route_api_chat(app, req, res); });

    // ---------------- OpenAI-compatible API (OpenCode, Cline, curl, SDKs) ----------------
    // The KV cache is sized for opt.ctx. A prompt that does not fit used to run
    // off the end of the cache: the request hung for minutes and the server
    // eventually died (OpenCode sends 8-12k tokens of system prompt + tools).

    svr.Options(R"(/.*)", [](const httplib::Request&, httplib::Response& res) {
        res.status = 204;
        res.set_header("Access-Control-Allow-Headers", "Content-Type, Authorization");
        res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
    });

    svr.Get("/health", [](const httplib::Request&, httplib::Response& res) {
        res.set_content("{\"status\":\"ok\"}", "application/json");
    });

    // LM Studio-style model discovery: every GGUF in models/ (not just the one
    // currently loaded), so OpenCode/other OpenAI clients can offer the whole
    // list. The loaded model is returned first; `loaded` tells the client which
    // one is actually serving requests (the engine is single-model).
    svr.Get("/v1/models", [&app](const httplib::Request& req, httplib::Response& res) { route_v1_models(app, req, res); });

    // LM Studio native discovery endpoint (OpenCode's built-in `lmstudio`
    // provider reads /api/v1/models). Same inventory as /v1/models, but in the
    // LM Studio v1 shape: key, display_name, architecture, quantization,
    // loaded_instances, max_context_length, capabilities.
    svr.Get("/api/v1/models", [&app](const httplib::Request& req, httplib::Response& res) { route_api_v1_models(app, req, res); });

    svr.Post("/v1/chat/completions", [&app](const httplib::Request& req, httplib::Response& res) { route_v1_chat(app, req, res); });

    // POST /v1/completions - legacy text completion (also used by some agents)
    svr.Post("/v1/completions", [&app](const httplib::Request& req, httplib::Response& res) { route_v1_completions(app, req, res); });

    logi("[serve] prefill_chunk=%d ctx=%d", app.opt.prefill_chunk, app.opt.ctx);
    logi("[tok] xml_tools=%d qwen35moe=%d", (int)app.engine->tok.xml_tools,
         (int)app.engine->tok.qwen35moe);
    logi("[serve] http://%s:%d/  (model: %s)", opt_in.host.c_str(), opt_in.port, app.model_name.c_str());
    if (!svr.listen(opt_in.host.c_str(), opt_in.port)) {
        fail("cannot listen on %s:%d", opt_in.host.c_str(), opt_in.port);
    }
    {
        std::lock_guard<std::timed_mutex> lk(app.eng);
        if (app.engine) app.engine->shutdown();
    }
    return 0;
}

} // namespace aul

