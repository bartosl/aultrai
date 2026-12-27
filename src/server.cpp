// HTTP server + web UI (README 6.8): chat over SSE, model picker, /metrics.
#include "server.h"
#include "model.h"
#include "model/autofit.h"
#include "gguf.h"
#include "server/json.h"
#include "server/web.h"
#include "server/tools.h"
#include "server/models.h"
#include "server/browse.h"
#include "server/app.h"
#include "server/gen.h"
#include "server/routes.h"
#include "server/webui_html.h"
#include "server/profile.h"
#include "server/workspace.h"
#include "server/chats.h"
#include "server/ws_static.h"
#include "server/mcp.h"
#include "server/routes_sched.h"
#include "server/sched_run.h"
#include "platform.h"
#include "platform.h"

#if __has_include("build_id.h")
#include "build_id.h"
#endif
#ifndef AULTRAI_BUILD_NO
#define AULTRAI_BUILD_NO 0
#endif
#ifndef AULTRAI_BUILD_STAMP
#define AULTRAI_BUILD_STAMP "dev"
#endif
#ifndef AULTRAI_VERSION
#define AULTRAI_VERSION "dev"
#endif

#if defined(_MSC_VER)
#pragma warning(push, 0)
#endif
#include <httplib.h>
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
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
// Generation stop is epoch-based: /api/stop marks the current epoch, and each
// generation only obeys stops issued after it started. A title/summary request
// starting later can no longer clear the stop of the answer that is running
// (the old global bool was reset by the next gen_run, so Stop was ignored).
std::atomic<uint64_t> g_gen_epoch{0};
std::atomic<uint64_t> g_gen_stop{0};

namespace fs = std::filesystem;

// Standalone web/ directory for development. Only a source checkout (it has
// tools/build_webui.py) may override the bundled UI: a stale web/ folder left
// next to a release exe must never hide the UI that was built into the binary.
static std::string web_dir() {
    std::error_code ec;
    if (fs::exists("web/index.html", ec) && fs::exists("tools/build_webui.py", ec))
        return "web";
    std::string exe = plat::exe_dir();
    if (!exe.empty()) {
        fs::path root = fs::path(exe);
        if (fs::exists(root / "web" / "index.html", ec) &&
            fs::exists(root / "tools" / "build_webui.py", ec))
            return (root / "web").string();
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

// ---- /api same-origin + content-type guard --------------------------------
static std::string ascii_lower(std::string s) {
    for (auto& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

static bool path_is_api(const std::string& p) {
    return p == "/api" || p.rfind("/api/", 0) == 0;
}

static void split_host_port(const std::string& auth, const std::string& scheme, std::string& host,
                            std::string& port) {
    std::string a = auth;
    const size_t at = a.rfind('@');
    if (at != std::string::npos) a = a.substr(at + 1);
    if (!a.empty() && a[0] == '[') {
        const size_t rb = a.find(']');
        if (rb != std::string::npos) {
            host = a.substr(1, rb - 1);
            if (rb + 1 < a.size() && a[rb + 1] == ':') port = a.substr(rb + 2);
        } else {
            host = a;
        }
    } else {
        const size_t colon = a.rfind(':');
        if (colon != std::string::npos && a.find(':') == colon) {
            host = a.substr(0, colon);
            port = a.substr(colon + 1);
        } else {
            host = a;
        }
    }
    host = ascii_lower(host);
    if (port.empty()) port = (scheme == "https") ? "443" : "80";
}

// Origin's host:port must equal the request Host. No Origin (curl/local tools) is
// allowed by the caller.
static bool same_origin(const std::string& origin, const std::string& host_header) {
    if (origin == "null" || host_header.empty()) return false;
    const size_t sep = origin.find("://");
    if (sep == std::string::npos) return false;
    const std::string scheme = ascii_lower(origin.substr(0, sep));
    if (scheme != "http" && scheme != "https") return false;
    std::string auth = origin.substr(sep + 3);
    const size_t slash = auth.find('/');
    if (slash != std::string::npos) auth = auth.substr(0, slash);
    std::string oh, op, hh, hp;
    split_host_port(auth, scheme, oh, op);
    split_host_port(host_header, scheme, hh, hp);
    // localhost and 127.0.0.1 (and ::1) are the same loopback origin: the UI
    // opened on one alias may talk to the API saved on the other.
    auto loopback = [](const std::string& h) {
        return h == "localhost" || h == "127.0.0.1" || h == "::1" || h == "[::1]";
    };
    const bool same_host = (oh == hh) || (loopback(oh) && loopback(hh));
    return same_host && op == hp;
}

static bool is_json_content_type(const std::string& ct) {
    std::string base = ct.substr(0, ct.find(';'));
    base = ascii_lower(base);
    while (!base.empty() && (base.back() == ' ' || base.back() == '\t')) base.pop_back();
    return base == "application/json";
}

// ---- generic static handler for web/ --------------------------------------
static const char* web_mime(const std::string& ext) {
    if (ext == "html") return "text/html; charset=utf-8";
    if (ext == "js") return "application/javascript; charset=utf-8";
    if (ext == "css") return "text/css; charset=utf-8";
    if (ext == "svg") return "image/svg+xml";
    if (ext == "png") return "image/png";
    if (ext == "woff2") return "font/woff2";
    if (ext == "json" || ext == "map") return "application/json";
    return nullptr;
}

static bool under_dir(const fs::path& root, const fs::path& p) {
    std::string r = root.string(), q = p.string();
#ifdef _WIN32
    r = ascii_lower(r);
    q = ascii_lower(q);
#endif
    if (q == r) return true;
    if (q.size() <= r.size()) return false;
    if (q.compare(0, r.size(), r) != 0) return false;
    const char sep = q[r.size()];
    return sep == '/' || sep == '\\';
}

static bool safe_static_rel(const std::string& rel) {
    if (rel.empty() || rel.find('\0') != std::string::npos) return false;
    if (rel.find('\\') != std::string::npos || rel[0] == '/') return false;
    size_t i = 0;
    while (i <= rel.size()) {
        size_t j = rel.find('/', i);
        if (j == std::string::npos) j = rel.size();
        if (rel.substr(i, j - i) == "..") return false;
        i = j + 1;
    }
    return true;
}

// Hedgehog extension shipped next to the executable (or in the CWD). The
// extension polls /api/extension/version and can copy this folder over the one
// Chrome loaded, then call chrome.runtime.reload().
static std::string ext_dir() {
    std::error_code ec;
    if (fs::exists("extension/manifest.json", ec)) return "extension";
    std::string exe = plat::exe_dir();
    if (!exe.empty()) {
        fs::path p = fs::path(exe) / "extension";
        if (fs::exists(p / "manifest.json", ec)) return p.string();
    }
    return "";
}

static std::string read_small(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return "";
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

// Remember the last successfully loaded model so a plain `aultrai.exe`
// (double-click) can boot straight into the UI next time.
static std::string last_model_file() {
    std::string base = plat::config_dir();
    if (base.empty()) return "";
    std::error_code ec;
    fs::path dir(base);
    fs::create_directories(dir, ec);
    return (dir / "last_model.txt").string();
}

static std::string read_last_model() {
    std::string f = last_model_file();
    if (f.empty()) return "";
    std::string s = read_small(f);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
    return s;
}

static void write_last_model(const std::string& path) {
    std::string f = last_model_file();
    if (f.empty()) return;
    std::ofstream o(f, std::ios::binary);
    if (o) o << path;
}

static void open_in_browser(const std::string& url) { plat::open_url(url); }

static std::string serve_url(const ServeOptions& o) {
    std::string host = (o.host == "0.0.0.0" || o.host == "::") ? "127.0.0.1" : o.host;
    return "http://" + host + ":" + std::to_string(o.port) + "/";
}

// ---- server-state file + reuse probe (UI-002) -----------------------------
static std::string server_state_file() {
    std::string base = plat::config_dir();
    if (base.empty()) return "";
    std::error_code ec;
    fs::create_directories(fs::path(base), ec);
    return (fs::path(base) / "server.json").string();
}

static void write_server_state(const std::string& host, int port, const std::string& url) {
    std::string f = server_state_file();
    if (f.empty()) return;
    std::ofstream o(f, std::ios::binary | std::ios::trunc);
    if (!o) return;
    o << "host=" << host << "\n"
      << "port=" << port << "\n"
      << "url=" << url << "\n";
}

static std::string read_server_state_url() {
    std::string f = server_state_file();
    if (f.empty()) return "";
    std::ifstream in(f, std::ios::binary);
    std::string line, url;
    while (std::getline(in, line)) {
        if (line.rfind("url=", 0) == 0) {
            url = line.substr(4);
            while (!url.empty() && (url.back() == '\r' || url.back() == ' ')) url.pop_back();
        }
    }
    return url;
}

static void clear_server_state() {
    std::string f = server_state_file();
    if (f.empty()) return;
    std::error_code ec;
    fs::remove(f, ec);
}

static bool is_aultrai_health(const std::string& body) {
    // Aultrai's /health is {"ok":true,"model":"..."}; a random 200 is not ours.
    return body.find("\"ok\":true") != std::string::npos &&
           body.find("\"model\"") != std::string::npos;
}

static bool split_http_url(const std::string& url, std::string& host, int& port) {
    if (url.rfind("http://", 0) != 0) return false;
    std::string rest = url.substr(7);
    size_t slash = rest.find('/');
    if (slash != std::string::npos) rest.resize(slash);
    if (rest.empty()) return false;
    if (rest.front() == '[') {
        size_t rb = rest.find(']');
        if (rb == std::string::npos) return false;
        host = rest.substr(1, rb - 1);
        port = (rb + 1 < rest.size() && rest[rb + 1] == ':') ? std::atoi(rest.c_str() + rb + 2) : 80;
    } else {
        size_t colon = rest.rfind(':');
        if (colon != std::string::npos) {
            host = rest.substr(0, colon);
            port = std::atoi(rest.c_str() + colon + 1);
        } else {
            host = rest;
            port = 80;
        }
    }
    return !host.empty() && port > 0 && port <= 65535;
}

static bool probe_aultrai_health(const std::string& host, int port) {
    httplib::Client probe(host, port);
    probe.set_connection_timeout(0, 400000); // 400 ms: local scan only
    probe.set_read_timeout(0, 400000);
    auto r = probe.Get("/health");
    return r && r->status == 200 && is_aultrai_health(r->body);
}

static bool probe_aultrai_url(const std::string& url) {
    std::string host;
    int port = 0;
    if (!split_http_url(url, host, port)) return false;
    return probe_aultrai_health(host, port);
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
    app.models_dir_set(opt_in.models_dir);

    // Sandboxed workspace root, then the MCP registry. MCP is on by default for
    // a loopback bind; --allow-mcp opens it on a network bind and --no-mcp
    // forces it off everywhere.
    const bool mcp_allowed = mcp_enabled_for(opt_in.host, opt_in.allow_mcp, opt_in.deny_mcp);
    if (!opt_in.workspace.empty()) workspace_set_root(opt_in.workspace);
    if (mcp_allowed) {
        logi(opt_in.allow_mcp ? "[mcp] enabled (--allow-mcp)" : "[mcp] enabled (loopback)");
        std::string me;
        if (!mcp_load(&me)) logi("[mcp] config error: %s", me.c_str());
    } else {
        logi("[mcp] disabled");
    }

    // Process-wide singleton, acquired before binding/loading. A second launch
    // must never bind a port or start a second engine: probe the existing
    // state/ports (retry while it is still loading) and open/print its URL.
    std::string lock_err;
    if (!plat::acquire_single_instance_lock(lock_err)) {
        logi("[serve] %s", lock_err.c_str());
        std::string target;
        for (int attempt = 0; attempt < 30 && target.empty(); ++attempt) {
            std::string saved = read_server_state_url();
            if (!saved.empty() && probe_aultrai_url(saved)) {
                target = saved;
                break;
            }
            for (int p = 8080; p <= 8099; ++p) {
                if (!probe_aultrai_health("127.0.0.1", p)) continue;
                target = "http://127.0.0.1:" + std::to_string(p) + "/";
                break;
            }
            if (target.empty()) std::this_thread::sleep_for(std::chrono::milliseconds(300));
        }
        if (target.empty()) {
            // Lock is held but /health is not up yet: still starting/loading.
            std::string saved = read_server_state_url();
            target = !saved.empty()
                         ? saved
                         : "http://127.0.0.1:" +
                               std::to_string(opt_in.port > 0 ? opt_in.port : 8080) + "/";
            logi("[serve] Aultrai is already starting; opening %s", target.c_str());
        } else {
            // Never hand the user an older UI: verify the running build first.
            std::string base = target;
            if (base.empty() || base.back() != '/') base += '/';
            const std::string info = plat::http_get(base + "api/info", 64 * 1024);
            const std::string key = "\"build_no\":";
            const size_t k = info.find(key);
            long long running = -1;
            if (k != std::string::npos) {
                running = 0;
                for (size_t i = k + key.size(); i < info.size() && info[i] >= '0' && info[i] <= '9'; ++i)
                    running = running * 10 + (info[i] - '0');
            }
            if (running != (long long)AULTRAI_BUILD_NO) {
                if (running < 0)
                    logi("[serve] a server is already running at %s but its build could not be verified",
                         target.c_str());
                else
                    logi("[serve] a different Aultrai build is already running at %s (build %lld, this is build %d)",
                         target.c_str(), running, (int)AULTRAI_BUILD_NO);
                logi("[serve] close that server, then start this one again");
                return 1;
            }
            logi("[serve] already running at %s - opening it", target.c_str());
        }
        if (opt_in.open_browser) open_in_browser(target);
        return 0; // no bind, no model load, no second HTTP server
    }

    // We own the singleton: pick the model path now, but load it only after
    // the port is bound and server.json is written (the UI progress page must
    // be reachable while the model loads).
    std::string boot_model_path;
    if (opt_in.defer_load) {
        logi("[serve] model load deferred: choose a model in the web UI");
    } else {
        boot_model_path = opt_in.model;
        if (boot_model_path.empty()) {
            std::string last = read_last_model();
            std::error_code lec;
            if (!last.empty() && fs::exists(last, lec)) {
                boot_model_path = last;
                logi("[serve] using last model: %s", boot_model_path.c_str());
            }
        }
        if (boot_model_path.empty()) {
            auto models = list_models(app.models_dir);
            double best = -1;
            for (auto& m : models) {
                if (!m.supported) continue;
                if (m.gb > best) {
                    best = m.gb;
                    boot_model_path = m.path;
                }
            }
            if (boot_model_path.empty()) {
                logi("[serve] no supported model found in '%s'", app.models_dir.c_str());
                for (auto& m : models)
                    logi("[serve]   %s: %s", m.name.c_str(), m.supported ? "ok" : m.reason.c_str());
                plat::release_single_instance_lock();
                fail("no supported GGUF model found");
            }
        }
        write_last_model(boot_model_path);

        // If the default models/ folder is empty, aim the picker at the folder the
        // running model came from so the UI immediately shows its siblings.
        if (app.models_dir_get() == "models" && list_models("models").empty()) {
            std::error_code pec;
            auto parent = fs::path(boot_model_path).parent_path();
            if (!parent.empty() && fs::is_directory(parent, pec)) app.models_dir_set(parent.string());
        }
    }

    httplib::Server svr;
    // No global CORS header: /v1 and static files keep the standalone-UI
    // header, while /api is same-origin only.
    svr.set_read_timeout(60, 0);
    svr.set_write_timeout(0, 0);
    // Keep idle keep-alive workers short-lived: the UI polls /metrics and the
    // load status, and an exhausted pool made POST /api/stop wait behind them.
    svr.set_keep_alive_timeout(5);
    svr.set_payload_max_length(4 * 1024 * 1024);
    svr.new_task_queue = [] { return new httplib::ThreadPool(16); };

    svr.set_pre_routing_handler(
        [](const httplib::Request& req, httplib::Response& res) {
            if (!path_is_api(req.path)) {
                res.set_header("Access-Control-Allow-Origin", "*");
                return httplib::Server::HandlerResponse::Unhandled;
            }
            // /api/*: no CORS headers, and no preflight method advertisement.
            if (req.method == "OPTIONS") {
                res.status = 403;
                res.set_content("{\"error\":\"CORS preflight is not allowed for /api\"}",
                                "application/json");
                return httplib::Server::HandlerResponse::Handled;
            }
            const std::string origin = req.get_header_value("Origin");
            if (!origin.empty() && !same_origin(origin, req.get_header_value("Host"))) {
                res.status = 403;
                res.set_content("{\"error\":\"cross-origin /api request rejected\"}",
                                "application/json");
                return httplib::Server::HandlerResponse::Handled;
            }
            // Body-bearing state changes must be JSON: this blocks the simple
            // form/text-plain cross-site POSTs that never preflight. The body is
            // not read yet at pre-routing time, so use the framing headers.
            const bool changes = req.method == "POST" || req.method == "PUT" ||
                                 req.method == "PATCH" || req.method == "DELETE";
            const std::string clen = req.get_header_value("Content-Length");
            const bool has_body = (!clen.empty() && clen != "0") ||
                                  !req.get_header_value("Transfer-Encoding").empty();
            if (changes && has_body &&
                !is_json_content_type(req.get_header_value("Content-Type"))) {
                res.status = 415;
                res.set_content("{\"error\":\"Content-Type must be application/json\"}",
                                "application/json");
                return httplib::Server::HandlerResponse::Handled;
            }
            return httplib::Server::HandlerResponse::Unhandled;
        });

    svr.Get("/", [](const httplib::Request&, httplib::Response& res) {
        // Prefer the web/ folder shipped next to the exe (edits apply without a
        // rebuild); fall back to the copy bundled into the binary.
        res.set_header("Cache-Control", "no-store");
        const std::string dir = web_dir();
        if (!dir.empty() && send_web_file(dir, "index.html", "text/html; charset=utf-8", res))
            return;
        res.set_content(kIndexHtml, "text/html; charset=utf-8");
    });
    // HW X-Ray inspector: a second document loaded in an iframe. Prefer web/
    // when it exists; the single-exe release has no web/ folder, so it must
    // also be available embedded (otherwise the iframe renders empty/black).
    svr.Get("/aultrai_3d_silicon_hardware_x_ray_inspector.html",
            [](const httplib::Request&, httplib::Response& res) {
                res.set_header("Cache-Control", "no-store");
                const std::string dir = web_dir();
                if (!dir.empty() && send_web_file(dir, "aultrai_3d_silicon_hardware_x_ray_inspector.html",
                                                 "text/html; charset=utf-8", res))
                    return;
                res.set_content(kInspectorHtml, "text/html; charset=utf-8");
            });
    // Assets embedded in the binary: vendored libraries (Three.js) and the
    // splash document. web/ wins when present (development); the embedded
    // copies keep the lone .exe self-contained and offline.
    svr.Get(R"(/(vendor/.+|aultrai_hnl_3d_splash_screen\.html))",
            [](const httplib::Request& req, httplib::Response& res) {
                const std::string rel = req.matches[1].str();
                if (!safe_static_rel(rel)) {
                    res.status = 404;
                    return;
                }
                const bool html = rel.size() >= 5 && rel.compare(rel.size() - 5, 5, ".html") == 0;
                const char* mime = html ? "text/html; charset=utf-8"
                                       : "application/javascript; charset=utf-8";
                res.set_header("Cache-Control", "no-store");
                const std::string dir = web_dir();
                if (!dir.empty() && send_web_file(dir, rel.c_str(), mime, res)) return;
                for (int i = 0; i < kEmbeddedAssetsCount; ++i) {
                    if (rel == kEmbeddedAssets[i].path) {
                        res.set_content(kEmbeddedAssets[i].data, mime);
                        return;
                    }
                }
                res.status = 404;
            });
    // ---- static workspace files: /ws/<path> (local only) ------------------
    // Registered before the generic web/ static handler: a file such as
    // chats/<id>/index.html must be read from the workspace, not from web/.
    // The HTML response carries a CSP sandbox so a generated page can never
    // reach the UI origin or /api/* even when opened directly in a tab.
    const bool tools_local = opt_in.host == "127.0.0.1" || opt_in.host == "localhost" ||
                             opt_in.host == "::1" || getenv("AULTRAI_ALLOW_REMOTE_TOOLS") != nullptr;
    svr.Get(R"(/ws/(.+))", [&](const httplib::Request& req, httplib::Response& res) {
        auto fail = [&](int code, const std::string& e) {
            res.status = code;
            res.set_content("{\"error\":" + jstr(e) + "}", "application/json");
        };
        if (!tools_local) {
            fail(403, "local requests only; set AULTRAI_ALLOW_REMOTE_TOOLS=1 to override");
            return;
        }
        const std::string rel = httplib::decode_path_component(req.matches[1].str());
        std::string data, err;
        bool binary = false;
        if (!ws_read(rel, data, binary, &err)) {
            fail(err == "not a file" ? 404 : 400, err);
            return;
        }
        std::string type;
        bool attach = false;
        ws_mime_type(rel, type, attach);
        res.set_header("Cache-Control", "no-store");
        res.set_header("X-Content-Type-Options", "nosniff");
        if (type.rfind("text/html", 0) == 0)
            res.set_header("Content-Security-Policy",
                           "sandbox allow-scripts allow-forms allow-modals");
        if (attach) {
            const size_t slash = rel.find_last_of('/');
            const std::string name = slash == std::string::npos ? rel : rel.substr(slash + 1);
            res.set_header("Content-Disposition", "attachment; filename=\"" + name + "\"");
        }
        res.set_content(data, type);
    });

    // Generic static handler for web/ (includes the new ext.js). Only the
    // whitelisted extensions are served; no traversal.
    svr.Get(R"(/.*\.(html|js|css|svg|png|woff2|json|map))",
            [](const httplib::Request& req, httplib::Response& res) {
                const std::string rel = req.path.size() > 1 ? req.path.substr(1) : "";
                if (!safe_static_rel(rel)) {
                    res.status = 404;
                    return;
                }
                const size_t dot = rel.rfind('.');
                const std::string ext = dot == std::string::npos ? "" : ascii_lower(rel.substr(dot + 1));
                const char* mime = web_mime(ext);
                const std::string dir = web_dir();
                if (!mime || dir.empty()) {
                    res.status = 404;
                    return;
                }
                std::error_code ec;
                const fs::path root = fs::weakly_canonical(fs::path(dir), ec);
                const fs::path p = fs::weakly_canonical(root / fs::path(rel), ec);
                if (ec || !under_dir(root, p)) {
                    res.status = 404;
                    return;
                }
                if (!send_web_file(dir, rel.c_str(), mime, res)) res.status = 404;
            });

    svr.Get("/health", [&app](const httplib::Request&, httplib::Response& res) {
        res.set_content("{\"ok\":true,\"model\":" + jstr(app.current_model()) + "}", "application/json");
    });

    svr.Get("/metrics", [&app](const httplib::Request&, httplib::Response& res) {
        res.set_content(app.metrics_json(), "application/json");
    });

    // Live host telemetry for the HW X-Ray inspector. Read straight from OS
    // counters (CPU load/clock/package power, GPU engine load + memory, RAM,
    // disk); fields the platform cannot measure are omitted, never faked.
    svr.Get("/api/sysinfo", [](const httplib::Request&, httplib::Response& res) {
        plat::SysInfo s;
        res.set_header("Cache-Control", "no-store");
        if (!plat::read_sysinfo(s) || !s.valid) {
            res.set_content("{\"ok\":false}", "application/json");
            return;
        }
        auto num = [](double v, int prec) {
            char b[48];
            snprintf(b, sizeof(b), "%.*f", prec, v);
            return std::string(b);
        };
        std::string o = "{\"ok\":true";
        o += ",\"cpu\":{\"name\":" + jstr(s.cpu_name) +
             ",\"cores\":" + std::to_string(s.cpu_cores) +
             ",\"threads\":" + std::to_string(s.cpu_threads);
        if (s.cpu_load_pct >= 0.0) o += ",\"load_pct\":" + num(s.cpu_load_pct, 1);
        if (s.cpu_freq_mhz > 0.0) o += ",\"freq_mhz\":" + num(s.cpu_freq_mhz, 0);
        if (s.cpu_power_w >= 0.0) o += ",\"power_w\":" + num(s.cpu_power_w, 1);
        o += "},\"gpu\":{\"name\":" + jstr(s.gpu_name);
        if (s.gpu_load_pct >= 0.0) o += ",\"load_pct\":" + num(s.gpu_load_pct, 1);
        if (s.gpu_mem_used_gb >= 0.0) o += ",\"mem_used_gb\":" + num(s.gpu_mem_used_gb, 2);
        if (s.gpu_temp_c > 0.0) o += ",\"temp_c\":" + num(s.gpu_temp_c, 1);
        o += "},\"ram\":{\"total_bytes\":" + std::to_string(s.ram_total_bytes) +
             ",\"installed_bytes\":" + std::to_string(s.ram_installed_bytes) +
             ",\"avail_bytes\":" + std::to_string(s.ram_avail_bytes) +
             ",\"used_bytes\":" +
             std::to_string(s.ram_total_bytes >= s.ram_avail_bytes
                                ? s.ram_total_bytes - s.ram_avail_bytes
                                : 0) +
             "}";
        if (s.disk_busy_pct >= 0.0)
            o += ",\"disk\":{\"busy_pct\":" + num(s.disk_busy_pct, 1) + "}";
        o += "}";
        res.set_content(o, "application/json");
    });

    // ---- server-side profile: survives a restart, a new window and a new port ----
    svr.Get("/api/profile", [](const httplib::Request&, httplib::Response& res) {
        std::string json, err;
        uint64_t rev = 0;
        if (!profile_load(json, rev, &err)) {
            res.status = 500;
            res.set_content(err, "text/plain");
            return;
        }
        JV v;
        if (!json_parse(json, v) || v.type != JV::OBJ) v = JV{};
        v.type = JV::OBJ;
        bool seen = false;
        for (auto& kv : v.obj)
            if (kv.first == "rev") {
                kv.second.type = JV::NUM;
                kv.second.num = (double)rev;
                seen = true;
            }
        if (!seen) {
            JV r;
            r.type = JV::NUM;
            r.num = (double)rev;
            v.obj.emplace_back("rev", std::move(r));
        }
        res.set_header("Cache-Control", "no-store");
        res.set_content(jv_json(v), "application/json");
    });
    svr.Put("/api/profile", [](const httplib::Request& req, httplib::Response& res) {
        std::string cur, err;
        uint64_t rev = 0, nrev = 0;
        profile_load(cur, rev, &err);
        uint64_t want = rev;
        if (req.has_param("force") && req.get_param_value("force") == "1") want = UINT64_MAX;
        JV in;
        if (json_parse(req.body, in) && in.type == JV::OBJ)
            if (const JV* r = in.get("rev"))
                if (r->type == JV::NUM) want = (uint64_t)r->num;
        if (!profile_store(req.body, want, nrev, &err)) {
            res.status = (err == "revision mismatch") ? 409 : 400;
            res.set_content("{\"error\":" + jstr(err) + "}", "application/json");
            return;
        }
        // MCP commands live in mcp.json; a profile write can never change them.
        res.set_content("{\"rev\":" + std::to_string(nrev) + "}", "application/json");
    });

    // ---- conversations on disk (local only) ----
    // <exe_dir>/chats/<date-time>/chat.json + /workspace/...
    auto deny_remote = [](httplib::Response& res) {
        res.status = 403;
        res.set_content("{\"error\":\"local requests only; set AULTRAI_ALLOW_REMOTE_TOOLS=1 to "
                        "override\"}",
                        "application/json");
    };
    auto ws_error = [](httplib::Response& res, int code, const std::string& e) {
        res.status = code;
        res.set_content("{\"error\":" + jstr(e) + "}", "application/json");
    };
    svr.Get("/api/chats", [&](const httplib::Request&, httplib::Response& res) {
        if (!tools_local) { deny_remote(res); return; }
        std::vector<std::string> list;
        std::string err;
        if (!chat_list(list, &err)) { ws_error(res, 500, err); return; }
        std::string o = "{\"ok\":true,\"dir\":" + jstr(workspace_root()) + ",\"chats\":[";
        for (size_t i = 0; i < list.size(); i++) {
            if (i) o += ",";
            o += list[i];
        }
        o += "]}";
        res.set_header("Cache-Control", "no-store");
        res.set_content(o, "application/json");
    });
    svr.Put(R"(/api/chats/([^/]+))", [&](const httplib::Request& req, httplib::Response& res) {
        if (!tools_local) { deny_remote(res); return; }
        const std::string id = req.matches[1].str();
        std::string err;
        if (!chat_save(id, req.body, &err)) { ws_error(res, 400, err); return; }
        res.set_content("{\"ok\":true,\"id\":" + jstr(id) + ",\"dir\":" +
                        jstr(chat_dir(id)) + "}", "application/json");
    });
    svr.Delete(R"(/api/chats/([^/]+))", [&](const httplib::Request& req, httplib::Response& res) {
        if (!tools_local) { deny_remote(res); return; }
        const std::string id = req.matches[1].str();
        std::string err;
        if (!chat_delete(id, &err)) { ws_error(res, 400, err); return; }
        res.set_content("{\"ok\":true,\"id\":" + jstr(id) + "}", "application/json");
    });

    // ---- sandboxed workspace (local only) ----
    svr.Get("/api/ws/list", [&](const httplib::Request& req, httplib::Response& res) {
        if (!tools_local) { deny_remote(res); return; }
        const std::string path = req.has_param("path") ? req.get_param_value("path") : "";
        std::vector<WsEntry> v;
        std::string err;
        if (!ws_list(path, v, &err)) { ws_error(res, 400, err); return; }
        std::string o = "{\"root\":" + jstr(workspace_root()) +
                        ",\"usage\":" + std::to_string(ws_usage_bytes()) + ",\"entries\":[";
        for (size_t i = 0; i < v.size(); i++) {
            if (i) o += ",";
            o += "{\"path\":" + jstr(v[i].path) + ",\"dir\":" + (v[i].dir ? "true" : "false") +
                 ",\"size\":" + std::to_string(v[i].size) + "}";
        }
        o += "]}";
        res.set_content(o, "application/json");
    });
    svr.Get("/api/ws/file", [&](const httplib::Request& req, httplib::Response& res) {
        if (!tools_local) { deny_remote(res); return; }
        const std::string path = req.get_param_value("path");
        std::string data, err;
        bool binary = false;
        if (!ws_read(path, data, binary, &err)) { ws_error(res, 400, err); return; }
        res.set_header("X-Aultrai-Binary", binary ? "1" : "0");
        res.set_header("Cache-Control", "no-store");
        res.set_content(data, binary ? "application/octet-stream" : "text/plain; charset=utf-8");
    });
    svr.Put("/api/ws/file", [&](const httplib::Request& req, httplib::Response& res) {
        if (!tools_local) { deny_remote(res); return; }
        const std::string path = req.get_param_value("path");
        std::string err;
        if (!ws_write(path, req.body, &err)) { ws_error(res, 400, err); return; }
        res.set_content("{\"ok\":true,\"bytes\":" + std::to_string(req.body.size()) + "}",
                        "application/json");
    });
    svr.Post("/api/ws/mkdir", [&](const httplib::Request& req, httplib::Response& res) {
        if (!tools_local) { deny_remote(res); return; }
        const std::string path = req.get_param_value("path");
        std::string err;
        if (!ws_mkdir(path, &err)) { ws_error(res, 400, err); return; }
        res.set_content("{\"ok\":true}", "application/json");
    });
    svr.Delete("/api/ws/entry", [&](const httplib::Request& req, httplib::Response& res) {
        if (!tools_local) { deny_remote(res); return; }
        const std::string path = req.get_param_value("path");
        std::string err;
        if (!ws_delete(path, &err)) { ws_error(res, 400, err); return; }
        res.set_content("{\"ok\":true}", "application/json");
    });
    svr.Get("/api/ws/zip", [&](const httplib::Request& req, httplib::Response& res) {
        if (!tools_local) { deny_remote(res); return; }
        const std::string path = req.has_param("path") ? req.get_param_value("path") : "";
        std::string data, err;
        if (!ws_zip(path, data, &err)) { ws_error(res, 400, err); return; }
        const std::string name = path.empty() ? "workspace.zip" : "workspace.zip";
        res.set_header("Content-Disposition", "attachment; filename=\"" + name + "\"");
        res.set_content(data, "application/zip");
    });
    svr.Get("/api/ws/trash", [&](const httplib::Request&, httplib::Response& res) {
        if (!tools_local) { deny_remote(res); return; }
        std::vector<WsEntry> v;
        std::string err;
        if (!ws_trash_list(v, &err)) { ws_error(res, 400, err); return; }
        std::string o = "{\"entries\":[";
        for (size_t i = 0; i < v.size(); i++) {
            if (i) o += ",";
            o += "{\"path\":" + jstr(v[i].path) + ",\"dir\":" + (v[i].dir ? "true" : "false") + "}";
        }
        o += "]}";
        res.set_content(o, "application/json");
    });
    svr.Post("/api/ws/restore", [&](const httplib::Request& req, httplib::Response& res) {
        if (!tools_local) { deny_remote(res); return; }
        const std::string name = req.get_param_value("name");
        std::string err;
        if (!ws_restore(name, &err)) { ws_error(res, 400, err); return; }
        res.set_content("{\"ok\":true}", "application/json");
    });
    // Show a workspace folder in the system file manager (the UI's folder
    // button). The path is sandboxed exactly like every other ws route.
    svr.Post("/api/ws/reveal", [&](const httplib::Request& req, httplib::Response& res) {
        if (!tools_local) { deny_remote(res); return; }
        const std::string path = req.has_param("path") ? req.get_param_value("path") : "";
        std::string full, err;
        if (!ws_abs(path, full, &err)) { ws_error(res, 400, err); return; }
        std::error_code ec;
        if (!fs::is_directory(full, ec)) full = fs::path(full).parent_path().string();
        if (full.empty() || !plat::open_url(full)) {
            ws_error(res, 500, "cannot open " + full);
            return;
        }
        res.set_content("{\"ok\":true,\"path\":" + jstr(full) + "}", "application/json");
    });

    // ---- MCP: live registry, tool discovery, tool calls ----
    // Spawning follows the startup policy (loopback/--allow-mcp/--no-mcp) and
    // cannot be turned on from the UI.
    auto deny_mcp = [mcp_allowed](httplib::Response& res) {
        if (mcp_allowed) return false;
        res.status = 403;
        res.set_content(
            "{\"error\":\"MCP is disabled for this bind; restart with --allow-mcp or use "
            "localhost\"}",
            "application/json");
        return true;
    };
    svr.Get("/api/mcp/servers", [&](const httplib::Request&, httplib::Response& res) {
        if (!tools_local) { deny_remote(res); return; }
        if (deny_mcp(res)) return;
        res.set_content("{\"servers\":" + mcp_servers_json() + "}", "application/json");
    });
    // Store an MCP server in mcp.json (env must be {"from_env":"NAME"} refs).
    svr.Post("/api/mcp/servers", [&](const httplib::Request& req, httplib::Response& res) {
        if (!tools_local) { deny_remote(res); return; }
        if (deny_mcp(res)) return;
        const std::string id = req.get_param_value("id");
        std::string err;
        if (!mcp_upsert(id, req.body, &err)) { ws_error(res, 400, err); return; }
        res.set_content("{\"ok\":true}", "application/json");
    });
    svr.Delete("/api/mcp/servers", [&](const httplib::Request& req, httplib::Response& res) {
        if (!tools_local) { deny_remote(res); return; }
        if (deny_mcp(res)) return;
        const std::string id = req.get_param_value("id");
        std::string err;
        if (!mcp_remove(id, &err)) { ws_error(res, 400, err); return; }
        res.set_content("{\"ok\":true}", "application/json");
    });
    svr.Post("/api/mcp/test", [&](const httplib::Request& req, httplib::Response& res) {
        if (!tools_local) { deny_remote(res); return; }
        if (deny_mcp(res)) return;
        const std::string id = req.get_param_value("id");
        std::string out, err;
        if (!mcp_test(id, out, &err)) { ws_error(res, 400, err); return; }
        res.set_content(out, "application/json");
    });

    // MCP catalog (popular servers, opt-in behind AULTRAI_MCP_CATALOG flag).
    svr.Get("/api/mcp/catalog", [&](const httplib::Request&, httplib::Response& res) {
        if (!tools_local) { deny_remote(res); return; }
        if (deny_mcp(res)) return;
        const char* flag = getenv("AULTRAI_MCP_CATALOG");
        if (flag == nullptr || std::string(flag) != "1") {
          res.status = 404;
          res.set_content("{\"error\":\"MCP catalog disabled. Set AULTRAI_MCP_CATALOG=1\"}", "application/json");
          return;
        }
        res.set_content(aul::kMcpCatalogJson, "application/json");
    });
    svr.Get("/api/mcp/tools", [&](const httplib::Request&, httplib::Response& res) {
        if (!tools_local) { deny_remote(res); return; }
        if (deny_mcp(res)) return;
        res.set_content("{\"tools\":" + mcp_tools_json() + "}", "application/json");
    });
    svr.Post("/api/mcp/call", [&](const httplib::Request& req, httplib::Response& res) {
        if (!tools_local) { deny_remote(res); return; }
        if (deny_mcp(res)) return;
        JV v;
        if (!json_parse(req.body, v) || v.type != JV::OBJ) { ws_error(res, 400, "bad json"); return; }
        std::string server, tool, args = "{}";
        if (const JV* s = v.get("server")) server = s->s();
        if (const JV* t = v.get("tool")) tool = t->s();
        if (const JV* a = v.get("arguments")) args = jv_json(*a);
        std::string out, err;
        if (!mcp_call(server, tool, args, out, &err)) { ws_error(res, 400, err); return; }
        res.set_content(out, "application/json");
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
    svr.Get("/api/search", [tools_local](const httplib::Request& req, httplib::Response& res) {
        auto fail = [&](int code, const std::string& e) {
            res.status = code;
            res.set_content("{\"error\":" + jstr(e) + "}", "application/json");
        };
        if (!tools_local) { fail(403, "local requests only; set AULTRAI_ALLOW_REMOTE_TOOLS=1 to override"); return; }
        std::string q = req.get_param_value("q");
        if (q.empty()) { fail(400, "missing q"); return; }
        std::string engine = req.get_param_value("engine");
        for (auto& c : engine) c = (char)std::tolower((unsigned char)c);
        if (engine.empty()) engine = "ddg";
        auto is_http = [](const std::string& u) {
            return u.rfind("http://", 0) == 0 || u.rfind("https://", 0) == 0;
        };
        auto url_enc = [](const std::string& s) {
            static const char* hex = "0123456789ABCDEF";
            std::string o;
            for (unsigned char c : s) {
                if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') o += (char)c;
                else { o += '%'; o += hex[c >> 4]; o += hex[c & 15]; }
            }
            return o;
        };
        std::string url;
        if (engine == "ddg") {
            url = "https://html.duckduckgo.com/html/?q=" + url_enc(q);
        } else if (engine == "mojeek") {
            url = "https://www.mojeek.com/search?q=" + url_enc(q);
        } else if (engine == "searxng") {
            std::string base = req.get_param_value("searxng_url");
            if (base.empty()) base = req.get_param_value("url");
            if (base.empty()) { fail(400, "searxng base URL is not set; set it in Settings (searxngUrl)"); return; }
            if (!is_http(base)) { fail(400, "searxng base URL must start with http:// or https://"); return; }
            while (!base.empty() && base.back() == '/') base.pop_back();
            const std::string sep = (base.find("?") != std::string::npos) ? "&" : "?";
            if (base.size() >= 7 && base.compare(base.size() - 7, 7, "/search") == 0)
                url = base + sep + "q=" + url_enc(q);
            else
                url = base + "/search?q=" + url_enc(q);
        } else if (engine == "custom") {
            std::string tmpl = req.get_param_value("custom_url");
            if (tmpl.empty()) tmpl = req.get_param_value("url");
            if (tmpl.empty()) { fail(400, "custom search URL template is not set; set it in Settings (searchCustomUrl) with a {query} placeholder"); return; }
            if (tmpl.find("{query}") == std::string::npos) { fail(400, "custom search URL template must contain a {query} placeholder"); return; }
            if (!is_http(tmpl)) { fail(400, "custom search URL template must start with http:// or https://"); return; }
            url = tmpl;
            size_t p = 0;
            while ((p = url.find("{query}", p)) != std::string::npos) {
                url.replace(p, 7, url_enc(q));
                p += url_enc(q).size();
            }
        } else {
            fail(400, "unknown search engine '" + engine + "'; allowed engines: ddg, mojeek, searxng, custom");
            return;
        }
        std::string body;
        std::string key = "s:" + engine + ":" + url;
        bool hit = cache_get(key, body);
        if (!hit) {
            body = win_http_get(url, 400 * 1024);
            if (!body.empty()) {
                body = html_to_text(body, 12000);
                cache_put(key, body);
            }
        }
        if (body.empty()) { fail(502, "search failed"); return; }
        res.set_header("X-Cache", hit ? "hit" : "miss");
        res.set_content(body, "text/plain; charset=utf-8");
    });

    // ---- scheduled tasks: store, matcher, "Run now", last output ----
    // Runs on the scheduler thread below (started before listen), local only.
    register_sched_routes(svr, app, tools_local);

    svr.Get("/api/models", [&app](const httplib::Request& req, httplib::Response& res) {
        std::string dir = app.models_dir_get();
        if (req.has_param("dir")) {
            std::string want = req.get_param_value("dir");
            std::error_code ec;
            if (!want.empty() && fs::is_directory(want, ec)) {
                dir = want;
                app.models_dir_set(dir);
            }
        }
        auto models = list_models(dir);
        std::string cur_name, cur_path;
        int cur_ctx = 0;
        {
            std::lock_guard<std::mutex> lk(app.load_mu);
            cur_name = app.load_current;
            cur_ctx = app.load_ctx;
        }
        if (cur_ctx == 0) cur_ctx = app.opt.ctx;
        for (auto& m : models)
            if (m.name == cur_name) cur_path = m.path;
        std::string out = "{\"current\":" + jstr(cur_name) + ",\"current_path\":" +
                          jstr(cur_path) + ",\"dir\":" + jstr(dir) + ",\"ctx\":" +
                          std::to_string(cur_ctx) + ",\"models\":[";
        for (size_t i = 0; i < models.size(); i++) {
            auto& m = models[i];
            char gb[32];
            snprintf(gb, sizeof(gb), "%.2f", m.gb);
            if (i) out += ",";
            out += "{\"name\":" + jstr(m.name) + ",\"path\":" + jstr(m.path) + ",\"arch\":" +
                   jstr(m.arch) + ",\"quant\":" + jstr(m.quant) + ",\"mixed\":" +
                   (m.mixed ? "true" : "false") + ",\"mix\":" + jstr(m.mix) + ",\"gb\":" + gb +
                   ",\"supported\":" + (m.supported ? "true" : "false") + ",\"loaded\":" +
                   (m.name == cur_name ? "true" : "false") + ",\"reason\":" + jstr(m.reason) +
                   "}";
        }
        out += "]}";
        res.set_header("Cache-Control", "no-cache");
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
        // Stop everything that is running now, and any request the tool loop
        // tries to start afterwards, until the next user message calls /api/resume.
        g_gen_stop.store(~0ull, std::memory_order_relaxed);
        res.set_content("{\"ok\":true}", "application/json");
    });
    svr.Post("/api/resume", [](const httplib::Request&, httplib::Response& res) {
        // Clear a previous stop-all so the next user message can generate.
        g_gen_stop.store(g_gen_epoch.load(std::memory_order_relaxed), std::memory_order_relaxed);
        res.set_content("{\"ok\":true}", "application/json");
    });

    // Native file picker on the engine PC (first-run "Open model file...").
    // Returns the chosen path; the UI then POSTs it to /api/load. The optional
    // JSON body {title, filter} labels the dialog for the special-file fields.
    svr.Post("/api/pick-model", [](const httplib::Request& req, httplib::Response& res) {
        std::string title = "Open GGUF model", filter = "*.gguf";
        JV j;
        if (!req.body.empty() && json_parse(req.body, j)) {
            if (auto* t = j.get("title")) title = t->s();
            if (auto* f = j.get("filter")) filter = f->s();
        }
        std::string path, err;
        if (!plat::pick_file(title, filter, path, err)) {
            res.status = 409;
            res.set_content("{\"ok\":false,\"error\":" + jstr(err) + "}", "application/json");
            return;
        }
        res.set_header("Cache-Control", "no-cache");
        res.set_content("{\"ok\":true,\"path\":" + jstr(path) + "}", "application/json");
    });

    // Read-only file browser for the UI (load arbitrary paths, including the
    // DSpark draft). Lists immediate subdirectories and *.gguf files. No shell,
    // no globbing, no writes.
    svr.Get("/api/browse", [](const httplib::Request& req, httplib::Response& res) {
        const std::string want = req.has_param("path") ? req.get_param_value("path") : "";
        const BrowseResult b = browse_dir(want);
        res.set_header("Cache-Control", "no-cache");
        if (!b.ok()) {
            res.status = 404;
            res.set_content("{\"ok\":false,\"path\":" + jstr(b.path) + ",\"error\":" +
                                jstr(b.error) + "}",
                            "application/json");
            return;
        }
        res.set_content(browse_json(b), "application/json");
    });

    svr.Post("/api/pick-ple", [](const httplib::Request&, httplib::Response& res) {
        std::string path, err;
        if (!plat::pick_file("Open n-gram/PLE shard", "*.*", path, err)) {
            res.status = 409;
            res.set_content("{\"ok\":false,\"error\":" + jstr(err) + "}", "application/json");
            return;
        }
        res.set_header("Cache-Control", "no-cache");
        res.set_content("{\"ok\":true,\"path\":" + jstr(path) + "}", "application/json");
    });

    // PORT-4: the device numbers the planner needs. PORT-1's probe is not in
    // the tree yet, so take exactly what VkCtx::init already queries. The
    // probe allocates no buffers and submits no work; it is destroyed before
    // start_load(), so it is never a second model consumer.
    auto autofit_device = [&app]() -> AutoFitDevice {
        VkCtx probe;
        probe.init(app.opt.validation);
        AutoFitDevice d = autofit_device_from_vk(probe);
        probe.shutdown();
        return d;
    };

    // Read-only loader state (same JSON as /api/load/status): a client that asks
    // /api/load after a failed POST sees the structured error, stage and bytes.
    svr.Get("/api/load", [&app](const httplib::Request&, httplib::Response& res) {
        res.set_header("Cache-Control", "no-cache");
        res.set_content(app.load_status_json(), "application/json");
    });

    svr.Post("/api/load", [&app, &autofit_device](const httplib::Request& req,
                                                  httplib::Response& res) {
        JV j;
        std::string name, ple, draft, mmproj;
        int want_ctx = 0;
        int want_ram = -1;
        int want_mtp = -1;  // -1 = server default (on; auto-off without a nextn block)
        int want_mtp_n = 0; // 0 = server default (1)
        bool want_auto_fit = false;
        if (json_parse(req.body, j)) {
            auto* m = j.get("model");
            if (!m) m = j.get("path"); // /api/load also accepts {path:...}
            if (m) name = m->s();
            if (auto* p = j.get("ple")) ple = p->s();
            if (auto* dr = j.get("draft")) draft = dr->s();
            if (auto* mp = j.get("mmproj")) mmproj = mp->s();
            if (auto* c = j.get("ctx")) want_ctx = (int)c->n(0);
            if (auto* w = j.get("weights_ram")) want_ram = (int)w->n(100);
            if (auto* t = j.get("mtp"))
                want_mtp = t->type == JV::BOOL ? (t->b ? 1 : 0) : (t->n(1) != 0 ? 1 : 0);
            if (auto* d = j.get("mtp_n")) want_mtp_n = (int)d->n(0);
            if (auto* a = j.get("auto_fit"))
                want_auto_fit = a->type == JV::BOOL ? a->b : (a->n(0) != 0);
        }
        if (name.empty()) {
            res.status = 400;
            res.set_content("{\"ok\":false,\"error\":\"missing model\"}", "application/json");
            return;
        }
        std::error_code ec;
        // Absolute, then cwd-relative, then models_dir-relative: a path from the
        // UI file browser or a shell (`llm\x.gguf`) both work.
        std::string path;
        if (fs::path(name).is_absolute()) {
            path = name;
        } else if (fs::is_regular_file(name, ec)) {
            path = name;
        } else {
            path = (fs::path(app.models_dir_get()) / name).string();
        }
        if (!fs::is_regular_file(path, ec)) {
            res.status = 404;
            res.set_content("{\"ok\":false,\"error\":" + jstr("model not found: " + path) + "}",
                            "application/json");
            return;
        }
        std::string ple_path;
        if (!ple.empty()) {
            if (fs::path(ple).is_absolute()) {
                ple_path = ple;
            } else if (fs::is_regular_file(ple, ec)) {
                ple_path = ple;
            } else {
                ple_path = (fs::path(app.models_dir_get()) / ple).string();
            }
            if (!fs::is_regular_file(ple_path, ec)) {
                res.status = 404;
                res.set_content(
                    "{\"ok\":false,\"error\":" + jstr("PLE shard not found: " + ple_path) + "}",
                    "application/json");
                return;
            }
        }
        // DSpark draft: absolute, then cwd-relative, then models_dir-relative, so
        // both `llm\x.gguf` and a picker path work. Never blocks the load as long
        // as the file exists; the engine validates the target arch.
        std::string draft_path;
        if (!draft.empty()) {
            if (fs::path(draft).is_absolute()) {
                draft_path = draft;
            } else if (fs::is_regular_file(draft, ec)) {
                draft_path = draft;
            } else {
                draft_path = (fs::path(app.models_dir_get()) / draft).string();
            }
            if (!fs::is_regular_file(draft_path, ec)) {
                res.status = 404;
                res.set_content(
                    "{\"ok\":false,\"error\":" + jstr("draft model not found: " + draft_path) + "}",
                    "application/json");
                return;
            }
        }
        // Vision projector override: same path rules as the model. Empty keeps
        // the engine default (auto-discover mmproj-*.gguf next to the model).
        std::string mmproj_path;
        if (!mmproj.empty()) {
            if (fs::path(mmproj).is_absolute()) {
                mmproj_path = mmproj;
            } else if (fs::is_regular_file(mmproj, ec)) {
                mmproj_path = mmproj;
            } else {
                mmproj_path = (fs::path(app.models_dir_get()) / mmproj).string();
            }
            if (!fs::is_regular_file(mmproj_path, ec)) {
                res.status = 404;
                res.set_content(
                    "{\"ok\":false,\"error\":" + jstr("mmproj not found: " + mmproj_path) + "}",
                    "application/json");
                return;
            }
        }
        // PORT-4: build the plan from the header + device before anything is
        // allocated. Refuse returns the PORT-3 error shape and starts no load.
        if (want_auto_fit) {
            if (app.load_state.load() == 1) {
                res.status = 409;
                res.set_content(
                    "{\"ok\":false,\"state\":\"loading\",\"error\":\"a model is already loading\"}",
                    "application/json");
                return;
            }
            {
                // Two failed auto-fit loads are enough; never re-plan in a loop.
                std::lock_guard<std::mutex> lk(app.load_mu);
                if (app.autofit_failures >= 2) {
                    LoadError e;
                    e.code = "autofit_exhausted";
                    e.stage = "plan";
                    e.message =
                        "auto-fit already failed twice for this device; refusing to retry";
                    res.status = 409;
                    res.set_content("{\"ok\":false,\"state\":\"error\"," +
                                        load_error_fields(e) + "}",
                                    "application/json");
                    return;
                }
            }
            const int fit_ctx = (want_ctx >= 1024 && want_ctx <= 1048576)
                                    ? want_ctx
                                    : (app.opt.ctx > 0 ? app.opt.ctx : 16384);
            AutoFitResult ar;
            try {
                ar = autofit_plan(path, autofit_device(), fit_ctx, app.opt.prefill_chunk);
            } catch (const std::exception& ex) {
                LoadError e;
                e.code = "autofit_probe";
                e.stage = "probe";
                e.message = ex.what();
                res.status = 500;
                res.set_content("{\"ok\":false," + load_error_fields(e) + "}",
                                "application/json");
                return;
            }
            if (!ar.ok()) {
                LoadError e;
                e.code = "autofit_plan";
                e.stage = "plan";
                e.message = ar.error;
                res.status = 400;
                res.set_content("{\"ok\":false," + load_error_fields(e) + "}",
                                "application/json");
                return;
            }
            const std::string line = autofit_log_line(ar.plan, ar.input);
            logi("%s", line.c_str()); // one paste-able line per plan
            if (ar.plan.placement == Placement::Refuse) {
                res.status = 409;
                res.set_content(autofit_refuse_json(ar.plan, ar.input), "application/json");
                return;
            }
            // Request fields always win: an explicit ctx/weights_ram is kept.
            const bool ctx_explicit = want_ctx >= 1024 && want_ctx <= 1048576;
            const int applied_ctx = ctx_explicit ? want_ctx : ar.plan.ctx;
            const int applied_ram =
                want_ram >= 0
                    ? std::max(0, std::min(100, want_ram))
                    : (ar.plan.placement == Placement::Stream ? ar.plan.weights_ram_pct : 100);
            const int applied_layers =
                ar.plan.placement == Placement::Partial ? ar.plan.layers : 0;
            int ov_stream = -1, ov_auto = -1, ov_cache = -1;
            if (want_ram < 0) {
                // Execute the plan's placement; a request split is left alone.
                ov_stream = (ar.plan.placement == Placement::Stream ||
                             ar.plan.placement == Placement::HostImport)
                                ? 1
                                : 0;
                ov_auto = 0;
                ov_cache = 0;
            }
            if (!app.start_load(path, applied_ctx, applied_ram, ple_path, draft_path, want_mtp,
                                want_mtp_n, applied_layers, ov_stream, ov_auto, ov_cache, true,
                                mmproj_path)) {
                res.status = 409;
                res.set_content(
                    "{\"ok\":false,\"state\":\"loading\",\"error\":\"a model is already loading\"}",
                    "application/json");
                return;
            }
            FitPlan shown = ar.plan;
            shown.ctx = applied_ctx;
            shown.layers = applied_layers;
            shown.weights_ram_pct = applied_ram;
            res.set_content(
                "{\"ok\":true,\"state\":\"loading\",\"model\":" +
                    jstr(fs::path(path).filename().string()) + ",\"ple\":" +
                    jstr(ple_path.empty() ? std::string()
                                          : fs::path(ple_path).filename().string()) +
                    ",\"draft\":" +
                    jstr(draft_path.empty() ? std::string()
                                            : fs::path(draft_path).filename().string()) +
                    ",\"ctx\":" + std::to_string(applied_ctx) + ",\"weights_ram\":" +
                    std::to_string(applied_ram) + ",\"mtp\":" +
                    (((want_mtp < 0 ? (app.opt.mtp ? 1 : 0) : want_mtp) != 0) ? "true" : "false") +
                    ",\"mtp_n\":" +
                    std::to_string(want_mtp_n < 1
                                       ? app.opt.mtp_n
                                       : std::max(1, std::min(Engine::kMaxDraft, want_mtp_n))) +
                    ",\"applied\":" + autofit_applied_json(shown, applied_ram) +
                    ",\"autofit\":" + jstr(line) + "}",
                "application/json");
            return;
        }

        // A bigger context only takes effect on reload (the KV/SSM buffers are
        // sized at init). Loading runs on a worker thread; the UI polls
        // /api/info or /api/load/status for the loader state.
        const int applied = (want_ctx >= 1024 && want_ctx <= 1048576) ? want_ctx : app.opt.ctx;
        const int applied_ram =
            std::max(0, std::min(100, want_ram < 0 ? app.opt.weights_ram_pct : want_ram));
        const int applied_mtp = want_mtp < 0 ? (app.opt.mtp ? 1 : 0) : want_mtp;
        const int applied_mtp_n =
            want_mtp_n < 1 ? app.opt.mtp_n
                           : std::max(1, std::min(Engine::kMaxDraft, want_mtp_n));
        if (!app.start_load(path, want_ctx, want_ram, ple_path, draft_path, want_mtp,
                            want_mtp_n, -1, -1, -1, -1, false, mmproj_path)) {
            res.status = 409;
            res.set_content(
                "{\"ok\":false,\"state\":\"loading\",\"error\":\"a model is already loading\"}",
                "application/json");
            return;
        }
        res.set_content("{\"ok\":true,\"state\":\"loading\",\"model\":" +
                            jstr(fs::path(path).filename().string()) + ",\"ple\":" +
                            jstr(ple_path.empty() ? std::string()
                                                  : fs::path(ple_path).filename().string()) +
                            ",\"draft\":" +
                            jstr(draft_path.empty() ? std::string()
                                                    : fs::path(draft_path).filename().string()) +
                            ",\"ctx\":" + std::to_string(applied) + ",\"weights_ram\":" +
                            std::to_string(applied_ram) +
                            ",\"mtp\":" + (applied_mtp ? "true" : "false") +
                            ",\"mtp_n\":" + std::to_string(applied_mtp_n) + "}",
                        "application/json");
    });

    svr.Get("/api/load/status", [&app](const httplib::Request&, httplib::Response& res) {
        res.set_header("Cache-Control", "no-cache");
        res.set_content(app.load_status_json(), "application/json");
    });

    // One call for the UI (and for other tools): where the OpenAI-compatible
    // endpoint lives, which model is loaded, context size and loader state.
    svr.Get("/api/info", [&app](const httplib::Request&, httplib::Response& res) {
        std::string host = app.opt.host;
        if (host.empty() || host == "0.0.0.0" || host == "::" || host == "[::]") host = "127.0.0.1";
        if (host.find(':') != std::string::npos && host.front() != '[') host = "[" + host + "]";
        const std::string root = "http://" + host + ":" + std::to_string(app.opt.port);
        std::string cur, path, arch;
        int ctx = 0;
        {
            std::lock_guard<std::mutex> lk(app.load_mu);
            cur = app.load_current;
            path = app.load_path;
            arch = app.load_arch;
            ctx = app.load_ctx;
        }
        if (ctx == 0) ctx = app.opt.ctx;
        std::string out = "{\"root_url\":" + jstr(root) + ",\"base_url\":" + jstr(root + "/v1") +
                          ",\"model\":" + jstr(cur) + ",\"model_path\":" + jstr(path) +
                          ",\"arch\":" + jstr(arch) + ",\"ctx\":" + std::to_string(ctx) +
                          ",\"version\":" + jstr(AULTRAI_VERSION) +
                          ",\"build_no\":" + std::to_string(AULTRAI_BUILD_NO) +
                          ",\"build_stamp\":" + jstr(AULTRAI_BUILD_STAMP) +
                          ",\"api_key_required\":false,\"models_dir\":" +
                          jstr(app.models_dir_get()) + ",\"load\":" + app.load_status_json() + "}";
        res.set_header("Cache-Control", "no-cache");
        res.set_content(out, "application/json");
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
    if (app.engine) {
        logi("[tok] xml_tools=%d qwen35moe=%d", (int)app.engine->tok.xml_tools,
             (int)app.engine->tok.qwen35moe);
    }

    // Nearest free port: requested/default first, then upward to 8100. Probe
    // with a throwaway server because httplib decommissions a failed instance.
    const int first_port = opt_in.port > 0 ? opt_in.port : 8080;
    const int last_port = first_port <= 8100 ? 8100 : first_port;
    int chosen_port = 0;
    for (int p = first_port; p <= last_port; ++p) {
        httplib::Server probe;
        if (probe.bind_to_port(opt_in.host.c_str(), p)) {
            probe.stop();
            chosen_port = p;
            break;
        }
    }
    if (chosen_port == 0) {
        plat::release_single_instance_lock();
        fail("cannot bind %s in port range %d-%d", opt_in.host.c_str(), first_port, last_port);
    }
    app.opt.port = chosen_port;
    if (!svr.bind_to_port(opt_in.host.c_str(), chosen_port)) {
        plat::release_single_instance_lock();
        fail("cannot bind %s:%d", opt_in.host.c_str(), chosen_port);
    }
    const std::string url = serve_url(app.opt);
    // Persist before the model load so a second launch can find this loading
    // instance and open its progress page.
    write_server_state(opt_in.host, chosen_port, url);

    if (!boot_model_path.empty()) {
        if (!app.start_load(boot_model_path, app.opt.ctx, app.opt.weights_ram_pct,
                            app.opt.ple_path, app.opt.draft)) {
            clear_server_state();
            plat::release_single_instance_lock();
            fail("cannot start loading model '%s'", boot_model_path.c_str());
        }
        logi("[serve] loading %s in the background", boot_model_path.c_str());
    }

    const std::string shown_model =
        !boot_model_path.empty() ? fs::path(boot_model_path).filename().string()
                                 : "none - pick one in the UI";
    logi("[serve] %s  (model: %s)", url.c_str(), shown_model.c_str());
    if (opt_in.open_browser) {
        logi("[serve] opening %s", url.c_str());
        std::thread([url] {
            std::this_thread::sleep_for(std::chrono::milliseconds(700));
            open_in_browser(url);
        }).detach();
    }
    sched_start(app); // recurring tasks run while the server is up
    if (!svr.listen_after_bind()) {
        sched_stop();
        clear_server_state();
        plat::release_single_instance_lock();
        fail("cannot listen on %s:%d", opt_in.host.c_str(), chosen_port);
    }
    sched_stop();
    clear_server_state();
    plat::release_single_instance_lock();
    {
        std::lock_guard<std::timed_mutex> lk(app.eng);
        if (app.engine) app.engine->shutdown();
    }
    app.join_load();
    mcp_shutdown(); // no child process may outlive the server
    return 0;
}

} // namespace aul

