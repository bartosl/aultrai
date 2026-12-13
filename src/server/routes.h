#pragma once
#include <httplib.h>

namespace aul {
struct App;
void route_api_chat(App& app, const httplib::Request& req, httplib::Response& res);
void route_v1_models(App& app, const httplib::Request& req, httplib::Response& res);
void route_api_v1_models(App& app, const httplib::Request& req, httplib::Response& res);
void route_v1_chat(App& app, const httplib::Request& req, httplib::Response& res,
                   int lock_wait_s = 1800);
void route_v1_completions(App& app, const httplib::Request& req, httplib::Response& res);
}
