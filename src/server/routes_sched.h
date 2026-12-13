// Scheduled-task API (/api/schedules). Registered from server.cpp next to the
// other /api routes; local-only like the workspace and MCP endpoints.
#pragma once
#include <httplib.h>

namespace aul {

struct App;

void register_sched_routes(httplib::Server& svr, App& app, bool tools_local);

} // namespace aul
