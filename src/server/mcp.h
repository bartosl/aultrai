// MCP (Model Context Protocol) client: register servers in the UI, discover
// their tools, call them from the chat. stdio transport (spawned child).
#pragma once
#include <string>
#include "server/json.h"

namespace aul {

// One startup policy for MCP. --no-mcp wins; --allow-mcp enables any bind;
// otherwise MCP is enabled only when the server listens on loopback.
bool mcp_enabled_for(const std::string& host, bool allow_flag, bool deny_flag);

// Replace the registry from an mcp.json document ({"servers":[...]}). Never
// spawns; children start lazily on the first tools/list or tools/call.
void mcp_configure(const JV& doc);

// Load/validate mcp.json (plat::config_dir()/mcp.json, AULTRAI_MCP_CONFIG
// override) and install its servers. Missing file = empty registry.
bool mcp_load(std::string* err);

std::string mcp_servers_json();
bool mcp_upsert(const std::string& id, const std::string& body_json, std::string* err);
bool mcp_remove(const std::string& id, std::string* err);
bool mcp_test(const std::string& id, std::string& out, std::string* err);
std::string mcp_tools_json();
bool mcp_call(const std::string& server, const std::string& tool, const std::string& args_json,
              std::string& out, std::string* err);
void mcp_shutdown();

} // namespace aul
