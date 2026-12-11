// MCP (Model Context Protocol) client: register servers in the UI, discover
// their tools, call them from the chat. stdio transport (spawned child).
#pragma once
#include <string>
#include "server/json.h"

namespace aul {

// Replace the registry from the profile document (mcp.servers[]).
void mcp_configure(const JV& profile);
std::string mcp_servers_json();
bool mcp_upsert(const std::string& id, const std::string& body_json, std::string* err);
bool mcp_remove(const std::string& id, std::string* err);
bool mcp_test(const std::string& id, std::string& out, std::string* err);
std::string mcp_tools_json();
bool mcp_call(const std::string& server, const std::string& tool, const std::string& args_json,
              std::string& out, std::string* err);
void mcp_shutdown();

} // namespace aul
