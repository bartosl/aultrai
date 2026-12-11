// Internal process + JSON-RPC framing layer of the MCP stdio client. Kept in
// its own module so mcp.cpp stays focused on the registry/tool logic.
#pragma once
#include <string>
#include "server/json.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/types.h>
#endif

namespace aul {
namespace mcp_detail {

// One spawned child. Win32 handles or POSIX fds, plus the read buffers.
struct Proc {
#ifdef _WIN32
    HANDLE pi = nullptr, po = nullptr, pe = nullptr, child = nullptr;
#else
    int pi = -1, po = -1, pe = -1;
    pid_t child = -1;
#endif
    bool alive = false;
    std::string rbuf;
    std::string stderr_tail;
};

void kill_proc(Proc& p);

// Start command with args_json (array) and env_json (object) applied on top of
// the inherited environment.
bool start_proc(const std::string& command, const std::string& args_json,
                const std::string& env_json, Proc& p, std::string* err);

bool proc_write(Proc& p, const std::string& data);
bool proc_pump(Proc& p); // false when the pipe died

bool take_frame(Proc& p, std::string& msg); // one Content-Length frame
std::string rpc_frame(const std::string& body);
std::string jrpc(int id, const char* method, const std::string& params);

} // namespace mcp_detail
} // namespace aul
