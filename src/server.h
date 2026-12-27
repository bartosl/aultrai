// HTTP server + web UI on top of the engine (README 6.8).
#pragma once
#include <string>

namespace aul {

struct ServeOptions {
    std::string model;   // may be empty -> pick the best supported model in models/
    std::string models_dir = "models";
    std::string workspace; // chats/workspace root (--workspace); empty = <exe_dir>/chats
    std::string host = "127.0.0.1";
    int port = 8080;
    int ctx = 16384; // 0 = auto: fit the memory budget (min 4k, cap 128k)
    bool validation = false;
    int prefill_chunk = 512;
    int prefill_kv_span = 131072;
    bool mtp = true;     // MTP speculative decoding; auto-off on files without a nextn block
    int mtp_n = 1;       // draft tokens per round
    bool stream_weights = false; // force the packed weights onto disk (testing)
    int weight_cache_gb = 0;     // RAM kept for them; 0 = half of physical RAM
    bool auto_memory = false;    // let the engine decide: RAM if it fits, else stream
    int weights_ram_pct = 100;   // % of the weights kept in RAM; rest streams from disk
    std::string ple_path;        // external n-gram/PLE shard for split models (--ple)
    std::string mmproj;          // vision projector (--mmproj); empty = auto-discover
    std::string draft;           // explicit DSpark draft (--draft); empty = auto-discover
    bool no_think = false;       // --no-think server-wide default (requests can override)
    bool open_browser = false;   // open the web UI after the server starts
    bool defer_load = false;     // start with no model; the UI picker loads one
    bool allow_mcp = false;      // --allow-mcp: enable MCP on a non-loopback bind
    bool deny_mcp = false;       // --no-mcp: force MCP off even on loopback
};

// Blocks until the server is stopped (Ctrl+C).
int serve(const ServeOptions& opt);

} // namespace aul
