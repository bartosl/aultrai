#pragma once
#include "server/app.h"
#include "server/chat_msg.h"
#include "server/oai_chunk.h"
#include "server/tools.h"
#include <httplib.h>
#include <functional>
#include <string>
#include <vector>

namespace aul {

void sse(httplib::DataSink& sink, const char* ev, const std::string& json);
bool sse_ok(httplib::DataSink& sink, const char* ev, const std::string& json);
bool finish_stream(httplib::DataSink& sink);

struct GenOut {
    std::string text;
    std::string reasoning; // Inkling <|content_thinking|> text (never mixed into text)
    std::vector<ToolCallOut> calls;
    int n_out = 0;
    bool hit_limit = false;
    bool aborted = false;
    double ttft_ms = 0, prefill_ms = 0, decode_ms = 0;
    long long prefill_tokens = 0, decode_tokens = 0;
    long long context_tokens = 0; // full prompt length (prefill_tokens is only the suffix on reuse)
    long long ctx_saved_tokens = 0; // context checkpoint saved for this request (0 = none)
    long long ctx_saved_bytes = 0;
    long long kv_pos = 0;   // engine position after the run (for /metrics parity:
                           // /v1 requests were invisible to the UI context panel
                           // because only /api/chat recorded app.st, 2026-10-31)
};

void note_gen_stats(App& app, const GenOut& g);  // record into app.st (UI /metrics)

// max_tokens is a cap, not a reservation: clamp it to the room left in the KV
// cache so a client asking for more than fits still gets an answer. Only a
// prompt that alone fills the context is an error. Clamps in place.
std::string ctx_check(App& app, size_t prompt_tokens, int& max_tokens);
void gen_run(App& app, const std::vector<int32_t>& ids, int max_tokens, float temp, int top_k,
             float top_p, uint64_t seed, const std::vector<std::string>& stops,
             const std::function<bool(const std::string&)>& on_delta, GenOut& g, bool tools = false,
             const std::function<bool(const ToolCallOut&)>& on_tool = nullptr,
             const std::function<bool()>& peer_alive = nullptr,
             const std::function<bool(const std::string&)>& on_reason = nullptr,
             float presence = 0.0f, float frequency = 0.0f, float repetition = -1.0f,
             int reason_budget = 0, const std::string& context_ckpt = std::string(),
             bool save_context = true, const std::vector<ToolSpec>* tool_specs = nullptr);
std::string metrics_json(const GenOut& g);
}
