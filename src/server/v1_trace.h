#pragma once
#include <string>

namespace aul {

// v1_trace - protocol x-ray for the OpenAI-compatible endpoint.
//
// AULTRAI_V1_TRACE=<path.jsonl}: every /v1/chat request appends JSON lines
//   {"kind":"request","prompt":<rendered ChatML>,"body":<raw request>}
//   {"kind":"frame" ,"data":<SSE chunk or final response json>}
// Purpose: the agent loop (OpenCode/AIUclient over Vercel AI SDK) is only as
// good as our wire compatibility with the baseline's server; this lets us diff
// frame-by-frame AND see the exact ChatML the model was fed. tools/v1_trace_diff.py
// consumes the file and replays the same payload against a reference server.
// Zero cost when the env is unset (single static bool check per call).
bool v1_trace_on();
void v1_trace_request(const std::string& body, const std::string& prompt);
void v1_trace_frame(const std::string& data);

} // namespace aul
