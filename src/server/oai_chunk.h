#pragma once
#include <string>

namespace aul {

// One OpenAI-compatible SSE `data:` line (without the trailing blank line) for
// /v1/chat/completions chunks. Kept out of the engine so offline tests can
// check the wire shape.
std::string oai_chunk(const std::string& id, const std::string& model, const std::string& delta_json,
                      const char* finish_reason, const std::string& extra = std::string());

} // namespace aul
