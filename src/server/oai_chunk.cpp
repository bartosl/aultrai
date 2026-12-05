// OpenAI-compatible SSE chunk formatting for /v1/chat/completions (split out so
// the offline server tests can link it without the engine).
#include "server/oai_chunk.h"
#include "server/json.h"

namespace aul {

std::string oai_chunk(const std::string& id, const std::string& model, const std::string& delta_json,
                      const char* finish_reason, const std::string& extra) {
    std::string p = "{\"id\":" + jstr(id) +
                    ",\"object\":\"chat.completion.chunk\",\"model\":" + jstr(model) +
                    ",\"choices\":[{\"index\":0,\"delta\":" + delta_json + ",\"finish_reason\":" +
                    (finish_reason ? std::string("\"") + finish_reason + "\"" : std::string("null")) + "}]";
    if (!extra.empty()) p += ",\"aultrai\":" + extra;
    p += "}";
    return "data: " + p + "\n\n";
}

} // namespace aul
