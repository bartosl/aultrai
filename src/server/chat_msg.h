#pragma once
#include "server/json.h"
#include "tokenizer.h"
#include <string>
#include <vector>

namespace aul {

// Parse an OpenAI-style request (`messages` nested in `j`, or `j` itself as the
// messages array) into ChatMsg. Inkling keeps content parts, reasoning, tool
// call ids and structured assistant tool calls; the Qwen/LFM paths keep the old
// flattened text + pre-rendered `tool_calls` blocks byte-for-byte.
void parse_chat_messages(const JV& j, std::vector<ChatMsg>& out, bool lfm, bool xml, bool inkling,
                         bool minicpm5 = false, bool vision = false, bool r1_qwen = false);

} // namespace aul
