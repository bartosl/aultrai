#pragma once
#include "server/json.h"
#include "tokenizer.h"
#include <string>
#include <vector>

namespace aul {

// Parse an OpenAI/OpenCode/Anthropic-style request (`messages` nested in `j`,
// or `j` itself as the messages array) into ChatMsg. Preserves all text,
// image, video, audio, and file/document parts uniformly across models so the
// capability-aware media/file preprocessor can decode or degrade them cleanly.
void parse_chat_messages(const JV& j, std::vector<ChatMsg>& out, bool lfm, bool xml, bool inkling,
                         bool minicpm5 = false, bool vision = false, bool r1_qwen = false,
                         bool ds41 = false, bool gemma4 = false);

} // namespace aul
