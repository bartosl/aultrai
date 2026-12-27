// Hy-MT3-30B-A3B (`hy_v3` / `hunyuan-dense`): chat template renderer.
// The pre-tokenizer is not here: `hunyuan-dense` reuses pre_tokenize_ds3,
// because llama.cpp gives HUNYUAN_DENSE the same regex list as DEEPSEEK3_LLM.
#pragma once
#include "tokenizer.h"
#include <string>
#include <vector>

namespace aul {

// Exact port of Hy-MT3's `tokenizer.chat_template` for the no-tools subset:
// BOS, concatenated system text, <｜hy_User｜>/<｜hy_Assistant｜> turns with
// think_begin/think_end, EOS on non-final assistant turns, generation prompt.
// `reasoning_effort` follows the jinja default when it is not one of
// high|low|no_think; an empty effort is mapped from `enable_thinking`
// (true -> high, false -> no_think).
std::string chat_prompt_hy_v3(const std::vector<ChatMsg>& msgs,
                              bool add_generation_prompt,
                              bool enable_thinking,
                              const std::string& system_block,
                              const std::vector<ChatTool>& tools,
                              const std::string& reasoning_effort);

} // namespace aul
