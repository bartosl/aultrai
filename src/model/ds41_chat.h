// DeepSeek-V4.1 (`deepseek41` / `joyai-llm`): BPE pre-tokenizer, GGUF chat
// template, `<|DSML| calls>` tool parser/renderer, and 2-layer Engram hashing.
#pragma once
#include "tokenizer.h"
#include "server/tools.h"
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace aul {

// 3-pass `joyai-llm` / DeepSeek-V3 pre-tokenizer: \p{N}{1,3}, [CJK]+, and the
// DeepSeek letter/mark/ASCII-punct+alpha/whitespace rules. Linear time.
void pre_tokenize_ds3(const std::string& text,
                      std::vector<std::pair<size_t, size_t>>& spans);

// Exact C++ port of DeepSeek-V4.1's `tokenizer.chat_template`.
std::string chat_prompt_ds41(const std::vector<ChatMsg>& msgs,
                             bool add_generation_prompt,
                             bool enable_thinking,
                             const std::string& system_block,
                             const std::vector<ChatTool>& tools,
                             const std::string& reasoning_effort);

// Tool schema block & assistant history rendering in DSML format.
std::string render_ds41_tools_block(const std::vector<ChatTool>& tools);
std::string render_assistant_tool_calls_ds41(const JV& tcs);

// Streaming / post-generation DSML tool call detection & extraction.
size_t find_ds41_calls_open(const std::string& s);
size_t find_ds41_calls_close(const std::string& s, size_t from);
size_t held_ds41_tag(const std::string& s, size_t n);
bool parse_ds41_tool_calls(const std::string& block_body,
                           std::vector<ToolCallOut>& out);

// Computes the global row indices in `per_layer_token_embd.weight` [256, 768022850]
// for one token position across all Engram layers (24 rows per layer -> 48 rows).
// `history` holds compressed token_map IDs at [pos, pos-1, pos-2, pos-3] (padded
// with token_map[pad_id] past sequence start or image boundaries).
void compute_ds41_engram_rows(const int32_t* history_4,
                              int n_engram_layers,
                              int ngram_size,
                              int heads_per_ngram,
                              const int64_t* layer_multipliers,
                              const uint32_t* head_vocabs,
                              const uint32_t* head_offsets,
                              uint64_t* out_rows);

} // namespace aul
