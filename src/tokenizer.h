// Byte-level BPE tokenizer (GPT-2 style; `qwen2`, `lfm2`, `flint`, and
// `inkling2`/GPT4O pre-tokenizer rules) + Qwen3 chat template.
#pragma once
#include "common.h"
#include "gguf.h"
#include <unordered_map>
#include <array>

namespace aul {

struct ChatPart {
    // "text"/"input_text" (or empty) -> text block; image/audio types follow the
    // GGUF Inkling template; anything else is a hard error.
    std::string type;
    std::string text;
    std::string image_url; // data: URL for image/image_url parts
};

struct ChatToolArg {
    std::string key;
    std::string value_json; // compact JSON value; object key order is preserved
};

struct ChatToolCall {
    std::string id;         // matches a later tool message's tool_call_id
    std::string name;
    std::vector<ChatToolArg> args; // sorted case-sensitively by key at render time
};

struct ChatTool {           // one function declaration (OpenAI tools[i])
    std::string name;
    std::string description;
    std::string parameters_json; // JSON object; canonicalized (sorted keys) at render
    std::string type = "function";
};

struct ChatMsg {
    std::string role;     // "system" | "user" | "assistant" | "tool"
    std::string content;
    // Assistant messages that called tools: pre-rendered "<tool_call>...</tool_call>"
    // blocks (the chat template differs per model, so the caller renders them).
    std::string tool_calls;
    // Inkling template fields.
    std::string reasoning_content;
    std::string name;
    std::string tool_call_id;
    std::vector<ChatToolCall> calls;
    std::vector<ChatPart> parts;
};

class Tokenizer {
public:
    void load(const GGUF& g);

    std::vector<int32_t> encode(const std::string& text, bool allow_special = true) const;
    // Raw (non-chat) prompt ids. Identical to encode() except that the LFM2
    // family always starts a raw sequence with BOS, like the reference
    // tokenizer: these GGUFs may omit add_bos_token (the chat template emits
    // BOS itself, so only the raw path needs the guarantee).
    std::vector<int32_t> raw_prompt_ids(const std::string& text) const;
    std::string decode(const std::vector<int32_t>& ids, bool skip_special = false) const;
    // Streaming decode of one token: CONTROL tokens (<|im_start|>, eos, ...) are
    // dropped, but USER_DEFINED ones (<tool_call>, <|fim_...|>) are kept - they
    // are part of the visible output.
    std::string decode_stream(int32_t id) const;
    std::string token_str(int32_t id) const;
    int32_t token_id(const std::string& s) const; // -1 if absent
    bool is_special(int32_t id) const;
    bool is_eog(int32_t id) const; // end-of-generation (eos + extra eog ids)

    // Inkling ignores `system_block` (tools go through `tools`) and never appends
    // a generation prompt; `reasoning_effort` is "" (0.9), a name ("high", ...),
    // or a number in [0, 0.99]. Other architectures keep their old behaviour.
    std::string chat_prompt(const std::vector<ChatMsg>& msgs,
                            bool add_generation_prompt = true,
                            bool enable_thinking = true,
                            const std::string& system_block = std::string(),
                            const std::vector<ChatTool>& tools = {},
                            const std::string& reasoning_effort = std::string()) const;
    // LFM2: the default reasoning instruction the GGUF chat template injects
    // (DavidAU finetunes). Callers embed it in the system block when tools are used.
    const char* lfm_instructions(bool thinking) const;

    int32_t eos_id = -1, bos_id = -1, pad_id = -1, eot_id = -1;
    int32_t im_start_id = -1, im_end_id = -1, think_open_id = -1, think_close_id = -1;
    int32_t n_vocab = 0;
    std::string pre_type;
    bool qwen35_template = false; // Qwen3.5/3.8 chat template (reasoning effort system prompt)
    bool vision_chat = false;     // Qwen4: render image parts as vision_start/image_pad/vision_end
    bool xml_tools = false;       // Qwen3-Coder-Next tool syntax (<function=x><parameter=y>)
    bool qwen35moe = false;       // Ornith / Qwen3.5-MoE: native GGUF chat template
    bool lfm2 = false;            // LiquidAI LFM2/LFM2.5: ChatML + <|tool_call_start|>
                                // and the llama3 tokenizer pre-rules (\p{N}{1,3})
    bool flint = false;           // Recursive Flint: gpt2 BPE with the "flint" pre-rules
    bool minicpm5 = false;        // MiniCPM5: gpt2 BPE with \p{N}{1,3} number groups
    bool llama_bpe = false;       // llama3 BPE pre-rules (\p{N}{1,3}) for pres
                                  // llama-bpe/llama3/llama-v3; <|eot_id|> is also eog
    bool ds_chat = false;         // GGUF template is the DeepSeek <｜User｜>/<｜Assistant｜>
                                  // one (DeepSeek-R1-Distill-Llama), by signature
    bool llama3_chat = false;     // GGUF template is the llama3 header one
                                  // (<|start_header_id|>...<|eot_id|>), by signature
                                  // (or canonical fallback for the pre family)
    bool gpt4o = false;           // Inkling (`inkling2`): GPT4O pre-rules (case split,
                                // \p{N}{1,3}) + the ignore_merges whole-word shortcut
    bool granite = false;         // IBM Granite 4.x: ChatML turns, no  thinking
    bool r1_qwen_template = false; // DeepSeek-R1-distill template (<｜User｜> turns, no ChatML)
    bool granite_docling = false; // `granite-docling`: the GPT-2 pre-tokenizer rules
    bool ds41 = false;            // DeepSeek-V4.1 (`joyai-llm` + DSML tools)
    bool hy3_tok = false;         // Tencent Hunyuan Hy-MT3 (`hunyuan-dense` pre + hy_v3 chat)
    bool muse = false;            // Meta Muse Glimmer (`muse-glimmer`): EOT ends generation
    bool muse15 = false;          // Muse Glimmer 1.5 template (numeric reasoning strength + commentary)
    bool gemma4 = false;          // Google Gemma 4 (`gemma4`): SPM-style BPE, <|turn>/<turn|>
    bool inkling = false;         // Inkling GGUF chat template (message_*/content_*)
    bool ignore_merges = false;   // emit a pre-token id directly when the span is in vocab
    bool add_bos = false;         // GGUF tokenizer.ggml.add_bos_token; encode() is BOS-free
                                  // by contract, so no BOS is ever prepended here
    bool clean_spaces = false;    // GGUF clean_up_tokenization_spaces; decode() does no
                                  // clean-up, which is the clean_spaces=false behaviour
    std::vector<int32_t> eog_ids_; // every token that ends generation (reference eog list)

private:
    std::vector<std::string> tok_;                       // id -> token string
    std::unordered_map<std::string, int32_t> tok_id_;    // token string -> id
    std::vector<uint8_t> token_type_;
    std::array<int32_t, 256> byte_id_{};                 // byte -> token id
    std::array<uint32_t, 256> b2u_{};                    // byte -> pseudo codepoint
    std::unordered_map<uint32_t, uint8_t> u2b_;          // pseudo codepoint -> byte
    std::unordered_map<uint64_t, int32_t> merge_out_;    // (a,b) -> merged id
    std::unordered_map<uint64_t, int32_t> merge_rank_;   // (a,b) -> rank
    std::vector<std::pair<std::string, int32_t>> specials_;

    static uint64_t pair_key(int32_t a, int32_t b) {
        return ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
    }
    void build_byte_map();
    void pre_tokenize(const std::string& text, std::vector<std::pair<size_t, size_t>>& spans) const;
    std::vector<int32_t> bpe_span(const std::string& text, size_t begin, size_t end) const;
    std::vector<int32_t> bpe_span_gemma4(const std::string& word) const;
};

} // namespace aul
