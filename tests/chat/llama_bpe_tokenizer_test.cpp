// DeepSeek-R1-Distill-Llama (`llama-bpe` pre) tokenizer + chat-template test.
//
// Expected ids come from an independent Python BPE implementation run over
// this GGUF's own merges (llama3 pre-tokenizer regex, \p{N}{1,3} groups), not
// from the engine - a single-digit pre-split would give different ids for the
// digit cases. encode() prepends BOS (128000, add_bos_token=true). Skips
// (exit 2) when the model is not supplied, like the other model-gated tests.
#include "gguf.h"
#include "tokenizer.h"
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace {

struct Case {
    const char* text;
    std::vector<int32_t> ids; // including the prepended BOS 128000
};

// DeepSeek markers spelled with hex escapes (｜ = U+FF5C, ▁ = U+2581) so the
// source stays ASCII; the numeric ids below anchor the spelling to the file.
const char* kBegin = "<\xEF\xBD\x9C" "begin" "\xE2\x96\x81" "of" "\xE2\x96\x81" "sentence" "\xEF\xBD\x9C" ">";
const char* kEndSentence = "<\xEF\xBD\x9C" "end" "\xE2\x96\x81" "of" "\xE2\x96\x81" "sentence" "\xEF\xBD\x9C" ">";
const char* kUser = "<\xEF\xBD\x9C" "User" "\xEF\xBD\x9C" ">";
const char* kAssistant = "<\xEF\xBD\x9C" "Assistant" "\xEF\xBD\x9C" ">";
const char* kToolOutputsBegin = "<\xEF\xBD\x9C" "tool" "\xE2\x96\x81" "outputs" "\xE2\x96\x81" "begin" "\xEF\xBD\x9C" ">";
const char* kToolOutputBegin = "<\xEF\xBD\x9C" "tool" "\xE2\x96\x81" "output" "\xE2\x96\x81" "begin" "\xEF\xBD\x9C" ">";
const char* kToolOutputEnd = "<\xEF\xBD\x9C" "tool" "\xE2\x96\x81" "output" "\xE2\x96\x81" "end" "\xEF\xBD\x9C" ">";
const char* kToolOutputsEnd = "<\xEF\xBD\x9C" "tool" "\xE2\x96\x81" "outputs" "\xE2\x96\x81" "end" "\xEF\xBD\x9C" ">";

bool ids_eq(const std::vector<int32_t>& a, const std::vector<int32_t>& b) { return a == b; }

void print_ids(const char* tag, const std::vector<int32_t>& ids) {
    fprintf(stderr, "  %s:", tag);
    for (int32_t id : ids) fprintf(stderr, " %d", id);
    fprintf(stderr, "\n");
}

// ---- synthetic header-format GGUF (arch llama, pre llama3) ----
// Minimal GGUF v3 written by the test: 256 byte tokens + the llama3 header
// specials, a header-format chat_template signature. Tokenizer::load only
// reads KVs, so one dummy tensor is enough. Verifies template-signature
// selection (llama3_chat), the header renderer, special-token encoding and
// eot handling without needing a real Llama 3.x file on disk.
std::string utf8_of(uint32_t cp) {
    std::string s;
    if (cp < 0x80) s += (char)cp;
    else if (cp < 0x800) {
        s += (char)(0xC0 | (cp >> 6));
        s += (char)(0x80 | (cp & 63));
    } else {
        s += (char)(0xE0 | (cp >> 12));
        s += (char)(0x80 | ((cp >> 6) & 63));
        s += (char)(0x80 | (cp & 63));
    }
    return s;
}

bool write_synthetic_header_gguf(const char* path) {
    FILE* f = fopen(path, "wb");
    if (!f) return false;
    auto w32 = [&](uint32_t v) { fwrite(&v, 4, 1, f); };
    auto w64 = [&](uint64_t v) { fwrite(&v, 8, 1, f); };
    auto wstr = [&](const std::string& s) {
        w64(s.size());
        fwrite(s.data(), 1, s.size(), f);
    };
    auto kv_str = [&](const char* k, const std::string& v) {
        wstr(k);
        w32(8); // GGUF_STRING
        wstr(v);
    };
    auto kv_u32 = [&](const char* k, uint32_t v) {
        wstr(k);
        w32(4); // GGUF_UINT32
        w32(v);
    };
    auto kv_bool = [&](const char* k, bool v) {
        wstr(k);
        w32(7); // GGUF_BOOL
        uint8_t b = v ? 1 : 0;
        fwrite(&b, 1, 1, f);
    };
    // byte tokens in byte order (token id == byte value), specials after
    std::vector<int> bs;
    for (int i = 33; i <= 126; i++) bs.push_back(i);
    for (int i = 161; i <= 172; i++) bs.push_back(i);
    for (int i = 174; i <= 255; i++) bs.push_back(i);
    std::vector<uint32_t> cp_of(256, 0);
    for (int b : bs) cp_of[(size_t)b] = (uint32_t)b;
    int n = 0;
    for (int b = 0; b < 256; b++)
        if (!cp_of[(size_t)b]) cp_of[(size_t)b] = (uint32_t)(256 + n++);
    std::vector<std::string> toks;
    std::vector<uint8_t> types;
    for (int b = 0; b < 256; b++) {
        toks.push_back(utf8_of(cp_of[(size_t)b]));
        types.push_back(1);
    }
    const char* specials[] = {"<|begin_of_text|>", "<|end_of_text|>", "<|start_header_id|>",
                              "<|end_header_id|>", "<|eot_id|>"};
    for (const char* s : specials) {
        toks.push_back(s);
        types.push_back(3);
    }
    w32(0x46554747); // GGUF magic
    w32(3);          // version
    w64(1);          // n_tensors
    w64(11);         // n_kv
    kv_str("general.architecture", "llama");
    kv_str("tokenizer.ggml.model", "gpt2");
    kv_str("tokenizer.ggml.pre", "llama3");
    kv_str("tokenizer.chat_template",
           "{% for message in messages %}{{ '<|start_header_id|>' + message.role }}<|end_header_id|>{% endfor %}");
    wstr("tokenizer.ggml.tokens");
    w32(9); // GGUF_ARRAY
    w32(8); // elem STRING
    w64(toks.size());
    for (const auto& t : toks) wstr(t);
    wstr("tokenizer.ggml.token_type");
    w32(9);
    w32(0); // elem UINT8
    w64(types.size());
    fwrite(types.data(), 1, types.size(), f);
    kv_u32("tokenizer.ggml.bos_token_id", 256);
    kv_u32("tokenizer.ggml.eos_token_id", 260); // <|eot_id|>, instruct-style
    kv_u32("tokenizer.ggml.padding_token_id", 257);
    kv_bool("tokenizer.ggml.add_bos_token", true);
    kv_bool("tokenizer.ggml.add_eos_token", false);
    wstr("token_embd.weight");
    w32(2); // n_dims
    w64(64);
    w64(toks.size());
    w32(0); // F32
    w64(0); // offset
    const long pos = ftell(f);
    const long rem = (32 - (pos % 32)) % 32;
    for (long i = 0; i < rem; i++) fputc(0, f);
    const std::vector<char> zeros(64 * toks.size() * 4, 0);
    fwrite(zeros.data(), 1, zeros.size(), f);
    fclose(f);
    return true;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2 || !argv[1][0]) {
        fprintf(stderr, "llama_bpe_tokenizer: use: %s <DeepSeek-R1-Distill-Llama.gguf>\n", argv[0]);
        return 2;
    }
    FILE* probe = fopen(argv[1], "rb");
    if (!probe) {
        fprintf(stderr, "llama_bpe_tokenizer: SKIP (missing %s)\n", argv[1]);
        return 2;
    }
    fclose(probe);

    aul::GGUF g;
    g.open(argv[1], false, false);
    aul::Tokenizer tok;
    tok.load(g);

    int fail = 0;
    auto check = [&](bool ok, const char* name) {
        if (!ok) {
            fail = 1;
            fprintf(stderr, "llama_bpe_tokenizer: FAIL %s\n", name);
        }
    };
    check(tok.pre_type == "llama-bpe", "pre_type is llama-bpe");
    check(tok.llama_bpe, "llama_bpe flag set");
    check(tok.add_bos && tok.bos_id == 128000 && tok.eos_id == 128001 && tok.pad_id == 128001,
          "add_bos/bos/eos/pad ids (128000/128001/128001)");
    check(tok.is_eog(128001), "eos 128001 is eog");
    check(tok.is_eog(128009), "<|eot_id|> 128009 is eog");
    check(!tok.is_eog(128013), "<think> 128013 is not eog");
    check(tok.ds_chat && !tok.llama3_chat, "GGUF template signature selects the DeepSeek chat render");

    // Special tokens must encode as single control ids (plus the BOS prefix).
    const struct {
        const char* text;
        int32_t id;
    } specials[] = {
        {kBegin, 128000},       {"<|start_header_id|>", 128006}, {"<|end_header_id|>", 128007},
        {"<|eot_id|>", 128009}, {kEndSentence, 128001},          {kUser, 128011},
        {kAssistant, 128012},   {"<think>", 128013},             {"</think>", 128014},
    };
    for (const auto& sp : specials) {
        check(tok.token_id(sp.text) == sp.id, "special token id in vocab");
        const std::vector<int32_t> want{128000, sp.id};
        const std::vector<int32_t> got = tok.encode(sp.text);
        if (!ids_eq(got, want)) {
            fail = 1;
            fprintf(stderr, "llama_bpe_tokenizer: FAIL special \"%s\"\n", sp.text);
            print_ids("got", got);
            print_ids("want", want);
        }
    }

    const std::vector<Case> cases = {
        {"Hello, world! 1234 tokens.", {128000, 9906, 11, 1917, 0, 220, 4513, 19, 11460, 13}},
        {"I can't believe it's 17 * 24 = 408!",
         {128000, 40, 649, 956, 4510, 433, 596, 220, 1114, 353, 220, 1187, 284, 220, 18058, 0}},
        {"def square(x): return x**2", {128000, 755, 9518, 2120, 1680, 471, 865, 334, 17}},
        {"1234567", {128000, 4513, 10961, 22}}, // \p{N}{1,3}: "123" "456" "7"
        {"What is the capital of France?", {128000, 3923, 374, 279, 6864, 315, 9822, 30}},
        {"  leading spaces", {128000, 220, 6522, 12908}},
        {"It's 3.66x faster, isn't it?",
         {128000, 2181, 596, 220, 18, 13, 2287, 87, 10819, 11, 4536, 956, 433, 30}},
    };
    for (const Case& c : cases) {
        const std::vector<int32_t> got = tok.encode(c.text);
        if (!ids_eq(got, c.ids)) {
            fail = 1;
            fprintf(stderr, "llama_bpe_tokenizer: FAIL \"%s\"\n", c.text);
            print_ids("got", got);
            print_ids("want", c.ids);
            continue;
        }
        // Roundtrip: decoding reproduces BOS + the original text exactly.
        check(tok.decode(got, false) == std::string(kBegin) + c.text, "roundtrip decode(encode(x))");
    }

    // Chat render: the GGUF template (bos prefix comes from encode(), above).
    auto msg = [](const char* role, const char* content) {
        aul::ChatMsg m;
        m.role = role;
        m.content = content;
        return m;
    };
    {
        const std::string want = std::string(kUser) + "Hi" + kAssistant;
        const std::string got = tok.chat_prompt({msg("user", "Hi")}, true);
        check(got == want, "chat user-only + generation prompt");
        const std::vector<int32_t> ids = tok.encode(got);
        check(ids.size() >= 3 && ids[0] == 128000 && ids[1] == 128011 && ids.back() == 128012,
              "chat ids: BOS, <|User|>, ..., <|Assistant|> (single BOS)");
    }
    {
        const std::string want = std::string("Be brief.") + kUser + "Hi" + kAssistant;
        check(tok.chat_prompt({msg("system", "Be brief."), msg("user", "Hi")}, true) == want,
              "chat system (raw, no separator) + user");
    }
    {
        // Assistant history: <think>...</think> stripped to after the last close.
        const std::string want = std::string(kUser) + "q" + kAssistant + "\n\nAnswer." +
                                 kEndSentence + kAssistant;
        const std::vector<aul::ChatMsg> msgs{msg("user", "q"),
                                             msg("assistant", "<think>reason</think>\n\nAnswer.")};
        check(tok.chat_prompt(msgs, true) == want, "chat assistant history strips think block");
        check(tok.chat_prompt(msgs, false) == want.substr(0, want.size() - std::string(kAssistant).size()),
              "chat without generation prompt");
    }
    {
        // Tool outputs: begin markers, newline-joined, closed at the end; a
        // trailing tool turn suppresses the generation prompt (is_tool).
        aul::ChatMsg call = msg("assistant", "");
        call.tool_calls = "<CALLS>";
        const std::string want = std::string(kUser) + "q" + kAssistant + "<CALLS>" + kEndSentence +
                                 kToolOutputsBegin + kToolOutputBegin + "r1" + kToolOutputEnd + "\n" +
                                 kToolOutputBegin + "r2" + kToolOutputEnd + kToolOutputsEnd;
        const std::vector<aul::ChatMsg> msgs{msg("user", "q"), call, msg("tool", "r1"), msg("tool", "r2")};
        check(tok.chat_prompt(msgs, true) == want, "chat tool-call + tool outputs");
    }

    // ---- synthetic llama3 header-format file (pre llama3 alias) ----------
    {
        const std::string synth_path =
            (std::filesystem::temp_directory_path() / "aultrai_llama_bpe_synth_header.gguf").string();
        check(write_synthetic_header_gguf(synth_path.c_str()), "synthetic GGUF written");
        aul::GGUF sg;
        sg.open(synth_path, false, false);
        aul::Tokenizer stok;
        stok.load(sg);
        check(stok.pre_type == "llama3" && stok.llama_bpe, "synthetic: llama3 pre alias sets llama_bpe");
        check(stok.llama3_chat && !stok.ds_chat, "synthetic: header template signature selects llama3_chat");
        check(stok.is_eog(260), "synthetic: eos/eot 260 is eog");
        check(ids_eq(stok.encode("<|start_header_id|>"), {256, 258}),
              "synthetic: start_header encodes as one special id (+BOS)");
        check(ids_eq(stok.encode("<|eot_id|>"), {256, 260}), "synthetic: eot encodes as one special id (+BOS)");
        const std::string want =
            "<|start_header_id|>system<|end_header_id|>\n\nBe brief.<|eot_id|>"
            "<|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>"
            "<|start_header_id|>assistant<|end_header_id|>\n\n";
        const std::string got = stok.chat_prompt({msg("system", "Be brief."), msg("user", "  Hi\n")}, true);
        if (got != want) {
            fail = 1;
            fprintf(stderr, "llama_bpe_tokenizer: FAIL synthetic header render\n  got: [%s]\n  want:[%s]\n",
                    got.c_str(), want.c_str());
        }
        remove(synth_path.c_str());
    }

    if (fail) return 1;
    printf("llama_bpe_tokenizer: PASS (%zu cases + specials + chat renders)\n", cases.size());
    return 0;
}
