// Hy-MT3-30B-A3B tokenizer parity test: the `hunyuan-dense` pre-tokenizer
// and the no-tools hy_v3 chat template.
//
// Token ids: llama.cpp on the same GGUF (add_special=false,
// parse_special=true), saved in
// .agents/hy_v3/oracle/baseline/tokenizer_test.tok.txt.
// Chat prompts: hf-chat_template.jinja rendered with jinja2 3.1.6
// (Environment(trim_blocks=True, lstrip_blocks=True)) and explicit kwargs;
// each case names the reasoning_effort the render was given.
// Skips (exit 2) when the model is not supplied, like the other
// model-gated tests.
#include "gguf.h"
#include "tokenizer.h"
#include <cstdio>
#include <string>
#include <vector>

namespace {

struct TokCase {
    const char* text;
    std::vector<int32_t> ids;
};

struct ChatCase {
    const char* name;
    std::vector<aul::ChatMsg> msgs;
    bool add_generation_prompt;
    bool enable_thinking;
    const char* reasoning_effort;
    const char* want; // jinja2 render, see the comment above each case
};

bool eq_ids(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); i++)
        if (a[i] != b[i]) return false;
    return true;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2 || !argv[1][0]) {
        fprintf(stderr, "hy3_tokenizer: use: %s <Hy-MT3-30B-A3B .gguf>\n", argv[0]);
        return 2;
    }
    FILE* probe = fopen(argv[1], "rb");
    if (!probe) {
        fprintf(stderr, "hy3_tokenizer: SKIP (missing %s)\n", argv[1]);
        return 2;
    }
    fclose(probe);

    aul::GGUF g;
    g.open(argv[1], false, false);
    aul::Tokenizer tok;
    tok.load(g);

    int fail = 0;
    if (tok.pre_type != "hunyuan-dense") {
        fprintf(stderr, "hy3_tokenizer: FAIL pre_type='%s' (want hunyuan-dense)\n",
                tok.pre_type.c_str());
        fail = 1;
    }
    if (!tok.hy3_tok) {
        fprintf(stderr, "hy3_tokenizer: FAIL hy3_tok=false\n");
        fail = 1;
    }
    if (tok.bos_id != 120000 || tok.eos_id != 120025 || tok.pad_id != 120002) {
        fprintf(stderr, "hy3_tokenizer: FAIL bos=%d eos=%d pad=%d\n", tok.bos_id,
                tok.eos_id, tok.pad_id);
        fail = 1;
    }
    // The role markers the template emits are single vocab entries.
    const int32_t user_tok = tok.token_id("<｜hy_User｜>");
    const int32_t asst_tok = tok.token_id("<｜hy_Assistant｜>");
    if (user_tok != 120006 || asst_tok != 120007) {
        fprintf(stderr, "hy3_tokenizer: FAIL <|hy_User|>=%d <|hy_Assistant|>=%d\n",
                user_tok, asst_tok);
        fail = 1;
    }

    // llama.cpp ids for tokenizer_strings.txt (one line per input).
    const std::vector<TokCase> tok_cases = {
        {"Hello, world!", {16883, 11, 2385, 0}},
        {"The quick brown fox jumps over the lazy dog.", {628, 5451, 15019, 31299, 45059, 1197, 252, 36582, 6849, 13}},
        {"今天天气很好，我们一起去公园散步。", {7331, 12523, 16204, 270, 69087, 1453, 15012, 43428, 292}},
        {"こんにちは世界、テストです。", {10510, 19081, 4507, 27057, 5827, 3042, 332, 23480, 39119, 43885, 292}},
        {"カタカナとひらがなと漢字が混ざった文章です。", {23268, 17883, 23268, 33761, 5574, 79263, 9827, 6521, 6969, 5574, 118176, 1708, 6521, 4876, 747, 230, 16264, 6856, 43885, 292}},
        {"123", {7827}},
        {"1234", {7827, 19}},
        {"12345", {7827, 2445}},
        {"a1b22c333d4444", {64, 16, 65, 1859, 66, 13620, 67, 25338, 19}},
        {"    leading spaces", {300, 6255, 10004}},
        {"trailing spaces    ", {24236, 9053, 10004, 249}},
        {"multiple     inner     spaces", {75667, 249, 9829, 249, 10004}},
        {"don't can't won't it's", {25328, 1638, 539, 1638, 4848, 1638, 423, 665}},
        {"snake_case_name and camelCaseName and PascalCase", {26998, 940, 58080, 4491, 289, 66325, 12095, 2359, 289, 56844, 12095}},
        {"if (x >= 10 && y != 0) { return x / y; }", {361, 341, 87, 9078, 206, 605, 3765, 376, 3850, 206, 15, 8, 508, 901, 1025, 1320, 376, 26, 637}},
        {"#include <vector>", {3792, 707, 8319, 29}},
        {"https://example.com/path?query=1&x=2", {7082, 2969, 14233, 3048, 100632, 30, 8140, 28, 16, 5, 87, 28, 17}},
        {"<｜hy_User｜>", {120006}},
        {"<｜hy_Assistant｜>", {120007}},
        {"thinking", {88326}},
        {"  ", {242}},
        {"", {}},
        {"emoji 😀🎉 and symbols ©®™", {20734, 12130, 82457, 208, 14341, 222, 217, 289, 16653, 20031, 19036, 28310}},
        {"中文English混合123 text", {11015, 19405, 9339, 7827, 2602}},
        {"line with tab\tinside", {2020, 413, 11662, 184, 75592}},
        {"!!!???...", {35609, 44015, 2469}},
        {"日本語のテキスト、句読点。", {99706, 3325, 23480, 30144, 39119, 332, 3156, 117428, 818, 292}},
        {"", {}},
    };
    for (const TokCase& c : tok_cases) {
        const std::vector<int32_t> got = tok.encode(c.text);
        if (!eq_ids(got, c.ids)) {
            fail = 1;
            fprintf(stderr, "hy3_tokenizer: FAIL tokenize \"%s\"\n  got:", c.text);
            for (int32_t id : got) fprintf(stderr, " %d", id);
            fprintf(stderr, "\n  want:");
            for (int32_t id : c.ids) fprintf(stderr, " %d", id);
            fprintf(stderr, "\n");
        }
    }

    const std::vector<ChatCase> chat_cases = {
        // jinja2 kwargs: reasoning_effort="high", add_generation_prompt=true, interleaved_thinking=false
        {"system_user_think",
         {{"system", "You are a translator."},
          {"user", "Hello"}},
         true, true, "",
         "<｜hy_begin▁of▁sentence｜>You are a translator.<｜reasoning_mode｜>reasoning_effort:high<｜hy_User｜>Hello<｜hy_Assistant｜><think>"},
        // jinja2 kwargs: reasoning_effort="no_think", add_generation_prompt=true, interleaved_thinking=false
        {"system_user_no_think",
         {{"system", "You are a translator."},
          {"user", "Hello"}},
         true, false, "",
         "<｜hy_begin▁of▁sentence｜>You are a translator.<｜reasoning_mode｜>reasoning_effort:no_think<｜hy_User｜>Hello<｜hy_Assistant｜><think></think>"},
        // jinja2 kwargs: reasoning_effort="low", add_generation_prompt=true, interleaved_thinking=false
        {"system_user_low",
         {{"system", "You are a translator."},
          {"user", "Hello"}},
         true, true, "low",
         "<｜hy_begin▁of▁sentence｜>You are a translator.<｜reasoning_mode｜>reasoning_effort:low<｜hy_User｜>Hello<｜hy_Assistant｜><think>"},
        // jinja2 kwargs: reasoning_effort="high", add_generation_prompt=true, interleaved_thinking=false
        {"system_user_explicit_high_while_disabled",
         {{"system", "You are a translator."},
          {"user", "Hello"}},
         true, false, "high",
         "<｜hy_begin▁of▁sentence｜>You are a translator.<｜reasoning_mode｜>reasoning_effort:high<｜hy_User｜>Hello<｜hy_Assistant｜><think>"},
        // jinja2 kwargs: reasoning_effort="high", add_generation_prompt=true, interleaved_thinking=false
        {"no_system_think",
         {{"user", "Hello"}},
         true, true, "",
         "<｜hy_begin▁of▁sentence｜><｜reasoning_mode｜>reasoning_effort:high<｜hy_User｜>Hello<｜hy_Assistant｜><think>"},
        // jinja2 kwargs: reasoning_effort="high", add_generation_prompt=true, interleaved_thinking=false
        {"empty_system",
         {{"system", ""},
          {"user", "Hi there"}},
         true, true, "",
         "<｜hy_begin▁of▁sentence｜><｜reasoning_mode｜>reasoning_effort:high<｜hy_User｜>Hi there<｜hy_Assistant｜><think>"},
        // jinja2 kwargs: reasoning_effort="high", add_generation_prompt=true, interleaved_thinking=false
        {"multiturn_reasoning_dropped",
         {{"system", "Be brief."},
          {"user", "What is 2+2?"},
          {"assistant", "4", {}, "two plus two"},
          {"user", "And 3+3?"}},
         true, true, "",
         "<｜hy_begin▁of▁sentence｜>Be brief.<｜reasoning_mode｜>reasoning_effort:high<｜hy_User｜>What is 2+2?<｜hy_Assistant｜><think></think>4<eos:6124c78e><｜hy_User｜>And 3+3?<｜hy_Assistant｜><think>"},
        // jinja2 kwargs: reasoning_effort="high", add_generation_prompt=true, interleaved_thinking=false
        {"last_assistant",
         {{"user", "Say hi"},
          {"assistant", "hi"}},
         true, true, "",
         "<｜hy_begin▁of▁sentence｜><｜reasoning_mode｜>reasoning_effort:high<｜hy_User｜>Say hi<｜hy_Assistant｜><think></think>hi"},
        // jinja2 kwargs: reasoning_effort="high", add_generation_prompt=false, interleaved_thinking=false
        {"no_generation_prompt",
         {{"system", "S"},
          {"user", "U"}},
         false, true, "",
         "<｜hy_begin▁of▁sentence｜>S<｜reasoning_mode｜>reasoning_effort:high<｜hy_User｜>U"},
        // jinja2 kwargs: reasoning_effort="low", add_generation_prompt=true, interleaved_thinking=false
        {"multi_system_low",
         {{"system", "A"},
          {"system", "B"},
          {"user", "Q"}},
         true, true, "low",
         "<｜hy_begin▁of▁sentence｜>AB<｜reasoning_mode｜>reasoning_effort:low<｜hy_User｜>Q<｜hy_Assistant｜><think>"},
        // jinja2 kwargs: reasoning_effort="no_think", add_generation_prompt=true, interleaved_thinking=false
        {"user_assistant_user_no_think",
         {{"user", "one"},
          {"assistant", "two", {}, "r"},
          {"user", "three"}},
         true, false, "",
         "<｜hy_begin▁of▁sentence｜><｜reasoning_mode｜>reasoning_effort:no_think<｜hy_User｜>one<｜hy_Assistant｜><think></think>two<eos:6124c78e><｜hy_User｜>three<｜hy_Assistant｜><think></think>"},
        // jinja2 kwargs: reasoning_effort="no_think", add_generation_prompt=true, interleaved_thinking=false
        {"invalid_effort_medium",
         {{"system", "S"},
          {"user", "U"}},
         true, true, "medium",
         "<｜hy_begin▁of▁sentence｜>S<｜reasoning_mode｜>reasoning_effort:no_think<｜hy_User｜>U<｜hy_Assistant｜><think></think>"},
    };
    for (const ChatCase& c : chat_cases) {
        const std::string got = tok.chat_prompt(
            c.msgs, c.add_generation_prompt, c.enable_thinking, std::string(),
            std::vector<aul::ChatTool>(), c.reasoning_effort);
        if (got != c.want) {
            fail = 1;
            fprintf(stderr, "hy3_tokenizer: FAIL chat \"%s\"\n  got:  %s\n  want: %s\n",
                    c.name, got.c_str(), c.want);
            size_t k = 0;
            const std::string want = c.want;
            while (k < got.size() && k < want.size() && got[k] == want[k]) k++;
            fprintf(stderr, "  first diff at %zu (len %zu/%zu)\n  got :", k,
                    got.size(), want.size());
            for (size_t q = (k > 8 ? k - 8 : 0); q < got.size() && q < k + 8; q++)
                fprintf(stderr, " %02x", (unsigned char)got[q]);
            fprintf(stderr, "\n  want:");
            for (size_t q = (k > 8 ? k - 8 : 0); q < want.size() && q < k + 8; q++)
                fprintf(stderr, " %02x", (unsigned char)want[q]);
            fprintf(stderr, "\n");
        }
    }

    if (fail) return 1;
    printf("hy3_tokenizer: PASS (%zu tokenizer strings, %zu chat cases)\n",
           tok_cases.size(), chat_cases.size());
    return 0;
}
