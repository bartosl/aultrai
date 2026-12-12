// Qwen2 dense (DeepSeek-R1-Distill-Qwen) tokenizer / chat-template test.
//
// The R1 distill ships the DeepSeek chat template on the Qwen2 vocab: bos/eos
// are the DeepSeek sentence tokens (151646/151643), <｜User｜>/<｜Assistant｜> are
// 151644/151645, and there are no <|im_start|> tokens. Skips (exit 2) when the
// model is not supplied, like the other model-gated tests.
#include "gguf.h"
#include "tokenizer.h"
#include <cstdio>
#include <string>
#include <vector>

namespace {
// ｜ = EF BD 9C, ▁ = E2 96 81 (split literals: hex escapes eat hex letters).
const char* kUser = "<\xEF\xBD\x9C" "User" "\xEF\xBD\x9C" ">";
const char* kAssistant = "<\xEF\xBD\x9C" "Assistant" "\xEF\xBD\x9C" ">";
const char* kBegin = "<\xEF\xBD\x9C" "begin" "\xE2\x96\x81" "of" "\xE2\x96\x81" "sentence" "\xEF\xBD\x9C" ">";
const char* kEnd = "<\xEF\xBD\x9C" "end" "\xE2\x96\x81" "of" "\xE2\x96\x81" "sentence" "\xEF\xBD\x9C" ">";

int fail = 0;
void check_ids(aul::Tokenizer& tok, const std::string& text, const std::vector<int32_t>& want,
               const char* what) {
    const std::vector<int32_t> got = tok.encode(text);
    if (got == want) return;
    fail = 1;
    fprintf(stderr, "qwen2_tokenizer: FAIL %s\n  got:", what);
    for (int32_t id : got) fprintf(stderr, " %d", id);
    fprintf(stderr, "\n  want:");
    for (int32_t id : want) fprintf(stderr, " %d", id);
    fprintf(stderr, "\n");
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 2 || !argv[1][0]) {
        fprintf(stderr, "qwen2_tokenizer: use: %s <R1-Distill-Qwen .gguf>\n", argv[0]);
        return 2;
    }
    FILE* probe = fopen(argv[1], "rb");
    if (!probe) {
        fprintf(stderr, "qwen2_tokenizer: SKIP (missing %s)\n", argv[1]);
        return 2;
    }
    fclose(probe);

    aul::GGUF g;
    g.open(argv[1], false, false);
    aul::Tokenizer tok;
    tok.load(g);

    if (tok.pre_type != "deepseek-r1-qwen" || !tok.r1_qwen_template) {
        fprintf(stderr, "qwen2_tokenizer: FAIL pre_type='%s' r1_template=%d\n",
                tok.pre_type.c_str(), (int)tok.r1_qwen_template);
        fail = 1;
    }
    if (tok.bos_id != 151646 || tok.eos_id != 151643 || tok.im_start_id != -1 ||
        tok.im_end_id != -1 || tok.add_bos) {
        fprintf(stderr, "qwen2_tokenizer: FAIL bos=%d eos=%d im=%d/%d add_bos=%d\n",
                tok.bos_id, tok.eos_id, tok.im_start_id, tok.im_end_id, (int)tok.add_bos);
        fail = 1;
    }
    // Special tokens round-trip as single ids (ids from the file's own vocab).
    check_ids(tok, kBegin, {151646}, "begin_of_sentence");
    check_ids(tok, kUser, {151644}, "User");
    check_ids(tok, kAssistant, {151645}, "Assistant");
    check_ids(tok, kEnd, {151643}, "end_of_sentence");
    check_ids(tok, "The capital of France is Paris.", {785, 6722, 315, 9625, 374, 12095, 13},
              "plain BPE");
    if (tok.decode(tok.encode("Hello, world! 1234 tokens.")) != "Hello, world! 1234 tokens.") {
        fprintf(stderr, "qwen2_tokenizer: FAIL roundtrip\n");
        fail = 1;
    }

    // Chat render: bos + <｜User｜>content, generation prompt <｜Assistant｜>.
    {
        std::vector<aul::ChatMsg> msgs;
        aul::ChatMsg m;
        m.role = "user";
        m.content = "Hi";
        msgs.push_back(m);
        const std::string want = std::string(kBegin) + kUser + "Hi" + kAssistant;
        const std::string got = tok.chat_prompt(msgs, true);
        if (got != want) {
            fail = 1;
            fprintf(stderr, "qwen2_tokenizer: FAIL chat_prompt\n  got: [%s]\n  want:[%s]\n",
                    got.c_str(), want.c_str());
        }
        check_ids(tok, want, {151646, 151644, 13048, 151645}, "chat prompt ids");
    }
    // Assistant history: <think>...</think> stripped (template split), closed by eos token.
    {
        std::vector<aul::ChatMsg> msgs;
        aul::ChatMsg u; u.role = "user"; u.content = "Q?";
        aul::ChatMsg a; a.role = "assistant"; a.content = "<think>reasoning</think>\nAnswer.";
        aul::ChatMsg u2; u2.role = "user"; u2.content = "Next?";
        msgs = {u, a, u2};
        const std::string want = std::string(kBegin) + kUser + "Q?" + kAssistant + "\nAnswer." +
                                 kEnd + kUser + "Next?" + kAssistant;
        const std::string got = tok.chat_prompt(msgs, true);
        if (got != want) {
            fail = 1;
            fprintf(stderr, "qwen2_tokenizer: FAIL history render\n  got: [%s]\n  want:[%s]\n",
                    got.c_str(), want.c_str());
        }
    }

    if (fail) return 1;
    printf("qwen2_tokenizer: PASS (R1-Qwen specials, BPE, chat render)\n");
    return 0;
}
