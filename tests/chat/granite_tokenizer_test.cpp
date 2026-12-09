// Granite 4.x pre-tokenizer / BPE / chat-template parity test.
//
// Expected ids were produced by llama.cpp (llama-tokenize, build from
// 2026-11-05) on the same GGUF. The engine must match them exactly. Skips
// (exit 2) when the model is not supplied, like the other model-gated tests.
#include "gguf.h"
#include "tokenizer.h"
#include <cstdio>
#include <string>
#include <vector>

namespace {

struct Case {
    const char* text;
    std::vector<int32_t> ids;
};

} // namespace

int main(int argc, char** argv) {
    if (argc < 2 || !argv[1][0]) {
        fprintf(stderr, "granite_tokenizer: use: %s <Granite .gguf>\n", argv[0]);
        return 2;
    }
    FILE* probe = fopen(argv[1], "rb");
    if (!probe) {
        fprintf(stderr, "granite_tokenizer: SKIP (missing %s)\n", argv[1]);
        return 2;
    }
    fclose(probe);

    aul::GGUF g;
    g.open(argv[1], false, false);
    aul::Tokenizer tok;
    tok.load(g);

    int fail = 0;
    if (tok.pre_type != "granite-docling") {
        fprintf(stderr, "granite_tokenizer: FAIL pre_type='%s' (want granite-docling)\n",
                tok.pre_type.c_str());
        fail = 1;
    }
    if (!tok.granite || !tok.granite_docling) {
        fprintf(stderr, "granite_tokenizer: FAIL granite=%d granite_docling=%d\n",
                (int)tok.granite, (int)tok.granite_docling);
        fail = 1;
    }
    if (tok.add_bos || tok.bos_id != 100283 || tok.eos_id != 100257 ||
        tok.im_start_id != 100256 || tok.im_end_id != 100257) {
        fprintf(stderr, "granite_tokenizer: FAIL add_bos=%d bos=%d eos=%d im_start=%d im_end=%d\n",
                (int)tok.add_bos, tok.bos_id, tok.eos_id, tok.im_start_id, tok.im_end_id);
        fail = 1;
    }

    const std::vector<Case> cases = {
        {"The capital of France is Paris.", {791, 6864, 315, 9822, 374, 12366, 13}},
        {"Hello, world! 1234 tokens.", {9906, 11, 1917, 0, 220, 717, 1958, 11460, 13}},
        {"I can't believe it's 3.66x faster!",
         {40, 649, 956, 4510, 433, 596, 220, 18, 13, 2287, 87, 10819, 0}},
        {"  leading spaces", {220, 6522, 12908}},
        {"Granite-4.2-8B by IBM",
         {91823, 635, 12, 19, 13, 17, 12, 23, 33, 555, 29022}},
        {"Sum of 12,345 and 6789 = 19134; x = 3.14",
         {9370, 315, 220, 717, 11, 12901, 323, 220, 21, 16474, 284, 220, 777, 9565, 26, 865,
          284, 220, 18, 13, 975}},
    };

    for (const Case& c : cases) {
        const std::vector<int32_t> got = tok.encode(c.text);
        bool ok = got.size() == c.ids.size();
        for (size_t i = 0; ok && i < got.size(); i++) ok = got[i] == c.ids[i];
        if (!ok) {
            fail = 1;
            fprintf(stderr, "granite_tokenizer: FAIL \"%s\"\n  got:", c.text);
            for (int32_t id : got) fprintf(stderr, " %d", id);
            fprintf(stderr, "\n  want:");
            for (int32_t id : c.ids) fprintf(stderr, " %d", id);
            fprintf(stderr, "\n");
        }
    }

    // ChatML render: <|im_start|>role\ncontent<|im_end|>\n + the assistant prompt.
    {
        std::vector<aul::ChatMsg> msgs;
        aul::ChatMsg m;
        m.role = "user";
        m.content = "Hi";
        msgs.push_back(m);
        const std::string want =
            "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n";
        const std::string got = tok.chat_prompt(msgs, true);
        if (got != want) {
            fail = 1;
            fprintf(stderr, "granite_tokenizer: FAIL chat_prompt\n  got: [%s]\n  want:[%s]\n",
                    got.c_str(), want.c_str());
        }
        const std::vector<int32_t> ids = tok.encode(want);
        const std::vector<int32_t> want_ids = {100256, 882, 198, 13347, 100257,
                                               198, 100256, 78191, 198};
        if (ids != want_ids) {
            fail = 1;
            fprintf(stderr, "granite_tokenizer: FAIL chat prompt ids\n  got:");
            for (int32_t id : ids) fprintf(stderr, " %d", id);
            fprintf(stderr, "\n  want:");
            for (int32_t id : want_ids) fprintf(stderr, " %d", id);
            fprintf(stderr, "\n");
        }
    }

    if (fail) return 1;
    printf("granite_tokenizer: PASS (%zu cases, matches llama.cpp)\n", cases.size());
    return 0;
}
