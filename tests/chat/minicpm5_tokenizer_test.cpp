// MiniCPM5 pre-tokenizer / BPE parity test.
//
// Expected ids were produced by llama.cpp (b13032, llama-tokenize) on the same
// GGUF. The engine must match them exactly, including the BOS that
// tokenizer.ggml.add_bos_token=true prepends. Skips (exit 2) when the model is
// not supplied, in the same way the other model-gated tests do.
#include "gguf.h"
#include "tokenizer.h"
#include <cstdio>
#include <cstring>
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
        fprintf(stderr, "minicpm5_tokenizer: use: %s <MiniCPM5 Q4_K_M.gguf>\n", argv[0]);
        return 2;
    }
    FILE* probe = fopen(argv[1], "rb");
    if (!probe) {
        fprintf(stderr, "minicpm5_tokenizer: SKIP (missing %s)\n", argv[1]);
        return 2;
    }
    fclose(probe);

    aul::GGUF g;
    g.open(argv[1], false, false);
    aul::Tokenizer tok;
    tok.load(g);

    int fail = 0;
    if (tok.pre_type != "minicpm5") {
        fprintf(stderr, "minicpm5_tokenizer: FAIL pre_type='%s' (want minicpm5)\n",
                tok.pre_type.c_str());
        fail = 1;
    }
    if (!tok.add_bos || tok.bos_id != 0 || tok.eos_id != 1) {
        fprintf(stderr, "minicpm5_tokenizer: FAIL add_bos=%d bos=%d eos=%d (want 1/0/1)\n",
                (int)tok.add_bos, tok.bos_id, tok.eos_id);
        fail = 1;
    }

    const std::vector<Case> cases = {
        {"Hello, world! 1234 tokens.",
         {0, 36417, 33, 1782, 22, 242, 5645, 41, 30358, 35}},
        {"The year 2026 has 365 days.",
         {0, 608, 1161, 242, 1734, 43, 723, 242, 11348, 3036, 35}},
        {"I can't believe it's already 3.66x faster!",
         {0, 62, 571, 728, 4196, 411, 468, 3053, 242, 40, 35, 1525, 109, 11460, 22}},
        {"MiniCPM5-15B-A2.5B",
         {0, 109186, 7739, 66, 42, 34, 701, 55, 5717, 39, 35, 42, 55}},
        {"  leading spaces", {0, 242, 5855, 9783}},
        {"\xE4\xB8\xAD\xE6\x96\x87\xE6\xB5\x8B\xE8\xAF\x95\xEF\xBC\x8C\xE4\xBD\xA0\xE5\xA5\xBD\xE3\x80\x82",
         {0, 44338, 18655, 2994, 1309, 396}},
    };

    for (const Case& c : cases) {
        const std::vector<int32_t> got = tok.encode(c.text);
        bool ok = got.size() == c.ids.size();
        for (size_t i = 0; ok && i < got.size(); i++) ok = got[i] == c.ids[i];
        if (!ok) {
            fail = 1;
            fprintf(stderr, "minicpm5_tokenizer: FAIL \"%s\"\n  got:", c.text);
            for (int32_t id : got) fprintf(stderr, " %d", id);
            fprintf(stderr, "\n  want:");
            for (int32_t id : c.ids) fprintf(stderr, " %d", id);
            fprintf(stderr, "\n");
        }
    }

    if (fail) return 1;
    printf("minicpm5_tokenizer: PASS (%zu cases, matches llama.cpp)\n", cases.size());
    return 0;
}
