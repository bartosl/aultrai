// Muse Glimmer tokenizer parity test (llama4 GPT-4o pre-rules + EOT handling).
//
// Expected ids were produced by llama.cpp (llama-tokenize, build 4b851fbee) on
// the same GGUF, including the leading BOS (add_bos_token=true for this file).
// The engine must match them exactly. Skips (exit 2) when the model is not
// supplied, like the other model-gated tests.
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
        fprintf(stderr, "muse_tokenizer: use: %s <Muse-Glimmer .gguf>\n", argv[0]);
        return 2;
    }
    FILE* probe = fopen(argv[1], "rb");
    if (!probe) {
        fprintf(stderr, "muse_tokenizer: SKIP (missing %s)\n", argv[1]);
        return 2;
    }
    fclose(probe);

    aul::GGUF g;
    g.open(argv[1], false, false);
    aul::Tokenizer tok;
    tok.load(g);

    int fail = 0;
    if (tok.pre_type != "llama4") {
        fprintf(stderr, "muse_tokenizer: FAIL pre_type='%s' (want llama4)\n",
                tok.pre_type.c_str());
        fail = 1;
    }
    // llama4 shares the GPT-4o pre-rules with inkling2, but unlike inkling2 it
    // keeps ignore_merges=false, BOS 200000 and add_bos_token=true.
    if (!tok.gpt4o || tok.ignore_merges || !tok.muse || !tok.add_bos) {
        fprintf(stderr,
                "muse_tokenizer: FAIL gpt4o=%d ignore_merges=%d muse=%d add_bos=%d\n",
                (int)tok.gpt4o, (int)tok.ignore_merges, (int)tok.muse, (int)tok.add_bos);
        fail = 1;
    }
    if (tok.bos_id != 200000 || tok.eos_id != 200001 || tok.eot_id != 200008 ||
        tok.pad_id != 200018) {
        fprintf(stderr, "muse_tokenizer: FAIL bos=%d eos=%d eot=%d pad=%d\n", tok.bos_id,
                tok.eos_id, tok.eot_id, tok.pad_id);
        fail = 1;
    }
    // <|eot|> ends generation; <|eom|> ends a message inside a turn and must not.
    const int32_t eom = tok.token_id("<|eom|>");
    if (!tok.is_eog(tok.eot_id) || !tok.is_eog(tok.eos_id) ||
        (eom >= 0 && tok.is_eog(eom))) {
        fprintf(stderr, "muse_tokenizer: FAIL eog eot=%d eos=%d eom(%d)=%d\n",
                (int)tok.is_eog(tok.eot_id), (int)tok.is_eog(tok.eos_id), eom,
                (int)(eom >= 0 && tok.is_eog(eom)));
        fail = 1;
    }

    const std::vector<Case> cases = {
        {"Hello, world! 1234 tokens.",
         {200000, 19873, 24, 3817, 13, 220, 7235, 32, 22274, 26}},
        {"The Quick Brown Fox 123456 jumps.",
         {200000, 954, 27598, 19529, 34967, 220, 7235, 19596, 67072, 26}},
        {"  leading spaces\n\nnewline", {200000, 220, 10855, 15174, 368, 116600}},
        {"don't STOP--it's 3.14", {200000, 127161, 89417, 353, 90715, 220, 31, 26, 981}},
        {"na\xC3\xAFve caf\xC3\xA9 \xE6\x9D\xB1\xE4\xBA\xAC",
         {200000, 1499, 164301, 49652, 124590}},
        {"<|start|>user<|message|>hi<|eot|>",
         {200000, 200022, 1556, 200023, 5703, 200008}},
    };

    for (const Case& c : cases) {
        const std::vector<int32_t> got = tok.encode(c.text);
        bool ok = got.size() == c.ids.size();
        for (size_t i = 0; ok && i < got.size(); i++) ok = got[i] == c.ids[i];
        if (!ok) {
            fail = 1;
            fprintf(stderr, "muse_tokenizer: FAIL \"%s\"\n  got:", c.text);
            for (int32_t id : got) fprintf(stderr, " %d", id);
            fprintf(stderr, "\n  want:");
            for (int32_t id : c.ids) fprintf(stderr, " %d", id);
            fprintf(stderr, "\n");
        }
    }

    if (fail) return 1;
    printf("muse_tokenizer: PASS (%zu cases, matches llama.cpp)\n", cases.size());
    return 0;
}
