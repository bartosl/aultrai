// LFM2 family tokenizer test: raw prompts start with BOS exactly once.
//
// The LFM2 GGUFs may omit tokenizer.ggml.add_bos_token (LFM2.5-8B-A1B does),
// but the reference tokenizer still starts a raw sequence with BOS. encode()
// keeps the historical BOS-free behaviour (the chat template emits BOS
// itself); raw_prompt_ids() is the raw-path guarantee this test pins.
// Skips (exit 2) when the model is not supplied, like the other model-gated
// tokenizer tests.
#include "gguf.h"
#include "tokenizer.h"
#include <cstdio>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2 || !argv[1][0]) {
        fprintf(stderr, "lfm2_tokenizer: use: %s <LFM2/LFM2.5 gguf>\n", argv[0]);
        return 2;
    }
    FILE* probe = fopen(argv[1], "rb");
    if (!probe) {
        fprintf(stderr, "lfm2_tokenizer: SKIP (missing %s)\n", argv[1]);
        return 2;
    }
    fclose(probe);

    aul::GGUF g;
    g.open(argv[1], false, false);
    aul::Tokenizer tok;
    tok.load(g);

    int fail = 0;
    if (tok.pre_type != "lfm2") {
        fprintf(stderr, "lfm2_tokenizer: FAIL pre_type='%s' (want lfm2)\n", tok.pre_type.c_str());
        fail = 1;
    }
    if (tok.bos_id < 0) {
        fprintf(stderr, "lfm2_tokenizer: FAIL no bos_token_id\n");
        return 1;
    }

    // Raw prompts begin with BOS, and the rest is exactly encode().
    const std::string text = "The capital of France is";
    std::vector<int32_t> enc = tok.encode(text);
    std::vector<int32_t> raw = tok.raw_prompt_ids(text);
    if (enc.size() && enc.front() == tok.bos_id) enc.erase(enc.begin());
    if (raw.empty() || raw.front() != tok.bos_id) {
        fprintf(stderr, "lfm2_tokenizer: FAIL raw prompt does not start with BOS %d\n", tok.bos_id);
        fail = 1;
    } else if (std::vector<int32_t>(raw.begin() + 1, raw.end()) != enc) {
        fprintf(stderr, "lfm2_tokenizer: FAIL raw prompt body != encode()\n");
        fail = 1;
    }

    // An explicit BOS in the text must not get a second one from
    // raw_prompt_ids: it returns exactly encode()'s ids (a file that sets
    // add_bos_token already prepends BOS in encode, so two leading BOS ids are
    // the reference behaviour there, not this helper's).
    const std::string bos_text = "<|startoftext|>The";
    std::vector<int32_t> enc_bos = tok.encode(bos_text);
    std::vector<int32_t> raw_bos = tok.raw_prompt_ids(bos_text);
    if (raw_bos != enc_bos) {
        fprintf(stderr, "lfm2_tokenizer: FAIL raw_prompt_ids changed an explicit-BOS prompt\n");
        fail = 1;
    } else if (raw_bos.empty() || raw_bos.front() != tok.bos_id) {
        fprintf(stderr, "lfm2_tokenizer: FAIL explicit-BOS prompt lost BOS\n");
        fail = 1;
    }

    // The chat template keeps its own single BOS for a file without
    // add_bos_token (this is the lfm2moe shape; files that set it follow the
    // reference double-BOS and are not asserted here).
    if (!tok.add_bos) {
        std::vector<aul::ChatMsg> msgs{{"user", "Hello"}};
        std::vector<int32_t> chat = tok.encode(tok.chat_prompt(msgs, true, false));
        int chat_lead = 0;
        for (int32_t id : chat)
            if (id == tok.bos_id) chat_lead++;
        if (chat_lead != 1) {
            fprintf(stderr, "lfm2_tokenizer: FAIL chat template %d BOS tokens (want 1)\n",
                    chat_lead);
            fail = 1;
        }
    }

    if (!fail) printf("lfm2_tokenizer: OK (bos %d, add_bos %d)\n", tok.bos_id, (int)tok.add_bos);
    return fail;
}
