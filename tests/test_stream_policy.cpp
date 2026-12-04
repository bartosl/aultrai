// INK-012: deterministic decode_stream policy test for Inkling control tokens.
// Opens the real GGUF tokenizer metadata (no weights) and feeds synthetic ids.
#include "gguf.h"
#include "tokenizer.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace aul;

static int failures = 0;

static void ok(const char* what) { printf("[ OK ] %s\n", what); }
static void bad(const char* what, const std::string& detail = {}) {
    printf("[FAIL] %s%s%s\n", what, detail.empty() ? "" : ": ", detail.c_str());
    failures++;
}

int main(int argc, char** argv) {
    if (argc < 2) { printf("usage: test_stream_policy <inkling.gguf>\n"); return 2; }
    GGUF g;
    Tokenizer tok;
    g.open(argv[1]);
    tok.load(g);
    if (!tok.inkling) { bad("tokenizer is not detected as Inkling"); return 1; }

    // Structural and content markers must never appear in streamed user text.
    const char* markers[] = {
        "<|message_user|>",  "<|message_model|>",  "<|message_system|>", "<|message_tool|>",
        "<|content_text|>",  "<|content_thinking|>", "<|content_model_end_sampling|>",
        "<|content_image|>", "<|content_xml|>",    "<|content_invoke_tool_json|>",
        "<|content_invoke_tool_text|>", "<|content_tool_error|>", "<|end_message|>",
        "<|unused_200054|>",
    };
    int checked = 0;
    for (const char* name : markers) {
        const int32_t id = tok.token_id(name);
        if (id < 0) { bad("marker missing from vocab", name); continue; }
        if (!tok.decode_stream(id).empty()) { bad("marker leaked into stream", name); continue; }
        checked++;
    }
    if (checked == (int)(sizeof(markers) / sizeof(markers[0]))) ok("all structural/content markers hidden");

    const int32_t end_id = tok.token_id("<|content_model_end_sampling|>");
    if (tok.eos_id == end_id && tok.is_eog(end_id)) ok("model end token is eos (sampler stops)");
    else bad("model end token is not eos");

    const int32_t hello = tok.token_id("Hello");
    const int32_t bang = tok.token_id("!");
    if (hello < 0 || bang < 0) { bad("text tokens missing from vocab"); return 1; }

    // Simulate a model turn: content_text / Hello / end_message / content_thinking /
    // Hello / end_sampling / message_user / '!'. Only the payload survives.
    std::string streamed;
    streamed += tok.decode_stream(tok.token_id("<|content_text|>"));
    streamed += tok.decode_stream(hello);
    streamed += tok.decode_stream(tok.token_id("<|end_message|>"));
    streamed += tok.decode_stream(tok.token_id("<|content_thinking|>"));
    streamed += tok.decode_stream(hello);
    streamed += tok.decode_stream(tok.token_id("<|content_model_end_sampling|>"));
    streamed += tok.decode_stream(tok.token_id("<|message_user|>"));
    streamed += tok.decode_stream(bang);
    if (streamed == "HelloHello!") ok("stream payload is marker-free");
    else bad("stream payload", streamed);

    // Non-stream decode is intentionally unchanged: raw decode keeps markers,
    // skip_special removes them.
    std::vector<int32_t> ids = {tok.token_id("<|content_text|>"), hello,
                                tok.token_id("<|end_message|>")};
    const std::string raw = tok.decode(ids, false);
    const std::string skipped = tok.decode(ids, true);
    if (raw == "<|content_text|>Hello<|end_message|>") ok("decode() still returns raw markers");
    else bad("decode(raw)", raw);
    if (skipped == "Hello") ok("decode(skip_special) returns text only");
    else bad("decode(skip_special)", skipped);

    if (failures) { printf("STREAM-POLICY: FAIL (%d)\n", failures); return 1; }

    // Regression: a non-Inkling tokenizer must keep the old generic behaviour.
    if (argc >= 3) {
        GGUF g2;
        Tokenizer t2;
        g2.open(argv[2]);
        t2.load(g2);
        if (t2.inkling) {
            bad("second model unexpectedly detected as Inkling");
        } else {
            const int32_t h2 = t2.token_id("Hello");
            if (h2 >= 0) {
                std::vector<int32_t> one = {h2};
                if (t2.decode_stream(h2) == t2.decode(one, false))
                    ok("non-Inkling text token streams unchanged");
                else
                    bad("non-Inkling text token changed");
            } else {
                ok("non-Inkling tokenizer loaded (no 'Hello' token)");
            }
        }
    }

    if (failures) { printf("STREAM-POLICY: FAIL (%d)\n", failures); return 1; }
    printf("STREAM-POLICY: PASS (%d markers, payload bytes)\n", checked);
    return 0;
}
