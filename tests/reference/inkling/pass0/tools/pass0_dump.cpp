// INK-058: dump deterministic pass-0 tensors from the pinned llama.cpp.
//
// This example is not upstream; it is built by tests/inkling_pass0_reference.ps1
// after applying llama-inkling-pass0.patch (loop-count/stop-after env hooks).
//
// Usage:
//   llama-pass0-dump -m model.gguf -p "prompt" -o outdir [--stop-after N]
//
// Writes little-endian f32 files:
//   layer_<il>.f32      last prompt token, n_embd floats (layer input il)
//   layer_<il>_all.f32  n_tokens * n_embd floats (token-major)
//   out_norm.f32        t_layer_inp[n_layer] = output mix + output_norm (last token)
//   out_norm_all.f32    n_tokens * n_embd
//   logits_post.f32     full pass only, post-softcap logits (n_vocab)
//   logits_pre.f32      full pass only, inverse-softcapped logits (n_vocab)
//   dump.json           ids, shapes, stop_after, softcap
#include "llama.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static bool write_f32(const std::string & path, const float * data, size_t n) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) {
        fprintf(stderr, "pass0: cannot open %s\n", path.c_str());
        return false;
    }
    const size_t got = fwrite(data, sizeof(float), n, f);
    fclose(f);
    if (got != n) {
        fprintf(stderr, "pass0: short write %s\n", path.c_str());
        return false;
    }
    return true;
}

int main(int argc, char ** argv) {
    std::string model_path, prompt, outdir;
    int stop_after = 0, n_gpu_layers = 0;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "-m") && i + 1 < argc) model_path = argv[++i];
        else if (!strcmp(argv[i], "-p") && i + 1 < argc) prompt = argv[++i];
        else if (!strcmp(argv[i], "-o") && i + 1 < argc) outdir = argv[++i];
        else if (!strcmp(argv[i], "--stop-after") && i + 1 < argc) stop_after = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-ngl") && i + 1 < argc) n_gpu_layers = atoi(argv[++i]);
    }
    if (model_path.empty() || prompt.empty() || outdir.empty()) {
        fprintf(stderr, "usage: %s -m model.gguf -p prompt -o outdir [--stop-after N]\n", argv[0]);
        return 1;
    }
    if (stop_after == 0) {
        if (const char * env = getenv("LLAMA_INKLING_STOP_AFTER")) {
            stop_after = atoi(env);
        }
    }

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        fprintf(stderr, "pass0: model load failed\n");
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_embd  = llama_model_n_embd(model);
    const int n_layer = llama_model_n_layer(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    std::vector<llama_token> ids(prompt.size() + 8);
    int n_tok = llama_tokenize(vocab, prompt.c_str(), (int32_t) prompt.size(), ids.data(),
                               (int32_t) ids.size(), /*add_special=*/false, /*parse_special=*/true);
    if (n_tok < 0) {
        ids.resize((size_t)(-n_tok));
        n_tok = llama_tokenize(vocab, prompt.c_str(), (int32_t) prompt.size(), ids.data(),
                               (int32_t) ids.size(), false, true);
    }
    if (n_tok <= 0) {
        fprintf(stderr, "pass0: tokenize failed\n");
        return 1;
    }
    ids.resize((size_t) n_tok);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx   = (uint32_t) (n_tok + 16);
    cparams.n_batch = (uint32_t) n_tok;
    cparams.n_ubatch = (uint32_t) n_tok;
    cparams.no_perf = true;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        fprintf(stderr, "pass0: context init failed\n");
        return 1;
    }

    const int stop = (stop_after > 0 && stop_after < n_layer) ? stop_after : n_layer;
    for (int il = 0; il < stop; ++il) {
        llama_set_embeddings_layer_inp(ctx, (uint32_t) il, true);
    }
    llama_set_embeddings_layer_inp(ctx, (uint32_t) n_layer, true);

    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    llama_batch_ext_clear(batch);
    for (int i = 0; i < n_tok; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, ids[(size_t) i]);
        const llama_pos pos = i;
        llama_batch_ext_set_pos(batch, idx, &pos);
    }
    llama_batch_ext_set_output_logits(batch, n_tok - 1, true);

    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) {
        fprintf(stderr, "pass0: decode failed\n");
        return 1;
    }

    bool ok = true;
    for (int il = 0; il < stop; ++il) {
        const float * p = llama_get_embeddings_layer_inp(ctx, (uint32_t) il);
        if (!p) { fprintf(stderr, "pass0: layer %d null\n", il); ok = false; break; }
        char name[64];
        snprintf(name, sizeof(name), "/layer_%d.f32", il);
        ok = ok && write_f32(outdir + name, p + (size_t)(n_tok - 1) * n_embd, (size_t) n_embd);
        snprintf(name, sizeof(name), "/layer_%d_all.f32", il);
        ok = ok && write_f32(outdir + name, p, (size_t) n_tok * n_embd);
    }
    {
        const float * p = llama_get_embeddings_layer_inp(ctx, (uint32_t) n_layer);
        if (!p) { fprintf(stderr, "pass0: output norm null\n"); ok = false; }
        else {
            ok = ok && write_f32(outdir + "/out_norm.f32",
                                 p + (size_t)(n_tok - 1) * n_embd, (size_t) n_embd);
            ok = ok && write_f32(outdir + "/out_norm_all.f32", p, (size_t) n_tok * n_embd);
        }
    }

    float cap = 0.0f;
    {
        char buf[64] = {0};
        const char * keys[] = {
            "inkling2_loop.final_logit_softcapping",
            "inkling2.final_logit_softcapping",
        };
        for (const char * key : keys) {
            if (llama_model_meta_val_str(model, key, buf, sizeof(buf)) > 0) {
                cap = (float) atof(buf);
                if (cap > 0.0f) break;
            }
        }
    }

    if (stop == n_layer) {
        const float * post = llama_get_logits(ctx);
        if (!post) {
            fprintf(stderr, "pass0: logits null\n");
            ok = false;
        } else {
            ok = ok && write_f32(outdir + "/logits_post.f32", post, (size_t) n_vocab);
            std::vector<float> pre((size_t) n_vocab);
            for (int i = 0; i < n_vocab; ++i) {
                if (cap > 0.0f) {
                    double z = (double) post[i] / cap;
                    z = z > 0.999999 ? 0.999999 : (z < -0.999999 ? -0.999999 : z);
                    pre[(size_t) i] = (float)(cap * 0.5 * log((1.0 + z) / (1.0 - z)));
                } else {
                    pre[(size_t) i] = post[i];
                }
            }
            ok = ok && write_f32(outdir + "/logits_pre.f32", pre.data(), pre.size());
        }
    }

    FILE * j = fopen((outdir + "/dump.json").c_str(), "wb");
    if (j) {
        fprintf(j, "{\n  \"schema_version\": 1,\n  \"kind\": \"inkling-pass0-dump\",\n");
        fprintf(j, "  \"ids\": [");
        for (int i = 0; i < n_tok; ++i) fprintf(j, "%s%d", i ? ", " : "", ids[(size_t) i]);
        fprintf(j, "],\n");
        fprintf(j, "  \"n_tokens\": %d,\n  \"n_embd\": %d,\n  \"n_layer\": %d,\n", n_tok, n_embd, n_layer);
        fprintf(j, "  \"stop_after\": %d,\n  \"n_vocab\": %d,\n  \"softcap\": %.9g\n}\n", stop, n_vocab, cap);
        fclose(j);
    } else {
        ok = false;
    }

    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return ok ? 0 : 1;
}
