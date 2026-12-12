// CLI diagnostics commands (extracted from main.cpp for the 600-line rule).
#include "cli_cmds.h"
#include "model.h"
#include "server/models.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <vector>

namespace aul {
namespace cli {
namespace fs = std::filesystem;

void usage() {
    fprintf(stderr,
        "aultrai - fast local LLM inference engine (Vulkan)\n"
        "\n"
        "Run with no arguments to start the server and open the web UI.\n"
        "\n"
        "Commands:\n"
        "  --version                  build version, number and date\n"
        "  --info                     model + tokenizer info\n"
        "  --draft-info PATH          inspect a DSpark draft GGUF (read-only)\n"
        "  --mmproj-info PATH         inspect a vision projector GGUF (read-only)\n"
        "  --mmproj-load-test PATH    validate the projector loader (no GPU)\n"
        "  --vision-bench PATH        run the vision encoder on a test image (no model)\n"
        "  --dump-tensors             list GGUF tensors\n"
        "  --tokenize \"text\"          token ids\n"
        "  --tokenize-file PATH       token ids of a UTF-8 file\n"
        "  --chat \"msg\"               templated prompt + ids\n"
        "  --chat-image \"msg\"         the same with one image placeholder (tokenizer check)\n"
        "  --gen \"msg\"                generate (chat template)\n"
        "  --gen-raw \"text\"           generate (no chat template)\n"
        "  --bench                    quick benchmark (fixed prompt)\n"
        "  --bench-prefill            prefill-only benchmark (see --pp / --runs / --prefill-chunk)\n"
        "  --coopmat-bench            fp16 cooperative-matrix throughput probe\n"
        "  --q6k-block-test IN OUT    dequantize one Q6_K block and dump 256 floats\n"
        "  --serve                    HTTP server + web UI (chat, SSE, /metrics)\n"
        "  --open / --no-open         open the UI in the browser when serving\n"
        "  --defer-load               serve with no model; load it from the UI picker\n"
        "  --allow-mcp                enable MCP on a network bind (loopback is on by default)\n"
        "  --no-mcp                   force MCP off even on loopback\n"
        "  --list-models              models/*.gguf s cislami (pre --model N)\n"
        "  --test-prefill \"text\"      compare batched prefill vs token-by-token decode\n"
        "  --logits \"msg\"             top-10 logits per generated step\n"
        "\n"
        "Options:\n"
        "  --model PATH|N  GGUF file, or order number from --list-models (1-based)\n"
        "  -n N            tokens to generate (default 64)\n"
        "  --temp F        temperature (default 0 = greedy)\n"
        "  --top-k N       top-k (default 40)\n"
        "  --top-p F       top-p (default 0.9)\n"
        "  --ctx N         context size (default 16384; 0 = auto-fit RAM cap 128k; explicit up to 1M if memory allows)\n"
        "  --runs N        bench repetitions (default 3)\n"
        "  --layers N      load only N layers (memory switch; output differs from the full model)\n"
        "  --mtp           MTP speculative decoding is ON by default for models with a nextn block\n"
        "  --no-mtp        disable it (compare with --mtp for the real speedup)\n"
        "  --mtp-n N       draft tokens per round, 1-4 (default 1 = best acceptance/speed)\n"
        "  --draft PATH    DSpark draft GGUF (minicpm5_moe target; P4.2 captures only)\n"
  "  --stream-weights  keep the weights on disk (models larger than RAM)\n"
  "  --auto-memory     fit the model into --cache-gb (RAM if it fits, else disk)\n"
  "  --auto-fit        plan ctx/layers/streaming for this device, then load (headless)\n"
  "  --cache-gb N      RAM budget in that mode (0 = half of RAM)\n"
  "  --weights-ram P   % of weights kept in RAM; the rest streams from disk (0-100, default 100)\n"
  "  --ple PATH        external n-gram/PLE shard for split GGUFs (the -00002 part)\n"
  "  --mmproj PATH     vision projector GGUF (default: mmproj-*.gguf next to the model)\n"
        "  --no-native-q4k dequantize Q4_K to Q8_0 (default keeps 4-bit weights, 40% faster decode)\n"
        "  --prefill-chunk N  tokens per batched prefill pass (default 512)\n"
        "  --prefill-kv-span N  KV span where a full chunk still fits one submission (default 2048; longer prefills shrink the chunk)\n"
        "  --pp N          number of prompt tokens for --bench-prefill (default 512)\n"
        "  --port N        port for --serve (default 8080)\n"
        "  --host ADDR     bind address for --serve (default 127.0.0.1)\n"
        "  --models-dir D  folder the UI model picker scans (default models)\n"
        "  --workspace D   sandboxed file root for the UI/tools (default <config>/workspace)\n"
        "  --no-think      disable Qwen3 thinking prefill\n"
        "  --validation    enable Vulkan validation layers\n");
}

// ---- numbered model selection (--model N, --list-models, ui.bat) ----
// The order is list_models() = models/*.gguf sorted by file name, 1-based.
void print_models(FILE* f) {
    auto ms = list_models(fs::path("models").string());
    if (ms.empty()) { fprintf(f, "Ziadne .gguf subory v models/\n"); return; }
    for (size_t i = 0; i < ms.size(); i++) {
        const ModelInfo& m = ms[i];
        fprintf(f, " %2zu  %-40s %6.1f GB  %-10s %s\n", i + 1, m.name.c_str(), m.gb,
                m.quant.c_str(), m.supported ? "" : "[NENACITA SA TENTO FORMAT]");
    }
}

bool resolve_model_index(const std::string& arg, std::string& out) {
    int n = atoi(arg.c_str());
    auto ms = list_models(fs::path("models").string());
    if (n < 1 || n > (int)ms.size()) {
        fprintf(stderr, "Model #%d neexistuje (dostupne 1..%zu):\n", n, ms.size());
        print_models(stderr);
        return false;
    }
    const ModelInfo& m = ms[n - 1];
    if (!m.supported)
        fprintf(stderr, "[model] POZOR: %s - %s\n", m.name.c_str(), m.reason.c_str());
    out = m.path;
    fprintf(stderr, "[model] #%d = %s (%.1f GB, %s)\n", n, m.path.c_str(), m.gb,
            m.quant.c_str());
    return true;
}

std::string fmt_bytes(uint64_t b) {
    char buf[64];
    if (b >= (1ull << 30)) snprintf(buf, sizeof(buf), "%.2f GiB", (double)b / (1ull << 30));
    else if (b >= (1ull << 20)) snprintf(buf, sizeof(buf), "%.2f MiB", (double)b / (1ull << 20));
    else if (b >= 1024) snprintf(buf, sizeof(buf), "%.2f KiB", (double)b / 1024.0);
    else snprintf(buf, sizeof(buf), "%llu B", (unsigned long long)b);
    return buf;
}

static float bitsToF(uint32_t v) { float f; memcpy(&f, &v, 4); return f; }
void print_top_logits(const Engine& e, const Tokenizer& tok, int k) {
    const float* lg = e.logits();
    int n = e.n_vocab();
    double mx = -1e30;
    for (int i = 0; i < n; i++) mx = std::max(mx, (double)lg[i]);
    double sum = 0;
    for (int i = 0; i < n; i++) sum += exp((double)lg[i] - mx);
    double lse = mx + log(sum);
    std::vector<int> idx((size_t)n);
    for (int i = 0; i < n; i++) idx[(size_t)i] = i;
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                      [&](int a, int b) { return lg[a] > lg[b]; });
    printf("top%d:", k);
    for (int i = 0; i < k; i++) {
        int id = idx[(size_t)i];
        std::string s2 = tok.token_str(id);
        std::string vis;
        for (unsigned char c : s2) {
            if (c >= 32 && c < 127) vis.push_back((char)c);
            else {
                char b[8];
                snprintf(b, sizeof(b), "\\x%02x", c);
                vis += b;
            }
        }
        printf(" %d=%.4f'%s'", id, lg[id] - lse, vis.c_str());
    }
    printf("\n");
}


int cmd_testprefill(Engine& engine, const std::string& text,
                    const std::function<void()>& finish) {
            std::vector<int32_t> ids = engine.tok.encode(text);
            if (ids.size() < 2) {
                fprintf(stderr, "test-prefill: need at least 2 tokens (got %zu)\n", ids.size());
                finish();
                return 1;
            }
            const size_t n = ids.size();
            const int32_t probe = ids[0];
            const int nv = engine.n_vocab();
            std::vector<float> a(nv), b(nv), a2(nv), b2(nv);

            // A: token-by-token (decode path, the reference)
            double ta = now_ms();
            engine.reset();
            for (size_t i = 0; i + 1 < n; i++) engine.ingest(ids[i], false);
            engine.ingest(ids[n - 1], true);
            ta = now_ms() - ta;
            if (getenv("AULTRAI_STATE_DUMP")) engine.dump_state("state_a.bin");
            memcpy(a.data(), engine.logits(), (size_t)nv * 4);
            engine.ingest(probe, true);
            memcpy(a2.data(), engine.logits(), (size_t)nv * 4);

            // B: batched prefill
            double tb = now_ms();
            engine.reset();
            engine.prefill(ids, true);
            tb = now_ms() - tb;
            if (getenv("AULTRAI_STATE_DUMP")) engine.dump_state("state_b.bin");
            memcpy(b.data(), engine.logits(), (size_t)nv * 4);
            engine.ingest(probe, true);
            memcpy(b2.data(), engine.logits(), (size_t)nv * 4);

            auto report = [&](const char* label, const std::vector<float>& x, const std::vector<float>& y) {
                double mx = 0, sum = 0;
                int argx = 0, argy = 0;
                for (int i = 0; i < nv; i++) {
                    double d = fabs((double)x[(size_t)i] - (double)y[(size_t)i]);
                    mx = std::max(mx, d);
                    sum += d;
                    if (x[(size_t)i] > x[(size_t)argx]) argx = i;
                    if (y[(size_t)i] > y[(size_t)argy]) argy = i;
                }
                double mxv = 0;
                for (int i = 0; i < nv; i++) mxv = std::max(mxv, fabs((double)x[(size_t)i]));
                printf("%-22s max|d|=%.3e  mean|d|=%.3e  rel=%.2e  top1 %d/%d %s\n", label, mx, sum / nv,
                       mx / std::max(mxv, 1e-9), argx, argy, argx == argy ? "OK" : "MISMATCH");
            };
            printf("prompt: %zu tokens (probe %d)\n", n, probe);
            printf("prefill: %.2f ms (%.1f t/s) | token-by-token: %.2f ms (%.1f t/s) | speedup %.2fx\n",
                   tb, n * 1000.0 / tb, ta, n * 1000.0 / ta, ta / tb);
            report("logits (last prompt tok)", a, b);
            report("logits (after probe tok)", a2, b2);
            if (getenv("AULTRAI_STATE_DUMP")) {
                auto readf = [](const char* p, std::vector<float>& v) {
                    FILE* f = fopen(p, "rb");
                    if (!f) return;
                    fseek(f, 0, SEEK_END);
                    long sz = ftell(f);
                    fseek(f, 0, SEEK_SET);
                    v.resize((size_t)(sz / 4));
                    if (!v.empty()) (void)!fread(v.data(), 4, v.size(), f);
                    fclose(f);
                };
                std::vector<float> sa, sb;
                readf("state_a.bin", sa);
                readf("state_b.bin", sb);
                if (!sa.empty() && sa.size() == sb.size()) {
                    const size_t tail = 64;                        // route table (u32)
                    const size_t E = (size_t)engine.cfg.n_embd;
                    const size_t trsz = (size_t)(engine.cfg.n_layers + 1) * E;
                    const size_t body = sa.size() - tail;           // state+conv(+x+trace)
                    double mx = 0, sum = 0;
                    size_t at = 0;
                    for (size_t i = 0; i < body; i++) {
                        double d = fabs((double)sa[i] - (double)sb[i]);
                        sum += d;
                        if (d > mx) { mx = d; at = i; }
                    }
                    const uint32_t per = engine.ssm_state_per_layer();
                    const int nssm = engine.ssm_layer_count();
                    const size_t conv_at = (size_t)per * (size_t)nssm;
                    printf("state: %zu floats, max|d|=%.3e at %zu (layer %d kind %s) mean|d|=%.3e\n",
                           body, mx, at, per ? (int)(at / per) : 0, at >= conv_at ? "conv" : "ssm",
                           sum / (double)body);
                    if (body > E) {
                        double xm = 0;
                        for (size_t i = body - E; i < body; i++)
                            xm = std::max(xm, (double)fabs((double)sa[i] - (double)sb[i]));
                        printf("  x row0 max|d|=%.3e\n", xm);
                    }
                    // router logits of the last token: n_expert floats before the route table
                    if (sa.size() > tail + 544 + (size_t)engine.cfg.n_expert) {
                        const size_t rn = (size_t)engine.cfg.n_expert;
                        const size_t ro = sa.size() - tail - 544 - rn;
                        double rm = 0;
                        int bi = 0;
                        for (size_t i = 0; i < rn; i++) {
                            double d = fabs((double)sa[ro + i] - (double)sb[ro + i]);
                            if (d > rm) { rm = d; bi = (int)i; }
                        }
                        printf("  router logits max|d|=%.3e (expert %d: A %+.3f B %+.3f)\n", rm, bi,
                               sa[ro + bi], sb[ro + bi]);
                    }
                    // quantized activation row 0 + scales: aq 2048 B (512 u32), asc 128 B (32 u32)
                    if (sa.size() > tail + 544) {
                        const uint32_t* qa = (const uint32_t*)(sa.data() + sa.size() - tail - 544);
                        const uint32_t* qb = (const uint32_t*)(sb.data() + sb.size() - tail - 544);
                        int diff = 0, first = -1;
                        for (int i = 0; i < 512; i++)
                            if (qa[i] != qb[i]) { diff++; if (first < 0) first = i; }
                        const uint32_t* sa2 = qa + 512;
                        const uint32_t* sb2 = qb + 512;
                        int sdiff = 0, sfirst = -1;
                        for (int i = 0; i < 32; i++)
                            if (sa2[i] != sb2[i]) { sdiff++; if (sfirst < 0) sfirst = i; }
                        printf("  aq row0: %d/512 u32 differ%s\n", diff,
                               first >= 0 ? (", first at " + std::to_string(first)).c_str() : "");
                        printf("  asc row0: %d/32 differ%s\n", sdiff,
                               sfirst >= 0 ? (", first at " + std::to_string(sfirst)).c_str() : "");
                    }
                    // route table: dyn[0..63] appended last (u32)
                    if (sa.size() >= tail) {
                        const uint32_t* da = (const uint32_t*)(sa.data() + sa.size() - tail);
                        const uint32_t* db = (const uint32_t*)(sb.data() + sb.size() - tail);
                        printf("  route A:");
                        for (int j = 0; j < 8; j++)
                            printf(" %u/%.2f", da[16 + 2 * j], bitsToF(da[16 + 2 * j + 1]));
                        printf("\n  route B:");
                        for (int j = 0; j < 8; j++)
                            printf(" %u/%.2f", db[16 + 2 * j], bitsToF(db[16 + 2 * j + 1]));
                        printf("\n");
                    }
                    // per-layer trace (present with AULTRAI_X_TRACE, before the route table)
                    if (body > E + trsz) {
                        const size_t tr = body - E - trsz;
                        for (int L = 0; L <= engine.cfg.n_layers; L++) {
                            double lm = 0;
                            for (size_t i = 0; i < E; i++)
                                lm = std::max(lm, (double)fabs((double)sa[tr + (size_t)L * E + i] -
                                                               (double)sb[tr + (size_t)L * E + i]));
                            if (lm > 1e-3) printf("  x layer %2d max|d|=%.3e\n", L, lm);
                        }
                    }
                    // per-layer maxima so a single bad layer is obvious
                    for (int L = 0; L < nssm && per; L++) {
                        double lm = 0;
                        for (size_t i = (size_t)L * per; i < (size_t)(L + 1) * per && i < sa.size(); i++)
                            lm = std::max(lm, (double)fabs((double)sa[i] - (double)sb[i]));
                        if (lm > 1e-4) printf("  ssm  layer %2d max|d|=%.3e\n", L, lm);
                    }
                    if (at >= conv_at) {
                        const size_t cper = (sa.size() - conv_at) / (size_t)nssm;
                        for (int L = 0; L < nssm; L++) {
                            double lm = 0;
                            for (size_t i = conv_at + (size_t)L * cper;
                                 i < conv_at + (size_t)(L + 1) * cper && i < sa.size(); i++)
                                lm = std::max(lm, (double)fabs((double)sa[i] - (double)sb[i]));
                            if (lm > 1e-4) printf("  conv layer %2d max|d|=%.3e\n", L, lm);
                        }
                    }
                } else {
                    printf("state: dumps missing (%zu vs %zu)\n", sa.size(), sb.size());
                }
            }
            finish();
    return 0;
}

int cmd_mtptest(Engine& engine, const std::string& text, int n_predict, bool no_think,
                const std::function<void()>& finish) {
            // Measure the MTP drafter the way a verifier sees it: draft the next token,
            // then compare with the trunk's own greedy pick. Also report the *rank* of
            // the trunk's token inside the draft's logits - that separates "the nextn
            // block is numerically wrong" (rank in the thousands) from "the argmax just
            // missed by a hair" (rank 2-5).
            std::vector<ChatMsg> msgs{{"user", text}};
            auto ids = engine.tok.encode(engine.tok.chat_prompt(msgs, true, !no_think));
            engine.reset();
            engine.prefill(ids, true);
            int32_t tok = (int32_t)engine.dyn_ptr()[8];
            int hits = 0, total = 0;
            double rank_sum = 0;
            int in_top8 = 0;
            const int nv = engine.n_vocab();
            // AU_MTP_TEST_CHAIN=1: teacher-force the second draft too (draft from the
            // real prefix, then check it against trunk(trunk(tok))) - separates a weak
            // chained drafter from a broken verify row.
            const bool chain = getenv("AU_MTP_TEST_CHAIN") != nullptr;
            int hits2 = 0, total2 = 0;
            for (int i = 0; i < n_predict; i++) {
                int32_t draft[2] = {0, 0};
                engine.mtp_draft(tok, chain ? 2 : 1, draft);
                // snapshot the draft's logits before ingest() overwrites the scratch
                std::vector<float> dlog(nv);
                if (!chain) memcpy(dlog.data(), engine.mtp_draft_logits(), (size_t)nv * 4);
                uint32_t tpos = engine.position();
                engine.ingest(tok, true); // also feeds the accepted token to the MTP block
                int32_t real = (int32_t)engine.dyn_ptr()[8];
                (void)tpos;
                float rv = chain ? 0.0f : dlog[real];
                int rank = 1;
                if (!chain) {
                    for (int v = 0; v < nv; v++)
                        if (v != real && dlog[v] > rv) rank++;
                }
                total++;
                if (draft[0] == real) hits++;
                if (rank <= 8) in_top8++;
                rank_sum += rank;
                if (i < 24 || getenv("AU_MTP_TEST_ALL"))
                    printf("step %2d: draft %6d %-14s | trunk %6d %-14s | rank %5d %s\n", i, draft[0],
                           engine.tok.token_str(draft[0]).c_str(), real,
                           engine.tok.token_str(real).c_str(), rank, draft[0] == real ? "HIT" : "miss");
                if (chain) {
                    engine.ingest(real, true);
                    int32_t real2 = (int32_t)engine.dyn_ptr()[8];
                    if (draft[0] == real) {
                        total2++;
                        if (draft[1] == real2) hits2++;
                    }
                    tok = real2;
                } else {
                    tok = real;
                }
            }
            printf("mtp acceptance: %d/%d = %.1f%% | mean rank %.1f | in top-8: %.1f%%\n", hits, total,
                   100.0 * hits / std::max(1, total), rank_sum / std::max(1, total),
                   100.0 * in_top8 / std::max(1, total));
            if (chain)
                printf("mtp chain d1|d0: %d/%d = %.1f%%\n", hits2, total2,
                       100.0 * hits2 / std::max(1, total2));
            finish();
    return 0;
}

int cmd_prefill_logits(Engine& engine, const std::string& text,
                       const std::string& logits_bin, const std::function<void()>& finish) {
            // Batched-prefill top-k, for differential tests of prefill kernels
            // (decode --logits is a different path and diverges for qwen35moe).
            std::vector<int32_t> ids = engine.tok.encode(text);
            engine.reset();
            engine.prefill(ids, true);
            printf("prefill-logits: %zu tokens\n", ids.size());
            print_top_logits(engine, engine.tok, 10);
            if (!logits_bin.empty()) {
                FILE* lf = fopen(logits_bin.c_str(), "wb");
                if (lf) {
                    fwrite(engine.logits(), 4, (size_t)engine.n_vocab(), lf);
                    fclose(lf);
                }
            }
            finish();
    return 0;
}

int cmd_logits(Engine& engine, const std::string& text, int n_predict, bool no_think,
               const std::string& logits_bin, bool chat, const std::function<void()>& finish) {
            std::vector<int32_t> ids;
            if (chat) {
                std::vector<ChatMsg> msgs{{"user", text}};
                ids = engine.tok.encode(engine.tok.chat_prompt(msgs, true, !no_think));
            } else {
                ids = engine.tok.encode(text);
            }
            engine.reset();
            for (int i = 0; i + 1 < (int)ids.size(); i++) engine.ingest(ids[(size_t)i]);
            for (int i = 0; i < n_predict; i++) {
                engine.ingest(ids.empty() ? 0 : ids.back());
                printf("step %d pos %d: ", i, i);
                print_top_logits(engine, engine.tok, 10);
                if (!logits_bin.empty() && i == n_predict - 1) {
                    FILE* lf = fopen(logits_bin.c_str(), "wb");
                    if (lf) {
                        fwrite(engine.logits(), 4, (size_t)engine.n_vocab(), lf);
                        fclose(lf);
                        fprintf(stderr, "[logits] wrote %s (%d floats)\n", logits_bin.c_str(),
                                engine.n_vocab());
                    }
                }
            }
            if (const char* tp = getenv("AULTRAI_TRACE_OUT")) engine.dump_x(tp);
            finish();
    return 0;
}

// Teacher-forced step logits for the full-model parity gate. `prompt_n` is the
// number of leading ids that form the prompt; the first dump is the logits
// after the last prompt token (step 0), then one dump per id after it.
int cmd_logits_ids(Engine& engine, const std::vector<int32_t>& ids, int prompt_n,
                   const std::string& out_dir, const std::function<void()>& finish) {
    if (ids.empty() || prompt_n <= 0 || prompt_n > (int)ids.size()) {
        fprintf(stderr, "logits-ids: need ids and 0 < prompt_n <= count\n");
        finish();
        return 2;
    }
    engine.reset();
    int step = 0;
    for (int i = 0; i < (int)ids.size(); i++) {
        const bool need = (i + 1 >= prompt_n);
        engine.ingest(ids[(size_t)i], need);
        if (!need) continue;
        printf("step %d pos %d:", step, i + 1);
        print_top_logits(engine, engine.tok, 10);
        if (!out_dir.empty()) {
            char name[64];
            snprintf(name, sizeof(name), "step_%02d.f32", step);
            std::string path = (fs::path(out_dir) / name).string();
            FILE* f = fopen(path.c_str(), "wb");
            if (!f) {
                fprintf(stderr, "logits-ids: cannot write %s\n", path.c_str());
                finish();
                return 2;
            }
            fwrite(engine.logits(), 4, (size_t)engine.n_vocab(), f);
            fclose(f);
        }
        step++;
    }
    fprintf(stderr, "[logits-ids] %d steps -> %s\n", step,
            out_dir.empty() ? "(stdout only)" : out_dir.c_str());
    finish();
    return 0;
}

} // namespace cli
} // namespace aul
