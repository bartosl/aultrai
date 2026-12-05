#pragma once
#include "model.h"
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace aul {
namespace cli {
void usage();
// Numbered model picking: order = models/*.gguf sorted by name, 1-based.
void print_models(FILE* f);
bool resolve_model_index(const std::string& arg, std::string& out);
std::string fmt_bytes(uint64_t b);
void print_top_logits(const Engine& e, const Tokenizer& tok, int k);
int cmd_testprefill(Engine& engine, const std::string& text,
                    const std::function<void()>& finish);
int cmd_mtptest(Engine& engine, const std::string& text, int n_predict, bool no_think,
                const std::function<void()>& finish);
int cmd_prefill_logits(Engine& engine, const std::string& text,
                       const std::string& logits_bin, const std::function<void()>& finish);
int cmd_logits(Engine& engine, const std::string& text, int n_predict, bool no_think,
               const std::string& logits_bin, bool chat, const std::function<void()>& finish);
// Teacher-forced step logits: ingest `ids`, dump the full logits after each id
// from index prompt_n-1 onward to `<out_dir>/step_NN.f32` (test-only).
int cmd_logits_ids(Engine& engine, const std::vector<int32_t>& ids, int prompt_n,
                   const std::string& out_dir, const std::function<void()>& finish);
} // namespace cli
} // namespace aul
