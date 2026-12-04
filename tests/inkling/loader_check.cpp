// INK-002 loader/manifest check: no Vulkan, no weights.
// Verifies that the Inkling tensor manifest covers every GGUF tensor 1:1, that
// the gate+up split is well formed, and prints the wf_ float budget.
#include "common.h"
#include "gguf.h"
#include "tokenizer.h"
#include "vk/vk_ctx.h"
#include "model/internal.h"
#include <algorithm>
#include <cstring>
#include <functional>
#include <unordered_map>
#include <vector>
#include <memory>
#include <set>
#include <string>
#include <cstdio>

#define private public
#include "model.h"
#include "model/config.cpp"
#include "model/inkling_layout.h"
#undef private

using namespace aul;

int main(int argc, char** argv) {
    if (argc < 2) { printf("usage: loader_check <model.gguf>\n"); return 1; }
    aul::Engine e;
    try {
        e.gguf.open(argv[1]);
        e.tok.load(e.gguf);
        e.load_config();
    } catch (const std::exception& ex) {
        printf("FAIL: %s\n", ex.what());
        return 2;
    }
    if (!e.caps_.inkling) { printf("FAIL: not an inkling2_loop model\n"); return 2; }

    int failures = 0;
    const auto expected =
        aul::inkling_expected_tensors(e.gguf, e.cfg, e.arch_, e.cfg.n_layers);
    std::set<std::string> want(expected.begin(), expected.end());
    std::set<std::string> have;
    for (const auto& t : e.gguf.tensors) have.insert(t.name);
    for (const auto& n : want)
        if (!have.count(n)) { printf("FAIL: missing tensor %s\n", n.c_str()); failures++; }
    for (const auto& n : have)
        if (!want.count(n)) { printf("FAIL: unmapped tensor %s\n", n.c_str()); failures++; }

    uint64_t wf = 0;
    for (int i = 0; i < e.cfg.n_layers; i++) wf += aul::inkling_layer_wf(e.gguf, e.cfg, i).total;
    const uint64_t globals = aul::inkling_global_wf(e.gguf, e.cfg);
    // AULTRAI_X_TRACE budget: one row per layer visit (48 + 1 for Inkling), not
    // one per physical layer. Keep in sync with alloc_buffers().
    const uint32_t trace_rows = e.cfg.ink.n_layer_visits;
    const uint64_t trace_floats = (uint64_t)(trace_rows + 1u) * (uint64_t)e.cfg.n_embd;
    if (trace_rows < (uint32_t)e.cfg.n_layers) {
        printf("FAIL: trace rows %u < layers %d\n", trace_rows, e.cfg.n_layers);
        failures++;
    }
    if (e.cfg.n_layers == 24 && trace_rows != 48) {
        printf("FAIL: expected 48 visit rows for the 24-layer loop, got %u\n", trace_rows);
        failures++;
    }

    // INK-004: 48 KV/conv slots, weights shared. Slot table: 0..23 physical,
    // 24..35 pass 1, 36..47 pass 2; phys(slot) = loop_start + (slot-24) % core.
    const int slots = e.cfg.ink.n_cache_slots;
    const int core = e.cfg.ink.loop_end - e.cfg.ink.loop_start;
    const uint64_t slot_bytes = (uint64_t)e.cfg.n_kv_heads * (uint64_t)e.cfg.ctx *
                                (uint64_t)e.cfg.head_dim * 2; // f16 K or V per slot
    const uint64_t kv_total = 2ull * (uint64_t)slots * slot_bytes;
    const uint64_t conv_bytes = (uint64_t)slots * 3ull *
                                (uint64_t)e.cfg.ink.n_sconv_channels * 4ull;
    if (slots != 48) { printf("FAIL: n_cache_slots=%d, expected 48\n", slots); failures++; }
    for (int s = 0; s < slots; s++) {
        const int phys = s < e.cfg.n_layers
                             ? s
                             : e.cfg.ink.loop_start + (s - e.cfg.n_layers) % core;
        if (phys < 0 || phys >= e.cfg.n_layers ||
            (s >= e.cfg.n_layers && (phys < e.cfg.ink.loop_start || phys >= e.cfg.ink.loop_end))) {
            printf("FAIL: slot %d maps to physical layer %d\n", s, phys);
            failures++;
        }
        if (s >= 24 && s < 48 && phys != 6 + (s - 24) % 12) {
            printf("FAIL: reference slot mapping %d -> %d (expected %d)\n", s, phys,
                   6 + (s - 24) % 12);
            failures++;
        }
    }
    printf("slots: %d (KV %.1f MiB, %.1f MiB/slot) | conv %llu B (%.2f MB) | "
           "n_sconv_channels=%d\n",
           slots, (double)kv_total / 1048576.0, (double)slot_bytes / 1048576.0,
           (unsigned long long)conv_bytes, (double)conv_bytes / 1e6,
           e.cfg.ink.n_sconv_channels);

    int split_layers = 0;
    for (int i = 0; i < e.cfg.n_layers; i++) {
        const std::string n = "blk." + std::to_string(i) + ".ffn_gate_up_exps.weight";
        const GGUFTensor* t = e.gguf.find(n);
        if (!t) { printf("FAIL: %s missing\n", n.c_str()); failures++; continue; }
        split_layers++;
        if (t->ne.size() != 3 || (t->ne[1] % 2) || t->ne[2] != (uint64_t)e.cfg.n_expert) {
            printf("FAIL: %s bad shape [%llu,%llu,%llu]\n", n.c_str(),
                   (unsigned long long)t->ne[0], (unsigned long long)t->ne[1],
                   (unsigned long long)t->ne[2]);
            failures++;
        }
    }

    printf("manifest: %zu expected, %zu in GGUF, %zu params | gate_up split: %d layers\n",
           want.size(), have.size(), e.gguf.tensors.size(), split_layers);
    printf("wf floats: %llu layers + %llu globals = %llu (%.1f MB)\n",
           (unsigned long long)wf, (unsigned long long)globals,
           (unsigned long long)(wf + globals), (double)(wf + globals) * 4.0 / 1048576.0);
    printf("trace rows: %u (+1) x %d = %llu floats (%.2f MB)\n", trace_rows, e.cfg.n_embd,
           (unsigned long long)trace_floats, (double)trace_floats * 4.0 / 1048576.0);
    printf("inkling: layers=%d heads=%d/%d kv_slots=%d experts=%d top=%d loop=%d..%d x%d\n",
           e.cfg.n_layers, e.cfg.n_heads, e.cfg.n_kv_heads, e.cfg.ink.n_cache_slots,
           e.cfg.n_expert, e.cfg.n_expert_used, e.cfg.ink.loop_start, e.cfg.ink.loop_end,
           e.cfg.ink.loop_count);
    if (want.size() != have.size()) failures++;
    printf("%s\n", failures ? "FAIL" : "PASS");
    return failures ? 3 : 0;
}
