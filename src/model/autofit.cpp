// PORT-4: header-only fit input. Reads metadata + tensor sizes, never weights.
#include "model/autofit.h"
#include "model.h"
#include "model/internal.h"
#include "gguf.h"
#include "platform.h"
#include "vk/vk_ctx.h"

#include <algorithm>
#include <cstdlib>
#include <exception>
#include <string>

namespace aul {

// Queried in vk_ctx.cpp; declared in weights.cpp too, kept local here.
bool host_import_available(const VkCtx&);

namespace {

int gi(const GGUF& g, const std::string& key, int def) {
    return (int)g.get<int64_t>(key, def);
}

// Largest value of a scalar-or-array metadata key (head_count_kv is an array
// for hybrid/MoE files and the engine uses the maximum).
int gi_max(const GGUF& g, const std::string& key, int def) {
    int out = gi(g, key, def);
    if (const GGUFValue* v = g.find_kv(key); v && v->type == GGUF_ARRAY)
        for (const auto& e : v->as_a()) out = std::max(out, (int)e.as_i());
    return out;
}

uint64_t token_count(const GGUF& g, const std::string& arch) {
    if (const GGUFValue* v = g.find_kv("tokenizer.ggml.tokens");
        v && v->type == GGUF_ARRAY && !v->as_a().empty())
        return (uint64_t)v->as_a().size();
    const int64_t n = g.get<int64_t>(arch + ".vocab_size", 0);
    return n > 0 ? (uint64_t)n : 128000;
}

// Estimate the packed Q8/native blob the repacker would build. Same per-block
// rules as weights.cpp: native row formats stay native, everything else is
// expanded to Q8_0 + scales. token_embd stays in the GGUF when the LM head is
// untied (the engine reads one row per token instead of pinning it).
uint64_t estimate_weights(const GGUF& g) {
    const GGUFTensor* temb = g.find("token_embd.weight");
    const bool emb_raw =
        g.find("output.weight") && temb && !temb->ne.empty() &&
        gguf_type_block_elems(temb->type) && gguf_type_block_bytes(temb->type) &&
        (temb->ne[0] % gguf_type_block_elems(temb->type)) == 0;
    uint64_t total = 0;
    for (const auto& t : g.tensors) {
        if (emb_raw && t.name == "token_embd.weight") continue;
        if (t.ne.empty() || t.ne[0] == 0) continue;
        const uint64_t cols = t.ne[0];
        uint64_t rows = 1;
        for (size_t i = 1; i < t.ne.size(); i++) rows *= std::max<uint64_t>(1, t.ne[i]);
        const uint32_t native = native_row_bytes(t.type);
        if (native && (cols % 256) == 0) {
            total += rows * (cols / 256) * native;
            if (t.type == 14) total += rows * (cols / 256) * 2; // Q6_K scales
        } else {
            total += rows * cols;                    // Q8_0 data
            total += rows * (cols / 32) * 2;         // Q8_0 scales
        }
    }
    return total + (64ull << 20); // 1 % + 64 MiB slack, like weights.cpp
}

// Activation arena: alloc_buffers() always uses kPrefillMax rows, so this is a
// fixed-size estimate independent of the request's prefill chunk.
uint64_t estimate_act(int n_embd, int n_ff, int n_expert_used, int n_ff_exp,
                      int n_vocab, bool has_mtp) {
    const uint64_t M = (uint64_t)Engine::kPrefillMax;
    uint64_t elems = M * ((uint64_t)n_embd * 12 + (uint64_t)std::max(n_ff, 1) * 4);
    if (n_expert_used > 0 && n_ff_exp > 0)
        elems += M * (uint64_t)n_expert_used * (uint64_t)n_ff_exp * 3;
    elems += (uint64_t)std::max(n_vocab, 1) + 1024;
    if (has_mtp) elems += (uint64_t)std::max(n_vocab, 1) * 5 + M * (uint64_t)n_embd;
    return elems * 4;
}

uint64_t estimate_scratch(int n_embd, int n_layers, int ssm_state, int ssm_dt_rank) {
    // aq/asum/af16 per prefill row + the wf scales; the SSM state is per layer.
    uint64_t bytes = (uint64_t)Engine::kPrefillMax * (uint64_t)n_embd * 8;
    if (ssm_state > 0 && ssm_dt_rank > 0)
        bytes += (uint64_t)n_layers * (uint64_t)ssm_dt_rank * (uint64_t)ssm_state *
                 (uint64_t)ssm_state * 4;
    return std::max<uint64_t>(bytes, 64ull << 20);
}

std::string join(const std::vector<std::string>& v, const char* sep) {
    std::string o;
    for (size_t i = 0; i < v.size(); i++) {
        if (i) o += sep;
        o += v[i];
    }
    return o;
}

} // namespace

AutoFitResult autofit_plan(const std::string& model_path, const AutoFitDevice& dev,
                           int ctx_requested, int prefill_chunk) {
    (void)prefill_chunk; // the engine's arena is fixed at kPrefillMax
    AutoFitResult r;
    try {
        GGUF g;
        g.open(model_path, true, false);
        const std::string arch = g.get<std::string>("general.architecture", "");
        const std::string pre = g.get<std::string>("tokenizer.ggml.pre", "");
        if (arch.empty() || !engine_supports_arch(arch, pre)) {
            r.error = "unsupported architecture '" + arch + "'";
            return r;
        }
        const int n_layers_all = gi(g, arch + ".block_count", 0);
        const int nextn = gi(g, arch + ".nextn_predict_layers", 0);
        const int n_layers = n_layers_all - nextn;
        int n_embd = gi(g, arch + ".embedding_length", 0);
        int n_ff = gi(g, arch + ".feed_forward_length", 0);
        const int n_heads = gi_max(g, arch + ".attention.head_count", 0);
        int n_kv_heads = gi_max(g, arch + ".attention.head_count_kv", 0);
        int head_dim = gi(g, arch + ".attention.key_length", 0);
        if (!head_dim && n_heads > 0) {
            for (int i = 0; i < n_layers_all && !head_dim; i++) {
                const GGUFTensor* t =
                    g.find("blk." + std::to_string(i) + ".attn_q.weight");
                if (t && t->ne.size() > 1 && n_heads)
                    head_dim = (int)(t->ne[1] / (uint64_t)n_heads);
            }
        }
        if (n_layers <= 0 || n_embd <= 0 || n_kv_heads <= 0 || head_dim <= 0) {
            r.error = "model header is missing block_count/embedding_length/attention fields";
            g.release_data();
            return r;
        }
        if (n_ff <= 0) n_ff = 1;
        const int n_expert_used = gi(g, arch + ".expert_used_count", 0);
        const int n_ff_exp = gi(g, arch + ".expert_feed_forward_length", 0);
        const int n_vocab = (int)token_count(g, arch);
        const int ssm_state = gi(g, arch + ".ssm.state_size", 0);
        const int ssm_dt = gi(g, arch + ".ssm.time_step_rank", 0);
        const bool has_mtp = nextn > 0;

        FitInput& in = r.input;
        in.weights_bytes = estimate_weights(g);
        in.kv_bytes_per_token = (uint64_t)(n_layers + (has_mtp ? 1 : 0)) *
                                (uint64_t)n_kv_heads * (uint64_t)head_dim * 2 * 2;
        in.act_bytes = estimate_act(n_embd, n_ff, n_expert_used, n_ff_exp, n_vocab, has_mtp);
        in.scratch_bytes = estimate_scratch(n_embd, n_layers, ssm_state, ssm_dt);
        in.ctx_requested = ctx_requested > 0 ? ctx_requested : 16384;
        in.min_ctx = 512;
        in.layers_total = n_layers;
        in.device_budget = dev.heap_bytes;
        in.host_budget = plat::total_ram_bytes();
        in.max_alloc = dev.max_alloc;
        in.uma = dev.uma;
        in.host_import = dev.host_import;
        g.release_data(); // header data is no longer needed; keep the estimates
    } catch (const std::exception& ex) {
        r.error = ex.what();
        return r;
    }
    r.plan = plan_fit(r.input);
    return r;
}

AutoFitDevice autofit_device_from_vk(const VkCtx& vk) {
    AutoFitDevice d;
    for (uint32_t i = 0; i < vk.memprops.memoryHeapCount; i++) {
        const VkMemoryHeap& h = vk.memprops.memoryHeaps[i];
        if (h.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
            d.heap_bytes = std::max(d.heap_bytes, (uint64_t)h.size);
    }
    if (!d.heap_bytes) d.heap_bytes = plat::total_ram_bytes(); // UMA fallback
    d.max_alloc = (uint64_t)vk.max_alloc;
    d.uma = vk.uma;
    d.host_import = host_import_available(vk);
    // PORT-3's simulated device cap is the budget for planning too: reading the
    // env each call keeps a 4 GB plan even after the cap disabled itself.
    if (const char* e = getenv("AULTRAI_MAX_DEVICE_MB")) {
        const long long mb = atoll(e);
        if (mb > 0) {
            const uint64_t cap = (uint64_t)mb << 20;
            d.heap_bytes = std::min(d.heap_bytes, cap);
        }
    }
    return d;
}

std::string autofit_log_line(const FitPlan& p, const FitInput& in) {
    const std::string layers = p.layers ? std::to_string(p.layers) : "all";
    char head[512];
    snprintf(head, sizeof(head),
             "[autofit] %s: ctx %d, layers %s, weights_ram %d%% | weights %.1f GB, "
             "KV %.1f MB/tok, act %.0f MB, scratch %.0f MB, device %.1f GB, host %.1f GB",
             placement_name(p.placement), p.ctx, layers.c_str(), p.weights_ram_pct,
             (double)in.weights_bytes / 1e9, (double)in.kv_bytes_per_token / 1048576.0,
             (double)in.act_bytes / 1048576.0, (double)in.scratch_bytes / 1048576.0,
             (double)in.device_budget / 1e9, (double)in.host_budget / 1e9);
    std::string s = head;
    if (!p.changes.empty()) s += " | changes: " + join(p.changes, "; ");
    if (!p.warnings.empty()) s += " | warnings: " + join(p.warnings, "; ");
    if (!p.reason.empty()) s += " | reason: " + p.reason;
    return s;
}

} // namespace aul
