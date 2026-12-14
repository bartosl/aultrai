// Generated module split from server.cpp (2026-10-31 refactor); edit as a normal module.
#include "server/models.h"
#include <map>
#include "server/json.h"
#include "server/web.h"
#include "server/tools.h"
#include "model.h"
#include <algorithm>
#include <cstdio>
#include <filesystem>

namespace aul {
namespace fs = std::filesystem;

ModelInfo inspect_model(const std::string& path) {
    ModelInfo mi;
    mi.path = path;
    mi.name = fs::path(path).filename().string();
    std::error_code ec;
    auto sz = fs::file_size(path, ec);
    if (!ec) mi.gb = (double)sz / (1024.0 * 1024.0 * 1024.0);

    GGUF g;
    try {
        g.open(path, true, true, true);
    } catch (const std::exception& ex) {
        mi.reason = ex.what();
        return mi;
    }
    // The n-gram/PLE table is a standalone GGUF (one per_layer_token_embd.weight
    // tensor, usually no token_embd). It is not a model: pass it with --ple.
    if (g.get<int64_t>("split.count", 1) > 1 && g.get<int64_t>("split.no", 0) > 0) {
        mi.shard = true;
        mi.reason = "split GGUF shard (load part 00001)";
        return mi;
    }
    mi.gb = (double)g.file_size / (1024.0 * 1024.0 * 1024.0);
    const bool has_tok = g.find("token_embd.weight") != nullptr;
    if (!has_tok && g.find("per_layer_token_embd.weight") != nullptr) {
        mi.shard = true;
        mi.reason = "n-gram/PLE shard: pass it with --ple";
        return mi;
    }
    // Split models ship the n-gram table as the second file. They are loadable
    // only together with --ple, so mark them supported with that hint instead of
    // failing the scan (the old path logged FATAL and showed "unsupported").
    if (g.missing_ple_shard) {
        mi.needs_ple = true;
        mi.reason = "split GGUF: also pass the n-gram/PLE shard with --ple";
    }
    mi.arch = g.get<std::string>("general.architecture", "?");

    // Dominant quant = the weight type that owns most *bytes*, not most tensors:
    // mixed GGUFs (GSQ/RCO recipes, separate lm_head quant) carry many tiny
    // BF16/F32 side tensors, and counting them showed the 27B file as "BF16".
    std::map<uint32_t, double> hist;
    double hist_total = 0;
    for (auto& t : g.tensors) {
        if (!ends_with(t.name, ".weight") || t.ne.size() < 2 || t.n_elements < 4096) continue;
        size_t be = gguf_type_block_elems(t.type), bb = gguf_type_block_bytes(t.type);
        if (!be) continue;
        double bytes = (double)t.n_elements * (double)bb / (double)be;
        // F32/BF16 are norms and router gates: tiny, and not the model's quant
        if (t.type == 0 || t.type == 30) continue;
        hist[t.type] += bytes;
        hist_total += bytes;
    }
    if (hist.empty()) { // pure F16/BF16 checkpoint
        for (auto& t : g.tensors)
            if (ends_with(t.name, ".weight") && t.ne.size() >= 2 && t.n_elements >= 4096)
                hist[t.type] += (double)t.n_elements;
    }
    std::vector<std::pair<double, uint32_t>> by_size;
    for (auto& h : hist) by_size.push_back({h.second, h.first});
    std::sort(by_size.begin(), by_size.end(), [](auto& a, auto& b) { return a.first > b.first; });
    if (!by_size.empty()) {
        mi.quant = gguf_type_name(by_size[0].second);
        mi.mixed = hist_total > 0 && by_size[0].first < 0.5 * hist_total;
        for (size_t i = 0; i < by_size.size() && i < 3; i++) {
            char part[64];
            snprintf(part, sizeof(part), "%s%s %.0f%%", i ? " | " : "", gguf_type_name(by_size[i].second),
                     hist_total > 0 ? 100.0 * by_size[i].first / hist_total : 0.0);
            mi.mix += part;
        }
    }

    // archs the engine can load: ask the engine, so the picker can never drift.
    // Pre-aware form: `llama` counts only with a known dense tokenizer pre
    // (minicpm5 -> minicpm5_dense, llama-bpe -> llama_dense); a plain llama
    // GGUF stays unsupported, exactly as the loader treats it.
    const std::string pre = g.get<std::string>("tokenizer.ggml.pre", "");
    if (!engine_supports_arch(mi.arch, pre)) {
        mi.reason = "arch '" + mi.arch + "' not supported (engine runs " + engine_arch_list() + ")";
        return mi;
    }
    // Sliding-window llama files (e.g. Mistral) pass the pre gate but the
    // loader refuses them (no SWA path); say so here too, not just at load.
    if (mi.arch == "llama" && g.get<int64_t>("llama.attention.sliding_window", 0) > 0) {
        mi.reason = "llama.attention.sliding_window > 0 (sliding-window attention) not supported";
        return mi;
    }
    int hd = (int)g.get<int64_t>(mi.arch + ".attention.key_length", 0);
    if (!hd) {
        // Some files omit key_length (DeepSeek-R1-Distill-Llama, qwen2):
        // derive it from the first block's attn_q rows (rows = heads * head_dim),
        // like load_config/--info do.
        const int64_t nh = g.get<int64_t>(mi.arch + ".attention.head_count", 0);
        if (const GGUFTensor* t = g.find("blk.0.attn_q.weight");
            t && nh > 0 && t->ne.size() > 1)
            hd = (int)(t->ne[1] / (uint64_t)nh);
    }
    if (hd != 64 && hd != 128 && hd != 256 && hd != 512) {
        mi.reason = "head_dim " + std::to_string(hd) + " (engine needs 128 or 256)";
        return mi;
    }
    static const char* need[] = {"attn_q.weight", "attn_q_a.weight", "attn_output_b.weight",     "attn_k.weight",    "attn_v.weight",
                                 "attn_qkv.weight",   "attn_gate.weight", "attn_output.weight",
                                 "ssm_out.weight",    "ffn_gate.weight",  "ffn_up.weight",
                                 "ffn_down.weight",   "ffn_gate_up_exps.weight",
                                 "output.weight"};
    // types the loader can dequantize to Q8_0 at load time
    // the loader can handle every type it knows the block layout of (native keep or
    // dequantise to Q8_0), so mirror that instead of a hand-written list
    auto type_ok = [](uint32_t ty) { return gguf_type_block_bytes(ty) != 0; };
    for (auto& t : g.tensors) {
        bool is_w = (t.name == "token_embd.weight");
        for (auto* n : need)
            if (ends_with(t.name, n)) is_w = true;
        if (is_w && !type_ok(t.type)) {
            mi.reason = std::string("weights are ") + gguf_type_name(t.type) +
                        " (supported: Q8_0, Q4_K, Q5_K, Q6_K, Q4_0, F16, BF16, F32)";
            return mi;
        }
    }
    // A standalone MTP/draft block (blk.40.* only) matches the tensor-name
    // patterns above but cannot serve as a full model.
    bool has_layer0 = false;
    for (auto& t : g.tensors)
        if (t.name.rfind("blk.0.", 0) == 0) { has_layer0 = true; break; }
    if (!has_layer0) {
        mi.reason = "no decoder layer 0 (single-block / MTP-only file?)";
        return mi;
    }
    mi.supported = true;
    return mi;
}

std::vector<ModelInfo> list_models(const std::string& dir) {
    std::vector<ModelInfo> out;
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return out;
    for (auto& de : fs::directory_iterator(dir, ec)) {
        if (!de.is_regular_file()) continue;
        std::string p = de.path().string();
        if (!ends_with(de.path().filename().string(), ".gguf")) continue;
        ModelInfo mi = inspect_model(p);
        if (mi.shard) continue; // n-gram/PLE tables are not models
        out.push_back(mi);
    }
    std::sort(out.begin(), out.end(), [](const ModelInfo& a, const ModelInfo& b) { return a.name < b.name; });
    return out;
}

// --------------------------------------------------------------- the server
// Set by POST /api/stop; every generation loop polls it, so Stop really stops
// the GPU instead of only disconnecting the client.
} // namespace aul
