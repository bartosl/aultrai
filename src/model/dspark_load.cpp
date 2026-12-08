// DSpark draft loader: read-only validation of the on-disk draft GGUF.
//
// No engine state, no Vulkan, no weight allocation. The full draft is described
// in DSPARK-IMPL-PLAN.md §0; every constant below is checked, not assumed.
#include "model/dspark.h"

#include "gguf.h"
#include "platform.h"

#include <cstdarg>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <sstream>

namespace aul {
namespace dspark {
namespace {

// The draft this slice supports (MCP5-P4.1). A different DSpark export is a
// different item; refusing it here is better than loading a half-valid draft.
constexpr int kLayers = 5;
constexpr int kHidden = 2048;
constexpr int kHeads = 32;
constexpr int kKvHeads = 2;
constexpr int kHeadDim = 128;
constexpr int kFfn = 8192;
constexpr int kVocab = 130560;
constexpr int kBlockSize = 7;
constexpr int kMaskId = 5;

void set_err(std::string& err, const char* fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    err = buf;
}

bool expect_int(const GGUF& g, const std::string& key, int want, int& out, std::string& err) {
    if (!g.has(key)) {
        set_err(err, "missing metadata '%s'", key.c_str());
        return false;
    }
    out = (int)g.get<int64_t>(key, want);
    if (out != want) {
        set_err(err, "metadata %s is %d (expected %d)", key.c_str(), out, want);
        return false;
    }
    return true;
}

// Looks up one tensor and checks its exact GGUF dimensions. `dims` is ne order.
bool take(const GGUF& g, const std::string& name, std::initializer_list<uint64_t> dims,
          DraftTensor& out, std::string& err) {
    const GGUFTensor* t = g.find(name);
    if (!t) {
        set_err(err, "missing tensor '%s'", name.c_str());
        return false;
    }
    if (t->ne.size() != dims.size()) {
        set_err(err, "tensor '%s' has rank %zu (expected %zu)", name.c_str(), t->ne.size(),
                dims.size());
        return false;
    }
    size_t i = 0;
    for (uint64_t d : dims) {
        if (t->ne[i] != d) {
            set_err(err, "tensor '%s' dim %zu is %llu (expected %llu)", name.c_str(), i,
                    (unsigned long long)t->ne[i], (unsigned long long)d);
            return false;
        }
        i++;
    }
    out.name = name;
    out.type = t->type;
    out.ne = t->ne;
    out.nbytes = t->nbytes;
    return true;
}

bool load_block(const GGUF& g, int i, DraftLayer& blk, std::string& err) {
    const std::string p = "blk." + std::to_string(i) + ".";
    return take(g, p + "attn_norm.weight", {kHidden}, blk.attn_norm, err) &&
           take(g, p + "ffn_norm.weight", {kHidden}, blk.ffn_norm, err) &&
           take(g, p + "attn_q_norm.weight", {kHeadDim}, blk.attn_q_norm, err) &&
           take(g, p + "attn_k_norm.weight", {kHeadDim}, blk.attn_k_norm, err) &&
           take(g, p + "attn_q.weight", {kHidden, (uint64_t)kHeads * kHeadDim}, blk.attn_q, err) &&
           take(g, p + "attn_k.weight", {kHidden, (uint64_t)kKvHeads * kHeadDim}, blk.attn_k, err) &&
           take(g, p + "attn_v.weight", {kHidden, (uint64_t)kKvHeads * kHeadDim}, blk.attn_v, err) &&
           take(g, p + "attn_output.weight", {(uint64_t)kHeads * kHeadDim, kHidden},
                blk.attn_output, err) &&
           take(g, p + "ffn_gate.weight", {kHidden, kFfn}, blk.ffn_gate, err) &&
           take(g, p + "ffn_up.weight", {kHidden, kFfn}, blk.ffn_up, err) &&
           take(g, p + "ffn_down.weight", {kFfn, kHidden}, blk.ffn_down, err);
}

// Cheap header preflight: a user-supplied path must never reach GGUF::open's
// fail() path for a non-GGUF or truncated file, so --draft-info stays clean.
// Uses the platform layer so UTF-8 paths work like they do in the reader.
bool preflight(const std::string& path, std::string& err) {
    plat::MappedFile m;
    std::string perr;
    if (!plat::map_file(path, 0, 8, 0, false, false, m, perr)) {
        set_err(err, "cannot read '%s': %s", path.c_str(), perr.c_str());
        return false;
    }
    struct Guard {
        plat::MappedFile* m;
        ~Guard() { plat::unmap_file(*m); }
    } guard{&m};

    const unsigned char* hdr = m.data;
    if (std::memcmp(hdr, "GGUF", 4) != 0) {
        set_err(err, "not a GGUF file: '%s'", path.c_str());
        return false;
    }
    const uint32_t version = (uint32_t)hdr[4] | ((uint32_t)hdr[5] << 8) |
                             ((uint32_t)hdr[6] << 16) | ((uint32_t)hdr[7] << 24);
    if (version < 2 || version > 3) {
        set_err(err, "unsupported GGUF version %u in '%s'", version, path.c_str());
        return false;
    }
    return true;
}

// Embedding/lm_head are deliberately absent: the draft reuses the target's.
bool reject_shared_head(const GGUF& g, std::string& err) {
    for (const char* name : {"token_embd.weight", "output.weight", "lm_head.weight"}) {
        if (g.find(name)) {
            set_err(err, "draft must not carry '%s' (the target's embedding/head is shared)",
                    name);
            return false;
        }
    }
    for (const GGUFTensor& t : g.tensors) {
        if (t.name.rfind("token_embd.", 0) == 0 || t.name.rfind("lm_head.", 0) == 0) {
            set_err(err, "draft must not carry '%s' (the target's embedding/head is shared)",
                    t.name.c_str());
            return false;
        }
    }
    return true;
}

std::string human_bytes(uint64_t b) {
    char buf[64];
    if (b >= (1ull << 30))
        snprintf(buf, sizeof buf, "%.2f GiB", (double)b / (1024.0 * 1024.0 * 1024.0));
    else
        snprintf(buf, sizeof buf, "%.1f MiB", (double)b / (1024.0 * 1024.0));
    return buf;
}

} // namespace

bool load_draft(const std::string& path, DraftInfo& out, std::string& err) {
    out = DraftInfo{};
    out.path = path;
    err.clear();

    if (!preflight(path, err)) return false;

    GGUF g;
    try {
        g.open(path, true);
    } catch (const std::exception& e) {
        set_err(err, "cannot read '%s': %s", path.c_str(), e.what());
        return false;
    }

    out.arch = g.get<std::string>("general.architecture", "");
    if (out.arch != "dflash") {
        set_err(err, "not a DSpark draft: general.architecture is '%s' (expected 'dflash')",
                out.arch.c_str());
        return false;
    }
    out.name = g.get<std::string>("general.name", "");

    if (!expect_int(g, "dflash.block_count", kLayers, out.layers, err) ||
        !expect_int(g, "dflash.embedding_length", kHidden, out.hidden, err) ||
        !expect_int(g, "dflash.attention.head_count", kHeads, out.heads, err) ||
        !expect_int(g, "dflash.attention.head_count_kv", kKvHeads, out.kv_heads, err) ||
        !expect_int(g, "dflash.attention.key_length", kHeadDim, out.head_dim, err) ||
        !expect_int(g, "dflash.feed_forward_length", kFfn, out.ffn, err) ||
        !expect_int(g, "dflash.block_size", kBlockSize, out.block_size, err))
        return false;

    // Vocab and tokenizer pre-tokenizer define the shared-token assumption.
    const GGUFValue* toks = g.find_kv("tokenizer.ggml.tokens");
    if (!toks || toks->type != GGUF_ARRAY) {
        set_err(err, "missing tokenizer.ggml.tokens array");
        return false;
    }
    out.vocab = (int)toks->as_a().size();
    if (out.vocab != kVocab) {
        set_err(err, "draft vocab is %d (expected %d, the MiniCPM5 target vocab)", out.vocab,
                kVocab);
        return false;
    }
    out.tokenizer_pre = g.get<std::string>("tokenizer.ggml.pre", "");
    if (out.tokenizer_pre != "minicpm5") {
        set_err(err, "tokenizer.ggml.pre is '%s' (expected 'minicpm5')",
                out.tokenizer_pre.c_str());
        return false;
    }

    if (!g.has("tokenizer.ggml.mask_token_id")) {
        set_err(err, "missing metadata 'tokenizer.ggml.mask_token_id'");
        return false;
    }
    out.mask_token_id = (int)g.get<int64_t>("tokenizer.ggml.mask_token_id", -1);
    if (out.mask_token_id != kMaskId) {
        set_err(err, "mask token id is %d (expected %d)", out.mask_token_id, kMaskId);
        return false;
    }

    const GGUFValue* tl = g.find_kv("dflash.target_layers");
    if (!tl || tl->type != GGUF_ARRAY) {
        set_err(err, "missing or invalid metadata 'dflash.target_layers'");
        return false;
    }
    if ((int)tl->as_a().size() != out.layers) {
        set_err(err, "dflash.target_layers has %zu entries (expected %d)", tl->as_a().size(),
                out.layers);
        return false;
    }
    for (const GGUFValue& v : tl->as_a()) {
        const int layer = (int)v.as_i();
        if (layer < 0 || layer >= 64) {
            set_err(err, "dflash.target_layers contains invalid layer %d", layer);
            return false;
        }
        out.target_layers.push_back(layer);
    }

    out.sample_from_anchor = g.get<int64_t>("dflash.sample_from_anchor", 0) != 0;
    out.has_confidence_head = g.get<int64_t>("dflash.has_confidence_head", 0) != 0;

    if (!take(g, "fc.weight", {(uint64_t)kLayers * kHidden, kHidden}, out.fc, err) ||
        !take(g, "enc.output_norm.weight", {kHidden}, out.enc_output_norm, err) ||
        !take(g, "output_norm.weight", {kHidden}, out.output_norm, err) ||
        !take(g, "markov_w1.weight", {256, kVocab}, out.markov_w1, err) ||
        !take(g, "markov_w2.weight", {256, kVocab}, out.markov_w2, err))
        return false;

    if (out.has_confidence_head) {
        if (!take(g, "conf_proj.weight", {(uint64_t)kHidden + 256, 1}, out.conf_proj_weight,
                  err) ||
            !take(g, "conf_proj.bias", {1}, out.conf_proj_bias, err))
            return false;
    }

    out.blk.resize((size_t)out.layers);
    for (int i = 0; i < out.layers; i++)
        if (!load_block(g, i, out.blk[(size_t)i], err)) return false;

    if (!reject_shared_head(g, err)) return false;

    out.tensor_count = g.tensors.size();
    out.total_bytes = 0;
    for (const GGUFTensor& t : g.tensors) out.total_bytes += t.nbytes;
    return true;
}

std::string summary(const DraftInfo& d) {
    std::ostringstream o;
    o << "draft        : " << d.path << " (" << human_bytes(d.total_bytes) << ")\n";
    o << "arch         : " << d.arch;
    if (!d.name.empty()) o << " (" << d.name << ")";
    o << "\n";
    o << "layers       : " << d.layers << " (hidden " << d.hidden << ", heads " << d.heads << "/"
      << d.kv_heads << ", head_dim " << d.head_dim << ", ffn " << d.ffn << ")\n";
    o << "block size   : " << d.block_size << ", mask id " << d.mask_token_id << "\n";
    o << "target layers: ";
    for (size_t i = 0; i < d.target_layers.size(); i++)
        o << (i ? ", " : "") << d.target_layers[i];
    o << "\n";
    o << "flags        : sample_from_anchor " << (d.sample_from_anchor ? 1 : 0)
      << ", confidence_head " << (d.has_confidence_head ? 1 : 0) << "\n";
    o << "vocab        : " << d.vocab << " (tokenizer pre " << d.tokenizer_pre << ")\n";
    o << "tensors      : " << d.tensor_count << " (" << human_bytes(d.total_bytes) << ")\n";
    return o.str();
}

} // namespace dspark
} // namespace aul
