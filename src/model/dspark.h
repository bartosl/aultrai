// DSpark draft model (MiniCPM5 speculative draft): read-only GGUF parser.
//
// P4.1 only. This file describes the on-disk draft; it never allocates GPU or
// weight buffers and never touches the target model. Namespace is intentionally
// separate from aul::Engine so the whole draft stays behind one gate (L1/L2 of
// MCP5-P0).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace aul {
namespace dspark {

// One tensor reference from the draft GGUF. ne follows GGUF order (ne[0] is
// the fastest dim), exactly as aul::GGUFTensor exposes it.
struct DraftTensor {
    std::string name;
    uint32_t type = 0; // GGUF tensor type (30 = BF16 for this file)
    std::vector<uint64_t> ne;
    uint64_t nbytes = 0;
};

// The 11 tensors every draft block carries.
struct DraftLayer {
    DraftTensor attn_norm, ffn_norm;
    DraftTensor attn_q_norm, attn_k_norm;
    DraftTensor attn_q, attn_k, attn_v, attn_output;
    DraftTensor ffn_gate, ffn_up, ffn_down;
};

// Everything P4.2+ needs from the draft file, validated against the shape the
// DSpark plan expects. A successful load_draft() means every field below was
// checked, not merely defaulted.
struct DraftInfo {
    std::string path;
    std::string arch;          // "dflash"
    std::string name;          // general.name
    std::string tokenizer_pre; // "minicpm5"

    int layers = 0;        // 5
    int hidden = 0;        // 2048
    int heads = 0;         // 32
    int kv_heads = 0;      // 2
    int head_dim = 0;      // 128
    int ffn = 0;           // 8192
    int vocab = 0;         // 130560 (shared with the target)
    int block_size = 0;    // 7
    int mask_token_id = -1; // 5

    std::vector<int> target_layers; // [2,8,14,20,26] from metadata
    bool sample_from_anchor = false;
    bool has_confidence_head = false;

    // Global tensors (shared-vocab tensors are absent by design).
    DraftTensor fc; // [10240,2048]
    DraftTensor enc_output_norm; // [2048]
    DraftTensor output_norm;     // [2048]
    DraftTensor markov_w1;       // [256,130560]
    DraftTensor markov_w2;       // [256,130560]
    DraftTensor conf_proj_weight; // [2304,1]
    DraftTensor conf_proj_bias;   // [1]

    std::vector<DraftLayer> blk; // layers entries, blk.0..blk.N-1

    size_t tensor_count = 0;
    uint64_t total_bytes = 0; // sum of tensor nbytes (not file size)
};

// Opens `path` read-only, validates that it is a complete DSpark draft and
// fills `out`. Returns false with a human-readable `err` on any mismatch.
// This function never calls fail()/exit: it is safe to probe a user path.
bool load_draft(const std::string& path, DraftInfo& out, std::string& err);

// Target shapes a draft must match before auto-attachment. Filled from the
// load-time Cfg; `arch` is the target architecture (only minicpm5_moe today).
struct DiscoverTarget {
    std::string arch;
    int layers = 0, hidden = 0, heads = 0, kv_heads = 0, head_dim = 0, ffn = 0, vocab = 0;
};

// Looks next to `model_path` for a compatible draft in this order:
//   <model_stem>-draft.gguf, *dspark*draft*.gguf, *dspark*.gguf,
//   *.draft.gguf (all globs case-insensitive; the official
//   MiniCPM5-15B-A2.5B-DSpark.gguf matches the third).
// Returns the first path that passes load_draft() and matches `target`, or an
// empty string. Never fails the load. AULTRAI_NO_AUTO_DRAFT is checked by the
// caller so this stays a pure lookup.
std::string discover(const std::string& model_path, const DiscoverTarget& target);

// Compact one-screen summary used by `aultrai --draft-info PATH`.
std::string summary(const DraftInfo& info);

} // namespace dspark
} // namespace aul
