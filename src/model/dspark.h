// DSpark / DFlash draft model: read-only GGUF parser.
// Supports both MiniCPM5 DSpark (BF16 + markov head, block_size=7) and
// Muse Glimmer DFlash (Q4_0, no markov head, block_size=16, sliding_window=2048).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace aul {
    namespace dspark {

        struct DraftTensor {
            std::string name;
            uint32_t type = 0; // GGUF tensor type (30 = BF16, 2 = Q4_0, 0 = F32, 1 = F16)
            std::vector<uint64_t> ne;
            uint64_t nbytes = 0;
        };

        struct DraftLayer {
            DraftTensor attn_norm, ffn_norm;
            DraftTensor attn_q_norm, attn_k_norm;
            DraftTensor attn_q, attn_k, attn_v, attn_output;
            DraftTensor ffn_gate, ffn_up, ffn_down;
        };

        struct DraftInfo {
            std::string path;
            std::string arch;          // "dflash"
            std::string name;          // general.name
            std::string tokenizer_pre; // "minicpm5" or "llama4"

            int layers = 0;         // 5
            int hidden = 0;         // 2048 (MiniCPM5) or 6656 (Muse)
            int heads = 0;          // 32
            int kv_heads = 0;       // 2 (MiniCPM5) or 8 (Muse)
            int head_dim = 0;       // 128
            int ffn = 0;            // 8192 (MiniCPM5) or 19968 (Muse)
            int vocab = 0;          // 130560 (MiniCPM5) or 202048 (Muse)
            int block_size = 0;     // 7 (MiniCPM5) or 16 (Muse)
            int mask_token_id = -1; // 5 (MiniCPM5) or 201818 (Muse)
            int sliding_window = 0; // 0 (full) or 2048 (Muse)
            float rms_eps = 1e-6f;  // 1e-6 (MiniCPM5) or 1e-5 (Muse)

            std::vector<int> target_layers; // [2,8,14,20,26] or [2,14,26,38,50]
            bool sample_from_anchor = false;
            bool has_confidence_head = false;
            bool has_markov = false;
            bool is_q4_0 = false;

            // Global tensors (shared-vocab tensors are absent by design).
            DraftTensor fc;
            DraftTensor enc_output_norm;
            DraftTensor output_norm;
            DraftTensor markov_w1;
            DraftTensor markov_w2;
            DraftTensor conf_proj_weight;
            DraftTensor conf_proj_bias;

            std::vector<DraftLayer> blk;

            size_t tensor_count = 0;
            uint64_t total_bytes = 0;
        };

        bool load_draft(const std::string& path, DraftInfo& out, std::string& err);

        struct DiscoverTarget {
            std::string arch;
            int layers = 0, hidden = 0, heads = 0, kv_heads = 0, head_dim = 0, ffn = 0, vocab = 0;
        };

        std::string discover(const std::string& model_path, const DiscoverTarget& target);
        std::string summary(const DraftInfo& info);

    } // namespace dspark
} // namespace aul
