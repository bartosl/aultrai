// DSpark / DFlash draft weight load.
// - MiniCPM5 DSpark (BF16): widens projections to FP16 + markov W1/W2 in dspark_w_.
// - Muse Glimmer DFlash (Q4_0): keeps projections native Q4_0 SoA (16 B nibbles +
//   2 B f16 scales) in dspark_w_ (1.34 GiB, fits inside a single 2 GiB Vulkan buffer).
#include "model.h"
#include "model/internal.h"

#include "gguf.h"

#include <cstring>
#include <string>
#include <vector>

namespace aul {

static uint16_t bf16_to_f16_tab[65536];
static bool bf16_tab_ready = false;
static void prepare_bf16_table() {
    if (bf16_tab_ready) return;
    for (int i = 0; i < 65536; i++) {
        const uint32_t u = (uint32_t)i << 16;
        float f;
        memcpy(&f, &u, 4);
        bf16_to_f16_tab[i] = float_to_half(f);
    }
    bf16_tab_ready = true;
}

void Engine::dspark_load_weights() {
    if (!dspark_) return;
    const dspark::DraftInfo& info = dspark_->info();
    const dspark::Layout& l = dspark_l_;
    const int E = cfg.n_embd, HD = cfg.head_dim;
    const int kv_rows = info.kv_heads * info.head_dim, q_rows = info.heads * info.head_dim;
    if (!l.is_q4_0) prepare_bf16_table();

    GGUF g;
    g.open(info.path, true);
    uint8_t* wb = (uint8_t*)dspark_w_.ptr;
    float* wf = (float*)wf_.ptr;
    auto take = [&](const std::string& name) -> const GGUFTensor& {
        const GGUFTensor* t = g.find(name);
        if (!t) fail("draft tensor '%s' is missing", name.c_str());
        return *t;
    };
    auto read_val = [](const uint8_t* src, uint32_t type, size_t i) -> float {
        if (type == 0) {
            float f;
            memcpy(&f, src + 4 * i, 4);
            return f;
        }
        if (type == 1) {
            uint16_t h;
            memcpy(&h, src + 2 * i, 2);
            return half_to_float(h);
        }
        return half_to_float(
            bf16_to_f16_tab[(uint32_t)src[2 * i] | ((uint32_t)src[2 * i + 1] << 8)]);
    };
    auto to_f16 = [&](const std::string& name, uint32_t off, int rows, int cols, bool rev) {
        const GGUFTensor& t = take(name);
        const uint8_t* src = g.tensor_data(t);
        const uint32_t ty = t.type;
        uint16_t* dst = (uint16_t*)(wb + (size_t)off * 2);
        const size_t n = (size_t)rows * (size_t)cols;
        if (!rev) {
            if (ty == 30) {
                for (size_t i = 0; i < n; i++)
                    dst[i] = bf16_to_f16_tab[(uint32_t)src[2 * i] |
                                              ((uint32_t)src[2 * i + 1] << 8)];
            } else if (ty == 0) {
                const float* f = (const float*)src;
                for (size_t i = 0; i < n; i++) dst[i] = float_to_half(f[i]);
            } else {
                for (size_t i = 0; i < n; i++) dst[i] = float_to_half(read_val(src, ty, i));
            }
        } else {
            const int nb = cols / E;
            for (int r = 0; r < rows; r++)
                for (int c = 0; c < cols; c++) {
                    const int sc = (nb - 1 - c / E) * E + c % E;
                    dst[(size_t)r * cols + (size_t)c] =
                        float_to_half(read_val(src, ty, (size_t)r * cols + (size_t)sc));
                }
        }
    };
    // Native Q4_0 SoA split: each 18 B GGUF Q4_0 block -> 16 B nibbles at qoff*2,
    // 2 B f16 scale at soff*2. Preserves exact Q4_0 values with 16 B alignment.
    auto to_q4_0 = [&](const std::string& name, uint32_t qoff, uint32_t soff, int rows, int cols,
                       bool rev) {
        const GGUFTensor& t = take(name);
        if (t.type != 2u || (cols % 32) != 0)
            fail("draft tensor '%s': expected Q4_0 with cols%%32==0", name.c_str());
        const uint8_t* src = g.tensor_data(t);
        uint8_t* qdst = wb + (size_t)qoff * 2;
        uint16_t* sdst = (uint16_t*)(wb + (size_t)soff * 2);
        const size_t nblk = (size_t)(cols / 32);
        const size_t slice_blks = (size_t)(E / 32);
        const size_t nslices = (size_t)(cols / E);
        for (int r = 0; r < rows; r++) {
            const uint8_t* srow = src + (size_t)r * nblk * 18u;
            uint8_t* qrow = qdst + (size_t)r * nblk * 16u;
            uint16_t* drow = sdst + (size_t)r * nblk;
            for (size_t b = 0; b < nblk; b++) {
                const size_t sb = rev ? ((nslices - 1u - (b / slice_blks)) * slice_blks +
                                         (b % slice_blks))
                : b;
                const uint8_t* blk = srow + sb * 18u;
                memcpy(&drow[b], blk, 2);
                memcpy(qrow + b * 16u, blk + 2, 16);
            }
        }
    };
    auto to_f32 = [&](const std::string& name, uint32_t off, int n) {
        const GGUFTensor& t = take(name);
        const uint8_t* src = g.tensor_data(t);
        if (t.type == 0) {
            memcpy(wf + off, src, (size_t)n * 4);
        } else {
            prepare_bf16_table();
            for (int i = 0; i < n; i++) wf[off + i] = read_val(src, t.type, (size_t)i);
        }
    };
    auto to_q8 = [&](const std::string& name, uint32_t qoff, uint32_t soff, int rows, int cols) {
        const GGUFTensor& t = take(name);
        const uint8_t* src = g.tensor_data(t);
        const uint32_t ty = t.type;
        int8_t* qd = (int8_t*)(wb + (size_t)qoff * 2);
        uint16_t* sd = (uint16_t*)(wb + (size_t)soff * 2);
        std::vector<float> row((size_t)cols);
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++)
                row[(size_t)c] = read_val(src, ty, (size_t)r * cols + (size_t)c);
            quantize_row_q8(row.data(), cols, qd + (size_t)r * cols,
                            sd + (size_t)r * (cols / 32));
        }
    };

    if (l.is_q4_0) {
        to_q4_0("fc.weight", l.w_fc, l.ws_fc, E, info.layers * E, l.fc_rev);
    } else {
        to_f16("fc.weight", l.w_fc, E, info.layers * E, l.fc_rev);
    }
    to_f32("enc.output_norm.weight", l.enc_norm, E);
    to_f32("output_norm.weight", l.out_norm, E);
    for (int i = 0; i < info.layers; i++) {
        const std::string p = "blk." + std::to_string(i) + ".";
        if (l.is_q4_0) {
            to_q4_0(p + "attn_q.weight", l.w_q[i], l.ws_q[i], q_rows, E, false);
            to_q4_0(p + "attn_k.weight", l.w_k[i], l.ws_k[i], kv_rows, E, false);
            to_q4_0(p + "attn_v.weight", l.w_v[i], l.ws_v[i], kv_rows, E, false);
            to_q4_0(p + "attn_output.weight", l.w_o[i], l.ws_o[i], E, q_rows, false);
            to_q4_0(p + "ffn_gate.weight", l.w_gate[i], l.ws_gate[i], info.ffn, E, false);
            to_q4_0(p + "ffn_up.weight", l.w_up[i], l.ws_up[i], info.ffn, E, false);
            to_q4_0(p + "ffn_down.weight", l.w_down[i], l.ws_down[i], E, info.ffn, false);
        } else {
            to_f16(p + "attn_q.weight", l.w_q[i], q_rows, E, false);
            to_f16(p + "attn_k.weight", l.w_k[i], kv_rows, E, false);
            to_f16(p + "attn_v.weight", l.w_v[i], kv_rows, E, false);
            to_f16(p + "attn_output.weight", l.w_o[i], E, q_rows, false);
            to_f16(p + "ffn_gate.weight", l.w_gate[i], info.ffn, E, false);
            to_f16(p + "ffn_up.weight", l.w_up[i], info.ffn, E, false);
            to_f16(p + "ffn_down.weight", l.w_down[i], E, info.ffn, false);
        }
        to_f32(p + "attn_norm.weight", l.attn_norm[i], E);
        to_f32(p + "ffn_norm.weight", l.ffn_norm[i], E);
        to_f32(p + "attn_q_norm.weight", l.q_norm[i], HD);
        to_f32(p + "attn_k_norm.weight", l.k_norm[i], HD);
    }
    if (info.has_markov) {
        to_f16("markov_w1.weight", l.w_mw1, info.vocab, dspark::kMarkovRank, false);
        to_q8("markov_w2.weight", l.w_mw2q, l.w_mw2s, info.vocab, dspark::kMarkovRank);
    }
    vk.flush(dspark_w_);
    vk.flush(wf_);
    const int norm_floats = 2 * E + info.layers * (2 * E + 2 * HD);
    logi("[dspark] weights: %s %.1f MB + F32 norms %.1f KB (%d layers, fc slice order %s, markov=%d)",
         l.is_q4_0 ? "Q4_0" : "F16", (double)l.w_f16 * 2.0 / 1048576.0,
         (double)norm_floats * 4.0 / 1024.0, info.layers, l.fc_rev ? "reversed" : "metadata",
         (int)info.has_markov);
}

} // namespace aul
