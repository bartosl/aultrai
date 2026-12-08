// DSpark draft weight load (MCP5-P4.3): the vendored draft ships BF16. The
// engine has no BF16 GEMM, so the projection weights are widened to F16 (the
// existing coopmat GEMM) and the norm vectors to F32 (the existing RMSNorm).
// Both target buffers are draft-owned regions: dspark_w_ (F16 weights) and the
// tail of wf_ (F32 norms). Nothing here runs without --draft.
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
    prepare_bf16_table();

    GGUF g;
    g.open(info.path, true);
    uint8_t* wb = (uint8_t*)dspark_w_.ptr;
    float* wf = (float*)wf_.ptr;
    auto take = [&](const std::string& name) -> const GGUFTensor& {
        const GGUFTensor* t = g.find(name);
        if (!t) fail("draft tensor '%s' is missing", name.c_str());
        return *t;
    };
    // The vendored draft mixes BF16 (projections) with F32 (norms). Decode by
    // the GGUF tensor type instead of assuming one format.
    auto read_val = [](const uint8_t* src, uint32_t type, size_t i) -> float {
        if (type == 0) { // F32
            float f;
            memcpy(&f, src + 4 * i, 4);
            return f;
        }
        if (type == 1) { // F16
            uint16_t h;
            memcpy(&h, src + 2 * i, 2);
            return half_to_float(h);
        }
        // BF16 (30) and anything else the loader validated as 16-bit.
        return half_to_float(bf16_to_f16_tab[(uint32_t)src[2 * i] | ((uint32_t)src[2 * i + 1] << 8)]);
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
    auto to_f32 = [&](const std::string& name, uint32_t off, int n) {
        const GGUFTensor& t = take(name);
        const uint8_t* src = g.tensor_data(t);
        for (int i = 0; i < n; i++) wf[off + i] = read_val(src, t.type, (size_t)i);
    };
    // P4.4 markov: W2 goes to the engine's split Q8_0 layout (int8 bytes into
    // dspark_w_, one f16 scale per 32 into the matching scale region). The CPU
    // quantizer is the same math as quantize_q8_0.comp, so the GPU GEMV reads
    // the row exactly as it reads a repacked target weight.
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

    to_f16("fc.weight", l.w_fc, E, 5 * E, l.fc_rev);
    to_f32("enc.output_norm.weight", l.enc_norm, E);
    to_f32("output_norm.weight", l.out_norm, E);
    for (int i = 0; i < info.layers; i++) {
        const std::string p = "blk." + std::to_string(i) + ".";
        to_f16(p + "attn_q.weight", l.w_q[i], q_rows, E, false);
        to_f16(p + "attn_k.weight", l.w_k[i], kv_rows, E, false);
        to_f16(p + "attn_v.weight", l.w_v[i], kv_rows, E, false);
        to_f16(p + "attn_output.weight", l.w_o[i], E, q_rows, false);
        to_f16(p + "ffn_gate.weight", l.w_gate[i], info.ffn, E, false);
        to_f16(p + "ffn_up.weight", l.w_up[i], info.ffn, E, false);
        to_f16(p + "ffn_down.weight", l.w_down[i], E, info.ffn, false);
        to_f32(p + "attn_norm.weight", l.attn_norm[i], E);
        to_f32(p + "ffn_norm.weight", l.ffn_norm[i], E);
        to_f32(p + "attn_q_norm.weight", l.q_norm[i], HD);
        to_f32(p + "attn_k_norm.weight", l.k_norm[i], HD);
    }
    to_f16("markov_w1.weight", l.w_mw1, info.vocab, dspark::kMarkovRank, false);
    to_q8("markov_w2.weight", l.w_mw2q, l.w_mw2s, info.vocab, dspark::kMarkovRank);
    vk.flush(dspark_w_);
    vk.flush(wf_);
    if (getenv("AULTRAI_DSPARK_DBG")) {
        const uint16_t* q0 = (const uint16_t*)(wb + (size_t)l.w_q[0] * 2);
        const uint16_t* g0 = (const uint16_t*)(wb + (size_t)l.w_gate[0] * 2);
        const float* n0 = wf + l.attn_norm[0];
        logi("[dspark] dbg wq0 %.5f %.5f %.5f | wg0 %.5f %.5f | attn_norm0 %.5f %.5f",
             (double)half_to_float(q0[0]), (double)half_to_float(q0[1]),
             (double)half_to_float(q0[2]), (double)half_to_float(g0[0]),
             (double)half_to_float(g0[1]), n0[0], n0[1]);
    }
    const int norm_floats = 2 * E + info.layers * (2 * E + 2 * HD);
    logi("[dspark] weights: F16 %.1f MB + F32 norms %.1f KB (%d layers, fc slice order %s), "
         "markov W1+W2 %.1f MB",
         (double)l.w_f16 * 2.0 / 1048576.0, (double)norm_floats * 4.0 / 1024.0,
         info.layers, l.fc_rev ? "reversed" : "metadata",
         (double)(info.vocab * (dspark::kMarkovRank + dspark::kMarkovRank / 2 +
                                dspark::kMarkovRank / 32)) * 2.0 / 1048576.0);
}

} // namespace aul
