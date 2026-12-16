// DSpark / DFlash draft graph layout.
#pragma once

#include "model/dspark.h"

#include <cstdint>
#include <cstdlib>

namespace aul {
    namespace dspark {

        constexpr uint32_t kDsparkWOff = 96u << 20;

        // Legacy MiniCPM5 default block size; Muse DFlash supports up to 16 rows (15 drafts).
        constexpr int kBlockRows = 7;
        constexpr int kMaxBlockRows = 16;
        constexpr int kMaxDraftRows = 15;
        constexpr int kMaxLayers = 8;

        constexpr int kDefaultCtxWindow = 8192;

        inline int ctx_window_for(int ctx, int hidden = 0) {
            int window = (hidden > 4096) ? 4096 : kDefaultCtxWindow;
            if (const char* cw = getenv("AULTRAI_DSPARK_CTX_WINDOW")) {
                const int v = atoi(cw);
                if (v > 0) window = v;
            }
            if (ctx > 0 && window > ctx) window = ctx;
            if (window < kMaxBlockRows + 1) window = kMaxBlockRows + 1;
            return window;
        }

        constexpr int kMarkovRank = 256;

        struct Layout {
            bool is_q4_0 = false;
            bool has_markov = false;
            bool rope_norm = false;
            int sliding_window = 0;
            float rms_eps = 1e-6f;

            bool ctx_norm = false;
            bool ctx_knorm = true;
            bool ctx_rope = true;
            bool causal = false;
            bool row_base1 = false; // false: row 0 predicts +1 (MiniCPM5); true: row 0 = anchor, rows 1..k predict +1..+k (DFlash)
            bool fc_rev = false;
            bool ctx_excl = true;
            bool row0_hctx = false;
            int pos_off = 0;
            bool markov = true;

            uint32_t wf_base = 0;
            uint32_t w_base = 0; // f16 units (byte offset / 2) into dspark_w_
            uint32_t act_base = 0;

            // F32 norm weights (wf_ float offsets).
            uint32_t enc_norm = 0, out_norm = 0;
            uint32_t attn_norm[kMaxLayers] = {}, ffn_norm[kMaxLayers] = {};
            uint32_t q_norm[kMaxLayers] = {}, k_norm[kMaxLayers] = {};

            // Projection weights in dspark_w_ (f16 units = byte offset / 2).
            // In FP16 mode (MiniCPM5): w_* are f16 matrices, ws_* unused.
            // In Q4_0 SoA mode (Muse): w_* are 16 B nibble blocks (byte_off/2 -> uvec4 off = w_* / 8),
            //                          ws_* are f16 block scales (1 per 32 vals, f16 off).
            uint32_t w_fc = 0, ws_fc = 0;
            uint32_t w_q[kMaxLayers] = {}, ws_q[kMaxLayers] = {};
            uint32_t w_k[kMaxLayers] = {}, ws_k[kMaxLayers] = {};
            uint32_t w_v[kMaxLayers] = {}, ws_v[kMaxLayers] = {};
            uint32_t w_o[kMaxLayers] = {}, ws_o[kMaxLayers] = {};
            uint32_t w_gate[kMaxLayers] = {}, ws_gate[kMaxLayers] = {};
            uint32_t w_up[kMaxLayers] = {}, ws_up[kMaxLayers] = {};
            uint32_t w_down[kMaxLayers] = {}, ws_down[kMaxLayers] = {};

            // Optional Markov head (MiniCPM5 only).
            uint32_t w_mw1 = 0;
            uint32_t w_mw2q = 0;
            uint32_t w_mw2s = 0;

            // Draft activations (act_ float offsets).
            uint32_t HCTX = 0;
            uint32_t HCTXN = 0;
            uint32_t CTXK = 0;
            uint32_t CTXV = 0;
            uint32_t ctx_layer = 0;
            int ctx_rows = 0;
            int ctx_window = 0;
            uint32_t BLKQKV = 0;
            uint32_t BLKK = 0;
            uint32_t BLKV = 0;
            uint32_t DX = 0, DXB = 0, DRES = 0, DATTN = 0, DGU = 0, DUP = 0;
        uint32_t DLOGITS = 0; // [kMaxBlockRows + 1][n_vocab] f32
        uint32_t DMBIAS = 0;  // [kBlockRows][n_vocab] f32 (markov only)
        uint32_t MARKX = 0;   // [kMarkovRank] f32 (markov only)
        uint64_t w_f16 = 0;   // total size of draft weights in f16 units (bytes / 2)
    };

    struct Plan {
        Layout l;
        uint64_t wf_floats = 0;
        uint64_t w_f16 = 0;
        uint64_t act_floats = 0;
        uint64_t ctx_cache_floats = 0;
    };

    Plan plan(const DraftInfo& info, int ctx, int E, int HD, uint32_t wf_base, uint32_t act_base,
              uint32_t w_base, bool rope_norm = false);

} // namespace dspark
} // namespace aul
