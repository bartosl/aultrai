// DSpark draft graph layout (MCP5-P4.3).
//
// Host-side only: computes where the draft's F16 weights (fc + the 5 blocks)
// live in the FP16 weight buffer, where the F32 norm weights live in wf_, and
// where the draft activations / context cache live in the act arena. The
// engine allocates; this file owns the arithmetic so dspark_graph.cpp and
// weights.cpp cannot drift.
#pragma once

#include "model/dspark.h"

#include <cstdint>
#include <cstdlib>

namespace aul {
namespace dspark {

// The draft weight buffer (dspark_w_) is bound in place of the target's 64 MiB
// FP16 scratch. Bytes [0, kDsparkWOff) stay available to the target's coopmat
// dequant path; the draft F16 weights start at kDsparkWOff. 64 MiB is the
// largest target write (cm_ok caps it at 64<<19 f16 elements), so 96 MiB is
// safe headroom.
constexpr uint32_t kDsparkWOff = 96u << 20;

// Reference block size (P4.3b): row 0 = the anchor token, rows 1..6 = the mask
// token; row r predicts anchor_pos + 1 + r. Positions are anchor_pos + 0..6.
constexpr int kBlockRows = 7;

// Default live-context window for the draft's HCTX/CTXK/CTXV cache. Sizing it
// to the full ctx costs 18.6 KB/token (1.2 GB at 64K, 2.4 GB at 128K) for a
// drafter whose proposals the target verifies anyway. AULTRAI_DSPARK_CTX_WINDOW
// overrides it; past the window the draft is skipped (plain decode).
constexpr int kDefaultCtxWindow = 8192;

// Pure window resolver so the bound can be unit-tested without a GPU.
inline int ctx_window_for(int ctx) {
    int window = kDefaultCtxWindow;
    if (const char* cw = getenv("AULTRAI_DSPARK_CTX_WINDOW")) {
        const int v = atoi(cw);
        if (v > 0) window = v;
    }
    if (ctx > 0 && window > ctx) window = ctx;
    if (window < kBlockRows + 1) window = kBlockRows + 1;
    return window;
}

// Markov head rank r=256 (P4.4): W1 is a token -> state table, W2 a state ->
// vocabulary bias. Both draft tensors have ne=[256, 130560].
constexpr int kMarkovRank = 256;

// Absolute offsets (already include the arena bases passed to plan()).
struct Layout {
    bool ctx_norm = false; // AULTRAI_DSPARK_CTX_NORM: attn_norm before ctx K/V
    bool ctx_knorm = true; // AULTRAI_DSPARK_CTX_KNORM=0: no k_norm on the cached ctx K
    bool ctx_rope = true;  // AULTRAI_DSPARK_CTX_ROPE=0: do not RoPE ctx K
    bool causal = false;   // AULTRAI_DSPARK_CAUSAL=1: causal inside the block
    bool row_base1 = false; // AULTRAI_DSPARK_ROW_BASE=1: diagnostic 8-row block, logits 1..7
    bool fc_rev = false;   // AULTRAI_DSPARK_FC_ORDER=rev: reverse fc slices
    bool ctx_excl = true;  // AULTRAI_DSPARK_CTX_EXCL=0: context includes the anchor position
    bool row0_hctx = false; // AULTRAI_DSPARK_ROW0_HCTX=1: row 0 input is H_ctx, not embed(anchor)
    int pos_off = 0;       // AULTRAI_DSPARK_POS=n: shift the block row positions by n
    bool markov = true;    // AULTRAI_DSPARK_MARKOV=0: raw argmax (P4.4 A/B)

    uint32_t wf_base = 0;
    uint32_t w_base = 0; // f16 units into dspark_w_
    uint32_t act_base = 0;

    // F32 norm weights (wf_ float offsets).
    uint32_t enc_norm = 0, out_norm = 0;
    uint32_t attn_norm[5] = {}, ffn_norm[5] = {}, q_norm[5] = {}, k_norm[5] = {};

    // F16 projection weights (dspark_w_ float16 offsets).
    uint32_t w_fc = 0;
    uint32_t w_q[5] = {}, w_k[5] = {}, w_v[5] = {}, w_o[5] = {};
    uint32_t w_gate[5] = {}, w_up[5] = {}, w_down[5] = {};
    // P4.4 markov head, also in dspark_w_ (f16 units = byte offset / 2):
    // W1 token->state table [vocab][256] F16 (host gather), W2 [vocab][256] Q8_0
    // split into the engine's SoA layout (int8 bytes + one f16 scale per 32).
    uint32_t w_mw1 = 0;   // [vocab][256] f16
    uint32_t w_mw2q = 0;  // [vocab][256] int8 = [vocab][128] f16 units
    uint32_t w_mw2s = 0;  // [vocab][8] f16

    // Draft activations (act_ float offsets).
    uint32_t HCTX = 0;   // [ctx_rows][E] f32 cached context features
    uint32_t HCTXN = 0;  // [ctx_rows][E] f32 ctx_norm scratch (only when ctx_norm)
    uint32_t CTXK = 0;   // 5 x [ctx_rows][kv_rows] projected context K
    uint32_t CTXV = 0;   // 5 x [ctx_rows][kv_rows] projected context V
    uint32_t ctx_layer = 0; // float stride between CTXK/CTXV layers
    // The draft context cache is sized by a bounded window, not the full ctx:
    // `ctx_window` is the largest live context the draft may attend to, and
    // `ctx_rows` = ctx_window(+min 512) + 64 is what HCTX/CTXK/CTXV own. Once a
    // request's context passes the window the draft is skipped (plain decode).
    int ctx_rows = 0;
    int ctx_window = 0;
    uint32_t BLKQKV = 0; // [64][q_rows + 2*kv_rows] packed block q/k/v
    uint32_t BLKK = 0;   // [64][kv_rows] RoPE'd block K
    uint32_t BLKV = 0;   // [64][kv_rows] block V
    uint32_t DX = 0, DXB = 0, DRES = 0, DATTN = 0, DGU = 0, DUP = 0;
    uint32_t DLOGITS = 0; // [kBlockRows(+1)][n_vocab] f32
    uint32_t DMBIAS = 0;  // [kBlockRows][n_vocab] f32 batched markov bias (O3.1)
    uint32_t MARKX = 0;   // [kMarkovRank] f32 markov input row (P4.4 sequential)
    uint64_t w_f16 = 0;   // F16 element count of the projection weights
};

struct Plan {
    Layout l;
    uint64_t wf_floats = 0; // norm floats appended to wf_
    uint64_t w_f16 = 0;     // F16 elements of draft weights
    uint64_t act_floats = 0; // floats appended to act_
    uint64_t ctx_cache_floats = 0; // HCTX(+HCTXN)+CTXK+CTXV floats (windowed)
};

// `ctx` is the resolved context capacity. Offsets in the returned layout are
// absolute: norm offsets include wf_base, weight offsets include w_base (f16
// units), activation offsets include act_base.
Plan plan(const DraftInfo& info, int ctx, int E, int HD, uint32_t wf_base, uint32_t act_base,
          uint32_t w_base);

} // namespace dspark
} // namespace aul
