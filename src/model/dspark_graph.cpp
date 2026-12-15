// DSpark draft graph (MCP5-P4.3/P4.3b): layout plan, BF16 -> F16/F32 weight load,
// the captured block-row draft forward, the per-range context K/V cache
// (dspark_ctxkv.cpp, O3.3) and the agreement measurement harness.
//
// Reference semantics (P4.3b): block_size = 7 rows (anchor + 6 mask tokens) at
// positions anchor_pos + 0..6, row r predicts anchor_pos + 1 + r; context keys
// are the positions strictly before the anchor; k_norm covers [ctx K ; block K].
//
// Everything is reached only through Engine::dspark_ (the --draft gate). With
// no draft loaded this file allocates nothing and dispatches nothing.
#include "model.h"
#include "model/internal.h"
#include "model/dspark_graph.h"
#include "model/dspark_lookup.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace aul {
namespace dspark {
namespace {

bool env_flag(const char* name, bool def = false) {
    const char* v = getenv(name);
    if (!v || !*v) return def;
    return strcmp(v, "0") != 0;
}

} // namespace

Plan plan(const DraftInfo& info, int ctx, int E, int HD, uint32_t wf_base, uint32_t act_base,
          uint32_t w_base) {
    Plan p;
    Layout& l = p.l;
    l.wf_base = wf_base;
    l.w_base = w_base;
    l.act_base = act_base;
    l.ctx_norm = env_flag("AULTRAI_DSPARK_CTX_NORM");
    l.ctx_knorm = env_flag("AULTRAI_DSPARK_CTX_KNORM", true);
    const char* cr = getenv("AULTRAI_DSPARK_CTX_ROPE");
    l.ctx_rope = !(cr && !strcmp(cr, "0"));
    l.causal = env_flag("AULTRAI_DSPARK_CAUSAL");
    l.row_base1 = env_flag("AULTRAI_DSPARK_ROW_BASE");
    const char* fco = getenv("AULTRAI_DSPARK_FC_ORDER");
    l.fc_rev = fco && !strcmp(fco, "rev");
    l.ctx_excl = env_flag("AULTRAI_DSPARK_CTX_EXCL", true);
    l.row0_hctx = env_flag("AULTRAI_DSPARK_ROW0_HCTX");
    l.markov = env_flag("AULTRAI_DSPARK_MARKOV", true);
    if (const char* po = getenv("AULTRAI_DSPARK_POS")) l.pos_off = atoi(po);

    const int L = info.layers;
    const int kv_rows = info.kv_heads * info.head_dim;
    const int q_rows = info.heads * info.head_dim;
    const int qkv_rows = q_rows + 2 * kv_rows;
    const int F = info.ffn, V = info.vocab;
    // The draft context cache only needs the last W rows, not the full ctx: a
    // draft proposal is verified by the target anyway, and a window at least a
    // block wide is quality-neutral for an n-gram drafter. min(ctx, W) is the
    // live bound; when the request's context passes it the draft is skipped
    // and decode goes plain (dspark_draft_block / sampling.cpp enforce it).
    const int window = ctx_window_for(ctx);
    const int ctx_alloc = std::max(window, 512);

    uint64_t wf = 0;
    auto wf_take = [&](uint64_t n) {
        const uint32_t o = wf_base + (uint32_t)wf;
        wf += n;
        return o;
    };
    l.enc_norm = wf_take((uint64_t)E);
    l.out_norm = wf_take((uint64_t)E);
    for (int i = 0; i < L; i++) {
        l.attn_norm[i] = wf_take((uint64_t)E);
        l.ffn_norm[i] = wf_take((uint64_t)E);
        l.q_norm[i] = wf_take((uint64_t)HD);
        l.k_norm[i] = wf_take((uint64_t)HD);
    }
    p.wf_floats = wf;

    uint64_t w = 0;
    auto w_take = [&](uint64_t n, uint64_t align = 16) {
        const uint64_t o = (w + align - 1) & ~(align - 1);
        w = o + n;
        return w_base + (uint32_t)o;
    };
    l.w_fc = w_take((uint64_t)E * 5ull * (uint64_t)E); // rows E, cols 5E (10240)
    for (int i = 0; i < L; i++) {
        l.w_q[i] = w_take((uint64_t)q_rows * E);
        l.w_k[i] = w_take((uint64_t)kv_rows * E);
        l.w_v[i] = w_take((uint64_t)kv_rows * E);
        l.w_o[i] = w_take((uint64_t)E * q_rows);
        l.w_gate[i] = w_take((uint64_t)F * E);
        l.w_up[i] = w_take((uint64_t)F * E);
        l.w_down[i] = w_take((uint64_t)E * F);
    }
    // Markov head (P4.4). W2 is dispatched as a Q8_0 GEMV from these regions,
    // so both buffers are 256-byte aligned for the descriptor offset.
    const uint64_t R = (uint64_t)kMarkovRank;
    l.w_mw1 = w_take((uint64_t)V * R);
    l.w_mw2q = w_take((uint64_t)V * (R / 2), 128);
    l.w_mw2s = w_take((uint64_t)V * (R / 32), 128);
    p.w_f16 = w;
    l.w_f16 = w;

    uint64_t a = 0;
    auto a_take = [&](uint64_t n) {
        const uint32_t o = act_base + (uint32_t)a;
        a += n;
        return o;
    };
    const uint64_t rows_ctx = (uint64_t)ctx_alloc + 64;
    l.ctx_rows = (int)rows_ctx;
    l.ctx_window = window;
    l.HCTX = a_take(rows_ctx * (uint64_t)E);
    if (l.ctx_norm) l.HCTXN = a_take(rows_ctx * (uint64_t)E);
    l.ctx_layer = (uint32_t)(rows_ctx * (uint64_t)kv_rows);
    l.CTXK = a_take(5ull * rows_ctx * (uint64_t)kv_rows);
    l.CTXV = a_take(5ull * rows_ctx * (uint64_t)kv_rows);
    p.ctx_cache_floats = rows_ctx * (uint64_t)E + (l.ctx_norm ? rows_ctx * (uint64_t)E : 0) +
                         10ull * rows_ctx * (uint64_t)kv_rows;
    l.BLKQKV = a_take(64ull * (uint64_t)qkv_rows);
    l.BLKK = a_take(64ull * (uint64_t)kv_rows);
    l.BLKV = a_take(64ull * (uint64_t)kv_rows);
    l.DX = a_take(64ull * (uint64_t)E);
    l.DXB = a_take(64ull * (uint64_t)E);
    l.DRES = a_take(64ull * (uint64_t)E);
    l.DATTN = a_take(64ull * (uint64_t)q_rows);
    l.DGU = a_take(64ull * (uint64_t)F);
    l.DUP = a_take(64ull * (uint64_t)F);
    l.DLOGITS = a_take((uint64_t)(kBlockRows + 1) * V);
    l.DMBIAS = a_take((uint64_t)kBlockRows * V);
    l.MARKX = a_take((uint64_t)kMarkovRank);
    p.act_floats = a;
    return p;
}

} // namespace dspark

// ---------------------------------------------------------------------------
// Graph build: two captured command buffers.
// ---------------------------------------------------------------------------
void Engine::build_dspark_graph() {
    if (!dspark_ || !p_dspark_attn_ || !p_dspark_kv_ || !p_gemm_f16_cm_)
        fail("dspark: draft graph needs the coopmat F16 GEMM and both draft kernels");
    // The draft block is a chain of dependent dispatches. --nobarrier is a
    // timing-only debug mode for the target graph; honouring it here removes
    // the barriers between a projection and the attention that reads it and
    // can race into a device fault. Record this graph with barriers always.
    const bool saved_nobarrier = nobarrier_;
    nobarrier_ = false;
    const dspark::Layout& l = dspark_l_;
    const int E = cfg.n_embd, HD = cfg.head_dim;
    const int info_kv = dspark_->info().kv_heads, info_h = dspark_->info().heads;
    const int kv_rows = info_kv * HD, q_rows = info_h * HD, qkv_rows = q_rows + 2 * kv_rows;
    const int L = dspark_->info().layers, F = cfg.n_ff, V = cfg.n_vocab;
    // Reference row count (P4.3b): block_size rows (anchor + 6 mask rows). The
    // ROW_BASE escape hatch restores the old 8-row diagnostic layout.
    // The draft block only needs as many rows as we will verify; 7 rows cost
    // ~40% more than the k=4 default with zero benefit (slots 5..7 are thrown
    // away). Keep this env parsing in sync with build_dspark_verify().
    dspark_ndraft_ = std::min(4, dspark::kBlockRows);
    if (const char* ke = getenv("AULTRAI_DSPARK_K")) {
        const int kv = atoi(ke);
        dspark_ndraft_ = std::max(1, std::min(kv, dspark::kBlockRows));
    }
    const int nb = l.row_base1 ? 8 : dspark_ndraft_;
    if (head_fmt_ != 0 && head_fmt_ != 4 && head_fmt_ != 14) {
        if (dspark_auto_) {
            logi("[dspark] auto-attach skipped: target lm_head fmt=%u, draft needs Q8_0/Q6_K/IQ2_XXS-c66",
                 (unsigned)head_fmt_);
            dspark_.reset();
            return;
        }
        fail("dspark: the target lm_head must be Q8_0, Q6_K or fmt 14 (head_fmt_=%d)", head_fmt_);
    }
    float epsf = cfg.rms_eps;

    auto disp = [&](VkCommandBuffer cb, VkPipeline p, uint32_t gx, uint32_t gy, const PC& pc) {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0, nullptr);
        vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t)sizeof(PC), pc.u);
        vkCmdDispatch(cb, gx, gy, 1);
        if (!nobarrier_) vk.barrier(cb);
    };
    auto quant = [&](VkCommandBuffer cb, uint32_t src, uint32_t n) {
        PC q{};
        q.u[0] = src;
        q.u[3] = n;
        disp(cb, p_quant_, n / 64u, 1, q);
    };
    auto cvt = [&](VkCommandBuffer cb, uint32_t cols, uint32_t mrows) {
        PC c{};
        c.u[0] = 0;
        c.u[1] = cols;
        disp(cb, p_cvt_q8_f16_, (uint32_t)(((uint64_t)mrows * cols + 63) / 64), 1, c);
    };
    auto gemm16 = [&](VkCommandBuffer cb, uint32_t woff, uint32_t rows, uint32_t cols,
                      uint32_t out, uint32_t ostride, uint32_t mrows) {
        PC g{};
        g.u[0] = 0; // af16 offset
        g.u[1] = woff;
        g.u[2] = out;
        g.u[3] = cols;
        g.u[4] = rows;
        g.u[5] = ostride;
        disp(cb, p_gemm_f16_cm_, (mrows + 63u) / 64u, (rows + 63u) / 64u, g);
    };
    auto rms = [&](VkCommandBuffer cb, uint32_t in, uint32_t out, uint32_t w, uint32_t n,
                   uint32_t rows) {
        PC r{};
        r.u[0] = in;
        r.u[1] = out;
        r.u[2] = w;
        r.u[3] = n;
        r.u[4] = rows;
        memcpy(&r.u[5], &epsf, 4);
        disp(cb, p_rms_, rows, 1, r);
    };
    // One workgroup per (token row, head). `tokens` is the dispatch bound; the
    // kernel also stops at dyn[4], so the ctx arm can dispatch ctx_alloc while
    // only the live n_ctx rows are rewritten. `stride` is the row stride in
    // floats: qkv_rows for the packed block rows, kv_rows for the ctx cache.
    auto rms_heads = [&](VkCommandBuffer cb, uint32_t src, uint32_t head_off, uint32_t rows,
                         uint32_t tokens, uint32_t w, uint32_t stride) {
        PC r{};
        r.u[0] = src;
        r.u[1] = src;
        r.u[2] = w;
        r.u[3] = (uint32_t)HD;
        r.u[4] = rows;
        memcpy(&r.u[5], &epsf, 4);
        r.u[6] = stride;
        r.u[7] = head_off;
        disp(cb, p_rms_heads_, tokens * rows, 1, r);
    };

    // The context K/V projection is no longer captured here: O3.3 records only
    // the newly added context rows per draft round (dspark_ctx_project).

    // ---- draft block: nb rows, positions anchor_pos + 0..nb-1 ----
    VkCommandBuffer cb = vk.begin(false);
    cmd_dspark_blk_ = cb;
    // O3.2: a true M=7 F16 projection streams the draft weights once and skips
    // the Q8/F16 activation staging; the 64-token coopmat GEMM pads 7 rows to a
    // 64-row tile (9x the MACs), which kept the block at ~32 ms. The old GEMM
    // stays as the escape hatch (AULTRAI_DSPARK_GEMM64=1), and is also used if
    // the optional kernel is not embedded.
    const bool x7 = p_dspark_f16x7_ != VK_NULL_HANDLE &&
                    getenv("AULTRAI_DSPARK_GEMM64") == nullptr;
    auto proj = [&](VkCommandBuffer cb, uint32_t woff, uint32_t rows, uint32_t cols,
                    uint32_t in, uint32_t out, uint32_t ostride) {
        if (x7) {
            PC g{};
            g.u[0] = 0; // cvt staged the activation rows at f16 offset 0
            g.u[1] = woff;
            g.u[2] = out;
            g.u[3] = cols;
            g.u[4] = rows;
            g.u[5] = ostride;
            g.u[6] = (uint32_t)nb;
            disp(cb, p_dspark_f16x7_, ((uint32_t)rows + 3u) / 4u, 1, g);
        } else {
            gemm16(cb, woff, rows, cols, out, ostride, (uint32_t)nb);
        }
    };
    for (int i = 0; i < L; i++) {
        rms(cb, l.DX, l.DXB, l.attn_norm[i], (uint32_t)E, (uint32_t)nb);
        quant(cb, l.DXB, (uint32_t)(nb * E));
        cvt(cb, (uint32_t)E, (uint32_t)nb);
        proj(cb, l.w_q[i], (uint32_t)q_rows, (uint32_t)E, l.DXB, l.BLKQKV,
             (uint32_t)qkv_rows);
        proj(cb, l.w_k[i], (uint32_t)kv_rows, (uint32_t)E, l.DXB,
             l.BLKQKV + (uint32_t)q_rows, (uint32_t)qkv_rows);
        proj(cb, l.w_v[i], (uint32_t)kv_rows, (uint32_t)E, l.DXB,
             l.BLKQKV + (uint32_t)(q_rows + kv_rows), (uint32_t)qkv_rows);
        rms_heads(cb, l.BLKQKV, 0, (uint32_t)info_h, (uint32_t)nb, l.q_norm[i],
                  (uint32_t)qkv_rows);
        rms_heads(cb, l.BLKQKV, (uint32_t)q_rows, (uint32_t)info_kv, (uint32_t)nb, l.k_norm[i],
                  (uint32_t)qkv_rows);
        {
            PC r{};
            r.u[0] = l.BLKQKV;
            r.u[1] = 0;
            r.u[2] = (uint32_t)info_h;
            r.u[3] = 0;
            r.u[4] = (uint32_t)HD;
            r.u[5] = invfreq_off_;
            r.u[6] = (uint32_t)qkv_rows;
            r.u[7] = (uint32_t)cfg.n_rot;
            disp(cb, p_rope_b_, (uint32_t)(nb * info_h), 1, r);
        }
        {
            PC k{};
            k.u[0] = l.BLKQKV + (uint32_t)q_rows;
            k.u[1] = l.BLKQKV + (uint32_t)(q_rows + kv_rows);
            k.u[2] = l.BLKK;
            k.u[3] = l.BLKV;
            k.u[4] = (uint32_t)qkv_rows;
            k.u[5] = invfreq_off_;
            k.u[7] = (uint32_t)HD;
            disp(cb, p_dspark_kv_, (uint32_t)(nb * info_kv), 1, k);
        }
        {
            PC a{};
            a.u[0] = l.BLKQKV;
            a.u[1] = l.DATTN;
            a.u[2] = l.CTXK + (uint32_t)i * l.ctx_layer;
            a.u[3] = l.CTXV + (uint32_t)i * l.ctx_layer;
            a.u[4] = l.BLKK;
            a.u[5] = l.BLKV;
            a.u[6] = 0;
            a.u[7] = (uint32_t)nb | ((uint32_t)nb << 8) | (l.causal ? 0x10000u : 0u);
            disp(cb, p_dspark_attn_, (uint32_t)(nb * info_h), 1, a);
        }
        quant(cb, l.DATTN, (uint32_t)(nb * q_rows));
        cvt(cb, (uint32_t)q_rows, (uint32_t)nb);
        proj(cb, l.w_o[i], (uint32_t)E, (uint32_t)q_rows, l.DATTN, l.DRES, (uint32_t)E);
        {
            PC ad{};
            ad.u[0] = l.DX;
            ad.u[1] = l.DRES;
            ad.u[2] = (uint32_t)E;
            ad.u[3] = (uint32_t)E;
            ad.u[4] = (uint32_t)E;
            disp(cb, p_add_b_, (uint32_t)(nb * ((E + 255) / 256)), 1, ad);
        }
        rms(cb, l.DX, l.DXB, l.ffn_norm[i], (uint32_t)E, (uint32_t)nb);
        quant(cb, l.DXB, (uint32_t)(nb * E));
        cvt(cb, (uint32_t)E, (uint32_t)nb);
        proj(cb, l.w_gate[i], (uint32_t)F, (uint32_t)E, l.DXB, l.DGU, (uint32_t)F);
        proj(cb, l.w_up[i], (uint32_t)F, (uint32_t)E, l.DXB, l.DUP, (uint32_t)F);
        {
            PC s{};
            s.u[0] = l.DGU;
            s.u[1] = l.DUP;
            s.u[2] = (uint32_t)F;
            s.u[3] = (uint32_t)F;
            s.u[4] = (uint32_t)F;
            disp(cb, p_swiglu_b_, (uint32_t)(nb * ((F + 255) / 256)), 1, s);
        }
        quant(cb, l.DGU, (uint32_t)(nb * F));
        cvt(cb, (uint32_t)F, (uint32_t)nb);
        proj(cb, l.w_down[i], (uint32_t)E, (uint32_t)F, l.DGU, l.DRES, (uint32_t)E);
        {
            PC ad{};
            ad.u[0] = l.DX;
            ad.u[1] = l.DRES;
            ad.u[2] = (uint32_t)E;
            ad.u[3] = (uint32_t)E;
            ad.u[4] = (uint32_t)E;
            disp(cb, p_add_b_, (uint32_t)(nb * ((E + 255) / 256)), 1, ad);
        }
    }
    // Final norm + shared target lm_head for every block row (M comes from dyn[4]).
    rms(cb, l.DX, l.DXB, l.out_norm, (uint32_t)E, (uint32_t)nb);
    quant(cb, l.DXB, (uint32_t)(nb * E));
    {
        PC h{};
        h.u[0] = (uint32_t)(head_q_ / 16);
        // The block is 7 rows (8 with ROW_BASE), so the 1..5-row GEMV does not
        // apply here; use the MTP verify head's Q6_K batched GEMM instead.
        if (head_fmt_ == 4) { // Q6_K: {wq, block scales, out, cols, rows, ostride}
            h.u[1] = (uint32_t)(head_s_ / 2);
            h.u[2] = l.DLOGITS;
            h.u[3] = (uint32_t)E;
            h.u[4] = (uint32_t)V;
            h.u[5] = (uint32_t)V;
            disp(cb, p_gemm_q6k_, ((uint32_t)V + 3) / 4, 1, h);
        } else if (head_fmt_ == 14) {
            // Compact IQ2_XXS batch GEMM: {wq, out, cols, rows, ostride, t_off, ws}
            h.u[1] = l.DLOGITS;
            h.u[2] = (uint32_t)E;
            h.u[3] = (uint32_t)V;
            h.u[4] = (uint32_t)V;
            h.u[5] = 0;
            h.u[6] = (uint32_t)(head_s_ / 2);
            disp(cb, p_gemm_iq2xxs_c66_, ((uint32_t)V + 7) / 8, 1, h);
        } else {
            h.u[1] = (uint32_t)(head_s_ / 2);
            h.u[2] = l.DLOGITS;
            h.u[3] = 0;
            h.u[4] = 0;
            h.u[5] = (uint32_t)E;
            h.u[6] = (uint32_t)V;
            h.u[7] = (uint32_t)V;
            disp(cb, p_gemm_, ((uint32_t)V + 7) / 8, 1, h);
        }
    }
    vk.end(cb);
    nobarrier_ = saved_nobarrier;
    logi("[dspark] graph: ctx window [%d/%d rows] + %d block layers, %d block rows, proj=%s, "
         "ctx_norm=%d ctx_knorm=%d ctx_rope=%d ctx_excl=%d causal=%d row_base=%d markov=%d",
         l.ctx_window, l.ctx_rows, L, nb, x7 ? "f16_x7" : "gemm64", (int)l.ctx_norm,
         (int)l.ctx_knorm,
         (int)l.ctx_rope, (int)l.ctx_excl, (int)l.causal, (int)l.row_base1, (int)l.markov);
}

// ---------------------------------------------------------------------------
// H_ctx = enc.output_norm(fc(cat(planes))) from the P4.2 capture staging.
// ---------------------------------------------------------------------------
void Engine::dspark_ctx_features(int dst_row, int src_row, int nrows) {
    if (!dspark_ || nrows <= 0) return;
    if (dst_row == 0) dspark_ctx_done_ = 0; // new sequence: drop the ctx K/V cache
    const int E = cfg.n_embd, planes = dspark_->planes();
    const int cols = planes * E;
    // src_row/nrows index the [kPrefillMax][planes][E] staging; dst_row indexes
    // HCTX (allocated for ctx_rows rows). Both are internal invariants, but a
    // bad value would dispatch a read/write past the arena, so hard-stop.
    if (nrows <= 0 || nrows > 256 || src_row < 0 || src_row + nrows > kPrefillMax ||
        dst_row < 0)
        fail("dspark_ctx_features: bad range dst=%d src=%d n=%d ctx_rows=%d", dst_row, src_row,
             nrows, dspark_l_.ctx_rows);
    // A request whose context has passed the draft window keeps its full target
    // KV but the draft cache stops growing: clamp the tail (plain decode then).
    if (dst_row >= dspark_l_.ctx_rows) return;
    if (dst_row + nrows > dspark_l_.ctx_rows) nrows = dspark_l_.ctx_rows - dst_row;
    const uint32_t src = act_off_.DSPARK_CAP + (uint32_t)src_row * (uint32_t)cols;
    const uint32_t dst = dspark_l_.HCTX + (uint32_t)dst_row * (uint32_t)E;
    const int n = nrows * cols;
    VkCommandBuffer cb = vk.begin(true);
    auto disp = [&](VkPipeline p, uint32_t gx, uint32_t gy, const PC& pc) {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0, nullptr);
        vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t)sizeof(PC), pc.u);
        vkCmdDispatch(cb, gx, gy, 1);
        if (!nobarrier_) vk.barrier(cb);
    };
    {
        PC q{};
        q.u[0] = src;
        q.u[3] = (uint32_t)n;
        disp(p_quant_, (uint32_t)n / 64u, 1, q);
    }
    {
        // cvt masks by dyn[4]; set it for this chunk (restored by the caller).
        uint32_t* dyn = (uint32_t*)dyn_.ptr;
        dyn[4] = (uint32_t)nrows;
        vk.flush(dyn_);
        PC c{};
        c.u[0] = 0;
        c.u[1] = (uint32_t)cols;
        disp(p_cvt_q8_f16_, (uint32_t)(((uint64_t)n + 63) / 64), 1, c);
    }
    {
        // A draft round commits only accepted+1 rows (1..5). The 64-row coopmat
        // tile pads those to 64 and pays ~9x the MACs, so use the true M<=7
        // kernel when the shape fits (AULTRAI_DSPARK_GEMM64 restores the tile).
        const bool x7 = p_dspark_f16x7_ != VK_NULL_HANDLE && nrows <= 7 &&
                        getenv("AULTRAI_DSPARK_GEMM64") == nullptr;
        PC g{};
        g.u[0] = 0;
        g.u[1] = dspark_l_.w_fc;
        g.u[2] = dst;
        g.u[3] = (uint32_t)cols;
        g.u[4] = (uint32_t)E;
        g.u[5] = (uint32_t)E;
        if (x7) {
            g.u[6] = (uint32_t)nrows;
            disp(p_dspark_f16x7_, ((uint32_t)E + 3u) / 4u, 1, g);
        } else {
            disp(p_gemm_f16_cm_, ((uint32_t)nrows + 63u) / 64u, ((uint32_t)E + 63u) / 64u, g);
        }
    }
    {
        PC r{};
        r.u[0] = dst;
        r.u[1] = dst;
        r.u[2] = dspark_l_.enc_norm;
        r.u[3] = (uint32_t)E;
        r.u[4] = (uint32_t)nrows;
        float epsf = cfg.rms_eps;
        memcpy(&r.u[5], &epsf, 4);
        disp(p_rms_, (uint32_t)nrows, 1, r);
    }
    vk.end(cb);
    vk.submit(cb);
    vk.wait();
    if (getenv("AULTRAI_DSPARK_DBG")) {
        vk.invalidate_range(act_, (uint64_t)dst * 4, (uint64_t)E * 4);
        const float* h = (const float*)act_.ptr + dst;
        logi("[dspark] dbg H_ctx row %d: %.5f %.5f %.5f %.5f", dst_row, h[0], h[1], h[2], h[3]);
    }
    vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cb);
}

// ---------------------------------------------------------------------------
// One draft block (kBlockRows rows by default). Caller sets dspark_pos_anchor_ /
// dspark_n_ctx_ (n_ctx = the number of context keys, i.e. anchor_pos when the
// anchor position is excluded as in the reference).
// ---------------------------------------------------------------------------
int Engine::dspark_draft_block(int32_t anchor, int32_t* out) {
    if (!dspark_ || cmd_dspark_blk_ == VK_NULL_HANDLE || !out) return 0;
    // The captured block reads dyn[0] (anchor position) and dyn[1] (live ctx
    // keys). A negative or out-of-range value would make the attention loop
    // read past the cached K/V, so refuse to submit. The cached context is
    // bounded by the ctx window, not the full target ctx.
    if (dspark_pos_anchor_ < 0 || dspark_pos_anchor_ >= cfg.ctx || dspark_n_ctx_ < 0 ||
        dspark_n_ctx_ > cfg.ctx) {
        logi("[dspark] draft block: bad geometry pos=%d ctx=%d (limit %d)", dspark_pos_anchor_,
             dspark_n_ctx_, cfg.ctx);
        return 0;
    }
    if (dspark_n_ctx_ > dspark_l_.ctx_window || dspark_pos_anchor_ >= dspark_l_.ctx_window) {
        if (!dspark_window_logged_) {
            logi("[dspark] ctx window %d rows passed at pos %d: plain decode",
                 dspark_l_.ctx_window, (int)dspark_pos_anchor_);
            dspark_window_logged_ = true;
        }
        return 0;
    }
    if (anchor < 0 || anchor >= cfg.n_vocab) return 0;
    const double t_emb = now_ms();
    const int E = cfg.n_embd;
    const int mask = dspark_->info().mask_token_id;
    // Reference (P4.3b): block_size rows = embedding(anchor) + 6 x embedding(mask),
    // positions anchor_pos + 0..nb-1; row r predicts anchor_pos + 1 + r.
    const int nb = dspark_l_.row_base1 ? 8 : std::max(1, dspark_ndraft_);
    if (dspark_l_.row0_hctx) {
        const uint64_t off = (uint64_t)(dspark_l_.HCTX + dspark_pos_anchor_ * E) * 4;
        vk.invalidate_range(act_, off, (uint64_t)E * 4);
        memcpy((float*)act_.ptr + dspark_l_.DX, (const float*)act_.ptr + dspark_l_.HCTX +
                   (size_t)dspark_pos_anchor_ * (size_t)E,
               (size_t)E * 4);
    } else {
        embed_to(anchor, dspark_l_.DX);
    }
    for (int i = 1; i < nb; i++)
        embed_to(mask, dspark_l_.DX + (uint32_t)i * (uint32_t)E);
    vk.flush_range(act_, (uint64_t)dspark_l_.DX * 4, (uint64_t)nb * E * 4);
    if (getenv("AULTRAI_DSPARK_DBG")) {
        const float* hx = (const float*)act_.ptr + dspark_l_.DX;
        const float* hx1 = hx + E;
        logi("[dspark] dbg DX after embed: anchor %.5f %.5f | mask %.5f %.5f", hx[0], hx[1],
             hx1[0], hx1[1]);
    }
    // O3.3: the context K/V is cached. Only project rows that were not yet in
    // the cache (one row per decode step; the prompt rows once). A shrunk
    // context or a rewritten row 0 invalidates the cache; the escape hatch
    // re-projects the whole live range every round.
    const double t_ctx = now_ms();
    const bool no_ctx_cache = getenv("AULTRAI_DSPARK_NO_CTX_CACHE") != nullptr;
    int done = no_ctx_cache ? 0 : dspark_ctx_done_;
    if (dspark_n_ctx_ < done) done = 0;
    if (dspark_n_ctx_ > done) {
        dspark_ctx_project(done, dspark_n_ctx_ - done);
        dspark_ctx_done_ = dspark_n_ctx_;
    }
    const double t_blk = now_ms();
    uint32_t* dyn = (uint32_t*)dyn_.ptr;
    dyn[0] = dspark_pos_anchor_ + dspark_l_.pos_off;
    dyn[1] = dspark_n_ctx_;
    dyn[4] = (uint32_t)nb;
    vk.flush(dyn_);
    vk.submit(cmd_dspark_blk_);
    vk.wait();
    if (getenv("AULTRAI_DSPARK_TIME"))
        logi("[dspark] draft: embed %.2f, ctx %.2f, block %.2f ms", t_ctx - t_emb, t_blk - t_ctx,
             now_ms() - t_blk);
    const int V = cfg.n_vocab;
    // Only the block logits (and DX for the debug print) are read back; a
    // whole-act invalidate was a per-round cost on non-coherent memory.
    vk.invalidate_range(act_, (uint64_t)dspark_l_.DLOGITS * 4,
                        (uint64_t)(dspark::kBlockRows + 1) * (uint64_t)V * 4);
    if (getenv("AULTRAI_DSPARK_DBG"))
        vk.invalidate_range(act_, (uint64_t)dspark_l_.DX * 4, (uint64_t)E * 4);
    if (getenv("AULTRAI_DSPARK_DBG")) {
        static int dbg_n = 0;
        if (dbg_n++ < 2) {
            const float* hx = (const float*)act_.ptr + dspark_l_.DX;
            logi("[dspark] dbg DX %.5f %.5f %.5f %.5f | pos %d n_ctx %d", hx[0], hx[1], hx[2],
                 hx[3], (int)dspark_pos_anchor_, (int)dspark_n_ctx_);
            const float* lgd = (const float*)act_.ptr + dspark_l_.DLOGITS;
            for (int r = 0; r < 2; r++) {
                const float* row = lgd + (size_t)r * V;
                int b = 0;
                double sum = 0;
                for (int v = 0; v < V; v++) {
                    if (row[v] > row[b]) b = v;
                    sum += row[v];
                }
                int b2 = (b == 0) ? 1 : 0;
                for (int v = 0; v < V; v++)
                    if (v != b && row[v] > row[b2]) b2 = v;
                logi("[dspark] dbg logits row %d: top1 %d (%.4f) top2 %d (%.4f) mean %.6f", r, b,
                     row[b], b2, row[b2], sum / V);
            }
        }
    }
    // Logits from every block row: row r predicts the token at anchor_pos + 1 + r.
    // P4.4: vanilla markov head, left to right. Row 0 starts from the anchor
    // token, each sampled token becomes the next state lookup. AULTRAI_DSPARK_
    // MARKOV=0 restores the raw-argmax A/B baseline.
    const float* lg = (const float*)act_.ptr + dspark_l_.DLOGITS;
    const int base = dspark_l_.row_base1 ? 1 : 0;
    if (dspark_l_.markov) {
        dspark_sample_block(lg + (size_t)base * (size_t)cfg.n_vocab, anchor, out, 0.0f);
        return 7;
    }
    for (int k = 0; k < 7; k++) {
        const float* row = lg + (size_t)(base + k) * (size_t)cfg.n_vocab;
        int best = 0;
        for (int v = 1; v < cfg.n_vocab; v++)
            if (row[v] > row[best]) best = v;
        out[k] = best;
    }
    return 7;
}

// ---------------------------------------------------------------------------
// AULTRAI_DSPARK_AGREE: fixed prompt set, greedy, compare the draft's 7
// predictions with the token the target actually produced.
//
// Two metrics are printed:
//  - the per-position marginal agreement (the old table), which only measures
//    how often one row is right in isolation;
//  - the leading-prefix acceptance, which is what the verify loop sees: at each
//    anchor count how many of the 7 drafts match the target continuation before
//    the first mismatch. emitted/step = prefix_accepted + 1 (the bonus token).
// Only anchors with the full 7-token continuation are counted, so the tail of
// each run does not bias the number down. Measurement only - generation stays
// on the requested path.
// ---------------------------------------------------------------------------
void Engine::dspark_agree() {
    if (!dspark_) {
        logi("[dspark] agree: no draft loaded");
        return;
    }
    static const char* kPrompts[] = {
        "The quick brown fox jumps over the lazy dog.",
        "Write a Python function that returns the factorial of n.",
        "Explain why the sky is blue in one short paragraph.",
        "List the first ten prime numbers.",
        "def add(a, b):\n    return a + b\n",
        "The capital of France is Paris. The capital of Germany is Berlin.",
        "JSON: {\"name\": \"Alice\", \"age\": 30, \"city\": \"Paris\"}",
        "Once upon a time, in a small village by the sea,",
    };
    const int NP = (int)(sizeof(kPrompts) / sizeof(kPrompts[0]));
    int N = 64;
    if (const char* ne = getenv("AULTRAI_DSPARK_AGREE_N")) {
        N = atoi(ne);
        if (N < 8) N = 8;
    }

    // Neutral penalties for a clean greedy measurement (restored below).
    const float saved_rep = repeat_penalty_, saved_pre = presence_penalty_,
                saved_frq = frequency_penalty_;
    repeat_penalty_ = 1.0f;
    presence_penalty_ = frequency_penalty_ = 0.0f;
    double blk_ms = 0, markov_ms = 0;
    int blk_n = 0;
    int agree[8] = {0}, tot[8] = {0}; // pooled marginal table
    long pref_acc = 0, pref_steps = 0; // pooled leading-prefix acceptance
    long lk_acc = 0, lk_steps = 0, lk_trig = 0; // lookup-only
    long cb_acc = 0, cb_steps = 0;              // lookup-if-available else dspark
    long pfx[8] = {0};                          // prefix accept truncated to k drafts
    long gen_tokens = 0;

    for (int pi = 0; pi < NP; pi++) {
        std::vector<int32_t> prompt = tok.encode(kPrompts[pi]);
        if (prompt.empty()) continue;
        if ((int)prompt.size() > prefill_chunk_) prompt.resize((size_t)prefill_chunk_);
        const int P = (int)prompt.size();
        reset();
        dspark_ctx_done_ = 0;
        // Chunked prefill so the capture staging (one chunk) is converted to
        // H_ctx before the next chunk overwrites it.
        for (int r = 0; r < P; r += 256) {
            const int n = std::min(256, P - r);
            std::vector<int32_t> chunk(prompt.begin() + r, prompt.begin() + r + n);
            prefill(chunk, r + n == P);
            dspark_ctx_features(r, 0, n);
        }
        uint64_t rng = 0x9E3779B97F4A7C15ull ^ (uint64_t)(pi + 1) * 0x9E3779B97F4A7C15ull;
        std::vector<int32_t> gen;
        gen.reserve((size_t)N);
        std::vector<std::vector<int32_t>> pred_at;
        pred_at.reserve((size_t)N);
        auto run_block = [&](int32_t a) {
            pred_at.emplace_back(7, -1);
            const double t0 = now_ms();
            dspark_draft_block(a, pred_at.back().data());
            blk_ms += now_ms() - t0;
            markov_ms += dspark_markov_ms_;
            blk_n++;
        };

        dspark_pos_anchor_ = P - 1;
        dspark_n_ctx_ = P - (dspark_l_.ctx_excl ? 1 : 0);
        run_block(prompt.back());

        int32_t g = sample(0.0f, 0, 1.0f, rng);
        for (int step = 0; step < N; step++) {
            gen.push_back(g);
            if (step + 1 < N) {
                ingest(g, true);
                dspark_ctx_features(P + step, 0, 1); // dst row, decode capture row 0
                dspark_pos_anchor_ = P + step;
                dspark_n_ctx_ = P + step + 1 - (dspark_l_.ctx_excl ? 1 : 0);
                run_block(g);
                g = sample(0.0f, 0, 1.0f, rng);
            }
        }
        gen_tokens += (long)gen.size();

        // ROW_BASE (diagnostic): row 0 then predicts anchor_pos + 2, so the
        // anchor -> prediction mapping shifts by one; the reference is base 0.
        // pred_at[a][k] is the draft for gen[a + base + k].
        const int base = dspark_l_.row_base1 ? 1 : 0;
        for (size_t a = 0; a < pred_at.size(); a++) {
            for (int k = 0; k < 7; k++) {
                const size_t t = a + (size_t)(base + k);
                if (t >= gen.size()) break;
                tot[k + 1]++;
                if (pred_at[a][(size_t)k] == gen[t]) agree[k + 1]++;
            }
            if (a + (size_t)(base + 6) < gen.size()) {
                int acc = 0;
                for (int k = 0; k < 7; k++)
                    if (pred_at[a][(size_t)k] == gen[a + (size_t)(base + k)]) acc++;
                    else break;
                pref_acc += acc;
                pref_steps++;
            }
        }
        int pa = 0, pst = 0, lpa = 0, lpst = 0, ltrig = 0, cpa = 0, cpst = 0;
        for (size_t a = 0; a < pred_at.size(); a++) {
            if (a + (size_t)(base + 6) < gen.size()) {
                int acc = 0;
                for (int k = 0; k < 7; k++)
                    if (pred_at[a][(size_t)k] == gen[a + (size_t)(base + k)]) acc++;
                    else break;
                pa += acc;
                pst++;
                for (int k = 1; k <= 7; k++) pfx[k] += std::min(acc, k);
                // Lookup proposal from prompt + generated tokens up to the anchor.
                std::vector<int32_t> hist(prompt);
                hist.insert(hist.end(), gen.begin(), gen.begin() + (long)a);
                int32_t lk[7];
                dspark::LookupResult lr;
                const int lc = dspark::lookup_propose(hist, 7, dspark::kLookupMin, lk, &lr);
                int lacc = 0;
                for (int k = 0; k < lc; k++)
                    if (lk[k] == gen[a + (size_t)(base + k)]) lacc++;
                    else break;
                lpa += lacc;
                lpst++;
                if (lc > 0) ltrig++;
                // Combined policy: a lookup of >=2 tokens replaces the prefix,
                // the rest of the block stays DSpark. A single-token lookup only
                // overrides when it agrees with the DSpark first token (it adds
                // nothing then, but keeps the rule safe on prose).
                const bool use_lk = lc >= 2 || (lc >= 1 && lk[0] == pred_at[a][0]);
                int cacc = 0;
                for (int k = 0; k < 7; k++) {
                    const int32_t p = (use_lk && k < lc) ? lk[k] : pred_at[a][(size_t)k];
                    if (p == gen[a + (size_t)(base + k)]) cacc++;
                    else break;
                }
                cpa += cacc;
                cpst++;
            }
        }
        lk_acc += lpa; lk_steps += lpst; lk_trig += ltrig;
        cb_acc += cpa; cb_steps += cpst;
        logi("[dspark] agree prompt %d/%d P=%d: dspark %.2f | lookup %.2f (trig %d/%d) | combined %.2f accepted/step",
             pi + 1, NP, P, pst ? (double)pa / pst : 0.0,
             lpst ? (double)lpa / lpst : 0.0, ltrig, lpst,
             cpst ? (double)cpa / cpst : 0.0);
    }
    repeat_penalty_ = saved_rep;
    presence_penalty_ = saved_pre;
    frequency_penalty_ = saved_frq;

    int atot = 0, aok = 0;
    for (int k = 1; k <= 7; k++) {
        atot += tot[k];
        aok += agree[k];
        logi("[dspark] agree position %d: %.3f (%d/%d)", k,
             tot[k] ? (double)agree[k] / tot[k] : 0.0, agree[k], tot[k]);
    }
    logi("[dspark] agree mean: %.3f (%d/%d) on %d tokens x %d prompts, ctx %d, layers [%s]",
         atot ? (double)aok / atot : 0.0, aok, atot, (int)gen_tokens, NP, cfg.ctx,
         dspark_->layers_overridden() ? "override" : "metadata");
    logi("[dspark] prefix accept: %.2f/7 (%.3f), emitted/step %.2f (%.3f) on %ld anchors",
         pref_steps ? (double)pref_acc / pref_steps : 0.0,
         pref_steps ? (double)pref_acc / pref_steps / 7.0 : 0.0,
         pref_steps ? 1.0 + (double)pref_acc / pref_steps : 1.0,
         pref_steps ? (1.0 + (double)pref_acc / pref_steps) / 7.0 : 0.0, pref_steps);
    if (pref_steps) {
        char buf[160];
        int p = snprintf(buf, sizeof buf, "[dspark] prefix by k:");
        for (int k = 1; k <= 7; k++)
            p += snprintf(buf + p, sizeof buf - (size_t)p, " k%d %.2f", k,
                          (double)pfx[k] / pref_steps);
        logi("%s (emitted/step = accept+1)", buf);
    }
    logi("[dspark] lookup: trig %ld/%ld, prefix %.2f/7; combined %.2f/7 -> emitted/step %.2f",
         lk_trig, lk_steps, lk_steps ? (double)lk_acc / lk_steps : 0.0,
         cb_steps ? (double)cb_acc / cb_steps : 0.0,
         cb_steps ? 1.0 + (double)cb_acc / cb_steps : 1.0);
    if (blk_n)
        logi("[dspark] block: %.2f ms/round (markov %.2f ms), markov=%d, %d rounds",
             blk_ms / blk_n, markov_ms / blk_n, (int)dspark_l_.markov, blk_n);
}

} // namespace aul
