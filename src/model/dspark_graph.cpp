// DSpark draft graph (MCP5-P4.3): layout plan, BF16 -> F16/F32 weight load,
// the two captured command buffers (context K/V projection + the 8-row draft
// forward) and the agreement measurement harness.
//
// Everything is reached only through Engine::dspark_ (the --draft gate). With
// no draft loaded this file allocates nothing and dispatches nothing.
#include "model.h"
#include "model/internal.h"
#include "model/dspark_graph.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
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
    const char* cr = getenv("AULTRAI_DSPARK_CTX_ROPE");
    l.ctx_rope = !(cr && !strcmp(cr, "0"));
    l.causal = env_flag("AULTRAI_DSPARK_CAUSAL");
    l.row_base1 = env_flag("AULTRAI_DSPARK_ROW_BASE");
    const char* fco = getenv("AULTRAI_DSPARK_FC_ORDER");
    l.fc_rev = fco && !strcmp(fco, "rev");
    l.ctx_excl = env_flag("AULTRAI_DSPARK_CTX_EXCL");
    l.row0_hctx = env_flag("AULTRAI_DSPARK_ROW0_HCTX");
    if (const char* po = getenv("AULTRAI_DSPARK_POS")) l.pos_off = atoi(po);

    const int L = info.layers;
    const int kv_rows = info.kv_heads * info.head_dim;
    const int q_rows = info.heads * info.head_dim;
    const int qkv_rows = q_rows + 2 * kv_rows;
    const int F = info.ffn, V = info.vocab;
    const int ctx_alloc = std::max(ctx, 512);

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
    auto w_take = [&](uint64_t n) {
        const uint64_t o = (w + 15) & ~15ull; // 32-byte alignment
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
    p.w_f16 = w;
    l.w_f16 = w;

    uint64_t a = 0;
    auto a_take = [&](uint64_t n) {
        const uint32_t o = act_base + (uint32_t)a;
        a += n;
        return o;
    };
    const uint64_t rows_ctx = (uint64_t)ctx_alloc + 64;
    l.HCTX = a_take(rows_ctx * (uint64_t)E);
    if (l.ctx_norm) l.HCTXN = a_take(rows_ctx * (uint64_t)E);
    l.ctx_layer = (uint32_t)(rows_ctx * (uint64_t)kv_rows);
    l.CTXK = a_take(5ull * rows_ctx * (uint64_t)kv_rows);
    l.CTXV = a_take(5ull * rows_ctx * (uint64_t)kv_rows);
    l.BLKQKV = a_take(64ull * (uint64_t)qkv_rows);
    l.BLKK = a_take(64ull * (uint64_t)kv_rows);
    l.BLKV = a_take(64ull * (uint64_t)kv_rows);
    l.DX = a_take(64ull * (uint64_t)E);
    l.DXB = a_take(64ull * (uint64_t)E);
    l.DRES = a_take(64ull * (uint64_t)E);
    l.DATTN = a_take(64ull * (uint64_t)q_rows);
    l.DGU = a_take(64ull * (uint64_t)F);
    l.DUP = a_take(64ull * (uint64_t)F);
    l.DLOGITS = a_take(8ull * (uint64_t)V);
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
    const dspark::Layout& l = dspark_l_;
    const int E = cfg.n_embd, HD = cfg.head_dim;
    const int info_kv = dspark_->info().kv_heads, info_h = dspark_->info().heads;
    const int kv_rows = info_kv * HD, q_rows = info_h * HD, qkv_rows = q_rows + 2 * kv_rows;
    const int L = dspark_->info().layers, F = cfg.n_ff, V = cfg.n_vocab;
    if (head_fmt_ != 0) fail("dspark: the target lm_head must be Q8_0 (head_fmt_=%d)", head_fmt_);
    const int ctx_alloc = std::max(cfg.ctx, 512);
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
    auto rms_heads = [&](VkCommandBuffer cb, uint32_t src, uint32_t head_off, uint32_t rows,
                         uint32_t w) {
        PC r{};
        r.u[0] = src;
        r.u[1] = src;
        r.u[2] = w;
        r.u[3] = (uint32_t)HD;
        r.u[4] = rows;
        memcpy(&r.u[5], &epsf, 4);
        r.u[6] = (uint32_t)qkv_rows;
        r.u[7] = head_off;
        disp(cb, p_rms_heads_, (uint32_t)(8 * rows), 1, r);
    };

    // ---- 1) context K/V projection: H_ctx -> CTXK/CTXV, RoPE'd per layer ----
    VkCommandBuffer cb = vk.begin(false);
    cmd_dspark_ctx_ = cb;
    if (!l.ctx_norm) {
        quant(cb, l.HCTX, (uint32_t)(512 * E));
        cvt(cb, (uint32_t)E, 512);
    }
    for (int i = 0; i < L; i++) {
        if (l.ctx_norm) {
            rms(cb, l.HCTX, l.HCTXN, l.attn_norm[i], (uint32_t)E, 512);
            quant(cb, l.HCTXN, (uint32_t)(512 * E));
            cvt(cb, (uint32_t)E, 512);
        }
        gemm16(cb, l.w_k[i], (uint32_t)kv_rows, (uint32_t)E,
               l.CTXK + (uint32_t)i * l.ctx_layer, (uint32_t)kv_rows, (uint32_t)ctx_alloc);
        gemm16(cb, l.w_v[i], (uint32_t)kv_rows, (uint32_t)E,
               l.CTXV + (uint32_t)i * l.ctx_layer, (uint32_t)kv_rows, (uint32_t)ctx_alloc);
        if (l.ctx_rope) {
            PC r{};
            r.u[0] = l.CTXK + (uint32_t)i * l.ctx_layer;
            r.u[1] = 0;
            r.u[2] = (uint32_t)info_kv; // q_off handles these; k_off stays 0
            r.u[3] = 0;
            r.u[4] = (uint32_t)HD;
            r.u[5] = invfreq_off_;
            r.u[6] = (uint32_t)kv_rows;
            r.u[7] = (uint32_t)cfg.n_rot;
            disp(cb, p_rope_b_, (uint32_t)(ctx_alloc * info_kv), 1, r);
        }
    }
    vk.end(cb);

    // ---- 2) 8-row draft block ----
    cb = vk.begin(false);
    cmd_dspark_blk_ = cb;
    for (int i = 0; i < L; i++) {
        rms(cb, l.DX, l.DXB, l.attn_norm[i], (uint32_t)E, 8);
        quant(cb, l.DXB, (uint32_t)(8 * E));
        cvt(cb, (uint32_t)E, 8);
        gemm16(cb, l.w_q[i], (uint32_t)q_rows, (uint32_t)E, l.BLKQKV, (uint32_t)qkv_rows, 8);
        gemm16(cb, l.w_k[i], (uint32_t)kv_rows, (uint32_t)E, l.BLKQKV + (uint32_t)q_rows,
               (uint32_t)qkv_rows, 8);
        gemm16(cb, l.w_v[i], (uint32_t)kv_rows, (uint32_t)E,
               l.BLKQKV + (uint32_t)(q_rows + kv_rows), (uint32_t)qkv_rows, 8);
        rms_heads(cb, l.BLKQKV, 0, (uint32_t)info_h, l.q_norm[i]);
        rms_heads(cb, l.BLKQKV, (uint32_t)q_rows, (uint32_t)info_kv, l.k_norm[i]);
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
            disp(cb, p_rope_b_, (uint32_t)(8 * info_h), 1, r);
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
            disp(cb, p_dspark_kv_, (uint32_t)(8 * info_kv), 1, k);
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
            a.u[7] = 8u | (8u << 8) | (l.causal ? 0x10000u : 0u);
            disp(cb, p_dspark_attn_, (uint32_t)(8 * info_h), 1, a);
        }
        quant(cb, l.DATTN, (uint32_t)(8 * q_rows));
        cvt(cb, (uint32_t)q_rows, 8);
        gemm16(cb, l.w_o[i], (uint32_t)E, (uint32_t)q_rows, l.DRES, (uint32_t)E, 8);
        {
            PC ad{};
            ad.u[0] = l.DX;
            ad.u[1] = l.DRES;
            ad.u[2] = (uint32_t)E;
            ad.u[3] = (uint32_t)E;
            ad.u[4] = (uint32_t)E;
            disp(cb, p_add_b_, (uint32_t)(8 * ((E + 255) / 256)), 1, ad);
        }
        rms(cb, l.DX, l.DXB, l.ffn_norm[i], (uint32_t)E, 8);
        quant(cb, l.DXB, (uint32_t)(8 * E));
        cvt(cb, (uint32_t)E, 8);
        gemm16(cb, l.w_gate[i], (uint32_t)F, (uint32_t)E, l.DGU, (uint32_t)F, 8);
        gemm16(cb, l.w_up[i], (uint32_t)F, (uint32_t)E, l.DUP, (uint32_t)F, 8);
        {
            PC s{};
            s.u[0] = l.DGU;
            s.u[1] = l.DUP;
            s.u[2] = (uint32_t)F;
            s.u[3] = (uint32_t)F;
            s.u[4] = (uint32_t)F;
            disp(cb, p_swiglu_b_, (uint32_t)(8 * ((F + 255) / 256)), 1, s);
        }
        quant(cb, l.DGU, (uint32_t)(8 * F));
        cvt(cb, (uint32_t)F, 8);
        gemm16(cb, l.w_down[i], (uint32_t)E, (uint32_t)F, l.DRES, (uint32_t)E, 8);
        {
            PC ad{};
            ad.u[0] = l.DX;
            ad.u[1] = l.DRES;
            ad.u[2] = (uint32_t)E;
            ad.u[3] = (uint32_t)E;
            ad.u[4] = (uint32_t)E;
            disp(cb, p_add_b_, (uint32_t)(8 * ((E + 255) / 256)), 1, ad);
        }
    }
    // Final norm + shared target lm_head for all 8 rows.
    rms(cb, l.DX, l.DXB, l.out_norm, (uint32_t)E, 8);
    quant(cb, l.DXB, (uint32_t)(8 * E));
    {
        PC h{};
        h.u[0] = (uint32_t)(head_q_ / 16);
        h.u[1] = (uint32_t)(head_s_ / 2);
        h.u[2] = l.DLOGITS;
        h.u[3] = 0;
        h.u[4] = 0;
        h.u[5] = (uint32_t)E;
        h.u[6] = (uint32_t)V;
        h.u[7] = (uint32_t)V;
        disp(cb, p_gemm_, ((uint32_t)V + 7) / 8, 1, h);
    }
    vk.end(cb);
    logi("[dspark] graph: ctx [%d] + %d block layers, %d logits rows, ctx_norm=%d ctx_rope=%d "
         "causal=%d row_base=%d",
         ctx_alloc, L, 8, (int)l.ctx_norm, (int)l.ctx_rope, (int)l.causal, (int)l.row_base1);
}

// ---------------------------------------------------------------------------
// H_ctx = enc.output_norm(fc(cat(planes))) from the P4.2 capture staging.
// ---------------------------------------------------------------------------
void Engine::dspark_ctx_features(int dst_row, int src_row, int nrows) {
    if (!dspark_ || nrows <= 0) return;
    const int E = cfg.n_embd, planes = dspark_->planes();
    const int cols = planes * E;
    if (nrows > 256) fail("dspark_ctx_features: nrows %d > 256", nrows);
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
        PC g{};
        g.u[0] = 0;
        g.u[1] = dspark_l_.w_fc;
        g.u[2] = dst;
        g.u[3] = (uint32_t)cols;
        g.u[4] = (uint32_t)E;
        g.u[5] = (uint32_t)E;
        disp(p_gemm_f16_cm_, ((uint32_t)nrows + 63u) / 64u, ((uint32_t)E + 63u) / 64u, g);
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
// One 8-row draft block. Caller sets dspark_pos_anchor_ / dspark_n_ctx_.
// ---------------------------------------------------------------------------
int Engine::dspark_draft_block(int32_t anchor, int32_t* out) {
    if (!dspark_ || cmd_dspark_ctx_ == VK_NULL_HANDLE || cmd_dspark_blk_ == VK_NULL_HANDLE) return 0;
    const int E = cfg.n_embd;
    const int mask = dspark_->info().mask_token_id;
    if (dspark_l_.row0_hctx) {
        const uint64_t off = (uint64_t)(dspark_l_.HCTX + dspark_pos_anchor_ * E) * 4;
        vk.invalidate_range(act_, off, (uint64_t)E * 4);
        memcpy((float*)act_.ptr + dspark_l_.DX, (const float*)act_.ptr + dspark_l_.HCTX +
                   (size_t)dspark_pos_anchor_ * (size_t)E,
               (size_t)E * 4);
    } else {
        embed_to(anchor, dspark_l_.DX);
    }
    for (int i = 1; i < 8; i++)
        embed_to(mask, dspark_l_.DX + (uint32_t)i * (uint32_t)E);
    vk.flush_range(act_, (uint64_t)dspark_l_.DX * 4, (uint64_t)8 * E * 4);
    if (getenv("AULTRAI_DSPARK_DBG")) {
        const float* hx = (const float*)act_.ptr + dspark_l_.DX;
        const float* hx1 = hx + E;
        logi("[dspark] dbg DX after embed: anchor %.5f %.5f | mask %.5f %.5f", hx[0], hx[1],
             hx1[0], hx1[1]);
    }
    uint32_t* dyn = (uint32_t*)dyn_.ptr;
    dyn[0] = 0;
    dyn[1] = dspark_n_ctx_;
    dyn[4] = dspark_n_ctx_;
    vk.flush(dyn_);
    vk.submit(cmd_dspark_ctx_);
    vk.wait();
    dyn[0] = dspark_pos_anchor_ + dspark_l_.pos_off;
    dyn[1] = dspark_n_ctx_;
    dyn[4] = 8;
    vk.flush(dyn_);
    vk.submit(cmd_dspark_blk_);
    vk.wait();
    vk.invalidate(act_);
    const int V = cfg.n_vocab;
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
    const float* lg = (const float*)act_.ptr + dspark_l_.DLOGITS;
    const int base = dspark_l_.row_base1 ? 1 : 0;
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
// AULTRAI_DSPARK_AGREE: fixed prompt, greedy, compare the draft's 7 predictions
// with the token the target actually produced. Measurement only - generation
// stays the plain decode path (no speculation wired in P4.3).
// ---------------------------------------------------------------------------
void Engine::dspark_agree() {
    if (!dspark_) {
        logi("[dspark] agree: no draft loaded");
        return;
    }
    const std::string text = "The quick brown fox jumps over the lazy dog.";
    std::vector<int32_t> prompt = tok.encode(text);
    if (prompt.empty()) {
        logi("[dspark] agree: tokenizer produced no prompt");
        return;
    }
    if ((int)prompt.size() > prefill_chunk_) prompt.resize((size_t)prefill_chunk_);
    const int P = (int)prompt.size();
    const int N = 32;
    reset();
    prefill(prompt, true);
    for (int r = 0; r < P; r += 256)
        dspark_ctx_features(r, r, std::min(256, P - r));

    // Neutral penalties for a clean greedy measurement (restored below).
    const float saved_rep = repeat_penalty_, saved_pre = presence_penalty_,
                saved_frq = frequency_penalty_;
    repeat_penalty_ = 1.0f;
    presence_penalty_ = frequency_penalty_ = 0.0f;
    uint64_t rng = 0x9E3779B97F4A7C15ull;
    std::vector<std::vector<int32_t>> pred_at((size_t)N + 1, std::vector<int32_t>(7, -1));

    dspark_pos_anchor_ = P - 1;
    dspark_n_ctx_ = P - (dspark_l_.ctx_excl ? 1 : 0);
    dspark_draft_block(prompt.back(), pred_at[0].data());

    int agree[8] = {0}, tot[8] = {0};
    for (int step = 0; step < N; step++) {
        const int32_t g = sample(0.0f, 0, 1.0f, rng);
        if (getenv("AULTRAI_DSPARK_DBG") && step < 4)
            logi("[dspark] dbg step %d target %d '%s' | pred1 %d '%s'", step, g,
                 tok.token_str(g).c_str(), pred_at[(size_t)step][0],
                 tok.token_str(pred_at[(size_t)step][0]).c_str());
        for (int k = 1; k <= 7 && k <= step + 1; k++) {
            const int idx = step + 1 - k; // anchor at (P+step-k) -> pred_at[idx]
            tot[k]++;
            if (pred_at[(size_t)idx][(size_t)(k - 1)] == g) agree[k]++;
        }
        if (step + 1 < N) {
            ingest(g, true);
            dspark_ctx_features(P + step, 0, 1); // dst row, decode M=1 capture row 0
            dspark_pos_anchor_ = P + step;
            dspark_n_ctx_ = P + step + 1 - (dspark_l_.ctx_excl ? 1 : 0);
            dspark_draft_block(g, pred_at[(size_t)step + 1].data());
        }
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
    logi("[dspark] agree mean: %.3f (%d/%d) on %d tokens, ctx %d, layers [%s]",
         atot ? (double)aok / atot : 0.0, aok, atot, N, cfg.ctx,
         dspark_->layers_overridden() ? "override" : "metadata");
}

} // namespace aul
