// DSpark / DFlash draft graph: layout plan, captured draft block forward,
// H_ctx feature projection, and AULTRAI_DSPARK_AGREE measurement harness.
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
          uint32_t w_base, bool rope_norm) {
    (void)rope_norm;
    Plan p;
    Layout& l = p.l;
    l.is_q4_0 = info.is_q4_0;
    l.has_markov = info.has_markov;
    l.sliding_window = info.sliding_window;
    l.rms_eps = info.rms_eps;
    // DFlash GGUF models always use NeoX (split-half) RoPE even when the target
    // model (e.g. Muse Glimmer) uses NORM (adjacent-pair) RoPE.
    l.rope_norm = env_flag("AULTRAI_DFLASH_NORM_ROPE", false);

    l.wf_base = wf_base;
    l.w_base = w_base;
    l.act_base = act_base;
    l.ctx_norm = env_flag("AULTRAI_DSPARK_CTX_NORM");
    l.ctx_knorm = env_flag("AULTRAI_DSPARK_CTX_KNORM", true);
    const char* cr = getenv("AULTRAI_DSPARK_CTX_ROPE");
    l.ctx_rope = !(cr && !strcmp(cr, "0"));
    l.causal = env_flag("AULTRAI_DSPARK_CAUSAL");
    l.row_base1 = env_flag("AULTRAI_DSPARK_ROW_BASE", !info.sample_from_anchor);
    const char* fco = getenv("AULTRAI_DSPARK_FC_ORDER");
    l.fc_rev = fco && !strcmp(fco, "rev");
    // Context K/V covers positions [0 .. pos-1]; anchor at pos has not been
    // ingested by the target yet and lives in block row 0.
    l.ctx_excl = env_flag("AULTRAI_DSPARK_CTX_EXCL", true);
    l.row0_hctx = env_flag("AULTRAI_DSPARK_ROW0_HCTX");
    l.markov = info.has_markov && env_flag("AULTRAI_DSPARK_MARKOV", true);
    if (const char* po = getenv("AULTRAI_DSPARK_POS")) l.pos_off = atoi(po);

    const int L = info.layers;
    const int kv_rows = info.kv_heads * info.head_dim;
    const int q_rows = info.heads * info.head_dim;
    const int qkv_rows = q_rows + 2 * kv_rows;
    const int F = info.ffn, V = info.vocab;
    const int window = ctx_window_for(ctx, E);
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
    auto w_take_mat = [&](uint64_t rows, uint64_t cols, uint32_t& qoff, uint32_t& soff) {
        if (l.is_q4_0) {
            qoff = w_take((rows * cols) / 4ull, 8);
            soff = w_take((rows * cols) / 32ull, 8);
        } else {
            qoff = w_take(rows * cols, 16);
            soff = 0;
        }
    };
    w_take_mat((uint64_t)E, (uint64_t)L * (uint64_t)E, l.w_fc, l.ws_fc);
    for (int i = 0; i < L; i++) {
        w_take_mat((uint64_t)q_rows, (uint64_t)E, l.w_q[i], l.ws_q[i]);
        w_take_mat((uint64_t)kv_rows, (uint64_t)E, l.w_k[i], l.ws_k[i]);
        w_take_mat((uint64_t)kv_rows, (uint64_t)E, l.w_v[i], l.ws_v[i]);
        w_take_mat((uint64_t)E, (uint64_t)q_rows, l.w_o[i], l.ws_o[i]);
        w_take_mat((uint64_t)F, (uint64_t)E, l.w_gate[i], l.ws_gate[i]);
        w_take_mat((uint64_t)F, (uint64_t)E, l.w_up[i], l.ws_up[i]);
        w_take_mat((uint64_t)E, (uint64_t)F, l.w_down[i], l.ws_down[i]);
    }
    if (info.has_markov) {
        const uint64_t R = (uint64_t)kMarkovRank;
        l.w_mw1 = w_take((uint64_t)V * R);
        l.w_mw2q = w_take((uint64_t)V * (R / 2), 128);
        l.w_mw2s = w_take((uint64_t)V * (R / 32), 128);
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
    l.ctx_rows = (int)rows_ctx;
    l.ctx_window = window;
    l.HCTX = a_take(rows_ctx * (uint64_t)E);
    if (l.ctx_norm) l.HCTXN = a_take(rows_ctx * (uint64_t)E);
    l.ctx_layer = (uint32_t)(rows_ctx * (uint64_t)kv_rows);
    l.CTXK = a_take((uint64_t)L * rows_ctx * (uint64_t)kv_rows);
    l.CTXV = a_take((uint64_t)L * rows_ctx * (uint64_t)kv_rows);
    p.ctx_cache_floats = rows_ctx * (uint64_t)E + (l.ctx_norm ? rows_ctx * (uint64_t)E : 0) +
                                     2ull * (uint64_t)L * rows_ctx * (uint64_t)kv_rows;
    const uint64_t blk_cap = l.is_q4_0 ? (uint64_t)kMaxBlockRows : 64ull;
    l.BLKQKV = a_take(blk_cap * (uint64_t)qkv_rows);
    l.BLKK = a_take(blk_cap * (uint64_t)kv_rows);
    l.BLKV = a_take(blk_cap * (uint64_t)kv_rows);
    l.DX = a_take(blk_cap * (uint64_t)E);
    l.DXB = a_take(blk_cap * (uint64_t)E);
    l.DRES = a_take(blk_cap * (uint64_t)E);
    l.DATTN = a_take(blk_cap * (uint64_t)q_rows);
    l.DGU = a_take(blk_cap * (uint64_t)F);
    l.DUP = a_take(blk_cap * (uint64_t)F);
    l.DLOGITS = a_take((uint64_t)(kMaxBlockRows + 1) * (uint64_t)V);
    if (info.has_markov) {
        l.DMBIAS = a_take((uint64_t)kBlockRows * (uint64_t)V);
        l.MARKX = a_take((uint64_t)kMarkovRank);
    }
    p.act_floats = a;
    return p;
}

} // namespace dspark

static int dspark_resolve_ndraft(const dspark::DraftInfo& info) {
    const int max_k = info.sample_from_anchor
    ? std::min(info.block_size, dspark::kMaxDraftRows)
    : std::max(1, std::min(info.block_size - 1, dspark::kMaxDraftRows));
    // k=4 -> M=5 verify rows; override via AULTRAI_DSPARK_K (up to 7 stays single-pass).
    int def_k = std::min(4, max_k);
    if (const char* ke = getenv("AULTRAI_DSPARK_K")) {
        const int kv = atoi(ke);
        if (kv >= 1) def_k = std::min(kv, max_k);
    }
    return def_k;
}

void Engine::build_dspark_graph() {
    if (!dspark_) return;
    const dspark::Layout& l = dspark_l_;
    const auto& info = dspark_->info();
    const bool use_dflash_ops = l.is_q4_0 || l.rope_norm || l.sliding_window > 0 ||
    info.kv_heads != 2;
    if (l.is_q4_0 && !p_dflash_q4_0_m_)
        fail("dspark: Q4_0 draft requires dflash_q4_0_m shader");
    if (!l.is_q4_0 && !p_gemm_f16_cm_)
        fail("dspark: F16 draft requires coopmat F16 GEMM");
    if (use_dflash_ops && (!p_dflash_attn_ || !p_dflash_kv_))
        fail("dspark: DFlash requires dflash_attn and dflash_kv shaders");
    if (!use_dflash_ops && (!p_dspark_attn_ || !p_dspark_kv_))
        fail("dspark: MiniCPM5 draft requires dspark_attn and dspark_kv shaders");

    const bool saved_nobarrier = nobarrier_;
    nobarrier_ = false;
    const int E = cfg.n_embd, HD = cfg.head_dim;
    const int info_kv = info.kv_heads, info_h = info.heads;
    const int kv_rows = info_kv * HD, q_rows = info_h * HD, qkv_rows = q_rows + 2 * kv_rows;
    const int L = info.layers, F = info.ffn, V = cfg.n_vocab;

    dspark_ndraft_ = dspark_resolve_ndraft(info);
    const int nb = l.row_base1 ? (dspark_ndraft_ + 1) : dspark_ndraft_;
    if (nb > dspark::kMaxBlockRows)
        fail("dspark: block rows %d exceeds max %d", nb, dspark::kMaxBlockRows);

    const bool head_ok = (head_fmt_ == 0 || head_fmt_ == 4 || head_fmt_ == 14 ||
                          (head_fmt_ == 2 && p_gemv_q5k_m_ != VK_NULL_HANDLE));
    if (!head_ok) {
        if (dspark_auto_) {
            logi("[dspark] auto-attach skipped: target lm_head fmt=%u unsupported by draft",
                 (unsigned)head_fmt_);
            dspark_.reset();
            nobarrier_ = saved_nobarrier;
            return;
        }
        fail("dspark: target lm_head fmt=%d unsupported (need Q8_0/Q6_K/Q5_K/IQ2_c66)",
             (int)head_fmt_);
    }
    float epsf = l.rms_eps;
    bool hold_bar = false;

    auto disp = [&](VkCommandBuffer cb, VkPipeline p, uint32_t gx, uint32_t gy, const PC& pc) {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0, nullptr);
        vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t)sizeof(PC), pc.u);
        vkCmdDispatch(cb, gx, gy, 1);
        if (!nobarrier_ && !hold_bar) vk.barrier(cb);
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
    auto rms = [&](VkCommandBuffer cb, uint32_t in, uint32_t out, uint32_t w, uint32_t n,
                   uint32_t rows) {
        PC r{};
        r.u[0] = in;
        r.u[1] = out;
        r.u[2] = w;
        r.u[3] = n;
        r.u[4] = rows;
        memcpy(&r.u[5], &epsf, 4);
        r.u[7] = 2u; // 4-subgroup parallel RMSNorm
        disp(cb, p_rms_, rows, 1, r);
    };
    auto rms_q8 = [&](VkCommandBuffer cb, uint32_t in, uint32_t out, uint32_t w, uint32_t n,
                      uint32_t rows, uint32_t res_off) {
        PC r{};
        r.u[0] = in;
        r.u[1] = out;
        r.u[2] = w;
        r.u[3] = n;
        r.u[4] = rows;
        memcpy(&r.u[5], &epsf, 4);
        r.u[6] = (res_off == UINT32_MAX) ? 0u : res_off;
        r.u[7] = (res_off == UINT32_MAX) ? 0u : 1u;
        disp(cb, p_rms_q8_, rows, 1, r);
    };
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

    VkCommandBuffer cb = vk.begin(false);
    cmd_dspark_blk_ = cb;
    const bool x7 = !l.is_q4_0 && p_dspark_f16x7_ != VK_NULL_HANDLE && nb <= 7 &&
    getenv("AULTRAI_DSPARK_GEMM64") == nullptr;
    auto proj = [&](VkCommandBuffer cb, uint32_t woff, uint32_t wsoff, uint32_t rows,
                    uint32_t cols, uint32_t out, uint32_t ostride) {
        if (l.is_q4_0) {
            for (int t0 = 0; t0 < nb; t0 += 8) {
                PC g{};
                g.u[0] = woff >> 3u;
                g.u[1] = wsoff;
                g.u[2] = out;
                g.u[3] = cols;
                g.u[4] = rows;
                g.u[5] = ostride;
                g.u[6] = (uint32_t)t0;
                g.u[7] = 0; // use dyn[4]
                disp(cb, p_dflash_q4_0_m_, ((uint32_t)rows + 15u) / 16u, 1, g);
            }
        } else if (x7) {
            PC g{};
            g.u[0] = 0;
            g.u[1] = woff;
            g.u[2] = out;
            g.u[3] = cols;
            g.u[4] = rows;
            g.u[5] = ostride;
            g.u[6] = (uint32_t)nb;
            disp(cb, p_dspark_f16x7_, ((uint32_t)rows + 3u) / 4u, 1, g);
        } else {
            PC g{};
            g.u[0] = 0;
            g.u[1] = woff;
            g.u[2] = out;
            g.u[3] = cols;
            g.u[4] = rows;
            g.u[5] = ostride;
            disp(cb, p_gemm_f16_cm_, ((uint32_t)nb + 63u) / 64u, ((uint32_t)rows + 63u) / 64u, g);
        }
    };

    VkPipeline rope_p = l.rope_norm ? p_rope_norm_b_ : p_rope_b_;
    const uint32_t gqa_chunks = ((uint32_t)(info_h / info_kv) + 3u) / 4u;
    const uint32_t attn_gx = (uint32_t)info_kv * gqa_chunks;
    const uint32_t attn_gy = ((uint32_t)nb + 3u) / 4u;
    const bool fuse_rq = l.is_q4_0 && p_rms_q8_ != VK_NULL_HANDLE;
    const bool fuse_sq = l.is_q4_0 && p_swiglu_q8_ != VK_NULL_HANDLE && (F % 64) == 0;

    for (int i = 0; i < L; i++) {
        if (fuse_rq) {
            rms_q8(cb, l.DX, l.DXB, l.attn_norm[i], (uint32_t)E, (uint32_t)nb,
                   i > 0 ? l.DRES : UINT32_MAX);
        } else {
            rms(cb, l.DX, l.DXB, l.attn_norm[i], (uint32_t)E, (uint32_t)nb);
            quant(cb, l.DXB, (uint32_t)(nb * E));
            if (!l.is_q4_0) cvt(cb, (uint32_t)E, (uint32_t)nb);
        }
        hold_bar = true;
        proj(cb, l.w_q[i], l.ws_q[i], (uint32_t)q_rows, (uint32_t)E, l.BLKQKV,
             (uint32_t)qkv_rows);
        proj(cb, l.w_k[i], l.ws_k[i], (uint32_t)kv_rows, (uint32_t)E,
             l.BLKQKV + (uint32_t)q_rows, (uint32_t)qkv_rows);
        hold_bar = false;
        proj(cb, l.w_v[i], l.ws_v[i], (uint32_t)kv_rows, (uint32_t)E,
             l.BLKQKV + (uint32_t)(q_rows + kv_rows), (uint32_t)qkv_rows);

        hold_bar = true;
        rms_heads(cb, l.BLKQKV, 0, (uint32_t)info_h, (uint32_t)nb, l.q_norm[i],
                  (uint32_t)qkv_rows);
        hold_bar = false;
        rms_heads(cb, l.BLKQKV, (uint32_t)q_rows, (uint32_t)info_kv, (uint32_t)nb, l.k_norm[i],
                  (uint32_t)qkv_rows);

        hold_bar = true;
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
            disp(cb, rope_p, (uint32_t)(nb * info_h), 1, r);
        }
        hold_bar = false;
        if (use_dflash_ops) {
            {
                PC k{};
                k.u[0] = l.BLKQKV + (uint32_t)q_rows;
                k.u[1] = l.BLKQKV + (uint32_t)(q_rows + kv_rows);
                k.u[2] = l.BLKK;
                k.u[3] = l.BLKV;
                k.u[4] = (uint32_t)qkv_rows;
                k.u[5] = invfreq_off_;
                k.u[6] = (uint32_t)info_kv;
                k.u[7] = (uint32_t)HD;
                k.u[8] = l.rope_norm ? 1u : 0u;
                k.u[9] = (uint32_t)cfg.n_rot;
                disp(cb, p_dflash_kv_, (uint32_t)(nb * info_kv), 1, k);
            }
            {
                PC a{};
                a.u[0] = l.BLKQKV;
                a.u[1] = l.DATTN;
                a.u[2] = l.CTXK + (uint32_t)i * l.ctx_layer;
                a.u[3] = l.CTXV + (uint32_t)i * l.ctx_layer;
                a.u[4] = l.BLKK;
                a.u[5] = l.BLKV;
                a.u[6] = (uint32_t)qkv_rows;
                a.u[7] = (uint32_t)nb | ((uint32_t)info_h << 8u) | ((uint32_t)info_kv << 16u) |
                          (l.causal ? 0x01000000u : 0u);
                a.u[8] = (uint32_t)HD;
                a.u[9] = (uint32_t)l.sliding_window;
                disp(cb, p_dflash_attn_, attn_gx, attn_gy, a);
            }
        } else {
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
        }
        quant(cb, l.DATTN, (uint32_t)(nb * q_rows));
        if (!l.is_q4_0) cvt(cb, (uint32_t)q_rows, (uint32_t)nb);
        proj(cb, l.w_o[i], l.ws_o[i], (uint32_t)E, (uint32_t)q_rows, l.DRES, (uint32_t)E);
        if (fuse_rq) {
            rms_q8(cb, l.DX, l.DXB, l.ffn_norm[i], (uint32_t)E, (uint32_t)nb, l.DRES);
        } else {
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
            if (!l.is_q4_0) cvt(cb, (uint32_t)E, (uint32_t)nb);
        }
        hold_bar = true;
        proj(cb, l.w_gate[i], l.ws_gate[i], (uint32_t)F, (uint32_t)E, l.DGU, (uint32_t)F);
        hold_bar = false;
        proj(cb, l.w_up[i], l.ws_up[i], (uint32_t)F, (uint32_t)E, l.DUP, (uint32_t)F);
        if (fuse_sq) {
            PC s{};
            s.u[0] = l.DGU;
            s.u[1] = l.DUP;
            s.u[2] = (uint32_t)(nb * F);
            s.u[3] = 0;
            s.u[4] = 0;
            s.u[5] = 0;
            s.u[6] = (uint32_t)F;
            disp(cb, p_swiglu_q8_, ((uint32_t)(nb * F) + 63u) / 64u, 1, s);
        } else {
            PC s{};
            s.u[0] = l.DGU;
            s.u[1] = l.DUP;
            s.u[2] = (uint32_t)F;
            s.u[3] = (uint32_t)F;
            s.u[4] = (uint32_t)F;
            disp(cb, p_swiglu_b_, (uint32_t)(nb * ((F + 255) / 256)), 1, s);
            quant(cb, l.DGU, (uint32_t)(nb * F));
            if (!l.is_q4_0) cvt(cb, (uint32_t)F, (uint32_t)nb);
        }
        proj(cb, l.w_down[i], l.ws_down[i], (uint32_t)E, (uint32_t)F, l.DRES, (uint32_t)E);
        if (!fuse_rq) {
            PC ad{};
            ad.u[0] = l.DX;
            ad.u[1] = l.DRES;
            ad.u[2] = (uint32_t)E;
            ad.u[3] = (uint32_t)E;
            ad.u[4] = (uint32_t)E;
            disp(cb, p_add_b_, (uint32_t)(nb * ((E + 255) / 256)), 1, ad);
        }
    }

    // Final norm + shared target lm_head. For Q5_K with row_base1, skip unused
    // row 0 (anchor) and skip monotonic softcap so dspark_conf_ is uncompressed.
    const bool skip_row0 = l.row_base1 && (head_fmt_ == 2);
    const uint32_t head_rows = skip_row0 ? (uint32_t)dspark_ndraft_ : (uint32_t)nb;
    const uint32_t head_dx = l.DX + (skip_row0 ? (uint32_t)E : 0u);
    const uint32_t head_dres = l.DRES + (skip_row0 ? (uint32_t)E : 0u);
    if (fuse_rq) {
        rms_q8(cb, head_dx, l.DXB, l.out_norm, (uint32_t)E, head_rows, head_dres);
    } else {
        rms(cb, head_dx, l.DXB, l.out_norm, (uint32_t)E, head_rows);
        quant(cb, l.DXB, head_rows * (uint32_t)E);
    }
    if (head_fmt_ == 2) {
        const bool r2 = head_rows <= 5u;
        const uint32_t gx = r2 ? (((uint32_t)V + 7u) / 8u) : (((uint32_t)V + 3u) / 4u);
        for (uint32_t t0 = 0; t0 < head_rows; t0 += 8u) {
            PC h{};
            h.u[0] = (uint32_t)(head_q_ / 16);
            h.u[1] = l.DLOGITS;
            h.u[2] = (uint32_t)E;
            h.u[3] = (uint32_t)V;
            h.u[4] = (uint32_t)V;
            h.u[5] = t0 | (head_rows << 16u) | (r2 ? 0x80000000u : 0u);
            h.u[6] = 0u; // leave draft logits unscaled (same argmax, preserves margin scale)
            h.u[7] = 0u;
            disp(cb, p_gemv_q5k_m_, gx, 1, h);
        }
    } else {
        PC h{};
        h.u[0] = (uint32_t)(head_q_ / 16);
        if (head_fmt_ == 4) {
            h.u[1] = (uint32_t)(head_s_ / 2);
            h.u[2] = l.DLOGITS;
            h.u[3] = (uint32_t)E;
            h.u[4] = (uint32_t)V;
            h.u[5] = (uint32_t)V;
            disp(cb, p_gemm_q6k_, ((uint32_t)V + 3) / 4, 1, h);
        } else if (head_fmt_ == 14) {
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
    logi("[dspark] graph: ctx window [%d/%d rows] + %d block layers, %d block rows (k=%d), "
         "proj=%s, rope=%s, sw=%d, row_base=%d, markov=%d",
         l.ctx_window, l.ctx_rows, L, nb, dspark_ndraft_,
         l.is_q4_0 ? "q4_0_m" : (x7 ? "f16_x7" : "gemm64"),
         l.rope_norm ? "norm" : "neox", l.sliding_window, (int)l.row_base1, (int)l.markov);
}

// ---------------------------------------------------------------------------
// H_ctx = enc.output_norm(fc(cat(planes))) from the capture staging.
// When dst_row == dspark_ctx_done_ (incremental decode), also projects CTXK/CTXV
// in the same command buffer submission to avoid a second submit+wait round-trip.
// ---------------------------------------------------------------------------
void Engine::dspark_ctx_features(int dst_row, int src_row, int nrows) {
    if (!dspark_ || nrows <= 0) return;
    if (dst_row == 0) dspark_ctx_done_ = 0;
    const int E = cfg.n_embd, planes = dspark_->planes();
    const int cols = planes * E;
    if (nrows <= 0 || nrows > 256 || src_row < 0 || src_row + nrows > kPrefillMax || dst_row < 0)
        fail("dspark_ctx_features: bad range dst=%d src=%d n=%d ctx_rows=%d", dst_row, src_row,
             nrows, dspark_l_.ctx_rows);
    if (dst_row >= dspark_l_.ctx_rows) return;
    if (dst_row + nrows > dspark_l_.ctx_rows) nrows = dspark_l_.ctx_rows - dst_row;

    const dspark::Layout& l = dspark_l_;
    const uint32_t src = act_off_.DSPARK_CAP + (uint32_t)src_row * (uint32_t)cols;
    const uint32_t dst = l.HCTX + (uint32_t)dst_row * (uint32_t)E;
    const bool also_kv = (dst_row > 0) && (dst_row == dspark_ctx_done_) &&
    (getenv("AULTRAI_DSPARK_NO_CTX_CACHE") == nullptr);

    uint32_t* dyn = (uint32_t*)dyn_.ptr;
    dyn[0] = (uint32_t)dst_row;
    dyn[4] = (uint32_t)nrows;
    vk.flush(dyn_);

    VkCommandBuffer cb = vk.begin(true);
    bool hold_bar = false;
    auto disp = [&](VkPipeline p, uint32_t gx, uint32_t gy, const PC& pc) {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0, nullptr);
        vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t)sizeof(PC), pc.u);
        vkCmdDispatch(cb, gx, gy, 1);
        if (!nobarrier_ && !hold_bar) vk.barrier(cb);
    };
    // Chunk quantize+fc to <= 64 rows so quantize's 1D grid stays <= 33280 (under Vulkan's 65535 limit).
    const int kCapChunk = 64;
    for (int r0 = 0; r0 < nrows; r0 += kCapChunk) {
        const int nr = std::min(kCapChunk, nrows - r0);
        const int nc = nr * cols;
        const uint32_t s_off = src + (uint32_t)r0 * (uint32_t)cols;
        const uint32_t d_off = dst + (uint32_t)r0 * (uint32_t)E;
        {
            PC q{};
            q.u[0] = s_off;
            q.u[3] = (uint32_t)nc;
            disp(p_quant_, (uint32_t)nc / 64u, 1, q);
        }
        if (l.is_q4_0) {
            for (int t0 = 0; t0 < nr; t0 += 8) {
                hold_bar = (t0 + 8 < nr);
                PC g{};
                g.u[0] = l.w_fc >> 3u;
                g.u[1] = l.ws_fc;
                g.u[2] = d_off;
                g.u[3] = (uint32_t)cols;
                g.u[4] = (uint32_t)E;
                g.u[5] = (uint32_t)E;
                g.u[6] = (uint32_t)t0;
                g.u[7] = (uint32_t)nr;
                disp(p_dflash_q4_0_m_, ((uint32_t)E + 15u) / 16u, 1, g);
            }
            hold_bar = false;
        } else {
            {
                PC c{};
                c.u[0] = 0;
                c.u[1] = (uint32_t)cols;
                disp(p_cvt_q8_f16_, (uint32_t)(((uint64_t)nc + 63) / 64), 1, c);
            }
            const bool x7 = p_dspark_f16x7_ != VK_NULL_HANDLE && nr <= 7 &&
                            getenv("AULTRAI_DSPARK_GEMM64") == nullptr;
            PC g{};
            g.u[0] = 0;
            g.u[1] = l.w_fc;
            g.u[2] = d_off;
            g.u[3] = (uint32_t)cols;
            g.u[4] = (uint32_t)E;
            g.u[5] = (uint32_t)E;
            if (x7) {
                g.u[6] = (uint32_t)nr;
                disp(p_dspark_f16x7_, ((uint32_t)E + 3u) / 4u, 1, g);
            } else {
                disp(p_gemm_f16_cm_, ((uint32_t)nr + 63u) / 64u, ((uint32_t)E + 63u) / 64u, g);
            }
        }
    }
    {
        PC r{};
        r.u[0] = dst;
        r.u[1] = dst;
        r.u[2] = l.enc_norm;
        r.u[3] = (uint32_t)E;
        r.u[4] = (uint32_t)nrows;
        float epsf = l.rms_eps;
        memcpy(&r.u[5], &epsf, 4);
        r.u[7] = 2u;
        disp(p_rms_, (uint32_t)nrows, 1, r);
    }

    if (also_kv) {
        const auto& info = dspark_->info();
        const int HD = cfg.head_dim;
        const int kv_rows = info.kv_heads * HD;
        const int L = info.layers;
        const float epsf = l.rms_eps;
        VkPipeline rope_p = l.rope_norm ? p_rope_norm_b_ : p_rope_b_;
        if (!l.ctx_norm) {
            PC q{};
            q.u[0] = dst;
            q.u[3] = (uint32_t)(nrows * E);
            disp(p_quant_, (uint32_t)(nrows * E) / 64u, 1, q);
            if (!l.is_q4_0) {
                PC c{};
                c.u[0] = 0;
                c.u[1] = (uint32_t)E;
                disp(p_cvt_q8_f16_, (uint32_t)(((uint64_t)nrows * E + 63) / 64), 1, c);
            }
        }
        for (int i = 0; i < L; i++) {
            const uint32_t kdst = l.CTXK + (uint32_t)i * l.ctx_layer +
                                            (uint32_t)dst_row * (uint32_t)kv_rows;
            const uint32_t vdst = l.CTXV + (uint32_t)i * l.ctx_layer +
                                            (uint32_t)dst_row * (uint32_t)kv_rows;
            if (l.ctx_norm) {
                PC r{};
                r.u[0] = dst;
                r.u[1] = l.HCTXN + (uint32_t)dst_row * (uint32_t)E;
                r.u[2] = l.attn_norm[i];
                r.u[3] = (uint32_t)E;
                r.u[4] = (uint32_t)nrows;
                memcpy(&r.u[5], &epsf, 4);
                disp(p_rms_, (uint32_t)nrows, 1, r);
                PC q{};
                q.u[0] = r.u[1];
                q.u[3] = (uint32_t)(nrows * E);
                disp(p_quant_, (uint32_t)(nrows * E) / 64u, 1, q);
                if (!l.is_q4_0) {
                    PC c{};
                    c.u[0] = 0;
                    c.u[1] = (uint32_t)E;
                    disp(p_cvt_q8_f16_, (uint32_t)(((uint64_t)nrows * E + 63) / 64), 1, c);
                }
            }
            if (l.is_q4_0) {
                for (int t0 = 0; t0 < nrows; t0 += 8) {
                    const bool last = (t0 + 8 >= nrows);
                    hold_bar = true;
                    PC g{};
                    g.u[0] = l.w_k[i] >> 3u;
                    g.u[1] = l.ws_k[i];
                    g.u[2] = kdst;
                    g.u[3] = (uint32_t)E;
                    g.u[4] = (uint32_t)kv_rows;
                    g.u[5] = (uint32_t)kv_rows;
                    g.u[6] = (uint32_t)t0;
                    g.u[7] = (uint32_t)nrows;
                    disp(p_dflash_q4_0_m_, ((uint32_t)kv_rows + 15u) / 16u, 1, g);
                    hold_bar = !last;
                    g.u[0] = l.w_v[i] >> 3u;
                    g.u[1] = l.ws_v[i];
                    g.u[2] = vdst;
                    disp(p_dflash_q4_0_m_, ((uint32_t)kv_rows + 15u) / 16u, 1, g);
                }
                hold_bar = false;
            } else {
                hold_bar = true;
                PC g{};
                g.u[0] = 0;
                g.u[1] = l.w_k[i];
                g.u[2] = kdst;
                g.u[3] = (uint32_t)E;
                g.u[4] = (uint32_t)kv_rows;
                g.u[5] = (uint32_t)kv_rows;
                disp(p_gemm_f16_cm_, ((uint32_t)nrows + 63u) / 64u, ((uint32_t)kv_rows + 63u) / 64u, g);
                hold_bar = false;
                g.u[1] = l.w_v[i];
                g.u[2] = vdst;
                disp(p_gemm_f16_cm_, ((uint32_t)nrows + 63u) / 64u, ((uint32_t)kv_rows + 63u) / 64u, g);
            }
            if (l.ctx_knorm) {
                PC r{};
                r.u[0] = kdst;
                r.u[1] = kdst;
                r.u[2] = l.k_norm[i];
                r.u[3] = (uint32_t)HD;
                r.u[4] = (uint32_t)info.kv_heads;
                memcpy(&r.u[5], &epsf, 4);
                r.u[6] = (uint32_t)kv_rows;
                r.u[7] = 0;
                disp(p_rms_heads_, (uint32_t)(nrows * info.kv_heads), 1, r);
            }
            if (l.ctx_rope) {
                PC r{};
                r.u[0] = kdst;
                r.u[1] = 0;
                r.u[2] = (uint32_t)info.kv_heads;
                r.u[3] = 0;
                r.u[4] = (uint32_t)HD;
                r.u[5] = invfreq_off_;
                r.u[6] = (uint32_t)kv_rows;
                r.u[7] = (uint32_t)cfg.n_rot;
                disp(rope_p, (uint32_t)(nrows * info.kv_heads), 1, r);
            }
        }
        dspark_ctx_done_ = dst_row + nrows;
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
// One draft block. Writes dspark_ndraft_ proposed tokens into out[].
// ---------------------------------------------------------------------------
int Engine::dspark_draft_block(int32_t anchor, int32_t* out) {
    if (!dspark_ || cmd_dspark_blk_ == VK_NULL_HANDLE || !out) return 0;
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
    const int nd = std::max(1, dspark_ndraft_);
    const int nb = dspark_l_.row_base1 ? (nd + 1) : nd;

    if (dspark_l_.row0_hctx) {
        const uint64_t off = (uint64_t)(dspark_l_.HCTX + dspark_pos_anchor_ * E) * 4;
        vk.invalidate_range(act_, off, (uint64_t)E * 4);
        memcpy((float*)act_.ptr + dspark_l_.DX,
               (const float*)act_.ptr + dspark_l_.HCTX + (size_t)dspark_pos_anchor_ * (size_t)E,
               (size_t)E * 4);
    } else {
        embed_to(anchor, dspark_l_.DX);
    }
    for (int i = 1; i < nb; i++)
        embed_to(mask, dspark_l_.DX + (uint32_t)i * (uint32_t)E);
    vk.flush_range(act_, (uint64_t)dspark_l_.DX * 4, (uint64_t)nb * E * 4);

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
        logi("[dspark] draft: embed %.2f, ctx %.2f, block %.2f ms (nb=%d)", t_ctx - t_emb,
             t_blk - t_ctx, now_ms() - t_blk, nb);

    const int V = cfg.n_vocab;
    const bool skip_row0 = dspark_l_.row_base1 && (head_fmt_ == 2);
    const int n_lg = skip_row0 ? nd : nb;
    vk.invalidate_range(act_, (uint64_t)dspark_l_.DLOGITS * 4,
                        (uint64_t)n_lg * (uint64_t)V * 4);
    const float* lg = (const float*)act_.ptr + dspark_l_.DLOGITS;
    const int base = (dspark_l_.row_base1 && !skip_row0) ? 1 : 0;

    if (dspark_l_.markov) {
        dspark_sample_block(lg + (size_t)base * (size_t)V, anchor, out, 0.0f);
        return nd;
    }

    float margins[dspark::kMaxDraftRows] = {0};
    for (int k = 0; k < nd; k++) {
        const float* row = lg + (size_t)(base + k) * (size_t)V;
        int best = 0;
        float bv = row[0], sv = -3.0e38f;
        for (int v = 1; v < V; v++) {
            const float x = row[v];
            if (x > bv) {
                sv = bv;
                bv = x;
                best = v;
            } else if (x > sv) {
                sv = x;
            }
        }
        out[k] = best;
        margins[k] = bv - sv;
    }
    float csum = 0.0f;
    for (int k = 2; k < nd; k++) csum += margins[k];
    dspark_conf_ = (nd > 2) ? csum / (float)(nd - 2) : margins[nd - 1];
    dspark_markov_ms_ = 0.0;
    return nd;
}

// ---------------------------------------------------------------------------
// AULTRAI_DSPARK_AGREE: fixed prompt set, greedy, compare the draft's nd
// predictions with the token the target actually produced.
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
    const int ND = std::max(1, std::min(dspark_ndraft_, dspark::kMaxDraftRows));
    int N = 64;
    if (const char* ne = getenv("AULTRAI_DSPARK_AGREE_N")) {
        N = atoi(ne);
        if (N < ND + 2) N = ND + 2;
    }

    const float saved_rep = repeat_penalty_, saved_pre = presence_penalty_,
    saved_frq = frequency_penalty_;
    repeat_penalty_ = 1.0f;
    presence_penalty_ = frequency_penalty_ = 0.0f;
    double blk_ms = 0, markov_ms = 0;
    int blk_n = 0;
    int agree[dspark::kMaxDraftRows + 1] = {0}, tot[dspark::kMaxDraftRows + 1] = {0};
    long pref_acc = 0, pref_steps = 0;
    long lk_acc = 0, lk_steps = 0, lk_trig = 0;
    long cb_acc = 0, cb_steps = 0;
    long pfx[dspark::kMaxDraftRows + 1] = {0};
    long gen_tokens = 0;

    for (int pi = 0; pi < NP; pi++) {
        std::vector<int32_t> prompt = tok.encode(kPrompts[pi]);
        if (prompt.empty()) continue;
        if ((int)prompt.size() > prefill_chunk_) prompt.resize((size_t)prefill_chunk_);
        const int P = (int)prompt.size();
        reset();
        dspark_ctx_done_ = 0;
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
            pred_at.emplace_back((size_t)ND, -1);
            const double t0 = now_ms();
            dspark_draft_block(a, pred_at.back().data());
            blk_ms += now_ms() - t0;
            markov_ms += dspark_markov_ms_;
            blk_n++;
        };

        int32_t g = sample(0.0f, 0, 1.0f, rng);
        for (int step = 0; step < N; step++) {
            gen.push_back(g);
            if (step + 1 < N) {
                dspark_pos_anchor_ = P + step;
                dspark_n_ctx_ = P + step + 1 - (dspark_l_.ctx_excl ? 1 : 0);
                run_block(g);
                ingest(g, true);
                dspark_ctx_features(P + step, 0, 1);
                g = sample(0.0f, 0, 1.0f, rng);
            }
        }
        gen_tokens += (long)gen.size();

        int pa = 0, pst = 0, lpa = 0, lpst = 0, ltrig = 0, cpa = 0, cpst = 0;
        for (size_t a = 0; a < pred_at.size(); a++) {
            for (int k = 0; k < ND; k++) {
                const size_t t = a + 1u + (size_t)k;
                if (t >= gen.size()) break;
                tot[k + 1]++;
                if (pred_at[a][(size_t)k] == gen[t]) agree[k + 1]++;
            }
            if (a + (size_t)ND < gen.size()) {
                int acc = 0;
                for (int k = 0; k < ND; k++)
                    if (pred_at[a][(size_t)k] == gen[a + 1u + (size_t)k]) acc++;
                    else break;
                pref_acc += acc;
                pref_steps++;
                pa += acc;
                pst++;
                for (int k = 1; k <= ND; k++) pfx[k] += std::min(acc, k);

                std::vector<int32_t> hist(prompt);
                hist.insert(hist.end(), gen.begin(), gen.begin() + (long)(a + 1));
                int32_t lk[dspark::kMaxDraftRows];
                dspark::LookupResult lr;
                const int lc = dspark::lookup_propose(hist, ND, dspark::kLookupMin, lk, &lr);
                int lacc = 0;
                for (int k = 0; k < lc; k++)
                    if (lk[k] == gen[a + 1u + (size_t)k]) lacc++;
                    else break;
                lpa += lacc;
                lpst++;
                if (lc > 0) ltrig++;
                const bool use_lk = lc >= 2 || (lc >= 1 && lk[0] == pred_at[a][0]);
                int cacc = 0;
                for (int k = 0; k < ND; k++) {
                    const int32_t p = (use_lk && k < lc) ? lk[k] : pred_at[a][(size_t)k];
                    if (p == gen[a + 1u + (size_t)k]) cacc++;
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
    for (int k = 1; k <= ND; k++) {
        atot += tot[k];
        aok += agree[k];
        logi("[dspark] agree position %d: %.3f (%d/%d)", k,
             tot[k] ? (double)agree[k] / tot[k] : 0.0, agree[k], tot[k]);
    }
    logi("[dspark] agree mean: %.3f (%d/%d) on %d tokens x %d prompts, ctx %d, layers [%s]",
         atot ? (double)aok / atot : 0.0, aok, atot, (int)gen_tokens, NP, cfg.ctx,
         dspark_->layers_overridden() ? "override" : "metadata");
    logi("[dspark] prefix accept: %.2f/%d (%.3f), emitted/step %.2f on %ld anchors",
         pref_steps ? (double)pref_acc / pref_steps : 0.0, ND,
         pref_steps ? (double)pref_acc / pref_steps / (double)ND : 0.0,
         pref_steps ? 1.0 + (double)pref_acc / pref_steps : 1.0, pref_steps);
    if (pref_steps) {
        char buf[256];
        int p = snprintf(buf, sizeof buf, "[dspark] prefix by k:");
        for (int k = 1; k <= ND; k++)
            p += snprintf(buf + p, sizeof buf - (size_t)p, " k%d %.2f", k,
                          (double)pfx[k] / pref_steps);
        logi("%s (emitted/step = accept+1)", buf);
    }
    logi("[dspark] lookup: trig %ld/%ld, prefix %.2f/%d; combined %.2f/%d -> emitted/step %.2f",
         lk_trig, lk_steps, lk_steps ? (double)lk_acc / lk_steps : 0.0, ND,
         cb_steps ? (double)cb_acc / cb_steps : 0.0, ND,
         cb_steps ? 1.0 + (double)cb_acc / cb_steps : 1.0);
    if (blk_n)
        logi("[dspark] block: %.2f ms/round (markov %.2f ms), markov=%d, %d rounds",
             blk_ms / blk_n, markov_ms / blk_n, (int)dspark_l_.markov, blk_n);
}

} // namespace aul
