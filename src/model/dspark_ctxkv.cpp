// DSpark / DFlash context K/V cache projection (incremental per new rows).
#include "model.h"
#include "model/internal.h"
#include "model/dspark_graph.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace aul {

void Engine::dspark_ctx_project(int base, int nrows) {
    if (!dspark_ || nrows <= 0) return;
    const int rows_max = dspark_l_.ctx_rows;
    if (base < 0 || base >= rows_max) return;
    if (nrows > rows_max - base) nrows = rows_max - base;
    const dspark::Layout& l = dspark_l_;
    const int E = cfg.n_embd, HD = cfg.head_dim;
    const auto& info = dspark_->info();
    const int kv_rows = info.kv_heads * HD;
    const int L = info.layers;
    const int kChunk = 256;
    const float epsf = l.rms_eps;
    bool hold_bar = false;

    auto disp = [&](VkCommandBuffer cb, VkPipeline p, uint32_t gx, uint32_t gy, const PC& pc) {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0,
                                nullptr);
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
    auto proj_ctx = [&](VkCommandBuffer cb, uint32_t woff, uint32_t wsoff, uint32_t rows,
                        uint32_t cols, uint32_t out, uint32_t ostride, uint32_t mrows) {
        if (l.is_q4_0) {
            const bool saved = hold_bar;
            for (uint32_t t0 = 0; t0 < mrows; t0 += 8u) {
                hold_bar = saved || (t0 + 8u < mrows);
                PC g{};
                g.u[0] = woff >> 3u;
                g.u[1] = wsoff;
                g.u[2] = out;
                g.u[3] = cols;
                g.u[4] = rows;
                g.u[5] = ostride;
                g.u[6] = t0;
                g.u[7] = mrows;
                disp(cb, p_dflash_q4_0_m_, (rows + 15u) / 16u, 1, g);
            }
            hold_bar = saved;
            return;
        }
        if (p_dspark_f16x7_ != VK_NULL_HANDLE && mrows <= 7u &&
            getenv("AULTRAI_DSPARK_GEMM64") == nullptr) {
            PC g{};
            g.u[0] = 0;
            g.u[1] = woff;
            g.u[2] = out;
            g.u[3] = cols;
            g.u[4] = rows;
            g.u[5] = ostride;
            g.u[6] = mrows;
            disp(cb, p_dspark_f16x7_, (rows + 3u) / 4u, 1, g);
            return;
        }
        PC g{};
        g.u[0] = 0;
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

    VkPipeline rope_p = l.rope_norm ? p_rope_norm_b_ : p_rope_b_;

    for (int off = 0; off < nrows; off += kChunk) {
        const int n = std::min(kChunk, nrows - off);
        const int row0 = base + off;
        uint32_t* dyn = (uint32_t*)dyn_.ptr;
        dyn[0] = (uint32_t)row0;
        dyn[4] = (uint32_t)n;
        vk.flush(dyn_);

        VkCommandBuffer cb = vk.begin(true);
        if (!l.ctx_norm) {
            quant(cb, l.HCTX + (uint32_t)row0 * (uint32_t)E, (uint32_t)(n * E));
            if (!l.is_q4_0) cvt(cb, (uint32_t)E, (uint32_t)n);
        }
        for (int i = 0; i < L; i++) {
            const uint32_t kdst = l.CTXK + (uint32_t)i * l.ctx_layer +
                                            (uint32_t)row0 * (uint32_t)kv_rows;
            const uint32_t vdst = l.CTXV + (uint32_t)i * l.ctx_layer +
                                            (uint32_t)row0 * (uint32_t)kv_rows;
            if (l.ctx_norm) {
                rms(cb, l.HCTX + (uint32_t)row0 * (uint32_t)E,
                    l.HCTXN + (uint32_t)row0 * (uint32_t)E, l.attn_norm[i], (uint32_t)E,
                    (uint32_t)n);
                quant(cb, l.HCTXN + (uint32_t)row0 * (uint32_t)E, (uint32_t)(n * E));
                if (!l.is_q4_0) cvt(cb, (uint32_t)E, (uint32_t)n);
            }
            hold_bar = true;
            proj_ctx(cb, l.w_k[i], l.ws_k[i], (uint32_t)kv_rows, (uint32_t)E, kdst,
                     (uint32_t)kv_rows, (uint32_t)n);
            hold_bar = false;
            proj_ctx(cb, l.w_v[i], l.ws_v[i], (uint32_t)kv_rows, (uint32_t)E, vdst,
                     (uint32_t)kv_rows, (uint32_t)n);
            if (l.ctx_knorm)
                rms_heads(cb, kdst, 0, (uint32_t)info.kv_heads, (uint32_t)n, l.k_norm[i],
                          (uint32_t)kv_rows);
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
                disp(cb, rope_p, (uint32_t)n * (uint32_t)info.kv_heads, 1, r);
            }
        }
        vk.end(cb);
        vk.submit(cb);
        vk.wait();
        vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cb);
    }
    if (getenv("AULTRAI_DSPARK_TIME"))
        logi("[dspark] ctx cache: projected rows [%d, %d) in %d-row chunks", base, base + nrows,
             kChunk);
}

} // namespace aul
