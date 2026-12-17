// Batched prefill graph (M = kPrefillMax rows, dyn[4] runtime rows).
#include "model.h"
#include "model/internal.h"
#include "model/node_samples.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace aul {
void Engine::build_prefill_graph(bool with_head, int mrows, VkCommandBuffer* dst) {
    if (caps_.inkling) {
        // M1 prefill is token-by-token ingest() through the decode graph.
        return;
    }
    const int E = cfg.n_embd, F = cfg.n_ff, HD = cfg.head_dim;
    const int q_rows = cfg.n_heads * HD, k_rows = cfg.n_kv_heads * HD;
    const bool q35 = caps_.hybrid;
    const int qkv_rows = q35 ? (2 * q_rows + 2 * k_rows) : (q_rows + 2 * k_rows);
    const int ssm_ch = q35 ? (2 * cfg.ssm_group * cfg.ssm_state + cfg.ssm_dt_rank * cfg.ssm_state) : 0;
    // Granite's explicit QK scale: 0 bits means "use 1/sqrt(head_dim)" in the
    // kernels, so every other arch is unchanged.
    uint32_t attn_scale_bits = 0;
    if (cfg.attn_scale > 0.0f) memcpy(&attn_scale_bits, &cfg.attn_scale, 4);
    // mrows: -1 = decode (M=1), -2 = normal prefill chunk (M=prefill_chunk_),
    // -3 = MTP prompt KV prime for a prefill chunk (M=prefill_chunk_),
    // -4 = the same prime for a short prompt (M=32),
    // >0 = spec verify pass with that many rows. 0 (legacy) = kPrefillMax.
    const int M = mrows == -1   ? 1
                  : mrows == -2 ? prefill_chunk_
                  : mrows == -3 ? prefill_chunk_
                  : mrows == -4 ? 32
                                : (mrows > 0 ? mrows : kPrefillMax);
    const bool saved_narrow = narrow_gemm_;
    narrow_gemm_ = (mrows == 2);
    logi("[dbg] build_prefill_graph with_head=%d mrows=%d M=%d", (int)with_head, mrows, M);
    // Debug bisection gates (timing only - the output is garbage while set). The
    // prefill gap vs the external reference needs a cost split by subsystem before anyone
    // touches a kernel. Pairs with the existing AULTRAI_SKIP_MOE.
    const bool skip_ssm = getenv("AULTRAI_SKIP_SSM") != nullptr;
    const bool skip_attn = getenv("AULTRAI_SKIP_ATTN") != nullptr;
    const bool skip_quant = getenv("AULTRAI_SKIP_QUANT") != nullptr;
    // finer timing gates (output garbage): SSMSCAN/SSM_AUX split the scan vs the
    // prep/conv/norm; SSM_GEMM skips the 5 dense ssm gemms (standalone bench_gemv
    // hits 64 GB/s on identical paths vs ~30 in-graph, measured 2026-10-31).
    const bool skip_ssm_scan = getenv("AULTRAI_SKIP_SSMSCAN") != nullptr;
    const bool skip_ssm_aux = getenv("AULTRAI_SKIP_SSM_AUX") != nullptr;
    const bool skip_ssm_gemm = getenv("AULTRAI_SKIP_SSM_GEMM") != nullptr;
    // NODE-qkv/wo/attn_gate: M=1 row-GEMV arms + q|k select + gate epilogue.
    // Default ON since the 2026-12-11 clean run; AULTRAI_NO_Q8_GEMV_S3 reverts.
    const bool s3 = getenv("AULTRAI_NO_Q8_GEMV_S3") == nullptr;

    if (getenv("AULTRAI_CHECK_GRAPH")) graph_used_.clear();
    VkCommandBuffer cb = vk.begin(false);
    if (dst) *dst = cb;
    else if (mrows > 0) cmd_verify_ = cb;
    else if (mrows == -1) (with_head ? cmd_dec_ : cmd_dec_nohead_) = cb;
    else if (with_head) cmd_pre_ = cb; else cmd_pre_nohead_ = cb;
    prof_idx_ = 0;
    prof_labels_.clear();
    if (profile_) vkCmdResetQueryPool(cb, vk.qpool, 0, 8192);

    bool prof_l0 = profile_;
    int ndisp = 0;                                // capture-time dispatch counter
    const bool cap_on = ns_ && mrows == -1 && with_head; // NODE-SAMPLES (decode+head only)
    int cap_layer = -1;
    // Sibling barrier elision: consecutive GEMVs that only read the same aq_/asc_
    // and write disjoint act_ ranges need one barrier per group, not one each.
    const bool allow_sib = getenv("AULTRAI_NO_SIBLING_NOBAR") == nullptr;
    bool hold_barrier = false;
    // Track whether af16_ already holds the exact Q8-rounded FP16 of current aq_/asc_.
    bool af16_fresh = false;
    uint32_t af16_cols = 0;
    auto dispatch_l = [&](VkPipeline p, uint32_t gx, const PC& pc, const char* label) {
        if (cap_on) ns_->pre(cb, p, gx, 1, 1, pc, label, cap_layer);
        ndisp++;
        bool rec = prof_l0 && (prof_idx_ + 2 <= 8190);
        if (rec)
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk.qpool, prof_idx_);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0, nullptr);
        vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t)sizeof(PC), pc.u);
        vkCmdDispatch(cb, gx, 1, 1);
        if (rec) {
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk.qpool, prof_idx_ + 1);
            prof_labels_.push_back(label);
            prof_idx_ += 2;
        }
        if (!nobarrier_ && !hold_barrier) vk.barrier(cb);
        if (cap_on) ns_->post(cb, p, gx, 1, 1, pc, label, cap_layer);
    };
    auto dispatch = [&](VkPipeline p, uint32_t gx, const PC& pc, const char* label) {
        dispatch_l(p, gx, pc, label);
    };
    // 2-D grid variant (MoE kernels dispatch one workgroup per expert/token)
    auto dispatch2 = [&](VkPipeline p, uint32_t gx, uint32_t gy, const PC& pc, const char* label) {
        if (cap_on) ns_->pre(cb, p, gx, gy, 1, pc, label, cap_layer);
        ndisp++;
        bool rec = prof_l0 && (prof_idx_ + 2 <= 8190);
        if (rec)
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk.qpool, prof_idx_);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0, nullptr);
        vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t)sizeof(PC), pc.u);
        vkCmdDispatch(cb, gx, gy, 1);
        if (rec) {
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk.qpool, prof_idx_ + 1);
            prof_labels_.push_back(label);
            prof_idx_ += 2;
        }
        if (!nobarrier_ && !hold_barrier) vk.barrier(cb);
        if (cap_on) ns_->post(cb, p, gx, gy, 1, pc, label, cap_layer);
    };
    // 3-D grid variant: MoE coopmat kernels split an expert's token list over z
    // (one 16-token block per workgroup) so hot experts run in parallel - see
    // moe_gemm_q4k_cm / moe_gemm_q6k_cm header comments.
    auto dispatch3 = [&](VkPipeline p, uint32_t gx, uint32_t gy, uint32_t gz, const PC& pc,
                         const char* label) {
        if (cap_on) ns_->pre(cb, p, gx, gy, gz, pc, label, cap_layer);
        ndisp++;
        bool rec = prof_l0 && (prof_idx_ + 2 <= 8190);
        if (rec)
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk.qpool, prof_idx_);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0, nullptr);
        vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t)sizeof(PC), pc.u);
        vkCmdDispatch(cb, gx, gy, gz);
        if (rec) {
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk.qpool, prof_idx_ + 1);
            prof_labels_.push_back(label);
            prof_idx_ += 2;
        }
        if (!nobarrier_ && !hold_barrier) vk.barrier(cb);
        if (cap_on) ns_->post(cb, p, gx, gy, gz, pc, label, cap_layer);
    };
    auto rmsnorm = [&](uint32_t in_off, uint32_t out_off, uint32_t w_off, uint32_t n) {
        PC pc{};
        pc.u[0] = in_off;
        pc.u[1] = out_off;
        pc.u[2] = w_off;
        pc.u[3] = n;
        pc.u[4] = (uint32_t)M;
        memcpy(&pc.u[5], &cfg.rms_eps, 4);
        pc.u[7] = (M > 1) ? 2u : 0u; // clamp rows to dyn[4] & 4-subgroup parallel
        dispatch(p_rms_, (uint32_t)M, pc, "pre rmsnorm");
    };
    // Same shader with an explicit epsilon (Muse's post-attention/post-FFN norms
    // use post_norm_eps, not the layer-norm epsilon).
    auto rmsnorm_eps = [&](uint32_t in_off, uint32_t out_off, uint32_t w_off, uint32_t n,
                           float eps) {
        PC pc{};
        pc.u[0] = in_off;
        pc.u[1] = out_off;
        pc.u[2] = w_off;
        pc.u[3] = n;
        pc.u[4] = (uint32_t)M;
        memcpy(&pc.u[5], &eps, 4);
        pc.u[7] = (M > 1) ? 2u : 0u;
        dispatch(p_rms_, (uint32_t)M, pc, "pre post_rmsnorm");
    };
    auto quantize = [&](uint32_t src_off, uint32_t n, uint32_t row_len = 0u,
                        bool write_f16 = false, uint32_t gate_off = 0u) {
        if (skip_quant) return; // AULTRAI_SKIP_QUANT: timing gate (stale aq_)
        af16_fresh = false;
        PC pc{};
        pc.u[0] = src_off;
        pc.u[1] = 0;
        pc.u[2] = 0;
        pc.u[3] = n;
        pc.u[4] = 0; // block sums always go to asum[0]
        pc.u[5] = row_len;
        pc.u[6] = write_f16 ? 1u : 0u;
        pc.u[7] = gate_off;
        dispatch(p_quant_, n / 64, pc, "pre quantize");
        if (write_f16 && row_len != 0u) {
            af16_fresh = true;
            af16_cols = row_len;
        }
    };
    auto cm_ok = [&](uint32_t n_rows, uint32_t cols) {
        // The dequantized weights must fit the FP16 scratch and the row count must
        // be a multiple of the coopmat tile (64).
        return coopmat_ && !getenv("AULTRAI_NO_CM") && M >= 64 && (n_rows % 64) == 0 &&
               (uint64_t)n_rows * (uint64_t)cols <= (64ull << 19);
    };
    static const char* fuse_env_top = getenv("AULTRAI_PREFILL_FUSE");
    static const bool fuse_q8w_top = !(fuse_env_top && fuse_env_top[0] == '0');
    static const bool no_cm_env = getenv("AULTRAI_NO_CM") != nullptr;
    static const bool no_fused_cm = getenv("AULTRAI_NO_FUSED_CM") != nullptr;
    auto is_fused_cm = [&](int fmt, uint32_t n_rows, uint32_t cols, bool force_i8 = false) {
        if (force_i8 || !coopmat_ || no_cm_env || (n_rows % 16u) != 0u) return false;
        if (fmt == 0)
            return M >= 16 && fuse_q8w_top && (n_rows % 64u) == 0u && (cols % 32u) == 0u &&
                   (mrows == -2 || mrows == 0 || mrows == 32) &&
                   p_gemm_f16_cm_q8w_ != VK_NULL_HANDLE;
        if (no_fused_cm || (cols % 256u) != 0u) return false;
        if (fmt == 4)  return M >= 16 && p_gemm_f16_cm_q6k_ != VK_NULL_HANDLE;
        if (M < 16) return false;
        if (fmt == 14) return p_gemm_f16_cm_iq2xxs_c66_ != VK_NULL_HANDLE;
        if (fmt == 1)  return p_gemm_f16_cm_q4k_ != VK_NULL_HANDLE;
        if (fmt == 10) return p_gemm_f16_cm_q2k_ != VK_NULL_HANDLE;
        return false;
    };
    auto cm_activations = [&](uint32_t cols) {
        if (af16_fresh && af16_cols == cols) return;
        PC c{};
        c.u[0] = 0; // dst f16 offset
        c.u[1] = cols;
        dispatch(p_cvt_q8_f16_, (uint32_t)(((uint64_t)M * cols + 63) / 64), c, "pre cvt f16");
        af16_fresh = true;
        af16_cols = cols;
    };
    auto cm_gemm = [&](uint32_t n_rows, uint32_t cols, uint32_t out_off, uint32_t ostride,
                       const char* label) {
        static const bool log_shapes = getenv("AULTRAI_LOG_CM_SHAPES") != nullptr;
        char slabel[64];
        if (log_shapes) {
            snprintf(slabel, sizeof(slabel), "pre gemm cm %ux%u", n_rows, cols);
            label = slabel;
        }
        PC g{};
        g.u[0] = 0; // activations at f16 offset 0
        g.u[1] = 0; // weights at f16 offset 0
        g.u[2] = out_off;
        g.u[3] = cols;
        g.u[4] = n_rows;
        g.u[5] = ostride;
        // BM128 arm (AULTRAI_F16_BM128): same PC, half the weight re-passes.
        // D3' tile arms take priority: BN=128 halves A re-reads and per-tile
        // overhead; BK=64 halves the K barriers. Both keep BN=64/BM=64 numerics.
        // D3' tile arms take priority: v16 = 16-byte contiguous staging loads
        // (the big win: fewer load instructions + full coalescing), bn128v16 =
        // same + BN=128 for the large shapes. Auto rule from the production
        // shape matrix: BN=128 only when K>=1024 and N>=2048 (at N=512 or
        // K=512 the extra accumulators/row tile lose occupancy).
        static const char* dt = getenv("AULTRAI_DENSE_TILE");
        static const bool tile_auto = !dt || !strcmp(dt, "auto");
        // Auto rule (measured on the five production shapes): BN=128 only for
        // N>=2048 and K>=1024; v16 staging only for K>=1024 (at K=512 the
        // model regressed 15.1 -> 18.6 ms, so the plain tile wins there).
        const bool use_bn128v16 = p_gemm_f16_cm_bn128v16_ != VK_NULL_HANDLE &&
                                  (n_rows % 128) == 0 && (cols & 7u) == 0u &&
                                  (!tile_auto || (n_rows >= 2048u && cols >= 1024u));
        const bool use_v16 = p_gemm_f16_cm_v16_ != VK_NULL_HANDLE && (cols & 7u) == 0u &&
                             (!tile_auto || cols >= 1024u);
        if (use_bn128v16)
            dispatch2(p_gemm_f16_cm_bn128v16_, (uint32_t)((M + 63) / 64), n_rows / 128, g, label);
        else if (p_gemm_f16_cm_bn128_ != VK_NULL_HANDLE && (n_rows % 128) == 0)
            dispatch2(p_gemm_f16_cm_bn128_, (uint32_t)((M + 63) / 64), n_rows / 128, g, label);
        else if (use_v16)
            dispatch2(p_gemm_f16_cm_v16_, (uint32_t)((M + 63) / 64), (n_rows + 63) / 64, g, label);
        else if (p_gemm_f16_cm_bk64_ != VK_NULL_HANDLE)
            dispatch2(p_gemm_f16_cm_bk64_, (uint32_t)((M + 63) / 64), (n_rows + 63) / 64, g, label);
        else if (p_gemm_f16_cm128_ != VK_NULL_HANDLE)
            dispatch2(p_gemm_f16_cm128_, (uint32_t)((M + 127) / 128), (n_rows + 63) / 64, g, label);
        else
            dispatch2(p_gemm_f16_cm_, (uint32_t)((M + 63) / 64), (n_rows + 63) / 64, g, label);
    };
    auto gemm = [&](uint64_t wq_off, uint64_t ws_off, uint32_t n_rows, uint32_t cols,
                    uint32_t out_off, uint32_t ostride, const char* label, int fmt,
                    bool force_i8 = false) {
        // AULTRAI_DEC_GEMV (A/B, default off): the M=1 decode graph spends its
        // weight-streaming in gemm_pipe kernels at ~29 GB/s (SSM block 23.5 ms of
        // 44.6/token at 690 MB, measured dec_budget 2026-10-31), while the legacy
        // seq graph's gemv_pipe path reached 43 GB/s (34.9 ms/tok). The MoE fix
        // stays on the batch graph (T-071); this only swaps the DENSE gemms whose
        // output is contiguous (ostride == n_rows), keeping batch numerics for
        // router/attn/interleaved writes.
        // DEC_GEMV default ON since 2026-11-02: decode A/B +8.4 % (4/4 rounds,
        // base spread 0.3 %), same generated text at temp 0 and same logits
        // band as the batch-graph dense path. AULTRAI_NO_DEC_GEMV=1 restores
        // the old batch-graph dense GEMVs.
        static const bool dec_gemv = !getenv("AULTRAI_NO_DEC_GEMV");
        // Env is constant for the process and this lambda runs hundreds of times
        // per graph build; cache the hot switches once.
        static const bool no_gemv_m = getenv("AULTRAI_NO_GEMV_M") != nullptr;
        static const bool no_q8_gemv = getenv("AULTRAI_NO_Q8_GEMV") != nullptr;
        static const bool no_q8_n16 = getenv("AULTRAI_NO_Q8_N16") != nullptr;
        // AULTRAI_Q4_SHEXP_GEMV (default off): Qwen4's shared expert is forced
        // onto the int8 GEMM because the f16/coopmat path is not bit-compatible,
        // but the int8 M=1 GEMV is bit-identical to the decode gv. Allow that
        // GEMV at M=1 only; M>=2 and prefill keep the int8 GEMM. A value of 0
        // is the same as unset (old condition).
        static const char* shexp_gemv_env = getenv("AULTRAI_Q4_SHEXP_GEMV");
        static const bool shexp_gemv =
            shexp_gemv_env && shexp_gemv_env[0] == '1' && shexp_gemv_env[1] == 0;
        // AULTRAI_M1_ROWGEMV (default ON since 2026-12-10). At M == 1 there is
        // exactly one output token row, so a per-token stride wider than n_rows
        // (the fused qkv slice, ostride = qkv_rows != q_rows) is irrelevant:
        // every row-GEMV body writes act[out_off .. out_off + n_rows), a
        // contiguous row region (gemm_q8_0.comp OUT uses ostride only as the
        // between-token stride; gemv_q4k_r8.comp writes act[out_off + row]). The
        // old gate `ostride == n_rows` therefore only rejected a correct arm and
        // bound the 32-token prefill tile to the q slice. Taken regardless of
        // ostride for fmt 0 and fmt >= 1, and the fmt 0 arm no longer requires
        // caps_.qwen4. Measured 2026-12-10: decode -4.0 % (our file), -3.6 %
        // (official file), prefill unchanged. AULTRAI_M1_ROWGEMV=0 restores the
        // old dispatch (byte-identical). The flag is logged once.
        static const char* m1_rowgemv_env = getenv("AULTRAI_M1_ROWGEMV");
        static const bool m1_rowgemv = !(m1_rowgemv_env && m1_rowgemv_env[0] == '0' && m1_rowgemv_env[1] == 0);
        static bool m1_rowgemv_logged = false;
        if (m1_rowgemv && M == 1 && !m1_rowgemv_logged) {
            logi("[m1_rowgemv] dense M=1 row GEMV enabled (stride-agnostic, qwen4 gate off)");
            m1_rowgemv_logged = true;
        }
        // Small-M verify (2..5 rows): one weight read serves every token row and
        // we skip the 8-token LDS staging of gemm_q4k (which costs 2x the ideal
        // bandwidth even at M=1). Q4_K only; the decode M=1 path keeps gemv_q4k.
        // The Q4_K arm keeps the contiguous-output requirement for now: a
        // strided write here corrupted the M=2..5 verify rows (repeated CJK
        // text), so only the non-strided shape uses it until the q8_x7 review
        // lands. The q6k and q8_x7 arms are unaffected.
        if (dec_gemv && M > 1 && M <= 8 && !force_i8 && !no_gemv_m && fmt == 14 &&
            p_gemv_iq2xxs_c66_m_ != VK_NULL_HANDLE) {
            PC gv{};
            gv.u[0] = (uint32_t)(wq_off / 16);
            gv.u[1] = out_off;
            gv.u[2] = cols;
            gv.u[3] = n_rows;
            gv.u[4] = ostride;
            gv.u[5] = (uint32_t)(ws_off / 2);
            dispatch(p_gemv_iq2xxs_c66_m_, (n_rows + 15u) / 16u, gv, label);
            return;
        }
        if (dec_gemv && M > 1 && M <= 8 && !force_i8 &&
            !no_gemv_m) {
            // Q8_0 dense/shared-expert matrices: the 1..7-row GEMV reads the
            // weight row once for every token row. Default ON after the
            // 2026-12-11 reduction fix (full lpr group); AULTRAI_NO_Q8_X7_M
            // restores the batched Q8 GEMM.
            static const bool q8_x7_m = getenv("AULTRAI_NO_Q8_X7_M") == nullptr;
            if (q8_x7_m && M <= 7 && fmt == 0 && p_gemv_q8_x7_ != VK_NULL_HANDLE &&
                cols == (uint32_t)cfg.n_embd && cols <= 2048u) {
                PC gv{};
                gv.u[0] = (uint32_t)(wq_off / 16);
                gv.u[1] = (uint32_t)(ws_off / 2);
                gv.u[2] = 0; // aq_off
                gv.u[3] = 0; // asc_off
                gv.u[4] = cols;
                gv.u[5] = out_off;
                gv.u[6] = n_rows;
                gv.u[7] = ostride;
                gv.u[8] = (uint32_t)M;
                gv.u[9] = 0; // no accumulate
                // 4 warps per WG; nblk = cols / 256, rpw = 8 / nblk (min 1)
                const uint32_t nblk = std::max(1u, cols / 256u);
                const uint32_t rpw = std::max(1u, 8u / nblk);
                const uint32_t rows_per_wg = 4u * rpw; // 256->32, 512->16, 1024->8, 2048->4
                dispatch(p_gemv_q8_x7_, (n_rows + rows_per_wg - 1u) / rows_per_wg, gv, label);
                return;
            }
            if (fmt == 1 && p_gemv_q4k_m_ != VK_NULL_HANDLE) {
                PC gv{};
                gv.u[0] = (uint32_t)(wq_off / 16);
                gv.u[1] = out_off;
                gv.u[2] = cols;
                gv.u[3] = n_rows;
                gv.u[4] = 0; // no accumulate
                gv.u[5] = ostride;
                dispatch(p_gemv_q4k_m_, (n_rows + 3) / 4, gv, label);
                return;
            }
            if (fmt == 4 && p_gemv_q6k_m_ != VK_NULL_HANDLE) {
                PC gv{};
                gv.u[0] = (uint32_t)(wq_off / 16);
                gv.u[1] = out_off;
                gv.u[2] = cols;
                gv.u[3] = n_rows;
                gv.u[4] = 0;
                gv.u[5] = (uint32_t)(ws_off / 2); // Q6_K block scales in ws_
                gv.u[6] = ostride;
                dispatch(p_gemv_q6k_m_, (n_rows + 3) / 4, gv, label);
                return;
            }
            if (fmt == 10 && p_gemv_q2k_m_ != VK_NULL_HANDLE) {
                PC gv{};
                gv.u[0] = (uint32_t)(wq_off / 16);
                gv.u[1] = out_off;
                gv.u[2] = cols;
                gv.u[3] = n_rows;
                gv.u[4] = 0;
                gv.u[5] = ostride;
                dispatch(p_gemv_q2k_m_, (n_rows + 3) / 4, gv, label);
                return;
            }
        }
        const bool i8_ok = !force_i8 || (fmt == 0 && M == 1 && shexp_gemv);
        if (dec_gemv && M == 1 && i8_ok && fmt == 0 && (ostride == n_rows || m1_rowgemv) &&
            cols >= 256 && (caps_.qwen4 || m1_rowgemv) && !no_q8_gemv) {
            // Q8_0 GEMV instead of the 8-row int8 GEMM tile. The HC/PLE/head
            // mixers are narrow (cols 256..8192) and the GEMM tile is
            // overhead-bound at M=1.
            PC gv{};
            gv.u[0] = (uint32_t)(wq_off / 16);
            gv.u[1] = (uint32_t)(ws_off / 2);
            gv.u[2] = 0; // aq
            gv.u[3] = 0; // asc
            gv.u[4] = cols;
            gv.u[5] = out_off;
            gv.u[6] = n_rows;
            gv.u[7] = 0; // no accumulate
            const bool n16_ok = !force_i8; // shared expert: keep the one-row-per-warp gemv
            if (n16_ok && (cols == 256u || cols == 512u) && p_gemv_q8_n16_ != VK_NULL_HANDLE &&
                !no_q8_n16) {
                const uint32_t rpw = 8u / (cols / 256u);
                dispatch(p_gemv_q8_n16_, (n_rows + 4u * rpw - 1u) / (4u * rpw), gv, label);
            } else {
                dispatch(p_gemv_, (n_rows + 3) / 4, gv, label);
            }
            return;
        }
        if (dec_gemv && M == 1 && !force_i8 && fmt >= 1 && (ostride == n_rows || m1_rowgemv)) {
            PC gv{};
            gv.u[0] = (uint32_t)(wq_off / 16);
            gv.u[1] = out_off;
            gv.u[2] = cols;
            gv.u[3] = n_rows;
            gv.u[4] = 0; // no accumulate
            if (fmt == 4) gv.u[5] = (uint32_t)(ws_off / 2);
            if (fmt == 1 && p_gemv_q4k_r8_ != VK_NULL_HANDLE && (n_rows % 8u) == 0u) {
                dispatch(p_gemv_q4k_r8_, (n_rows + 7) / 8, gv, label);
            } else if (fmt == 14 && p_gemv_iq2xxs_c66_ != VK_NULL_HANDLE) {
                // Compact 66 B/block IQ2_XXS: d lives in ws_ (f16 units).
                gv.u[5] = (uint32_t)(ws_off / 2);
                // AULTRAI_IQ2_ACC64=1: diagnostic 64-lane single-row mapping
                // (old reduction order, grid rows/4).
                if (p_gemv_iq2xxs_c66_acc64_ != VK_NULL_HANDLE && getenv("AULTRAI_IQ2_ACC64"))
                    dispatch(p_gemv_iq2xxs_c66_acc64_, (n_rows + 3u) / 4u, gv, label);
                else
                    dispatch(p_gemv_iq2xxs_c66_, (n_rows + 15u) / 16u, gv, label);
            } else if (fmt == 7 && p_gemv_iq2xxs_r16_ != VK_NULL_HANDLE &&
                       getenv("AULTRAI_NO_IQ2_R16") == nullptr) {
                dispatch(p_gemv_iq2xxs_r16_, (n_rows + 15u) / 16u, gv, label);
            } else if (fmt == 4) {
                // 2 rows/warp (8 rows/WG): half the activation traffic, two
                // independent weight streams per warp.
                gv.u[6] = 1u;
                dispatch(p_gemv_q6k_, (n_rows + 7u) / 8u, gv, label);
            } else if (fmt == 10) {
                // 2 rows/warp (8 rows/WG) for Q2_K dense FFN layers.
                gv.u[5] = 1u;
                dispatch(p_gemv_q2k_, (n_rows + 7u) / 8u, gv, label);
            } else if (fmt == 6 && n_rows >= 32u &&
                       getenv("AULTRAI_NO_IQ3_R8") == nullptr) {
                // 8 rows per warp: the activation slice and the code-grid
                // staging/barrier are paid once per 8 rows. The per-row
                // reduction is still the 64-lane subgroupAdd, so the result is
                // identical to the 1-row kernel.
                gv.u[5] = 2u;
                dispatch(gemv_pipe(6), (n_rows + 31u) / 32u, gv, label);
            } else {
                dispatch(gemv_pipe((uint8_t)fmt), (n_rows + 3) / 4, gv, label);
            }
            return;
        }
        PC pc{};
        pc.u[0] = (uint32_t)(wq_off / 16);
        // force_i8: the shared expert MUST take the int8 dp4a path - the decode gv
        // for it is int8 too, and the f16-staged coopmat variant is NOT bit-compat:
        // measured 2026-10-30 it flips the first ANSWER token (top1 220/271) and
        // turns chat replies into "," garbage. int8 path is bit-identical (0.000).
        if (fmt == 0 && !force_i8 && fuse_q8w_top && coopmat_ && !no_cm_env &&
            M >= 16 && (n_rows % 64u) == 0u && (cols % 32u) == 0u &&
            (mrows == -2 || mrows == 0 || mrows == 32) &&
            p_gemm_f16_cm_q8w_ != VK_NULL_HANDLE) {
            // Fused Q8_0->f16 WMMA reads wq_/ws_ directly (zero wscratch_), so
            // bypass the 64 MiB wscratch_ cap in cm_ok (accelerates large FFN down).
            cm_activations(cols);
            PC g{};
            g.u[0] = 0;
            g.u[1] = (uint32_t)(wq_off / 16);
            g.u[2] = out_off;
            g.u[3] = cols;
            g.u[4] = n_rows;
            g.u[5] = ostride;
            g.u[6] = (uint32_t)(ws_off / 2);
            g.u[7] = 0;
            static const char* bm128_env = getenv("AULTRAI_PREFILL_BM128");
            const bool use_bm128 = !(bm128_env && bm128_env[0] == '0' && bm128_env[1] == 0) &&
                                   n_rows >= 2048u && cols >= 1024u && (n_rows % 128u) == 0u;
            if (use_bm128 &&
                p_gemm_f16_cm_q8w_bm128_ != VK_NULL_HANDLE) {
                dispatch2(p_gemm_f16_cm_q8w_bm128_, (uint32_t)((M + 127) / 128),
                          (uint32_t)((n_rows + 127) / 128), g, label);
                return;
            }
            if (at_dense_pipe_ != VK_NULL_HANDLE && at_dense_bm_ > 0 && at_dense_bn_ > 0 &&
                (M % at_dense_bm_) == 0 && (n_rows % (uint32_t)at_dense_bn_) == 0 &&
                (cols % 32u) == 0u) {
                dispatch2(at_dense_pipe_, (uint32_t)((M + at_dense_bm_ - 1) / at_dense_bm_),
                          (uint32_t)((n_rows + at_dense_bn_ - 1) / at_dense_bn_), g, label);
                return;
            }
            const bool use_q8w_bn128 = p_gemm_f16_cm_q8w_bn128_ != VK_NULL_HANDLE &&
                                       (n_rows % 128u) == 0u && (cols % 32u) == 0u &&
                                       n_rows >= 2048u && cols >= 1024u;
            if (use_q8w_bn128)
                dispatch2(p_gemm_f16_cm_q8w_bn128_, (uint32_t)((M + 63) / 64),
                          (n_rows + 127) / 128, g, label);
            else
                dispatch2(p_gemm_f16_cm_q8w_, (uint32_t)((M + 63) / 64), (n_rows + 63) / 64, g,
                          label);
            return;
        }
        if (coopmat_ && !no_cm_env && !no_fused_cm && !force_i8 &&
            (n_rows % 16u) == 0u && (cols % 256u) == 0u) {
            VkPipeline fp = VK_NULL_HANDLE;
            if (fmt == 4 && M >= 16) fp = p_gemm_f16_cm_q6k_;
            else if (M >= 16 && fmt == 14) fp = p_gemm_f16_cm_iq2xxs_c66_;
            else if (M >= 16 && fmt == 1)  fp = p_gemm_f16_cm_q4k_;
            else if (M >= 16 && fmt == 10) fp = p_gemm_f16_cm_q2k_;
            if (fp != VK_NULL_HANDLE) {
                cm_activations(cols);
                PC g{};
                g.u[0] = 0; // f16 activations at offset 0
                g.u[1] = (uint32_t)(wq_off / 16);
                g.u[2] = out_off;
                g.u[3] = cols;
                g.u[4] = n_rows;
                g.u[5] = ostride;
                g.u[6] = (fmt == 14 || fmt == 4) ? (uint32_t)(ws_off / 2) : 0u;
                g.u[7] = 0;
                dispatch2(fp, (uint32_t)((M + 127) / 128), (n_rows + 63u) / 64u, g, label);
                return;
            }
        }
        if (fmt == 0 && !force_i8 && cm_ok(n_rows, cols)) { // Q8_0 -> FP16 weights + coopmat
            cm_activations(cols);
            // O2b (AULTRAI_PREFILL_FUSE, default ON; set =0 to disable): expand
            // the Q8_0 weight tile to f16 inside the coopmat GEMM instead of the
            // separate q8w_to_f16_rows pass. Same f16 arithmetic -> identical
            // ids (all-model matrix PASS); the weight bytes are read once
            // instead of read+write+read. Only the normal prefill chunk
            // (mrows -2/0); decode, MTP prime and the verify batch keep the
            // two-step path.
            static const char* fuse_env = getenv("AULTRAI_PREFILL_FUSE");
            static const bool fuse_q8w = !(fuse_env && fuse_env[0] == '0');
            if (fuse_q8w && (mrows == -2 || mrows == 0) && p_gemm_f16_cm_q8w_ != VK_NULL_HANDLE) {
                PC g{};
                g.u[0] = 0;                        // f16 activations at offset 0
                g.u[1] = (uint32_t)(wq_off / 16);  // Q8_0 weight bytes (uvec4)
                g.u[2] = out_off;
                g.u[3] = cols;
                g.u[4] = n_rows;
                g.u[5] = ostride;
                g.u[6] = (uint32_t)(ws_off / 2);   // Q8_0 block scales (f16)
                g.u[7] = 0;                        // GEMM mode
                // PREFILL-INT8-1 Step 2 A/B switch: force the BM128 x BN128
                // fused tile. Autotune still owns the default decision.
                static const char* bm128_env = getenv("AULTRAI_PREFILL_BM128");
                if (bm128_env && bm128_env[0] == '1' && bm128_env[1] == 0 &&
                    p_gemm_f16_cm_q8w_bm128_ != VK_NULL_HANDLE) {
                    dispatch2(p_gemm_f16_cm_q8w_bm128_, (uint32_t)((M + 127) / 128),
                              (uint32_t)((n_rows + 127) / 128), g, "pre gemm f16 cm");
                    return;
                }
                // PERF-AUTOTUNE: the measured fused tile (BN64 or BN128). Only
                // dispatch it when the tile divides the shape; otherwise fall
                // through to today's rule, which is also the fallback when there
                // is no cache/sweep or the sweep failed.
                if (at_dense_pipe_ != VK_NULL_HANDLE && at_dense_bm_ > 0 && at_dense_bn_ > 0 &&
                    (M % at_dense_bm_) == 0 && (n_rows % (uint32_t)at_dense_bn_) == 0 &&
                    (cols % 32u) == 0u) {
                    dispatch2(at_dense_pipe_,
                              (uint32_t)((M + at_dense_bm_ - 1) / at_dense_bm_),
                              (uint32_t)((n_rows + at_dense_bn_ - 1) / at_dense_bn_), g,
                              "pre gemm f16 cm");
                    return;
                }
                // O2d (AULTRAI_PREFILL_TILES, default off): the wide BM64xBN128
                // fused tile halves the row tiles for the large prefill shapes
                // (N>=2048 and K>=1024), writing the same per-output arithmetic.
                // Small shapes keep BN=64 (the extra accumulators lose occupancy).
                const bool use_q8w_bn128 = p_gemm_f16_cm_q8w_bn128_ != VK_NULL_HANDLE &&
                                           (n_rows % 128u) == 0u && (cols % 32u) == 0u &&
                                           n_rows >= 2048u && cols >= 1024u;
                if (use_q8w_bn128)
                    dispatch2(p_gemm_f16_cm_q8w_bn128_, (uint32_t)((M + 63) / 64),
                              (n_rows + 127) / 128, g, "pre gemm f16 cm");
                else
                    dispatch2(p_gemm_f16_cm_q8w_, (uint32_t)((M + 63) / 64), (n_rows + 63) / 64, g,
                              "pre gemm f16 cm");
                return;
            }
            PC d{};
            d.u[0] = (uint32_t)(wq_off / 16);
            d.u[1] = (uint32_t)(ws_off / 2);
            d.u[2] = cols;
            d.u[3] = n_rows;
            d.u[4] = 0;
            dispatch2(p_q8w_to_f16_, (cols / 32u + 63u) / 64u, n_rows, d, "pre q8w f16");
            cm_gemm(n_rows, cols, out_off, ostride, "pre gemm f16 cm");
            return;
        }
        if (fmt) {
            if (fmt == 4) { // Q6_K: 208 B blocks + one f16 block scale in the SoA array
                if (coopmat_ && !getenv("AULTRAI_NO_CM") && M >= 64 && (n_rows % 64) == 0 &&
                    (uint64_t)n_rows * (uint64_t)cols <= (64ull << 19)) {
                    PC c{};
                    c.u[0] = 0; // dst f16 offset
                    c.u[1] = cols;
                    dispatch(p_cvt_q8_f16_, (uint32_t)(((uint64_t)M * cols + 63) / 64), c,
                             "pre cvt f16");
                    // dequantize the weight rows once into the FP16 scratch
                    PC d{};
                    d.u[0] = (uint32_t)(wq_off / 16);
                    d.u[1] = (uint32_t)(ws_off / 2);
                    d.u[2] = cols;
                    d.u[3] = n_rows;
                    d.u[4] = 0;
                    dispatch2(p_q6k_to_f16_, ((cols / 256) + 3) / 4, n_rows, d, "pre q6k f16");
                    // same PC + arm choice as the shared coopmat helper
                    cm_gemm(n_rows, cols, out_off, ostride, "pre gemm f16 cm");
                    return;
                }
                pc.u[1] = (uint32_t)(ws_off / 2);
                pc.u[2] = out_off;
                pc.u[3] = cols;
                pc.u[4] = n_rows;
                pc.u[5] = ostride;
                dispatch(gemm_pipe(4), (n_rows + 3) / 4, pc, label);
                return;
            }
            if (fmt == 1 && cm_ok(n_rows, cols)) { // Q4_K -> FP16 weights + coopmat
                cm_activations(cols);
                PC d{};
                d.u[0] = (uint32_t)(wq_off / 16);
                d.u[1] = 0; // Q4_K scales live in the superblock header
                d.u[2] = cols;
                d.u[3] = n_rows;
                d.u[4] = 0;
                dispatch2(p_q4k_to_f16_, (cols / 256u + 7u) / 8u, n_rows, d, "pre q4k f16");
                cm_gemm(n_rows, cols, out_off, ostride, "pre gemm f16 cm");
                return;
            }
            pc.u[1] = out_off;
            pc.u[2] = cols;
            pc.u[3] = n_rows;
            pc.u[4] = ostride;
            if (fmt == 1 || fmt == 2 || fmt == 10 || fmt == 13) {
                // The int8 / IQ2_XXS / Q2_K kernels unroll TMAX=32 tokens; larger
                // chunks are split into 32-token passes (t_off in push constant 5).
                for (uint32_t t0 = 0; t0 < (uint32_t)M; t0 += 32) {
                    pc.u[5] = t0;
                    dispatch(gemm_pipe((uint8_t)fmt), (n_rows + 7) / 8, pc, label);
                }
                return;
            }
            if (fmt == 14) {
                // Compact 66 B/block IQ2_XXS batched GEMM (32-token passes).
                pc.u[6] = (uint32_t)(ws_off / 2);
                for (uint32_t t0 = 0; t0 < (uint32_t)M; t0 += 32) {
                    pc.u[5] = t0;
                    dispatch(p_gemm_iq2xxs_c66_, (n_rows + 7) / 8, pc, label);
                }
                return;
            }
            if (fmt == 7) {
                // Native IQ2_XXS GEMM is also a 32-token kernel (t_off in pc.u[5]).
                for (uint32_t t0 = 0; t0 < (uint32_t)M; t0 += 32) {
                    pc.u[5] = t0;
                    dispatch(gemm_pipe(7), (n_rows + 7) / 8, pc, label);
                }
                return;
            }
            if (fmt == 5) {
                // IQ4_XS GEMM is also a 32-token kernel (t_off in push constant 5)
                for (uint32_t t0 = 0; t0 < (uint32_t)M; t0 += 32) {
                    pc.u[5] = t0;
                    dispatch(gemm_pipe(5), (n_rows + 7) / 8, pc, label);
                }
                return;
            }
            dispatch(gemm_pipe((uint8_t)fmt), (n_rows + 7) / 8, pc, label);
            return;
        }
        pc.u[1] = (uint32_t)(ws_off / 2);
        pc.u[2] = out_off;
        pc.u[3] = 0; // first token of the pass (see gemm_q8_0)
        pc.u[4] = 0; // activation scales offset (f16)
        pc.u[5] = cols;
        pc.u[6] = n_rows;
        pc.u[7] = ostride;
        for (uint32_t t0 = 0; t0 < (uint32_t)M; t0 += 32) {
            pc.u[3] = t0;
            dispatch(narrow_gemm_ ? (p_gemm_n2_[0] ? p_gemm_n2_[0] : p_gemm_) : p_gemm_,
                     (n_rows + 7) / 8, pc, label);
        }
    };
    auto residual = [&](uint32_t n) {
        PC pc{};
        pc.u[0] = act_off_.X;
        pc.u[1] = act_off_.RES;
        pc.u[2] = n;
        pc.u[3] = n; // RES stride
        pc.u[4] = n; // X stride
        if (arch_ == "granite" && cfg.res_scale != 1.0f) { // X += RES * residual_scale
            float rs = cfg.res_scale;
            memcpy(&pc.u[6], &rs, 4);
        }
        dispatch(p_add_b_, (uint32_t)M * ((n + 255) / 256), pc, "pre residual");
    };
    // Fused (residual +) rmsnorm + quantize, one dispatch. The original 64-lane
    // one-workgroup-per-row shape measured 2026-10-31 -0.7 ms/tok on decode (32
    // values per lane, serialised) - a documented negative. Reshaped 2026-12-10 to
    // 256 threads / 4 subgroups per row (8 values per lane, shared[4] reduction);
    // re-measured on MiniCPM5 the norm+quant+residual node is 1.005 -> 0.414
    // ms/token and decode 38.33 -> 37.74 ms/token, so the fused path is now the
    // default at M=1. M > 1 keeps the split path (prefill-neutral). AULTRAI_FUSE_RQ
    // forces on, AULTRAI_RMSQ8_OLD=1 forces off. res == UINT32_MAX skips the add.
    // Fused post-norm sandwich + residual + next RMSNorm + Q8 quantize (M=1,
    // sandwich-norm dense blocks). AULTRAI_NO_POST_RMS_Q8=1 restores the split path.
    const bool no_post_rms_q8 = getenv("AULTRAI_NO_POST_RMS_Q8") != nullptr;
    const bool post_rms_ok = caps_.sandwich_norm && !caps_.qwen4 && !skip_quant &&
                             p_post_rms_q8_ != VK_NULL_HANDLE && !no_post_rms_q8;
    auto post_rms_q8 = [&](uint32_t res_off, uint32_t post_w, float eps_post,
                           uint32_t next_w, float eps_next, uint32_t n, uint32_t x_off,
                           uint32_t xb_off, bool f16_only = false, uint32_t scale_bits = 0u) {
        af16_fresh = false;
        PC pc{};
        pc.u[0] = res_off;
        pc.u[1] = post_w;
        memcpy(&pc.u[2], &eps_post, 4);
        pc.u[3] = next_w;
        memcpy(&pc.u[4], &eps_next, 4);
        pc.u[5] = n;
        pc.u[6] = x_off;
        pc.u[7] = xb_off;
        const bool wf16 = f16_only || (M >= 16 && coopmat_);
        pc.u[8] = (f16_only ? 1u : 0u) | (wf16 ? 2u : 0u);
        pc.u[9] = scale_bits;
        dispatch(p_post_rms_q8_, (uint32_t)M, pc, "pre post+rms+q8");
        if (wf16) {
            af16_fresh = true;
            af16_cols = n;
        }
    };
    auto rms_q8 = [&](uint32_t in_off, uint32_t out_off, uint32_t w_off, uint32_t n,
                      uint32_t res, bool f16_only = false) {
        static const bool force_on = getenv("AULTRAI_FUSE_RQ") != nullptr;
        static const bool force_off = getenv("AULTRAI_RMSQ8_OLD") != nullptr;
        // Granite scales the residual before the add, which the fused rms+q8
        // kernel cannot express: keep the split path so residual() applies it.
        const bool use_fused = !force_off && (force_on || M == 1 || caps_.sandwich_norm) &&
                               arch_ != "granite";
        if (!use_fused || skip_quant) {
            if (res != UINT32_MAX) residual(n);
            rmsnorm(in_off, out_off, w_off, n);
            quantize(out_off, (uint32_t)M * n, (M > 1) ? n : 0u, M >= 16 && coopmat_);
            return;
        }
        af16_fresh = false;
        const bool wf16 = f16_only || ((M >= 16) && coopmat_);
        PC pc{};
        pc.u[0] = in_off;
        pc.u[1] = out_off;
        pc.u[2] = w_off;
        pc.u[3] = n;
        pc.u[4] = (uint32_t)M;
        memcpy(&pc.u[5], &cfg.rms_eps, 4);
        pc.u[6] = (res == UINT32_MAX) ? 0u : res;
        pc.u[7] = ((res == UINT32_MAX) ? 0u : 1u) | (wf16 ? 2u : 0u) |
                  (f16_only ? 4u : 0u);
        dispatch(p_rms_q8_, (uint32_t)M, pc, "pre rms+q8");
        if (wf16) {
            af16_fresh = true;
            af16_cols = n;
        }
    };
    auto split_qg = [&](uint32_t src, uint32_t q, uint32_t g, uint32_t src_stride) {
        PC pc{};
        pc.u[0] = src;
        pc.u[1] = q;
        pc.u[2] = g;
        pc.u[3] = (uint32_t)cfg.n_heads;
        pc.u[4] = (uint32_t)HD;
        pc.u[5] = src_stride;
        pc.u[6] = (uint32_t)q_rows;
        dispatch(p_split_, (uint32_t)M * cfg.n_heads, pc, "pre split qg");
    };
    auto apply_gate = [&](uint32_t out, uint32_t g, uint32_t n, uint32_t row_len = 0u,
                          bool f16_only = false) {
        PC pc{};
        pc.u[0] = out;
        pc.u[1] = g;
        pc.u[2] = n;
        pc.u[3] = row_len;
        pc.u[4] = f16_only ? 1u : 0u;
        dispatch(p_attn_gate_, (n + 255) / 256, pc, "pre attn gate");
    };
    // ---- qwen4exp hyper-connections -------------------------------------
    auto zero_f = [&](uint32_t off, uint32_t n) {
        PC pc{};
        pc.u[0] = off;
        pc.u[1] = n;
        dispatch(p_zero_, (n + 255) / 256, pc, "hc zero");
    };
    auto rmsnorm_s = [&](uint32_t in, uint32_t out, uint32_t w, uint32_t n, uint32_t stride) {
        PC pc{};
        pc.u[0] = in;
        pc.u[1] = out;
        pc.u[2] = w;
        pc.u[3] = n;
        pc.u[4] = (uint32_t)M;
        memcpy(&pc.u[5], &cfg.rms_eps, 4);
        pc.u[6] = stride;
        dispatch(p_rms_, (uint32_t)M, pc, "pre hc norm");
    };
    // Batched HC norm: gl_WorkGroupID.y = stream index, so all hc streams run in
    // one dispatch. 4x fewer dispatches + barriers (measured 335 -> 84 per token).
    const bool fuse_q8_all  = !skip_quant && getenv("AULTRAI_NO_HC_Q8_FUSE") == nullptr;
    const bool fuse_hc_norm = fuse_q8_all && getenv("AULTRAI_NO_FUSE_HCNORM") == nullptr;
    const bool fuse_hc_act  = fuse_q8_all && getenv("AULTRAI_NO_FUSE_HCACT") == nullptr;
    const bool fuse_hc_mix  = fuse_q8_all && getenv("AULTRAI_NO_FUSE_HCMIX") == nullptr;
    const bool fuse_ssm_nrm = fuse_q8_all && getenv("AULTRAI_NO_FUSE_SSMNORM") == nullptr;
    // AULTRAI_Q4_SHEXP_FUSE (default off): the Qwen4 M=1 shared expert reads a
    // mirrored XB Q8 block (written by the FFN hc_mix) so one dispatch can do
    // gate2+up+SwiGLU+Q8 and the down can fold the sigmoid gate. Only the
    // mirror placement happens here; the fused branch is in graph_pre_moe.
    static const char* q4_shexp_fuse_env = getenv("AULTRAI_Q4_SHEXP_FUSE");
    static const bool q4_shexp_fuse =
        q4_shexp_fuse_env && q4_shexp_fuse_env[0] == '1' && q4_shexp_fuse_env[1] == 0;
    // AULTRAI_MOE_FUSE_Q8 (package B) reuses the same mirror.
    static const char* moe_fuse_q8_env = getenv("AULTRAI_MOE_FUSE_Q8");
    static const bool moe_fuse_q8 =
        moe_fuse_q8_env && moe_fuse_q8_env[0] == '1' && moe_fuse_q8_env[1] == 0;
    auto rmsnorm_hc = [&](uint32_t in, uint32_t out, uint32_t w, uint32_t n, int hc_cnt,
                          uint32_t stride, bool q8 = false) {
        if (q8) af16_fresh = false;
        PC pc{};
        pc.u[0] = in;
        pc.u[1] = out;
        pc.u[2] = w;
        pc.u[3] = n;
        pc.u[4] = (uint32_t)M;
        memcpy(&pc.u[5], &cfg.rms_eps, 4);
        pc.u[6] = stride;
        pc.u[7] = q8 ? 1u : 0u;
        dispatch2(p_rms_, (uint32_t)M, (uint32_t)hc_cnt, pc,
                  q8 ? "pre hc norm+q8" : "pre hc norm");
    };
    auto hc_mix_step = [&](uint64_t up_q, uint64_t up_s, uint64_t dn_q, uint64_t dn_s,
                           uint8_t fup, uint8_t fdn,
                           uint32_t norm_off, uint32_t inj_off, uint32_t dup_blk = 0u) {
        const int hc = cfg.hc_count;
        const int rank = cfg.hc_low_rank;
        rmsnorm_hc(act_off_.HC, act_off_.HC_XN, norm_off, (uint32_t)E, hc,
                   (uint32_t)(hc * E), fuse_hc_norm);
        if (!fuse_hc_norm) quantize(act_off_.HC_XN, (uint32_t)M * (uint32_t)(hc * E));
        gemm(dn_q, dn_s, (uint32_t)(rank + hc), (uint32_t)(hc * E), act_off_.HC_LOW,
             (uint32_t)(rank + hc), "pre hc down", fdn);
        {
            PC pc{};
            pc.u[0] = act_off_.HC_LOW;
            pc.u[1] = inj_off;
            pc.u[2] = (uint32_t)rank;
            pc.u[3] = (uint32_t)hc;
            pc.u[4] = (uint32_t)M;
            const float inv = 1.0f / (float)hc;
            memcpy(&pc.u[5], &inv, 4);
            pc.u[6] = act_off_.HC_LOWC;
            pc.u[7] = fuse_hc_act ? 1u : 0u;
            dispatch(p_hc_act_, (uint32_t)M, pc,
                     fuse_hc_act ? "pre hc act+q8" : "pre hc act");
            if (fuse_hc_act) af16_fresh = false;
        }
        if (!fuse_hc_act) quantize(act_off_.HC_LOWC, (uint32_t)M * (uint32_t)rank);
        gemm(up_q, up_s, (uint32_t)(hc * E), (uint32_t)rank, act_off_.HC_GATE,
             (uint32_t)(hc * E), "pre hc up", fup);
        {
            PC pc{};
            pc.u[0] = act_off_.HC_XN;
            pc.u[1] = act_off_.HC_GATE;
            pc.u[2] = act_off_.XB;
            pc.u[3] = (uint32_t)E;
            pc.u[4] = (uint32_t)hc;
            pc.u[5] = (uint32_t)M;
            pc.u[6] = fuse_hc_mix ? 1u : 0u;
            pc.u[7] = fuse_hc_mix ? dup_blk : 0u;
            dispatch(p_hc_mix_, ((uint32_t)M * (uint32_t)E + 255) / 256, pc,
                     fuse_hc_mix ? "pre hc mix+q8" : "pre hc mix");
            if (fuse_hc_mix) af16_fresh = false;
        }
        if (!fuse_hc_mix) quantize(act_off_.XB, (uint32_t)M * (uint32_t)E);
    };
    auto hc_combine = [&](uint32_t inj_off, uint32_t block_off) {
        const int hc = cfg.hc_count;
        PC pc{};
        pc.u[0] = act_off_.HC;
        pc.u[1] = block_off;
        pc.u[2] = inj_off;
        pc.u[3] = (uint32_t)E;
        pc.u[4] = (uint32_t)hc;
        pc.u[5] = (uint32_t)M;
        dispatch(p_hc_combine_, ((uint32_t)M * (uint32_t)E + 255) / 256, pc, "pre hc combine");
    };
    // DEBUG (AULTRAI_DBG_HC): copy a few values of the layer-0 HC mix stages into
    // the trace area so they can be checked against a CPU replay of the weights.
    auto dbg_copy = [&](uint32_t src, uint32_t slot, uint32_t n) {
        if (!act_off_.TRACE || !getenv("AULTRAI_DBG_HC")) return;
        PC pc{};
        pc.u[0] = src;
        pc.u[1] = act_off_.TRACE + (uint32_t)(cfg.n_layers + 1) * (uint32_t)E +
                  (uint32_t)cfg.n_expert + 64u + slot;
        pc.u[2] = n;
        dispatch(p_copyf_, (n + 255) / 256, pc, "dbg hc copy");
    };
    auto hc_head_step = [&]() {
        const int hc = cfg.hc_count;
        const int rank = cfg.hc_low_rank;
        if (act_off_.TRACE) { // final HC mean before the output mixer
            PC pc{};
            pc.u[0] = act_off_.HC;
            pc.u[1] = act_off_.TRACE + (uint32_t)cfg.n_layers * (uint32_t)E;
            pc.u[2] = (uint32_t)E;
            pc.u[3] = (uint32_t)hc;
            pc.u[4] = 1;
            dispatch(p_hc_mean_, ((uint32_t)E + 255) / 256, pc, "pre trace hc head");
        }
        rmsnorm_hc(act_off_.HC, act_off_.HC_XN, ohc_norm_, (uint32_t)E, hc,
                   (uint32_t)(hc * E), fuse_hc_norm);
        if (!fuse_hc_norm) quantize(act_off_.HC_XN, (uint32_t)M * (uint32_t)(hc * E));
        gemm(ohc_dn_q_, ohc_dn_s_, (uint32_t)rank, (uint32_t)(hc * E), act_off_.HC_LOW,
             (uint32_t)rank, "pre hc head down", fmt_ohc_dn_);
        {
            PC pc{};
            pc.u[0] = act_off_.HC_LOW;
            pc.u[1] = 0;
            pc.u[2] = (uint32_t)rank;
            pc.u[3] = 0; // no inject rows
            pc.u[4] = (uint32_t)M;
            const float inv = 1.0f / (float)hc;
            memcpy(&pc.u[5], &inv, 4);
            pc.u[6] = act_off_.HC_LOWC;
            pc.u[7] = fuse_hc_act ? 1u : 0u;
            dispatch(p_hc_act_, (uint32_t)M, pc,
                     fuse_hc_act ? "pre hc act+q8" : "pre hc head act");
            if (fuse_hc_act) af16_fresh = false;
        }
        if (!fuse_hc_act) quantize(act_off_.HC_LOWC, (uint32_t)M * (uint32_t)rank);
        gemm(ohc_up_q_, ohc_up_s_, (uint32_t)(hc * E), (uint32_t)rank, act_off_.HC_GATE,
             (uint32_t)(hc * E), "pre hc head up", fmt_ohc_up_);
        {
            PC pc{};
            pc.u[0] = act_off_.HC_XN;
            pc.u[1] = act_off_.HC_GATE;
            pc.u[2] = act_off_.XB;
            pc.u[3] = (uint32_t)E;
            pc.u[4] = (uint32_t)hc;
            pc.u[5] = (uint32_t)M;
            pc.u[6] = fuse_hc_mix ? 1u : 0u;
            dispatch(p_hc_mix_, ((uint32_t)M * (uint32_t)E + 255) / 256, pc,
                     fuse_hc_mix ? "pre hc mix+q8" : "pre hc head mix");
            if (fuse_hc_mix) af16_fresh = false;
        }
    };
    auto ple_step = [&](const Layer& L) {
        const int hc = cfg.hc_count;
        const int C = hc * E;
        const int hist_len = (cfg.ple_conv - 1) * cfg.ple_ngram;
        quantize(act_off_.PLE_EMB, (uint32_t)M * (uint32_t)E);
        gemm(L.ple_key_q, L.ple_key_s, (uint32_t)C, (uint32_t)E, act_off_.PLE_KEY, (uint32_t)C,
             "pre ple key", L.fmt_ple_key);
        gemm(L.ple_value_q, L.ple_value_s, (uint32_t)E, (uint32_t)E, act_off_.PLE_VAL, (uint32_t)E,
             "pre ple value", L.fmt_ple_value);
        rmsnorm_hc(act_off_.PLE_KEY, act_off_.PLE_KEY, L.ple_norm_key, (uint32_t)E, hc,
                   (uint32_t)C);
        rmsnorm_hc(act_off_.HC, act_off_.HC_XN, L.ple_norm_query, (uint32_t)E, hc,
                   (uint32_t)C);
        {
            PC pc{};
            pc.u[0] = act_off_.PLE_KEY;
            pc.u[1] = act_off_.HC_XN;
            pc.u[2] = act_off_.PLE_VAL;
            pc.u[3] = act_off_.PLE_GATED;
            pc.u[4] = (uint32_t)E;
            pc.u[5] = (uint32_t)hc;
            pc.u[6] = (uint32_t)M;
            dispatch(p_ple_gate_, (uint32_t)M * hc, pc, "pre ple gate");
        }
        rmsnorm_hc(act_off_.PLE_GATED, act_off_.PLE_NORM, L.ple_norm_conv, (uint32_t)E, hc,
                   (uint32_t)C);
        {
            PC pc{};
            pc.u[0] = act_off_.PLE_NORM;
            pc.u[1] = act_off_.PLE_HIST;
            pc.u[2] = act_off_.PLE_CONV;
            pc.u[3] = L.ple_conv_w;
            pc.u[4] = (uint32_t)C;
            pc.u[5] = (uint32_t)M;
            pc.u[6] = (uint32_t)cfg.ple_conv;
            pc.u[7] = (uint32_t)cfg.ple_ngram;
            pc.u[8] = (uint32_t)hist_len;
            dispatch(p_ple_conv_, (uint32_t)M, pc, "pre ple conv");
        }
        {
            PC pc{};
            pc.u[0] = act_off_.PLE_GATED;
            pc.u[1] = act_off_.PLE_HIST;
            pc.u[2] = (uint32_t)C;
            pc.u[3] = (uint32_t)M;
            pc.u[4] = (uint32_t)hist_len;
            dispatch(p_ple_hist_, ((uint32_t)C + 255) / 256, pc, "pre ple hist");
        }
        {
            PC pc{};
            pc.u[0] = act_off_.HC;
            pc.u[1] = act_off_.PLE_GATED;
            pc.u[2] = act_off_.PLE_CONV;
            pc.u[3] = (uint32_t)E;
            pc.u[4] = (uint32_t)hc;
            pc.u[5] = (uint32_t)M;
            dispatch(p_ple_apply_, ((uint32_t)M * hc * (uint32_t)E + 255) / 256, pc,
                     "pre ple apply");
        }
    };
    auto ssm_prep = [&](const Layer& L) {
        PC pc{};
        pc.u[0] = act_off_.SAB;
        pc.u[1] = L.ssm_a;
        pc.u[2] = L.ssm_dt;
        pc.u[3] = (uint32_t)cfg.ssm_dt_rank;
        pc.u[4] = (uint32_t)M;
        dispatch(p_ssm_prep_, ((uint32_t)M * cfg.ssm_dt_rank + 255) / 256, pc, "pre ssm prep");
    };
    auto ssm_conv = [&](uint32_t src, uint32_t dst, const Layer& L) {
        PC pc{};
        pc.u[0] = src;
        pc.u[1] = dst;
        pc.u[2] = L.ssm_conv;
        pc.u[3] = L.cst;
        pc.u[4] = (uint32_t)ssm_ch;
        pc.u[5] = (uint32_t)M;
        pc.u[6] = (uint32_t)cfg.ssm_conv;
        // spec verify (mrows > 0): save the conv window after every row
        pc.u[7] = (mrows > 0) ? conv_hist_stride_ : 0u;
        dispatch(p_ssm_conv_, ((uint32_t)ssm_ch + 255) / 256, pc, "pre ssm conv");
    };
    auto ssm_scan = [&](uint32_t src, uint32_t dst, const Layer& L) {
        PC pc{};
        pc.u[0] = src;
        pc.u[1] = dst;
        pc.u[2] = act_off_.SAB;
        pc.u[3] = L.sst;
        // pc.ntok is unused by the scan (it reads dyn[4]); on the verify pass it
        // carries the stride of one full state copy for the per-row history.
        pc.u[4] = (mrows > 0) ? ssm_hist_stride_ : 0u;
        pc.u[5] = (uint32_t)cfg.ssm_dt_rank;
        pc.u[6] = (uint32_t)cfg.ssm_state;
        // low 16 bits: n_k_heads, bit 16: q/k heads are repeated (not cycled).
        // The decode path already had this; the prefill copy was missing the flag,
        // which mapped the k-heads the qwen35 way for qwen3next (prefill != decode).
        // bit 17 (2026-11-02): ssm_qknorm already folded the q/k L2 norms into the
        // conv output, so the scan must not recompute them (32x redundant before).
        uint32_t nkflag = (uint32_t)cfg.ssm_group | (caps_.ssm_qk_repeat ? 0x10000u : 0u);
        // S2 (research/SSM.md): fold exp(gate) into the qknorm pre-pass so the
        // scan reads it instead of recomputing exp for every 4-column group.
        static const bool gateexp = getenv("AULTRAI_SSM_GATEEXP") != nullptr;
        if (p_ssm_qknorm_ != VK_NULL_HANDLE) {
            PC q{};
            q.u[0] = src;
            q.u[1] = (uint32_t)M;
            q.u[2] = (uint32_t)cfg.ssm_dt_rank;
            q.u[3] = (uint32_t)cfg.ssm_state;
            q.u[4] = (uint32_t)cfg.ssm_group;
            q.u[5] = gateexp ? (uint32_t)act_off_.SAB : 0u;
            dispatch(p_ssm_qknorm_, (uint32_t)M * (uint32_t)cfg.ssm_group, q, "pre ssm qknorm");
            nkflag |= 0x20000u;
            if (gateexp) nkflag |= 0x40000u;
        }
        // bit 19: per-row state history for the spec verify pass
        if (mrows > 0 && ssm_hist_stride_) nkflag |= 0x80000u;
        pc.u[7] = nkflag;
        // S1/S3/S4 arms: one workgroup owns 16 columns instead of 4 (fewer
        // redundant q/k stages + exp) and/or a bigger token block.
        VkPipeline pscan = p_ssm_scan_;
        uint32_t gx = (uint32_t)cfg.ssm_dt_rank * (((uint32_t)cfg.ssm_state + 3) / 4);
        if (p_ssm_scan16_ != VK_NULL_HANDLE) {
            pscan = p_ssm_scan16_;
            gx = (uint32_t)cfg.ssm_dt_rank * (((uint32_t)cfg.ssm_state + 15) / 16);
        } else if (p_ssm_scan16t16_ != VK_NULL_HANDLE) {
            pscan = p_ssm_scan16t16_;
            gx = (uint32_t)cfg.ssm_dt_rank * (((uint32_t)cfg.ssm_state + 15) / 16);
        } else if (p_ssm_scan4t16_ != VK_NULL_HANDLE) {
            pscan = p_ssm_scan4t16_;
        }
        dispatch(pscan, gx, pc, "pre ssm scan");
    };
    auto ssm_norm = [&](uint32_t o, uint32_t z, const Layer& L, bool q8 = false) {
        if (q8) af16_fresh = false;
        PC pc{};
        pc.u[0] = o;
        pc.u[1] = z;
        pc.u[2] = L.ssm_norm;
        pc.u[3] = (uint32_t)M;
        pc.u[4] = (uint32_t)cfg.ssm_dt_rank;
        pc.u[5] = (uint32_t)cfg.ssm_state;
        memcpy(&pc.u[6], &cfg.rms_eps, 4);
        pc.u[7] = (caps_.qwen4 ? 1u : 0u) | (q8 ? 2u : 0u);
        dispatch(p_ssm_norm_, (uint32_t)M * cfg.ssm_dt_rank, pc,
                 q8 ? "pre ssm norm+q8" : "pre ssm norm");
    };
    // LFM2 shortconv (conv layers): depthwise causal conv over the token axis
    auto shortconv = [&](const Layer& L) {
        PC pc{};
        pc.u[0] = act_off_.SC_IN;
        pc.u[1] = act_off_.SC_OUT;
        pc.u[2] = L.sc_w;
        pc.u[3] = act_off_.SC_STATE + L.cst;
        pc.u[4] = (uint32_t)M;
        pc.u[5] = (uint32_t)E;
        pc.u[6] = (uint32_t)cfg.shortconv;
        dispatch(p_shortconv_, ((uint32_t)E + 255u) / 256u, pc, "pre shortconv");
    };

    if (mrows == -3 || mrows == -4) {
        // ---- batched MTP prompt KV prime -----------------------------------
        // What mtp_ingest() has to leave behind for decoding is only (a) the MTP
        // block's own K/V at the prompt positions and (b) the pending h (the
        // trunk h of the last prompt row). K/V come from
        //   eh_proj([enorm(emb_i) | hnorm(h_i)]) -> HC mixers -> q/k/v -> rope
        // which does not depend on any earlier token, so the whole chunk can be
        // primed in ONE batched pass. Running the M=1 MTP layer per prompt token
        // instead (the old ingest) reads the 460 MB MTP block once per token and
        // round-trips a 298 MB host flush + submit/wait per token: the 20-25 %
        // pp512 MTP tax. Attention output, wo, HC combine, FFN/MoE and the head
        // are all discarded by the ingest, so they are skipped here.
        // Draft-only numerics: the trunk verifies every draft, output ids cannot
        // change. Fallback: AULTRAI_MTP_PREFILL_OLD=1 restores mtp_ingest().
        if (!has_mtp_ || !caps_.qwen4 || p_mtp_prep_ == VK_NULL_HANDLE) {
            vk.end(cb);
            return;
        }
        const Layer& ML = mtp_;
        const int hc = cfg.hc_count, C = hc * E, hrank = cfg.hc_low_rank;
        // 1) norm every HC stream of the trunk h rows *before* HC is overwritten
        //    below (these are exactly the hnorm inputs, bias-free RMS is linear
        //    in the weight, so the eh_proj activation can reuse them as-is).
        rmsnorm_hc(act_off_.HC, act_off_.HC_XN, ML.hca_norm, (uint32_t)E, hc, (uint32_t)C);
        // 2) pending h for the first draft = trunk h of the last chunk row
        //    (dyn[3] = row of the last token in this chunk, see Engine::prefill)
        {
            PC pc{};
            pc.u[0] = act_off_.HC;
            pc.u[1] = act_off_.MTP_H;
            pc.u[2] = (uint32_t)C;
            pc.u[3] = (uint32_t)C;
            pc.u[4] = (uint32_t)M;
            pc.u[5] = UINT32_MAX; // row = dyn[3]
            dispatch(p_copy_row_, ((uint32_t)C + 255u) / 256u, pc, "pre mtp pending h");
        }
        // 3) eh_proj per HC stream into HC (rows x C, one E slice per stream)
        for (int s = 0; s < hc; s++) {
            PC pc{};
            pc.u[0] = act_off_.MTP_E;
            pc.u[1] = act_off_.HC_XN + (uint32_t)s * (uint32_t)E;
            pc.u[2] = act_off_.MTP_INX;
            pc.u[3] = (uint32_t)E;
            pc.u[4] = (uint32_t)C;
            pc.u[5] = ML.mtp_enorm;
            pc.u[6] = (uint32_t)M;
            memcpy(&pc.u[7], &cfg.rms_eps, 4);
            pc.u[8] = 2u * (uint32_t)E;
            dispatch(p_mtp_prep_, (uint32_t)M, pc, "pre mtp prep");
            quantize(act_off_.MTP_INX, (uint32_t)M * 2u * (uint32_t)E);
            gemm(ML.eh_q, ML.eh_s, (uint32_t)E, 2u * (uint32_t)E,
                 act_off_.HC + (uint32_t)s * (uint32_t)E, (uint32_t)C, "pre mtp eh", ML.fmt_eh);
        }
        // 4) HC attention mix (HC_XN already holds the per-stream norms)
        quantize(act_off_.HC_XN, (uint32_t)M * (uint32_t)C);
        gemm(ML.hca_dn_q, ML.hca_dn_s, (uint32_t)(hrank + hc), (uint32_t)C, act_off_.HC_LOW,
             (uint32_t)(hrank + hc), "pre mtp hc down", ML.fmt_hca_dn);
        {
            PC pc{};
            pc.u[0] = act_off_.HC_LOW;
            pc.u[1] = act_off_.HC_INJA;
            pc.u[2] = (uint32_t)hrank;
            pc.u[3] = (uint32_t)hc;
            pc.u[4] = (uint32_t)M;
            const float inv = 1.0f / (float)hc;
            memcpy(&pc.u[5], &inv, 4);
            pc.u[6] = act_off_.HC_LOWC;
            pc.u[7] = fuse_hc_act ? 1u : 0u;
            dispatch(p_hc_act_, (uint32_t)M, pc,
                     fuse_hc_act ? "pre mtp hc act+q8" : "pre mtp hc act");
        }
        if (!fuse_hc_act) quantize(act_off_.HC_LOWC, (uint32_t)M * (uint32_t)hrank);
        gemm(ML.hca_up_q, ML.hca_up_s, (uint32_t)C, (uint32_t)hrank, act_off_.HC_GATE,
             (uint32_t)C, "pre mtp hc up", ML.fmt_hca_up);
        {
            PC pc{};
            pc.u[0] = act_off_.HC_XN;
            pc.u[1] = act_off_.HC_GATE;
            pc.u[2] = act_off_.XB;
            pc.u[3] = (uint32_t)E;
            pc.u[4] = (uint32_t)hc;
            pc.u[5] = (uint32_t)M;
            pc.u[6] = fuse_hc_mix ? 1u : 0u;
            dispatch(p_hc_mix_, ((uint32_t)M * (uint32_t)E + 255) / 256, pc,
                     fuse_hc_mix ? "pre mtp hc mix+q8" : "pre mtp hc mix");
        }
        quantize(act_off_.XB, (uint32_t)M * (uint32_t)E);
        // 5) q/k/v of the MTP layer -> KV store. No attention: only K/V are kept.
        gemm(ML.qkv_q, ML.qkv_s, (uint32_t)(2 * q_rows), (uint32_t)E, act_off_.QKV,
             (uint32_t)qkv_rows, "pre mtp qkv", ML.fmt_qkv);
        gemm(ML.k_q, ML.k_s, (uint32_t)k_rows, (uint32_t)E,
             act_off_.QKV + (uint32_t)(2 * q_rows), (uint32_t)qkv_rows, "pre mtp k", ML.fmt_k);
        gemm(ML.v_q, ML.v_s, (uint32_t)k_rows, (uint32_t)E,
             act_off_.QKV + (uint32_t)(2 * q_rows + k_rows), (uint32_t)qkv_rows, "pre mtp v",
             ML.fmt_v);
        split_qg(act_off_.QKV, act_off_.Q, act_off_.GATE, (uint32_t)qkv_rows);
        {
            PC pc{};
            pc.u[0] = act_off_.Q;
            pc.u[1] = act_off_.Q;
            pc.u[2] = ML.q_norm;
            pc.u[3] = (uint32_t)HD;
            pc.u[4] = (uint32_t)cfg.n_heads;
            memcpy(&pc.u[5], &cfg.rms_eps, 4);
            pc.u[6] = (uint32_t)q_rows;
            pc.u[7] = 0;
            dispatch(p_rms_heads_, (uint32_t)M * cfg.n_heads, pc, "pre mtp q_norm");
        }
        {
            PC pc{};
            pc.u[0] = act_off_.QKV + (uint32_t)(2 * q_rows);
            pc.u[1] = pc.u[0];
            pc.u[2] = ML.k_norm;
            pc.u[3] = (uint32_t)HD;
            pc.u[4] = (uint32_t)cfg.n_kv_heads;
            memcpy(&pc.u[5], &cfg.rms_eps, 4);
            pc.u[6] = (uint32_t)qkv_rows;
            pc.u[7] = 0;
            dispatch(p_rms_heads_, (uint32_t)M * cfg.n_kv_heads, pc, "pre mtp k_norm");
        }
        {
            PC pc{};
            pc.u[0] = act_off_.Q;
            pc.u[1] = 0;
            pc.u[2] = (uint32_t)cfg.n_heads;
            pc.u[3] = 0;
            pc.u[4] = (uint32_t)HD;
            pc.u[5] = invfreq_off_;
            pc.u[6] = (uint32_t)q_rows;
            pc.u[7] = (uint32_t)cfg.n_rot;
            dispatch(p_rope_b_, (uint32_t)M * cfg.n_heads, pc, "pre mtp rope q");
        }
        {
            PC pc{};
            const uint32_t ksrc = act_off_.QKV + (uint32_t)(2 * q_rows);
            pc.u[0] = 0;
            pc.u[1] = ksrc;
            pc.u[2] = 0;
            pc.u[3] = (uint32_t)cfg.n_kv_heads;
            pc.u[4] = (uint32_t)HD;
            pc.u[5] = invfreq_off_;
            pc.u[6] = (uint32_t)qkv_rows;
            pc.u[7] = (uint32_t)cfg.n_rot;
            dispatch(p_rope_b_, (uint32_t)M * cfg.n_kv_heads, pc, "pre mtp rope k");
        }
        {
            PC pc{};
            const uint32_t ksrc = act_off_.QKV + (uint32_t)(2 * q_rows);
            pc.u[0] = ksrc;
            pc.u[1] = ksrc + (uint32_t)k_rows;
            pc.u[2] = (uint32_t)ML.kv_slot;
            pc.u[3] = (uint32_t)cfg.n_kv_heads;
            pc.u[4] = (uint32_t)HD;
            pc.u[5] = (uint32_t)cfg.ctx;
            pc.u[6] = (uint32_t)qkv_rows;
            dispatch(p_kvstore_b_,
                     (uint32_t)M * (((uint32_t)(cfg.n_kv_heads * HD) + 255) / 256), pc,
                     "pre mtp kv_store");
        }
        vk.end(cb);
        return;
    }

    int n_layers = layers_loaded_;
    if (const char* ml = getenv("AULTRAI_MAXL")) n_layers = std::min(n_layers, atoi(ml)); // debug
    if (caps_.qwen4) {
        PC pc{};
        pc.u[0] = act_off_.X;
        pc.u[1] = act_off_.HC;
        pc.u[2] = (uint32_t)E;
        pc.u[3] = (uint32_t)cfg.hc_count;
        pc.u[4] = (uint32_t)M;
        dispatch(p_hc_init_, ((uint32_t)M * (uint32_t)E + 255) / 256, pc, "pre hc init");
    }
    bool pending_post_ffn = false; // layer i-1 deferred its post_ffn norm + residual
    for (int i = 0; i < n_layers; i++) {
        cap_layer = i;
        // record layer 0 AND the first attention layer: layer 0 of qwen35moe is SSM,
        // and the MoE cost of attn layers (skewed token counts) was invisible to the
        // old 1.8 s vs 1.06 s accounting gap
        prof_l0 = profile_; // full per-dispatch table (pool holds ~4000)
        const Layer& L = layers_[(size_t)i];
        if (arch_ == "gemma4") {
            // ---- Gemma4 decoder layer ----
            const int l_hd = cfg.g4.head_dim[(size_t)i];
            const int l_kv = cfg.g4.kv_heads[(size_t)i];
            const uint32_t l_q_rows = (uint32_t)(cfg.n_heads * l_hd);
            const uint32_t l_k_rows = (uint32_t)(l_kv * l_hd);
            // Attention input norm -> Q/K/V.
            rmsnorm(act_off_.X, act_off_.XB, L.attn_norm, (uint32_t)E);
            quantize(act_off_.XB, (uint32_t)M * (uint32_t)E, (M > 1) ? (uint32_t)E : 0u, false);
            gemm(L.qkv_q, L.qkv_s, l_q_rows, (uint32_t)E, act_off_.QKV, (uint32_t)qkv_rows,
                 "pre gemma4 q", L.fmt_qkv);
            gemm(L.k_q, L.k_s, l_k_rows, (uint32_t)E, act_off_.QKV + l_q_rows,
                 (uint32_t)qkv_rows, "pre gemma4 k", L.fmt_k);
            if (L.has_v_proj)
                gemm(L.v_q, L.v_s, l_k_rows, (uint32_t)E,
                     act_off_.QKV + l_q_rows + l_k_rows, (uint32_t)qkv_rows,
                     "pre gemma4 v", L.fmt_v);
            const uint32_t qsrc = act_off_.QKV;
            const uint32_t ksrc = act_off_.QKV + l_q_rows;
            const uint32_t vsrc = ksrc + l_k_rows;
            auto rms_heads = [&](uint32_t src, uint32_t dst, uint32_t w_off, uint32_t n,
                                 uint32_t rows, const char* label) {
                PC pc{};
                pc.u[0] = src;
                pc.u[1] = dst;
                pc.u[2] = w_off;
                pc.u[3] = n;
                pc.u[4] = rows;
                memcpy(&pc.u[5], &cfg.rms_eps, 4);
                pc.u[6] = (uint32_t)qkv_rows;
                pc.u[7] = 0;
                dispatch(p_rms_heads_, (uint32_t)M * rows, pc, label);
            };
            rms_heads(qsrc, qsrc, L.q_norm, (uint32_t)l_hd, (uint32_t)cfg.n_heads,
                      "pre gemma4 q_norm");
            rms_heads(ksrc, ksrc, L.k_norm, (uint32_t)l_hd, (uint32_t)l_kv,
                      "pre gemma4 k_norm");
            rms_heads(L.has_v_proj ? vsrc : ksrc, vsrc, UINT32_MAX, (uint32_t)l_hd,
                      (uint32_t)l_kv, "pre gemma4 v_norm");
            {
                PC pc{};
                pc.u[0] = qsrc;
                pc.u[1] = ksrc;
                pc.u[2] = (uint32_t)cfg.n_heads;
                pc.u[3] = (uint32_t)l_kv;
                pc.u[4] = (uint32_t)l_hd;
                pc.u[5] = (uint32_t)(L.sliding ? invfreq_off_ : cfg.g4.invfreq_full_off);
                pc.u[6] = (uint32_t)qkv_rows;
                pc.u[7] = (uint32_t)cfg.g4.n_rot[(size_t)i];
                dispatch(p_rope_b_, (uint32_t)M * (uint32_t)(cfg.n_heads + l_kv), pc,
                         "pre gemma4 rope");
            }
            {
                PC pc{};
                pc.u[0] = ksrc;
                pc.u[1] = vsrc;
                pc.u[2] = (uint32_t)L.kv_slot;
                pc.u[3] = (uint32_t)l_kv;
                pc.u[4] = (uint32_t)l_hd;
                pc.u[5] = (uint32_t)cfg.ctx;
                pc.u[6] = (uint32_t)qkv_rows;
                dispatch(p_kvstore_b_,
                         (uint32_t)M * (((uint32_t)(l_kv * l_hd) + 255u) / 256u), pc,
                         "pre gemma4 kv_store");
            }
            {
                PC pc{};
                pc.u[0] = qsrc;
                pc.u[1] = act_off_.ATTN;
                pc.u[2] = (uint32_t)L.kv_slot;
                pc.u[3] = (uint32_t)cfg.n_heads;
                pc.u[4] = (uint32_t)l_kv;
                pc.u[5] = (uint32_t)l_hd;
                pc.u[6] = (uint32_t)cfg.ctx;
                pc.u[7] = (uint32_t)qkv_rows; // qstride (variable per layer)
                pc.u[8] = UINT32_MAX;         // no attention sinks
                pc.u[9] = attn_window(L.sliding, cfg.sliding_window);
                const int gqa = cfg.n_heads / l_kv;
                const bool small_hd = (l_hd == 128 || l_hd == 256);
                const bool fa2 = !getenv("AULTRAI_ATTN_OLD") && gqa <= 8 && small_hd;
                const bool split_m = M >= 1 && M <= 8 && small_hd && l_hd != 512 && gqa >= 1 && gqa <= 16 &&
                                     !getenv("AULTRAI_ATTN_OLD") &&
                                     !getenv("AULTRAI_NO_ATTN_SPLIT") &&
                                     p_attn_combine_ != VK_NULL_HANDLE;
                PC ps = pc;
                ps.u[11] = attn_scale_bits;
                if (split_m) {
                    if (M == 1) {
                        dispatch2(p_attn_pre_, (uint32_t)l_kv, 48u, ps, "pre gemma4 attn");
                        dispatch(p_attn_combine_, (uint32_t)cfg.n_heads, ps,
                                 "pre gemma4 attn combine");
                    } else {
                        dispatch3(p_attn_pre_, (uint32_t)l_kv, 48u, (uint32_t)M, ps,
                                  "pre gemma4 attn");
                        dispatch2(p_attn_combine_, (uint32_t)cfg.n_heads, (uint32_t)M, ps,
                                  "pre gemma4 attn combine");
                    }
                } else if (fa2) {
                    PC p2 = ps;
                    p2.u[10] = attn_scale_bits; // attn_prefill2 QK scale slot
                    p2.u[11] = 0u;              // no relative bias extent
                    dispatch(p_attn_pre2_, (uint32_t)M * (uint32_t)l_kv, p2,
                             "pre gemma4 attn");
                } else {
                    dispatch(p_attn_pre_, (uint32_t)M * (uint32_t)cfg.n_heads, ps,
                             "pre gemma4 attn");
                }
            }
            quantize(act_off_.ATTN, (uint32_t)M * l_q_rows,
                     (M > 1) ? l_q_rows : 0u, false);
            gemm(L.wo_q, L.wo_s, (uint32_t)E, l_q_rows, act_off_.RES, (uint32_t)E,
                 "pre gemma4 wo", L.fmt_wo);
            rmsnorm_eps(act_off_.RES, act_off_.RES, L.post_attn_norm, (uint32_t)E,
                        cfg.rms_eps);
            residual((uint32_t)E);
            // Dense shared MLP (ffn_gate/up/down, GELU).
            rmsnorm(act_off_.X, act_off_.XB, L.ffn_norm, (uint32_t)E);
            quantize(act_off_.XB, (uint32_t)M * (uint32_t)E, (M > 1) ? (uint32_t)E : 0u,
                     false);
            gemm(L.gu_q, L.gu_s, (uint32_t)F, (uint32_t)E, act_off_.GU, (uint32_t)F,
                 "pre gemma4 mlp gate", L.fmt_gu);
            gemm(L.gu2_q, L.gu2_s, (uint32_t)F, (uint32_t)E, act_off_.UP, (uint32_t)F,
                 "pre gemma4 mlp up", L.fmt_gu2);
            {
                PC pc{};
                pc.u[0] = act_off_.GU;
                pc.u[1] = act_off_.UP;
                pc.u[2] = (uint32_t)F;
                pc.u[3] = (uint32_t)F;
                pc.u[4] = (uint32_t)F;
                dispatch(p_geglu_b_, (uint32_t)M * (((uint32_t)F + 255u) / 256u), pc,
                         "pre gemma4 mlp geglu");
            }
            quantize(act_off_.GU, (uint32_t)M * (uint32_t)F, (M > 1) ? (uint32_t)F : 0u,
                     false);
            gemm(L.wd_q, L.wd_s, (uint32_t)E, (uint32_t)F, act_off_.G4_MLP, (uint32_t)E,
                 "pre gemma4 mlp down", L.fmt_wd);
            rmsnorm_eps(act_off_.G4_MLP, act_off_.G4_MLP, L.post_ffn_norm_1, (uint32_t)E,
                        cfg.rms_eps);
            // Routed experts.
            rmsnorm(act_off_.X, act_off_.XB, L.pre_ffn_norm_2, (uint32_t)E);
            quantize(act_off_.XB, (uint32_t)M * (uint32_t)E, (M > 1) ? (uint32_t)E : 0u,
                     false);
            {
                PC pc{};
                pc.u[0] = act_off_.X;
                pc.u[1] = act_off_.G4_RIN;
                pc.u[2] = L.rt_scale;
                pc.u[3] = (uint32_t)E;
                pc.u[4] = (uint32_t)M;
                memcpy(&pc.u[5], &cfg.rms_eps, 4);
                dispatch(p_g4_router_prep_, (uint32_t)M, pc, "pre gemma4 router_prep");
            }
            zero_f(act_off_.RES, (uint32_t)M * (uint32_t)E);
            {
                PreDispatch pd{dispatch, dispatch2, dispatch3, gemm,
                               [&](uint32_t s, uint32_t n) { quantize(s, n, 0u, false); }};
                pd.hold_bar = nullptr;
                pd.xb_dup_blk = 0u;
                emit_pre_moe(cb, L, M, pd);
            }
            rmsnorm_eps(act_off_.RES, act_off_.RES, L.post_ffn_norm_2, (uint32_t)E,
                        cfg.rms_eps);
            {
                PC pc{};
                pc.u[0] = act_off_.RES;
                pc.u[1] = act_off_.G4_MLP;
                pc.u[2] = (uint32_t)M * (uint32_t)E;
                dispatch(p_add_, ((uint32_t)M * (uint32_t)E + 255u) / 256u, pc,
                         "pre gemma4 ffn sum");
            }
            rmsnorm_eps(act_off_.RES, act_off_.RES, L.post_ffn_norm, (uint32_t)E,
                        cfg.rms_eps);
            residual((uint32_t)E);
            {
                PC pc{};
                pc.u[0] = act_off_.X;
                pc.u[1] = (uint32_t)M * (uint32_t)E;
                pc.u[2] = L.out_scale;
                dispatch(p_scale_vec_, ((uint32_t)M * (uint32_t)E + 255u) / 256u, pc,
                         "pre gemma4 layer scale");
            }
            continue;
        }
        bool ffn_q8_done = false;
        const bool attn_all_cm =
            !L.is_ssm && !L.is_conv && (cfg.n_expert || caps_.sep_qkv) && !q35 &&
            is_fused_cm(L.fmt_qkv, (uint32_t)q_rows, (uint32_t)E) &&
            is_fused_cm(L.fmt_k, (uint32_t)k_rows, (uint32_t)E) &&
            is_fused_cm(L.fmt_v, (uint32_t)k_rows, (uint32_t)E) &&
            (!caps_.gated_attn || is_fused_cm(L.fmt_ag, (uint32_t)q_rows, (uint32_t)E));
        if (caps_.qwen4 && i == cfg.ple_layer && !getenv("AULTRAI_Q4_NO_PLE")) ple_step(L);
        if (caps_.qwen4 && i == cfg.ple_layer) dbg_copy(act_off_.HC, 128 + 8192, 8192); // HC after PLE
        if (caps_.qwen4)
            hc_mix_step(L.hca_up_q, L.hca_up_s, L.hca_dn_q, L.hca_dn_s, L.fmt_hca_up, L.fmt_hca_dn,
                        L.hca_norm, act_off_.HC_INJA);
        else if (pending_post_ffn) {
            // Fused deferred post_ffw_norm(layer i-1) + residual + attn_norm(layer i).
            const Layer& P = layers_[(size_t)(i - 1)];
            post_rms_q8(act_off_.RES, P.post_ffn_norm, cfg.post_rms_eps, L.attn_norm,
                        cfg.rms_eps, (uint32_t)E, act_off_.X, act_off_.XB, attn_all_cm);
            pending_post_ffn = false;
        } else {
            rms_q8(act_off_.X, act_off_.XB, L.attn_norm, (uint32_t)E, UINT32_MAX, attn_all_cm);
        }
        if (i == 0) { // DEBUG: layer-0 HC mix values (AULTRAI_DBG_HC)
            dbg_copy(act_off_.HC_XN, 0, 8);
            for (int s = 0; s < cfg.hc_count; s++) dbg_copy(act_off_.HC_XN + (uint32_t)s * (uint32_t)E,
                                                           76 + 8 * (uint32_t)s, 8);
            dbg_copy(act_off_.HC_INJA, 8, 4);
            dbg_copy(act_off_.HC_LOWC, 12, 8);
            dbg_copy(act_off_.HC_GATE, 20, 1);
            dbg_copy(act_off_.HC_GATE + 2048, 21, 1);
            dbg_copy(act_off_.HC_GATE + 4096, 22, 1);
            dbg_copy(act_off_.HC_GATE + 6144, 23, 1);
            dbg_copy(act_off_.XB, 24, 8);
            dbg_copy(act_off_.HC_LOW, 68, 8);
        }
        if (L.is_ssm) {
            if (!skip_ssm) {
            if (!skip_ssm_gemm) {
            if (allow_sib && M <= 5) hold_barrier = true; // qkv/gate/alpha+beta read XB
            gemm(L.qkv_q, L.qkv_s, (uint32_t)ssm_ch, (uint32_t)E, act_off_.SQKV, (uint32_t)ssm_ch,
                 "pre gemm qkv", L.fmt_qkv);
            gemm(L.ag_q, L.ag_s, (uint32_t)cfg.ssm_inner, (uint32_t)E, act_off_.SGATE,
                 (uint32_t)cfg.ssm_inner, "pre gemm gate", L.fmt_ag);
            gemm(L.al_q, L.al_s, (uint32_t)cfg.ssm_dt_rank, (uint32_t)E, act_off_.SAB,
                 (uint32_t)(2 * cfg.ssm_dt_rank), "pre gemm alpha", L.fmt_al);
            if (hold_barrier) hold_barrier = false;
            gemm(L.be_q, L.be_s, (uint32_t)cfg.ssm_dt_rank, (uint32_t)E,
                 act_off_.SAB + (uint32_t)cfg.ssm_dt_rank, (uint32_t)(2 * cfg.ssm_dt_rank),
                 "pre gemm beta", L.fmt_be);
            }
            if (!skip_ssm_aux && allow_sib && M <= 5) hold_barrier = true; // prep vs conv
            if (!skip_ssm_aux) ssm_prep(L);
            if (!skip_ssm_aux && hold_barrier) hold_barrier = false;
            if (!skip_ssm_aux) ssm_conv(act_off_.SQKV, act_off_.SCONV, L);
            if (!skip_ssm_scan) ssm_scan(act_off_.SCONV, act_off_.SOUT, L);
            if (!skip_ssm_aux) {
                ssm_norm(act_off_.SOUT, act_off_.SGATE, L, fuse_ssm_nrm);
                if (!fuse_ssm_nrm) quantize(act_off_.SOUT, (uint32_t)M * cfg.ssm_inner);
            }
            if (!skip_ssm_gemm)
                gemm(L.so_q, L.so_s, (uint32_t)E, (uint32_t)cfg.ssm_inner, act_off_.RES,
                     (uint32_t)E, "pre gemm ssm out", L.fmt_so);
            } // AULTRAI_SKIP_SSM
        } else if (L.is_conv) {
            // LFM2 shortconv layer: in_proj -> [b|c|x], depthwise conv, gate, out_proj
            gemm(L.sc_q, L.sc_s, 3u * (uint32_t)E, (uint32_t)E, act_off_.SC_IN,
                 3u * (uint32_t)E, "pre sc in", L.fmt_sc);
            shortconv(L);
            quantize(act_off_.SC_OUT, (uint32_t)M * (uint32_t)E);
            gemm(L.so2_q, L.so2_s, (uint32_t)E, (uint32_t)E, act_off_.RES, (uint32_t)E,
                 "pre sc out", L.fmt_so2);
        } else if (skip_attn) { /* AULTRAI_SKIP_ATTN: timing gate, output is garbage */ }
        else {
            if ((cfg.n_expert || caps_.sep_qkv) && !q35) {
                // qwen3moe keeps q/k/v separate (own formats); one GEMM each.
                // A hybrid arch with experts (qwen3next) must use the q|gate branch
                // below instead: its attn_q has 2*q_rows rows.
                //
                // NODE-qkv (AULTRAI_Q8_GEMV_S3=1, M=1): the three matrices share
                // K and QKV[0..qkv_rows) is contiguous, so one row-GEMV dispatch
                // does q|k|v with three bases (Q8_0), or q|k in one Q4_K select
                // dispatch and v on the existing Q6_K row GEMV.
                if (s3 && M == 1 && L.fmt_qkv == 0 && L.fmt_k == 0 && L.fmt_v == 0 &&
                    p_gemv_q8_s3_ != VK_NULL_HANDLE) {
                    PC g{};
                    g.u[0] = (uint32_t)(L.qkv_q / 16);
                    g.u[1] = (uint32_t)(L.qkv_s / 2);
                    g.u[2] = (uint32_t)(L.k_q / 16);
                    g.u[3] = (uint32_t)(L.k_s / 2);
                    g.u[4] = (uint32_t)E;
                    g.u[5] = act_off_.QKV;
                    g.u[6] = (uint32_t)qkv_rows;
                    g.u[7] = (uint32_t)(L.v_q / 16);
                    g.u[8] = (uint32_t)(L.v_s / 2);
                    g.u[9] = (uint32_t)q_rows;
                    g.u[10] = (uint32_t)k_rows;
                    g.u[11] = 0xFFFFFFFFu;
                    dispatch(p_gemv_q8_s3_, ((uint32_t)qkv_rows + 3u) / 4u, g, "pre gemm qkv");
                } else if (s3 && M == 1 && L.fmt_qkv == 1 && L.fmt_k == 1 &&
                           p_gemv_q4k_r8_ != VK_NULL_HANDLE &&
                           ((uint32_t)(q_rows + k_rows) % 8u) == 0u) {
                    // Q|K and V read the same XB/aq and write disjoint QKV
                    // ranges; the attn_gate projection (below) is the third
                    // sibling. Hold the barrier across all of them.
                    if (allow_sib && M <= 5) hold_barrier = true;
                    PC g{};
                    g.u[0] = (uint32_t)(L.qkv_q / 16);
                    g.u[1] = act_off_.QKV;
                    g.u[2] = (uint32_t)E;
                    g.u[3] = (uint32_t)(q_rows + k_rows);
                    g.u[4] = 0; // no accumulate
                    g.u[5] = 0; // old r8 body
                    g.u[6] = (uint32_t)(L.k_q / 16); // second slice base
                    g.u[7] = (uint32_t)q_rows;       // first slice rows
                    g.u[8] = 0;                      // raw store
                    dispatch(p_gemv_q4k_r8_, ((uint32_t)(q_rows + k_rows) + 7u) / 8u, g,
                             "pre gemm qkv");
                    if (L.fmt_v == 4 && p_gemv_q6k_ != VK_NULL_HANDLE) {
                        PC gv{};
                        gv.u[0] = (uint32_t)(L.v_q / 16);
                        gv.u[1] = act_off_.QKV + (uint32_t)(q_rows + k_rows);
                        gv.u[2] = (uint32_t)E;
                        gv.u[3] = (uint32_t)k_rows;
                        gv.u[4] = 0;
                        gv.u[5] = (uint32_t)(L.v_s / 2);
                        gv.u[6] = 1u; // 2 rows/warp (8 rows/WG)
                        dispatch(p_gemv_q6k_, ((uint32_t)k_rows + 7u) / 8u, gv, "pre gemm v");
                    } else {
                        gemm(L.v_q, L.v_s, (uint32_t)k_rows, (uint32_t)E,
                             act_off_.QKV + (uint32_t)(q_rows + k_rows), (uint32_t)qkv_rows,
                             "pre gemm v", L.fmt_v);
                    }
                } else {
                    if (allow_sib && (attn_all_cm || M <= 8)) {
                        if (attn_all_cm) cm_activations((uint32_t)E);
                        hold_barrier = true;
                    }
                    gemm(L.qkv_q, L.qkv_s, (uint32_t)q_rows, (uint32_t)E, act_off_.QKV,
                         (uint32_t)qkv_rows, "pre gemm qkv", L.fmt_qkv);
                    gemm(L.k_q, L.k_s, (uint32_t)k_rows, (uint32_t)E, act_off_.QKV + (uint32_t)q_rows,
                         (uint32_t)qkv_rows, "pre gemm k", L.fmt_k);
                    if (!caps_.gated_attn && hold_barrier) hold_barrier = false;
                    gemm(L.v_q, L.v_s, (uint32_t)k_rows, (uint32_t)E,
                         act_off_.QKV + (uint32_t)(q_rows + k_rows), (uint32_t)qkv_rows,
                         "pre gemm v", L.fmt_v);
                }
            } else if (q35) {
                if (allow_sib && M <= 5) hold_barrier = true; // qkv/k/v read XB, write disjoint QKV
                gemm(L.qkv_q, L.qkv_s, (uint32_t)(2 * q_rows), (uint32_t)E, act_off_.QKV,
                     (uint32_t)qkv_rows, "pre gemm qkv", L.fmt_qkv);
                gemm(L.k_q, L.k_s, (uint32_t)k_rows, (uint32_t)E, act_off_.QKV + (uint32_t)(2 * q_rows),
                     (uint32_t)qkv_rows, "pre gemm k", L.fmt_k);
                if (hold_barrier) hold_barrier = false;
                gemm(L.v_q, L.v_s, (uint32_t)k_rows, (uint32_t)E,
                     act_off_.QKV + (uint32_t)(2 * q_rows + k_rows), (uint32_t)qkv_rows,
                     "pre gemm v", L.fmt_v);
            } else {
                gemm(L.qkv_q, L.qkv_s, (uint32_t)qkv_rows, (uint32_t)E, act_off_.QKV, (uint32_t)qkv_rows,
                     "pre gemm qkv", L.fmt_qkv);
            }
            const bool gate_fused =
                caps_.gated_attn && !q35 && M == 1 && s3 &&
                ((L.fmt_ag == 0 && p_gemv_q8_s3_ != VK_NULL_HANDLE) ||
                 (L.fmt_ag == 1 && p_gemv_q4k_r8_ != VK_NULL_HANDLE));
            if (caps_.gated_attn && !gate_fused) {
                // Last of the Q|K - V - gate sibling trio: releasing here makes
                // this dispatch emit the barrier that orders all three.
                if (hold_barrier) hold_barrier = false;
                gemm(L.ag_q, L.ag_s, (uint32_t)q_rows, (uint32_t)E, act_off_.GATE,
                     (uint32_t)q_rows, "pre attn gate", L.fmt_ag);
            } else if (hold_barrier) {
                // gate fused after attention: close the Q|K/V hold explicitly
                // before q_norm/rope read QKV.
                hold_barrier = false;
                if (!nobarrier_) vk.barrier(cb);
            }
            uint32_t qsrc = act_off_.QKV, ksrc = act_off_.QKV + (uint32_t)q_rows;
            uint32_t vsrc = ksrc + (uint32_t)k_rows;
            uint32_t qstride = (uint32_t)qkv_rows;
            if (q35) {
                split_qg(act_off_.QKV, act_off_.Q, act_off_.GATE, (uint32_t)qkv_rows);
                qsrc = act_off_.Q;
                ksrc = act_off_.QKV + (uint32_t)(2 * q_rows);
                vsrc = ksrc + (uint32_t)k_rows;
                qstride = (uint32_t)q_rows;
            }
            if (caps_.qkv_bias) { // qwen2: y = W x + b before norm/rope
                if (hold_barrier) hold_barrier = false; // bias reads every QKV row just written
                PC pc{};
                pc.u[0] = act_off_.QKV;
                pc.u[1] = L.qkv_bias;
                pc.u[2] = (uint32_t)qkv_rows;
                pc.u[3] = (uint32_t)qkv_rows;
                pc.u[4] = (uint32_t)M;
                dispatch(p_bias_add_, (uint32_t)M * (((uint32_t)qkv_rows + 255u) / 256u), pc,
                         "pre qkv_bias");
            }
            const bool fuse_qkrkv = !caps_.no_qk_norm && caps_.rope_norm && !mrope_ &&
                                    qstride == (uint32_t)qkv_rows &&
                                    vsrc == ksrc + (uint32_t)k_rows &&
                                    (uint32_t)cfg.ctx < (1u << 20u) &&
                                    getenv("AULTRAI_NO_FUSE_QKRKV") == nullptr;
            if (fuse_qkrkv) {
                PC pc{};
                pc.u[0] = qsrc;
                pc.u[1] = ksrc;
                pc.u[2] = (uint32_t)cfg.n_heads;
                pc.u[3] = (uint32_t)cfg.n_kv_heads;
                pc.u[4] = (uint32_t)HD;
                pc.u[5] = invfreq_off_;
                pc.u[6] = (uint32_t)qkv_rows;
                pc.u[7] = L.has_rope ? (uint32_t)cfg.n_rot : 0u;
                pc.u[8] = L.q_norm;
                pc.u[9] = L.k_norm;
                memcpy(&pc.u[10], &cfg.rms_eps, 4);
                pc.u[11] = ((uint32_t)L.kv_slot << 20u) | (uint32_t)cfg.ctx;
                dispatch(p_rope_norm_b_,
                         (uint32_t)M * (uint32_t)(cfg.n_heads + cfg.n_kv_heads), pc,
                         "pre qk_norm+rope+kv");
            } else {
            if (!caps_.no_qk_norm) {
            if (allow_sib) hold_barrier = true; // q_norm vs k_norm (disjoint)
            {
                PC pc{};
                pc.u[0] = qsrc;
                pc.u[1] = qsrc;
                pc.u[2] = L.q_norm;
                pc.u[3] = (uint32_t)HD;
                pc.u[4] = (uint32_t)cfg.n_heads;
                memcpy(&pc.u[5], &cfg.rms_eps, 4);
                pc.u[6] = qstride;
                pc.u[7] = 0;
                dispatch(p_rms_heads_, (uint32_t)M * cfg.n_heads, pc, "pre q_norm");
            }
            if (hold_barrier) hold_barrier = false;
            {
                PC pc{};
                pc.u[0] = ksrc;
                pc.u[1] = ksrc;
                pc.u[2] = L.k_norm;                pc.u[3] = (uint32_t)HD;
                pc.u[4] = (uint32_t)cfg.n_kv_heads;
                memcpy(&pc.u[5], &cfg.rms_eps, 4);
                pc.u[6] = (uint32_t)qkv_rows;
                pc.u[7] = 0;
                dispatch(p_rms_heads_, (uint32_t)M * cfg.n_kv_heads, pc, "pre k_norm");
            }
            } // caps_.no_qk_norm
            if (L.has_rope) {
            if (allow_sib) hold_barrier = true; // rope q vs rope k (disjoint)
            {
                PC pc{};
                pc.u[0] = qsrc;
                pc.u[1] = 0;
                pc.u[2] = (uint32_t)cfg.n_heads;
                pc.u[3] = 0;
                pc.u[4] = (uint32_t)HD;
                pc.u[5] = invfreq_off_;
                pc.u[6] = qstride;
                pc.u[7] = (uint32_t)cfg.n_rot;
                if (mrope_) {
                    pc.u[8] = imgpos_off_;
                    pc.u[9] = 65536u;
                    memcpy(&pc.u[10], &cfg.rope_theta, 4);
                }
                dispatch(mrope_ ? p_rope_m_ : (caps_.rope_norm ? p_rope_norm_b_ : p_rope_b_),
                         (uint32_t)M * cfg.n_heads, pc, "pre rope q");
            }
            if (hold_barrier) hold_barrier = false;
            {
                PC pc{};
                pc.u[0] = 0;
                pc.u[1] = ksrc;
                pc.u[2] = 0;
                pc.u[3] = (uint32_t)cfg.n_kv_heads;
                pc.u[4] = (uint32_t)HD;
                pc.u[5] = invfreq_off_;
                pc.u[6] = (uint32_t)qkv_rows;
                pc.u[7] = (uint32_t)cfg.n_rot;
                if (mrope_) {
                    pc.u[8] = imgpos_off_;
                    pc.u[9] = 65536u;
                    memcpy(&pc.u[10], &cfg.rope_theta, 4);
                }
                dispatch(mrope_ ? p_rope_m_ : (caps_.rope_norm ? p_rope_norm_b_ : p_rope_b_),
                         (uint32_t)M * cfg.n_kv_heads, pc, "pre rope k");
            }
            } // L.has_rope (flint's full-attention layers are NoPE)
            {
                PC pc{};
                pc.u[0] = ksrc;
                pc.u[1] = vsrc;
                pc.u[2] = (uint32_t)L.kv_slot;
                pc.u[3] = (uint32_t)cfg.n_kv_heads;
                pc.u[4] = (uint32_t)HD;
                pc.u[5] = (uint32_t)cfg.ctx;
                pc.u[6] = (uint32_t)qkv_rows;
                dispatch(p_kvstore_b_, (uint32_t)M * (((uint32_t)(cfg.n_kv_heads * HD) + 255) / 256),
                         pc, "pre kv_store");
            }
            } // fuse_qkrkv
            {
                PC pc{};
                pc.u[0] = qsrc;
                pc.u[1] = act_off_.ATTN;
                pc.u[2] = (uint32_t)L.kv_slot;
                pc.u[3] = (uint32_t)cfg.n_heads;
                pc.u[4] = (uint32_t)cfg.n_kv_heads;
                pc.u[5] = (uint32_t)HD;
                pc.u[6] = (uint32_t)cfg.ctx;
                pc.u[7] = q35 ? (uint32_t)q_rows : 0;
                pc.u[8] = L.attn_sinks; // flint learned attention sinks (wf offset)
                pc.u[9] = attn_window(L.sliding, cfg.sliding_window);
                // attn_prefill2: GQA-fused online softmax (one warp per row x kv-head).
                // Falls back to attn_prefill for group>8 / hd not 128 or 256 (the kernel
                // owns dims 2*lane{,+1} and +128) or AULTRAI_ATTN_OLD.
                const int gqa = cfg.n_heads / std::max(1, cfg.n_kv_heads);
                const bool fa2 = !getenv("AULTRAI_ATTN_OLD") && gqa <= 8 &&
                                 (cfg.head_dim == 128 || cfg.head_dim == 256);
                // attn_prefill3 (GQA-16 tiled arm, default ON for prefill): shares
                // one K/V tile across the 16 heads of a KV group + 2 rows. Runs when
                // gqa==16 / hd==128 / M>1 and the pipeline is embedded; other shapes
                // fall back silently (normal, not an error). AULTRAI_NO_ATTN16
                // or AULTRAI_ATTN_OLD restores the old path; explicitly setting
                // AULTRAI_ATTN16 only forces the arm and warns once if the
                // prefill shape cannot use it.
                const bool want16 = getenv("AULTRAI_ATTN16") != nullptr;
                const bool no16 = getenv("AULTRAI_NO_ATTN16") != nullptr;
                // M=1 decode runs the same arm behind an opt-in flag (default off):
                // one KV head + one row per workgroup removes the x16 K/V re-read.
                const bool m1_16 = M == 1 && getenv("AULTRAI_ATTN_M1_SHAPE16") != nullptr;
                // Prefill only by default: this builder also emits the M=1 decode
                // graph (mrows=-1); decode must keep its existing attention kernel
                // unless AULTRAI_ATTN_M1_SHAPE16 opts in.
                const bool shape16 = (M > 8 || m1_16) && coopmat_ && !getenv("AULTRAI_NO_ATTN_CM") && gqa == 16 && cfg.head_dim == 128 &&
                                     p_attn_pre3_ != VK_NULL_HANDLE;
                const bool fa16 = !no16 && !getenv("AULTRAI_ATTN_OLD") && shape16;
                if (want16 && !no16 && M > 1 && !shape16) {
                    static bool attn16_warned = false;
                    if (!attn16_warned) {
                        attn16_warned = true;
                        logi("[pre attn] AULTRAI_ATTN16 ignored: need gqa==16, "
                             "head_dim==128, embedded attn_prefill3 (gqa=%d hd=%d pipe=%d)",
                             gqa, cfg.head_dim, (int)(p_attn_pre3_ != VK_NULL_HANDLE));
                    }
                }
                // M=1 RDNA Split-K + GQA decode arm: 2D grid (n_kv_heads x 48),
                // shares each 16 KB K/V tile across all Q heads in the GQA group and
                // uses rows [1..49] of act_off_.ATTN as partial scratch.
                // AULTRAI_NO_ATTN_SPLIT=1 / AULTRAI_ATTN_OLD=1 restore the old path.
                const bool split_m =
                    M >= 1 && M <= 8 && kPrefillMax >= 49 + M && !caps_.rel_bias &&
                    !getenv("AULTRAI_ATTN_OLD") &&
                    !getenv("AULTRAI_NO_ATTN_SPLIT") && !m1_16 &&
                    p_attn_combine_ != VK_NULL_HANDLE &&
                    gqa >= 1 && gqa <= 16 && (cfg.head_dim == 128 || cfg.head_dim == 256);

                PC ps = pc;
                ps.u[11] = attn_scale_bits; // attn_pre: Granite QK scale (old _pad11 slot)
                if (fa16) {
                    PC p3 = ps;
                    p3.u[10] = attn_scale_bits; // attn_prefill3: rel_bias_off slot
                    dispatch(p_attn_pre3_,
                             (((uint32_t)M + 3u) / 4u) * (uint32_t)cfg.n_kv_heads, p3,
                             "pre attn");
                } else if (split_m) {
                    if (M == 1) {
                        dispatch2(p_attn_pre_, (uint32_t)cfg.n_kv_heads, 48u, ps, "pre attn");
                        dispatch(p_attn_combine_, (uint32_t)cfg.n_heads, ps, "pre attn combine");
                    } else if (kPrefillMax >= M * 50) {
                        dispatch3(p_attn_pre_, (uint32_t)cfg.n_kv_heads, 48u, (uint32_t)M, ps,
                                  "pre attn");
                        dispatch2(p_attn_combine_, (uint32_t)cfg.n_heads, (uint32_t)M, ps,
                                  "pre attn combine");
                    } else {
                        for (uint32_t r = 0; r < (uint32_t)M; r++) {
                            PC pcr = ps;
                            pcr.u[10] = ((uint32_t)M << 8u) | r;
                            dispatch2(p_attn_pre_, (uint32_t)cfg.n_kv_heads, 48u, pcr, "pre attn");
                            dispatch(p_attn_combine_, (uint32_t)cfg.n_heads, pcr,
                                     "pre attn combine");
                        }
                    }
                } else if (fa2) {
                    PC p2 = ps;
                    p2.u[10] = attn_scale_bits; // attn_prefill2 reads it when rel_extent == 0
                    dispatch(p_attn_pre2_, (uint32_t)M * (uint32_t)cfg.n_kv_heads, p2,
                             "pre attn");
                } else
                    dispatch(p_attn_pre_, (uint32_t)M * (uint32_t)cfg.n_heads, ps,
                             "pre attn");
            }
            if (gate_fused) {
                // NODE-attn_gate: the gate GEMM moved after attention and folds
                // sigmoid into the store; GATE is never materialised.
                if (L.fmt_ag == 0) {
                    PC g{};
                    g.u[0] = (uint32_t)(L.ag_q / 16);
                    g.u[1] = (uint32_t)(L.ag_s / 2);
                    g.u[2] = 0;
                    g.u[3] = 0;
                    g.u[4] = (uint32_t)E;
                    g.u[5] = 0;
                    g.u[6] = (uint32_t)q_rows;
                    g.u[7] = 0;
                    g.u[8] = 0;
                    g.u[9] = (uint32_t)q_rows;
                    g.u[10] = 0;
                    g.u[11] = act_off_.ATTN;
                    dispatch(p_gemv_q8_s3_, ((uint32_t)q_rows + 3u) / 4u, g, "pre attn gate");
                } else {
                    PC g{};
                    g.u[0] = (uint32_t)(L.ag_q / 16);
                    g.u[1] = 0; // out_off unused with the epilogue
                    g.u[2] = (uint32_t)E;
                    g.u[3] = (uint32_t)q_rows;
                    g.u[4] = 0;
                    g.u[5] = 0;
                    g.u[6] = 0;
                    g.u[7] = (uint32_t)q_rows;
                    g.u[8] = act_off_.ATTN;
                    dispatch(p_gemv_q4k_r8_, ((uint32_t)q_rows + 7u) / 8u, g, "pre attn gate");
                }
                // The epilogue writes the gated float ATTN rows in place; wo
                // still reads aq/asc, so quantize the gated rows (the old
                // unconditional quantize below the gate chain covered this).
                quantize(act_off_.ATTN, (uint32_t)M * q_rows);
            } else if (q35 || caps_.gated_attn) {
                const bool gate_f16 = (M >= 16) && is_fused_cm(L.fmt_wo, (uint32_t)E, (uint32_t)q_rows);
                if (M <= 8 && !skip_quant) {
                    quantize(act_off_.ATTN, (uint32_t)M * (uint32_t)q_rows, (M > 1) ? (uint32_t)q_rows : 0u, false, act_off_.GATE);
                } else {
                    apply_gate(act_off_.ATTN, act_off_.GATE, (uint32_t)M * q_rows,
                               (M > 1) ? (uint32_t)q_rows : 0u, gate_f16);
                    if (gate_f16) {
                        af16_fresh = true;
                        af16_cols = (uint32_t)q_rows;
                    } else {
                        quantize(act_off_.ATTN, (uint32_t)M * q_rows, (M > 1) ? (uint32_t)q_rows : 0u,
                                 M >= 16 && coopmat_);
                    }
                }
            } else {
                quantize(act_off_.ATTN, (uint32_t)M * q_rows, (M > 1) ? (uint32_t)q_rows : 0u,
                         M >= 16 && coopmat_);
            }
            if (s3 && M == 1 && L.fmt_wo == 0 && p_gemv_q8_s3_ != VK_NULL_HANDLE) {
                // NODE-wo: single matrix, same row-GEMV body, contiguous output.
                PC g{};
                g.u[0] = (uint32_t)(L.wo_q / 16);
                g.u[1] = (uint32_t)(L.wo_s / 2);
                g.u[2] = 0;
                g.u[3] = 0;
                g.u[4] = (uint32_t)q_rows;
                g.u[5] = act_off_.RES;
                g.u[6] = (uint32_t)E;
                g.u[7] = 0;
                g.u[8] = 0;
                g.u[9] = (uint32_t)E;
                g.u[10] = 0;
                g.u[11] = 0xFFFFFFFFu;
                dispatch(p_gemv_q8_s3_, ((uint32_t)E + 3u) / 4u, g, "pre gemm wo");
            } else {
                gemm(L.wo_q, L.wo_s, (uint32_t)E, (uint32_t)q_rows, act_off_.RES, (uint32_t)E,
                     "pre gemm wo", L.fmt_wo);
            }
            if (post_rms_ok) {
                // Fused post_attention_norm + residual add + ffn_norm + quantize.
                const bool ffn_gu_cm =
                    !L.is_moe &&
                    is_fused_cm(L.fmt_gu, (uint32_t)F, (uint32_t)E) &&
                    is_fused_cm(L.fmt_gu2, (uint32_t)F, (uint32_t)E);
                post_rms_q8(act_off_.RES, L.post_attn_norm, cfg.post_rms_eps, L.ffn_norm,
                            cfg.rms_eps, (uint32_t)E, act_off_.X, act_off_.XB, ffn_gu_cm);
                ffn_q8_done = true;
            } else if (caps_.sandwich_norm) { // post_attention_norm on the block output, before the residual add
                rmsnorm_eps(act_off_.RES, act_off_.RES, L.post_attn_norm, (uint32_t)E,
                            cfg.post_rms_eps);
            }
        }
        uint32_t xb_dup_blk = 0;
        if (caps_.qwen4) {
            hc_combine(act_off_.HC_INJA, act_off_.RES);
            if (i == 0) { dbg_copy(act_off_.RES, 32, 8); dbg_copy(act_off_.HC, 40, 8);
                          dbg_copy(act_off_.HC, 128 + 2 * 8192, 8192); }
            zero_f(act_off_.X, (uint32_t)M * (uint32_t)E);
            if (!getenv("AULTRAI_SKIP_FFN_HC")) {
                if (M == 1 && L.is_moe && fuse_hc_mix && (q4_shexp_fuse || moe_fuse_q8))
                    xb_dup_blk = 512u;
                hc_mix_step(L.hcf_up_q, L.hcf_up_s, L.hcf_dn_q, L.hcf_dn_s, L.fmt_hcf_up,
                            L.fmt_hcf_dn, L.hcf_norm, act_off_.HC_INJF, xb_dup_blk);
            }
            if (i == 0 && act_off_.TRACE && getenv("AULTRAI_DBG_HC")) { // quantized FFN activation
                PC pc{};
                pc.u[0] = act_off_.TRACE + (uint32_t)(cfg.n_layers + 1) * (uint32_t)E +
                          (uint32_t)cfg.n_expert + 64u + 28800u +
                          2u * (uint32_t)cfg.n_expert_used * (uint32_t)cfg.n_ff_exp;
                pc.u[1] = (uint32_t)E;
                dispatch(p_dbg_aq_, ((uint32_t)E + 255) / 256, pc, "dbg aq");
            }
            if (i == 0) { dbg_copy(act_off_.XB, 104, 8); dbg_copy(act_off_.XB, 128 + 3 * 8192, 2048); } // FFN mixed
        } else if (!ffn_q8_done) {
            rms_q8(act_off_.X, act_off_.XB, L.ffn_norm, (uint32_t)E, act_off_.RES);
        }
        if (L.is_moe) {
            auto qwrap = [&](uint32_t s, uint32_t n) { quantize(s, n, 0u, false); };
            PreDispatch pd{dispatch, dispatch2, dispatch3, gemm, qwrap};
            pd.hold_bar = (allow_sib && M <= 5) ? &hold_barrier : nullptr;
            pd.xb_dup_blk = xb_dup_blk;
            emit_pre_moe(cb, L, M, pd);
            af16_fresh = false;
            if (i == 0 && act_off_.TRACE && getenv("AULTRAI_DBG_HC")) { // MoE swiglu + up
                const uint32_t na = (uint32_t)cfg.n_expert_used * (uint32_t)cfg.n_ff_exp;
                dbg_copy(act_off_.MOE_GU, 28800, na);
                dbg_copy(act_off_.MOE_UP, 28800 + na, na);
            }
        } else {
        const bool ffn_gu_cm =
            is_fused_cm(L.fmt_gu, (uint32_t)F, (uint32_t)E) &&
            is_fused_cm(L.fmt_gu2, (uint32_t)F, (uint32_t)E);
        if (allow_sib && (M <= 8 || ffn_gu_cm)) {
            if (ffn_gu_cm) cm_activations((uint32_t)E);
            hold_barrier = true; // gate/up share XB/af16, disjoint outputs
        }
        gemm(L.gu_q, L.gu_s, (uint32_t)F, (uint32_t)E, act_off_.GU, (uint32_t)F, "pre gemm gate",
             L.fmt_gu);
        if (hold_barrier) hold_barrier = false;
        gemm(L.gu2_q, L.gu2_s, (uint32_t)F, (uint32_t)E, act_off_.UP, (uint32_t)F, "pre gemm up",
             L.fmt_gu2);
        if ((M == 1 || (M <= 8 && (F % 64) == 0)) && !skip_quant && p_swiglu_q8_ != VK_NULL_HANDLE &&
            getenv("AULTRAI_NO_FUSED_SWIGLU_Q8") == nullptr) {
            PC pc{};
            pc.u[0] = act_off_.GU;
            pc.u[1] = act_off_.UP;
            pc.u[2] = (uint32_t)M * (uint32_t)F;
            pc.u[3] = 0; // dstq_off (aq)
            pc.u[4] = 0; // dsts_off (asc)
            pc.u[5] = 0; // sums_off (asum)
            pc.u[6] = (M > 1) ? (uint32_t)F : 0u;
            af16_fresh = false;
            dispatch(p_swiglu_q8_, ((uint32_t)M * (uint32_t)F + 63u) / 64u, pc, "pre swiglu+q8");
        } else {
            const bool dn_f16 = (M >= 16) && is_fused_cm(L.fmt_wd, (uint32_t)E, (uint32_t)F);
            {
                PC pc{};
                pc.u[0] = act_off_.GU;
                pc.u[1] = act_off_.UP;
                pc.u[2] = (uint32_t)F;
                pc.u[3] = (uint32_t)F;
                pc.u[4] = (uint32_t)F;
                pc.u[5] = dn_f16 ? 1u : 0u;
                dispatch(p_swiglu_b_, (uint32_t)M * (((uint32_t)F + 255) / 256), pc, "pre swiglu");
            }
            if (dn_f16) {
                af16_fresh = true;
                af16_cols = (uint32_t)F;
            } else {
                quantize(act_off_.GU, (uint32_t)M * F, (M > 1) ? (uint32_t)F : 0u,
                         M >= 16 && coopmat_);
            }
        }
        gemm(L.wd_q, L.wd_s, (uint32_t)E, (uint32_t)F, act_off_.RES, (uint32_t)E, "pre gemm down",
             L.fmt_wd);
        // Defer post_ffw_norm + residual into the start of layer i+1 (fused with
        // attn_norm). The last layer keeps the existing path so the head norm
        // still sees the final residual.
        const bool fuse_tail_head =
            post_rms_ok && (i + 1 == n_layers) && M == 1 && with_head && !getenv("AULTRAI_SKIP_HEAD");
        const bool defer_post_ffn =
            post_rms_ok && ((i + 1 < n_layers) || fuse_tail_head) &&
            !(dspark_ && dspark_->plane_of(i) >= 0) &&
            !(act_off_.TRACE && getenv("AULTRAI_X_TRACE_OLD"));
        if (caps_.sandwich_norm && !defer_post_ffn) // post_ffw_norm on the block output, before the residual add
            rmsnorm_eps(act_off_.RES, act_off_.RES, L.post_ffn_norm, (uint32_t)E, cfg.post_rms_eps);
        if (!caps_.qwen4 && !defer_post_ffn) residual((uint32_t)E);
        if (defer_post_ffn) pending_post_ffn = true;
        }
        if (dspark_) { // P4.2 DSpark hidden-state capture (post-layer residual X)
            const int plane = dspark_->plane_of(i);
            if (plane >= 0) {
                PC pc{};
                pc.u[0] = act_off_.X;
                pc.u[1] = act_off_.DSPARK_CAP;
                pc.u[2] = (uint32_t)E;
                pc.u[3] = (uint32_t)plane;
                pc.u[4] = (uint32_t)dspark_->planes() * (uint32_t)E;
                const uint32_t per_row = ((uint32_t)E + 255u) / 256u;
                dispatch(p_dspark_cap_, (uint32_t)M * per_row, pc, "pre dspark capture");
            }
        }
        if (caps_.qwen4 && !getenv("AULTRAI_SKIP_FFN_HC")) hc_combine(act_off_.HC_INJF, act_off_.X);
        if (caps_.qwen4 && i == 0) { // DEBUG: FFN block output and final residual
            dbg_copy(act_off_.X, 48, 8);
            dbg_copy(act_off_.HC, 56, 8);
            dbg_copy(act_off_.HC_INJF, 64, 4);
            dbg_copy(act_off_.HC, 128, 8192); // full HC after layer 0 (PLE input)
            dbg_copy(act_off_.X, 128 + 3 * 8192 + 2048, 2048); // MoE block output
        }
        if (caps_.qwen4 && act_off_.TRACE) { // per-layer HC mean: matches the reference layer input
            PC pc{};
            pc.u[0] = act_off_.HC;
            pc.u[1] = act_off_.TRACE + (uint32_t)i * (uint32_t)E;
            pc.u[2] = (uint32_t)E;
            pc.u[3] = (uint32_t)cfg.hc_count;
            pc.u[4] = 1;
            dispatch(p_hc_mean_, ((uint32_t)E + 255) / 256, pc, "pre trace hc mean");
        }
        if (act_off_.TRACE && getenv("AULTRAI_X_TRACE_OLD")) { // legacy per-layer X trace
            PC pc{};
            pc.u[0] = act_off_.X;
            pc.u[1] = act_off_.TRACE + (uint32_t)i * (uint32_t)E;
            pc.u[2] = (uint32_t)E;
            dispatch(p_trace_x_, ((uint32_t)E + 255) / 256, pc, "pre trace x");
        }
    }
    prof_l0 = profile_;

    if (with_head && !getenv("AULTRAI_SKIP_HEAD")) { // timing gate: logits stay stale,
        // decode budget per part (docs/PERFORMANCE.md); output is garbage by design.
        if (caps_.qwen4) {
            hc_head_step();
            PC c{};
            c.u[0] = act_off_.XB;
            c.u[1] = act_off_.RES;
            c.u[2] = (uint32_t)E;
            c.u[3] = (uint32_t)E;
            c.u[4] = (uint32_t)M;
            c.u[5] = 0xFFFFFFFFu; // dyn[3]
            dispatch(p_copy_row_, ((uint32_t)E + 255) / 256, c, "pre hc head row");
            quantize(act_off_.RES, (uint32_t)E);
        } else if (pending_post_ffn && M == 1 && n_layers > 0) {
            const Layer& P = layers_[(size_t)(n_layers - 1)];
            uint32_t sc_bits = 0;
            if (arch_ == "muse-glimmer" && cfg.logit_scale != 1.0f &&
                !getenv("AULTRAI_NO_LOGIT_SCALE"))
                memcpy(&sc_bits, &cfg.logit_scale, 4);
            post_rms_q8(act_off_.RES, P.post_ffn_norm, cfg.post_rms_eps, out_norm_,
                        cfg.rms_eps, (uint32_t)E, act_off_.X, act_off_.XB, false, sc_bits);
            pending_post_ffn = false;
        } else {
            PC pc{};
            pc.u[0] = act_off_.X;
            pc.u[1] = act_off_.XB;
            pc.u[2] = out_norm_;
            pc.u[3] = (uint32_t)E;
            pc.u[4] = 3; // dyn[3] = row of the last token in the chunk
            memcpy(&pc.u[5], &cfg.rms_eps, 4);
            // logit_scale is applied here: it commutes with the head's linear
            // projection + block Q8 quantisation, so the head sees it exactly.
            // Muse stores a multiplier; Granite stores logits_scaling (a divisor).
            if (cfg.logit_scale != 1.0f && !getenv("AULTRAI_NO_LOGIT_SCALE")) {
                if (arch_ == "muse-glimmer") {
                    memcpy(&pc.u[6], &cfg.logit_scale, 4);
                } else if (arch_ == "granite") {
                    float inv = 1.0f / cfg.logit_scale;
                    memcpy(&pc.u[6], &inv, 4);
                }
            }
            dispatch(p_rms_last_, 1, pc, "pre out_norm");
            quantize(act_off_.XB, (uint32_t)E);
        }
        const bool want_softcap = cfg.final_logit_softcap > 0.0f && !getenv("AULTRAI_NO_SOFTCAP");
        bool softcap_done = false;
        if (head_fmt_) {
            PC g{};
            g.u[0] = (uint32_t)(head_q_ / 16);
            g.u[1] = act_off_.LOGITS;
            g.u[2] = (uint32_t)E;
            g.u[3] = (uint32_t)cfg.n_vocab;
            g.u[4] = 0;
            g.u[5] = (uint32_t)(head_s_ / 2); // block scales (Q6_K) — needed for fmt 4
            const bool q6k_r2 = (head_fmt_ == 4);
            if (q6k_r2) g.u[6] = 1u; // 2 rows/warp for the 130k lm_head
            VkPipeline hp = gemv_pipe(head_fmt_);
            if (head_fmt_ == 14 && p_gemv_iq2xxs_c66_ != VK_NULL_HANDLE) {
                // Compact 66 B/block IQ2_XXS head (16-lane mapping, grid rows/16).
                if (p_gemv_iq2xxs_c66_acc64_ != VK_NULL_HANDLE && getenv("AULTRAI_IQ2_ACC64"))
                    dispatch(p_gemv_iq2xxs_c66_acc64_, ((uint32_t)cfg.n_vocab + 3u) / 4u, g,
                             "pre head gemv");
                else
                    dispatch(p_gemv_iq2xxs_c66_, ((uint32_t)cfg.n_vocab + 15u) / 16u, g,
                             "pre head gemv");
            } else if (head_fmt_ == 2 && p_gemv_q5k_r4_ != VK_NULL_HANDLE &&
                       getenv("AULTRAI_NO_Q5K_R4") == nullptr) {
                // 4 rows/warp Q5_K head: activations loaded once per 4 rows.
                if (want_softcap) {
                    memcpy(&g.u[5], &cfg.final_logit_softcap, 4);
                    softcap_done = true;
                }
                dispatch(p_gemv_q5k_r4_, ((uint32_t)cfg.n_vocab + 15u) / 16u, g,
                         "pre head gemv r4");
            } else {
                dispatch(hp, q6k_r2 ? (((uint32_t)cfg.n_vocab + 7u) / 8u)
                                    : (((uint32_t)cfg.n_vocab + 3u) / 4u),
                         g, "pre head gemv");
            }
        } else {
            PC g{};
            g.u[0] = (uint32_t)(head_q_ / 16);
            g.u[1] = (uint32_t)(head_s_ / 2);
            g.u[2] = 0;
            g.u[3] = 0;
            g.u[4] = (uint32_t)E;
            g.u[5] = act_off_.LOGITS;
            g.u[6] = (uint32_t)cfg.n_vocab;
            g.u[7] = 0;
            dispatch(p_gemv_, ((uint32_t)cfg.n_vocab + 3) / 4, g, "pre head gemv");
        }
        if (want_softcap && !softcap_done) {
            if (p_softcap_ == VK_NULL_HANDLE)
                fail("%s: final_logit_softcap=%.1f requires the 'softcap' shader",
                     arch_.c_str(), (double)cfg.final_logit_softcap);
            PC sc{};
            sc.u[0] = act_off_.LOGITS;
            sc.u[1] = (uint32_t)cfg.n_vocab;
            memcpy(&sc.u[2], &cfg.final_logit_softcap, 4);
            dispatch(p_softcap_, ((uint32_t)cfg.n_vocab + 255u) / 256u, sc, "pre softcap");
        }
        PC a{};
        a.u[0] = act_off_.LOGITS;
        a.u[1] = (uint32_t)cfg.n_vocab;
        a.u[2] = 8;
        dispatch(p_argmax_, 1, a, "pre argmax");
    }

    if (mrows == -1 && getenv("AULTRAI_COUNT_DISP"))
        logi("[graph] decode capture: %d dispatches (M=%d, with_head=%d)", ndisp, M,
             with_head ? 1 : 0);
    vk.end(cb);
    if (profile_) prof_recs_.push_back({cb, prof_idx_, prof_labels_});
    narrow_gemm_ = saved_narrow;
}

} // namespace aul
