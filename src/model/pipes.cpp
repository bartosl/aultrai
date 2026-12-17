// Pipeline registry: per-format kernel selection + pipeline creation.
#include "model.h"
#include "model/internal.h"
#include <cstdlib>

namespace aul {
// Expert GEMV pipeline for one token: the format decides the kernel.
VkPipeline Engine::moe_pipe_batch(uint8_t fmt) const {
    switch (fmt) {
        case 1: return p_gemv_q4k_moe_b_;
        case 4: return p_gemv_q6k_moe_b_;
        case 2: return p_gemv_q5k_moe_b_;      // Q5_K
        case 13: return p_gemv_q3k_moe_b_;     // Q3_K
        case 10: return p_gemv_q2k_moe_b_;     // Q2_K
        case 20: return p_gemv_iq3xxs_c_moe_b_;
        case 22: return p_gemv_iq3s_c_moe_b_;
        case 7: return p_gemv_iq2xxs_moe_b_;   // IQ2_XXS native (80 B blocks)
        case 5: return p_gemv_iq4xs_moe_b_;    // IQ4_XS native (144 B blocks)
        case 9: return p_gemv_iq2s_moe_b_;
        case 11: return p_gemv_iq1s_moe_b_;
        case 8: return p_gemv_iq2xs_moe_b_;
        case 12: return p_gemv_iq1m_moe_b_;
        default: return p_gemv_q8_moe_b_;
    }
}

// Expert-grouped prefill kernel for one native expert format. Kept apart from
// moe_pipe_batch: the grouped kernels take the sorted (expert -> entries) map
// instead of one token per workgroup.
VkPipeline Engine::moe_pipe_grouped(uint8_t fmt) const {
    switch (fmt) {
        case 1: return p_gemm_q4k_moe_g_;
        case 2: return p_gemm_q5k_moe_g_;
        case 13: return p_gemm_q3k_moe_g_;
        case 10: return p_gemm_q2k_moe_g_;
        case 7: return p_gemm_iq2xxs_moe_g_;
        case 8: return p_gemm_iq2xs_moe_g_;
        case 9: return p_gemm_iq2s_moe_g_;
        case 11: return p_gemm_iq1s_moe_g_;
        case 12: return p_gemm_iq1m_moe_g_;
        default: return VK_NULL_HANDLE;
    }
}

VkPipeline Engine::moe_pipe_decode(uint8_t fmt) const {
    switch (fmt) {
        case 1: return p_gemv_q4k_moe_;    // Q4_K
        case 4: return p_gemv_q6k_moe_;    // Q6_K
        case 2: return p_gemv_q5k_moe_;    // Q5_K
        case 13: return p_gemv_q3k_moe_;   // Q3_K
        case 10: return p_gemv_q2k_moe_;   // Q2_K
        case 6: return p_gemv_iq3xxs_moe_; // IQ3_XXS (128 B blocks)
        case 3: return p_gemv_iq3s_moe_;   // IQ3_S   (128 B blocks)
        case 20: return p_gemv_iq3xxs_c_moe_; // IQ3_XXS compact (96 B + side)
        case 22: return p_gemv_iq3s_c_moe_;   // IQ3_S compact
        case 5: return p_gemv_iq4xs_moe_;     // IQ4_XS native (144 B blocks)
        case 7: return p_gemv_iq2xxs_moe_;    // IQ2_XXS native (80 B blocks)
        case 8: return p_gemv_iq2xs_moe_;     // IQ2_XS native (96 B blocks)
        case 9: return p_gemv_iq2s_moe_;      // IQ2_S native (96 B blocks)
        case 11: return p_gemv_iq1s_moe_;     // IQ1_S native (64 B blocks)
        case 12: return p_gemv_iq1m_moe_;     // IQ1_M native (80 B blocks)
        default: return p_gemv_q8_moe_;    // Q8_0 / requantised
    }
}

VkPipeline Engine::gemv_pipe(uint8_t fmt) const {
    switch (fmt) {
        case 7: return p_gemv_iq2xxs_;
        case 14: return p_gemv_iq2xxs_c66_;
        case 8: return p_gemv_iq2xs_;
        case 9: return p_gemv_iq2s_;
        case 10: return p_gemv_q2k_;
        case 11: return p_gemv_iq1s_;
        case 12: return p_gemv_iq1m_;
        case 6: return p_gemv_iq3xxs_;
        case 5: return p_gemv_iq4xs_;
        case 4: return p_gemv_q6k_;
        case 3: return p_gemv_iq3_;
        case 2: return p_gemv_q5k_;
        case 13: return p_gemv_q3k_;
        case 1: return p_gemv_q4k_;
        default: return p_gemv_;
    }
}

VkPipeline Engine::gemm_pipe(uint8_t fmt) const {
    if (narrow_gemm_ && fmt < 16 && p_gemm_n2_[fmt] != VK_NULL_HANDLE) return p_gemm_n2_[fmt];
    switch (fmt) {
        case 0: return p_gemm_; // Q8_0 batch GEMV (its push-constant layout differs,
                                // but gemm() fills the matching one)
        case 7: return p_gemm_iq2xxs_;
        case 14: return p_gemm_iq2xxs_c66_;
        case 8: return p_gemm_iq2xs_;
        case 9: return p_gemm_iq2s_;
        case 10: return p_gemm_q2k_;
        case 11: return p_gemm_iq1s_;
        case 12: return p_gemm_iq1m_;
        case 6: return p_gemm_iq3xxs_;
        case 5: return p_gemm_iq4xs_;
        case 3: return p_gemm_iq3_;
        case 2: return p_gemm_q5k_;
        case 13: return p_gemm_q3k_;
        case 4: return p_gemm_q6k_;
        default: return p_gemm_q4k_;
    }
}

void Engine::create_pipelines() {
    p_gemv_ = vk.make_pipeline("gemv_q8_0", 32);
    // NODE-qkv/wo/attn_gate: 3-slice Q8_0 row GEMV. Optional so an older
    // embedded shader set keeps the old path; the graph checks the handle.
    p_gemv_q8_s3_ = vk.make_pipeline_optional("gemv_q8_0_s3", 48);
    p_gemv_q8_n16_ = vk.make_pipeline_optional("gemv_q8_0_n16", 32);
    p_gemv_q8_x7_ = vk.make_pipeline_optional("gemv_q8_0_x7", 48);
    if (dspark_) { // P4.3 draft kernels (only when --draft loaded)
        p_dspark_attn_ = vk.make_pipeline("dspark_attn", 32);
        p_dspark_kv_ = vk.make_pipeline("dspark_kv", 32);
        p_dspark_f16x7_ = vk.make_pipeline_optional("gemv_f16_x7", 32);
        if (dspark_->info().is_q4_0 || caps_.rope_norm || dspark_->info().sliding_window > 0 ||
            dspark_->info().kv_heads != 2) {
            p_dflash_q4_0_m_ = vk.make_pipeline_optional("dflash_q4_0_m", 32);
            p_gemv_q5k_m_ = vk.make_pipeline_optional("gemv_q5k_m", 32);
            p_dflash_kv_ = vk.make_pipeline_optional("dflash_kv", 48);
            p_dflash_attn_ = vk.make_pipeline_optional("dflash_attn", 48);
        }
    }
    p_quant_ = vk.make_pipeline("quantize_q8_0", 32);
    p_rms_q8_ = vk.make_pipeline("rms_q8", 32);
    // Fused post-norm sandwich + residual + next RMSNorm + Q8 quantize (M=1).
    // Optional: a stale shader blob falls back to the split path.
    p_post_rms_q8_ = vk.make_pipeline_optional("post_rms_q8", 48);
    p_moe_q8_m8_ = vk.make_pipeline("moe_gemm_q8_m8", 32);
    p_rms_ = vk.make_pipeline("rmsnorm", 32);
    p_rope_ = vk.make_pipeline("rope", 32);
    p_rope_norm_ = vk.make_pipeline("rope_norm", 32);
    p_rope_norm_b_ = vk.make_pipeline("rope_norm_batch", 48);
    // qwen4 + projector: same math as rope/rope_batch in mode 0, mRoPE positions
    // for prompts that contain image tokens.
    p_rope_md_ = vk.make_pipeline("rope_mrope_dec", 32);
    p_rope_m_ = vk.make_pipeline("rope_mrope_batch", 48);
    p_kvstore_ = vk.make_pipeline("kv_store", 32);
    p_attn_ = vk.make_pipeline("attn_decode", 32);
    p_swiglu_ = vk.make_pipeline("swiglu", 32);
    p_add_ = vk.make_pipeline("add", 32);
    p_bias_add_ = vk.make_pipeline("bias_add", 48);
    p_argmax_ = vk.make_pipeline("argmax", 32);
    p_gemm_ = vk.make_pipeline("gemm_q8_0", 32);
    p_gemv_q4k_ = vk.make_pipeline("gemv_q4k", 32);
    p_gemv_q3k_ = vk.make_pipeline("gemv_q3k", 32);
    p_gemm_q3k_ = vk.make_pipeline("gemm_q3k", 32);
    p_gemv_q4k_m_ = vk.make_pipeline("gemv_q4k_m", 32);
    p_gemv_q6k_m_ = vk.make_pipeline("gemv_q6k_m", 32);
    p_gemv_q2k_m_ = vk.make_pipeline_optional("gemv_q2k_m", 32);
    p_gemv_q6k_ = vk.make_pipeline("gemv_q6k", 32);
    p_gemm_q4k_ = vk.make_pipeline("gemm_q4k", 32);
    p_gemm_q6k_ = vk.make_pipeline("gemm_q6k", 32);
    coopmat_ = vk.coopmat;
    if (coopmat_) {
        p_gemm_q6k_cm_ = vk.make_pipeline("gemm_q6k_cm", 32);
        p_cvt_q8_f16_ = vk.make_pipeline("q8_to_f16", 32);
        p_q6k_to_f16_ = vk.make_pipeline("q6k_to_f16_rows", 32);
        p_q4k_to_f16_ = vk.make_pipeline("q4k_to_f16_rows", 32);
        p_q8w_to_f16_ = vk.make_pipeline("q8w_to_f16_rows", 32);
        p_gemm_f16_cm_ = vk.make_pipeline("gemm_f16_cm", 32);
        // O2b: fused Q8_0->f16 prefill GEMM (default ON; AULTRAI_PREFILL_FUSE=0
        // restores the two-step path). Must match the graph_pre default, or the
        // fused branch is never reachable.
        static const char* fuse_env = getenv("AULTRAI_PREFILL_FUSE");
        if (!(fuse_env && fuse_env[0] == '0'))
            p_gemm_f16_cm_q8w_ = vk.make_pipeline("gemm_f16_cm_q8w", 32);
        // O2d wide fused tile (BM64 x BN128), behind AULTRAI_PREFILL_TILES.
        if (getenv("AULTRAI_PREFILL_TILES"))
            p_gemm_f16_cm_q8w_bn128_ = vk.make_pipeline("gemm_f16_cm_q8w_bn128", 32);
        // PREFILL-INT8-1 Step 2: BM128 x BN128 fused Q8 tile. The env override
        // is the A/B switch (=1, matching the graph_pre branch); autotune also
        // measures it as a candidate. Reject it here when the padded LDS or the
        // 512-invocation workgroup does not fit this device (no silent fallback:
        // the legacy rule then dispatches).
        static const char* bm128 = getenv("AULTRAI_PREFILL_BM128");
        if (!(bm128 && bm128[0] == '0' && bm128[1] == 0)) {
            const uint32_t lds = (128u + 128u) * 40u * 2u;  // KP=40 padded = 20480 B
            if (lds <= vk.max_shared && 512u <= vk.props.limits.maxComputeWorkGroupInvocations)
                p_gemm_f16_cm_q8w_bm128_ = vk.make_pipeline("gemm_f16_cm_q8w_bm128", 32);
            else
                logi("[cm] BM128 fused tile rejected: lds=%u shared=%u invocations=%u", lds,
                     vk.max_shared, vk.props.limits.maxComputeWorkGroupInvocations);
        }
        // Fused BM128 x BN64 x BK64 dequant + FP16 WMMA prefill GEMMs (IQ2_XXS_c66, Q4_K, Q2_K).
        // Optional so older embedded shader blobs fall back cleanly; AULTRAI_NO_FUSED_CM=1 disables.
        if (!getenv("AULTRAI_NO_FUSED_CM") &&
            256u <= vk.props.limits.maxComputeWorkGroupInvocations) {
            const uint32_t lds_iq2 = (128u + 64u) * 72u * 2u + (512u + 32u) * 4u; // 29824 B
            const uint32_t lds_qk = (128u + 64u) * 72u * 2u;                      // 27648 B
            if (lds_iq2 <= vk.max_shared)
                p_gemm_f16_cm_iq2xxs_c66_ =
                    vk.make_pipeline_optional("gemm_f16_cm_iq2xxs_c66", 32);
            if (lds_qk <= vk.max_shared) {
                p_gemm_f16_cm_q4k_ = vk.make_pipeline_optional("gemm_f16_cm_q4k", 32);
                p_gemm_f16_cm_q2k_ = vk.make_pipeline_optional("gemm_f16_cm_q2k", 32);
                p_gemm_f16_cm_q6k_ = vk.make_pipeline_optional("gemm_f16_cm_q6k", 32);
            }
        }
        // BM=128 tile arm (halves dense weight re-passes; bit-identical order).
        // A/B default OFF until the model bench confirms the micro win.
        if (getenv("AULTRAI_F16_BM128"))
            p_gemm_f16_cm128_ = vk.make_pipeline("gemm_f16_cm128", 32);
        // D3' tile arms. Default is "auto" (per-shape rule, measured +5-8 %);
        // AULTRAI_DENSE_TILE=off restores the old BM=64/BN=64 kernel.
        const char* tile = getenv("AULTRAI_DENSE_TILE");
        if (!tile) tile = "auto";
        if (strcmp(tile, "off")) {
            if (!strcmp(tile, "bn128") || !strcmp(tile, "auto"))
                p_gemm_f16_cm_bn128_ = vk.make_pipeline("gemm_f16_cm_bn128", 32);
            if (!strcmp(tile, "bk64") || !strcmp(tile, "auto"))
                p_gemm_f16_cm_bk64_ = vk.make_pipeline("gemm_f16_cm_bk64", 32);
            if (!strcmp(tile, "v16") || !strcmp(tile, "auto"))
                p_gemm_f16_cm_v16_ = vk.make_pipeline("gemm_f16_cm_v16", 32);
            if (!strcmp(tile, "bn128v16") || !strcmp(tile, "auto"))
                p_gemm_f16_cm_bn128v16_ = vk.make_pipeline("gemm_f16_cm_bn128v16", 32);
            if (strcmp(tile, "bn128") && strcmp(tile, "bk64") && strcmp(tile, "auto") &&
                strcmp(tile, "v16") && strcmp(tile, "bn128v16") && strcmp(tile, "off"))
                logi("[cm] unknown AULTRAI_DENSE_TILE '%s' (off|bn128|bk64|v16|bn128v16|auto)", tile);
        }
    }
    p_gemv_q5k_ = vk.make_pipeline("gemv_q5k", 32);
    // Multi-row Q5_K head GEMV (4 rows/warp, shared activations); optional.
    p_gemv_q5k_r4_ = vk.make_pipeline_optional("gemv_q5k_r4", 32);
    // Decode GEMV arm: 2 rows per subgroup, 8 rows/wg. Default ON since the
    // 2026-12-11 clean run (NODE-qkv needs it for the q|k merged slice);
    // AULTRAI_NO_Q8_GEMV_S3 restores the old 1-row arm. AULTRAI_GEMV_R8 stays
    // accepted as the old explicit switch.
    if (getenv("AULTRAI_GEMV_R8") || getenv("AULTRAI_NO_Q8_GEMV_S3") == nullptr)
        p_gemv_q4k_r8_ = vk.make_pipeline("gemv_q4k_r8", 32);
    p_gemm_q5k_ = vk.make_pipeline("gemm_q5k", 32);
    // NODE-shexp: fused gate2+up+swiglu. Default ON (2026-12-11); optional so a
    // blob without the shader keeps the old path. AULTRAI_NO_SHEXP_FUSE reverts.
    if (getenv("AULTRAI_NO_SHEXP_FUSE") == nullptr)
        p_shexp_gu_swiglu_ = vk.make_pipeline_optional("shexp_gu_swiglu", 32);
    p_shexp_gu_swiglu_q8_ = vk.make_pipeline_optional("shexp_gu_swiglu_q8", 48);
    p_gemv_iq3_ = vk.make_pipeline("gemv_iq3_s", 32);
    p_gemm_iq3_ = vk.make_pipeline("gemm_iq3_s", 32);
    p_gemv_iq4xs_ = vk.make_pipeline("gemv_iq4xs", 32);
    p_gemm_iq4xs_ = vk.make_pipeline("gemm_iq4xs", 32);
    p_gemv_iq3xxs_ = vk.make_pipeline("gemv_iq3xxs", 32);
    p_gemm_iq3xxs_ = vk.make_pipeline("gemm_iq3xxs", 32);
    p_gemv_iq2xxs_ = vk.make_pipeline("gemv_iq2xxs", 32);
    p_gemv_iq2xxs_r16_ = vk.make_pipeline_optional("gemv_iq2xxs_r16", 32);
    p_gemv_iq2xxs_c66_ = vk.make_pipeline("gemv_iq2xxs_c66", 32);
    p_gemv_iq2xxs_c66_acc64_ = vk.make_pipeline_optional("gemv_iq2xxs_c66_acc64", 32);
    p_gemm_iq2xxs_c66_ = vk.make_pipeline("gemm_iq2xxs_c66", 32);
    p_gemv_iq2xxs_c66_m_ = vk.make_pipeline_optional("gemv_iq2xxs_c66_m", 32);
    p_gemm_iq2xxs_ = vk.make_pipeline("gemm_iq2xxs", 32);
    p_gemv_iq2xs_ = vk.make_pipeline("gemv_iq2xs", 32);
    p_gemm_iq2xs_ = vk.make_pipeline("gemm_iq2xs", 32);
    p_gemv_iq1m_ = vk.make_pipeline("gemv_iq1m", 32);
    p_gemm_iq1m_ = vk.make_pipeline("gemm_iq1m", 32);
    p_gemv_iq1s_ = vk.make_pipeline("gemv_iq1s", 32);
    p_gemm_iq1s_ = vk.make_pipeline("gemm_iq1s", 32);
    p_gemv_q2k_ = vk.make_pipeline("gemv_q2k", 32);
    p_gemm_q2k_ = vk.make_pipeline("gemm_q2k", 32);
    p_gemm_n2_[10] = vk.make_pipeline("gemm_q2k_n2", 32);
    p_gemm_n2_[0] = vk.make_pipeline("gemm_q8_0_n2", 32);
    p_gemm_n2_[1] = vk.make_pipeline("gemm_q4k_n2", 32);
    p_gemm_n2_[2] = vk.make_pipeline("gemm_q5k_n2", 32);
    p_gemm_n2_[3] = vk.make_pipeline("gemm_iq3_s_n2", 32);
    p_gemm_n2_[5] = vk.make_pipeline("gemm_iq4xs_n2", 32);
    p_gemm_n2_[6] = vk.make_pipeline("gemm_iq3xxs_n2", 32);
    p_gemm_n2_[7] = vk.make_pipeline("gemm_iq2xxs_n2", 32);
    p_gemm_n2_[8] = vk.make_pipeline("gemm_iq2xs_n2", 32);
    p_gemm_n2_[9] = vk.make_pipeline("gemm_iq2s_n2", 32);
    p_gemv_iq2s_ = vk.make_pipeline("gemv_iq2s", 32);
    p_gemm_iq2s_ = vk.make_pipeline("gemm_iq2s", 32);
    p_rms_heads_ = vk.make_pipeline("rmsnorm_heads", 32);
    p_rms_last_ = vk.make_pipeline("rmsnorm_last", 32);
    p_rope_b_ = vk.make_pipeline("rope_batch", 32);
    p_kvstore_b_ = vk.make_pipeline("kv_store_batch", 32);
    p_attn_pre_ = vk.make_pipeline("attn_prefill", 32);
    p_attn_pre2_ = vk.make_pipeline("attn_prefill2", 32);
    // M=1 Split-K combine pass (reads the partials the 2D-grid attn_prefill wrote).
    p_attn_combine_ = vk.make_pipeline_optional("attn_combine", 32);
    // GQA-16 tiled prefill (PREFILL-ATTN-16): default ON. Optional so a blob
    // built without it still starts and falls back; AULTRAI_NO_ATTN16 skips it.
    if (!getenv("AULTRAI_NO_ATTN16"))
        p_attn_pre3_ = vk.make_pipeline_optional("attn_prefill3", 48);
    p_swiglu_b_ = vk.make_pipeline("swiglu_batch", 32);
    // Fused SwiGLU + Q8_0 quantize (M=1 dense FFN); optional.
    p_swiglu_q8_ = vk.make_pipeline_optional("swiglu_q8", 32);
    p_add_b_ = vk.make_pipeline("add_batch", 32);
    p_copyf_ = vk.make_pipeline("copyf", 32);
    p_mtp_prep_ = vk.make_pipeline("mtp_prep", 32);
        p_trace_x_ = vk.make_pipeline("trace_x", 32);
    p_shexp_ = vk.make_pipeline("shexp_scale", 32);
    p_shexp_b_ = vk.make_pipeline("shexp_scale_b", 32);
    p_dbgraw_ = vk.make_pipeline("dbgraw", 32);
    if (cfg.n_expert) {
        p_gemv_q4k_moe_ = vk.make_pipeline("gemv_q4k_moe", 32);
        p_gemv_iq3xxs_moe_ = vk.make_pipeline("gemv_iq3xxs_moe", 32);
        p_gemv_iq3s_moe_ = vk.make_pipeline("gemv_iq3_s_moe", 32);
        p_gemv_iq3xxs_c_moe_ = vk.make_pipeline("gemv_iq3xxs_c_moe", 32);
        p_gemv_iq3s_c_moe_ = vk.make_pipeline("gemv_iq3_s_c_moe", 32);
        p_gemv_q6k_moe_ = vk.make_pipeline("gemv_q6k_moe", 32);
        p_gemv_q8_moe_ = vk.make_pipeline("gemv_q8_moe", 32);
        p_moe_route_ = vk.make_pipeline("moe_route", 32);
        p_moe_reduce_ = vk.make_pipeline("moe_reduce", 32);
        p_gemv_q4k_moe_b_ = vk.make_pipeline("gemv_q4k_moe_b", 32);
        // O1 expert GEMV v2: two-experts-per-warp, bit-identical per (row, slot)
        // to the _b kernels. Default ON; AULTRAI_NO_MOE_GEMV2 keeps the old
        // pipelines off so the _b path is the escape hatch.
        if (!getenv("AULTRAI_NO_MOE_GEMV2")) {
            p_gemv_q4k_moe_b2_ = vk.make_pipeline("gemv_q4k_moe_b2", 32);
            p_gemv_q6k_moe_b2_ = vk.make_pipeline("gemv_q6k_moe_b2", 32);
        }
        // M=1 gate/up streaming arm. Default ON since the 2026-12-11 clean run;
        // AULTRAI_NO_MOE_GU_STREAM keeps it off and the old _b/_b2 arms stay
        // reachable. Independent of AULTRAI_NO_MOE_GEMV2.
        if (getenv("AULTRAI_NO_MOE_GU_STREAM") == nullptr) {
            p_gemv_q4k_moe_stream_ = vk.make_pipeline("gemv_q4k_moe_stream", 32);
            p_gemv_q6k_moe_stream_ = vk.make_pipeline("gemv_q6k_moe_stream", 32);
        }
        p_gemv_q3k_moe_ = vk.make_pipeline("gemv_q3k_moe", 32);
        p_gemv_q3k_moe_b_ = vk.make_pipeline("gemv_q3k_moe_b", 32);
        p_gemv_q2k_moe_ = vk.make_pipeline("gemv_q2k_moe", 32);
        p_gemv_q2k_moe_b_ = vk.make_pipeline("gemv_q2k_moe_b", 32);
        p_gemv_q5k_moe_ = vk.make_pipeline("gemv_q5k_moe", 32);
        p_gemv_q6k_moe_b_ = vk.make_pipeline("gemv_q6k_moe_b", 32);
        p_gemv_q5k_moe_b_ = vk.make_pipeline("gemv_q5k_moe_b", 32);
        p_gemv_q8_moe_b_ = vk.make_pipeline("gemv_q8_moe_b", 32);
        p_gemv_iq3xxs_c_moe_b_ = vk.make_pipeline("gemv_iq3xxs_c_moe_b", 32);
        p_gemv_iq3s_c_moe_b_ = vk.make_pipeline("gemv_iq3_s_c_moe_b", 32);
        p_gemv_iq2xxs_moe_b_ = vk.make_pipeline("gemv_iq2xxs_moe_b", 32);
        p_gemv_iq4xs_moe_ = vk.make_pipeline("gemv_iq4xs_moe", 32);
        p_gemv_iq4xs_moe_b_ = vk.make_pipeline("gemv_iq4xs_moe_b", 32);
        p_gemm_iq2xxs_moe_g_ = vk.make_pipeline("gemm_iq2xxs_moe_g", 32);
        p_gemm_q4k_moe_g_ = vk.make_pipeline("gemm_q4k_moe_g", 32);
        p_gemm_q3k_moe_g_ = vk.make_pipeline("gemm_q3k_moe_g", 32);
        p_gemm_q2k_moe_g_ = vk.make_pipeline("gemm_q2k_moe_g", 32);
        p_gemm_q5k_moe_g_ = vk.make_pipeline("gemm_q5k_moe_g", 32);
        // Grouped prefill kernels for the IQ2/IQ1 expert formats (2026-12-06).
        // Optional: a stale/partial build falls back to the batched per-token
        // kernels via moe_pipe_grouped() returning VK_NULL_HANDLE.
        p_gemm_iq2xs_moe_g_ = vk.make_pipeline_optional("gemm_iq2xs_moe_g", 32);
        p_gemm_iq2s_moe_g_ = vk.make_pipeline_optional("gemm_iq2s_moe_g", 32);
        p_gemm_iq1s_moe_g_ = vk.make_pipeline_optional("gemm_iq1s_moe_g", 32);
        p_gemm_iq1m_moe_g_ = vk.make_pipeline_optional("gemm_iq1m_moe_g", 32);
        // Wide-row grouped DOWN for K=512 (IQ2_XS/IQ2_S): one lane per output
        // row, 16-entry activation block staged in LDS.
        p_gemm_iq2_moe_gwd_ = vk.make_pipeline_optional("gemm_iq2_moe_gwd", 32);
        // Wide-row grouped kernels for the compact IQ3_S experts (fmt 22):
        // down (K=512, 1 pass) and gate/up (K=2048, 4 passes).
        p_gemm_iq3sc_moe_gwd_ = vk.make_pipeline_optional("gemm_iq3sc_moe_gwd", 32);
        if (coopmat_) p_moe_q4k_cm_ = vk.make_pipeline("moe_gemm_q4k_cm", 32);
        if (coopmat_) p_moe_q6k_cm_ = vk.make_pipeline("moe_gemm_q6k_cm", 32);
        // skew-split (z-dim chunks of 16 entries): default ON since 2026-10-31 —
        // measured with Q4_K down routed through it: pp512 3150 ms -> 2350 ms
        // (160 -> 215 t/s, Distill). Whole-expert workgroups serialized hot
        // experts (60-128 tokens) while the GPU drained; AULTRAI_MOE_NO_SPLITZ=1
        // restores the cm-only arm for A/B.
        if (coopmat_ && !getenv("AULTRAI_MOE_NO_SPLITZ")) {
            p_moe_q4k_cmz_ = vk.make_pipeline("moe_gemm_q4k_cmz", 32);
            p_moe_q6k_cmz_ = vk.make_pipeline("moe_gemm_q6k_cmz", 32);
        }
        // dp4a MoE arm (see dp4a_bench): default ON wherever int8 dot exists.
        // AULTRAI_MOE_NO_M8=1 falls back to the coopmat path.
        if (vk.int8dot && !getenv("AULTRAI_MOE_NO_M8")) {
            p_moe_q4k_m8_ = vk.make_pipeline("moe_gemm_q4k_m8", 32);
            p_moe_q6k_m8_ = vk.make_pipeline("moe_gemm_q6k_m8", 32);
            // LDS activation-staging arm for gate/up. DEFAULT ON since 2026-11-02:
            // interleaved A/B (bench/prefill_arm_ab.ps1, 5 rounds x 8 runs,
            // steady = last 3) gave pp512 202 -> 216 t/s, +3.2..+10.0% in every
            // round, base stable to +-1%. Micro m8b is bit-identical to m8.
            // AULTRAI_MOE_NO_M8B=1 restores the m8 (global aq) path for A/B.
            if (!getenv("AULTRAI_MOE_NO_M8B"))
                p_moe_q4k_m8b_ = vk.make_pipeline("moe_gemm_q4k_m8b", 32);
            // Wide-row GU arm (2026-11-02): one workgroup covers 256 output
            // rows with 1 lane per row, so the staged activation block is
            // reused 16x more and the activation re-reads drop out of DRAM.
            // Micro interleaved A/B: 4.87 vs 6.26 ms (-22 %); model A/B
            // (4 rounds, paired): +2.1..+6.6 %. DEFAULT ON, escape below.
            if (!getenv("AULTRAI_MOE_NO_M8W"))
                p_moe_q4k_m8w_ = vk.make_pipeline("moe_gemm_q4k_m8w1", 32);
            // Flat (expert, 16-entry tile) worklist for gate/up: same integer
            // lane math as m8w1, but one workgroup per 16-entry chunk so a hot
            // expert cannot serialize 4-8 weight passes on the critical path.
            // Default ON after the 2026-12-09 A/B (pp512 +9.3 %, pp2048
            // +8.3 %, byte-identical to m8w1). AULTRAI_MOE_NO_GU_FLAT restores
            // the per-expert loop. Optional: a stale blob keeps m8w1.
            if (getenv("AULTRAI_MOE_NO_GU_FLAT") == nullptr)
                p_moe_q4k_m8wf_ = vk.make_pipeline_optional("moe_gemm_q4k_m8wf", 32);
            // Q6_K arm of the same flat worklist, for the gate/up shape of the
            // mixed gate(Q4_K)/up(Q6_K) layers (MiniCPM5 L1-L6) and L27's Q6_K
            // gate. Optional: a stale blob keeps the grouped-exact / GEMV arm.
            if (getenv("AULTRAI_MOE_NO_GU_FLAT") == nullptr)
                p_moe_q6k_m8wf_ = vk.make_pipeline_optional("moe_gemm_q6k_m8wf", 36);
            // Wide-row DOWN arm (same trick at K=512, per-entry rows + rw).
            // Micro: 6.39 vs 18.41 ms (-65 %); model A/B: +12.1 % (unanimous).
            // The q4k-down bucket was 610 ms of the 2420 ms prefill profile.
            // AULTRAI_MOE_NO_DN_M8WD=1 restores the coopmat down path.
            if (!getenv("AULTRAI_MOE_NO_DN_M8WD"))
                p_moe_q4k_m8wd_ = vk.make_pipeline("moe_gemm_q4k_m8wd", 32);
            // Flat (expert,16-entry tile) down: same math as m8wd, one
            // workgroup per descriptor. Default ON after the A/B (m8wdf down
            // 1.41x, pp2048 +8.3 %); AULTRAI_MOE_NO_DN_FLAT restores m8wd.
            if (getenv("AULTRAI_MOE_NO_DN_FLAT") == nullptr)
                p_moe_q4k_m8wdf_ = vk.make_pipeline_optional("moe_gemm_q4k_m8wdf", 32);
            // Flat down for the mixed-format layers: Q6_K/Q5_K/Q8_0 arms of the
            // same worklist so the down matrices stop paying the grouped/cm
            // activation re-stage. Optional: a stale blob keeps cm/g16, and
            // AULTRAI_NO_MOE_MIXED_FLAT keeps the graph off them.
            if (getenv("AULTRAI_MOE_NO_DN_FLAT") == nullptr) {
                p_moe_q6k_m8wdf_ = vk.make_pipeline_optional("moe_gemm_q6k_m8wdf", 36);
                p_moe_q5k_m8wdf_ = vk.make_pipeline_optional("moe_gemm_q5k_m8wdf", 36);
                p_moe_q8_m8wdf_ = vk.make_pipeline_optional("moe_gemm_q8_m8wdf", 36);
            }
            if (getenv("AULTRAI_MOE_DN_Q6WD"))
                p_moe_q6k_m8wd_ = vk.make_pipeline("moe_gemm_q6k_m8wd", 32);
        }
        // Wave 2b expert-major Q4_K gate/up tile (AULTRAI_MOE_TILE, default off):
        // one workgroup per (expert, 128-row tile) walks the sorted entries in
        // 32-entry chunks with the integer dot, so the weight tile is reused
        // across twice as many entries as m8w1 without a 32-accumulator lane.
        // Optional, so a stale blob falls back to the old arm (the graph logs
        // the fallback once).
        if (coopmat_ && getenv("AULTRAI_MOE_TILE"))
            p_moe_q4k_ema_ = vk.make_pipeline_optional("moe_gemm_q4k_ema", 32);
        // O2f grouped-exact expert GEMM (AULTRAI_MOE_GEMM2, default OFF):
        // same per-output lane math as the batched gemv_*_moe_b, but one
        // workgroup per (expert, 16-row tile) that walks the sorted entry list,
        // so an expert's weights are read once per chunk instead of per token.
        // Optional: a stale build without the shaders keeps the old path.
        if (getenv("AULTRAI_MOE_GEMM2")) {
            p_moe_q4k_mg_ = vk.make_pipeline_optional("moe_gemm_q4k_mg", 32);
            p_moe_q5k_mg_ = vk.make_pipeline_optional("moe_gemm_q5k_mg", 32);
            p_moe_q6k_mg_ = vk.make_pipeline_optional("moe_gemm_q6k_mg", 32);
            p_moe_q8_mg_ = vk.make_pipeline_optional("moe_gemm_q8_mg", 32);
        }
        // O2g order-preserving grouped expert GEMM (default ON): same lane
        // math, activation block staged in LDS and a larger weight-reuse
        // chunk. AULTRAI_NO_MOE_GROUPED restores the old path; an explicit
        // AULTRAI_MOE_GROUPED still forces it on. Optional, so a stale blob
        // keeps the old path (no silent fallback: the graph only takes it when
        // present).
        if (getenv("AULTRAI_MOE_GROUPED") || getenv("AULTRAI_NO_MOE_GROUPED") == nullptr) {
            p_moe_q4k_mg16_ = vk.make_pipeline_optional("moe_gemm_q4k_mg16", 32);
            p_moe_q5k_mg16_ = vk.make_pipeline_optional("moe_gemm_q5k_mg16", 32);
            p_moe_q6k_mg16_ = vk.make_pipeline_optional("moe_gemm_q6k_mg16", 32);
            p_moe_q8_mg16_ = vk.make_pipeline_optional("moe_gemm_q8_mg16", 32);
        }
        p_moe_sort_b_ = vk.make_pipeline("moe_sort_b", 32);
        p_moe_reduce_b_ = vk.make_pipeline("moe_reduce_b", 32);
        p_moe_route_b_ = vk.make_pipeline("moe_route_b", 32);
        // DEC-ROUTER-TOPK: fused M=1 router+top-k+sort. Optional so a build
        // without the shader keeps the old three dispatches.
        p_route_chain_ = vk.make_pipeline_optional("route_chain", 32);
    }
    if (caps_.hybrid || caps_.gated_attn) p_attn_gate_ = vk.make_pipeline("attn_gate", 32);
    if (caps_.hybrid) {
        p_split_ = vk.make_pipeline("split_qg", 32);
        p_ssm_prep_ = vk.make_pipeline("ssm_prep", 32);
        p_ssm_conv_ = vk.make_pipeline("ssm_conv", 32);
        p_ssm_scan_ = vk.make_pipeline("ssm_scan", 32);
    // S1 (16 columns/wg) is the default since 2026-11-02: model A/B +7.1 %
    // pp512 (4/4 rounds, base spread 0.7 %). AULTRAI_SSM_ARM overrides:
    // 4 = old 4-column kernel, 16t16 = 16 columns + TBLK16, 4t16, 16sub.
    const char* sarc = getenv("AULTRAI_SSM_ARM");
    if (!sarc || !strcmp(sarc, "16")) {
        p_ssm_scan16_ = vk.make_pipeline("ssm_scan16", 32);
    } else if (!strcmp(sarc, "4")) {
        logi("[ssm] arm 4 (old 4-column scan)");
    } else if (!strcmp(sarc, "16t16")) {
        p_ssm_scan16t16_ = vk.make_pipeline("ssm_scan16t16", 32);
    } else if (!strcmp(sarc, "4t16")) {
        p_ssm_scan4t16_ = vk.make_pipeline("ssm_scan4t16", 32);
    } else {
        logi("[ssm] unknown AULTRAI_SSM_ARM '%s' (4|16|16t16|4t16|16sub)", sarc);
        p_ssm_scan16_ = vk.make_pipeline("ssm_scan16", 32);
    }
        // One 32-lane wg per (token, k-head): folds the q/k L2 norms into the
        // conv output once instead of 32x redundantly inside every scan wg.
        if (!getenv("AULTRAI_NO_SSM_QKNORM"))
            p_ssm_qknorm_ = vk.make_pipeline("ssm_qknorm", 32);
        p_ssm_norm_ = vk.make_pipeline("ssm_norm", 32);
    }
    if (caps_.shortconv) p_shortconv_ = vk.make_pipeline("shortconv", 32);
    p_hc_init_ = vk.make_pipeline("hc_init", 32);
    p_hc_act_ = vk.make_pipeline("hc_act", 32);
    p_hc_mix_ = vk.make_pipeline("hc_mix", 32);
    p_hc_combine_ = vk.make_pipeline("hc_combine", 32);
    p_hc_mean_ = vk.make_pipeline("hc_mean", 32);
    p_dbg_aq_ = vk.make_pipeline("dbg_aq", 32);
    p_zero_ = vk.make_pipeline("zero", 32);
    p_copy_row_ = vk.make_pipeline("copy_row", 32);
    p_ple_gate_ = vk.make_pipeline("ple_gate", 32);
    p_ple_conv_ = vk.make_pipeline("ple_conv", 32);
    p_ple_hist_ = vk.make_pipeline("ple_hist", 32);
    p_ple_apply_ = vk.make_pipeline("ple_apply", 32);
    // Inkling-2 registry (design §5.1). Kernel items INK-020..INK-029 only add
    // the .comp files + tests; the handles live here. Optional creation keeps
    // this scaffold mergeable while those shaders are still absent: a missing
    // blob logs once and leaves the handle null (the graph item guards binds).
    p_situ_ = vk.make_pipeline_optional("situ", 32);
    p_clip_l2_ = vk.make_pipeline_optional("clip_l2", 32);
    p_shortconv_dyn_ = vk.make_pipeline_optional("shortconv_dyn", 32);
    p_rel_bias_ = vk.make_pipeline_optional("rel_bias", 32);
    p_logscale_ = vk.make_pipeline_optional("logscale", 32);
    p_mix_ = vk.make_pipeline_optional("mix", 32);
    p_mix_batch_ = vk.make_pipeline_optional("mix_batch", 32);
    p_loop_ctrl_ = vk.make_pipeline_optional("loop_ctrl", 32);
    p_loop_norm_ = vk.make_pipeline_optional("loop_norm", 32);
    p_loop_down_ = vk.make_pipeline_optional("loop_down", 32);
    p_loop_apply_ = vk.make_pipeline_optional("loop_apply", 32);
    p_softcap_ = vk.make_pipeline_optional("softcap", 32);
    if (arch_ == "gemma4") {
        p_geglu_b_ = vk.make_pipeline("geglu_batch", 32);
        p_g4_router_prep_ = vk.make_pipeline("gemma4_router_prep", 32);
        p_scale_vec_ = vk.make_pipeline("scale_vec", 32);
        p_moe_scale_w_ = vk.make_pipeline("moe_scale_weights", 32);
    }
    p_gemv_f32_ = vk.make_pipeline_optional("gemv_f32", 32);
    p_gemm_f32_ = vk.make_pipeline_optional("gemm_f32", 32);
    // Blocked-token router matmul (prefill only); falls back to gemm_f32.
    p_gemm_f32_tiled_ = vk.make_pipeline_optional("gemm_f32_tiled", 32);
    p_gemv_iq1s_moe_ = vk.make_pipeline_optional("gemv_iq1s_moe", 32);
    p_gemv_iq1m_moe_ = vk.make_pipeline_optional("gemv_iq1m_moe", 32);
    p_gemv_iq1s_moe_b_ = vk.make_pipeline_optional("gemv_iq1s_moe_b", 32);
    p_gemv_iq1m_moe_b_ = vk.make_pipeline_optional("gemv_iq1m_moe_b", 32);
    p_gemv_iq2xs_moe_b_ = vk.make_pipeline_optional("gemv_iq2xs_moe_b", 32);
    p_gemv_iq2s_moe_b_ = vk.make_pipeline_optional("gemv_iq2s_moe_b", 32);
    p_gemv_iq2xs_moe_ = vk.make_pipeline_optional("gemv_iq2xs_moe", 32);
    p_gemv_iq2s_moe_ = vk.make_pipeline_optional("gemv_iq2s_moe", 32);
    p_gemv_iq2xxs_moe_ = vk.make_pipeline_optional("gemv_iq2xxs_moe", 32);
    if (caps_.ds41) {
        p_ds41_mhc_prep_     = vk.make_pipeline("ds41_mhc_prep", 36);
        p_ds41_mhc_apply_    = vk.make_pipeline("ds41_mhc_apply", 32);
        p_ds41_engram_apply_ = vk.make_pipeline("ds41_engram_apply", 32);
        p_ds41_moe_route_    = vk.make_pipeline("ds41_moe_route", 36);
        p_ds41_swiglu_clamp_ = vk.make_pipeline("ds41_swiglu_clamp", 32);
        p_ds41_mla_qkv_      = vk.make_pipeline("ds41_mla_qkv", 36);
        p_ds41_indexer_      = vk.make_pipeline("ds41_indexer", 48);
        p_ds41_mla_attn_     = vk.make_pipeline("ds41_mla_attn", 44);
    p_ds41_compressor_   = vk.make_pipeline("ds41_compressor", 40);
    p_ds41_f32mv_        = vk.make_pipeline("ds41_f32mv", 32);
        p_ds41_moe_iq1m_     = vk.make_pipeline("ds41_moe_iq1m", 32);
        p_ds41_moe_iq2xxs_   = vk.make_pipeline("ds41_moe_iq2xxs", 32);
        p_ds41_moe_iq2xs_    = vk.make_pipeline("ds41_moe_iq2xs", 32);
    }
}

} // namespace aul
