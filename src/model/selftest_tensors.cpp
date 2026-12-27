// Tensor-level self-tests: full-tensor GPU dequant vs CPU,
// Q4_K GEMV/GEMM layer checks.
#include "model.h"
#include "model/internal.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace aul {
namespace {
// The dense per-tensor arm can only verify formats that gemv_pipe()/gemm_pipe()
// (src/model/pipes.cpp) actually map. Compact expert formats such as 22
// (compact IQ3_S: 96 B records + side array) are absent from both switches, so
// dispatching them would silently run the Q8_0/Q4_K fallback on the wrong
// layout and print a bogus MISMATCH. Keep this list in sync with those switches.
bool dense_fmt_verifiable(uint8_t fmt) {
    switch (fmt) {
        case 0: case 1: case 2: case 3: case 4:
        case 5: case 6: case 7: case 8: case 9:
        case 10: case 11: case 12: case 13: case 14:
            return true;
        default:
            return false;
    }
}
} // namespace

void Engine::selftest_q4k_layer(int li, int embd) {
    const Layer& L = layers_[(size_t)li];
    struct Cand { const char* n; uint8_t fmt; uint64_t off; uint64_t soff; int cols; };
    Cand cands[] = {{"ffn_gate.weight", L.fmt_gu, L.gu_q, L.gu_s, embd},
                    {"ffn_up.weight", L.fmt_gu2, L.gu2_q, L.gu2_s, embd},
                    {"ffn_down.weight", L.fmt_wd, L.wd_q, L.wd_s, cfg.n_ff},
                    {"attn_output.weight", L.fmt_wo, L.wo_q, L.wo_s, cfg.n_heads * cfg.head_dim},
                    {"attn_q.weight", L.fmt_qkv, L.qkv_q, L.qkv_s, embd},
                    {"ssm_out.weight", L.fmt_so, L.so_q, L.so_s, cfg.ssm_inner},
                    {"attn_gate.weight", L.fmt_ag, L.ag_q, L.ag_s, embd},
                    {"attn_qkv.weight", L.fmt_qkv, L.qkv_q, L.qkv_s, embd},
                    {"attn_k.weight", L.fmt_k, L.k_q, L.k_s, embd},
                    {"attn_v.weight", L.fmt_v, L.v_q, L.v_s, embd},
                    {"hc_attn_up.weight", L.fmt_hca_up, L.hca_up_q, L.hca_up_s, cfg.hc_low_rank},
                    {"hc_attn_down_inject.weight", L.fmt_hca_dn, L.hca_dn_q, L.hca_dn_s,
                     cfg.n_embd * cfg.hc_count},
                    {"hc_ffn_up.weight", L.fmt_hcf_up, L.hcf_up_q, L.hcf_up_s, cfg.hc_low_rank},
                    {"hc_ffn_down_inject.weight", L.fmt_hcf_dn, L.hcf_dn_q, L.hcf_dn_s,
                     cfg.n_embd * cfg.hc_count},
                    {"ple_key.weight", L.fmt_ple_key, L.ple_key_q, L.ple_key_s, cfg.n_embd},
                    {"ple_value.weight", L.fmt_ple_value, L.ple_value_q, L.ple_value_s, cfg.n_embd}};
    std::string pre = "blk." + std::to_string(li) + ".";
    for (auto& c : cands) {
        std::string full = pre + c.n;
        const GGUFTensor* t = gguf.find(full);
        if (!t) continue;
        const int cols = c.cols;
        if (cols <= 0 || cols > (int)(asum_.size / 4) * 16) continue;
        if (!dense_fmt_verifiable(c.fmt)) {
            logi("[test] gemv L%d %-18s fmt %d K %5d | SKIP (%s is only verifiable via AULTRAI_VERIFY_MOE)",
                 li, c.n, (int)c.fmt, cols,
                 c.fmt == 22 ? "compact IQ3_S" : "no dense kernel for this format");
            continue;
        }
        // quantize fresh (non-zero) activations of the right width
        {
            float* xb = (float*)act_.ptr + act_off_.XB;
            for (int i = 0; i < cols; i++) xb[i] = sinf((float)i * 0.013f) * 1.7f + 0.02f * (float)(i % 37);
            vk.flush(act_);
            VkCommandBuffer cb = vk.begin(true);
            PC pc{};
            pc.u[0] = act_off_.XB;
            pc.u[3] = (uint32_t)cols;
            pc.u[4] = 0;
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_quant_);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0, nullptr);
            vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, pc.u);
            vkCmdDispatch(cb, (uint32_t)cols / 64, 1, 1);
            vk.end(cb);
            vk.submit(cb);
            vk.wait();
            vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cb);
            vk.invalidate(aq_);
            vk.invalidate(asc_);
        }
        const int rows = (int)t->ne[1];
        const int row = (int)(rows > 8 ? (rows / 2 + 7) : 0);
        const size_t rbytes = (size_t)(cols / gguf_type_block_elems(t->type)) *
                          gguf_type_block_bytes(t->type);
        std::vector<float> w((size_t)cols);
        const uint8_t* srow = gguf.tensor_data(*t) + (size_t)row * rbytes;
        if (!dll_dequant((int)t->type, srow, cols, w.data()))
            dequant_blocks(t->type, srow, cols, w.data());
        const int8_t* qa = (const int8_t*)aq_.ptr;
        const uint16_t* da = (const uint16_t*)asc_.ptr;
        double ref = 0;
        for (int b = 0; b < cols / 32; b++) {
            double acc = 0;
            for (int i = 0; i < 32; i++)
                acc += (double)w[(size_t)(b * 32 + i)] * (double)qa[(size_t)b * 32 + i];
            ref += acc * half_to_float(da[b]);
        }
        const uint32_t scratch = act_off_.LOGITS + (uint32_t)cfg.n_vocab + 256;
        VkCommandBuffer cb = vk.begin(true);
        PC pc{};
        VkPipeline pipe = p_gemv_;
        if (c.fmt) {
            // fmt 14 (compact IQ2_XXS) uses 64 B records/block, not the 80 B
            // legacy block size of the GGUF type.
            const uint64_t blk_bytes =
                (c.fmt == 14) ? 64ull : (uint64_t)native_row_bytes(t->type);
            const uint64_t roff =
                c.off + (uint64_t)row * (uint64_t)(cols / 256) * blk_bytes;
            pc.u[0] = (uint32_t)(roff / 16);
            pc.u[1] = scratch;
            pc.u[2] = (uint32_t)cols;
            pc.u[3] = 1;
            pc.u[4] = 0;
            // Q6_K and fmt 14 keep their f16 side array in ws_.
            if (c.fmt == 4 || c.fmt == 14)
                pc.u[5] = (uint32_t)((c.soff + (uint64_t)row * (uint64_t)(cols / 256) * 2u) / 2u);
            pipe = gemv_pipe(c.fmt);
        } else {
            // Q8_0 fallback: int8 row + one f16 scale per 32 weights
            pc.u[0] = (uint32_t)((c.off + (uint64_t)row * (uint64_t)cols) / 16);
            pc.u[1] = (uint32_t)((c.soff + (uint64_t)row * (uint64_t)(cols / 32) * 2) / 2);
            pc.u[2] = 0; // activation quants offset
            pc.u[3] = 0; // activation scales offset
            pc.u[4] = (uint32_t)cols;
            pc.u[5] = scratch;
            pc.u[6] = 1;
            pc.u[7] = 0;
        }
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0, nullptr);
        vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, pc.u);
        vkCmdDispatch(cb, 1, 1, 1);
        vk.end(cb);
        vk.submit(cb);
        vk.wait();
        vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cb);
        vk.invalidate(act_);
        float gpu = ((const float*)act_.ptr)[scratch];
        double rel = fabs((double)gpu - ref) / std::max(1e-6, fabs(ref));
        const double tol = c.fmt ? 1e-3 : 5e-3; // Q8 fallback carries int8 rounding error
        logi("[test] gemv L%d %-18s fmt %d K %5d row %5d chunk %d | gpu %+.6f cpu %+.6f rel %.2e %s", li,
             c.n, (int)c.fmt, cols, row, (int)(c.off / kWqChunkBytes), gpu, ref, rel,
             rel < tol ? "OK" : "MISMATCH");
        // same row through the batched-GEMM path (must match the GEMV closely)
        if (c.fmt && !narrow_gemm_) {
            uint32_t* dyn = (uint32_t*)dyn_.ptr;
            dyn[4] = 1; // ntok
            vk.flush(dyn_);
            const uint32_t gs = act_off_.LOGITS;
            VkCommandBuffer cb2 = vk.begin(true);
            PC g{};
            g.u[0] = (uint32_t)(c.off / 16); // GEMM takes the tensor base
            if (c.fmt == 4) {
                // Q6_K: {wq_off, ws_off, out_off, cols, rows, ostride}
                g.u[1] = (uint32_t)(c.soff / 2);
                g.u[2] = gs;
                g.u[3] = (uint32_t)cols;
                g.u[4] = (uint32_t)rows;
                g.u[5] = (uint32_t)cols;
            } else {
                // native 32-token kernels: {wq_off, out_off, cols, rows, ostride, t_off}
                // fmt 14 adds ws_off in u[6].
                g.u[1] = gs;
                g.u[2] = (uint32_t)cols;
                g.u[3] = (uint32_t)rows;
                g.u[4] = (uint32_t)cols;
                g.u[5] = 0;
                if (c.fmt == 14) g.u[6] = (uint32_t)(c.soff / 2);
            }
            VkPipeline gp = gemm_pipe(c.fmt);
            vkCmdBindPipeline(cb2, VK_PIPELINE_BIND_POINT_COMPUTE, gp);
            vkCmdBindDescriptorSets(cb2, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0, nullptr);
            vkCmdPushConstants(cb2, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, g.u);
            // gemm_q6k runs 4 rows per workgroup, the other native GEMMs 8
            vkCmdDispatch(cb2, c.fmt == 4 ? ((uint32_t)rows + 3u) / 4u : ((uint32_t)rows + 7u) / 8u,
                          1, 1);
            vk.end(cb2);
            vk.submit(cb2);
            vk.wait();
            vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cb2);
            vk.invalidate(act_);
            float gg = ((const float*)act_.ptr)[gs + row];
            double dg = fabs((double)gg - (double)gpu);
            logi("[test] gemm L%d %-18s fmt %d row %5d | %.6f vs gemv %.6f | d %.3e %s", li, c.n,
                 (int)c.fmt, row, gg, gpu, dg, dg < 1e-3 ? "OK" : "MISMATCH");
            dyn[4] = 0;
            vk.flush(dyn_);

            // multi-token invariant: two identical activation rows must give
            // identical outputs (checks the TGROUP staging + token indexing)
            {
                VkCommandBuffer cb3 = vk.begin(true);
                PC q{};
                q.u[0] = act_off_.XB;
                q.u[1] = (uint32_t)(cols / 16); // second aq row
                q.u[2] = (uint32_t)(cols / 32);
                q.u[3] = (uint32_t)cols;
                q.u[4] = (uint32_t)(cols / 16); // asum row
                vkCmdBindPipeline(cb3, VK_PIPELINE_BIND_POINT_COMPUTE, p_quant_);
                vkCmdBindDescriptorSets(cb3, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0, nullptr);
                vkCmdPushConstants(cb3, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, q.u);
                vkCmdDispatch(cb3, (uint32_t)cols / 64, 1, 1);
                vk.barrier(cb3);
                uint32_t* d3 = (uint32_t*)dyn_.ptr;
                d3[4] = 2;
                vk.flush(dyn_);
                PC g3{};
                g3.u[0] = (uint32_t)(c.off / 16);
                if (c.fmt == 4) {
                    g3.u[1] = (uint32_t)(c.soff / 2);
                    g3.u[2] = gs;
                    g3.u[3] = (uint32_t)cols;
                    g3.u[4] = (uint32_t)rows;
                    g3.u[5] = (uint32_t)rows;
                } else {
                    g3.u[1] = gs;
                    g3.u[2] = (uint32_t)cols;
                    g3.u[3] = (uint32_t)rows;
                    g3.u[4] = (uint32_t)rows;
                    g3.u[5] = 0;
                    if (c.fmt == 14) g3.u[6] = (uint32_t)(c.soff / 2);
                }
                vkCmdBindPipeline(cb3, VK_PIPELINE_BIND_POINT_COMPUTE, gemm_pipe(c.fmt));
                vkCmdPushConstants(cb3, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, g3.u);
                vkCmdDispatch(cb3, c.fmt == 4 ? ((uint32_t)rows + 3u) / 4u : ((uint32_t)rows + 7u) / 8u,
                              1, 1);
                vk.end(cb3);
                vk.submit(cb3);
                vk.wait();
                vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cb3);
                vk.invalidate(act_);
                float a0 = ((const float*)act_.ptr)[gs + row];
                float a1 = ((const float*)act_.ptr)[gs + rows + row];
                double d3v = fabs((double)a1 - (double)a0);
                logi("[test] tok2 L%d %-18s fmt %d | tok0 %.6f tok1 %.6f | d %.3e %s", li, c.n,
                     (int)c.fmt, a0, a1, d3v, d3v < 1e-3 ? "OK" : "MISMATCH");
                d3[4] = 0;
                vk.flush(dyn_);
            }
        }
    }
}

// Verifies EVERY row of one native tensor against the CPU dequant reference.
// Tensor name comes from AULTRAI_VERIFY_TENSOR=<gguf name>.
void Engine::selftest_full_tensor(const std::string& name) {
    if (!native_q4k_) return;
    const GGUFTensor* t = gguf.find(name);
    if (!t) { logi("[full] %s not found", name.c_str()); return; }
    const int cols = (int)t->ne[0];
    const int rows = (int)(t->ne.size() > 1 ? t->ne[1] : 1);
    const bool q8_native = (t->type == 8); // Q8_0 is stored as-is, so it can be verified too
    if ((!native_row_bytes(t->type) && !q8_native) || (cols % 256 && !q8_native)) {
        logi("[full] %s type %d is not native, skipping", name.c_str(), (int)t->type);
        return;
    }
    uint64_t off = 0, soff = 0;
    int fmt = 0;
    bool fmt_known = false; // stored formats are 0-based: 0 means Q8_0, not "unknown"
    {
        // find the weight offset by walking the load list the same way
        std::string n = name;
        bool found = false;
        for (int i = 0; i < layers_loaded_ && !found; i++) {
            const Layer& L = layers_[(size_t)i];
            std::string pre = "blk." + std::to_string(i) + ".";
            struct E { const char* n; uint64_t q, s; uint8_t f; };
            E es[] = {{"attn_qkv.weight", L.qkv_q, L.qkv_s, L.fmt_qkv},
                      {"attn_q.weight", L.qkv_q, L.qkv_s, L.fmt_qkv},
                      {"ffn_gate_exps.weight", L.ge_q, L.ge_s, L.fmt_ge},
                      {"ffn_up_exps.weight", L.ue_q, L.ue_s, L.fmt_ue},
                      {"ffn_down_exps.weight", L.de_q, L.de_s, L.fmt_de},
                      {"ffn_gate_inp.weight", L.rt_q, L.rt_s, L.fmt_rt},
                      {"ffn_gate_inp_shexp.weight", L.shg_q, L.shg_s, L.fmt_shg},
                      {"ffn_gate_shexp.weight", L.she_q, L.she_s, L.fmt_she},
                      {"ffn_up_shexp.weight", L.shu_q, L.shu_s, L.fmt_shu},
                      {"ffn_down_shexp.weight", L.shd_q, L.shd_s, L.fmt_shd},
                      {"ssm_ba.weight", L.al_q, L.al_s, L.fmt_al},
                      {"attn_k.weight", L.k_q, L.k_s, L.fmt_k},
                      {"attn_v.weight", L.v_q, L.v_s, L.fmt_v},
                      {"attn_gate.weight", L.ag_q, L.ag_s, L.fmt_ag},
                      {"attn_output.weight", L.wo_q, L.wo_s, L.fmt_wo},
                      {"ffn_gate.weight", L.gu_q, L.gu_s, L.fmt_gu},
                      {"ffn_up.weight", L.gu2_q, L.gu2_s, L.fmt_gu2},
                      {"ffn_down.weight", L.wd_q, L.wd_s, L.fmt_wd},
                      {"ssm_out.weight", L.so_q, L.so_s, L.fmt_so},
                      {"ssm_alpha.weight", L.al_q, L.al_s, L.fmt_al},
                      {"ssm_beta.weight", L.be_q, L.be_s, L.fmt_be},
                      {"hc_attn_up.weight", L.hca_up_q, L.hca_up_s, L.fmt_hca_up},
                      {"hc_attn_down_inject.weight", L.hca_dn_q, L.hca_dn_s, L.fmt_hca_dn},
                      {"hc_ffn_up.weight", L.hcf_up_q, L.hcf_up_s, L.fmt_hcf_up},
                      {"hc_ffn_down_inject.weight", L.hcf_dn_q, L.hcf_dn_s, L.fmt_hcf_dn},
                      {"ple_key.weight", L.ple_key_q, L.ple_key_s, L.fmt_ple_key},
                      {"ple_value.weight", L.ple_value_q, L.ple_value_s, L.fmt_ple_value}};
            for (auto& e : es)
                if (n == pre + e.n) {
                    off = e.q;
                    soff = e.s;
                    fmt = e.f;
                    fmt_known = true;
                    found = true;
                }
        }
        if (!found && name == "output.weight") { off = head_q_; soff = head_s_; found = true; }
        if (!found && name == "token_embd.weight") { off = emb_q_; soff = emb_s_; found = true; }
        if (!found) { logi("[full] %s: offset not mapped", name.c_str()); return; }
        if (!fmt_known) {
            fmt = native_fmt_of(t->type);
            // Dense IQ2_XXS is stored as fmt 14 (compact 66 B) unless this is
            // one of the excluded custom-loader archs.
            if (t->type == 16 && (cols % 256) == 0 && !caps_.ds41 && !caps_.inkling &&
                name.find("_exps.") == std::string::npos)
                fmt = 14;
        }
    }

    const uint32_t scratch = act_off_.LOGITS;
    const bool use_gemm = getenv("AULTRAI_VERIFY_GEMM") != nullptr;
    const char* moe_env = getenv("AULTRAI_VERIFY_MOE");
    const char* moe_g_env = getenv("AULTRAI_VERIFY_MOE_G");
    const char* moe_w_env = getenv("AULTRAI_VERIFY_MOE_W");
    const bool use_moe_w = moe_w_env != nullptr;
    const bool use_moe_g = moe_g_env != nullptr || use_moe_w;
    const bool use_moe = moe_env != nullptr || use_moe_g;
    const char* exp_s = moe_env ? moe_env : (moe_g_env ? moe_g_env : moe_w_env);
    const uint32_t expert = (exp_s && *exp_s) ? (uint32_t)strtoul(exp_s, nullptr, 10) : 0u;
    uint32_t mrows = 1, moe_nsl = 1, moe_flags = 0;
    if (use_moe) {
        if (const char* s = getenv("AULTRAI_VERIFY_MOE_M")) mrows = (uint32_t)atoi(s);
        if (const char* s = getenv("AULTRAI_VERIFY_MOE_N")) moe_nsl = (uint32_t)atoi(s);
        if (const char* s = getenv("AULTRAI_VERIFY_MOE_F")) moe_flags = (uint32_t)atoi(s);
        if (mrows < 1) mrows = 1;
        if (moe_nsl < 1) moe_nsl = 1;
    }
    // The dense arm has no kernel for compact expert formats: gemv_pipe() /
    // gemm_pipe() fall back to Q8_0 / Q4_K and would compare garbage. Only the
    // MoE arm (AULTRAI_VERIFY_MOE) knows the compact layout.
    if (!use_moe && !dense_fmt_verifiable((uint8_t)fmt)) {
        logi("[full] %-24s fmt %d %6dx%-6d %s | SKIP (%s is only verifiable via AULTRAI_VERIFY_MOE)",
             name.c_str(), fmt, cols, rows, use_gemm ? "GEMM" : "GEMV",
             fmt == 22 ? "compact IQ3_S" : "no dense kernel for this format");
        return;
    }
    if (use_moe || use_gemm) {
        uint32_t* d = (uint32_t*)dyn_.ptr;
        d[4] = mrows;
        vk.flush(dyn_);
    }
    // Fill the activation quants with a deterministic non-trivial pattern: with an
    // all-zero aq every kernel trivially "passes" (reference == 0).
    {
        int8_t* qa = (int8_t*)aq_.ptr;
        uint16_t* da = (uint16_t*)asc_.ptr;
        int* as = (int*)asum_.ptr;
        // The grouped test may use one activation row per (token,slot) entry
        // (flags bit1), so fill every entry row with its own pattern.
        const uint32_t fill_rows = use_moe_g ? std::min<uint32_t>(mrows * moe_nsl, 512u) : mrows;
        for (uint32_t t = 0; t < fill_rows; t++) {
            int8_t* qa_t = qa + (size_t)t * cols;
            uint16_t* da_t = da + (size_t)t * (size_t)(cols / 32);
            int* as_t = as + (size_t)t * (size_t)(cols / 16);
            for (uint32_t i = 0; i < (uint32_t)cols; i++)
                qa_t[i] = (int8_t)((int)((i * 37u + 11u + t * 13u) % 255u) - 127);
            for (uint32_t b = 0; b < (uint32_t)cols / 32u; b++)
                da_t[b] = float_to_half(0.0007f + 0.000013f * (float)((b + t * 7u) % 97u));
            // the native Q4_K kernels use the per-16 block sums, so they must match aq
            for (uint32_t b = 0; b < (uint32_t)cols / 16u; b++) {
                int sum = 0;
                for (uint32_t i = 0; i < 16; i++) sum += (int)qa_t[(size_t)b * 16u + i];
                as_t[b] = sum;
            }
        }
        vk.flush(aq_);
        vk.flush(asc_);
        vk.flush(asum_);
        if (use_moe && (moe_flags & 5u)) { // accumulated output: start from a known zero
            memset((float*)act_.ptr + scratch, 0, (size_t)mrows * moe_nsl * rows * 4u);
            vk.flush(act_);
        }
    }
    VkCommandBuffer cb = vk.begin(true);
    PC pc{};
    pc.u[0] = (uint32_t)(off / 16);
    pc.u[1] = scratch;
    pc.u[2] = (uint32_t)cols;
    pc.u[3] = (uint32_t)rows;
    // dense-kernel field 4 is `accumulate`, not an output stride: passing `rows`
    // here made every check of a native tensor read `out += junk` (Q6_K looked
    // broken). The dense GEMV always writes.
    pc.u[4] = 0u;
    pc.u[5] = (uint32_t)(soff / 2);
    if (fmt == 0 && use_gemm) {
        // Q8_0 GEMM push-constant layout:
        // {wq_off, ws_off, out_off, aq_off, asc_off, cols, rows, ostride}
        pc.u[0] = (uint32_t)(off / 16);
        pc.u[1] = (uint32_t)(soff / 2);
        pc.u[2] = scratch;
        pc.u[3] = 0u;
        pc.u[4] = 0u;
        pc.u[5] = (uint32_t)cols;
        pc.u[6] = (uint32_t)rows;
        pc.u[7] = (uint32_t)rows;
    } else if (fmt == 0) {
        // Q8_0 uses its own push-constant layout:
        // {wq_off, ws_off, aq_off, asc_off, cols, out_off, rows, accumulate}
        pc.u[0] = (uint32_t)(off / 16);
        pc.u[1] = (uint32_t)(soff / 2);
        pc.u[2] = 0u;
        pc.u[3] = 0u;
        pc.u[4] = (uint32_t)cols;
        pc.u[5] = scratch;
        pc.u[6] = (uint32_t)rows;
        pc.u[7] = 0u;
    }
    if (use_moe) {
        // MoE expert GEMV: single slot, no slices, no routing weight -> must match
        // the dense GEMV result for that expert's rows
        uint32_t* d = (uint32_t*)dyn_.ptr;
        d[16] = expert;
        vk.flush(dyn_);
        PC m{};
        m.u[0] = (uint32_t)(off / 16);
        m.u[1] = fmt == 1 ? (uint32_t)(off / 16)
                           : (uint32_t)((fmt == 20 || fmt == 22) ? soff / 4 : soff / 2);
        m.u[2] = (uint32_t)cols;
        m.u[3] = scratch;
        m.u[4] = (uint32_t)rows;
        m.u[5] = 0u; // flags: one slot, no slices, no routing weight
        m.u[6] = 1u;
        m.u[7] = (uint32_t)((uint64_t)rows *
                            (size_t)((cols / 256) * ((fmt == 20 || fmt == 22) ? 96u
                                                                             : native_row_bytes(t->type))) /
                            16);
        const bool use_moe_b = getenv("AULTRAI_VERIFY_MOE_B") != nullptr || use_moe_g;
        // main: 4-rows-per-warp batched down arm (decode);
        // this branch: grouped / wide-row verification modes.
        const bool moe_wide = use_moe_b && cols == 512 &&
                              (fmt == 8 || fmt == 9 || fmt == 11 || fmt == 12 || fmt == 22) &&
                              getenv("AULTRAI_VERIFY_MOE_WIDE") != nullptr;
        if (use_moe_b) {
            uint32_t* d2 = (uint32_t*)dyn_.ptr;
            d2[4] = mrows;
            float one = 1.0f;
            uint32_t one_bits = 0;
            memcpy(&one_bits, &one, 4);
            for (uint32_t t = 0; t < mrows; t++)
                for (uint32_t j = 0; j < moe_nsl; j++) {
                    d2[16 + 2 * (t * moe_nsl + j)] = expert;
                    d2[16 + 2 * (t * moe_nsl + j) + 1] = one_bits;
                }
            vk.flush(dyn_);
            m.u[5] = moe_flags | (moe_wide ? 16u : 0u);
            m.u[6] = moe_nsl;
        }
        if (use_moe_g) {
            // Grouped path: sort the (token,slot) entries by expert, then run one
            // grouped pass over the whole expert (same push-constant layout as
            // graph_pre_moe). Verifies the shared map/kernel contract, not just
            // the per-token batched kernel. AULTRAI_VERIFY_MOE_W selects the
            // wide-row K=512 down kernel instead of the 4-row/subgroup one.
            VkPipeline gp = use_moe_w ? (fmt == 22 ? p_gemm_iq3sc_moe_gwd_ : p_gemm_iq2_moe_gwd_)
                                      : moe_pipe_grouped((uint8_t)fmt);
            if (gp == VK_NULL_HANDLE) {
                logi("[full] %s: no grouped kernel for fmt %d", name.c_str(), fmt);
            } else {
                const uint32_t map_off = 16u + 2u * mrows * moe_nsl;
                memset((uint32_t*)dyn_.ptr + map_off, 0,
                       (size_t)(2u * (uint32_t)cfg.n_expert + 4u) * 4u);
                vk.flush(dyn_);
                PC sp{};
                sp.u[0] = map_off;
                sp.u[1] = (uint32_t)cfg.n_expert;
                sp.u[2] = moe_nsl;
                sp.u[3] = mrows;
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_moe_sort_b_);
                vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds,
                                        0, nullptr);
                vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, sp.u);
                vkCmdDispatch(cb, 1, 1, 1);
                vk.barrier(cb);
                PC g{};
                uint32_t push = 32u;
                if (use_moe_w && fmt == 22) {
                    // compact IQ3_S wide kernel: 9-field PC
                    // {wq_off, map_off, sc_off, cols, out_off, rows, flags, nslot, stride}
                    g.u[0] = (uint32_t)(off / 16);
                    g.u[1] = map_off;
                    g.u[2] = (uint32_t)(soff / 4);
                    g.u[3] = (uint32_t)cols;
                    g.u[4] = scratch;
                    g.u[5] = (uint32_t)rows;
                    g.u[6] = moe_flags;
                    g.u[7] = moe_nsl;
                    g.u[8] = m.u[7];
                    push = (uint32_t)sizeof(PC);
                } else {
                    g.u[0] = (uint32_t)(off / 16);
                    g.u[1] = map_off;
                    g.u[2] = (uint32_t)cols;
                    g.u[3] = scratch;
                    g.u[4] = (uint32_t)rows;
                    g.u[5] = moe_flags | (use_moe_w ? (fmt == 9 ? 32u : (fmt == 7 ? 64u : 0u)) : 0u);
                    g.u[6] = moe_nsl;
                    g.u[7] = m.u[7];
                }
                const uint32_t egrid = std::min((uint32_t)cfg.n_expert, mrows * moe_nsl);
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, gp);
                vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds,
                                        0, nullptr);
                vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, push, g.u);
                vkCmdDispatch(cb, egrid,
                              use_moe_w ? (uint32_t)((rows + 255) / 256)
                                        : (uint32_t)((rows + 3) / 4),
                              1);
            }
        } else {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                          use_moe_b ? moe_pipe_batch((uint8_t)fmt)
                                    : moe_pipe_decode((uint8_t)fmt));
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0, nullptr);
        vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, m.u);
        if (use_moe_b)
            vkCmdDispatch(cb, mrows, moe_wide ? (uint32_t)((rows + 15) / 16)
                                              : (uint32_t)((rows + 3) / 4), 1);
        else
            vkCmdDispatch(cb, (uint32_t)((rows + 3) / 4), 1, 1);
        }
    } else {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                          use_gemm ? gemm_pipe((uint8_t)fmt) : gemv_pipe((uint8_t)fmt));
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0, nullptr);
        vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, pc.u);
        const uint32_t dense_gx =
            use_gemm ? (uint32_t)((rows + 7) / 8)
                     : (fmt == 14 ? (uint32_t)((rows + 15) / 16) : (uint32_t)((rows + 3) / 4));
        vkCmdDispatch(cb, dense_gx, 1, 1);
    }
    vk.end(cb);
    vk.submit(cb);
    vk.wait();
    vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cb);
    vk.invalidate(act_);
    const float* gpu = (const float*)act_.ptr + scratch;

    const int8_t* qa = (const int8_t*)aq_.ptr;
    const uint16_t* da = (const uint16_t*)asc_.ptr;
    const size_t rbytes = (size_t)(cols / gguf_type_block_elems(t->type)) *
                          gguf_type_block_bytes(t->type);
    std::vector<float> w((size_t)cols);
    std::vector<double> refv((size_t)mrows * (size_t)rows, 0.0);
    int bad = 0, first_bad = -1;
    double worst = 0;
    int bad_g = 0, first_bad_g = -1;
    double worst_g = 0;
    double first_bad_gpu = 0, first_bad_ref = 0;
    int first_bad_row = -1;
    for (int r = 0; r < rows; r++) {
        const uint8_t* srow =
            gguf.tensor_data(*t) + ((size_t)expert * (size_t)rows + (size_t)r) * rbytes;
        if (!dll_dequant((int)t->type, srow, cols, w.data()))
            dequant_blocks(t->type, srow, cols, w.data());
        if (!use_moe_g) {
        for (uint32_t tk = 0; tk < mrows; tk++) {
            const int8_t* qa_t = qa + (size_t)tk * cols;
            const uint16_t* da_t = da + (size_t)tk * (size_t)(cols / 32);
            double ref = 0;
            for (int b = 0; b < cols / 32; b++) {
                double acc = 0;
                for (int i = 0; i < 32; i++)
                    acc += (double)w[(size_t)(b * 32 + i)] * (double)qa_t[(size_t)b * 32 + i];
                ref += acc * half_to_float(da_t[b]);
            }
            const size_t oi = (size_t)tk * (size_t)rows + (size_t)r;
            refv[oi] = ref;
            const size_t gi = ((moe_flags & 4u) ? (size_t)tk * moe_nsl * rows : (size_t)tk * rows) +
                              (size_t)r;
            double rel = fabs((double)gpu[gi] - ref) / std::max(1e-6, fabs(ref));
            if (rel > worst) worst = rel;
            if (rel > 2e-3) { if (first_bad < 0) first_bad = (int)oi; bad++; }
        }
        } else {
        // Grouped reference: every (token,slot) entry is compared against the
        // activation row the flags select (bit1: entry-major, else per token)
        // and the output slot the flags select (bit2: per entry, else per token).
        // The error is normalised by the largest |ref| of the output row: with
        // 32 entries per expert some dots cancel to ~1e-6 and a relative check
        // would report float noise as a mismatch.
        std::vector<double> gs((size_t)mrows * moe_nsl);
        double amax = 0;
        for (uint32_t tk = 0; tk < mrows; tk++)
            for (uint32_t j = 0; j < moe_nsl; j++) {
                const uint32_t entry = tk * moe_nsl + j;
                const uint32_t arow = (moe_flags & 2u) ? entry : tk;
                const int8_t* qa_t = qa + (size_t)arow * cols;
                const uint16_t* da_t = da + (size_t)arow * (size_t)(cols / 32);
                double ref = 0;
                for (int b = 0; b < cols / 32; b++) {
                    double acc = 0;
                    for (int i = 0; i < 32; i++)
                        acc += (double)w[(size_t)(b * 32 + i)] * (double)qa_t[(size_t)b * 32 + i];
                    ref += acc * half_to_float(da_t[b]);
                }
                gs[entry] = ref;
                amax = std::max(amax, fabs(ref));
            }
        for (uint32_t tk = 0; tk < mrows; tk++)
            for (uint32_t j = 0; j < moe_nsl; j++) {
                const uint32_t entry = tk * moe_nsl + j;
                const uint32_t orow = (moe_flags & 4u) ? entry : tk;
                const double ref = gs[entry];
                const size_t gi = (size_t)orow * rows + (size_t)r;
                const double err = fabs((double)gpu[gi] - ref) / std::max(1e-30, amax);
                if (err > worst_g) worst_g = err;
                if (err > 2e-3) {
                    if (first_bad_g < 0) {
                        first_bad_g = (int)entry;
                        first_bad_gpu = gpu[gi];
                        first_bad_ref = ref;
                        first_bad_row = r;
                    }
                    bad_g++;
                }
            }
        }
    }
    if (bad && !use_moe && !use_gemm)
        logi("[full] %s rows 0..2 gpu %+.6f %+.6f %+.6f | ref %+.6f %+.6f %+.6f", name.c_str(),
             gpu[0], gpu[1], gpu[2], refv[0], refv[1], refv[2]);
    if (use_moe_g)
        logi("[full] %-24s fmt %d %6dx%-6d %s e%u M%u N%u fl%u out_bad %d first %d (row %d gpu %+.6f ref %+.6f) worst rel %.2e %s",
             name.c_str(), fmt, cols, rows, use_moe_w ? "WIDE" : "GROUPED", expert, mrows,
             moe_nsl, moe_flags, bad_g,
             first_bad_g, first_bad_row, first_bad_gpu, first_bad_ref, worst_g,
             bad_g == 0 ? "OK" : "MISMATCH");
    else
    logi("[full] %-24s fmt %d %6dx%-6d %s e%u M%u fl%u rows_bad %d first %d worst rel %.2e %s",
         name.c_str(), fmt, cols, rows, use_moe ? "MOE" : (use_gemm ? "GEMM" : "GEMV"), expert,
         mrows, moe_flags, bad, first_bad, worst, bad == 0 ? "OK" : "MISMATCH");
}

// Verifies every row of one native Q4_K tensor against the CPU dequant reference.
void Engine::selftest_q4k_full(int embd) {
    if (!native_q4k_ || layers_.empty()) return;
    const Layer& L = layers_[0];
    if (!L.fmt_gu) return;
    const GGUFTensor* t = gguf.find("blk.0.ffn_gate.weight");
    if (!t || (int)t->ne[0] != embd || t->type != 12) return;
    const int cols = embd, rows = (int)t->ne[1];
    const int8_t* qa = (const int8_t*)aq_.ptr;
    const uint16_t* da = (const uint16_t*)asc_.ptr;

    // GPU: whole tensor, one row per output element (scratch = logits area)
    const uint32_t scratch = act_off_.LOGITS;
    VkCommandBuffer cb = vk.begin(true);
    PC pc{};
    pc.u[0] = (uint32_t)(L.gu_q / 16);
    pc.u[1] = scratch;
    pc.u[2] = (uint32_t)cols;
    pc.u[3] = (uint32_t)rows;
    pc.u[4] = 0;
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_gemv_q4k_);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0, nullptr);
    vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, pc.u);
    vkCmdDispatch(cb, (uint32_t)((rows + 3) / 4), 1, 1);
    vk.end(cb);
    vk.submit(cb);
    vk.wait();
    vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cb);
    vk.invalidate(act_);
    const float* gpu = (const float*)act_.ptr + scratch;

    const size_t rbytes = (size_t)(cols / 256) * 144;
    std::vector<float> w((size_t)cols);
    int bad = 0, first_bad = -1;
    double worst = 0;
    for (int r = 0; r < rows; r++) {
        dequant_blocks(t->type, gguf.tensor_data(*t) + (size_t)r * rbytes, cols, w.data());
        double ref = 0;
        for (int b = 0; b < cols / 32; b++) {
            double acc = 0;
            for (int i = 0; i < 32; i++)
                acc += (double)w[(size_t)(b * 32 + i)] * (double)qa[(size_t)b * 32 + i];
            ref += acc * half_to_float(da[b]);
        }
        double rel = fabs((double)gpu[r] - ref) / std::max(1e-6, fabs(ref));
        if (rel > worst) worst = rel;
        if (rel > 1e-3) {
            if (first_bad < 0) first_bad = r;
            bad++;
        }
    }
    logi("[test] q4k full tensor: %d rows x %d cols -> %d bad rows (first %d), worst rel %.2e %s", rows, cols,
         bad, first_bad, worst, bad == 0 ? "OK" : "MISMATCH");
}

void Engine::selftest_q4k(int embd) {
    if (!native_q4k_ || layers_.empty()) return;
    selftest_q4k_full(embd);
    int probes[] = {0, layers_loaded_ / 2, layers_loaded_ - 1};
    for (int li : probes) selftest_q4k_layer(li, embd);
}

void Engine::selftest_rope(int hd, int nrot, int npos) {
    // Writes a temporary inv_freq table for `nrot`, runs the decode rope kernel on
    // one head, and compares against a CPU reference. Verifies the partial-RoPE
    // path used by qwen35 (only the first nrot dims rotate).
    if (nrot > hd || (nrot & 1)) return;
    float* wf = (float*)wf_.ptr;
    std::vector<float> inv((size_t)(nrot / 2));
    for (int j = 0; j < nrot / 2; j++)
        inv[(size_t)j] = 1.0f / powf(cfg.rope_theta, (float)(2 * j) / (float)nrot);
    memcpy(wf + test_wf_off_, inv.data(), inv.size() * 4);
    vk.flush(wf_);

    const uint32_t scratch = act_off_.LOGITS + (uint32_t)cfg.n_vocab; // past the logits
    if (scratch + (uint32_t)(2 * hd) > act_off_.total) {
        logi("[test] rope: no scratch space, skipped");
        return;
    }
    float* a = (float*)act_.ptr;
    std::vector<float> src((size_t)hd);
    for (int i = 0; i < hd; i++) src[(size_t)i] = sinf((float)i * 0.37f) * 1.5f + 0.05f * (float)i;

    double worst = 0;
    for (int pos = 0; pos < npos; pos++) {
        memcpy(a + scratch, src.data(), (size_t)hd * 4);
        vk.flush(act_);
        uint32_t* dyn = (uint32_t*)dyn_.ptr;
        dyn[0] = (uint32_t)pos;
        vk.flush(dyn_);

        VkCommandBuffer cb = vk.begin(true);
        PC pc{};
        pc.u[0] = scratch;        // q
        pc.u[1] = scratch;        // k (unused, same buffer)
        pc.u[2] = 1;              // n_heads
        pc.u[3] = 0;              // n_kv_heads -> only the q head runs
        pc.u[4] = (uint32_t)hd;
        pc.u[5] = (uint32_t)test_wf_off_;
        pc.u[6] = (uint32_t)nrot;
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p_rope_);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0, nullptr);
        vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, pc.u);
        vkCmdDispatch(cb, 1, 1, 1);
        vk.end(cb);
        vk.submit(cb);
        vk.wait();
        vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cb);
        vk.invalidate(act_);

        std::vector<float> ref = src;
        const int half = nrot / 2;
        for (int j = 0; j < half; j++) {
            float angle = (float)pos * inv[(size_t)j];
            float c = cosf(angle), s = sinf(angle);
            float x0 = src[(size_t)j], x1 = src[(size_t)(j + half)];
            ref[(size_t)j] = x0 * c - x1 * s;
            ref[(size_t)(j + half)] = x1 * c + x0 * s;
        }
        for (int i = 0; i < hd; i++) worst = std::max(worst, fabs((double)a[scratch + i] - (double)ref[(size_t)i]));
    }
    logi("[test] rope partial: hd %d, n_rot %d, %d positions -> max abs d = %.3e %s", hd, nrot, npos, worst,
         worst < 2e-5 ? "OK" : "MISMATCH");
}

} // namespace aul
