// GGUF tensors -> SoA native blobs (repack orchestration).
#include "model.h"
#include "model/internal.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace aul {
void repack_ds41_weights(Engine& eng) {
    const int E = eng.cfg.n_embd, HD = eng.cfg.head_dim;
    const int qlr = eng.cfg.ds41.q_lora_rank;
    const int nexp = eng.cfg.n_expert;
    const int hc = std::max(1, eng.cfg.hc_count);
    const int mix_hc = (2 + hc) * hc;
    float* wf = (float*)eng.wf_.ptr;
    uint64_t qcur = 0, scur = 0, wfcur = 0;

    {
        const int nrot = eng.cfg.n_rot;
        const int half_rot = nrot / 2; // 32
        eng.invfreq_off_ = 0;
        std::vector<float> inv_swa((size_t)half_rot);
        std::vector<float> inv_yarn((size_t)half_rot);
        const float theta = eng.cfg.rope_theta;
        const float factor = std::max(1.0f, eng.cfg.ds41.yarn_factor);
        const float orig_ctx = (float)std::max(1, eng.cfg.ds41.rope_orig_ctx);
        const float pi2 = 6.283185307179586f;
        // Compressed-KV layers use YaRN with the compress rope base; plain SWA layers
        // keep the model rope base with no YaRN (reference: compress_ratio == 0).
        const float theta_yarn = eng.cfg.ds41.compress_rope_theta;
        auto corr_dim = [&](float n_rot_cycles) -> float {
            return ((float)nrot * std::log(orig_ctx / (n_rot_cycles * pi2))) / (2.0f * std::log(theta_yarn));
        };
        float low = std::max(0.0f, std::floor(corr_dim(eng.cfg.ds41.yarn_beta_fast)));
        float high = std::min((float)(nrot - 1), std::ceil(corr_dim(eng.cfg.ds41.yarn_beta_slow)));
        if (low == high) high += 0.001f;
        for (int j = 0; j < half_rot; j++) {
            float f_ext = 1.0f / powf(theta, (float)(2 * j) / (float)nrot);
            float f_yarn = 1.0f / powf(theta_yarn, (float)(2 * j) / (float)nrot);
            float f_int = f_yarn / factor;
            float y = ((float)j - low) / (high - low);
            float ramp = std::min(1.0f, std::max(0.0f, y));
            inv_swa[(size_t)j]  = f_ext;
            inv_yarn[(size_t)j] = (factor > 1.0f) ? (f_int * ramp + f_yarn * (1.0f - ramp)) : f_yarn;
        }
        memcpy(wf + 0,        inv_swa.data(),  (size_t)half_rot * 4);
        memcpy(wf + half_rot, inv_yarn.data(), (size_t)half_rot * 4);
        wfcur = (uint64_t)(2 * half_rot); // 64 floats
        logi("[ds41] RoPE tables ready: SWA theta=%.0f, YaRN factor=%.1f orig_ctx=%d low=%.0f high=%.0f sw=%d cand_src=%d",
             (double)theta, (double)factor, eng.cfg.ds41.rope_orig_ctx, (double)low, (double)high,
             eng.cfg.sliding_window, eng.cfg.ds41.candidate_source_layer);
    }

    auto append_q8 = [&](const std::string& name, uint64_t& qoff, uint64_t& soff, uint8_t* fmt) {
        eng.repack_append(name, qoff, soff, fmt, false, 1u, false, qcur, scur);
    };
    auto try_copy_f = [&](const std::string& name, uint32_t& off, int count) {
        const GGUFTensor* t = eng.gguf.find(name);
        if (!t) return;
        if ((int)t->n_elements != count)
            fail("Tensor %s: expected %d values, got %llu", name.c_str(), count,
                 (unsigned long long)t->n_elements);
        off = (uint32_t)wfcur;
        if (t->type == 0) {
            eng.gguf.read_tensor(*t, 0, wf + wfcur, (size_t)count * 4);
        } else if (t->type == 30 || t->type == 1) {
            std::vector<uint16_t> h((size_t)count);
            eng.gguf.read_tensor(*t, 0, h.data(), (size_t)count * 2);
            for (int i = 0; i < count; i++) {
                if (t->type == 30) {
                    uint32_t bits = (uint32_t)h[i] << 16;
                    memcpy(wf + wfcur + (uint64_t)i, &bits, 4);
                } else {
                    wf[wfcur + (uint64_t)i] = half_to_float(h[i]);
                }
            }
        } else {
            const size_t be = gguf_type_block_elems(t->type);
            const size_t bb = gguf_type_block_bytes(t->type);
            std::vector<uint8_t> raw(((size_t)count / be) * bb);
            eng.gguf.read_tensor(*t, 0, raw.data(), raw.size());
            std::vector<float> tmp((size_t)count);
            dequant_blocks(t->type, raw.data(), count, tmp.data());
            memcpy(wf + wfcur, tmp.data(), (size_t)count * 4);
        }
        wfcur += (uint64_t)count;
    };
    auto try_copy_f2d = [&](const std::string& name, uint32_t& off, int rows, int cols) {
        const GGUFTensor* t = eng.gguf.find(name);
        if (!t) return;
        const int count = rows * cols;
        if ((int)t->n_elements != count)
            fail("Tensor %s: expected %d values, got %llu", name.c_str(), count,
                 (unsigned long long)t->n_elements);
        std::vector<float> tmp((size_t)count);
        if (t->type == 0) {
            eng.gguf.read_tensor(*t, 0, tmp.data(), (size_t)count * 4);
        } else if (t->type == 30 || t->type == 1) {
            std::vector<uint16_t> h((size_t)count);
            eng.gguf.read_tensor(*t, 0, h.data(), (size_t)count * 2);
            for (int k = 0; k < count; k++) {
                if (t->type == 30) {
                    uint32_t bits = (uint32_t)h[(size_t)k] << 16;
                    memcpy(&tmp[(size_t)k], &bits, 4);
                } else {
                    tmp[(size_t)k] = half_to_float(h[(size_t)k]);
                }
            }
        } else {
            const size_t be = gguf_type_block_elems(t->type);
            const size_t bb = gguf_type_block_bytes(t->type);
            std::vector<uint8_t> raw(((size_t)count / be) * bb);
            eng.gguf.read_tensor(*t, 0, raw.data(), raw.size());
            dequant_blocks(t->type, raw.data(), count, tmp.data());
        }
        off = (uint32_t)wfcur;
        if (!t->ne.empty() && t->ne[0] == (uint64_t)rows && rows != cols) {
            if (name.find("blk.0.") == 0 || name.find("blk.1.") == 0 || name.find("blk.3.") == 0)
                logi("[ds41] auto-transposed %s (ne[0]=%llu -> [%d, %d])",
                     name.c_str(), (unsigned long long)t->ne[0], rows, cols);
            float* dst = wf + wfcur;
            for (int c = 0; c < cols; c++)
                for (int r = 0; r < rows; r++)
                    dst[(size_t)r * (size_t)cols + (size_t)c] = tmp[(size_t)c * (size_t)rows + (size_t)r];
        } else {
            if (name == "blk.0.hc_attn_fn.weight")
                logi("[ds41] %s shape ne[0]=%llu (kept [%d, %d])",
                     name.c_str(), (unsigned long long)t->ne[0], rows, cols);
            memcpy(wf + wfcur, tmp.data(), (size_t)count * 4);
        }
        wfcur += (uint64_t)count;
    };

    eng.layers_.resize((size_t)eng.layers_loaded_);
    int kv_idx = 0;
    for (int i = 0; i < eng.layers_loaded_; i++) {
        if ((i % 4) == 0)
            logi("[mem] ds41 repack layer %d/%d (%.1f MB wq, %.1f MB wf)",
                 i, eng.layers_loaded_, (double)qcur / 1048576.0, (double)(wfcur * 4) / 1048576.0);
        Engine::Layer& L = eng.layers_[(size_t)i];
        L.is_ssm = false;
        L.is_conv = false;
        L.is_moe = true;
        L.kv_slot = kv_idx++;
        L.ds41.kv_slot = L.kv_slot;
        L.ds41.compress_ratio = (i < (int)eng.cfg.ds41.compress_ratios.size())
                                    ? eng.cfg.ds41.compress_ratios[(size_t)i] : 0;
        L.ds41.is_kv_source = std::find(eng.cfg.ds41.kv_source_layers.begin(),
                                            eng.cfg.ds41.kv_source_layers.end(), i) !=
                                  eng.cfg.ds41.kv_source_layers.end();
        L.ds41.is_index_source = std::find(eng.cfg.ds41.index_source_layers.begin(),
                                               eng.cfg.ds41.index_source_layers.end(), i) !=
                                     eng.cfg.ds41.index_source_layers.end();

        const std::string p = "blk." + std::to_string(i) + ".";
        append_q8(p + "attn_q_a.weight",      L.ds41.q_a_q,    L.ds41.q_a_s,    &L.ds41.fmt_q_a);
        append_q8(p + "attn_q_b.weight",      L.ds41.q_b_q,    L.ds41.q_b_s,    &L.ds41.fmt_q_b);
        append_q8(p + "attn_kv.weight",       L.ds41.kv_q,     L.ds41.kv_s,     &L.ds41.fmt_kv);
        append_q8(p + "attn_output_a.weight", L.ds41.o_a_q,    L.ds41.o_a_s,    &L.ds41.fmt_o_a);
        append_q8(p + "attn_output_b.weight", L.ds41.o_b_q,    L.ds41.o_b_s,    &L.ds41.fmt_o_b);
        append_q8(p + "ffn_gate_shexp.weight",L.ds41.she_q,    L.ds41.she_s,    &L.ds41.fmt_she);
        append_q8(p + "ffn_up_shexp.weight",  L.ds41.shu_q,    L.ds41.shu_s,    &L.ds41.fmt_shu);
        append_q8(p + "ffn_down_shexp.weight",L.ds41.shd_q,    L.ds41.shd_s,    &L.ds41.fmt_shd);
        if (const GGUFTensor* ekv = eng.gguf.find(p + "engram_kv.weight")) {
            append_q8(p + "engram_kv.weight", L.ds41.eng_kv_q, L.ds41.eng_kv_s, &L.ds41.fmt_eng_kv);
            L.ds41.eng_kv_cols = (uint32_t)ekv->ne[0];
            L.ds41.eng_kv_rows = (uint32_t)(ekv->ne.size() > 1 ? ekv->ne[1] : 1);
            logi("[ds41] layer %d engram_kv shape: cols=%u rows=%u fmt=%u",
                 i, L.ds41.eng_kv_cols, L.ds41.eng_kv_rows, (unsigned)L.ds41.fmt_eng_kv);
        }

        try_copy_f(p + "attn_norm.weight",           L.ds41.attn_norm,   E);
        try_copy_f(p + "attn_q_a_norm.weight",         L.ds41.q_a_norm,    qlr);
        try_copy_f(p + "attn_kv_a_norm.weight",        L.ds41.kv_a_norm,   HD);
        try_copy_f(p + "ffn_norm.weight",              L.ds41.ffn_norm,    E);
        try_copy_f(p + "attn_sinks.weight",            L.ds41.attn_sinks,  eng.cfg.n_heads);
        try_copy_f2d(p + "ffn_gate_inp.weight",        L.ds41.rt_wf,       nexp, E);
        try_copy_f(p + "exp_probs_b.bias",             L.ds41.exp_b_wf,    nexp);
        try_copy_f(p + "exp_probs_b_vl.bias",          L.ds41.exp_b_vl_wf, nexp);
        try_copy_f2d(p + "hc_attn_fn.weight",          L.ds41.hc_attn_fn,  mix_hc, hc * E);
        try_copy_f(p + "hc_attn_base.weight",          L.ds41.hc_attn_base,mix_hc);
        try_copy_f(p + "hc_attn_scale.weight",         L.ds41.hc_attn_scale,3);
        try_copy_f2d(p + "hc_ffn_fn.weight",           L.ds41.hc_ffn_fn,   mix_hc, hc * E);
        try_copy_f(p + "hc_ffn_base.weight",           L.ds41.hc_ffn_base, mix_hc);
        try_copy_f(p + "hc_ffn_scale.weight",          L.ds41.hc_ffn_scale,3);
        try_copy_f(p + "attn_compressor_gate.weight",  L.ds41.comp_gate_wf,E * HD);
        try_copy_f(p + "attn_compressor_kv.weight",    L.ds41.comp_kv_wf,  E * HD);
        try_copy_f(p + "attn_compressor_norm.weight",  L.ds41.comp_norm_wf,HD);
        try_copy_f2d(p + "indexer.proj.weight",        L.ds41.idx_proj_wf, eng.cfg.ds41.index_n_heads, E);
        try_copy_f2d(p + "indexer.attn_q_b.weight",    L.ds41.idx_qb_wf,   eng.cfg.ds41.index_n_heads * eng.cfg.ds41.index_head_dim, qlr);
        try_copy_f2d(p + "indexer.attn_k.weight",      L.ds41.idx_k_wf,    eng.cfg.ds41.index_head_dim, HD);
        try_copy_f(p + "indexer.k_norm.weight",        L.ds41.idx_knorm_wf,eng.cfg.ds41.index_head_dim);
        try_copy_f2d(p + "engram_gate.weight",         L.ds41.eng_gate_wf, hc, E);
    }

    if (const GGUFTensor* t = eng.gguf.find("token_embd.weight")) {
        const uint64_t rb = (t->ne[0] / gguf_type_block_elems(t->type)) * gguf_type_block_bytes(t->type);
        eng.emb_q_ = 0; eng.emb_s_ = 0; eng.emb_fmt_ = 2;
        eng.emb_type_ = (uint8_t)t->type;
        eng.emb_rowbytes_ = (uint32_t)rb;
        eng.emb_file_off_ = t->offset;
        eng.emb_host_ = nullptr;
    }
    if (eng.gguf.find("output.weight"))
        append_q8("output.weight", eng.head_q_, eng.head_s_, &eng.head_fmt_);
    if (const GGUFTensor* on = eng.gguf.find("output_norm.weight")) {
        eng.out_norm_ = (uint32_t)wfcur;
        eng.gguf.read_tensor(*on, 0, wf + wfcur, (size_t)E * 4);
        wfcur += (uint64_t)E;
    }

    eng.wq_flush();
    eng.vk.flush(eng.ws_);
    eng.vk.flush(eng.wf_);
    logi("[mem] ds41 resident repacked: %.1f MB wq, %.1f MB ws, %.1f MB wf (experts & engram streamed from SSD)",
         (double)qcur / 1048576.0, (double)scur / 1048576.0, (double)(wfcur * 4) / 1048576.0);
}

void Engine::repack_weights() {
    if (caps_.inkling) { // Inkling-2 has a dedicated manifest + gate_up split loader
        repack_inkling();
        return;
    }
    if (caps_.ds41) {
        repack_ds41_weights(*this);
        return;
    }
    if (arch_ == "gemma4") {
        const int E = cfg.n_embd;
        uint8_t* ws = (uint8_t*)ws_.ptr;
        float* wf = (float*)wf_.ptr;
        uint64_t qcur = 0, scur = 0, wfcur = 0;
        // RoPE tables: SWA layers use theta_swa over n_rot_swa dims; full layers
        // use theta_full with proportional RoPE (rope_freqs.weight factors:
        // only the first pairs rotate, the rest have zero frequency).
        {
            const int half_swa = std::max(1, cfg.g4.n_rot_swa / 2);
            std::vector<float> inv((size_t)half_swa);
            for (int j = 0; j < half_swa; j++)
                inv[(size_t)j] = 1.0f / powf(cfg.g4.theta_swa, (float)(2 * j) / (float)cfg.g4.n_rot_swa);
            invfreq_off_ = 0;
            memcpy(wf + invfreq_off_, inv.data(), (size_t)half_swa * 4);
            const int half_full = std::max(1, cfg.g4.n_rot_full / 2);
            std::vector<float> ff((size_t)half_full, 0.0f);
            const GGUFTensor* rf = gguf.find("rope_freqs.weight");
            const float* rf_data = (rf && rf->type == 0 && (int)rf->n_elements >= half_full)
                                       ? (const float*)gguf.tensor_data(*rf)
                                       : nullptr;
            for (int j = 0; j < half_full; j++) {
                const float factor = rf_data ? rf_data[j]
                                             : (j < cfg.g4.n_rot_full / 8 ? 1.0f : 1e30f);
                ff[(size_t)j] = (factor >= 1e6f)
                                    ? 0.0f
                                    : (1.0f / powf(cfg.g4.theta_full,
                                                   (float)(2 * j) / (float)cfg.g4.n_rot_full)) /
                                          factor;
            }
            memcpy(wf + cfg.g4.invfreq_full_off, ff.data(), (size_t)half_full * 4);
            wfcur = (uint64_t)(half_swa + half_full);
        }
        auto append_q8 = [&](const std::string& name, uint64_t& qoff, uint64_t& soff,
                             uint8_t* fmt = nullptr, bool force_q8 = false,
                             uint32_t rows_mul = 1, bool compact = false) {
            repack_append(name, qoff, soff, fmt, force_q8, rows_mul, compact, qcur, scur);
        };
        auto copy_float = [&](const std::string& name, uint32_t& off, int count) {
            const GGUFTensor* t = gguf.find(name);
            if (!t) fail("gemma4: Missing tensor %s", name.c_str());
            if ((int)t->n_elements != count)
                fail("gemma4: Tensor %s expected %d floats, got %llu", name.c_str(), count,
                     (unsigned long long)t->n_elements);
            off = (uint32_t)wfcur;
            memcpy(wf + wfcur, gguf.tensor_data(*t), (size_t)count * 4);
            wfcur += (uint64_t)count;
        };
        const bool dnq8 = getenv("AULTRAI_DN_Q8") != nullptr;
        const GGUFValue* swp = gguf.find_kv(meta_arch_ + ".attention.sliding_window_pattern");
        layers_.resize((size_t)layers_loaded_);
        for (int i = 0; i < layers_loaded_; i++) {
            if (layers_loaded_ > 8 && (i % 4) == 0)
                logi("[mem] gemma4 repack layer %d/%d (%.0f MB so far)", i, layers_loaded_,
                     qcur / 1048576.0);
            Layer& L = layers_[(size_t)i];
            const std::string p = "blk." + std::to_string(i) + ".";
            L.is_ssm = false;
            L.is_conv = false;
            L.is_moe = true;
            L.has_rope = true;
            L.sliding = (swp && swp->type == GGUF_ARRAY && (size_t)i < swp->as_a().size())
                            ? (swp->as_a()[(size_t)i].as_i() != 0)
                            : false;
            const int l_hd = cfg.g4.head_dim[(size_t)i];
            const int l_kv = cfg.g4.kv_heads[(size_t)i];
            const int prod = l_kv * l_hd;
            if (prod <= 0 || (cfg.g4.max_row_prod % prod) != 0)
                fail("gemma4: layer %d bad KV row product %d (max %d)", i, prod,
                     cfg.g4.max_row_prod);
            L.kv_slot = i * (cfg.g4.max_row_prod / prod);
            L.attn_sinks = UINT32_MAX;
            append_q8(p + "attn_q.weight", L.qkv_q, L.qkv_s, &L.fmt_qkv, true);
            append_q8(p + "attn_k.weight", L.k_q, L.k_s, &L.fmt_k, true);
            if (gguf.find(p + "attn_v.weight")) {
                append_q8(p + "attn_v.weight", L.v_q, L.v_s, &L.fmt_v, true);
                L.has_v_proj = true;
            } else {
                L.has_v_proj = false;
                L.v_q = 0; L.v_s = 0; L.fmt_v = 0;
            }
            append_q8(p + "attn_output.weight", L.wo_q, L.wo_s, &L.fmt_wo, true);
            copy_float(p + "attn_norm.weight", L.attn_norm, E);
            copy_float(p + "post_attention_norm.weight", L.post_attn_norm, E);
            copy_float(p + "ffn_norm.weight", L.ffn_norm, E);
            copy_float(p + "post_ffw_norm.weight", L.post_ffn_norm, E);
            copy_float(p + "post_ffw_norm_1.weight", L.post_ffn_norm_1, E);
            copy_float(p + "post_ffw_norm_2.weight", L.post_ffn_norm_2, E);
            copy_float(p + "pre_ffw_norm_2.weight", L.pre_ffn_norm_2, E);
            copy_float(p + "attn_q_norm.weight", L.q_norm, l_hd);
            copy_float(p + "attn_k_norm.weight", L.k_norm, l_hd);
            append_q8(p + "ffn_gate.weight", L.gu_q, L.gu_s, &L.fmt_gu, true);
            append_q8(p + "ffn_up.weight", L.gu2_q, L.gu2_s, &L.fmt_gu2, true);
            append_q8(p + "ffn_down.weight", L.wd_q, L.wd_s, &L.fmt_wd, true);
            // Router (F32 weight copied to wf; scale vector) and per-layer scales.
            copy_float(p + "ffn_gate_inp.weight", L.rt_f32, cfg.n_expert * E);
            copy_float(p + "ffn_gate_inp.scale", L.rt_scale, E);
            copy_float(p + "ffn_down_exps.scale", L.de_scale, cfg.n_expert);
            copy_float(p + "layer_output_scale.weight", L.out_scale, 1);
            // Fused ffn_gate_up_exps [cols, 2*ff, experts] -> gate/up expert blobs.
            {
                const char* nm = "ffn_gate_up_exps.weight";
                const std::string full_name = p + nm;
                const GGUFTensor* t = gguf.find(full_name);
                if (!t) fail("gemma4: Missing tensor %s", full_name.c_str());
                if (t->ne.size() != 3 || (t->ne[1] % 2) || t->ne[2] != (uint64_t)cfg.n_expert)
                    fail("gemma4: %s expected [cols, 2*ff, %d experts]", full_name.c_str(),
                         cfg.n_expert);
                const uint32_t cols = (uint32_t)t->ne[0], full = (uint32_t)t->ne[1];
                const uint32_t half = full / 2, experts = (uint32_t)t->ne[2];
                const size_t be = gguf_type_block_elems(t->type), bb = gguf_type_block_bytes(t->type);
                if (!be || !bb || (cols % be) != 0)
                    fail("gemma4: %s bad block type %s", full_name.c_str(),
                         gguf_type_name(t->type));
                const uint64_t row_bytes = (uint64_t)(cols / be) * bb;
                const uint8_t* base = gguf.tensor_data(*t);
                uint64_t q_gate = qcur, s_gate = scur;
                uint64_t gate_qbytes = 0, gate_sbytes = 0, up_qbytes = 0, up_sbytes = 0;
                repack_blob_at(full_name, base, half, cols, t->type, q_gate, s_gate,
                               &L.fmt_ge, false, true, false, gate_qbytes, gate_sbytes);
                const uint64_t q_up = q_gate + (uint64_t)experts * gate_qbytes;
                const uint64_t s_up = s_gate + (uint64_t)experts * gate_sbytes;
                repack_blob_at(full_name, base + (uint64_t)half * row_bytes, half, cols, t->type,
                               q_up, s_up, &L.fmt_ue, false, true, false, up_qbytes, up_sbytes);
                for (uint32_t e = 1; e < experts; e++) {
                    const uint8_t* src = base + (uint64_t)e * full * row_bytes;
                    uint64_t tq = 0, ts = 0;
                    repack_blob_at(full_name, src, half, cols, t->type,
                                   q_gate + (uint64_t)e * gate_qbytes,
                                   s_gate + (uint64_t)e * gate_sbytes, nullptr, false, true,
                                   false, tq, ts);
                    if (tq != gate_qbytes || ts != gate_sbytes)
                        fail("gemma4: %s expert %u gate blob size drift", full_name.c_str(), e);
                    repack_blob_at(full_name, src + (uint64_t)half * row_bytes, half, cols,
                                   t->type, q_up + (uint64_t)e * up_qbytes,
                                   s_up + (uint64_t)e * up_sbytes, nullptr, false, true, false,
                                   tq, ts);
                    if (tq != up_qbytes || ts != up_sbytes)
                        fail("gemma4: %s expert %u up blob size drift", full_name.c_str(), e);
                }
                qcur = q_up + (uint64_t)experts * up_qbytes;
                scur = s_up + (uint64_t)experts * up_sbytes;
                L.ge_q = q_gate; L.ge_s = s_gate;
                L.ue_q = q_up;   L.ue_s = s_up;
                L.ge_stride = (uint32_t)(gate_qbytes / 16u);
                L.ue_stride = (uint32_t)(up_qbytes / 16u);
            }
            {
                const char* nm = "ffn_down_exps.weight";
                append_q8(p + nm, L.de_q, L.de_s, &L.fmt_de, dnq8,
                          (uint32_t)cfg.n_expert, true);
                const GGUFTensor* t = gguf.find(p + nm);
                if (!t) fail("gemma4: Missing tensor %s%s", p.c_str(), nm);
                const uint64_t cols = (uint64_t)cfg.n_ff_exp, rows = (uint64_t)E;
                const bool nat = L.fmt_de && native_row_bytes(t->type) && ((cols % 256) == 0);
                const uint64_t rowb = nat ? (uint64_t)native_row_bytes(t->type) : 0;
                const uint64_t bytes = nat ? (cols / 256) * rowb * rows : cols * rows;
                L.de_stride = (uint32_t)(bytes / 16u);
            }
        }
        append_q8("token_embd.weight", emb_q_, emb_s_, &emb_fmt_, true);
        if (gguf.find("output.weight")) {
            append_q8("output.weight", head_q_, head_s_, &head_fmt_, false);
        } else {
            head_q_ = emb_q_;
            head_s_ = emb_s_;
            head_fmt_ = emb_fmt_;
        }
        const GGUFTensor* on = gguf.find("output_norm.weight");
        if (!on) fail("gemma4: Missing tensor output_norm.weight");
        if (wfcur > out_norm_) fail("gemma4: wf overflow (%llu > %u)", (unsigned long long)wfcur, out_norm_);
        memcpy(wf + out_norm_, gguf.tensor_data(*on), (size_t)E * 4);
        (void)ws;
        wq_flush();
        vk.flush(ws_);
        vk.flush(wf_);
        logi("[mem] gemma4 repacked: %.1f MB quants + %.1f MB scales", qcur / 1048576.0,
             scur / 1048576.0);
        return;
    }
    const int E = cfg.n_embd, HD = cfg.head_dim;
    const bool q35 = caps_.hybrid;
    const int ssm_ch = q35 ? (2 * cfg.ssm_group * cfg.ssm_state + cfg.ssm_dt_rank * cfg.ssm_state) : 0;
    uint8_t* ws = (uint8_t*)ws_.ptr;
    float* wf = (float*)wf_.ptr;
    uint64_t qcur = 0, scur = 0, wfcur = 0;

    // inv_freq for (partial) rope: only cfg.n_rot of head_dim dims rotate
    const int nrot = cfg.n_rot;
    {
        std::vector<float> inv((size_t)(nrot / 2));
        // M-RoPE (qwen35moe / multimodal): rope.dimension_sections splits the rope
        // dims into per-axis sections and each section restarts the frequency
        // index. Text prompts put the same position on every axis, so the only
        // effect is this frequency pattern.
        std::vector<int> sec;
        if (const GGUFValue* v = gguf.find_kv(meta_arch_ + ".rope.dimension_sections")) {
            for (const auto& e : v->as_a()) sec.push_back((int)e.as_i());
        }
        int sec_sum = 0;
        for (int x : sec) sec_sum += x;
        const bool mrope_default = false; // A/B: M-RoPE makes Ornith loop, plain rope is correct
        bool mrope = sec_sum == nrot / 2 && (mrope_default || getenv("AULTRAI_ROPE_MROPE"));
        if (getenv("AULTRAI_ROPE_NOMROPE")) mrope = false;
        if (mrope) {
            int j = 0;
            for (int cnt : sec)
                for (int i = 0; i < cnt && j < nrot / 2; i++, j++)
                    inv[(size_t)j] = 1.0f / powf(cfg.rope_theta, (float)(2 * i) / (float)nrot);
            std::string sectxt;
            for (int x : sec) sectxt += std::to_string(x) + " ";
            logi("[model] M-RoPE sections: %s (text mode)", sectxt.c_str());
        } else {
            for (int j = 0; j < nrot / 2; j++)
                inv[(size_t)j] = 1.0f / powf(cfg.rope_theta, (float)(2 * j) / (float)nrot);
        }
        memcpy(wf + invfreq_off_, inv.data(), inv.size() * 4);
        wfcur = (uint64_t)(nrot / 2);
    }

    auto append_q8 = [&](const std::string& name, uint64_t& qoff, uint64_t& soff,
                         uint8_t* fmt = nullptr, bool force_q8 = false,
                         uint32_t rows_mul = 1, bool compact = false) {
        repack_append(name, qoff, soff, fmt, force_q8, rows_mul, compact, qcur, scur);
    };

    // Reorder Q8_0 rows of an already-stored tensor (used for qwen3next's ssm_ba,
    // which the reference stores interleaved per key head).
    auto permute_q8_rows = [&](uint64_t qoff, uint64_t soff, uint32_t cols, uint32_t rows,
                               const std::function<uint32_t(uint32_t)>& map) {
        const uint32_t blocks = cols / 32u;
        std::vector<uint8_t> all((size_t)rows * cols), perm((size_t)rows * cols);
        std::vector<uint16_t> alls((size_t)rows * blocks), perms((size_t)rows * blocks);
        wq_read(all.data(), qoff, all.size());
        // scales live in the separate ws_ buffer (Q8_0 keeps its d values there),
        // not in the quant blob. NOTE: soff == 0 is a valid offset, so never test
        // it for truthiness -- doing that desynchronised the data and the scales.
        memcpy(alls.data(), (const uint8_t*)ws_.ptr + soff, (size_t)rows * blocks * 2);
        for (uint32_t d = 0; d < rows; d++) {
            const uint32_t src = map(d);
            memcpy(perm.data() + (size_t)d * cols, all.data() + (size_t)src * cols, cols);
            memcpy(perms.data() + (size_t)d * blocks, alls.data() + (size_t)src * blocks,
                   (size_t)blocks * 2);
        }
        wq_write(qoff, perm.data(), perm.size());
        memcpy((uint8_t*)ws_.ptr + soff, perms.data(), (size_t)rows * blocks * 2);
    };

    auto copy_float = [&](const std::string& name, uint32_t& off, int count) {
        const GGUFTensor* t = gguf.find(name);
        if (!t) fail("Missing tensor %s", name.c_str());
        if ((int)t->n_elements != count)
            fail("Tensor %s: expected %d floats, got %llu", name.c_str(), count,
                 (unsigned long long)t->n_elements);
        off = (uint32_t)wfcur;
        if (gguf.streaming) {
            std::vector<uint8_t> tmp((size_t)count * 4);
            gguf.read_tensor(*t, 0, tmp.data(), tmp.size());
            memcpy(wf + wfcur, tmp.data(), tmp.size());
        } else {
            memcpy(wf + wfcur, gguf.tensor_data(*t), (size_t)count * 4);
        }
        wfcur += (uint64_t)count;
    };
    auto copy_f16 = [&](const std::string& name, uint32_t& off, int count) {
        const GGUFTensor* t = gguf.find(name);
        if (!t) fail("Missing tensor %s", name.c_str());
        if ((int)t->n_elements != count)
            fail("Tensor %s: expected %d values, got %llu", name.c_str(), count,
                 (unsigned long long)t->n_elements);
        if (t->type != 1 && t->type != 30 && t->type != 0)
            fail("Tensor %s: expected F16/BF16/F32", name.c_str());
        off = (uint32_t)wfcur;
        std::vector<uint8_t> tmp;
        const uint8_t* src;
        if (gguf.streaming) {
            tmp.resize((size_t)t->nbytes);
            gguf.read_tensor(*t, 0, tmp.data(), tmp.size());
            src = tmp.data();
        } else {
            src = gguf.tensor_data(*t);
        }
        if (t->type == 0) {
            memcpy(wf + wfcur, src, (size_t)count * 4);
        } else if (t->type == 1) {
            const uint16_t* h = (const uint16_t*)src;
            for (int i = 0; i < count; i++) wf[wfcur + (uint64_t)i] = half_to_float(h[i]);
        } else { // BF16: the 4B checkpoint is F16, the 35B one BF16
            const uint16_t* h = (const uint16_t*)src;
            for (int i = 0; i < count; i++) {
                const uint32_t bits = (uint32_t)h[i] << 16;
                float f;
                memcpy(&f, &bits, 4);
                wf[wfcur + (uint64_t)i] = f;
            }
        }
        wfcur += (uint64_t)count;
    };

    // gemm_pipe() has no Q6_K entry (fmt 4 falls through to the Q4_K GEMM, which
    // decodes Q6_K blocks as Q4_K). Any Q6_K tensor the prefill graph feeds to a
    // GEMM therefore has to be stored Q8_0. Decode (M=1) would be fine either way;
    // the MoE expert tensors keep their native format because they use the
    // dedicated batched GEMV kernels.
    auto fq8 = [&](const std::string& nm) {
        if (caps_.q6k_gemm) return false;
        const GGUFTensor* tt = gguf.find(nm);
        return tt && tt->type == 14;
    };
    const bool dnq8 = getenv("AULTRAI_DN_Q8") != nullptr;  // sizing pass (weights.cpp) must match
    const GGUFValue* rope_pat = gguf.find_kv(meta_arch_ + ".attention.rope_pattern");
    const GGUFValue* slide_pat = gguf.find_kv(meta_arch_ + ".attention.sliding_window_pattern");
    layers_.resize((size_t)layers_loaded_);
    int ssm_idx = 0, kv_idx = 0, conv_idx = 0;
    int hy3_moe_layers = 0, hy3_exp_b = 0, hy3_rt_f32 = 0;
    int hy3_down_q4k = 0, hy3_down_iq3s = 0;
    bool hy3_dense_lead = false;
    for (int i = 0; i < layers_loaded_; i++) {
        if (layers_loaded_ > 8 && (i % 4) == 0)
            logi("[mem] repack layer %d/%d (%.0f MB so far)", i, layers_loaded_, qcur / 1048576.0);
        Layer& L = layers_[(size_t)i];
        std::string p = "blk." + std::to_string(i) + ".";
        L.is_ssm = kind_[(size_t)i] == LayerKind::SSM;
        L.is_conv = kind_[(size_t)i] == LayerKind::CONV;
        L.is_moe = i < (int)moe_.size() ? moe_[(size_t)i] != 0 : cfg.n_expert != 0;
        // flint/muse: per-layer attention kind (sliding window + RoPE vs. full NoPE)
        L.has_rope = true;
        L.sliding = false;
        if (slide_pat && slide_pat->type == GGUF_ARRAY && (size_t)i < slide_pat->as_a().size())
            L.sliding = slide_pat->as_a()[(size_t)i].as_i() != 0;
        if (rope_pat && rope_pat->type == GGUF_ARRAY && (size_t)i < rope_pat->as_a().size())
            L.has_rope = rope_pat->as_a()[(size_t)i].as_i() != 0;
        else if (caps_.swa_nope && slide_pat)
            L.has_rope = L.sliding;
        L.attn_sinks = UINT32_MAX;
        if (L.is_conv) {
            // LFM2 shortconv layer
            L.cst = (uint32_t)conv_idx * (uint32_t)cfg.n_embd *
                    (uint32_t)std::max(0, cfg.shortconv - 1);
            conv_idx++;
            append_q8(p + "shortconv.in_proj.weight", L.sc_q, L.sc_s, &L.fmt_sc,
                      fq8(p + "shortconv.in_proj.weight"));
            append_q8(p + "shortconv.out_proj.weight", L.so2_q, L.so2_s, &L.fmt_so2,
                      fq8(p + "shortconv.out_proj.weight"));
            copy_float(p + "attn_norm.weight", L.attn_norm, E);
            copy_float(p + "ffn_norm.weight", L.ffn_norm, E);
            copy_float(p + "shortconv.conv.weight", L.sc_w, cfg.shortconv * E);
        } else if (L.is_ssm) {
            L.sst = (uint32_t)ssm_idx * (uint32_t)(cfg.ssm_dt_rank * cfg.ssm_state * cfg.ssm_state);
            L.cst = (uint32_t)ssm_idx * (uint32_t)(ssm_ch * (cfg.ssm_conv - 1));
            ssm_idx++;
            append_q8(p + "attn_qkv.weight", L.qkv_q, L.qkv_s, &L.fmt_qkv, fq8(p + "attn_qkv.weight"));
            append_q8(p + "attn_gate.weight", L.ag_q, L.ag_s, &L.fmt_ag, fq8(p + "attn_gate.weight"));
            if (caps_.ssm_ba) {
                // qwen3next: one combined ssm_ba, interleaved per key head:
                //   beta[h*r + j]  = ba[h*2r + j],  alpha[h*r + j] = ba[h*2r + r + j]
                // (r = dt_rank / group). Permute the stored rows so the first half is
                // alpha and the second half is beta -> the normal two-GEMV path works.
                append_q8(p + "ssm_ba.weight", L.al_q, L.al_s, &L.fmt_al, true);
                const GGUFTensor* tb = gguf.find(p + "ssm_ba.weight");
                const uint32_t bcols = (uint32_t)tb->ne[0], brows = (uint32_t)tb->ne[1];
                const uint32_t dt = (uint32_t)cfg.ssm_dt_rank;
                const uint32_t r = (uint32_t)(cfg.ssm_group ? dt / cfg.ssm_group : 1);
                if (i == 0 && getenv("AULTRAI_DEBUG_SMBA")) {
                    std::vector<uint8_t> rawq((size_t)bcols * 2);
                    std::vector<uint16_t> rawsc(bcols / 32u);
                    wq_read(rawq.data(), L.al_q, rawq.size());
                    memcpy(rawsc.data(), (const uint8_t*)ws_.ptr + L.al_s, rawsc.size() * 2);
                    logi("[smba] fmt_al=%u al_q=%llu al_s=%llu cols=%u rows=%u dt=%u r=%u",
                         (unsigned)L.fmt_al, (unsigned long long)L.al_q,
                         (unsigned long long)L.al_s, bcols, brows, dt, r);
                    for (int rr = 0; rr < 2; rr++)
                        logi("[smba] raw row%d q[0..3] %d %d %d %d d=%.6f (gguf d=%.6f)", rr,
                             (int)(int8_t)rawq[(size_t)rr * bcols],
                             (int)(int8_t)rawq[(size_t)rr * bcols + 1],
                             (int)(int8_t)rawq[(size_t)rr * bcols + 2],
                             (int)(int8_t)rawq[(size_t)rr * bcols + 3],
                             half_to_float(rawsc[(size_t)rr * (bcols / 32u)]),
                             half_to_float(*(const uint16_t*)(gguf.tensor_data(*tb) +
                                                             (size_t)rr * (bcols / 32u) * 34u)));
                    logi("[smba] scur=%llu ws[0..7]=%02x %02x %02x %02x %02x %02x %02x %02x",
                         (unsigned long long)scur, ((const uint8_t*)ws)[0], ((const uint8_t*)ws)[1],
                         ((const uint8_t*)ws)[2], ((const uint8_t*)ws)[3], ((const uint8_t*)ws)[4],
                         ((const uint8_t*)ws)[5], ((const uint8_t*)ws)[6], ((const uint8_t*)ws)[7]);
                }
                                if (!wq_cache_valid_ && r >= 1 && brows >= dt) {
                    permute_q8_rows(L.al_q, L.al_s, bcols, brows, [&](uint32_t d) -> uint32_t {
                        if (d < dt) { // alpha[v]
                            return (d / r) * 2u * r + r + (d % r);
                        }
                        const uint32_t v = d - dt; // beta[v]
                        return (v / r) * 2u * r + (v % r);
                    });
                } else if (!wq_cache_valid_) {
                    logi("[model] ssm_ba: unexpected shape (%u x %u), no permutation", bcols, brows);
                }
                if (i == 0 && getenv("AULTRAI_DEBUG_SMBA")) {
                    std::vector<uint8_t> pq((size_t)bcols * brows);
                    std::vector<uint16_t> psc((size_t)brows * (bcols / 32u));
                    wq_read(pq.data(), L.al_q, pq.size());
                    memcpy(psc.data(), (const uint8_t*)ws_.ptr + L.al_s, psc.size() * 2);
                    for (int rr = 0; rr < 4; rr++)
                        logi("[smba] perm row%d q[0..3] %d %d %d %d d=%.6f", rr,
                             (int)(int8_t)pq[(size_t)rr * bcols],
                             (int)(int8_t)pq[(size_t)rr * bcols + 1],
                             (int)(int8_t)pq[(size_t)rr * bcols + 2],
                             (int)(int8_t)pq[(size_t)rr * bcols + 3],
                             half_to_float(psc[(size_t)rr * (bcols / 32u)]));
                }
                                L.fmt_al = 0;
                L.fmt_be = 0;
                L.be_q = L.al_q + (uint64_t)dt * bcols;
                L.be_s = L.al_s + (uint64_t)dt * (bcols / 32u) * 2u;
            } else {
                append_q8(p + "ssm_alpha.weight", L.al_q, L.al_s, &L.fmt_al, true);
                append_q8(p + "ssm_beta.weight", L.be_q, L.be_s, &L.fmt_be, true);
            }
            append_q8(p + "ssm_out.weight", L.so_q, L.so_s, &L.fmt_so, fq8(p + "ssm_out.weight"));
            if (caps_.qwen4) {
                copy_float(p + "hc_attn_norm.weight", L.hca_norm, E * cfg.hc_count);
                copy_float(p + "hc_ffn_norm.weight", L.hcf_norm, E * cfg.hc_count);
            } else {
                copy_float(p + "attn_norm.weight", L.attn_norm, E);
                copy_float(p + "post_attention_norm.weight", L.ffn_norm, E);
            }
            copy_float(p + "ssm_norm.weight", L.ssm_norm, cfg.ssm_state);
            copy_float(p + "ssm_a", L.ssm_a, cfg.ssm_dt_rank);
            if (gguf.find(p + "ssm_dt.bias"))
                copy_float(p + "ssm_dt.bias", L.ssm_dt, cfg.ssm_dt_rank);
            else
                copy_float(p + "ssm_dt", L.ssm_dt, cfg.ssm_dt_rank);
            copy_float(p + "ssm_conv1d.weight", L.ssm_conv, cfg.ssm_conv * ssm_ch);
        } else {
            L.kv_slot = kv_idx++;
            if (q35 || cfg.n_expert || caps_.sep_qkv) {
                // qwen35 and qwen3moe run one GEMV per projection, so each keeps
                // its own native format (qwen3 dense fuses them into one blob).
                // attn_v is kept Q8_0 for MoE because the prefill graph needs a GEMM
                // and there is no native Q6_K GEMM yet.
                append_q8(p + "attn_q.weight", L.qkv_q, L.qkv_s, &L.fmt_qkv, fq8(p + "attn_q.weight"));
                append_q8(p + "attn_k.weight", L.k_q, L.k_s, &L.fmt_k, fq8(p + "attn_k.weight"));
                append_q8(p + "attn_v.weight", L.v_q, L.v_s, &L.fmt_v,
                          (!caps_.sep_qkv && cfg.n_expert) || fq8(p + "attn_v.weight"));
            } else {
                // q/k/v share one fused GEMM, so they must share one storage format
                bool qkv_all_q4k = native_q4k_;
                for (const char* n : {"attn_q.weight", "attn_k.weight", "attn_v.weight"}) {
                    const GGUFTensor* tt = gguf.find(p + n);
                    if (!tt || tt->type != 12) qkv_all_q4k = false;
                }
                append_q8(p + "attn_q.weight", L.qkv_q, L.qkv_s, &L.fmt_qkv, !qkv_all_q4k);
                {
                    // Record the fused k/v slice offsets too: the graph reads
                    // the blob contiguously, but selftest/debug/bench index
                    // attn_k/attn_v through L.k_q/L.v_q (kept 0 before).
                    const bool force = !qkv_all_q4k;
                    append_q8(p + "attn_k.weight", L.k_q, L.k_s, nullptr, force);
                    append_q8(p + "attn_v.weight", L.v_q, L.v_s, nullptr, force);
                    L.fmt_k = L.fmt_qkv;
                    L.fmt_v = L.fmt_qkv;
                }
            }
            {
                const GGUFTensor* wo = gguf.find(p + "attn_output.weight");
                append_q8(p + "attn_output.weight", L.wo_q, L.wo_s, &L.fmt_wo,
                          !caps_.q6k_gemm && wo && wo->type == 14);
            }
            // MiniCPM5: separate attention gate projected from the same normed
            // input as q/k/v, applied to the attention output before wo.
            if (caps_.gated_attn)
                append_q8(p + "attn_gate.weight", L.ag_q, L.ag_s, &L.fmt_ag,
                          fq8(p + "attn_gate.weight"));
            if (caps_.qwen4) {
                copy_float(p + "hc_attn_norm.weight", L.hca_norm, E * cfg.hc_count);
                copy_float(p + "hc_ffn_norm.weight", L.hcf_norm, E * cfg.hc_count);
            } else if (caps_.sandwich_norm) {
                // Order must match the wf_ sizing in weights.cpp: attn, ffn,
                // post-attention, post-FFN.
                copy_float(p + "attn_norm.weight", L.attn_norm, E);
                copy_float(p + "ffn_norm.weight", L.ffn_norm, E);
                copy_float(p + "post_attention_norm.weight", L.post_attn_norm, E);
                copy_float(p + "post_ffw_norm.weight", L.post_ffn_norm, E);
            } else {
                copy_float(p + "attn_norm.weight", L.attn_norm, E);
                // qwen3 names the pre-FFN norm `ffn_norm`, qwen35 names it `post_attention_norm`
                if (gguf.find(p + "ffn_norm.weight"))
                    copy_float(p + "ffn_norm.weight", L.ffn_norm, E);
                else
                    copy_float(p + "post_attention_norm.weight", L.ffn_norm, E);
            }
            if (!caps_.no_qk_norm) {
                copy_float(p + "attn_q_norm.weight", L.q_norm, HD);
                copy_float(p + "attn_k_norm.weight", L.k_norm, HD);
            }
            if (caps_.qkv_bias) {
                // Fused [q|k|v bias] in QKV row order; bias_add adds it to the
                // projection output. copy_f16 also accepts F32/F16 sources.
                uint32_t boff = 0;
                copy_f16(p + "attn_q.bias", boff, cfg.n_heads * HD);
                L.qkv_bias = boff;
                copy_f16(p + "attn_k.bias", boff, cfg.n_kv_heads * HD);
                copy_f16(p + "attn_v.bias", boff, cfg.n_kv_heads * HD);
            }
            if (gguf.find(p + "attn_sinks.weight"))
                copy_float(p + "attn_sinks.weight", L.attn_sinks, cfg.n_heads);
        }
        if (caps_.qwen4) {
            append_q8(p + "hc_attn_up.weight", L.hca_up_q, L.hca_up_s, &L.fmt_hca_up);
            append_q8(p + "hc_attn_down_inject.weight", L.hca_dn_q, L.hca_dn_s, &L.fmt_hca_dn);
            append_q8(p + "hc_ffn_up.weight", L.hcf_up_q, L.hcf_up_s, &L.fmt_hcf_up);
            append_q8(p + "hc_ffn_down_inject.weight", L.hcf_dn_q, L.hcf_dn_s, &L.fmt_hcf_dn);
            if (i == cfg.ple_layer) {
                append_q8(p + "ple_key.weight", L.ple_key_q, L.ple_key_s, &L.fmt_ple_key);
                append_q8(p + "ple_value.weight", L.ple_value_q, L.ple_value_s, &L.fmt_ple_value);
                copy_float(p + "ple_norm_key.weight", L.ple_norm_key, E * cfg.hc_count);
                copy_float(p + "ple_norm_query.weight", L.ple_norm_query, E * cfg.hc_count);
                copy_float(p + "ple_norm_conv.weight", L.ple_norm_conv, E * cfg.hc_count);
                copy_f16(p + "ple_conv1d.weight", L.ple_conv_w,
                         cfg.ple_conv * cfg.hc_count * E);
            }
        }
        if (L.is_moe) {
            hy3_moe_layers++;
            if (caps_.f32_router) {
                // F32 router (`minicpm5_moe` / `hy_v3`): selection must not
                // see Q8 rounding. copy_float only accepts F32 in the file.
                const GGUFTensor* rt = gguf.find(p + "ffn_gate_inp.weight");
                if (!rt || rt->type != 0)
                    fail("%s: f32_router needs an F32 ffn_gate_inp.weight", p.c_str());
                copy_float(p + "ffn_gate_inp.weight", L.rt_f32, cfg.n_expert * E);
                if (caps_.hy3) hy3_rt_f32++;
            } else {
                append_q8(p + "ffn_gate_inp.weight", L.rt_q, L.rt_s, &L.fmt_rt, true);
            }
            append_q8(p + "ffn_gate_exps.weight", L.ge_q, L.ge_s, &L.fmt_ge, false,
                      (uint32_t)cfg.n_expert, true);
            append_q8(p + "ffn_up_exps.weight", L.ue_q, L.ue_s, &L.fmt_ue, false,
                      (uint32_t)cfg.n_expert, true);
            append_q8(p + "ffn_down_exps.weight", L.de_q, L.de_s, &L.fmt_de, dnq8,
                      (uint32_t)cfg.n_expert, true);
            const char* exp_b = caps_.hy3 ? "exp_probs_b" : "exp_probs_b.bias";
            if (caps_.hy3 && !gguf.find(p + exp_b))
                fail("%s: hy_v3 MoE layer is missing %s", p.c_str(), exp_b);
            if (gguf.find(p + exp_b)) {
                copy_float(p + exp_b, L.exp_b, cfg.n_expert);
                if (caps_.hy3) hy3_exp_b++;
            }
            if (caps_.hy3) {
                const GGUFTensor* tg = gguf.find(p + "ffn_gate_exps.weight");
                const GGUFTensor* tu = gguf.find(p + "ffn_up_exps.weight");
                const GGUFTensor* td = gguf.find(p + "ffn_down_exps.weight");
                if (!tg || tg->type != 22 || !tu || tu->type != 22)
                    fail("%s: hy_v3 expects IQ2_S gate/up experts", p.c_str());
                if (!td || (td->type != 12 && td->type != 21))
                    fail("%s: hy_v3 expects Q4_K or IQ3_S down experts (got %d)",
                         p.c_str(), td ? (int)td->type : -1);
                if (td->type == 12) hy3_down_q4k++;
                else hy3_down_iq3s++;
            }
            if (cfg.n_expert_shared) {
                if (!caps_.shexp_add)
                    append_q8(p + "ffn_gate_inp_shexp.weight", L.shg_q, L.shg_s, &L.fmt_shg, true);
                append_q8(p + "ffn_gate_shexp.weight", L.she_q, L.she_s, &L.fmt_she, fq8(p + "ffn_gate_shexp.weight"));
                append_q8(p + "ffn_up_shexp.weight", L.shu_q, L.shu_s, &L.fmt_shu, fq8(p + "ffn_up_shexp.weight"));
                append_q8(p + "ffn_down_shexp.weight", L.shd_q, L.shd_s, &L.fmt_shd, fq8(p + "ffn_down_shexp.weight"));
            }
            // per-expert stride in uvec4 units
            auto stride_of = [&](const char* nm, uint32_t cols, uint32_t rows_per_exp) -> uint32_t {
                const GGUFTensor* tt = gguf.find(p + nm);
                const bool compact = (tt->type == 18 || tt->type == 21);
                const bool nat = native_q4k_ && native_row_bytes(tt->type) && (cols % 256) == 0;
                const uint64_t rowb = compact ? 96u : (uint64_t)native_row_bytes(tt->type);
                const uint64_t bytes =
                    nat ? (uint64_t)(cols / 256) * rowb * rows_per_exp : (uint64_t)cols * rows_per_exp;
                return (uint32_t)(bytes / 16u);
            };
            L.ge_stride = stride_of("ffn_gate_exps.weight", (uint32_t)E, (uint32_t)cfg.n_ff_exp);
            L.ue_stride = stride_of("ffn_up_exps.weight", (uint32_t)E, (uint32_t)cfg.n_ff_exp);
            L.de_stride = dnq8 ? (uint32_t)((uint64_t)cfg.n_ff_exp * E / 16u)
                      : stride_of("ffn_down_exps.weight", (uint32_t)cfg.n_ff_exp, (uint32_t)E);
        } else {
            append_q8(p + "ffn_gate.weight", L.gu_q, L.gu_s, &L.fmt_gu);
            append_q8(p + "ffn_up.weight", L.gu2_q, L.gu2_s, &L.fmt_gu2);
            append_q8(p + "ffn_down.weight", L.wd_q, L.wd_s, &L.fmt_wd);
            if (caps_.hy3 && i == 0) hy3_dense_lead = true;
        }
    }
    if (caps_.hy3) {
        if (!hy3_dense_lead) fail("hy_v3: block 0 did not store the dense FFN");
        if (hy3_rt_f32 != hy3_moe_layers)
            fail("hy_v3: F32 router copied on %d/%d MoE layers", hy3_rt_f32, hy3_moe_layers);
        if (hy3_exp_b != hy3_moe_layers)
            fail("hy_v3: exp_probs_b copied on %d/%d MoE layers", hy3_exp_b, hy3_moe_layers);
        logi("[model] hy_v3: dense FFN blk0 | %d MoE layers: exp_probs_b %d, F32 router %d, "
             "down Q4_K %d / IQ3_S %d",
             hy3_moe_layers, hy3_exp_b, hy3_rt_f32, hy3_down_q4k, hy3_down_iq3s);
    }
    // Embedding and lm_head are always read through the Q8_0 GEMV / CPU lookup
    // (see embed_row and the head gemv), so they must stay Q8_0 even with
    // --native-q4k. Qwen3-8B's token_embd is Q4_K; without this it was stored
    // 4-bit while alloc_buffers reserved Q8_0 space and embed_row read it as
    // int8 -> garbage embeddings (the 8B native-Q4_K divergence).
    if (has_mtp_) {
        std::string p = "blk." + std::to_string(cfg.n_layers) + ".";
        Layer& L = mtp_;
        L.is_ssm = false;
        L.is_conv = false;
        L.is_moe = cfg.n_expert != 0;
        L.kv_slot = kv_idx++;
        if (caps_.qwen4) {
            // qwen4exp MTP: full HC decoder layer + nextn HC head.
            append_q8(p + "attn_q.weight", L.qkv_q, L.qkv_s, &L.fmt_qkv, fq8(p + "attn_q.weight"));
            append_q8(p + "attn_k.weight", L.k_q, L.k_s, &L.fmt_k, fq8(p + "attn_k.weight"));
            append_q8(p + "attn_v.weight", L.v_q, L.v_s, &L.fmt_v, true);
            append_q8(p + "attn_output.weight", L.wo_q, L.wo_s, &L.fmt_wo,
                      fq8(p + "attn_output.weight"));
            copy_float(p + "attn_q_norm.weight", L.q_norm, HD);
            copy_float(p + "attn_k_norm.weight", L.k_norm, HD);
            copy_float(p + "hc_attn_norm.weight", L.hca_norm, E * cfg.hc_count);
            copy_float(p + "hc_ffn_norm.weight", L.hcf_norm, E * cfg.hc_count);
            append_q8(p + "hc_attn_up.weight", L.hca_up_q, L.hca_up_s, &L.fmt_hca_up);
            append_q8(p + "hc_attn_down_inject.weight", L.hca_dn_q, L.hca_dn_s, &L.fmt_hca_dn);
            append_q8(p + "hc_ffn_up.weight", L.hcf_up_q, L.hcf_up_s, &L.fmt_hcf_up);
            append_q8(p + "hc_ffn_down_inject.weight", L.hcf_dn_q, L.hcf_dn_s, &L.fmt_hcf_dn);
            if (cfg.n_expert) {
                append_q8(p + "ffn_gate_inp.weight", L.rt_q, L.rt_s, &L.fmt_rt, true);
                append_q8(p + "ffn_gate_exps.weight", L.ge_q, L.ge_s, &L.fmt_ge, false,
                          (uint32_t)cfg.n_expert, true);
                append_q8(p + "ffn_up_exps.weight", L.ue_q, L.ue_s, &L.fmt_ue, false,
                          (uint32_t)cfg.n_expert, true);
                append_q8(p + "ffn_down_exps.weight", L.de_q, L.de_s, &L.fmt_de, dnq8,
                          (uint32_t)cfg.n_expert, true);
                if (cfg.n_expert_shared) {
                    append_q8(p + "ffn_gate_inp_shexp.weight", L.shg_q, L.shg_s, &L.fmt_shg, true);
                    append_q8(p + "ffn_gate_shexp.weight", L.she_q, L.she_s, &L.fmt_she,
                              fq8(p + "ffn_gate_shexp.weight"));
                    append_q8(p + "ffn_up_shexp.weight", L.shu_q, L.shu_s, &L.fmt_shu,
                              fq8(p + "ffn_up_shexp.weight"));
                    append_q8(p + "ffn_down_shexp.weight", L.shd_q, L.shd_s, &L.fmt_shd,
                              fq8(p + "ffn_down_shexp.weight"));
                }
                auto mstride_of = [&](const char* nm, uint32_t cols, uint32_t rows_per_exp) -> uint32_t {
                    const GGUFTensor* tt = gguf.find(p + nm);
                    const bool compact = (tt->type == 18 || tt->type == 21);
                    const bool nat = native_q4k_ && native_row_bytes(tt->type) && (cols % 256) == 0;
                    const uint64_t rowb = compact ? 96u : (uint64_t)native_row_bytes(tt->type);
                    const uint64_t bytes =
                        nat ? (uint64_t)(cols / 256) * rowb * rows_per_exp : (uint64_t)cols * rows_per_exp;
                    return (uint32_t)(bytes / 16u);
                };
                L.ge_stride = mstride_of("ffn_gate_exps.weight", (uint32_t)E, (uint32_t)cfg.n_ff_exp);
                L.ue_stride = mstride_of("ffn_up_exps.weight", (uint32_t)E, (uint32_t)cfg.n_ff_exp);
                L.de_stride = dnq8 ? (uint32_t)((uint64_t)cfg.n_ff_exp * E / 16u)
                          : mstride_of("ffn_down_exps.weight", (uint32_t)cfg.n_ff_exp, (uint32_t)E);
            } else {
                append_q8(p + "ffn_gate.weight", L.gu_q, L.gu_s, &L.fmt_gu, true);
                append_q8(p + "ffn_up.weight", L.gu2_q, L.gu2_s, &L.fmt_gu2, true);
                append_q8(p + "ffn_down.weight", L.wd_q, L.wd_s, &L.fmt_wd, true);
            }
            append_q8(p + "nextn.eh_proj.weight", L.eh_q, L.eh_s, &L.fmt_eh,
                      fq8(p + "nextn.eh_proj.weight"));
            copy_float(p + "nextn.enorm.weight", L.mtp_enorm, E);
            copy_float(p + "nextn.hnorm.weight", L.mtp_hnorm, E * cfg.hc_count);
            copy_float(p + "nextn.hc_head_norm.weight", L.mtp_head_norm, E * cfg.hc_count);
            append_q8(p + "nextn.hc_head_down.weight", L.mh_dn_q, L.mh_dn_s, &L.fmt_mh_dn, false);
            append_q8(p + "nextn.hc_head_up.weight", L.mh_up_q, L.mh_up_s, &L.fmt_mh_up, false);
        } else {
        // The nextn block is a full decoder layer of the same kind the trunk uses: in a
        // MoE model it carries the router + every expert + the shared expert, and only
        // the (dense) attention projections are plain weights.
        append_q8(p + "attn_q.weight", L.qkv_q, L.qkv_s, &L.fmt_qkv, true);
        append_q8(p + "attn_k.weight", L.k_q, L.k_s, &L.fmt_k, true);
        append_q8(p + "attn_v.weight", L.v_q, L.v_s, &L.fmt_v, true);
        append_q8(p + "attn_output.weight", L.wo_q, L.wo_s, &L.fmt_wo, true);
        if (cfg.n_expert) {
            append_q8(p + "ffn_gate_inp.weight", L.rt_q, L.rt_s, &L.fmt_rt, true);
            append_q8(p + "ffn_gate_exps.weight", L.ge_q, L.ge_s, &L.fmt_ge, false,
                      (uint32_t)cfg.n_expert, true);
            append_q8(p + "ffn_up_exps.weight", L.ue_q, L.ue_s, &L.fmt_ue, false,
                      (uint32_t)cfg.n_expert, true);
            append_q8(p + "ffn_down_exps.weight", L.de_q, L.de_s, &L.fmt_de, dnq8,
                      (uint32_t)cfg.n_expert, true);
            if (cfg.n_expert_shared) {
                if (!caps_.shexp_add)
                    append_q8(p + "ffn_gate_inp_shexp.weight", L.shg_q, L.shg_s, &L.fmt_shg, true);
                append_q8(p + "ffn_gate_shexp.weight", L.she_q, L.she_s, &L.fmt_she,
                          fq8(p + "ffn_gate_shexp.weight"));
                append_q8(p + "ffn_up_shexp.weight", L.shu_q, L.shu_s, &L.fmt_shu,
                          fq8(p + "ffn_up_shexp.weight"));
                append_q8(p + "ffn_down_shexp.weight", L.shd_q, L.shd_s, &L.fmt_shd,
                          fq8(p + "ffn_down_shexp.weight"));
            }
            auto mstride_of = [&](const char* nm, uint32_t cols, uint32_t rows_per_exp) -> uint32_t {
                const GGUFTensor* tt = gguf.find(p + nm);
                const bool compact = (tt->type == 18 || tt->type == 21);
                const bool nat = native_q4k_ && native_row_bytes(tt->type) && (cols % 256) == 0;
                const uint64_t rowb = compact ? 96u : (uint64_t)native_row_bytes(tt->type);
                const uint64_t bytes =
                    nat ? (uint64_t)(cols / 256) * rowb * rows_per_exp : (uint64_t)cols * rows_per_exp;
                return (uint32_t)(bytes / 16u);
            };
            L.ge_stride = mstride_of("ffn_gate_exps.weight", (uint32_t)E, (uint32_t)cfg.n_ff_exp);
            L.ue_stride = mstride_of("ffn_up_exps.weight", (uint32_t)E, (uint32_t)cfg.n_ff_exp);
            L.de_stride = dnq8 ? (uint32_t)((uint64_t)cfg.n_ff_exp * E / 16u)
                      : mstride_of("ffn_down_exps.weight", (uint32_t)cfg.n_ff_exp, (uint32_t)E);
        } else {
            append_q8(p + "ffn_gate.weight", L.gu_q, L.gu_s, &L.fmt_gu, true);
            append_q8(p + "ffn_up.weight", L.gu2_q, L.gu2_s, &L.fmt_gu2, true);
            append_q8(p + "ffn_down.weight", L.wd_q, L.wd_s, &L.fmt_wd, true);
        }
        append_q8(p + "nextn.eh_proj.weight", L.eh_q, L.eh_s, &L.fmt_eh, true);
        copy_float(p + "attn_norm.weight", L.attn_norm, E);
        copy_float(p + "post_attention_norm.weight", L.ffn_norm, E);
        copy_float(p + "attn_q_norm.weight", L.q_norm, HD);
        copy_float(p + "attn_k_norm.weight", L.k_norm, HD);
        copy_float(p + "nextn.enorm.weight", L.mtp_enorm, E);
        copy_float(p + "nextn.hnorm.weight", L.mtp_hnorm, E);
        copy_float(p + "nextn.shared_head_norm.weight", L.mtp_head_norm, E);
        }
        logi("[mem] MTP block: blk.%d loaded (%s FFN, eh_proj %s, kv slot %d)", cfg.n_layers,
             cfg.n_expert ? "MoE" : "dense", L.fmt_eh ? "native" : "Q8_0", L.kv_slot);
    }
    {
        const GGUFTensor* t = gguf.find("token_embd.weight");
        const bool emb_raw = gguf.find("output.weight") && t && gguf_type_block_elems(t->type) &&
                             gguf_type_block_bytes(t->type) &&
                             (t->ne[0] % gguf_type_block_elems(t->type)) == 0;
        if (emb_raw) {
            const uint64_t rb = (t->ne[0] / gguf_type_block_elems(t->type)) * gguf_type_block_bytes(t->type);
            // One row per token is all the CPU lookup needs: keep the table in
            // the GGUF mmap (system memory) instead of copying ~1 GB into VRAM.
            emb_q_ = 0;
            emb_s_ = 0;
            emb_fmt_ = 2;
            emb_type_ = (uint8_t)t->type;
            emb_rowbytes_ = (uint32_t)rb;
            emb_file_off_ = t->offset; // GGUF tensor offsets are absolute file offsets
            emb_host_ = nullptr; // mapped after the repack releases the GGUF
            logi("[mem] token_embd: host mmap %s (%.0f MB, CPU row dequant)",
                 gguf_type_name(t->type), (double)t->ne[1] * rb / 1048576.0);
        } else {
            append_q8("token_embd.weight", emb_q_, emb_s_, &emb_fmt_, true);
        }
    }
    if (const GGUFTensor* t = gguf.find("output.weight")) { // untied lm_head
        append_q8("output.weight", head_q_, head_s_, &head_fmt_, getenv("AULTRAI_HEAD_Q8") != nullptr);
        if (head_fmt_)
            logi("[mem] untied lm_head: native %s (%.0f MB)", gguf_type_name(t->type),
                 (double)t->ne[1] * (t->ne[0] / 256) * 144 / 1048576.0);
        else
            logi("[mem] untied lm_head: Q8_0 expanded from %s", gguf_type_name(t->type));
    } else {
        head_q_ = emb_q_;
        head_s_ = emb_s_;
    }
    {
        // qwen4exp has no output_norm: the final hyper-connection mixer carries it.
        if (caps_.qwen4) {
            copy_float("output_hc_norm.weight", ohc_norm_, E * cfg.hc_count);
            append_q8("output_hc_up.weight", ohc_up_q_, ohc_up_s_, &fmt_ohc_up_);
            append_q8("output_hc_down.weight", ohc_dn_q_, ohc_dn_s_, &fmt_ohc_dn_);
        } else {
            // LFM2 calls the final norm `token_embd_norm`; every other arch uses
            // `output_norm`.
            const GGUFTensor* t = gguf.find("output_norm.weight");
            if (!t) t = gguf.find("token_embd_norm.weight");
            if (!t) fail("Missing tensor output_norm.weight");
            memcpy(wf + out_norm_, gguf.tensor_data(*t), (size_t)E * 4);
            wfcur += (uint64_t)E;
        }
    }
    (void)E;
    wq_flush();
    vk.flush(ws_);
    vk.flush(wf_);
    if (wsc_bytes_) vk.flush(wsc_); // compact expert side data (scale codes / qh / d)
    if (wsc_bytes_)
        logi("[mem] compact side: wrote %.1f MB of %.1f MB allocated (q blob %.1f MB)",
             wsc_cur_ / 1048576.0, wsc_bytes_ / 1048576.0, qcur / 1048576.0);
    logi("[mem] repacked %llu MB quants + %llu MB scales -> SoA layout",
         (unsigned long long)(qcur / 1048576), (unsigned long long)(scur / 1048576));
}

} // namespace aul
