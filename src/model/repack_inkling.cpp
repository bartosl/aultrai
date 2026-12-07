// Inkling-2 weight loader: manifest, fused gate+up split, F32/BF16 tables.
// Every name here is also produced by inkling_expected_tensors(); the audit at
// the end fails on a missing or unclaimed GGUF tensor (704/704 for the model).
#include "model.h"
#include "model/internal.h"
#include "model/inkling_layout.h"
#include <cstring>
#include <set>
#include <string>
#include <vector>

namespace aul {
namespace {

// F32/F16/BF16 tensor -> float table (design §6.5 copy_float_any).
void copy_float_any(const GGUFTensor& t, const uint8_t* src, float* dst) {
    if (t.type == 0) { // F32
        memcpy(dst, src, (size_t)t.n_elements * 4);
        return;
    }
    if (t.type == 1) { // F16
        const uint16_t* h = (const uint16_t*)src;
        for (uint64_t i = 0; i < t.n_elements; i++) dst[i] = half_to_float(h[i]);
        return;
    }
    if (t.type == 30) { // BF16
        const uint16_t* h = (const uint16_t*)src;
        for (uint64_t i = 0; i < t.n_elements; i++) {
            const uint32_t bits = (uint32_t)h[i] << 16;
            memcpy(dst + i, &bits, 4);
        }
        return;
    }
    fail("Tensor %s: cannot convert type %s to F32", t.name.c_str(), gguf_type_name(t.type));
}

} // namespace

void Engine::repack_inkling() {
    const int E = cfg.n_embd;
    const int n = layers_loaded_;
    float* wf = (float*)wf_.ptr;
    uint64_t qcur = 0, scur = 0, wfcur = 0;

    auto fq8 = [&](const std::string& nm) {
        if (caps_.q6k_gemm) return false;
        const GGUFTensor* tt = gguf.find(nm);
        return tt && tt->type == 14;
    };
    const bool dnq8 = getenv("AULTRAI_DN_Q8") != nullptr;
    const bool force_exps = getenv("AULTRAI_INK_FORCE_Q8_EXPS") != nullptr;

    std::vector<std::string> used;
    used.reserve(704);
    auto append = [&](const std::string& name, uint64_t& q, uint64_t& s, uint8_t* fmt,
                      bool force, uint32_t rows_mul = 1, bool compact = false) {
        used.push_back(name);
        repack_append(name, q, s, fmt, force, rows_mul, compact, qcur, scur);
    };
    auto copy_f32 = [&](const std::string& name, uint32_t& off) {
        used.push_back(name);
        const GGUFTensor* t = gguf.find(name);
        if (!t) fail("Missing tensor %s", name.c_str());
        off = (uint32_t)wfcur;
        copy_float_any(*t, gguf.tensor_data(*t), wf + wfcur);
        wfcur += t->n_elements;
    };
    // [n_rel][extent] source -> [n_rel][extent+1] table with a zero tail row.
    auto copy_rel_bias = [&](const std::string& name, uint32_t& off) {
        used.push_back(name);
        const GGUFTensor* t = gguf.find(name);
        if (!t) fail("Missing tensor %s", name.c_str());
        const uint64_t src_elems = (uint64_t)cfg.ink.n_rel * (uint64_t)cfg.ink.n_rel_extent;
        if (t->n_elements != src_elems)
            fail("Tensor %s: expected %llu values (n_rel x extent), got %llu", name.c_str(),
                 (unsigned long long)src_elems, (unsigned long long)t->n_elements);
        off = (uint32_t)wfcur;
        copy_float_any(*t, gguf.tensor_data(*t), wf + wfcur);
        memset(wf + wfcur + src_elems, 0, (size_t)cfg.ink.n_rel * 4);
        wfcur += src_elems + (uint64_t)cfg.ink.n_rel;
    };
    // ffn_gate_up_exps [cols, 2*gate_ff, experts] -> two per-expert regions:
    // gate rows 0..half-1 and up rows half..2*half-1, byte-preserving.
    auto split_gate_up = [&](const std::string& name, Layer& L) {
        used.push_back(name);
        const GGUFTensor* t = gguf.find(name);
        if (!t) fail("Missing tensor %s", name.c_str());
        if (t->ne.size() != 3 || (t->ne[1] % 2) || t->ne[2] != (uint64_t)cfg.n_expert)
            fail("Tensor %s: expected [cols, 2*gate_ff, %d experts]", name.c_str(),
                 cfg.n_expert);
        const uint32_t cols = (uint32_t)t->ne[0], full = (uint32_t)t->ne[1];
        const uint32_t half = full / 2, experts = (uint32_t)t->ne[2];
        const size_t be = gguf_type_block_elems(t->type), bb = gguf_type_block_bytes(t->type);
        if (!be || !bb || (cols % be)) fail("Tensor %s: bad block type %s", name.c_str(),
                                           gguf_type_name(t->type));
        const uint64_t row_bytes = (uint64_t)(cols / be) * bb;
        const uint8_t* base = gguf.tensor_data(*t);
        const bool compact = (t->type == 18 || t->type == 21);
        uint64_t q_gate = qcur;
        uint64_t s_gate = compact ? wsc_cur_ : scur;
        uint64_t gate_qbytes = 0, gate_sbytes = 0, up_qbytes = 0, up_sbytes = 0;
        // first expert half sets the region size for all experts
        repack_blob_at(name, base, half, cols, t->type, q_gate, s_gate, &L.fmt_ge, force_exps,
                       true, compact, gate_qbytes, gate_sbytes);
        const uint64_t q_up = q_gate + (uint64_t)experts * gate_qbytes;
        const uint64_t s_up = s_gate + (uint64_t)experts * gate_sbytes;
        repack_blob_at(name, base + (uint64_t)half * row_bytes, half, cols, t->type, q_up, s_up,
                       &L.fmt_ue, force_exps, true, compact, up_qbytes, up_sbytes);
        for (uint32_t e = 1; e < experts; e++) {
            const uint8_t* src = base + (uint64_t)e * full * row_bytes;
            uint64_t tq = 0, ts = 0;
            repack_blob_at(name, src, half, cols, t->type, q_gate + (uint64_t)e * gate_qbytes,
                           s_gate + (uint64_t)e * gate_sbytes, nullptr, force_exps, true, compact,
                           tq, ts);
            if (tq != gate_qbytes || ts != gate_sbytes)
                fail("Tensor %s: expert %u gate blob size drift", name.c_str(), e);
            repack_blob_at(name, src + (uint64_t)half * row_bytes, half, cols, t->type,
                           q_up + (uint64_t)e * up_qbytes, s_up + (uint64_t)e * up_sbytes,
                           nullptr, force_exps, true, compact, tq, ts);
            if (tq != up_qbytes || ts != up_sbytes)
                fail("Tensor %s: expert %u up blob size drift", name.c_str(), e);
        }
        qcur = q_up + (uint64_t)experts * up_qbytes;
        if (compact)
            wsc_cur_ = s_up + (uint64_t)experts * up_sbytes;
        else
            scur = s_up + (uint64_t)experts * up_sbytes;
        L.ge_q = q_gate;
        L.ge_s = s_gate;
        L.ue_q = q_up;
        L.ue_s = s_up;
        L.ge_stride = (uint32_t)(gate_qbytes / 16u);
        L.ue_stride = (uint32_t)(up_qbytes / 16u);
    };

    layers_.clear();
    layers_.resize((size_t)n);
    int kv_idx = 0;
    for (int i = 0; i < n; i++) {
        if (n > 8 && (i % 4) == 0)
            logi("[mem] inkling repack %d/%d (%.0f MB)", i, n, qcur / 1048576.0);
        Layer& L = layers_[(size_t)i];
        const std::string p = "blk." + std::to_string(i) + ".";
        const InklingLayerWf w = inkling_layer_wf(gguf, cfg, i);
        const uint64_t wf_start = wfcur;
        L.is_ssm = false;
        L.is_conv = false;
        L.is_moe = true;
        L.kv_slot = kv_idx++;
        L.has_rope = false; // Inkling has no RoPE at all
        L.sliding = !inkling_layer_full(gguf, arch_, i);
        L.attn_sinks = UINT32_MAX;
        L.n_queries = 1;

        append(p + "attn_q.weight", L.qkv_q, L.qkv_s, &L.fmt_qkv, fq8(p + "attn_q.weight"));
        append(p + "attn_k.weight", L.k_q, L.k_s, &L.fmt_k, fq8(p + "attn_k.weight"));
        append(p + "attn_v.weight", L.v_q, L.v_s, &L.fmt_v, true);
        append(p + "attn_gate.weight", L.ag_q, L.ag_s, &L.fmt_ag, fq8(p + "attn_gate.weight"));
        append(p + "attn_output.weight", L.wo_q, L.wo_s, &L.fmt_wo, fq8(p + "attn_output.weight"));
        split_gate_up(p + "ffn_gate_up_exps.weight", L);
        append(p + "ffn_down_exps.weight", L.de_q, L.de_s, &L.fmt_de, dnq8,
               (uint32_t)cfg.n_expert, true);
        {
            const GGUFTensor* t = gguf.find(p + "ffn_down_exps.weight");
            if (!t) fail("Missing tensor %sffn_down_exps.weight", p.c_str());
            // Same stride rule as the generic path (cols = n_ff_exp, rows = E).
            const uint32_t cols = (uint32_t)cfg.n_ff_exp;
            const bool compact = (t->type == 18 || t->type == 21);
            const bool nat = native_q4k_ && native_row_bytes(t->type) && ((cols % 256) == 0);
            const uint64_t rowb = compact ? 96u : (uint64_t)native_row_bytes(t->type);
            const uint64_t bytes = dnq8 ? (uint64_t)cols * (uint64_t)E
                                  : nat ? (uint64_t)(cols / 256) * rowb * (uint64_t)E
                                        : (uint64_t)cols * (uint64_t)E;
            L.de_stride = (uint32_t)(bytes / 16u);
        }

        // wf_ order must match InklingLayerWf exactly.
        if (w.attn_norm) copy_f32(p + "attn_norm.weight", L.attn_norm);
        if (w.attn_q_inp) copy_f32(p + "attn_q_inp_norm.weight", L.attn_q_inp_norm);
        if (w.attn_k_inp) copy_f32(p + "attn_k_inp_norm.weight", L.attn_k_inp_norm);
        if (w.attn_v_inp) copy_f32(p + "attn_v_inp_norm.weight", L.attn_v_inp_norm);
        copy_f32(p + "ffn_norm.weight", L.ffn_norm);
        copy_f32(p + "attn_q_clip.weight", L.attn_q_clip);
        copy_f32(p + "attn_rel.weight", L.attn_rel);
        copy_rel_bias(p + "attn_rel_bias.weight", L.attn_rel_bias);
        copy_f32(p + "attn_rel_clip.weight", L.attn_rel_clip);
        copy_f32(p + "attn_sink_proj.weight", L.attn_sink_proj);
        copy_f32(p + "attn_k_conv.weight", L.attn_k_conv);
        copy_f32(p + "attn_v_conv.weight", L.attn_v_conv);
        copy_f32(p + "attn_post_conv.weight", L.attn_post_conv);
        copy_f32(p + "ffn_post_conv.weight", L.ffn_post_conv);
        if (w.k_conv_proj) copy_f32(p + "attn_k_conv_proj.weight", L.attn_k_conv_proj);
        if (w.v_conv_proj) copy_f32(p + "attn_v_conv_proj.weight", L.attn_v_conv_proj);
        if (w.attn_res_q) {
            copy_f32(p + "attn_res_query.weight", L.attn_res_q);
            const GGUFTensor* t = gguf.find(p + "attn_res_query.weight");
            L.n_queries = (t && t->ne.size() > 1) ? (int)t->ne[1] : 1;
        }
        copy_f32(p + "ffn_res_query.weight", L.ffn_res_q);
        copy_f32(p + "exp_probs_b.bias", L.exp_b);
        copy_f32(p + "ffn_gate_inp.weight", L.rt_f32);
        if (w.msg_q) {
            copy_f32(p + "loop_msg_query.weight", L.msg_q);
            const char* ctrl[4] = {"q", "k", "v", "ffn"};
            for (int c = 0; c < 4; c++) {
                const std::string cbase = p + "loop_" + ctrl[c] + "_ctrl_";
                copy_f32(cbase + "down.weight", L.ctrl_down[c]);
                copy_f32(cbase + "gain.weight", L.ctrl_gain[c]);
                copy_f32(cbase + "forget.weight", L.ctrl_forget[c]);
            }
        }
        if (wfcur - wf_start != w.total)
            fail("blk.%d wf layout drift: wrote %llu floats, expected %llu", i,
                 (unsigned long long)(wfcur - wf_start), (unsigned long long)w.total);
    }

    // Global tables, same order as inkling_global_wf().
    out_norm_ = (uint32_t)wfcur;
    copy_f32("output_norm.weight", out_norm_);
    copy_f32("token_embd_norm.weight", cfg.ink.emb_norm_off);
    copy_f32("output_res_query.weight", cfg.ink.out_res_q);
    cfg.ink.ones_off = (uint32_t)wfcur;
    for (int i = 0; i < E; i++) wf[wfcur + (uint64_t)i] = 1.0f;
    wfcur += (uint64_t)E;
    if (wfcur != test_wf_off_)
        fail("inkling wf layout drift: wrote %llu floats, sizing reserved %u",
             (unsigned long long)wfcur, test_wf_off_);

    // Embedding and lm_head: identical rules to the generic loader.
    {
        const GGUFTensor* t = gguf.find("token_embd.weight");
        if (!t) fail("Missing tensor token_embd.weight");
        used.push_back("token_embd.weight");
        const bool emb_raw = gguf.find("output.weight") && gguf_type_block_elems(t->type) &&
                             gguf_type_block_bytes(t->type) &&
                             (t->ne[0] % gguf_type_block_elems(t->type)) == 0;
        if (emb_raw) {
            const uint64_t rb =
                (t->ne[0] / gguf_type_block_elems(t->type)) * gguf_type_block_bytes(t->type);
            emb_q_ = qcur;
            emb_s_ = 0;
            emb_fmt_ = 2;
            emb_type_ = (uint8_t)t->type;
            emb_rowbytes_ = (uint32_t)rb;
            wq_write(qcur, gguf.tensor_data(*t), (size_t)(t->ne[1] * rb));
            qcur += (t->ne[1] * rb + 15) & ~(uint64_t)15;
        } else {
            append("token_embd.weight", emb_q_, emb_s_, &emb_fmt_, true);
        }
    }
    if (gguf.find("output.weight")) {
        append("output.weight", head_q_, head_s_, &head_fmt_,
               getenv("AULTRAI_HEAD_Q8") != nullptr);
    } else {
        head_q_ = emb_q_;
        head_s_ = emb_s_;
    }

    wq_flush();
    vk.flush(ws_);
    vk.flush(wf_);
    if (wsc_bytes_) vk.flush(wsc_);

    if (n == cfg.n_layers) {
        const std::vector<std::string> expected =
            inkling_expected_tensors(gguf, cfg, arch_, n);
        std::set<std::string> want(expected.begin(), expected.end());
        std::set<std::string> got(used.begin(), used.end());
        for (const auto& name : want)
            if (!got.count(name)) fail("inkling: tensor %s is missing", name.c_str());
        for (const auto& t : gguf.tensors)
            if (!want.count(t.name)) fail("inkling: tensor %s is not mapped", t.name.c_str());
        logi("[mem] inkling manifest: %zu/%zu tensors mapped", got.size(), gguf.tensors.size());
    }
    logi("[mem] inkling repacked %llu MB quants + %llu MB scales, wf %llu floats",
         (unsigned long long)(qcur / 1048576), (unsigned long long)(scur / 1048576),
         (unsigned long long)wfcur);
}

} // namespace aul
