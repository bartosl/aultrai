// Inkling-2 tensor manifest and wf_ layout (design §2, §3.2, §6.5).
// One source of truth for the sizing pass (weights.cpp) and the repack loader:
// if these two disagree, the wf offsets drift and every later layer reads the
// wrong table. `test_wf_off_` is asserted at the end of Engine::repack_inkling().
#pragma once
#include "model.h"
#include <string>
#include <vector>

namespace aul {

// Inkling-2 layer suffixes (all per physical layer).
struct InklingLayerWf {
    uint64_t attn_norm = 0;    // SWA layers
    uint64_t attn_q_inp = 0, attn_k_inp = 0, attn_v_inp = 0; // full-attn layers
    uint64_t ffn_norm = 0;
    uint64_t q_clip = 0, rel = 0, rel_bias = 0, rel_clip = 0, sink = 0;
    uint64_t k_conv = 0, v_conv = 0, post_conv = 0, ffn_post_conv = 0;
    uint64_t k_conv_proj = 0, v_conv_proj = 0;
    uint64_t attn_res_q = 0, ffn_res_q = 0;
    uint64_t exp_b = 0, router = 0;
    uint64_t msg_q = 0, ctrl_down = 0, ctrl_gain = 0, ctrl_forget = 0;
    uint64_t total = 0;
};

inline bool inkling_layer_full(const GGUF& g, const std::string& arch, int i) {
    const GGUFValue* swp = g.find_kv(arch + ".attention.sliding_window_pattern");
    if (!swp || swp->type != GGUF_ARRAY || (size_t)i >= swp->as_a().size()) return false;
    return swp->as_a()[(size_t)i].as_i() == 0; // false = full attention (5/11/17/23)
}

inline bool inkling_layer_core(const Engine::Cfg& cfg, int i) {
    return i >= cfg.ink.loop_start && i < cfg.ink.loop_end;
}

inline uint64_t inkling_elems(const GGUF& g, const std::string& name) {
    const GGUFTensor* t = g.find(name);
    return t ? t->n_elements : 0;
}

// Float counts consumed by one physical layer, in load order. The order here is
// also the order Engine::repack_inkling() copies the tables into wf_.
inline InklingLayerWf inkling_layer_wf(const GGUF& g, const Engine::Cfg& cfg, int i) {
    InklingLayerWf w;
    const std::string p = "blk." + std::to_string(i) + ".";
    w.attn_norm = inkling_elems(g, p + "attn_norm.weight");
    w.attn_q_inp = inkling_elems(g, p + "attn_q_inp_norm.weight");
    w.attn_k_inp = inkling_elems(g, p + "attn_k_inp_norm.weight");
    w.attn_v_inp = inkling_elems(g, p + "attn_v_inp_norm.weight");
    w.ffn_norm = inkling_elems(g, p + "ffn_norm.weight");
    w.q_clip = inkling_elems(g, p + "attn_q_clip.weight");
    w.rel = inkling_elems(g, p + "attn_rel.weight");
    // The bias table is stored padded to [n_rel][extent+1] with a zero row tail (§5.4).
    w.rel_bias = inkling_elems(g, p + "attn_rel_bias.weight")
                     ? (uint64_t)cfg.ink.n_rel * (uint64_t)(cfg.ink.n_rel_extent + 1)
                     : 0;
    w.rel_clip = inkling_elems(g, p + "attn_rel_clip.weight");
    w.sink = inkling_elems(g, p + "attn_sink_proj.weight");
    w.k_conv = inkling_elems(g, p + "attn_k_conv.weight");
    w.v_conv = inkling_elems(g, p + "attn_v_conv.weight");
    w.post_conv = inkling_elems(g, p + "attn_post_conv.weight");
    w.ffn_post_conv = inkling_elems(g, p + "ffn_post_conv.weight");
    w.k_conv_proj = inkling_elems(g, p + "attn_k_conv_proj.weight");
    w.v_conv_proj = inkling_elems(g, p + "attn_v_conv_proj.weight");
    w.attn_res_q = inkling_elems(g, p + "attn_res_query.weight");
    w.ffn_res_q = inkling_elems(g, p + "ffn_res_query.weight");
    w.exp_b = inkling_elems(g, p + "exp_probs_b.bias");
    w.router = inkling_elems(g, p + "ffn_gate_inp.weight");
    if (inkling_layer_core(cfg, i)) {
        w.msg_q = inkling_elems(g, p + "loop_msg_query.weight");
        w.ctrl_down = inkling_elems(g, p + "loop_q_ctrl_down.weight") +
                      inkling_elems(g, p + "loop_k_ctrl_down.weight") +
                      inkling_elems(g, p + "loop_v_ctrl_down.weight") +
                      inkling_elems(g, p + "loop_ffn_ctrl_down.weight");
        w.ctrl_gain = inkling_elems(g, p + "loop_q_ctrl_gain.weight") +
                      inkling_elems(g, p + "loop_k_ctrl_gain.weight") +
                      inkling_elems(g, p + "loop_v_ctrl_gain.weight") +
                      inkling_elems(g, p + "loop_ffn_ctrl_gain.weight");
        w.ctrl_forget = inkling_elems(g, p + "loop_q_ctrl_forget.weight") +
                        inkling_elems(g, p + "loop_k_ctrl_forget.weight") +
                        inkling_elems(g, p + "loop_v_ctrl_forget.weight") +
                        inkling_elems(g, p + "loop_ffn_ctrl_forget.weight");
    }
    w.total = w.attn_norm + w.attn_q_inp + w.attn_k_inp + w.attn_v_inp + w.ffn_norm +
              w.q_clip + w.rel + w.rel_bias + w.rel_clip + w.sink + w.k_conv + w.v_conv +
              w.post_conv + w.ffn_post_conv + w.k_conv_proj + w.v_conv_proj +
              w.attn_res_q + w.ffn_res_q + w.exp_b + w.router + w.msg_q + w.ctrl_down +
              w.ctrl_gain + w.ctrl_forget;
    return w;
}

// Global wf_ tables after the layers: output_norm, token_embd_norm, output_res_query, ones.
inline uint64_t inkling_global_wf(const GGUF& g, const Engine::Cfg& cfg) {
    return inkling_elems(g, "output_norm.weight") + inkling_elems(g, "token_embd_norm.weight") +
           inkling_elems(g, "output_res_query.weight") + (uint64_t)cfg.n_embd; // ones
}

// The full tensor manifest (704 names for the reference model). Used both for
// sizing/loading and for the "no missing, no unused" audit.
inline std::vector<std::string> inkling_expected_tensors(const GGUF& g, const Engine::Cfg& cfg,
                                                         const std::string& arch, int n_layers) {
    std::vector<std::string> names;
    names.reserve(704);
    for (const char* n : {"token_embd.weight", "token_embd_norm.weight", "output.weight",
                          "output_norm.weight", "output_res_query.weight"})
        names.push_back(n);
    for (int i = 0; i < n_layers; i++) {
        const std::string p = "blk." + std::to_string(i) + ".";
        for (const char* s : {"attn_q.weight", "attn_k.weight", "attn_v.weight",
                              "attn_gate.weight", "attn_output.weight", "attn_q_clip.weight",
                              "attn_rel.weight", "attn_rel_bias.weight", "attn_rel_clip.weight",
                              "attn_sink_proj.weight", "attn_k_conv.weight", "attn_v_conv.weight",
                              "attn_post_conv.weight", "ffn_post_conv.weight", "ffn_norm.weight",
                              "ffn_gate_inp.weight", "exp_probs_b.bias",
                              "ffn_gate_up_exps.weight", "ffn_down_exps.weight"})
            names.push_back(p + s);
        if (inkling_layer_full(g, arch, i)) {
            for (const char* s : {"attn_q_inp_norm.weight", "attn_k_inp_norm.weight",
                                  "attn_v_inp_norm.weight", "attn_k_conv_proj.weight",
                                  "attn_v_conv_proj.weight"})
                names.push_back(p + s);
        } else {
            names.push_back(p + "attn_norm.weight");
        }
        if (i > 0) names.push_back(p + "attn_res_query.weight");
        names.push_back(p + "ffn_res_query.weight");
        if (inkling_layer_core(cfg, i))
            for (const char* s : {"loop_msg_query.weight",
                                  "loop_q_ctrl_down.weight", "loop_q_ctrl_gain.weight",
                                  "loop_q_ctrl_forget.weight", "loop_k_ctrl_down.weight",
                                  "loop_k_ctrl_gain.weight", "loop_k_ctrl_forget.weight",
                                  "loop_v_ctrl_down.weight", "loop_v_ctrl_gain.weight",
                                  "loop_v_ctrl_forget.weight", "loop_ffn_ctrl_down.weight",
                                  "loop_ffn_ctrl_gain.weight", "loop_ffn_ctrl_forget.weight"})
                names.push_back(p + s);
    }
    return names;
}

} // namespace aul
