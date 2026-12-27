// Architecture table + config load from GGUF metadata.
#include "model.h"
#include "model/internal.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace aul {
// Inkling-2 M1 loop allocates one KV/conv slot per physical layer plus every
// extra core visit: 24 + (3-1)*12 = 48 (design §4). 64 is the hard ceiling; a
// file above it would need >1 GiB of KV at ctx 4096 and is not runnable here.
static constexpr int kInklingMaxCacheSlots = 64;

// One table describes what an architecture *is*: which extra tensors it has and
// which engine paths it needs. Adding an architecture = adding one row here (plus,
// for a new shape of layer, a hook in the graph builder).
struct ArchDesc {
    const char* name;
    bool hybrid;        // gated-delta-net (linear attention) layers mixed with full attention
    bool moe;           // packed expert tensors + router
    bool shared_expert; // sigmoid-gated dense FFN next to the routed experts
    bool ssm_ba;        // combined ssm_ba [beta|alpha] instead of separate alpha/beta
    bool ssm_qk_repeat; // q/k heads are repeat-interleaved up to the v-head count
    bool shortconv;     // LFM2: conv layers use shortconv instead of linear attention
    bool sigmoid_route; // router uses sigmoid gating (+ expert bias, normalised top-k)
    bool dense_lead;    // the first `leading_dense_block_count` layers use a dense FFN
    bool shexp_add;     // shared expert has no gate: its FFN output is added directly
    bool qwen4;         // qwen4exp: hyper-connections, PLE, fused qkv/gate layouts
    // Inkling-2 loop (design §6.1). Trailing on purpose: every existing row sets
    // the new flags false so their load path is byte-for-byte unchanged.
    bool inkling;       // depth-mixed residual bank + repeated core + relative bias
    bool loop;          // core layers visited loop_count times
    bool rel_bias;      // learned relative-position bias (no RoPE)
    bool no_rope;       // rope.dimension_count == 0 is valid
    bool fused_gate_up; // experts store gate+up in one tensor
    bool padded_vocab;  // embedding/head rows exceed the tokenizer vocab
    bool f32_router;    // router lives in wf_ as F32
    // MiniCPM5 MoE: gated attention with a separate attention-gate tensor, and
    // no q/k RMSNorm (the file ships neither attn_q_norm nor attn_k_norm).
    bool gated_attn;    // attention output *= sigmoid(attn_gate . attn_norm(x)) before wo
    bool no_qk_norm;    // no per-head q/k RMSNorm tensors
    bool qkv_bias;      // attn_q/k/v.bias tensors, added to the QKV projection output
    bool ds41;          // DeepSeek-V4.1 MLA/CSA2 + Sinkhorn mHC + disk-streamed experts
    bool sandwich_norm; // post_attention_norm + post_ffw_norm around block residuals
    bool sep_qkv;       // keep dense Q/K/V in separate native formats
    bool swa_nope;      // NoPE on non-sliding layers when rope_pattern is absent
    bool rope_norm;     // NORM-style RoPE (adjacent pairs) instead of NeoX split-halves
    bool iq2_c66;       // compact 66 B/block IQ2_XXS (records in wq, d in ws_)
    bool hy3;           // hy_v3 family quirks: exp_probs_b (no .bias) + its metadata validation
};

static const ArchDesc kArchs[] = {
    {"qwen3", false, false, false, false, false, false, false, false, false,
     false, false, false, false, false, false, false, false},
    {"qwen35", true, false, false, false, false, false, false, false, false,
     false, false, false, false, false, false, false, false},
    {"qwen3moe", false, true, false, false, false, false, false, false, false,
     false, false, false, false, false, false, false, false},
    {"qwen3next", true, true, true, true, true, false, false, false, false,
     false, false, false, false, false, false, false, false},
    // Ornith-1.5 / Qwen3.5-MoE: same layer shapes as qwen3next (hybrid SSM +
    // attention + shared expert) but alpha/beta are separate tensors like qwen35
    {"qwen35moe", true, true, true, false, false, false, false, false, false,
     false, false, false, false, false, false, false, false},
    // LFM2.5 dense (LiquidAI): the same shortconv + full-attention layer mix as
    // lfm2moe without experts - every layer keeps the dense SwiGLU FFN.
    {"lfm2", false, false, false, false, false, true, false, false, false,
     false, false, false, false, false, false, false, false},
    // LFM2.5 (LiquidAI): shortconv layers mixed with full attention, dense FFN in
    // the first `leading_dense_block_count` layers, sigmoid MoE routing with an
    // expert-selection bias, head_dim 64.
    {"lfm2moe", false, true, false, false, false, true, true, true, false,
     false, false, false, false, false, false, false, false},
    // Flint (Recursive): 2 dense + 47 MoE layers, 256 routed experts (top-6) plus
    // one ungated 1024-wide shared FFN. Sliding attention layers use RoPE with a
    // 513-token window; the full-attention layers have no positional encoding
    // (rope_pattern == 0) and use learned attention sinks.
    {"flint", false, true, true, false, false, false, true, true, true,
     false, false, false, false, false, false, false, false},
    // Qwen3.8-Flash-Next / Qwen4-Exp (`qwen4exp`): hybrid GDN + full attention,
    // hyper-connections (4 residual streams), PLE n-gram embeddings, fused
    // qkv+gate and beta+alpha tensors, sigmoid SSM output gate.
    {"qwen4exp", true, true, true, false, false, false, false, false, false,
     true, false, false, false, false, false, false, false},
    // Inkling-2 Mini (`inkling2_loop`): 24 layers in 4 blocks of 6, a 12-layer
    // core visited 3x with shared weights, fused gate+up experts, learned
    // relative bias and no RoPE (design §0/§6).
    {"inkling2_loop", false, true, false, false, false, false, true, false, false,
     false, true, true, true, true, true, true, true},
    // MiniCPM5-15B-A2.5B (`minicpm5_moe`): 1 dense lead layer + 27 MoE layers,
    // 160 routed experts (top-16, sigmoid + expert-selection bias, top-k
    // renormalised, routed_scaling_factor applied), one ungated shared FFN, and
    // full attention with a separate sigmoid gate on the attention output.
    {"minicpm5_moe", false, true, true, false, false, false, true, true, true,
     false, false, false, false, false, false, false, true, true, true, false},
    // IBM Granite 4.x dense (`granite`): standard RoPE transformer with no q/k
    // RMSNorm. Its per-arch attention scale (1/128) and the embedding/residual/
    // logit multipliers are read from the GGUF in load_config().
    {"granite", false, false, false, false, false, false, false, false, false,
     false, false, false, false, false, false, false, false, false, true, false},
    // MiniCPM5 2B dense (`llama` GGUF arch + minicpm5 tokenizer pre, mapped to
    // this internal name in load_config): plain dense transformer, separate
    // q/k/v (no fused qkv, no biases), no q/k RMSNorm, no MoE/SSM/shared
    // expert, no gated attention - i.e. the qwen3 dense shape with the q/k
    // norms absent, like granite but with the default 1/sqrt(head_dim) scale.
    {"minicpm5_dense", false, false, false, false, false, false, false, false, false,
     false, false, false, false, false, false, false, false, false, true, false,
     false, /* ds41 */
     false, /* sandwich_norm */
     false, /* sep_qkv */
     false, /* swa_nope */
     true,  /* rope_norm (llama.cpp LLAMA_ROPE_TYPE_NORM for GGUF llama) */
     false, /* iq2_c66 */
     false},/* hy3 */
    // DeepSeek-R1-Distill-Llama-8B (`llama` GGUF arch + llama-bpe tokenizer pre,
    // mapped to this internal name in load_config): the same plain dense shape
    // as minicpm5_dense above (separate q/k/v, no biases, no q/k RMSNorm, no
    // MoE/SSM/shared expert, no gated attention; KV-driven dims, GQA 32/8).
    // A second row rather than a rename so the MiniCPM5 row keeps its own
    // sampling defaults.
    {"llama_dense", false, false, false, false, false, false, false, false, false,
     false, false, false, false, false, false, false, false, false, true, false},
    // Qwen2/Qwen2.5 dense (`qwen2`): the qwen3 dense shape plus learned q/k/v
    // biases, and no q/k RMSNorm (the file ships neither attn_q_norm nor
    // attn_k_norm). Dims/rope theta/eps all come from the qwen2.* KVs.
    {"qwen2", false, false, false, false, false, false, false, false, false,
     false, false, false, false, false, false, false, false, false, true, true},
    {"deepseek41", false, true, true, false, false, false, false, false, false, false, false, false, false, false, false, false, true, false, true, false, true},
    // Meta Muse Glimmer 30B (`muse-glimmer`): dense 52-layer transformer,
    // 32/2 heads, sandwich norms, gated attention with per-head QK-norm, SWA
    // 2048 on 3 of every 4 layers (global layers are NoPE), logit scale+softcap.
    {"muse-glimmer", false, false, false, false, false, false, false, false, false,
     false, false, false, false, false, false, false, false,
     true,  /* gated_attn */
     false, /* no_qk_norm */
     false, /* qkv_bias */
     false, /* ds41 */
     true,  /* sandwich_norm */
     true,  /* sep_qkv */
     true,  /* swa_nope */
     true,  /* rope_norm */
     true}, /* iq2_c66 */
    // Google Gemma 4 26B-A4B (`gemma4`): 30 hybrid SWA(1024)/full layers with
    // per-layer KV heads/dims (8x256 SWA vs 2x512 full), QK norms + weightless V
    // norm, proportional RoPE on full layers, dense GELU MLP + 128-expert top-8
    // GELU MoE per layer, F32 router with scales, output softcap 30.
    {"gemma4",
     false, /* hybrid */
     true,  /* moe */
     false, /* shared_expert */
     false, /* ssm_ba */
     false, /* ssm_qk_repeat */
     false, /* shortconv */
     false, /* sigmoid_route */
     false, /* dense_lead */
     false, /* shexp_add */
     false, /* qwen4 */
     false, /* inkling */
     false, /* loop */
     false, /* rel_bias */
     false, /* no_rope */
     true,  /* fused_gate_up */
     false, /* padded_vocab */
     true,  /* f32_router */
     false, /* gated_attn */
     false, /* no_qk_norm */
     false, /* qkv_bias */
     false, /* ds41 */
     false, /* sandwich_norm */
     false, /* sep_qkv */
     false, /* swa_nope */
     false, /* rope_norm */
     false, /* iq2_c66 */
     false},/* hy3 */
    // Tencent Hunyuan Hy-MT3-30B-A3B (`hy_v3`): 48 full-attention GQA layers
    // (32/4 heads, hd 128, per-head QK-norm, NeoX RoPE theta 11,158,840), block 0
    // dense 6912 FFN, blocks 1-47 128-expert top-8 MoE (sigmoid + selection bias,
    // renorm x2.826) plus one ungated 768-wide shared FFN.
    {"hy_v3",
     false, /* hybrid */
     true,  /* moe */
     true,  /* shared_expert */
     false, /* ssm_ba */
     false, /* ssm_qk_repeat */
     false, /* shortconv */
     true,  /* sigmoid_route */
     false, /* dense_lead (no leading_dense_block_count KV; per-layer moe_ handles it) */
     true,  /* shexp_add (shared expert is an ungated FFN added to the MoE out) */
     false, /* qwen4 */
     false, /* inkling */
     false, /* loop */
     false, /* rel_bias */
     false, /* no_rope */
     false, /* fused_gate_up */
     false, /* padded_vocab */
     true,  /* f32_router (ffn_gate_inp.weight is F32) */
     false, /* gated_attn */
     false, /* no_qk_norm (attn_q_norm/attn_k_norm are present) */
     false, /* qkv_bias */
     false, /* ds41 */
     false, /* sandwich_norm */
     false, /* sep_qkv (MoE already keeps q/k/v separate) */
     false, /* swa_nope */
     false, /* rope_norm (NeoX split-halves) */
     false, /* iq2_c66 */
     true}, /* hy3 */
};

static const ArchDesc* find_arch(const std::string& name) {
    for (const auto& a : kArchs)
        if (name == a.name) return &a;
    return nullptr;
}

bool engine_supports_arch(const std::string& name) { return find_arch(name) != nullptr; }

bool engine_supports_arch(const std::string& name, const std::string& pre) {
    // Two GGUF archs map onto internal names. Generic llama support is gated
    // on a *known tokenizer pre* (all dims stay KV-driven in load_config):
    // minicpm5 -> minicpm5_dense; the llama3 BPE family (llama-bpe, llama3,
    // llama-v3) -> llama_dense. Any other pre (gpt2, legacy sentencepiece
    // "llama", unknown) stays rejected until a sample file shows up for it.
    if (name == "llama")
        return pre == "minicpm5" || pre == "llama-bpe" || pre == "llama3" || pre == "llama-v3";
    // qwen2 dense (incl. the DeepSeek-R1 distills on the Qwen2 base, whose
    // pre is "deepseek-r1-qwen"): gate on the Qwen2 BPE pre family so a
    // qwen2 file with an unknown tokenizer stays rejected. qwen2moe has no
    // ArchDesc row and stays unsupported.
    if (name == "qwen2")
        return pre == "qwen2" || pre == "gpt2" || pre == "deepseek-r1-qwen";
    // Meta Muse Glimmer ships the llama4 (GPT-4o tiktoken) pre-tokenizer; any
    // other pre means the file is not the model this row was written for.
    if (name == "muse-glimmer")
        return pre == "llama4";
    // Gemma 4 GGUFs omit tokenizer.ggml.pre; the tokenizer model key is "gemma4".
    if (name == "gemma4")
        return pre.empty() || pre == "gemma4";
    if (name == "hy_v3")
        return pre == "hunyuan-dense";
    return find_arch(name) != nullptr;
}

std::string engine_arch_list() {
    std::string all;
    for (const auto& a : kArchs) all += std::string(all.empty() ? "" : ", ") + a.name;
    return all;
}

void Engine::load_config() {
    meta_arch_ = gguf.get<std::string>("general.architecture", "");
    // The dense llama files ship as GGUF arch "llama": MiniCPM5-2B dense with
    // the minicpm5 tokenizer pre, DeepSeek-R1-Distill-Llama with llama-bpe
    // (same gate as engine_supports_arch(arch, pre) above). Map each onto its
    // internal dense row; all llama.* KV reads below go through meta_arch_,
    // so dimensions still come from the file, not constants.
    arch_ = meta_arch_;
    if (meta_arch_ == "llama" && tok.pre_type == "minicpm5")
        arch_ = "minicpm5_dense";
    else if (meta_arch_ == "llama" &&
             (tok.pre_type == "llama-bpe" || tok.pre_type == "llama3" || tok.pre_type == "llama-v3"))
        arch_ = "llama_dense";
    const ArchDesc* ad = find_arch(arch_);
    if (!ad) {
        std::string all;
        for (const auto& a : kArchs) all += std::string(all.empty() ? "" : ", ") + a.name;
        fail("Unsupported architecture '%s' (supported: %s)", arch_.c_str(), all.c_str());
    }
    caps_.hybrid = ad->hybrid;
    caps_.moe = ad->moe;
    caps_.shared_expert = ad->shared_expert;
    caps_.ssm_ba = ad->ssm_ba;
    caps_.ssm_qk_repeat = ad->ssm_qk_repeat;
    caps_.shortconv = ad->shortconv;
    caps_.sigmoid_route = ad->sigmoid_route;
    caps_.dense_lead = ad->dense_lead;
    caps_.shexp_add = ad->shexp_add;
    caps_.qwen4 = ad->qwen4;
    caps_.inkling = ad->inkling;
    caps_.loop = ad->loop;
    caps_.rel_bias = ad->rel_bias;
    caps_.no_rope = ad->no_rope;
    caps_.fused_gate_up = ad->fused_gate_up;
    caps_.f32_router = ad->f32_router;
    caps_.padded_vocab = ad->padded_vocab;
    caps_.gated_attn = ad->gated_attn;
    caps_.no_qk_norm = ad->no_qk_norm;
    caps_.ds41 = ad->ds41;
    caps_.qkv_bias = ad->qkv_bias;
    caps_.sandwich_norm = ad->sandwich_norm;
    caps_.sep_qkv = ad->sep_qkv;
    caps_.swa_nope = ad->swa_nope;
    caps_.rope_norm = ad->rope_norm;
    caps_.hy3 = ad->hy3;
    // Compact 66 B/block IQ2_XXS is now the global dense layout for every arch
    // (the ArchDesc column is kept for source compatibility and ignored here).
    // The custom Inkling and DeepSeek-V4.1 loaders/streamers explicitly keep the
    // 80 B fmt 7 layout; see weights.cpp / repack_blob.cpp.
    caps_.iq2_c66 = true;
    caps_.q6k_gemm = true; // gemm_q6k.comp handles the 208 B native layout
    if (getenv("AULTRAI_SSM_NO_REPEAT")) caps_.ssm_qk_repeat = false;
    // all metadata is prefixed with the architecture name
    auto gi = [&](const char* suf, int64_t def) { return (int)gguf.get<int64_t>(meta_arch_ + "." + suf, def); };
    auto gd = [&](const char* suf, double def) { return gguf.get<double>(meta_arch_ + "." + suf, def); };
    cfg.n_layers_all = gi("block_count", 0);
    // qwen35 stores the optional MTP block(s) after the trunk; they are not part of
    // the main forward pass (kept out for now, see README 6.21)
    int nextn = gi("nextn_predict_layers", 0);
    cfg.n_layers = cfg.n_layers_all - nextn;
    cfg.n_embd = gi("embedding_length", 0);
    cfg.n_ff = gi("feed_forward_length", 0);
    if (cfg.n_ff <= 0) cfg.n_ff = 1; // pure-MoE models omit it; 0 would alias GU/UP/Q

    // attention.head_count may be a per-layer array (inkling2_loop: 24 x 24).
    // Read it before deriving head_dim, which divides the attn_q rows by it.
    auto read_head_array = [&](const char* suf, int& out) {
        const GGUFValue* v = gguf.find_kv(meta_arch_ + "." + suf);
        if (!v || v->type != GGUF_ARRAY) return;
        const auto& a = v->as_a();
        if (a.empty()) fail("%s: %s is empty", arch_.c_str(), suf);
        if (a.size() != (size_t)cfg.n_layers_all)
            fail("%s: %s has %zu entries, expected %d", arch_.c_str(), suf, a.size(),
                 cfg.n_layers_all);
        const int h0 = (int)a[0].as_i();
        for (const auto& e : a)
            if ((int)e.as_i() != h0)
                fail("%s: %s must be uniform (%d vs %d)", arch_.c_str(), suf, (int)e.as_i(), h0);
        if (h0 <= 0) fail("%s: %s has a zero entry", arch_.c_str(), suf);
        out = h0;
    };
    cfg.n_heads = gi("attention.head_count", 0);
    read_head_array("attention.head_count", cfg.n_heads);
    cfg.n_kv_heads = gi("attention.head_count_kv", 0);
    // LFM2 stores head_count_kv as a per-layer array (0 for conv layers, 8 for
    // attention layers). The engine uses one KV-head count for every attention
    // layer, so take the maximum and verify consistency below.
    if (const GGUFValue* v = gguf.find_kv(meta_arch_ + ".attention.head_count_kv");
        v && v->type == GGUF_ARRAY) {
        int mx = 0;
        for (const auto& e : v->as_a()) mx = std::max(mx, (int)e.as_i());
        cfg.n_kv_heads = mx;
        if (arch_ == "gemma4") {
            if (v->as_a().size() != (size_t)cfg.n_layers_all)
                fail("gemma4: attention.head_count_kv has %zu entries, expected %d",
                     v->as_a().size(), cfg.n_layers_all);
        } else {
            for (int i = 0; i < (int)v->as_a().size() && i < cfg.n_layers; i++) {
                const int kv = (int)v->as_a()[(size_t)i].as_i();
                if (kv && kv != cfg.n_kv_heads)
                    fail("layer %d: mixed attention.head_count_kv (%d vs %d)", i, kv, cfg.n_kv_heads);
            }
        }
    }
    if (caps_.inkling) {
        const GGUFValue* v = gguf.find_kv(meta_arch_ + ".attention.head_count_kv");
        if (!v || v->type != GGUF_ARRAY || v->as_a().size() != (size_t)cfg.n_layers_all)
            fail("%s: attention.head_count_kv must have %d entries", arch_.c_str(),
                 cfg.n_layers_all);
    }
    cfg.head_dim = gi("attention.key_length", 0);
    if (!cfg.head_dim) {
        // LFM2 omits attention.key_length: derive it from the first attention layer
        // (attn_q rows = n_heads * head_dim).
        for (int i = 0; i < cfg.n_layers_all && !cfg.head_dim; i++) {
            const GGUFTensor* t = gguf.find("blk." + std::to_string(i) + ".attn_q.weight");
            if (t && t->ne.size() > 1 && cfg.n_heads) cfg.head_dim = (int)(t->ne[1] / (uint64_t)cfg.n_heads);
        }
        if (cfg.head_dim) logi("[model] head_dim %d derived from attn_q rows", cfg.head_dim);
    }
    // qwen35 rotates only `rope.dimension_count` dims (partial RoPE), qwen3 rotates all of them
    cfg.n_rot = gi("rope.dimension_count", cfg.head_dim);
    // Inkling-2 has no RoPE at all: dimension_count == 0, learned relative bias instead.
    if (caps_.no_rope) cfg.n_rot = 0;
    cfg.rms_eps = (float)gd("attention.layer_norm_rms_epsilon", 1e-6);
    cfg.rope_theta = (float)gd("rope.freq_base", 1000000.0);
    cfg.sliding_window = gi("attention.sliding_window", 0);
    if (arch_ == "gemma4") {
        const GGUFValue* kvp = gguf.find_kv(meta_arch_ + ".attention.head_count_kv");
        const GGUFValue* swp = gguf.find_kv(meta_arch_ + ".attention.sliding_window_pattern");
        if (!kvp || kvp->type != GGUF_ARRAY || kvp->as_a().size() != (size_t)cfg.n_layers_all)
            fail("gemma4: attention.head_count_kv array missing or wrong length");
        if (!swp || swp->type != GGUF_ARRAY || swp->as_a().size() != (size_t)cfg.n_layers_all)
            fail("gemma4: attention.sliding_window_pattern array missing or wrong length");
        if (cfg.sliding_window <= 0)
            fail("gemma4: attention.sliding_window missing");
        cfg.g4.hd_full = cfg.head_dim;
        cfg.g4.hd_swa = gi("attention.key_length_swa", cfg.head_dim);
        cfg.g4.n_rot_full = cfg.n_rot;
        cfg.g4.n_rot_swa = gi("rope.dimension_count_swa", cfg.g4.hd_swa);
        cfg.g4.theta_full = cfg.rope_theta;
        cfg.g4.theta_swa = (float)gd("rope.freq_base_swa", 10000.0);
        cfg.g4.invfreq_full_off = cfg.g4.n_rot_swa / 2;
        cfg.g4.kv_heads.assign((size_t)cfg.n_layers_all, 0);
        cfg.g4.head_dim.assign((size_t)cfg.n_layers_all, 0);
        cfg.g4.n_rot.assign((size_t)cfg.n_layers_all, 0);
        int max_prod = 0;
        int n_swa = 0, n_full = 0;
        for (int i = 0; i < cfg.n_layers_all; i++) {
            const bool sliding = swp->as_a()[(size_t)i].as_i() != 0;
            const int kv = (int)kvp->as_a()[(size_t)i].as_i();
            const int l_hd = sliding ? cfg.g4.hd_swa : cfg.g4.hd_full;
            const int l_rot = sliding ? cfg.g4.n_rot_swa : cfg.g4.n_rot_full;
            if (kv <= 0 || cfg.n_heads % kv)
                fail("gemma4: layer %d bad head_count_kv=%d (heads %d)", i, kv, cfg.n_heads);
            if (l_hd <= 0 || (l_hd & 31) || l_rot <= 0 || l_rot > l_hd || (l_rot & 1))
                fail("gemma4: layer %d bad head_dim=%d / rope_dim=%d", i, l_hd, l_rot);
            cfg.g4.kv_heads[(size_t)i] = kv;
            cfg.g4.head_dim[(size_t)i] = l_hd;
            cfg.g4.n_rot[(size_t)i] = l_rot;
            if (i < cfg.n_layers) max_prod = std::max(max_prod, kv * l_hd);
            if (sliding) n_swa++; else n_full++;
        }
        cfg.g4.kv_swa = cfg.g4.kv_heads.empty() ? cfg.n_kv_heads : cfg.g4.kv_heads[0];
        cfg.g4.kv_full = cfg.n_kv_heads;
        for (int i = 0; i < cfg.n_layers; i++)
            if (swp->as_a()[(size_t)i].as_i() == 0) { cfg.g4.kv_full = cfg.g4.kv_heads[(size_t)i]; break; }
        cfg.g4.max_row_prod = max_prod;
        cfg.final_logit_softcap = (float)gd("final_logit_softcapping", 30.0);
        cfg.attn_scale = 1.0f; // Gemma4 self.scaling = 1.0 (QK-norm replaces 1/sqrt(hd))
        cfg.emb_scale = sqrtf((float)cfg.n_embd); // scaled word embedding by sqrt(hidden)
        cfg.post_rms_eps = cfg.rms_eps;
        if (cfg.final_logit_softcap < 0.0f) fail("gemma4: bad final_logit_softcapping");
        logi("[model] gemma4: %d SWA / %d full | hd %d/%d kv %d/%d rope %d/%d theta %.0f/%.0f "
             "softcap %.1f emb_scale %.4f scale %.1f",
             n_swa, n_full, cfg.g4.hd_swa, cfg.g4.hd_full, cfg.g4.kv_swa, cfg.g4.kv_full,
             cfg.g4.n_rot_swa, cfg.g4.n_rot_full, (double)cfg.g4.theta_swa,
             (double)cfg.g4.theta_full, (double)cfg.final_logit_softcap,
             (double)cfg.emb_scale, (double)cfg.attn_scale);
    }
    // Granite 4.x: its QK scale is 1/128 (not 1/sqrt(128)); the three
    // multipliers are 1.0 for the 8B size but must be honoured generically.
    if (arch_ == "granite") {
        cfg.attn_scale = (float)gd("attention.scale", 0.0);
        cfg.emb_scale = (float)gd("embedding_scale", 1.0);
        cfg.res_scale = (float)gd("residual_scale", 1.0);
        cfg.logit_scale = (float)gd("logit_scale", 1.0);
        if (cfg.attn_scale < 0.0f)
            fail("granite: bad attention.scale=%g", (double)cfg.attn_scale);
        if (cfg.emb_scale <= 0.0f || cfg.res_scale <= 0.0f || cfg.logit_scale <= 0.0f)
            fail("granite: non-positive embedding/residual/logit scale");
    }
    // Muse Glimmer: the GGUF has no post_layer_norm_rms_epsilon KV (HF
    // post_norm_eps is 1e-8), so the default is the only value available; the
    // env override exists for experiments against a reference build.
    if (arch_ == "muse-glimmer") {
        cfg.post_rms_eps = (float)gd("attention.post_layer_norm_rms_epsilon", 1e-8);
        if (const char* pe = getenv("AULTRAI_MUSE_POST_EPS")) {
            const float v = strtof(pe, nullptr);
            if (v > 0.0f) cfg.post_rms_eps = v;
        }
        cfg.logit_scale = (float)gd("logit_scale", 1.0);
        cfg.final_logit_softcap = (float)gd("final_logit_softcapping", 0.0);
        if (cfg.logit_scale <= 0.0f || cfg.final_logit_softcap < 0.0f)
            fail("muse-glimmer: invalid logit_scale=%g or final_logit_softcapping=%g",
                 (double)cfg.logit_scale, (double)cfg.final_logit_softcap);
        logi("[model] muse-glimmer: sw=%d rms_eps=%g post_eps=%g logit_scale=%.8g softcap=%.1f",
             cfg.sliding_window, (double)cfg.rms_eps, (double)cfg.post_rms_eps,
             (double)cfg.logit_scale, (double)cfg.final_logit_softcap);
    }
    cfg.n_vocab = tok.n_vocab;
    n_vocab_ = tok.n_vocab;
    if (caps_.moe) {
        cfg.n_expert = gi("expert_count", 0);
        cfg.n_expert_used = gi("expert_used_count", 0);
        cfg.n_ff_exp = gi("expert_feed_forward_length", 0);
        if (!cfg.n_expert || !cfg.n_expert_used || !cfg.n_ff_exp || cfg.n_expert_used > 16)
            fail("Bad MoE expert metadata (n=%d used=%d ff=%d, engine supports k<=16)",
                 cfg.n_expert, cfg.n_expert_used, cfg.n_ff_exp);
        // The router always renormalises the top-k probabilities, so a file that
        // asks for raw (un-normalised) weights cannot run correctly here.
        if (!gguf.get<bool>(meta_arch_ + ".expert_weights_norm", true))
            fail("%s: expert_weights_norm=false is not supported", arch_.c_str());
        cfg.expert_weights_scale = (float)gd("expert_weights_scale", 1.0);
        if (caps_.shared_expert) {
            cfg.n_ff_shexp = gi("expert_shared_feed_forward_length", 0);
            if (!cfg.n_ff_shexp) {
                // MiniCPM5 stores only expert_shared_count; llama.cpp derives the
                // shared width from the routed width. Log it: not a silent guess.
                const int nsh = gi("expert_shared_count", 0);
                if (nsh > 0) {
                    cfg.n_ff_shexp = cfg.n_ff_exp * nsh;
                    logi("[model] shared expert width: %d x expert ff %d = %d "
                         "(no expert_shared_feed_forward_length)", nsh, cfg.n_ff_exp,
                         cfg.n_ff_shexp);
                }
            }
            cfg.n_expert_shared = cfg.n_ff_shexp > 0 ? 1 : 0;
            if (!cfg.n_ff_shexp)
                fail("%s: expert_shared_feed_forward_length missing (shared expert)",
                     arch_.c_str());
        }
    }
    if (caps_.dense_lead) {
        cfg.n_dense_lead = gi("leading_dense_block_count", 0);
        if (cfg.n_dense_lead < 0 || cfg.n_dense_lead > cfg.n_layers)
            fail("Bad leading_dense_block_count=%d (layers %d)", cfg.n_dense_lead, cfg.n_layers);
    }
    if (cfg.sliding_window > 0 || caps_.inkling) {
        // Flint stores the per-layer attention kind as a bool array. The graph
        // reads the same tensors directly; this only validates the metadata so a
        // truncated file fails at load time instead of producing silent garbage.
        // Inkling uses the same array and must always have it.
        const GGUFValue* swp = gguf.find_kv(meta_arch_ + ".attention.sliding_window_pattern");
        const GGUFValue* rpp = gguf.find_kv(meta_arch_ + ".attention.rope_pattern");
        if (swp && swp->type == GGUF_ARRAY && swp->as_a().size() != (size_t)cfg.n_layers)
            fail("%s: sliding_window_pattern has %zu entries, expected %d", arch_.c_str(),
                 swp->as_a().size(), cfg.n_layers);
        if (rpp && rpp->type == GGUF_ARRAY && rpp->as_a().size() != (size_t)cfg.n_layers)
            fail("%s: rope_pattern has %zu entries, expected %d", arch_.c_str(),
                 rpp->as_a().size(), cfg.n_layers);
    }
    if (caps_.shortconv) {
        cfg.shortconv = gi("shortconv.l_cache", 0);
        if (cfg.shortconv < 2) fail("Bad shortconv.l_cache=%d (engine needs >= 2)", cfg.shortconv);
    }
    if (caps_.hybrid) {
        cfg.ssm_inner = gi("ssm.inner_size", 0);
        cfg.ssm_state = gi("ssm.state_size", 0);
        cfg.ssm_dt_rank = gi("ssm.time_step_rank", 0);
        cfg.ssm_group = gi("ssm.group_count", 0);
        cfg.ssm_conv = gi("ssm.conv_kernel", 0);
        if (!cfg.ssm_inner || !cfg.ssm_state || !cfg.ssm_dt_rank || !cfg.ssm_group || !cfg.ssm_conv)
            fail("Bad hybrid SSM metadata (inner=%d state=%d dt_rank=%d group=%d conv=%d)",
                 cfg.ssm_inner, cfg.ssm_state, cfg.ssm_dt_rank, cfg.ssm_group, cfg.ssm_conv);
    }
    if (caps_.qwen4) {
        cfg.hc_count = gi("hyper_connection.count", 0);
        cfg.hc_low_rank = gi("hyper_connection.low_rank", 0);
        if (cfg.hc_count < 2 || cfg.hc_low_rank <= 0)
            fail("qwen4exp: bad hyper-connection metadata (count=%d low_rank=%d)",
                 cfg.hc_count, cfg.hc_low_rank);
        const GGUFValue* pl = gguf.find_kv(meta_arch_ + ".ple.layers");
        if (!pl || pl->type != GGUF_ARRAY || pl->as_a().empty()) {
            // A truncated/debug model may omit PLE; the rest of qwen4exp still runs.
            cfg.ple_layer = -1;
            logi("[model] qwen4exp: no PLE layer in this file");
        } else {
        cfg.ple_layer = (int)pl->as_a()[0].as_i();
        cfg.ple_ngram = gi("ple.ngram_size", 0);
        cfg.ple_heads_per_ngram = gi("ple.heads_per_ngram", 0);
        cfg.ple_conv = gi("ple.conv_kernel", 0);
        cfg.ple_head_dim = gi("embedding_length_per_layer_input", 0);
        cfg.ple_eos = gi("ple.eos_token_id", 0);
        cfg.ple_image = gi("ple.image_token_id", 0);
        cfg.ple_n_heads = (cfg.ple_ngram - 1) * cfg.ple_heads_per_ngram;
        if (cfg.ple_ngram < 2 || cfg.ple_n_heads <= 0 || cfg.ple_conv <= 0 ||
            cfg.ple_head_dim <= 0 || cfg.ple_layer < 0 || cfg.ple_layer >= cfg.n_layers)
            fail("qwen4exp: bad PLE metadata (layer=%d ngram=%d heads=%d conv=%d dim=%d)",
                 cfg.ple_layer, cfg.ple_ngram, cfg.ple_n_heads, cfg.ple_conv, cfg.ple_head_dim);
        auto read_arr = [&](const char* suf, std::vector<int64_t>& out, size_t need) {
            const GGUFValue* v = gguf.find_kv(meta_arch_ + "." + suf);
            if (!v || v->type != GGUF_ARRAY || v->as_a().size() < need)
                fail("qwen4exp: PLE array '%s' missing or short", suf);
            out.resize(need);
            for (size_t i = 0; i < need; i++) out[i] = v->as_a()[i].as_i();
        };
        read_arr("ple.layer_multipliers", cfg.ple_mult, (size_t)cfg.ple_ngram);
        std::vector<int64_t> off, voc;
        read_arr("ple.head_offsets", off, (size_t)cfg.ple_n_heads);
        read_arr("ple.head_vocab_sizes", voc, (size_t)cfg.ple_n_heads);
        cfg.ple_off.resize((size_t)cfg.ple_n_heads);
        cfg.ple_vocab.resize((size_t)cfg.ple_n_heads);
        for (int h = 0; h < cfg.ple_n_heads; h++) {
            cfg.ple_off[(size_t)h] = (uint32_t)off[(size_t)h];
            cfg.ple_vocab[(size_t)h] = (uint32_t)voc[(size_t)h];
        }
        logi("[model] qwen4exp: HC %d streams x %d low-rank, PLE layer %d (%d heads, ngram %d)",
             cfg.hc_count, cfg.hc_low_rank, cfg.ple_layer, cfg.ple_n_heads, cfg.ple_ngram);
        }
    }
    int ink_swa = 0, ink_full = 0; // Inkling-2: attention-kind counts for the load log
    if (caps_.inkling) {
        auto need_kv = [&](const char* suf) -> const GGUFValue& {
            const GGUFValue* v = gguf.find_kv(meta_arch_ + "." + suf);
            if (!v) fail("%s: required metadata '%s' is missing", arch_.c_str(), suf);
            return *v;
        };
        const GGUFValue& swp = need_kv("attention.sliding_window_pattern");
        if (swp.type != GGUF_ARRAY)
            fail("%s: attention.sliding_window_pattern is not an array", arch_.c_str());
        for (const auto& e : swp.as_a()) {
            if (e.as_i()) ink_swa++;
            else ink_full++;
        }
        if (!cfg.sliding_window) fail("%s: attention.sliding_window missing", arch_.c_str());

        cfg.ink.n_rel = (int)need_kv("attention.relative_length").as_i();
        cfg.ink.n_rel_extent = (int)need_kv("attention.relative_extent").as_i();
        cfg.ink.rel_clip = (float)need_kv("attention.relative_clip").as_f();
        cfg.ink.qk_clip = (float)need_kv("attention.qk_clip").as_f();
        cfg.ink.log_scale_alpha = (float)need_kv("attention.log_scale_alpha").as_f();
        cfg.ink.log_scale_floor = (int)need_kv("attention.log_scale_floor").as_i();
        cfg.ink.attn_res_block = (int)need_kv("attn_res.block_size").as_i();
        cfg.ink.loop_start = (int)need_kv("loop.start").as_i();
        cfg.ink.loop_end = (int)need_kv("loop.end").as_i();
        cfg.ink.loop_count = (int)need_kv("loop.count").as_i();
        cfg.ink.loop_gate_rank = (int)need_kv("loop.gate_rank").as_i();
        cfg.ink.loop_varying = need_kv("loop.varying").as_i() != 0;
        cfg.ink.shortconv = (int)need_kv("shortconv.l_cache").as_i();
        cfg.ink.situ_beta = (float)need_kv("activation.situ_beta").as_f();
        cfg.ink.situ_linear_beta = (float)need_kv("activation.situ_linear_beta").as_f();
        cfg.ink.final_logit_softcap = (float)need_kv("final_logit_softcapping").as_f();
        cfg.ink.expert_weights_scale = (float)need_kv("expert_weights_scale").as_f();
        cfg.ink.vocab_padded = (int)need_kv("vocab_size").as_i();
        const int vocab_unpadded = (int)need_kv("vocab_size_unpadded").as_i();

        if (cfg.ink.n_rel <= 0 || cfg.ink.n_rel_extent <= 0 || cfg.ink.rel_clip <= 0 ||
            cfg.ink.qk_clip <= 0 || cfg.ink.log_scale_floor <= 0 ||
            cfg.ink.log_scale_alpha < 0 || cfg.ink.attn_res_block <= 0 ||
            cfg.ink.shortconv < 2 || cfg.ink.situ_beta <= 0 ||
            cfg.ink.situ_linear_beta <= 0 || cfg.ink.final_logit_softcap <= 0 ||
            cfg.ink.expert_weights_scale <= 0)
            fail("%s: bad attention/activation metadata", arch_.c_str());
        if (cfg.ink.loop_start < 0 || cfg.ink.loop_end <= cfg.ink.loop_start ||
            cfg.ink.loop_count < 2 || cfg.ink.loop_gate_rank <= 0)
            fail("%s: bad loop metadata (start=%d end=%d count=%d rank=%d)", arch_.c_str(),
                 cfg.ink.loop_start, cfg.ink.loop_end, cfg.ink.loop_count,
                 cfg.ink.loop_gate_rank);
        if (cfg.ink.loop_varying)
            fail("%s: loop.varying=true is not supported (M1 is fixed-pass; deferred to INK-031)",
                 arch_.c_str());
        if (cfg.ink.loop_end > cfg.n_layers || cfg.ink.loop_start % cfg.ink.attn_res_block ||
            cfg.ink.loop_end % cfg.ink.attn_res_block)
            fail("%s: loop/attn_res misaligned (start=%d end=%d block=%d)", arch_.c_str(),
                 cfg.ink.loop_start, cfg.ink.loop_end, cfg.ink.attn_res_block);
        if (cfg.ink.vocab_padded < vocab_unpadded || vocab_unpadded != tok.n_vocab)
            fail("%s: bad vocab metadata (padded %d, unpadded %d, tokenizer %d)", arch_.c_str(),
                 cfg.ink.vocab_padded, vocab_unpadded, tok.n_vocab);

        // int64_t on purpose: a corrupt loop.count must never wrap the int slot count.
        const int64_t core = (int64_t)cfg.ink.loop_end - cfg.ink.loop_start;
        const int64_t visits = (int64_t)cfg.n_layers + (int64_t)(cfg.ink.loop_count - 1) * core;
        if (visits > kInklingMaxCacheSlots)
            fail("%s: loop needs %lld cache slots, limit is %d (M1 design: 48)", arch_.c_str(),
                 (long long)visits, kInklingMaxCacheSlots);
        cfg.ink.n_layer_visits = (int)visits;
        cfg.ink.n_cache_slots = (int)visits;
        cfg.ink.n_sconv_channels = 2 * cfg.n_kv_heads * cfg.head_dim + 2 * cfg.n_embd;
    }
    if (caps_.qwen4 && cfg.ple_layer >= 0) {
        const GGUFTensor* pt = ple_external_ ? ple_gguf_.find("per_layer_token_embd.weight")
                                             : nullptr;
        const GGUF* src = &ple_gguf_;
        if (!pt || pt->ne.size() < 2) {
            pt = gguf.find("per_layer_token_embd.weight");
            src = &gguf;
        }
        if (!pt || pt->ne.size() < 2)
            fail("qwen4exp: per_layer_token_embd.weight missing (main GGUF and --ple)");
        const size_t be = gguf_type_block_elems(pt->type);
        const size_t bb = gguf_type_block_bytes(pt->type);
        if (!be || !bb || (pt->ne[0] % be))
            fail("qwen4exp: bad PLE embedding type %s", gguf_type_name(pt->type));
        ple_rows_ = pt->ne[1];
        ple_type_ = pt->type;
        ple_row_bytes_ = (pt->ne[0] / be) * bb;
        ple_tok_.clear();
        const uint64_t ple_bytes = ple_rows_ * ple_row_bytes_;
        bool ple_ram = false;
        if (src->streaming) {
            // Split/oversized GGUFs are read through positioned I/O, so there is
            // no mapping to point at: read the whole table once into host RAM.
            try {
                ple_ram_.resize((size_t)ple_bytes);
                src->read_tensor(*pt, 0, ple_ram_.data(), (size_t)ple_bytes);
                ple_table_ = ple_ram_.data();
                ple_ram = true;
                logi("[model] qwen4exp PLE table: %.1f MB read from streaming shard into host RAM",
                     (double)ple_bytes / 1048576.0);
            } catch (const std::bad_alloc&) {
                fail("qwen4exp PLE table: cannot allocate %.1f MB for a streaming shard",
                     (double)ple_bytes / 1048576.0);
            }
        } else {
            ple_table_ = src->tensor_data(*pt);
            const bool force_ple_ram = getenv("AULTRAI_FORCE_PLE_RAM") != nullptr;
            const bool disable_ple_ram = getenv("AULTRAI_PLE_MMAP") != nullptr ||
                                         getenv("AULTRAI_NO_PLE_RAM") != nullptr;
            uint64_t avail_ram = 32ull << 30;
#ifdef _WIN32
            MEMORYSTATUSEX msx{};
            msx.dwLength = sizeof(msx);
            if (GlobalMemoryStatusEx(&msx) && msx.ullAvailPhys > 0)
                avail_ram = (uint64_t)msx.ullAvailPhys;
#else
            if (uint64_t tot = plat::total_ram_bytes(); tot > 0) avail_ram = tot / 2ull;
#endif
            uint64_t max_ple_ram = (avail_ram > (2ull << 30)) ? (avail_ram - (2ull << 30)) : 0ull;
            if (const char* egb = getenv("AULTRAI_PLE_RAM_GB")) {
                const long gb = atol(egb);
                if (gb > 0) max_ple_ram = std::min<uint64_t>(max_ple_ram, (uint64_t)gb << 30);
            }
            ple_ram = !disable_ple_ram && (force_ple_ram || (ple_bytes <= max_ple_ram && ple_bytes <= (24ull << 30)));
            if (ple_ram) {
                try {
                    ple_ram_.resize((size_t)ple_bytes);
                    memcpy(ple_ram_.data(), ple_table_, (size_t)ple_bytes);
                    ple_table_ = ple_ram_.data();
                    if (ple_external_) ple_gguf_.release_data();
                    logi("[model] qwen4exp PLE table: %.1f MB copied to host RAM (no paging)",
                         (double)ple_bytes / 1048576.0);
                } catch (const std::bad_alloc&) {
                    ple_ram_.clear();
                    ple_ram = false;
                    logi("[model] qwen4exp PLE table: %.1f MB RAM copy failed, using mmap",
                         (double)ple_bytes / 1048576.0);
                }
            }
        }
        logi("[model] qwen4exp PLE table: %llu rows x %llu (%s, %.1f MB, row %llu B, %s)",
             (unsigned long long)ple_rows_, (unsigned long long)pt->ne[0],
             gguf_type_name(pt->type), (double)ple_rows_ * ple_row_bytes_ / 1048576.0,
             (unsigned long long)ple_row_bytes_,
             ple_ram && !ple_ram_.empty() ? "host RAM" :
             (ple_external_ ? "external mmap" : "main GGUF"));
    }
    if (caps_.ds41) {
        if (cfg.n_expert > 512)
            fail("deepseek41: expert_count %d exceeds the 512-expert router limit", cfg.n_expert);
        cfg.hc_count = gi("hyper_connection.count", 4);
        cfg.ds41.hc_sinkhorn_iters = gi("hyper_connection.sinkhorn_iterations", 20);
        cfg.ds41.hc_eps = (float)gd("hyper_connection.epsilon", 1e-6);
        cfg.ds41.q_lora_rank = gi("attention.q_lora_rank", 1280);
        cfg.ds41.o_lora_rank = gi("attention.output_lora_rank", 1024);
        cfg.ds41.o_groups = gi("attention.output_group_count", 8);
        cfg.ds41.yarn_factor = (float)gd("rope.scaling.factor", 16.0);
        cfg.ds41.rope_orig_ctx = gi("rope.scaling.original_context_length", 65536);
        cfg.ds41.yarn_beta_fast = (float)gd("rope.scaling.yarn_beta_fast", 32.0);
        cfg.ds41.yarn_beta_slow = (float)gd("rope.scaling.yarn_beta_slow", 1.0);
        cfg.ds41.compress_rope_theta = (float)gd("attention.compress_rope_freq_base", 160000.0);
        cfg.ds41.index_n_heads = gi("attention.indexer.head_count", 32);
        cfg.ds41.index_head_dim = gi("attention.indexer.key_length", 128);
        cfg.ds41.index_topk = gi("attention.indexer.top_k", 512);
        cfg.ds41.candidate_source_layer = gi("attention.indexer.candidate_source_layer", -1);
        cfg.ds41.candidate_topk_blocks = gi("attention.indexer.candidate_top_k_blocks", 2048);
        cfg.ds41.candidate_block_size = gi("attention.indexer.candidate_block_size", 8);
        cfg.ds41.engram_pad_id = gi("engram.pad_token_id", 2);
        auto rd_ints = [&](const char* suf, std::vector<int>& out) {
            if (const GGUFValue* v = gguf.find_kv(arch_ + "." + suf); v && v->type == GGUF_ARRAY) {
                out.resize(v->as_a().size());
                for (size_t i = 0; i < out.size(); i++) out[i] = (int)v->as_a()[i].as_i();
            }
        };
        auto rd_flts = [&](const char* suf, std::vector<float>& out) {
            if (const GGUFValue* v = gguf.find_kv(arch_ + "." + suf); v && v->type == GGUF_ARRAY) {
                out.resize(v->as_a().size());
                for (size_t i = 0; i < out.size(); i++) out[i] = (float)v->as_a()[i].as_f();
            }
        };
        rd_ints("attention.compress_ratios", cfg.ds41.compress_ratios);
        rd_ints("attention.kv_source_layers", cfg.ds41.kv_source_layers);
        rd_ints("attention.indexer.source_layers", cfg.ds41.index_source_layers);
        rd_ints("ple.layers", cfg.ds41.ple_layers);
        rd_flts("swiglu_clamp_exp", cfg.ds41.swiglu_clamp_exp);
        rd_flts("swiglu_clamp_shexp", cfg.ds41.swiglu_clamp_shexp);
        if (const GGUFValue* tm = gguf.find_kv(arch_ + ".engram.token_map"); tm && tm->type == GGUF_ARRAY) {
            cfg.ds41.engram_token_map.resize(tm->as_a().size());
            for (size_t i = 0; i < tm->as_a().size(); i++)
                cfg.ds41.engram_token_map[i] = (int32_t)tm->as_a()[i].as_i();
        }
        cfg.ple_ngram = gi("ple.ngram_size", 4);
        cfg.ple_heads_per_ngram = gi("ple.heads_per_ngram", 8);
        cfg.ple_head_dim = gi("embedding_length_per_layer_input", 256);
        cfg.ple_n_heads = (cfg.ple_ngram - 1) * cfg.ple_heads_per_ngram;
        const size_t n_el = cfg.ds41.ple_layers.size();
        if (const GGUFValue* mv = gguf.find_kv(arch_ + ".ple.layer_multipliers"); mv && mv->type == GGUF_ARRAY) {
            cfg.ple_mult.resize(mv->as_a().size());
            for (size_t i = 0; i < mv->as_a().size(); i++) cfg.ple_mult[i] = mv->as_a()[i].as_i();
        }
        if (const GGUFValue* ov = gguf.find_kv(arch_ + ".ple.head_offsets"); ov && ov->type == GGUF_ARRAY) {
            cfg.ple_off.resize(ov->as_a().size());
            for (size_t i = 0; i < ov->as_a().size(); i++) cfg.ple_off[i] = (uint32_t)ov->as_a()[i].as_i();
        }
        if (const GGUFValue* vv = gguf.find_kv(arch_ + ".ple.head_vocab_sizes"); vv && vv->type == GGUF_ARRAY) {
            cfg.ple_vocab.resize(vv->as_a().size());
            for (size_t i = 0; i < vv->as_a().size(); i++) cfg.ple_vocab[i] = (uint32_t)vv->as_a()[i].as_i();
        }
        logi("[model] deepseek41: mHC %d streams (Sinkhorn %d), MLA q_lora=%d o_lora=%dx%d, "
             "CSA2 kv_src=%zu idx_src=%zu top-%d, Engram %zu layers (%zu heads/layer)",
             cfg.hc_count, cfg.ds41.hc_sinkhorn_iters, cfg.ds41.q_lora_rank, cfg.ds41.o_groups,
             cfg.ds41.o_lora_rank, cfg.ds41.kv_source_layers.size(),
             cfg.ds41.index_source_layers.size(), cfg.ds41.index_topk,
             n_el, (size_t)cfg.ple_n_heads);
    }
    if (!cfg.n_layers || !cfg.n_embd || !cfg.n_heads || !cfg.head_dim || !cfg.n_kv_heads)
        fail("Bad %s metadata", arch_.c_str());
    if (cfg.head_dim != 64 && cfg.head_dim != 128 && cfg.head_dim != 256 && cfg.head_dim != 512)
        fail("Unsupported head_dim=%d (engine supports 64, 128 and 256)", cfg.head_dim);
    if (cfg.n_heads % cfg.n_kv_heads)
        fail("attention.head_count %d is not a multiple of head_count_kv %d", cfg.n_heads,
             cfg.n_kv_heads);
    if (!caps_.no_rope && (cfg.n_rot <= 0 || cfg.n_rot > cfg.head_dim || (cfg.n_rot & 1)))
        fail("Bad rope.dimension_count=%d (head_dim %d)", cfg.n_rot, cfg.head_dim);

    if (caps_.hy3) {
        const int gating = gi("expert_gating_func", 2);
        if (gating != 2)
            fail("hy_v3: expert_gating_func=%d (engine supports 2 = sigmoid + bias)", gating);
        const int v_len = gi("attention.value_length", cfg.head_dim);
        if (v_len != cfg.head_dim)
            fail("hy_v3: attention.value_length=%d differs from attention.key_length=%d "
                 "(the engine has one V width per KV head)", v_len, cfg.head_dim);
        if (cfg.n_layers_all != cfg.n_layers)
            fail("hy_v3: nextn/MTP block is not supported yet (%d trunk + %d nextn layers)",
                 cfg.n_layers, cfg.n_layers_all - cfg.n_layers);
    }

    // layer kinds come from the tensors themselves, not from a "every 4th" rule
    kind_.assign((size_t)cfg.n_layers, LayerKind::ATTN);
    moe_.assign((size_t)cfg.n_layers, 0);
    int n_attn = 0, n_ssm = 0, n_conv = 0, n_moe_eff = 0;
    for (int i = 0; i < cfg.n_layers; i++) {
        std::string p = "blk." + std::to_string(i) + ".";
        bool has_attn = gguf.find(p + "attn_q.weight") != nullptr || gguf.find(p + "attn_q_a.weight") != nullptr;
        bool has_ssm = gguf.find(p + "ssm_out.weight") != nullptr;
        bool has_conv = gguf.find(p + "shortconv.in_proj.weight") != nullptr;
        const int kinds = (int)has_attn + (int)has_ssm + (int)has_conv;
        if (kinds != 1)
            fail("layer %d: cannot classify (attn_q=%d ssm_out=%d shortconv=%d)", i, (int)has_attn,
                 (int)has_ssm, (int)has_conv);
        kind_[(size_t)i] = has_attn ? LayerKind::ATTN
                           : has_conv ? LayerKind::CONV
                                      : LayerKind::SSM;
        (has_attn ? n_attn : has_conv ? n_conv : n_ssm)++;
        moe_[(size_t)i] = (gguf.find(p + "ffn_gate_exps.weight") != nullptr ||
                           (caps_.fused_gate_up &&
                            gguf.find(p + "ffn_gate_up_exps.weight") != nullptr))
                              ? 1
                              : 0;
        n_moe_eff += moe_[(size_t)i];
    }
    if (caps_.shortconv && !n_conv) fail("%s: no shortconv layers found", arch_.c_str());
    if (caps_.moe && !n_moe_eff) fail("MoE arch but no ffn_gate_exps/ffn_gate_up_exps tensors");
    if (caps_.dense_lead && n_moe_eff != cfg.n_layers - cfg.n_dense_lead)
        fail("leading_dense_block_count=%d does not match the tensor layout (%d MoE layers)",
             cfg.n_dense_lead, n_moe_eff);
    if (caps_.hy3) {
        int n_dense = 0;
        for (int i = 0; i < cfg.n_layers; i++) n_dense += moe_[(size_t)i] ? 0 : 1;
        if (n_dense != 1 || moe_[0] != 0)
            fail("hy_v3: expected exactly one dense lead block at layer 0 (found %d dense, "
                 "block 0 is %s)", n_dense, moe_[0] ? "MoE" : "dense");
    }
    if (arch_ == "minicpm5_dense" || arch_ == "llama_dense") {
        // Sliding-window attention (Mistral-style llama files) is not
        // implemented: refuse it here with a clear reason instead of silently
        // running full attention on a file trained with a window.
        if (cfg.sliding_window > 0)
            fail("%s: llama.attention.sliding_window=%d (sliding-window attention) is not supported",
                 arch_.c_str(), cfg.sliding_window);
        // Generic llama files may carry an explicit QK scale; honour it like
        // granite's (absent KV or 0 keeps the 1/sqrt(head_dim) default).
        if (gguf.find_kv(meta_arch_ + ".attention.scale")) {
            cfg.attn_scale = (float)gd("attention.scale", 0.0);
            if (cfg.attn_scale < 0.0f)
                fail("%s: bad attention.scale=%g", arch_.c_str(), (double)cfg.attn_scale);
            logi("[model] %s: attention.scale %.7g from GGUF", arch_.c_str(),
                 (double)cfg.attn_scale);
        }
        // The dense rows have no MoE and no gated-attention path: refuse a file
        // carrying those tensors instead of silently ignoring them (the
        // repack would otherwise fail later with a confusing missing tensor,
        // or worse, skip a projection the graph expects to be absent).
        if (n_moe_eff)
            fail("%s: %d layer(s) carry ffn_gate_exps tensors (MoE not supported here)",
                 arch_.c_str(), n_moe_eff);
        for (int i = 0; i < cfg.n_layers; i++)
            if (gguf.find("blk." + std::to_string(i) + ".attn_gate.weight"))
                fail("%s: layer %d carries attn_gate.weight (gated attention not supported here)",
                     arch_.c_str(), i);
    }
    if (arch_ == "qwen2") {
        // Dense-only row: refuse shapes this path cannot run instead of
        // silently dropping tensors (MoE, SWA, MTP, q/k norms).
        if (n_moe_eff)
            fail("qwen2: %d layer(s) carry ffn_gate_exps tensors (qwen2moe is not supported)",
                 n_moe_eff);
        if (cfg.sliding_window > 0)
            fail("qwen2: sliding_window=%d is not supported (full attention only)",
                 cfg.sliding_window);
        if (cfg.n_layers_all != cfg.n_layers)
            fail("qwen2: nextn_predict_layers=%d (MTP block) is not supported",
                 cfg.n_layers_all - cfg.n_layers);
        const int q_rows = cfg.n_heads * cfg.head_dim;
        const int kv_rows = cfg.n_kv_heads * cfg.head_dim;
        for (int i = 0; i < cfg.n_layers; i++) {
            const std::string p = "blk." + std::to_string(i) + ".";
            if (gguf.find(p + "attn_q_norm.weight") || gguf.find(p + "attn_k_norm.weight"))
                fail("qwen2: layer %d carries attn_q/k_norm tensors (not part of qwen2 dense)", i);
            if (gguf.find(p + "attn_gate.weight"))
                fail("qwen2: layer %d carries attn_gate.weight (gated attention not supported here)", i);
            // The biases are part of the math: require all three per layer
            // (a missing one would silently change every logit).
            const struct { const char* suf; int n; } biases[] = {
                {"attn_q.bias", q_rows}, {"attn_k.bias", kv_rows}, {"attn_v.bias", kv_rows}};
            for (const auto& b : biases) {
                const GGUFTensor* t = gguf.find(p + b.suf);
                if (!t)
                    fail("qwen2: layer %d is missing %s%s (qkv biases are required)",
                         i, p.c_str(), b.suf);
                if ((int)t->n_elements != b.n)
                    fail("qwen2: tensor %s%s has %llu elements, expected %d", p.c_str(), b.suf,
                         (unsigned long long)t->n_elements, b.n);
            }
        }
    }
    if (cfg.n_expert)
        logi("[model] MoE: %d experts, top-%d, expert ff %d%s, routed scale %.4f", cfg.n_expert,
             cfg.n_expert_used, cfg.n_ff_exp, cfg.n_expert_shared ? " + shared expert" : "",
             cfg.expert_weights_scale);
    logi("[model] %s arch: %d layers (%d attn, %d ssm, %d conv, %d moe)%s | embd %d ff %d heads %d/%d "
         "hd %d rope %d",
         arch_.c_str(), cfg.n_layers, n_attn, n_ssm, n_conv, n_moe_eff,
         cfg.n_layers_all != cfg.n_layers ? " + MTP" : "", cfg.n_embd, cfg.n_ff, cfg.n_heads,
         cfg.n_kv_heads, cfg.head_dim, cfg.n_rot);
    if (arch_ == "granite")
        logi("[model] granite: attn_scale %.7g | emb %.4g res %.4g logit %.4g",
             (double)cfg.attn_scale, (double)cfg.emb_scale, (double)cfg.res_scale,
             (double)cfg.logit_scale);
    if (caps_.hy3) {
        int dense_lead = 0;
        while (dense_lead < cfg.n_layers && !moe_[(size_t)dense_lead]) dense_lead++;
        logi("[model] hy_v3: %d experts, top-%d, scale %.4f | shared ff %d | dense lead %d",
             cfg.n_expert, cfg.n_expert_used, (double)cfg.expert_weights_scale,
             cfg.n_ff_shexp, dense_lead);
    }
    if (caps_.inkling)
        logi("[model] inkling: loop %d..%d x%d rank %d%s | %d SWA / %d full | vocab %d "
             "(padded %d) softcap %.1f | %d visits, %d cache slots",
             cfg.ink.loop_start, cfg.ink.loop_end, cfg.ink.loop_count, cfg.ink.loop_gate_rank,
             cfg.ink.loop_varying ? " varying" : "", ink_swa, ink_full, cfg.n_vocab,
             cfg.ink.vocab_padded, cfg.ink.final_logit_softcap, cfg.ink.n_layer_visits,
             cfg.ink.n_cache_slots);
    if (n_ssm && (n_attn == 0 || cfg.ssm_inner <= 0))
        fail("model has SSM layers but incomplete hybrid (SSM) metadata");
}

} // namespace aul
