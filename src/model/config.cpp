// Architecture table + config load from GGUF metadata.
#include "model.h"
#include "model/internal.h"
#include <algorithm>
#include <cstring>

namespace aul {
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
};

static const ArchDesc kArchs[] = {
    {"qwen3", false, false, false, false, false, false, false, false, false},
    {"qwen35", true, false, false, false, false, false, false, false, false},
    {"qwen3moe", false, true, false, false, false, false, false, false, false},
    {"qwen3next", true, true, true, true, true, false, false, false, false},
    // Ornith-1.5 / Qwen3.5-MoE: same layer shapes as qwen3next (hybrid SSM +
    // attention + shared expert) but alpha/beta are separate tensors like qwen35
    {"qwen35moe", true, true, true, false, false, false, false, false, false},
    // LFM2.5 (LiquidAI): shortconv layers mixed with full attention, dense FFN in
    // the first `leading_dense_block_count` layers, sigmoid MoE routing with an
    // expert-selection bias, head_dim 64.
    {"lfm2moe", false, true, false, false, false, true, true, true, false},
    // Flint (Recursive): 2 dense + 47 MoE layers, 256 routed experts (top-6) plus
    // one ungated 1024-wide shared FFN. Sliding attention layers use RoPE with a
    // 513-token window; the full-attention layers have no positional encoding
    // (rope_pattern == 0) and use learned attention sinks.
    {"flint", false, true, true, false, false, false, true, true, true, false},
    // Qwen3.8-Flash-Next / Qwen4-Exp (`qwen4exp`): hybrid GDN + full attention,
    // hyper-connections (4 residual streams), PLE n-gram embeddings, fused
    // qkv+gate and beta+alpha tensors, sigmoid SSM output gate.
    {"qwen4exp", true, true, true, false, false, false, false, false, false, true},
};

static const ArchDesc* find_arch(const std::string& name) {
    for (const auto& a : kArchs)
        if (name == a.name) return &a;
    return nullptr;
}

bool engine_supports_arch(const std::string& name) { return find_arch(name) != nullptr; }

std::string engine_arch_list() {
    std::string all;
    for (const auto& a : kArchs) all += std::string(all.empty() ? "" : ", ") + a.name;
    return all;
}

void Engine::load_config() {
    arch_ = gguf.get<std::string>("general.architecture", "");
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
    caps_.q6k_gemm = true; // gemm_q6k.comp handles the 208 B native layout
    if (getenv("AULTRAI_SSM_NO_REPEAT")) caps_.ssm_qk_repeat = false;
    // all metadata is prefixed with the architecture name
    auto gi = [&](const char* suf, int64_t def) { return (int)gguf.get<int64_t>(arch_ + "." + suf, def); };
    auto gd = [&](const char* suf, double def) { return gguf.get<double>(arch_ + "." + suf, def); };
    cfg.n_layers_all = gi("block_count", 0);
    // qwen35 stores the optional MTP block(s) after the trunk; they are not part of
    // the main forward pass (kept out for now, see README 6.21)
    int nextn = gi("nextn_predict_layers", 0);
    cfg.n_layers = cfg.n_layers_all - nextn;
    cfg.n_embd = gi("embedding_length", 0);
    cfg.n_ff = gi("feed_forward_length", 0);
    if (cfg.n_ff <= 0) cfg.n_ff = 1; // pure-MoE models omit it; 0 would alias GU/UP/Q

    cfg.n_heads = gi("attention.head_count", 0);
    cfg.n_kv_heads = gi("attention.head_count_kv", 0);
    // LFM2 stores head_count_kv as a per-layer array (0 for conv layers, 8 for
    // attention layers). The engine uses one KV-head count for every attention
    // layer, so take the maximum and verify consistency below.
    if (const GGUFValue* v = gguf.find_kv(arch_ + ".attention.head_count_kv");
        v && v->type == GGUF_ARRAY) {
        int mx = 0;
        for (const auto& e : v->as_a()) mx = std::max(mx, (int)e.as_i());
        cfg.n_kv_heads = mx;
        for (int i = 0; i < (int)v->as_a().size() && i < cfg.n_layers; i++) {
            const int kv = (int)v->as_a()[(size_t)i].as_i();
            if (kv && kv != cfg.n_kv_heads)
                fail("layer %d: mixed attention.head_count_kv (%d vs %d)", i, kv, cfg.n_kv_heads);
        }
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
    cfg.rms_eps = (float)gd("attention.layer_norm_rms_epsilon", 1e-6);
    cfg.rope_theta = (float)gd("rope.freq_base", 1000000.0);
    cfg.sliding_window = gi("attention.sliding_window", 0);
    cfg.n_vocab = tok.n_vocab;
    n_vocab_ = tok.n_vocab;
    if (caps_.moe) {
        cfg.n_expert = gi("expert_count", 0);
        cfg.n_expert_used = gi("expert_used_count", 0);
        cfg.n_ff_exp = gi("expert_feed_forward_length", 0);
        if (!cfg.n_expert || !cfg.n_expert_used || !cfg.n_ff_exp || cfg.n_expert_used > 16)
            fail("Bad MoE expert metadata (n=%d used=%d ff=%d, engine supports k<=16)",
                 cfg.n_expert, cfg.n_expert_used, cfg.n_ff_exp);
        if (caps_.shared_expert) {
            cfg.n_ff_shexp = gi("expert_shared_feed_forward_length", 0);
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
    if (cfg.sliding_window > 0) {
        // Flint stores the per-layer attention kind as a bool array. The graph
        // reads the same tensors directly; this only validates the metadata so a
        // truncated file fails at load time instead of producing silent garbage.
        const GGUFValue* swp = gguf.find_kv(arch_ + ".attention.sliding_window_pattern");
        const GGUFValue* rpp = gguf.find_kv(arch_ + ".attention.rope_pattern");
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
        const GGUFValue* pl = gguf.find_kv(arch_ + ".ple.layers");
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
            const GGUFValue* v = gguf.find_kv(arch_ + "." + suf);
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
    if (caps_.qwen4 && cfg.ple_layer >= 0) {
        const GGUFTensor* pt = gguf.find("per_layer_token_embd.weight");
        if (!pt || pt->ne.size() < 2)
            fail("qwen4exp: per_layer_token_embd.weight missing");
        const size_t be = ggml_type_block_elems(pt->type);
        const size_t bb = ggml_type_block_bytes(pt->type);
        if (!be || !bb || (pt->ne[0] % be))
            fail("qwen4exp: bad PLE embedding type %s", ggml_type_name(pt->type));
        ple_table_ = gguf.tensor_data(*pt);
        ple_rows_ = pt->ne[1];
        ple_type_ = pt->type;
        ple_row_bytes_ = (pt->ne[0] / be) * bb;
        ple_tok_.clear();
        logi("[model] qwen4exp PLE table: %llu rows x %llu (%s, %.1f MB, row %llu B)",
             (unsigned long long)ple_rows_, (unsigned long long)pt->ne[0],
             ggml_type_name(pt->type), (double)ple_rows_ * ple_row_bytes_ / 1048576.0,
             (unsigned long long)ple_row_bytes_);
    }
    if (!cfg.n_layers || !cfg.n_embd || !cfg.n_heads || !cfg.head_dim || !cfg.n_kv_heads)
        fail("Bad %s metadata", arch_.c_str());
    if (cfg.head_dim != 64 && cfg.head_dim != 128 && cfg.head_dim != 256)
        fail("Unsupported head_dim=%d (engine supports 64, 128 and 256)", cfg.head_dim);
    if (cfg.n_heads % cfg.n_kv_heads)
        fail("attention.head_count %d is not a multiple of head_count_kv %d", cfg.n_heads,
             cfg.n_kv_heads);
    if (cfg.n_rot <= 0 || cfg.n_rot > cfg.head_dim || (cfg.n_rot & 1))
        fail("Bad rope.dimension_count=%d (head_dim %d)", cfg.n_rot, cfg.head_dim);

    // layer kinds come from the tensors themselves, not from a "every 4th" rule
    kind_.assign((size_t)cfg.n_layers, LayerKind::ATTN);
    moe_.assign((size_t)cfg.n_layers, 0);
    int n_attn = 0, n_ssm = 0, n_conv = 0, n_moe_eff = 0;
    for (int i = 0; i < cfg.n_layers; i++) {
        std::string p = "blk." + std::to_string(i) + ".";
        bool has_attn = gguf.find(p + "attn_q.weight") != nullptr;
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
        moe_[(size_t)i] = gguf.find(p + "ffn_gate_exps.weight") != nullptr ? 1 : 0;
        n_moe_eff += moe_[(size_t)i];
    }
    if (caps_.shortconv && !n_conv) fail("lfm2moe: no shortconv layers found");
    if (caps_.moe && !n_moe_eff) fail("MoE arch but no ffn_gate_exps tensors");
    if (caps_.dense_lead && n_moe_eff != cfg.n_layers - cfg.n_dense_lead)
        fail("leading_dense_block_count=%d does not match the tensor layout (%d MoE layers)",
             cfg.n_dense_lead, n_moe_eff);
    if (cfg.n_expert)
        logi("[model] MoE: %d experts, top-%d, expert ff %d%s", cfg.n_expert, cfg.n_expert_used,
             cfg.n_ff_exp, cfg.n_expert_shared ? " + shared expert" : "");
    logi("[model] %s arch: %d layers (%d attn, %d ssm, %d conv, %d moe)%s | embd %d ff %d heads %d/%d "
         "hd %d rope %d",
         arch_.c_str(), cfg.n_layers, n_attn, n_ssm, n_conv, n_moe_eff,
         cfg.n_layers_all != cfg.n_layers ? " + MTP" : "", cfg.n_embd, cfg.n_ff, cfg.n_heads,
         cfg.n_kv_heads, cfg.head_dim, cfg.n_rot);
    if (n_ssm && (n_attn == 0 || cfg.ssm_inner <= 0))
        fail("model has SSM layers but incomplete hybrid (SSM) metadata");
}

} // namespace aul
