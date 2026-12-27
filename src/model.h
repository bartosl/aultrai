// Qwen3 inference engine on Vulkan compute.
#pragma once
#include "common.h"
#include "model/internal.h"
#include "model/ds41_streamer.h"
#include "gguf.h"
#include "model/dspark_ctx.h"
#include "model/dspark_graph.h"
#include "model/sampling_defaults.h"
#include "model/vision.h"
#include "tokenizer.h"
#include "vk/vk_ctx.h"
#include "platform.h"
#include <atomic>
#include <functional>
#include <thread>
#include <unordered_map>
#include <vector>
#include <memory>

namespace aul {

struct GenStats {
    double prefill_ms = 0, decode_ms = 0, ttft_ms = 0;
    int prefill_tokens = 0, decode_tokens = 0;
    int ctx_saved_tokens = 0;
    uint64_t ctx_saved_bytes = 0;
    int kv_pos = 0;
    double gpu_ms = 0;
    // MTP speculative decoding: drafts accepted / drafts generated tells the real
    // speedup story (tokens per trunk pass = 2 + accepted/drafts - rejected).
    int spec_rounds = 0, spec_drafts = 0, spec_accepted = 0;
};

// One source of truth for "which architectures can this engine load": the model
// picker in server.cpp used a hardcoded copy and silently marked qwen35moe as
// unsupported even though the engine runs it.
bool engine_supports_arch(const std::string& name);
// GGUF-aware form: generic `llama` support is gated on a known tokenizer
// pre - "minicpm5" (MiniCPM5 dense, internal arch "minicpm5_dense") or the
// llama3 BPE family "llama-bpe"/"llama3"/"llama-v3" (internal arch
// "llama_dense", e.g. DeepSeek-R1-Distill-Llama, Llama 3.x); every other
// llama GGUF (unknown pre, sliding-window attention) stays unsupported.
// `qwen2` is supported only with a Qwen2-family tokenizer pre ("qwen2",
// "gpt2", or the R1-distill "deepseek-r1-qwen"); `qwen2moe` stays unsupported.
bool engine_supports_arch(const std::string& name, const std::string& pre);
std::string engine_arch_list(); // "qwen3, qwen35, qwen3moe, qwen3next, qwen35moe"

class NodeSampler; // NODE-SAMPLES capture (model/node_samples.cpp)

// One decoded image for /v1/chat/completions (RGB, 8 bit, interleaved).
struct ImageInput {
    int width = 0, height = 0;
    std::vector<uint8_t> rgb;
};

class Engine {
    friend void repack_ds41_weights(Engine&);
public:
    struct Options {
        std::string model;
        int ctx = 16384; // 0 = auto: largest KV that fits the memory budget (see weights.cpp)
        bool validation = false;
        bool verbose = true;
        bool profile = false;
        bool nobarrier = false;
        int layers = 0; // 0 = all (debug)
        int prefill_chunk = 512; // tokens per batched GEMM pass (<= kPrefillMax; 512 measured +6% pp512, cap bug fixed 2026-10-30)
        // Per-submission prefill work budget: a full kPrefillMax-row chunk is
        // allowed while its KV span is <= this; past it the chunk shrinks so
        // rows*span stays under kPrefillMax*span. Keeps one submission bounded
        // (the O(position) attention in attn_prefill3). 2048 leaves pp<=2048
        // chunking untouched.
        int prefill_kv_span = 131072;
        bool native_q4k = true; // keep Q4_K weights 4-bit (dp4a); --no-native-q4k dequantizes to Q8_0
        bool keep_gguf = false; // keep the mmap (needed by --selftest's CPU reference)
        // Optional external n-gram/PLE GGUF: split models ship the table as the
        // second shard; mmap it and read the touched rows per token instead of
        // merging it into the main file.
        std::string ple_path;
        // Vision projector sidecar (--mmproj). Empty = auto-discover mmproj-*.gguf
        // next to the text model (qwen4exp only; AULTRAI_NO_AUTO_MMPROJ disables).
        std::string mmproj;
        // MTP (nextn) speculative decoding, reference style: the model's own MTP
        // block drafts mtp_n tokens and one batched trunk pass verifies them.
        // Greedy output is token-for-token identical to the non-MTP path (verified
        // 96 tokens at n=1 and n=2). On qwen4exp/780M it is a win when the PLE
        // table lives in host RAM (the default): 27.0 t/s at mtp_n=1 and 23.4 at 2
        // vs 20.0 without. On by default; models without a nextn block simply log
        // one line and decode normally (see Engine::init).
        bool mtp = true;
        int mtp_n = 1;          // draft tokens per round (1..kMaxDraft)
        // Janas-style big-model mode: keep the packed weights on disk (mmap'd
        // cache next to the .gguf, imported into Vulkan as host memory) and let
        // the page cache hold only `weight_cache_gb` of them. 0 = half of RAM.
        bool stream_weights = false;
        int weight_cache_gb = 0;
        // Let the engine choose: if the packed weights + buffers fit the budget,
        // load normally; if not, keep them on disk and stream. The UI sends this.
        bool auto_memory = false;
        // DSpark draft GGUF (--draft). Only a minicpm5_moe target is accepted;
        // empty = no draft, no capture buffers, no extra dispatches (L2 of
        // MCP5-P0). P4.2 captures the target hidden states only.
        std::string draft;
        bool draft_explicit = false; // true only for CLI --draft; UI/API draft is a soft hint
    };

    static constexpr int kPrefillMax = 512;
    static constexpr int kMaxDraft = 4; // rows in the verify graph are kMaxDraft + 1

    // Benchmark mode: keep generating past EOG so `--bench -n N` really measures
    // N tokens. The reference benchmark ignores EOS too; without this a short
    // answer ends the run after ~100 tokens and the number is meaningless.
    bool ignore_eog = false;

    void init(const Options& opt);
    void shutdown();
    // Big-model mode: keep the process working set under the RAM budget by
    // trimming evictable (mapped weight) pages. No-op when the guard is off.
    void trim_memory(int force = 0);
#ifdef _WIN32
    bool trim_should_stop() const { return trim_stop_ != 0; }
#else
    bool trim_should_stop() const { return trim_stop_.load(std::memory_order_relaxed); }
#endif

    // Teacher-forcing style token ingestion (used for prompt).
    void ingest(int32_t token, bool need_logits = true);
    // Batched prefill: consumes the whole token vector with GEMMs (chunked).
    void prefill(const std::vector<int32_t>& tokens, bool need_logits = true);
    void mtp_draft(int32_t tok_emb, int n_drafts, int32_t* out, int h_row = 0);
    uint32_t* dyn_ptr() { return (uint32_t*)dyn_.ptr; }
    uint32_t position() const { return pos_; }
    std::string tok_str(int32_t id) const { return tok.token_str(id); }
    void mtp_ingest(const std::vector<int32_t>& toks, uint32_t pos0, int h_row = 0);
    // True when the loaded file has a nextn/MTP block and it survived the layer
    // load: i.e. speculation is actually active (requested + available).
    bool mtp_active() const { return mtp_on_; }
    // True when the file has an MTP/nextn block, even if speculation is off.
    // Its KV/h state is primed during prefill, so prefix reuse is gated off.
    bool has_mtp_block() const { return has_mtp_; }
    // True when a DSpark draft block is attached (--draft). Prefix KV reuse is
    // gated off because the draft's captured state is primed during prefill.
    bool draft_active() const { return dspark_ != nullptr; }
    // Architecture name from the GGUF metadata (e.g. "minicpm5_moe").
    const std::string& arch() const { return arch_; }
    // True when a vision projector sidecar loaded successfully.
    bool vision_ready() const { return vision_ && vision_->ready(); }
    // Advertised capability: projector loaded AND its graph actually ran.
    bool vision_capable() const {
        return vision_ && vision_->ready() && vision_->graph_ready() && vision_->ran_ok();
    }
    int vision_tokens() const { return vision_ ? vision_->config().tokens : 0; }
    Vision* vision() { return vision_.get(); }
    // Expand one <|image_pad|> per image into 576 decoder tokens, encode the
    // images now (prefill-time cost) and remember the per-token mRoPE positions.
    bool prepare_image_prompt(std::vector<int32_t>& ids, const std::vector<ImageInput>& images,
                              std::string& err);
    void clear_image_prompt();
    bool image_prompt_active() const { return prompt_mrope_; }
    // Draft logits of the most recent mtp_draft() step (diagnostics: rank of the real token)
    const float* mtp_draft_logits() const { return (const float*)act_.ptr + act_off_.MTP_LOGITS; }

    void build_spec_graph();
    // One MTP speculative round: draft n tokens with the nextn block, verify them with
    // a single batched trunk pass and accept with the reference sample-and-match, i.e. the
    // target's own sampler decides every row - so this is correct at any temperature.
    // Returns the number of tokens written to out[]; *next_tok is the pending token for
    // the following round (already sampled from the target, not yet fed to the trunk).
    int spec_round(int32_t tok, float temp, int top_k, float top_p, uint64_t& rng, int n_draft,
                   int32_t* out, int32_t* next_tok);
    // Sample one token from an arbitrary row of logits (the shared sampler, so the
    // verify pass and the plain decode loop can never disagree).
    int32_t sample_row(const float* lg, float temp, int top_k, float top_p, uint64_t& rng);
    VkCommandBuffer cmd_head2_ = VK_NULL_HANDLE;
    VkCommandBuffer cmd_verify_ = VK_NULL_HANDLE;
    // Sample next token from the logits produced by the last ingest().
    int32_t sample(float temp, int top_k, float top_p, uint64_t& rng);
    // Reasoning budget: force the next sampled token(s), e.g. the think-close
    // sequence. Consumed in order by sample(); the token still goes through the
    // normal ingest path, so KV/state updates are exactly the plain decode ones.
    void set_forced_token(int32_t t) { forced_.push_back(t); }
    bool forced_token_pending() const { return !forced_.empty(); }
    // reference-style repetition penalty over `recent`, plus the presence /
    // frequency penalties over `counts`, applied in place to one row of logits.
    // Shared by the plain and the speculative sampler so the two paths can never
    // disagree. Neutral values leave the row untouched.
    static void apply_penalties(float* lg, int n_vocab, const std::vector<int32_t>& recent,
                                float pen, const PenaltyCounts& counts, float presence,
                                float frequency);
    // Track the tokens the penalty window has already seen. The speculative path emits
    // several tokens per round, so it maintains this itself.
    void push_recent(int32_t id) {
        if (id < 0 || tok.is_eog(id) || id == think_close_id_) return;
        recent_.push_back(id);
        if (recent_.size() > 64) recent_.erase(recent_.begin());
        if (presence_penalty_ != 0.0f || frequency_penalty_ != 0.0f) penalty_counts_[id]++;
    }
    float repeat_penalty_ = 1.0f;          // OFF by default: our windowed apply (recent_ 64)
                                           // at 1.1 destroys short answers (Mie...) -
                                           // measured 2026-10-30; AULTRAI_REPEAT_PENALTY to tune
    float presence_penalty_ = 0.0f;        // per request, 0 = off
    float frequency_penalty_ = 0.0f;       // per request, 0 = off
    std::vector<int32_t> recent_;          // last N sampled tokens
    std::vector<int32_t> forced_;          // set_forced_token queue (reasoning budget)
    PenaltyCounts penalty_counts_;         // generated token counts for presence/frequency penalties
    int32_t think_close_id_ = -1;          // cached </think> id (never penalized)
    int32_t argmax_last();

    void reset();

    std::vector<int32_t> generate(const std::vector<int32_t>& prompt, int n_predict,
                                  float temp, int top_k, float top_p, uint64_t seed,
                                  const std::function<void(int32_t, bool)>& on_token,
                                  const std::function<bool()>& should_stop = nullptr,
                                  float presence = 0.0f, float frequency = 0.0f,
                                  float repetition = -1.0f, uint32_t resume_from = 0,
                                  const std::string& context_ckpt_path = std::string(),
                                  bool save_context = true);
    // Persistent per-conversation context checkpoint (standard KV + optional recurrent state).
    bool context_checkpoint_save_generic(const std::string& path,
                                         const std::vector<int32_t>& ids,
                                         uint64_t* out_bytes = nullptr,
                                         std::string* err = nullptr);
    bool context_checkpoint_load_generic(const std::string& path,
                                         const std::vector<int32_t>& prompt,
                                         uint32_t* out_len = nullptr,
                                         uint64_t* out_bytes = nullptr,
                                         std::string* err = nullptr);
    // In-RAM multi-slot prefix cache (standard KV + optional recurrent state).
    struct PrefixSlot {
        bool valid = false;
        bool is_anchor = false;
        uint64_t stamp = 0;
        uint64_t img_sig = 0;
        uint32_t rope_pos = 0;
        std::vector<int32_t> ids;
        std::vector<int32_t> ple_tok;
        std::vector<uint8_t> ssm_state;
        std::vector<uint8_t> ssm_conv;
        std::vector<uint8_t> act_ple;
        std::vector<uint8_t> act_sc;
        std::vector<uint8_t> ple_hist_buf;
        std::vector<uint8_t> mtp_h;
        std::vector<uint8_t> kv_k; // anchor-only RAM backup: [kv_slots][n_kv_heads][n][hd]
        std::vector<uint8_t> kv_v;
        uint32_t kv_slots = 0;
        uint32_t kv_row_bytes = 0;
    };
    std::vector<PrefixSlot> prefix_slots_;
    std::vector<int32_t> live_kv_ids_;
    std::vector<uint64_t> live_kv_img_;
    uint64_t prefix_tick_ = 0;
    bool in_generate_reset_ = false;
    void rebuild_ple_tok(const std::vector<int32_t>& ids);
    void live_kv_record(uint32_t p0, const int32_t* ids, const uint64_t* img_tags, size_t n);
    std::vector<uint64_t> prefix_build_img_tags(size_t prompt_len) const;
    static uint64_t prefix_img_sig(const std::vector<uint64_t>& tags, size_t len);
    uint32_t prefix_find_anchor_len(const std::vector<int32_t>& prompt) const;
    uint32_t prefix_find_turn_end_len(const std::vector<int32_t>& prompt) const;
    uint32_t prefix_match_any(const std::vector<int32_t>& prompt,
                              const std::vector<uint64_t>& img_tags,
                              int* out_slot) const;
    void prefix_restore_slot(int slot);
    void prefix_store_slot(const std::vector<int32_t>& ids, bool is_anchor, uint64_t img_sig);

    // raw logits (n_vocab) for probes
    const float* logits() const;
    int32_t n_vocab() const { return n_vocab_; }
    double gpu_ms_last() const { return gpu_ms_last_; }
    int prefill_chunk() const { return prefill_chunk_; }
    // debug helpers for --test-prefill state comparison
    uint32_t ssm_state_per_layer() const {
        return (uint32_t)(cfg.ssm_dt_rank * cfg.ssm_state * cfg.ssm_state);
    }
    int ssm_layer_count() const {
        int n = 0;
        for (const auto& L : layers_) n += L.is_ssm ? 1 : 0;
        return n;
    }

    GGUF gguf;
    GGUF ple_gguf_;              // external n-gram/PLE shard (--ple), mmap only
    bool ple_external_ = false;
    Tokenizer tok;
    GenStats stats;
    void dump_act();
    void dump_x(const std::string& path);
    // AULTRAI_DSPARK_DUMP: raw f32 planes of capture row 0 (no-op without a draft).
    void dspark_dump();
    // INK-060 pass-1/2 stage dump: write <dir>/loop_p{pass}_l{layer}_*.f32.
    void dump_loop(const std::string& dir);
    void selftest();
    void selftest_embed();
    void selftest_head();
    // LFM2.5 micro-tests (shortconv, sigmoid routing, IQ4_XS MoE GEMV)
    void selftest_lfm();
    void selftest_lfm_shortconv();
    void selftest_lfm_route();
    void selftest_lfm_moe();
    void selftest_inkling();
    VkPipeline gemv_pipe(uint8_t fmt) const;
    VkPipeline moe_pipe_decode(uint8_t fmt) const;
    VkPipeline moe_pipe_batch(uint8_t fmt) const;
    // Expert-grouped (token-sorted) prefill kernel for one expert format;
    // VK_NULL_HANDLE when no grouped variant exists for that format.
    VkPipeline moe_pipe_grouped(uint8_t fmt) const;
    bool moe_batch_ok() const;
    VkPipeline gemm_pipe(uint8_t fmt) const;
    void selftest_rope(int hd, int nrot, int npos);
    void selftest_q4k(int cols);
    void selftest_q4k_layer(int li, int embd);
    void selftest_q4k_full(int embd);
    void selftest_full_tensor(const std::string& name);
    void bw_bench();
    // Measures one GEMV kernel on real weights: bytes/s with and without the
    // per-dispatch barrier (the first is what the graph does, the second is
    // the memory ceiling of that kernel's access pattern).
    void bench_gemv(const std::string& tensor, int iters);
    // debug: dequantize a GGUF tensor to raw f32 (row-major, ne[0] fastest)
    void dump_tensor(const std::string& tensor);
    void dump_stored(const std::string& tensor, int nrows);
    void lz4_bench(const std::string& path, const std::string& rawpath = std::string());
    void debug_compare(int32_t token);
    void dump_state(const char* path); // debug: raw ssm_state_ + ssm_conv_ to a file
    void dump_row_state(FILE* f, uint32_t r); // debug: router logits + GU + X of one row
    double dbg_embed = 0, dbg_flush = 0, dbg_wait = 0, dbg_inv = 0, dbg_sample = 0;

    struct Cfg {
        int n_layers = 0, n_embd = 0, n_ff = 0, n_heads = 0, n_kv_heads = 0, head_dim = 0;
        int n_rot = 0; // rotated dims (partial RoPE, e.g. 64 of 256)
        int n_vocab = 0, ctx = 0; // 0 = auto, resolved at load
        // qwen35 hybrid (gated delta net) parameters
        int ssm_inner = 0, ssm_state = 0, ssm_dt_rank = 0, ssm_group = 0, ssm_conv = 0;
        int n_expert = 0, n_expert_used = 0, n_ff_exp = 0; // MoE (qwen3moe / qwen3next)
        int n_expert_shared = 0, n_ff_shexp = 0;           // shared expert (qwen3next)
        float expert_weights_scale = 1.0f;                 // routed_scaling_factor (1 = none)
        int n_dense_lead = 0; // LFM2: first N layers use the dense FFN
        int shortconv = 0;    // LFM2: shortconv kernel width (l_cache)
        int sliding_window = 0; // flint: sliding-attention window (0 = no sliding layers)
        // Gemma 4 (`gemma4`): per-layer SWA/full attention shapes (the global
        // head_dim/n_kv_heads/n_rot above carry the full-attention maxima).
        struct Gemma4Cfg {
            int hd_full = 0, hd_swa = 0, kv_full = 0, kv_swa = 0;
            int n_rot_full = 0, n_rot_swa = 0;
            float theta_full = 1e6f, theta_swa = 1e4f;
            int invfreq_full_off = 0; // wf float offset of the full-layer RoPE table
            int max_row_prod = 0;     // max(n_kv_heads * head_dim) over layers
            std::vector<int> kv_heads, head_dim, n_rot; // one entry per layer
        } g4;
        int hc_count = 0, hc_low_rank = 0; // qwen4exp hyper-connections
        int ple_layer = -1, ple_ngram = 0, ple_heads_per_ngram = 0, ple_conv = 0;
        int ple_head_dim = 0, ple_n_heads = 0, ple_eos = 0, ple_image = 0;
        std::vector<int64_t> ple_mult;
        std::vector<uint32_t> ple_off, ple_vocab;
        int n_layers_all = 0; // block_count including MTP blocks
        float rms_eps = 1e-6f, post_rms_eps = 1e-8f, rope_theta = 1e6f;
        // Granite 4.x scalars. attn_scale 0 = use the 1/sqrt(head_dim) default,
        // so every other architecture keeps its current QK scale.
        float attn_scale = 0.0f;
        float emb_scale = 1.0f, res_scale = 1.0f, logit_scale = 1.0f;
        float final_logit_softcap = 0.0f; // > 0: cap * tanh(x / cap)
        // Inkling-2 loop extras (design §6.2). `ones_off`/`emb_norm_off` are wf
        // offsets filled by the loader (INK-002); UINT32_MAX = not loaded yet.
        struct Ds41 {
            int q_lora_rank = 0, o_lora_rank = 0, o_groups = 0;
            int rope_orig_ctx = 0;
            float yarn_factor = 1.0f, yarn_beta_fast = 32.0f, yarn_beta_slow = 1.0f;
            float compress_rope_theta = 160000.0f;
            int index_n_heads = 0, index_head_dim = 0, index_topk = 0;
            int candidate_source_layer = -1, candidate_topk_blocks = 0, candidate_block_size = 0;
            int hc_sinkhorn_iters = 20;
            float hc_eps = 1e-6f;
            int engram_pad_id = 2;
            std::vector<int> compress_ratios, kv_source_layers, index_source_layers, ple_layers;
            std::vector<float> swiglu_clamp_exp, swiglu_clamp_shexp;
            std::vector<int32_t> engram_token_map;
        } ds41;
        struct Inkling {
            int n_cache_slots = 0;     // KV/conv slots: physical layers + loop passes
            int n_layer_visits = 0;    // emit_layer() calls per token (= n_cache_slots)
            int n_sconv_channels = 0;  // 2*K + 2*V + 2*E conv-state channels
            int n_rel = 0, n_rel_extent = 0, attn_res_block = 0;
            int log_scale_floor = 0;
            int loop_start = 0, loop_end = 0, loop_count = 0, loop_gate_rank = 0;
            bool loop_varying = false;
            int shortconv = 0;         // shortconv.l_cache (kernel width)
            float rel_clip = 0, qk_clip = 0, log_scale_alpha = 0;
            float situ_beta = 0, situ_linear_beta = 0, final_logit_softcap = 0;
            float expert_weights_scale = 0;
            int vocab_padded = 0;      // 201024; cfg.n_vocab stays 200058
            uint32_t ones_off = UINT32_MAX, emb_norm_off = UINT32_MAX;
            uint32_t out_res_q = UINT32_MAX; // output_res_query wf offset
        } ink;
    } cfg;

    // Capabilities are derived once from the architecture descriptor (load_config)
    // so that the rest of the engine branches on facts, not on arch name strings.
    struct Caps {
        bool hybrid = false;      // gated-delta-net layers mixed with attention
        bool moe = false;         // packed expert tensors
        bool shared_expert = false;
        bool ssm_ba = false;       // combined ssm_ba tensor (qwen3next)
        bool ssm_qk_repeat = false; // q/k heads repeat-interleaved to the v-head count
        bool q6k_gemm = false;     // native Q6_K GEMM available
        bool shortconv = false;    // LFM2: convolution (shortconv) layers instead of SSM
        bool sigmoid_route = false; // sigmoid gating (+ expert bias, normalised top-k)
        bool dense_lead = false;    // first cfg.n_dense_lead layers have a dense FFN
        bool shexp_add = false;     // shared expert is an ungated FFN added to the MoE out
        bool qwen4 = false;         // qwen4exp: hyper-connections + PLE n-gram embeddings
        // Inkling-2 loop: depth-mixed residual bank, repeated core, learned relative bias
        bool inkling = false;       // uses cfg.ink + the graph_inkling emitters
        bool loop = false;          // the core layers are visited loop_count times
        bool rel_bias = false;      // learned relative-position bias instead of RoPE
        bool no_rope = false;       // rope.dimension_count == 0 is valid, never dispatch RoPE
        bool fused_gate_up = false; // experts store gate+up in one tensor
        bool f32_router = false;    // router lives in wf_ as F32
        bool padded_vocab = false;  // token_embd/output rows exceed cfg.n_vocab
        bool gated_attn = false;    // separate attn_gate: out *= sigmoid(gate) before wo
        bool no_qk_norm = false;    // no attn_q_norm/attn_k_norm tensors
        bool qkv_bias = false;      // attn_q/k/v.bias present: added after the QKV projection
        bool ds41 = false;          // DeepSeek-V4.1: Sinkhorn mHC + MLA/CSA2 + 2-layer Engram
        bool sandwich_norm = false;  // post_attention_norm + post_ffw_norm around block residuals
        bool sep_qkv = false;       // keep dense Q/K/V in separate native formats (no Q8 expansion)
        bool swa_nope = false;       // NoPE on non-sliding layers when rope_pattern is absent
        bool rope_norm = false;      // NORM-style RoPE (adjacent pairs) instead of NeoX split-halves
        bool iq2_c66 = false;        // compact 66 B/block IQ2_XXS (64 B records in wq + 2 B d in ws_)
        bool hy3 = false;            // hy_v3 family quirks: exp_probs_b (no .bias) + metadata validation
    } caps_;

    enum class LayerKind { ATTN, SSM, CONV };
    std::vector<LayerKind> kind_;
    std::vector<uint8_t> moe_; // per layer: 1 = routed expert FFN, 0 = dense FFN
    std::string arch_;
    // GGUF metadata prefix ("general.architecture" verbatim). Equals arch_
    // for every arch except the dense-llama rows (minicpm5_dense, llama_dense),
    // whose files say "llama" and store their KVs under llama.* - KV lookups
    // must use this prefix.
    std::string meta_arch_;
    int layers_loaded_ = 0;

private:
    friend class NodeSampler;
    NodeSampler* ns_ = nullptr; // AULTRAI_DUMP_NODE capture (null when unset)
    void load_config();
    void alloc_buffers();
    void repack_weights();
    void create_pipelines();
    void autotune_load(); // PERF-AUTOTUNE: per-device dense tile selection
    void build_graph(bool with_head);
    void build_prefill_graph(bool with_head, int mrows = 0, VkCommandBuffer* dst = nullptr);
    // Inkling-2 loop graph (model/graph_inkling.cpp): mrows -1 = decode, -2 = prefill.
    void build_inkling_graph(bool with_head, int mrows);
    struct Layer;  // declared below; needed by the block emitters' signatures
    // Batched MoE block, emitted through PreDispatch (model/graph_pre_moe.cpp)
    void emit_pre_moe(VkCommandBuffer cb, const Layer& L, int M, const PreDispatch& pd);
    // append_q8 as a member (model/repack_blob.cpp) so repack.cpp stays reviewable
    void repack_append(const std::string& name, uint64_t& qoff, uint64_t& soff, uint8_t* fmt,
                       bool force_q8, uint32_t rows_mul, bool compact, uint64_t& qcur,
                       uint64_t& scur);
    // One contiguous [rows][cols] blob at explicit q/s offsets (used by the
    // Inkling gate_up split, which writes per-expert halves into two regions).
    void repack_blob_at(const std::string& name, const uint8_t* src, uint32_t rows, uint32_t cols,
                        uint32_t type, uint64_t qdst, uint64_t sdst, uint8_t* fmt,
                        bool force_q8, bool expert, bool compact, uint64_t& qbytes,
                        uint64_t& sbytes);
    // Inkling-2 loader (model/repack_inkling.cpp): manifest + gate_up split + wf tables.
    void repack_inkling();
    void build_mtp_graph(bool with_head);
    void build_qwen4_mtp_graph(bool with_head);
    // Batched prompt KV prime for the MTP block (qwen4exp): one pass over the
    // chunk rows instead of one full M=1 MTP layer per prompt token.
    void build_mtp_prime_graph();
    VkCommandBuffer cmd_mtp_ = VK_NULL_HANDLE;
    // Draft-only variant: the same MTP layer without the lm_head GEMV. mtp_ingest()
    // uses it because priming the draft's KV needs no logits - without this, every
    // prompt token paid for a full lm_head read (prefill 133 -> 62 t/s).
    VkCommandBuffer cmd_mtp_body_ = VK_NULL_HANDLE;
    // KV prime graphs for prompt chunks (M=prefill_chunk_ and M=32 short prompts)
    VkCommandBuffer cmd_mtp_prime_ = VK_NULL_HANDLE, cmd_mtp_prime_small_ = VK_NULL_HANDLE;

    void embed_to(int32_t token, uint32_t off);
    void dump_profile(VkCommandBuffer cb);
    void embed_row(int32_t token, int row = 0);
    void ple_row(int32_t token, uint32_t out_off); // qwen4exp n-gram PLE gather
    void run_token(int32_t token, bool need_logits);
    void ds41_run_token(int32_t token, bool need_logits);
    // True once pos_ has reached cfg.ctx: logs the one-line refusal and tells
    // every decode/prefill loop to stop before a KV write would leave the cache.
    bool kv_full();

    VkCtx vk;
    VkCommandBuffer cmd_ = VK_NULL_HANDLE;
    VkCommandBuffer cmd_nohead_ = VK_NULL_HANDLE;
    VkCommandBuffer cmd_pre_ = VK_NULL_HANDLE;
    VkCommandBuffer cmd_pre_nohead_ = VK_NULL_HANDLE;
    VkCommandBuffer cmd_pre_small_ = VK_NULL_HANDLE; // M=32 chunk for short prompts
    VkCommandBuffer cmd_pre_small_head_ = VK_NULL_HANDLE; // M=32 chunk with head for short prompts
    VkCommandBuffer cmd_pre_tiny_ = VK_NULL_HANDLE;       // M=8 chunk for tiny prompts
    VkCommandBuffer cmd_pre_tiny_head_ = VK_NULL_HANDLE;  // M=8 chunk with head for tiny prompts
    // Same batched graph captured for M=1: decode steps run through it so they
    // are bit-consistent with prefill rows (the seq gemv path drifts ~0.06/layer).
    VkCommandBuffer cmd_dec_ = VK_NULL_HANDLE;
    VkCommandBuffer cmd_dec_nohead_ = VK_NULL_HANDLE;

    GpuBuffer wq_, ws_, wf_, act_, aq_, asc_, dyn_, kc_, vc_, asum_;
    GpuBuffer af16_; // FP16 activations for the cooperative-matrix GEMMs
    GpuBuffer wscratch_; // FP16 dequantized weights (one GEMM at a time)
    GpuBuffer wsc_;      // side data of the compact expert layouts (scale codes, qh, d)
    uint64_t wsc_bytes_ = 0, wsc_cur_ = 0;
    GpuBuffer ssm_state_, ssm_conv_; // qwen35 recurrent state, per SSM layer
    uint32_t ssm_hist_stride_ = 0;   // floats per full state copy (0 = no history)
    uint32_t conv_hist_stride_ = 0;  // floats per full conv-state copy
    GpuBuffer iq3_grid_;             // IQ3_S 512-entry grid table (2 KB)
    GpuBuffer iq3xxs_tbl_;           // IQ3_XXS grid (256) + signs (128 B)
    GpuBuffer wqx_[kWqChunks - 1]; // extra 2 GiB weight chunks (allocation size cap)
    // file-backed weights: the blob lives in an mmap'd cache file and is imported
    // into Vulkan as host memory, so the driver never commits it as VRAM
    std::string model_path_;
    std::unique_ptr<Vision> vision_; // mmproj sidecar (null when none / unsupported)
    bool mrope_ = false;             // qwen4 + projector: use the mRoPE rope kernels
    bool prompt_mrope_ = false;      // current prompt contains image positions
    bool image_pending_ = false;     // prepare_image_prompt() ran, reset() must keep it
    uint32_t rope_pos_ = 0;          // text position (lags pos_ after an image)
    uint32_t imgpos_off_ = 0;        // dyn[] base of the t/h/w position table
    std::vector<uint32_t> tok_t_, tok_h_, tok_w_; // per expanded prompt token
    std::vector<int32_t> tok_img_, tok_img_i_;    // image index / index within image
    std::vector<float> img_emb_;     // [n_images][576][2048]
    std::vector<GpuBuffer*> bind_list_; // engine descriptor set order (restore after vision)
    std::string wq_cache_path_;
    uint8_t* wq_map_ = nullptr;   // base of the q blob inside the mapping
    void* wq_view_ = nullptr;
    void* wq_file_ = nullptr;
    size_t wq_view_size_ = 0;
    uint64_t wq_blob_bytes_ = 0;
    uint64_t wq_blob_start_ = 65536; // cache-file offset of the q blob
    uint64_t wq_import_align_ = 1;   // Vk host-pointer alignment (A)
    plat::MappedFile wq_map_info_{}; // POSIX mapping + fd for unmap/flush
    int wq_lock_fd_ = -1;            // POSIX flock() holder
    uint64_t wq_side_off_ = 0, wq_wsc_off_ = 0; // cache-file offsets of the sidecars
    uint64_t wq_side_bytes_ = 0;                // ws_ sidecar length (padded s_bytes)
    bool wq_file_mode_ = false;
    bool wq_cache_valid_ = false; // cache file already holds the repacked blob
    bool stream_weights_ = false;
    bool auto_memory_ = false;
    uint64_t ram_budget_bytes_ = 0; // 0 = no guard
    uint64_t wq_last_trim_ = 0;
#ifdef _WIN32
    void* trim_thread_ = nullptr;
    volatile int trim_stop_ = 0;
#else
    std::thread trim_thread_;
    std::atomic<bool> trim_stop_{false};
#endif
    int weight_cache_gb_ = 0;
    void start_ram_guard();
    void stop_ram_guard();
    bool wq_open_cache(uint64_t q, uint64_t s, uint64_t wf);
    void wq_commit_cache();
    bool wq_store_sidecars();
    void wq_load_sidecars();
    void wq_import_chunks();
    void wq_close_cache();
    uint8_t* wq_ptr(uint64_t off);
    void wq_read(void* dst, uint64_t off, size_t n);
    void wq_write(uint64_t off, const void* src, size_t n);
    void wq_flush();
    void wq_release();
    VkPipeline p_gemv_ = VK_NULL_HANDLE, p_quant_ = VK_NULL_HANDLE, p_rms_ = VK_NULL_HANDLE,
               p_rope_ = VK_NULL_HANDLE, p_kvstore_ = VK_NULL_HANDLE, p_attn_ = VK_NULL_HANDLE,
               p_swiglu_ = VK_NULL_HANDLE, p_add_ = VK_NULL_HANDLE, p_argmax_ = VK_NULL_HANDLE;
    VkPipeline p_gemv_q8_n16_ = VK_NULL_HANDLE; // narrow-cols Q8 GEMV (multi-row/warp)
    // NODE-qkv/wo/attn_gate: 3-slice Q8_0 row GEMV (AULTRAI_Q8_GEMV_S3).
    VkPipeline p_gemv_q8_s3_ = VK_NULL_HANDLE;
    // O3.1: one Q8 GEMV, up to 7 activation rows, weight streamed once per
    // dispatch (DSpark markov W2 batch). Optional: missing shader -> sequential.
    VkPipeline p_gemv_q8_x7_ = VK_NULL_HANDLE;
    // prefill (batched) pipelines
    VkPipeline p_gemv_q4k_ = VK_NULL_HANDLE, p_gemm_q4k_ = VK_NULL_HANDLE;
VkPipeline p_gemv_q4k_m_ = VK_NULL_HANDLE; // Q4_K GEMV for a 1..5-row verify batch
VkPipeline p_gemv_q6k_m_ = VK_NULL_HANDLE; // Q6_K GEMV for a 1..5-row verify batch
VkPipeline p_gemv_q2k_m_ = VK_NULL_HANDLE; // Q2_K GEMV for a 1..5-row verify batch
    VkPipeline p_gemv_q5k_ = VK_NULL_HANDLE, p_gemm_q5k_ = VK_NULL_HANDLE;
    VkPipeline p_gemv_q5k_r4_ = VK_NULL_HANDLE; // 4 rows/warp Q5_K head GEMV
    VkPipeline p_gemv_q3k_ = VK_NULL_HANDLE, p_gemm_q3k_ = VK_NULL_HANDLE;
    VkPipeline p_gemv_q3k_moe_b_ = VK_NULL_HANDLE, p_gemv_q3k_moe_ = VK_NULL_HANDLE;
    VkPipeline p_gemm_q3k_moe_g_ = VK_NULL_HANDLE;
    VkPipeline p_gemm_q2k_moe_g_ = VK_NULL_HANDLE;
    VkPipeline p_gemv_q6k_ = VK_NULL_HANDLE, p_gemv_q6k_moe_ = VK_NULL_HANDLE;
    VkPipeline p_gemm_q6k_ = VK_NULL_HANDLE;
    VkPipeline p_gemm_q6k_cm_ = VK_NULL_HANDLE, p_cvt_q8_f16_ = VK_NULL_HANDLE;
    VkPipeline p_q6k_to_f16_ = VK_NULL_HANDLE, p_gemm_f16_cm_ = VK_NULL_HANDLE;
    VkPipeline p_gemm_f16_cm128_ = VK_NULL_HANDLE;   // BM=128 arm (AULTRAI_F16_BM128)
    VkPipeline p_q4k_to_f16_ = VK_NULL_HANDLE, p_q8w_to_f16_ = VK_NULL_HANDLE;
    // O2b fused Q8_0->f16 prefill GEMM (AULTRAI_PREFILL_FUSE).
    VkPipeline p_gemm_f16_cm_q8w_ = VK_NULL_HANDLE;
    // O2d wide fused tile (BM64 x BN128), AULTRAI_PREFILL_TILES.
    VkPipeline p_gemm_f16_cm_q8w_bn128_ = VK_NULL_HANDLE;
    // PREFILL-INT8-1 Step 2: BM128 x BN128 fused Q8 tile (AULTRAI_PREFILL_BM128).
    VkPipeline p_gemm_f16_cm_q8w_bm128_ = VK_NULL_HANDLE;
    // Fused BM128 x BN128 dequant + FP16 WMMA prefill GEMMs (zero wscratch_).
    VkPipeline p_gemm_f16_cm_iq2xxs_c66_ = VK_NULL_HANDLE;
    VkPipeline p_gemm_f16_cm_q4k_ = VK_NULL_HANDLE;
    VkPipeline p_gemm_f16_cm_q2k_ = VK_NULL_HANDLE;
    VkPipeline p_gemm_f16_cm_q6k_ = VK_NULL_HANDLE;
    VkPipeline p_moe_q6k_cm_ = VK_NULL_HANDLE;
    // skew experiment variants (one 16-token block per workgroup via grid.z),
    // created only with AULTRAI_MOE_SPLITZ for paired A/B against the grouped form
    VkPipeline p_moe_q4k_cmz_ = VK_NULL_HANDLE, p_moe_q6k_cmz_ = VK_NULL_HANDLE;
    // grouped dp4a gate/up: coopmat is a 2.25 TMAC/s ceiling on RDNA3 for BOTH f16
    // and s8, dp4a measured 94.5 TMAC/s - AULTRAI_MOE_M8 arms this path
    VkPipeline p_moe_q4k_m8_ = VK_NULL_HANDLE;
    VkPipeline p_moe_q4k_m8b_ = VK_NULL_HANDLE; // m8 + LDS activation staging (GU A/B)
    VkPipeline p_moe_q4k_m8w_ = VK_NULL_HANDLE; // m8b + wide row tiles (AULTRAI_MOE_M8W)
    VkPipeline p_moe_q4k_m8wf_ = VK_NULL_HANDLE; // m8w + flat (expert,16-entry) worklist (AULTRAI_MOE_GU_FLAT)
    VkPipeline p_moe_q6k_m8wf_ = VK_NULL_HANDLE; // Q6_K gate/up flat worklist (mixed gate/up layers)
    VkPipeline p_moe_q4k_m8wd_ = VK_NULL_HANDLE; // wide-row MoE DOWN (AULTRAI_MOE_DN_M8WD)
    VkPipeline p_moe_q4k_m8wdf_ = VK_NULL_HANDLE; // wide-row DOWN + flat worklist (AULTRAI_MOE_DN_FLAT)
    VkPipeline p_moe_q6k_m8wd_ = VK_NULL_HANDLE; // wide-row Q6_K DOWN (AULTRAI_MOE_DN_Q6WD)
    // Flat (expert,16-entry tile) DOWN for the mixed-format layers
    // (AULTRAI_NO_MOE_MIXED_FLAT restores the old cm/g16 arms).
    VkPipeline p_moe_q6k_m8wdf_ = VK_NULL_HANDLE; // Q6_K down flat
    VkPipeline p_moe_q5k_m8wdf_ = VK_NULL_HANDLE; // Q5_K down flat
    VkPipeline p_moe_q8_m8wdf_ = VK_NULL_HANDLE;  // Q8_0 down flat
    // Wave 2b expert-major Q4_K gate/up tile (AULTRAI_MOE_TILE, default off).
    VkPipeline p_moe_q4k_ema_ = VK_NULL_HANDLE;
    VkPipeline p_moe_q6k_m8_ = VK_NULL_HANDLE; // dp4a grouped Q6_K down (T-071 perf)
    // O2f grouped-exact expert GEMM (AULTRAI_MOE_GEMM2): the batched GEMV lane
    // math, run once per expert over the sorted entry list.
    VkPipeline p_moe_q4k_mg_ = VK_NULL_HANDLE, p_moe_q5k_mg_ = VK_NULL_HANDLE,
               p_moe_q6k_mg_ = VK_NULL_HANDLE, p_moe_q8_mg_ = VK_NULL_HANDLE;
    // O2g order-preserving grouped expert GEMM (AULTRAI_MOE_GROUPED): same mg
    // lane math with the activation block staged in LDS and a 8/16-entry
    // weight-reuse chunk.
    VkPipeline p_moe_q4k_mg16_ = VK_NULL_HANDLE, p_moe_q5k_mg16_ = VK_NULL_HANDLE,
               p_moe_q6k_mg16_ = VK_NULL_HANDLE, p_moe_q8_mg16_ = VK_NULL_HANDLE;
    bool coopmat_ = false;
    VkPipeline p_gemv_q4k_moe_b_ = VK_NULL_HANDLE, p_gemv_q6k_moe_b_ = VK_NULL_HANDLE,
               p_gemv_q5k_moe_b_ = VK_NULL_HANDLE,
               p_gemv_q5k_moe_ = VK_NULL_HANDLE,
               p_gemv_q8_moe_b_ = VK_NULL_HANDLE, p_moe_route_b_ = VK_NULL_HANDLE;
    // O1 expert GEMV v2, default ON (AULTRAI_NO_MOE_GEMV2 restores the old
    // path). Bit-identical per (row, slot): two experts per slot step, one row
    // per warp; q4k = gate/up, q6k = the K=512 down shape.
    VkPipeline p_gemv_q4k_moe_b2_ = VK_NULL_HANDLE, p_gemv_q6k_moe_b2_ = VK_NULL_HANDLE;
    // AULTRAI_MOE_GU_STREAM (default OFF): M=1 gate/up streaming body.
    VkPipeline p_gemv_q4k_moe_stream_ = VK_NULL_HANDLE,
               p_gemv_q6k_moe_stream_ = VK_NULL_HANDLE;
    VkPipeline p_gemv_iq3xxs_c_moe_b_ = VK_NULL_HANDLE, p_gemv_iq3s_c_moe_b_ = VK_NULL_HANDLE;
    VkPipeline p_gemv_iq2xxs_moe_b_ = VK_NULL_HANDLE;
    // DeepSeek-V4.1 compute pipelines
    VkPipeline p_ds41_mhc_prep_ = VK_NULL_HANDLE, p_ds41_mhc_apply_ = VK_NULL_HANDLE;
    VkPipeline p_ds41_engram_apply_ = VK_NULL_HANDLE, p_ds41_moe_route_ = VK_NULL_HANDLE;
    VkPipeline p_ds41_swiglu_clamp_ = VK_NULL_HANDLE;
    VkPipeline p_ds41_mla_qkv_ = VK_NULL_HANDLE, p_ds41_indexer_ = VK_NULL_HANDLE;
    VkPipeline p_ds41_mla_attn_ = VK_NULL_HANDLE;
    VkPipeline p_ds41_compressor_ = VK_NULL_HANDLE;
    VkPipeline p_ds41_f32mv_ = VK_NULL_HANDLE;
    VkPipeline p_ds41_moe_iq1m_ = VK_NULL_HANDLE, p_ds41_moe_iq2xxs_ = VK_NULL_HANDLE;
    VkPipeline p_ds41_moe_iq2xs_ = VK_NULL_HANDLE;

    VkPipeline p_gemm_iq2xxs_moe_g_ = VK_NULL_HANDLE, p_gemm_q4k_moe_g_ = VK_NULL_HANDLE,
               p_gemm_q5k_moe_g_ = VK_NULL_HANDLE,
               p_gemm_iq2xs_moe_g_ = VK_NULL_HANDLE,
               p_gemm_iq2s_moe_g_ = VK_NULL_HANDLE,
               p_gemm_iq1s_moe_g_ = VK_NULL_HANDLE,
               p_gemm_iq1m_moe_g_ = VK_NULL_HANDLE,
               p_gemm_iq2_moe_gwd_ = VK_NULL_HANDLE,
               p_gemm_iq3sc_moe_gwd_ = VK_NULL_HANDLE,
               p_moe_sort_b_ = VK_NULL_HANDLE;
    // DEC-ROUTER-TOPK: fused M=1 router matmul + top-k + sort map, one
    // pipeline with a push-constant mode (optional: stale blobs keep the old
    // three dispatches).
    VkPipeline p_route_chain_ = VK_NULL_HANDLE;
    VkPipeline p_moe_q4k_cm_ = VK_NULL_HANDLE;
    VkPipeline p_moe_reduce_b_ = VK_NULL_HANDLE;
    VkPipeline p_gemv_iq3_ = VK_NULL_HANDLE, p_gemm_iq3_ = VK_NULL_HANDLE;
    VkPipeline p_gemv_iq4xs_ = VK_NULL_HANDLE, p_gemm_iq4xs_ = VK_NULL_HANDLE;
    VkPipeline p_gemv_iq3xxs_ = VK_NULL_HANDLE, p_gemm_iq3xxs_ = VK_NULL_HANDLE;
    VkPipeline p_gemv_iq2xxs_ = VK_NULL_HANDLE, p_gemm_iq2xxs_ = VK_NULL_HANDLE;
    VkPipeline p_gemv_iq2xxs_r16_ = VK_NULL_HANDLE; // 4 rows/warp (16 rows/WG) dense IQ2
    VkPipeline p_gemv_iq2xxs_c66_ = VK_NULL_HANDLE, p_gemm_iq2xxs_c66_ = VK_NULL_HANDLE;
    VkPipeline p_gemv_iq2xxs_c66_acc64_ = VK_NULL_HANDLE; // AULTRAI_IQ2_ACC64 diagnostic
    VkPipeline p_gemv_iq2xxs_c66_m_ = VK_NULL_HANDLE; // M=1..8 multi-token IQ2_XXS_c66
    VkPipeline p_gemv_iq2xs_ = VK_NULL_HANDLE, p_gemm_iq2xs_ = VK_NULL_HANDLE;
    VkPipeline p_gemv_iq2s_ = VK_NULL_HANDLE, p_gemm_iq2s_ = VK_NULL_HANDLE;
    VkPipeline p_gemv_q2k_ = VK_NULL_HANDLE, p_gemm_q2k_ = VK_NULL_HANDLE;
    VkPipeline p_gemv_iq1s_ = VK_NULL_HANDLE, p_gemm_iq1s_ = VK_NULL_HANDLE;
    VkPipeline p_gemv_iq1m_ = VK_NULL_HANDLE, p_gemm_iq1m_ = VK_NULL_HANDLE;
    VkPipeline p_trace_x_ = VK_NULL_HANDLE;
    // DSpark P4.2 capture (created only when a draft is loaded).
    VkPipeline p_dspark_cap_ = VK_NULL_HANDLE;
    // DSpark P4.3 draft graph (created only when a draft is loaded).
    VkPipeline p_dspark_attn_ = VK_NULL_HANDLE, p_dspark_kv_ = VK_NULL_HANDLE;
    // O3.2: 7-row F16 projection for the draft block (true M=7 instead of the
    // 64-token coopmat tile). Optional: missing shader keeps the old GEMM path.
    VkPipeline p_dspark_f16x7_ = VK_NULL_HANDLE;
    VkPipeline p_dflash_q4_0_m_ = VK_NULL_HANDLE;
    VkPipeline p_gemv_q5k_m_ = VK_NULL_HANDLE;
    VkPipeline p_dflash_kv_ = VK_NULL_HANDLE;
    VkPipeline p_dflash_attn_ = VK_NULL_HANDLE;
    VkPipeline p_copyf_ = VK_NULL_HANDLE, p_dbgraw_ = VK_NULL_HANDLE, p_shexp_ = VK_NULL_HANDLE,
               p_shexp_b_ = VK_NULL_HANDLE;
    VkPipeline p_gemv_iq3xxs_moe_ = VK_NULL_HANDLE, p_gemv_iq3s_moe_ = VK_NULL_HANDLE;
    VkPipeline p_gemv_iq3xxs_c_moe_ = VK_NULL_HANDLE, p_gemv_iq3s_c_moe_ = VK_NULL_HANDLE;
    VkPipeline p_gemv_q2k_moe_ = VK_NULL_HANDLE, p_gemv_q2k_moe_b_ = VK_NULL_HANDLE;
    VkPipeline p_gemv_iq4xs_moe_ = VK_NULL_HANDLE, p_gemv_iq4xs_moe_b_ = VK_NULL_HANDLE;
    VkPipeline p_gemv_q4k_moe_ = VK_NULL_HANDLE, p_gemv_q8_moe_ = VK_NULL_HANDLE,
               p_moe_route_ = VK_NULL_HANDLE;
    VkPipeline p_moe_reduce_ = VK_NULL_HANDLE;
    VkPipeline p_gemm_n2_[16] = {};
    bool narrow_gemm_ = false;
    VkPipeline p_gemm_ = VK_NULL_HANDLE, p_rms_heads_ = VK_NULL_HANDLE, p_rms_last_ = VK_NULL_HANDLE,
               p_rope_b_ = VK_NULL_HANDLE, p_rope_m_ = VK_NULL_HANDLE, p_rope_md_ = VK_NULL_HANDLE,
               p_rope_norm_ = VK_NULL_HANDLE, p_rope_norm_b_ = VK_NULL_HANDLE,
               p_kvstore_b_ = VK_NULL_HANDLE, p_attn_pre_ = VK_NULL_HANDLE,
    p_attn_combine_ = VK_NULL_HANDLE,
               p_attn_pre2_ = VK_NULL_HANDLE, p_attn_pre3_ = VK_NULL_HANDLE, p_rms_q8_ = VK_NULL_HANDLE,
               p_post_rms_q8_ = VK_NULL_HANDLE,
               p_swiglu_b_ = VK_NULL_HANDLE, p_swiglu_q8_ = VK_NULL_HANDLE,
               p_add_b_ = VK_NULL_HANDLE, p_bias_add_ = VK_NULL_HANDLE;
    // qwen35: gated attention split, linear-attention (gated delta net) kernels
    VkPipeline p_split_ = VK_NULL_HANDLE, p_attn_gate_ = VK_NULL_HANDLE;
    VkPipeline p_moe_q8_m8_ = VK_NULL_HANDLE;
    VkPipeline p_ssm_prep_ = VK_NULL_HANDLE, p_ssm_conv_ = VK_NULL_HANDLE,
               p_ssm_scan_ = VK_NULL_HANDLE, p_ssm_norm_ = VK_NULL_HANDLE;
    VkPipeline p_ssm_qknorm_ = VK_NULL_HANDLE; // q/k L2 pre-scale for the scan
    // S1/S3/S4 tuning arms (AULTRAI_SSM_ARM=16|16t16|4t16|16sub), prefill only.
    VkPipeline p_ssm_scan16_ = VK_NULL_HANDLE, p_ssm_scan16t16_ = VK_NULL_HANDLE;
    VkPipeline p_ssm_scan4t16_ = VK_NULL_HANDLE;
    // D3' dense tile arms (AULTRAI_DENSE_TILE=bn128|bk64|auto).
    VkPipeline p_gemm_f16_cm_bn128_ = VK_NULL_HANDLE, p_gemm_f16_cm_bk64_ = VK_NULL_HANDLE;
    VkPipeline p_gemm_f16_cm_v16_ = VK_NULL_HANDLE, p_gemm_f16_cm_bn128v16_ = VK_NULL_HANDLE;
    // PERF-AUTOTUNE: the selected fused-Q8 tile aliases one of the pipelines
    // above; null = today's per-shape rule stays in charge.
    VkPipeline at_dense_pipe_ = VK_NULL_HANDLE;
    int at_dense_bm_ = 0, at_dense_bn_ = 0;
    // Decode GEMV arm: 2 rows per subgroup (AULTRAI_GEMV_R8=1).
    VkPipeline p_gemv_q4k_r8_ = VK_NULL_HANDLE;
    // NODE-shexp: fused shared-expert gate2+up+swiglu (AULTRAI_SHEXP_FUSE=1;
    // default off, old path unchanged). The down reuses gemv_q8_0.
    VkPipeline p_shexp_gu_swiglu_ = VK_NULL_HANDLE;
    // AULTRAI_Q4_SHEXP_FUSE: 32-row gate2+up+SwiGLU+inline Q8 pack.
    VkPipeline p_shexp_gu_swiglu_q8_ = VK_NULL_HANDLE;
    VkPipeline p_shortconv_ = VK_NULL_HANDLE;
    // Inkling-2 kernels (created by INK-019 through make_pipeline_optional).
    VkPipeline p_situ_ = VK_NULL_HANDLE, p_clip_l2_ = VK_NULL_HANDLE,
               p_shortconv_dyn_ = VK_NULL_HANDLE, p_rel_bias_ = VK_NULL_HANDLE,
               p_logscale_ = VK_NULL_HANDLE, p_mix_ = VK_NULL_HANDLE,
               p_mix_batch_ = VK_NULL_HANDLE, p_loop_ctrl_ = VK_NULL_HANDLE,
               p_loop_norm_ = VK_NULL_HANDLE, p_loop_down_ = VK_NULL_HANDLE,
               p_loop_apply_ = VK_NULL_HANDLE,
               p_softcap_ = VK_NULL_HANDLE, p_gemv_f32_ = VK_NULL_HANDLE,
               p_gemm_f32_ = VK_NULL_HANDLE, p_gemm_f32_tiled_ = VK_NULL_HANDLE;
    // Gemma4 kernels (created only when arch_ == "gemma4")
    VkPipeline p_geglu_b_ = VK_NULL_HANDLE, p_g4_router_prep_ = VK_NULL_HANDLE,
               p_scale_vec_ = VK_NULL_HANDLE, p_moe_scale_w_ = VK_NULL_HANDLE;
    VkPipeline p_gemv_iq1s_moe_ = VK_NULL_HANDLE, p_gemv_iq2xs_moe_ = VK_NULL_HANDLE,
               p_gemv_iq2s_moe_ = VK_NULL_HANDLE, p_gemv_iq2xxs_moe_ = VK_NULL_HANDLE,
               p_gemv_iq1m_moe_ = VK_NULL_HANDLE;
    VkPipeline p_gemv_iq1s_moe_b_ = VK_NULL_HANDLE, p_gemv_iq2xs_moe_b_ = VK_NULL_HANDLE,
               p_gemv_iq2s_moe_b_ = VK_NULL_HANDLE, p_gemv_iq1m_moe_b_ = VK_NULL_HANDLE;
    VkPipeline p_hc_init_ = VK_NULL_HANDLE, p_hc_act_ = VK_NULL_HANDLE,
               p_hc_mix_ = VK_NULL_HANDLE, p_hc_combine_ = VK_NULL_HANDLE,
               p_hc_mean_ = VK_NULL_HANDLE, p_dbg_aq_ = VK_NULL_HANDLE,
               p_zero_ = VK_NULL_HANDLE, p_copy_row_ = VK_NULL_HANDLE;
    VkPipeline p_ple_gate_ = VK_NULL_HANDLE, p_ple_conv_ = VK_NULL_HANDLE,
               p_ple_hist_ = VK_NULL_HANDLE, p_ple_apply_ = VK_NULL_HANDLE;
    VkPipeline p_mtp_prep_ = VK_NULL_HANDLE; // MTP KV prime activation gather

    // per-layer weight offsets (bytes in wq_/ws_)
    struct Layer {
        struct Ds41Layer {
            uint64_t q_a_q = 0, q_a_s = 0, q_b_q = 0, q_b_s = 0;
            uint64_t kv_q = 0, kv_s = 0;
            uint64_t o_a_q = 0, o_a_s = 0, o_b_q = 0, o_b_s = 0;
            uint64_t shg_q = 0, shg_s = 0, she_q = 0, she_s = 0, shu_q = 0, shu_s = 0, shd_q = 0, shd_s = 0;
            uint64_t eng_kv_q = 0, eng_kv_s = 0;
            uint8_t fmt_q_a = 0, fmt_q_b = 0, fmt_kv = 0, fmt_o_a = 0, fmt_o_b = 0;
            uint8_t fmt_shg = 0, fmt_she = 0, fmt_shu = 0, fmt_shd = 0, fmt_eng_kv = 0;
            uint32_t attn_norm = 0, q_a_norm = 0, kv_a_norm = 0, ffn_norm = 0, attn_sinks = UINT32_MAX;
            uint32_t rt_wf = UINT32_MAX, exp_b_wf = UINT32_MAX, exp_b_vl_wf = UINT32_MAX;
            uint32_t hc_attn_fn = 0, hc_attn_base = 0, hc_attn_scale = 0;
            uint32_t hc_ffn_fn = 0, hc_ffn_base = 0, hc_ffn_scale = 0;
            uint32_t comp_gate_wf = UINT32_MAX, comp_kv_wf = UINT32_MAX, comp_norm_wf = UINT32_MAX;
            uint32_t idx_proj_wf = UINT32_MAX, idx_qb_wf = UINT32_MAX, idx_k_wf = UINT32_MAX, idx_knorm_wf = UINT32_MAX;
            uint32_t eng_gate_wf = UINT32_MAX;
            uint32_t eng_kv_cols = 0, eng_kv_rows = 0;
            int compress_ratio = 0, kv_slot = -1;
            bool is_kv_source = false, is_index_source = false;
        } ds41;
        uint64_t qkv_q = 0, qkv_s = 0;  // attn: q(+gate) + k + v; ssm: attn_qkv
        uint64_t k_q = 0, k_s = 0, v_q = 0, v_s = 0; // qwen35 keeps q/k/v separate (own formats)
        uint8_t fmt_k = 0, fmt_v = 0;
        uint64_t wo_q = 0, wo_s = 0;
        uint64_t gu_q = 0, gu_s = 0;
        uint64_t wd_q = 0, wd_s = 0;
        uint64_t gu2_q = 0, gu2_s = 0;  // ffn_up (separate now: formats may differ)
        // qwen35 SSM/gated-delta-net projections
        uint64_t ag_q = 0, ag_s = 0;    // attn_gate (z)
        uint64_t al_q = 0, al_s = 0;    // ssm_alpha
        uint64_t be_q = 0, be_s = 0;    // ssm_beta
        uint64_t so_q = 0, so_s = 0;    // ssm_out
        uint8_t fmt_qkv = 0, fmt_wo = 0, fmt_gu = 0, fmt_gu2 = 0, fmt_wd = 0; // 0 = Q8_0, 1 = Q4_K
        uint8_t fmt_ag = 0, fmt_al = 0, fmt_be = 0, fmt_so = 0;
        // qwen4exp hyper-connections: up 256 -> E*hc, down+inject E*hc -> 256+hc
        uint64_t hca_up_q = 0, hca_up_s = 0, hca_dn_q = 0, hca_dn_s = 0;
        uint64_t hcf_up_q = 0, hcf_up_s = 0, hcf_dn_q = 0, hcf_dn_s = 0;
        uint8_t fmt_hca_up = 0, fmt_hca_dn = 0, fmt_hcf_up = 0, fmt_hcf_dn = 0;
        uint32_t hca_norm = 0, hcf_norm = 0; // wf offsets (E*hc floats)
        // qwen4exp PLE (only on the configured PLE layer)
        uint64_t ple_key_q = 0, ple_key_s = 0, ple_value_q = 0, ple_value_s = 0;
        uint8_t fmt_ple_key = 0, fmt_ple_value = 0;
        uint32_t ple_norm_key = 0, ple_norm_query = 0, ple_norm_conv = 0, ple_conv_w = 0;
        uint32_t attn_norm = 0, ffn_norm = 0, q_norm = 0, k_norm = 0; // wf offsets (floats)
        uint32_t post_attn_norm = UINT32_MAX, post_ffn_norm = UINT32_MAX; // sandwich / Gemma4 final norms (wf)
        // Gemma4 extra norms/scales (wf float offsets; UINT32_MAX = absent)
        uint32_t post_ffn_norm_1 = UINT32_MAX, post_ffn_norm_2 = UINT32_MAX;
        uint32_t pre_ffn_norm_2 = UINT32_MAX;
        uint32_t rt_scale = UINT32_MAX; // ffn_gate_inp.scale [E]
        uint32_t de_scale = UINT32_MAX; // ffn_down_exps.scale [n_expert]
        uint32_t out_scale = UINT32_MAX; // layer_output_scale.weight [1]
        bool has_v_proj = true;         // false on Gemma4 full layers (V = K projection)
        uint32_t qkv_bias = UINT32_MAX; // wf offset of fused [q|k|v bias] (caps_.qkv_bias)
        uint32_t attn_sinks = UINT32_MAX; // wf offset of per-head attention sinks (flint)
        bool sliding = false;             // flint sliding-attention layer (window mask)
        bool has_rope = true;             // flint full-attention layers are NoPE
        uint32_t ssm_norm = 0, ssm_a = 0, ssm_dt = 0, ssm_conv = 0;   // wf offsets (floats)
        uint32_t sst = 0, cst = 0; // float offsets in ssm_state_ / ssm_conv_
        int kv_slot = -1; // index into the KV cache (attention layers only)
        bool is_ssm = false;
        // LFM2 shortconv (conv layers)
        bool is_conv = false;
        uint64_t sc_q = 0, sc_s = 0;   // shortconv.in_proj [E -> 3E]
        uint64_t so2_q = 0, so2_s = 0; // shortconv.out_proj [E -> E]
        uint8_t fmt_sc = 0, fmt_so2 = 0;
        uint32_t sc_w = 0;             // wf offset of shortconv.conv (3*E floats)
        // per-layer FFN kind + LFM2 router bias
        bool is_moe = false;
        uint32_t exp_b = 0;            // wf offset of exp_probs_b (n_expert floats)
        // MTP (nextn) extras
        // MoE (qwen3moe): router + packed expert tensors
        uint64_t rt_q = 0, rt_s = 0;   // ffn_gate_inp (router)
        uint8_t fmt_rt = 0;
        // shared expert (qwen3next): sigmoid-gated dense FFN next to the routed experts
        uint64_t shg_q = 0, shg_s = 0; // ffn_gate_inp_shexp [E -> 1]
        uint64_t she_q = 0, she_s = 0; // ffn_gate_shexp
        uint64_t shu_q = 0, shu_s = 0; // ffn_up_shexp
        uint64_t shd_q = 0, shd_s = 0; // ffn_down_shexp
        uint8_t fmt_shg = 0, fmt_she = 0, fmt_shu = 0, fmt_shd = 0;
        uint64_t ge_q = 0, ge_s = 0;   // ffn_gate_exps  (rows = n_ff_exp*n_expert)
        uint64_t ue_q = 0, ue_s = 0;   // ffn_up_exps
        uint64_t de_q = 0, de_s = 0;   // ffn_down_exps  (cols = n_ff_exp)
        uint8_t fmt_ge = 0, fmt_ue = 0, fmt_de = 0;
        uint32_t ge_stride = 0, ue_stride = 0, de_stride = 0; // uvec4 per expert
        uint64_t eh_q = 0, eh_s = 0;    // nextn.eh_proj [2E -> E]
        uint8_t fmt_eh = 0;
        uint32_t mtp_enorm = 0, mtp_hnorm = 0, mtp_head_norm = 0; // wf offsets
        // qwen4exp MTP draft head: hc_head_down (hc*E -> rank) / up (rank -> hc*E)
        uint64_t mh_dn_q = 0, mh_dn_s = 0, mh_up_q = 0, mh_up_s = 0;
        uint8_t fmt_mh_dn = 0, fmt_mh_up = 0;
        // Inkling-2 (design §6.3; everything below is a wf float offset unless noted)
        uint32_t attn_q_inp_norm = 0, attn_k_inp_norm = 0, attn_v_inp_norm = 0; // full-attn only
        uint32_t attn_rel = 0, attn_rel_bias = 0, attn_rel_clip = 0, attn_q_clip = 0;
        uint32_t attn_sink_proj = 0; // per-head sink projection (BF16 -> F32)
        uint32_t attn_k_conv = 0, attn_v_conv = 0, attn_post_conv = 0, ffn_post_conv = 0;
        uint32_t attn_k_conv_proj = 0, attn_v_conv_proj = 0; // full-attn dynamic taps
        uint32_t attn_res_q = 0, ffn_res_q = 0;               // depth-mix queries
        int n_queries = 1;                                   // attn_res_q rows (1 SWA, 3 full)
        uint32_t rt_f32 = UINT32_MAX; // F32 router wf offset; UINT32_MAX = quantized rt_q
        uint32_t msg_q = 0;                                  // loop_msg_query
        uint32_t ctrl_down[4] = {}, ctrl_gain[4] = {}, ctrl_forget[4] = {}; // Q,K,V,FFN
    };
    std::vector<Layer> layers_;
    Ds41Streamer ds41_stream_;
    GpuBuffer ds41_slots_;
    GpuBuffer ds41_comp_state_; // per-layer compressor partial-group state
    std::vector<uint32_t> ds41_comp_slots_; // one shared compressed-KV slot per kv_source layer
    std::vector<int32_t> ds41_tok_hist_;
    Layer mtp_;                 // blk.<n_layers> (nextn / MTP block)
    // DSpark draft context (P4.2). Null unless --draft loaded successfully;
    // destroying it is the unload path (host-side only for now).
    std::unique_ptr<dspark::DSparkCtx> dspark_;
    bool dspark_auto_ = false; // attached by discovery, not by --draft
    // DSpark P4.3: draft-owned F16 weights (bound in place of wscratch_ when a
    // draft is loaded) + the resolved layout and the captured draft block graph.
    GpuBuffer dspark_w_;
    dspark::Layout dspark_l_;
    VkCommandBuffer cmd_dspark_blk_ = VK_NULL_HANDLE; // 7-row draft block
    void dspark_load_weights();
    void build_dspark_graph();
    // O3.3: project H_ctx rows [base, base+nrows) into the cached context K/V.
    // Recorded per range (one submit), so a decode round only projects the new
    // position(s); AULTRAI_DSPARK_NO_CTX_CACHE re-projects the whole context.
    void dspark_ctx_project(int base, int nrows);
    // Compute H_ctx for `nrows` capture-staging rows starting at `src_row`,
    // writing to HCTX[dst_row*E ..]. `nrows` <= 256 (aq_ holds 256*10240 floats).
    void dspark_ctx_features(int dst_row, int src_row, int nrows);
    // Run the 8-row draft block anchored at `anchor` (absolute pos `pos_anchor`)
    // and write 7 greedy draft tokens. Returns the number written (7).
    int dspark_draft_block(int32_t anchor, int32_t* out);
    // P4.4 markov head: apply W2 @ W1[prev] before sampling each of the 7 block
    // rows (left to right, prev starts at `anchor`) and write the 7 tokens.
    int dspark_sample_block(const float* base_logits, int32_t anchor, int32_t out[7],
                            float temp);
    int32_t dspark_pos_anchor_ = 0, dspark_n_ctx_ = 0;
    int dspark_ctx_done_ = 0; // context rows already projected into CTXK/CTXV
    bool dspark_window_logged_ = false; // the bounded ctx-window fallback was announced
    double dspark_markov_ms_ = 0; // last markov pass duration (P4.4 timing)
    // Mean top1-top2 logit margin over the draft's tail rows (positions 3..7),
    // computed while the markov head already reads those rows. The adaptive
    // controller uses it to decide long vs short verify without another sync.
    float dspark_conf_ = 0;
    // P4.5 verify wiring (AULTRAI_DSPARK=1): one batched target pass over the
    // pending token + 7 drafts, then the shared lm_head for all 8 rows.
    VkCommandBuffer cmd_dspark_head_ = VK_NULL_HANDLE;
    int dspark_ndraft_ = 7; // verified drafts per round (AULTRAI_DSPARK_K, 1..7)
    // Adaptive controller short probe (auto mode): a k=2 verify graph. The long
    // graph is only enabled after repeated full short acceptances.
    VkCommandBuffer cmd_verify_short_ = VK_NULL_HANDLE;
    VkCommandBuffer cmd_dspark_head_short_ = VK_NULL_HANDLE;
    int dspark_short_k_ = 2;
    void build_dspark_verify();
    // Propose a 7-token block at the current pos_ (the pending token is at
    // pos_): the DSpark block plus the longest-suffix lookup over the request
    // history. Pushes the anchor into dspark_hist_.
    int dspark_propose(int32_t anchor, int32_t* out);
    // Verify + accept one round. Emits the pending token plus the accepted
    // prefix, commits the draft context rows and returns the token count.
    int dspark_verify_round(int32_t pending, const int32_t* drafts, int n_draft, float temp,
                            int top_k, float top_p, uint64_t& rng, int32_t* out,
                            int32_t* next_tok, bool short_block = false);
    std::vector<int32_t> dspark_hist_; // prompt + committed tokens (lookup source)
    // AULTRAI_DSPARK_AGREE=1 measurement harness (fixed prompt, greedy).
    void dspark_agree();
    bool has_mtp_ = false;
    bool mtp_on_ = false;       // active speculation: requested and block present
    int spec_n_draft_ = 1;      // draft tokens per round (Options::mtp_n, clamped)
    int spec_vm_ = 2;           // rows in the batched verify pass = spec_n_draft_ + 1
    bool mtp_h_raw_ = true;     // feed the MTP block the raw final hidden state (HF/reference)

    struct ActOff {
        uint32_t X = 0, XB = 0, QKV = 0, ATTN = 0, RES = 0, GU = 0, UP = 0, LOGITS = 0;
        // qwen35: Q/G split for the gated attention, SSM intermediates
        uint32_t Q = 0, GATE = 0, SQKV = 0, SGATE = 0, SAB = 0, SCONV = 0, SOUT = 0;
        // LFM2 shortconv: fused b|c|x projection output + the conv result
        uint32_t SC_IN = 0, SC_OUT = 0, SC_STATE = 0;
        uint32_t MOE_LOG = 0, MOE_GU = 0, MOE_UP = 0; // router logits + k*n_ff_exp
        uint32_t MOE_SH = 0, MOE_SHG = 0, MOE_SHU = 0, MOE_SHD = 0; // shared expert
        uint32_t MOE_DN = 0; // per-slot expert down output [n_expert_used][E]
        uint32_t MOE_DBG = 0;                        // debug capture of the first MoE layer
    uint32_t MOE_DNP = 0; // grouped down partials [M][n_expert_used][E]
    // qwen4exp hyper-connection scratch (only allocated for caps_.qwen4)
    uint32_t HC = 0, HC_XN = 0, HC_GATE = 0, HC_LOW = 0, HC_LOWC = 0, HC_INJA = 0, HC_INJF = 0;
    uint32_t PLE_EMB = 0, PLE_KEY = 0, PLE_VAL = 0, PLE_GATED = 0, PLE_NORM = 0, PLE_CONV = 0, PLE_HIST = 0;
        // Gemma4 scratch: router-normalized input and dense-MLP output [M][E]
        uint32_t G4_RIN = 0, G4_MLP = 0;
        uint32_t MTP_IN = 0, MTP_EMB = 0, MTP_LOGITS = 0; // MTP draft buffers
        uint32_t SPEC_LOGITS = 0;                          // 2 rows for the verify batch
        uint32_t MTP_H = 0, MTP_X = 0, MTP_HB = 0;        // pending h, MTP stream, chunk h rows
        // batched KV prime scratch: one row per chunk token
        uint32_t MTP_E = 0;   // [kPrefillMax][E] token embeddings of the chunk
        uint32_t MTP_INX = 0; // [kPrefillMax][2E] [enorm(emb) | hnorm(h_s)] per stream
        // Inkling-2 loop/mix arena (design §3.1). SC_STATE holds the per-slot conv state.
        uint32_t KRAW = 0, VRAW = 0, KCONV = 0, VCONV = 0, REL = 0, SINK = 0, TAU = 0;
        uint32_t NIN = 0, CTRL = 0, MIX = 0, MIX_CUR = 0, BNK = 0, MSGB = 0, MSGB_OUT = 0;
        uint32_t MSG = 0, BIAS = 0, SAVE = 0, AOUT = 0, FOUT = 0;
        uint32_t LCTRL = 0; // loop-control scratch: [2E] gate + [rank] down
        uint32_t TRACE = 0; // optional per-layer residual trace (AULTRAI_X_TRACE)
        uint32_t DSPARK_CAP = 0; // [kPrefillMax][planes][E] f32 capture staging (--draft)
        uint32_t LOOP_DBG = 0; // optional pass-1/2 stage arena (AULTRAI_INK_LOOP_DUMP)
        uint32_t total = 0;
    } act_off_;
    bool native_q4k_ = false;
    std::string q4k_only_; // debug: restrict native Q4_K to tensors matching this substring
    uint64_t emb_q_ = 0, emb_s_ = 0;      // token_embd (embedding lookup)
    uint64_t emb_file_off_ = 0;           // host mmap: absolute file offset of token_embd
    const uint8_t* emb_host_ = nullptr;   // host row-lookup pointer (raw quantized table)
    std::vector<uint8_t> emb_ram_;        // anonymous-RAM copy (no page faults/token)
    plat::MappedFile emb_map_;            // transient mapping used to build emb_ram_
    uint64_t head_q_ = 0, head_s_ = 0;    // output.weight if present, else token_embd
    uint8_t head_fmt_ = 0;                // 0 = Q8_0, 1 = native Q4_K (smaller lm_head)
    uint8_t emb_fmt_ = 0;                 // 0 = Q8_0, 1 = native Q4_K, 2 = raw quant (CPU dequant)
    uint8_t emb_type_ = 0;               // GGUF type of the raw token_embd
    uint32_t emb_rowbytes_ = 0;          // bytes per embedding row (raw)
    uint32_t out_norm_ = 0;               // wf offset (floats)
    // qwen4exp final hyper-connection mixer (replaces output_norm)
    uint64_t ohc_up_q_ = 0, ohc_dn_q_ = 0, ohc_up_s_ = 0, ohc_dn_s_ = 0;
    uint8_t fmt_ohc_up_ = 0, fmt_ohc_dn_ = 0;
    uint32_t ohc_norm_ = 0;
    // qwen4exp PLE raw table (kept in the GGUF mapping) + token n-gram history
    const uint8_t* ple_table_ = nullptr;
    std::vector<uint8_t> ple_ram_;  // host-RAM copy of the n-gram table (when it fits)
    uint64_t ple_row_bytes_ = 0, ple_rows_ = 0;
    uint32_t ple_type_ = 0;
    std::vector<int32_t> ple_tok_;
    std::vector<float> ple_hist_bak_; // spec rollback: PLE conv history snapshot
    GpuBuffer ple_hist_; // [ple_conv-1 * ple_ngram, hc*E] per sequence
    uint32_t invfreq_off_ = 0;
    uint32_t test_wf_off_ = 0;

    uint32_t pos_ = 0;
    bool kv_warned_ = false; // one [kv] refusal line per process
    int prefill_chunk_ = 256;
    int prefill_kv_span_ = 131072;
    int32_t n_vocab_ = 0;
    double gpu_ms_last_ = 0;
    bool profile_ = false;
    bool profile_pre_ = false;
    bool nobarrier_ = false;
    // AULTRAI_CHECK_GRAPH: which weight offsets (and row counts) the graph used
    std::unordered_map<uint64_t, uint32_t> graph_used_;
    void check_graph_coverage();
    int layers_override_ = 0;
    bool profile_done_ = false;
    uint32_t prof_idx_ = 0;
    std::vector<std::string> prof_labels_;
    struct ProfRec {
        VkCommandBuffer cb = VK_NULL_HANDLE;
        uint32_t n = 0;
        std::vector<std::string> labels;
    };
    std::vector<ProfRec> prof_recs_;
    double t_load_ = 0;
    uint64_t rng_state_ = 0;
};

} // namespace aul






