#include "model.h"
#include "model/internal.h"
#include "model/node_samples.h"
#include "platform.h"
#include "vk/iq3s_grid.h"
#include "vk/iq3xxs_tables.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <random>

namespace aul {

// qwen4exp fuses some projections that the engine keeps separate. Register row
// aliases up front; the normal qwen35 loader then sees the names it expects.
static void add_qwen4_aliases(GGUF& g) {
    if (g.get<std::string>("general.architecture", "") != "qwen4exp") return;
    const int n = g.get<int64_t>("qwen4exp.block_count", 0);
    const int group = g.get<int64_t>("qwen4exp.ssm.group_count", 0);
    const int state = g.get<int64_t>("qwen4exp.ssm.state_size", 0);
    const int dt = g.get<int64_t>("qwen4exp.ssm.time_step_rank", 0);
    const int qkv_rows = 2 * group * state + dt * state;
    for (int i = 0; i < n; i++) {
        std::string p = "blk." + std::to_string(i) + ".";
        if (const GGUFTensor* ba = g.find(p + "ssm_beta_alpha.weight"); ba && ba->ne.size() > 1) {
            const uint64_t half = ba->ne[1] / 2;
            g.add_row_alias(p + "ssm_beta_alpha.weight", p + "ssm_beta.weight", 0, half);
            g.add_row_alias(p + "ssm_beta_alpha.weight", p + "ssm_alpha.weight", half, half);
        }
        if (const GGUFTensor* ag = g.find(p + "attn_qkv_gate.weight");
            ag && ag->ne.size() > 1 && (int64_t)ag->ne[1] > qkv_rows) {
            g.add_row_alias(p + "attn_qkv_gate.weight", p + "attn_qkv.weight", 0, (uint64_t)qkv_rows);
            g.add_row_alias(p + "attn_qkv_gate.weight", p + "attn_gate.weight", (uint64_t)qkv_rows,
                            ag->ne[1] - (uint64_t)qkv_rows);
        }
    }
}

// Runtime caches go to the platform cache dir (%LOCALAPPDATA%\aultrai\cache |
// $XDG_CACHE_HOME/aultrai). Failure is harmless: the pipeline cache is optional.
static std::string pcache_path() {
    std::error_code ec;
    std::string dir = plat::cache_dir();
    std::filesystem::create_directories(dir, ec);
    return (std::filesystem::path(dir) / "aultrai_pcache.bin").string();
}








void Engine::init(const Options& opt) {
    double t0 = now_ms();
    model_path_ = opt.model;
    cfg.ctx = opt.ctx;
    gguf.open(opt.model, false, !opt.ple_path.empty());
    if (!opt.ple_path.empty()) {
        ple_gguf_.open(opt.ple_path, true, true);
        ple_external_ = true;
        logi("[mem] PLE/ngram table: external %s (mmap, rows read per token)",
             opt.ple_path.c_str());
    }
    add_qwen4_aliases(gguf);
    tok.load(gguf);
    load_config();
    // Vision projector: --mmproj wins; otherwise auto-discover mmproj-*.gguf
    // next to the text model. Only qwen4exp consumes image embeddings today.
    {
        std::string mp = opt.mmproj;
        const bool mp_explicit = !mp.empty();
        if (mp.empty() && arch_ == "qwen4exp" && !getenv("AULTRAI_NO_AUTO_MMPROJ"))
            mp = Vision::discover(model_path_);
        if (!mp.empty() && arch_ != "qwen4exp") {
            if (mp_explicit)
                fail("--mmproj: '%s' is a vision projector, but the text arch is '%s'",
                     mp.c_str(), arch_.c_str());
            logi("[mmproj] auto-attach skipped: text arch is '%s'", arch_.c_str());
        } else if (!mp.empty()) {
            auto v = std::make_unique<Vision>();
            std::string verr;
            if (!v->load(mp, verr)) {
                if (mp_explicit)
                    fail("--mmproj %s: %s", mp.c_str(), verr.c_str());
                logi("[mmproj] auto-attach skipped: %s", verr.c_str());
            } else {
                const Vision::Cfg& vc = v->config();
                logi("[mmproj] %dpx patch%d hidden%d %d blocks -> %d tokens/image",
                     vc.image_size, vc.patch, vc.hidden, vc.blocks, vc.tokens);
                logi("[mmproj] %s%s", mp.c_str(), mp_explicit ? "" : " (auto-discovered)");
                vision_ = std::move(v);
            }
        }
        mrope_ = vision_ != nullptr && arch_ == "qwen4exp";
    }
    // DSpark draft: --draft wins; otherwise auto-discover a compatible file
    // next to the model (AULTRAI_NO_AUTO_DRAFT disables the search). Discovery
    // is a host-only lookup; the fit guard runs later in alloc_buffers so a
    // draft that does not fit is skipped instead of failing the load.
    std::string draft_path = opt.draft;
    bool auto_draft = false;
    if (draft_path.empty() && !getenv("AULTRAI_NO_AUTO_DRAFT")) {
        dspark::DiscoverTarget dt;
        dt.arch = arch_;
        dt.layers = cfg.n_layers;
        dt.hidden = cfg.n_embd;
        dt.heads = cfg.n_heads;
        dt.kv_heads = cfg.n_kv_heads;
        dt.head_dim = cfg.head_dim;
        dt.ffn = cfg.n_ff;
        dt.vocab = cfg.n_vocab;
        draft_path = dspark::discover(model_path_, dt);
        auto_draft = !draft_path.empty();
    }
    // A draft that came from discovery or a UI/API request is a hint: an
    // incompatible target skips it with a log and loads the model normally.
    // Only an explicit --draft fails the load.
    const bool draft_soft = auto_draft || !opt.draft_explicit;
    if (!draft_path.empty()) {
        // P4.2: only for this target arch. Both checks run before
        // vk.init/alloc_buffers, so a bad file or a wrong target skips/fails
        // with nothing allocated on the GPU.
        if (arch_ != "minicpm5_moe" && arch_ != "muse-glimmer") {
            if (draft_soft) {
                logi("[dspark] %s skipped: target arch is '%s'",
                     auto_draft ? "auto-attach" : "requested draft", arch_.c_str());
                draft_path.clear();
            } else {
                fail("--draft: target arch is '%s'; draft requires minicpm5_moe or muse-glimmer",
                     arch_.c_str());
            }
        }
    }
    if (!draft_path.empty()) {
        // The draft's batched target-head read supports Q8_0 (0), Q5_K (2),
        // Q6_K (4), and IQ2_XXS-c66 (14).
        const GGUFTensor* oh = gguf.find("output.weight");
        const uint8_t head_fmt = oh ? native_fmt_of(oh->type) : 0;
        if (head_fmt != 0 && head_fmt != 2 && head_fmt != 4 && head_fmt != 14) {
            if (draft_soft) {
                logi("[dspark] %s skipped: target lm_head is fmt %d (need Q8_0/Q5_K/Q6_K/IQ2_c66)",
                     auto_draft ? "auto-attach" : "requested draft", (int)head_fmt);
                draft_path.clear();
            } else {
                fail("--draft %s: target lm_head %s is not supported by draft (need Q8_0/Q5_K/Q6_K/IQ2_c66)",
                     draft_path.c_str(), gguf_type_name(oh->type));
            }
        }
    }
    if (!draft_path.empty()) {
        std::string derr;
        dspark_ = dspark::DSparkCtx::load(draft_path, cfg.n_layers, derr);
        if (!dspark_) {
            if (draft_soft) {
                logi("[dspark] %s skipped: %s",
                     auto_draft ? "auto-attach" : "requested draft", derr.c_str());
                draft_path.clear();
            } else {
                fail("--draft %s: %s", draft_path.c_str(), derr.c_str());
            }
        } else {
            dspark_auto_ = draft_soft;
            std::string ids;
            for (size_t k = 0; k < dspark_->layers().size(); k++)
                ids += (k ? "," : "") + std::to_string(dspark_->layers()[k]);
            logi("[dspark] draft %s: %d planes, capture layers [%s] (0-based)%s",
                 draft_path.c_str(), dspark_->planes(), ids.c_str(),
                 dspark_->layers_overridden() ? " from AULTRAI_DSPARK_LAYERS" : "");
        }
    }
    if (opt.verbose) {
        logi("[model] %s: %d layers, embd %d, ff %d, heads %d/%d, hd %d, vocab %d",
             gguf.get<std::string>("general.name", "?").c_str(), cfg.n_layers, cfg.n_embd, cfg.n_ff,
             cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.n_vocab);
    }

    profile_ = opt.profile;
    profile_pre_ = opt.profile; // --profile also times the prefill graph
    layers_override_ = opt.layers;
    nobarrier_ = opt.nobarrier;
    layers_loaded_ = (opt.layers > 0 && opt.layers < cfg.n_layers) ? opt.layers : cfg.n_layers;
    has_mtp_ = opt.mtp && (cfg.n_layers_all > cfg.n_layers) && layers_loaded_ == cfg.n_layers;
    mtp_on_ = has_mtp_; // requested and actually available
    // Draft length: the MTP block runs mtp_n times, one batched trunk pass then
    // verifies mtp_n + 1 rows (the pending token + the drafts). On a bandwidth-bound
    // GPU the win comes from reading the weights once for several tokens.
    spec_n_draft_ = std::max(1, std::min(kMaxDraft, opt.mtp_n));
    spec_vm_ = spec_n_draft_ + 1;
    // Big-model mode (Janas-style): weights stay in the packed file, the page
    // cache keeps at most the budget. Env aliases keep old scripts working.
    stream_weights_ = opt.stream_weights || getenv("AULTRAI_STREAM_WEIGHTS") ||
                      getenv("AULTRAI_WEIGHT_CACHE") != nullptr;
    weight_cache_gb_ = opt.weight_cache_gb;
    auto_memory_ = opt.auto_memory || getenv("AULTRAI_AUTO_MEMORY") != nullptr;
    if (const char* e = getenv("AULTRAI_WEIGHT_CACHE_GB")) weight_cache_gb_ = atoi(e);
    if (opt.mtp && !has_mtp_) {
        // On by default, so every non-qwen4 model lands here: say so once and run
        // the normal decode path. Requesting MTP must never fail a load.
        if (cfg.n_layers_all <= cfg.n_layers)
            logi("[mtp] off: this file has no nextn/MTP block - decoding without speculation");
        else
            logi("[mtp] off: nextn block present but layers %d/%d loaded",
                 layers_loaded_, cfg.n_layers);
    }
    if (layers_loaded_ != cfg.n_layers)
        logi("[model] partial load: %d of %d layers (output will NOT match the full model)",
             layers_loaded_, cfg.n_layers);
    vk.init(opt.validation);
    if (vision_) {
        vision_->upload(vk);
        vision_->release_host(); // one F16 copy in VRAM, no duplicate host copy
    }
    vk.load_pipeline_cache(pcache_path().c_str());
    prefill_chunk_ = std::max(1, std::min(opt.prefill_chunk, kPrefillMax));
    prefill_kv_span_ = std::max(1, opt.prefill_kv_span);
    if (const char* rp = getenv("AULTRAI_REPEAT_PENALTY")) repeat_penalty_ = (float)atof(rp);
    if (const char* e = getenv("AU_MTP_H_RAW")) mtp_h_raw_ = atoi(e) != 0;
    // 2026-10-29: batched prefill is now numerically correct for hybrid (SSM)
    // models at any chunk size -- the dense int8 GEMMs used to silently drop
    // token rows above TMAX=32, and the Q4_K/Q8 dense mats now run through the
    // FP16 coopmat path with a token-block fallback. No clamp needed anymore.
    // qwen35 (27B) only fits when Q4_K stays 4-bit (17 GiB vs ~25 GiB dequantized)
    native_q4k_ = opt.native_q4k || caps_.hybrid || caps_.moe;
    if (native_q4k_ && !opt.native_q4k && caps_.hybrid)
        logi("[mem] qwen35: native Q4_K enabled automatically (needed to fit in memory)");
    if (const char* e = getenv("AUL_Q4K_ONLY")) q4k_only_ = e;
    alloc_buffers();
    repack_weights();
    if (arch_ == "llama" && !wq_cache_valid_ && cfg.n_rot > 0 && !getenv("AULTRAI_NO_LLAMA_QK_UNPERM")) {
        // GGUF `llama` tensors permute attn_q/attn_k head rows for adjacent-pair RoPE (2*j, 2*j+1);
        // invert once into split-half order (j, j + n_rot/2) before committing any weight cache.
        const uint32_t E = (uint32_t)cfg.n_embd, hd = (uint32_t)cfg.head_dim, nr = (uint32_t)cfg.n_rot, hr = nr / 2u;
        auto row_sz = [&](uint8_t fmt, uint64_t& qrb, uint64_t& srb) {
            qrb = fmt ? (uint64_t)(E / 256u) * (uint64_t)fmt_row_uvec(fmt) * 16ull : (uint64_t)E;
            srb = (fmt == 0) ? (uint64_t)(E / 32u) * 2ull : (fmt == 4) ? (uint64_t)(E / 256u) * 2ull : 0ull;
        };
        auto unperm = [&](uint64_t qoff, uint64_t soff, uint8_t fmt, uint32_t nh) {
            uint64_t qrb = 0, srb = 0; row_sz(fmt, qrb, srb);
            std::vector<uint8_t> sq((size_t)(nh * hd * qrb)), dq(sq.size()), ss((size_t)(nh * hd * srb)), ds(ss.size());
            wq_read(sq.data(), qoff, sq.size());
            if (srb) memcpy(ss.data(), (const uint8_t*)ws_.ptr + soff, ss.size());
            for (uint32_t h = 0; h < nh; h++) {
                const uint32_t b = h * hd;
                for (uint32_t d = 0; d < hd; d++) {
                    const uint32_t s = (d < hr) ? (b + 2u * d) : (d < nr) ? (b + 2u * (d - hr) + 1u) : (b + d);
                    memcpy(dq.data() + (size_t)(b + d) * qrb, sq.data() + (size_t)s * qrb, (size_t)qrb);
                    if (srb) memcpy(ds.data() + (size_t)(b + d) * srb, ss.data() + (size_t)s * srb, (size_t)srb);
                }
            }
            wq_write(qoff, dq.data(), dq.size());
            if (srb) memcpy((uint8_t*)ws_.ptr + soff, ds.data(), ds.size());
        };
        for (int i = 0; i < layers_loaded_; i++) {
            const Layer& L = layers_[(size_t)i];
            if (L.is_ssm || L.is_conv || !L.has_rope) continue;
            uint64_t qrb = 0, srb = 0; row_sz(L.fmt_qkv, qrb, srb);
            const uint32_t qr = (uint32_t)cfg.n_heads * hd;
            unperm(L.qkv_q, L.qkv_s, L.fmt_qkv, (uint32_t)cfg.n_heads);
            unperm(L.k_q ? L.k_q : (L.qkv_q + (uint64_t)qr * qrb), L.k_q ? L.k_s : (L.qkv_s + (uint64_t)qr * srb),
                   L.k_q ? L.fmt_k : L.fmt_qkv, (uint32_t)cfg.n_kv_heads);
        }
        wq_flush(); vk.flush(ws_);
        logi("[mem] llama: unpermuted Q/K head rows (%d/%d heads, rope %d) to split-half RoPE", cfg.n_heads, cfg.n_kv_heads, cfg.n_rot);
    }
    if (dspark_) dspark_load_weights(); // P4.3: BF16 draft -> F16 weights + F32 norms
    if (dspark_ && dspark_auto_)
        logi("[dspark] auto-attached %s", dspark_->info().path.c_str());
    bool gguf_released = false;
    if (wq_file_mode_) {
        // Only a freshly repacked cache needs the ready flag + 20 GB flush;
        // doing it on a reused cache stalls startup for minutes.
        if (!wq_cache_valid_) wq_commit_cache();
        // Free the GGUF mmap before the import: it is the largest transient
        // allocation in the create path (10+ GB for Inkling) and pushed the 16k
        // stream load over the RAM limit. The PLE table needs it kept.
        if (!opt.keep_gguf && (!caps_.qwen4 || ple_external_)) {
            gguf.release_data();
            gguf_released = true;
            logi("[mem] GGUF mmap released before import (metadata kept)");
        }
        wq_import_chunks();
    }
    if (!opt.keep_gguf) {
        if (caps_.qwen4 && !ple_external_)
            logi("[mem] GGUF mmap kept for the PLE n-gram table");
        else if (!gguf_released) {
            gguf.release_data();
            logi("[mem] GGUF mmap released (metadata kept)");
        }
    }
    if (emb_fmt_ == 2 && emb_file_off_) {
        // token_embd is a lookup table: keep it in system memory and fault in
        // one row per token instead of pinning ~1 GB of VRAM.
        const GGUFTensor* temb = gguf.find("token_embd.weight");
        std::string merr;
        if (gguf.streaming && temb) {
            emb_ram_.resize((size_t)temb->nbytes);
            gguf.read_tensor(*temb, 0, emb_ram_.data(), (size_t)temb->nbytes);
            emb_host_ = emb_ram_.data();
            logi("[mem] token_embd: %.0f MB loaded to host RAM via streaming read (0 B VRAM)",
                 (double)emb_ram_.size() / 1048576.0);
        } else if (!temb || !plat::map_file(model_path_, emb_file_off_, temb->nbytes, 0, false, false,
                                     emb_map_, merr)) {
            fail("token_embd: host mmap failed (%s + %llu)", merr.c_str(),
                 (unsigned long long)emb_file_off_);
        } else {
            // A random 4 KiB row fault on a 12 GB mapping costs milliseconds on a cold
            // cache. Copy the (small) table into anonymous RAM once: every later row
            // read is a plain memory access. ~1 GB host RAM, still zero VRAM.
            emb_ram_.resize((size_t)temb->nbytes);
            memcpy(emb_ram_.data(), emb_map_.data, (size_t)temb->nbytes);
            plat::unmap_file(emb_map_);
            emb_host_ = emb_ram_.data();
            logi("[mem] token_embd: copied %.0f MB to anonymous RAM (host, one row/token)",
                 (double)emb_ram_.size() / 1048576.0);
        }
    }
    {
        std::vector<GpuBuffer*> bl = {&wq_, &ws_, &wf_, &act_, &aq_, &asc_, &dyn_, &kc_, &vc_};
        for (int c = 0; c < 15; c++) bl.push_back(&wqx_[c]); // bindings 9..23 (chunks 1..15)
        bl.push_back(&asum_);                       // binding 24
        bl.push_back(ssm_state_.buf ? &ssm_state_ : &dyn_); // binding 25
        bl.push_back(ssm_conv_.buf ? &ssm_conv_ : &dyn_);   // binding 26
        bl.push_back(iq3_grid_.buf ? &iq3_grid_ : &dyn_);   // binding 27 (IQ3_S grid)
        bl.push_back(iq3xxs_tbl_.buf ? &iq3xxs_tbl_ : &dyn_); // binding 28 (IQ3_XXS tables)
        bl.push_back(wsc_.buf ? &wsc_ : &dyn_);              // binding 29 (compact expert side data)
        bl.push_back(&af16_);                                // binding 30 (fp16 activations, coopmat)
        bl.push_back(dspark_ ? &dspark_w_ : &wscratch_);     // binding 31 (fp16 weights/scratch)
        while ((int)bl.size() < 32) bl.push_back(&dyn_); // unused slots
        bl.push_back((caps_.ds41 && ds41_slots_.buf) ? &ds41_slots_ : &dyn_); // binding 32: SLOTS
        bl.push_back((caps_.ds41 && ds41_comp_state_.buf) ? &ds41_comp_state_ : &dyn_); // binding 33: compressor state
        bind_list_ = bl;
        vk.bind_all(bl);
    }
    create_pipelines();
    if (vision_) {
        // Eager warmup: build the encoder graph and run one synthetic image so
        // capabilities.vision is only ever advertised after a real graph run.
        // The projector's bind swaps vk.ds; restore the engine's afterwards.
        std::string werr;
        std::vector<uint8_t> warm(32u * 32u * 3u, 128);
        std::vector<float> warm_out;
        const bool wok = vision_->init_graph(vk, dyn_) &&
                         vision_->encode(warm.data(), 32, 32, warm_out, werr);
        vk.bind_all(bind_list_);
        if (wok) {
            logi("[mmproj] vision graph ready (warmup %.1f ms, %zu values)", vision_->last_ms(),
                 warm_out.size());
        } else {
            logi("[mmproj] vision graph warmup failed (%s); vision disabled, text unaffected",
                 werr.c_str());
            vision_->release(vk);
            vision_.reset();
            mrope_ = false;
        }
    }
    autotune_load(); // PERF-AUTOTUNE: measure/cache the dense tile per device
    if (caps_.ds41) {
        logi("[ds41] dynamic per-layer MoE streaming graph ready");
    } else     if (caps_.inkling) {
        // M1: one M=1 emitter; prefill() falls back to token-by-token ingest().
        build_inkling_graph(true, -1);  // cmd_dec_
        build_inkling_graph(false, -1); // cmd_dec_nohead_
    } else {
    build_graph(true);
    build_graph(false);
    if (has_mtp_) {
        build_mtp_graph(true);  // drafter: layer + head + argmax
        build_mtp_graph(false); // ingest: same layer, no lm_head read
        build_spec_graph();
        build_prefill_graph(false, spec_vm_); // one batched pass verifies pending + drafts
        build_mtp_prime_graph();              // batched prompt KV prime (qwen4exp)
        logi("[mtp] speculative decoding on: %d draft(s), %d-row verify pass, h = %s",
             spec_n_draft_, spec_vm_, mtp_h_raw_ ? "raw (as trained)" : "output-normalized");
    }
    // capture with M = the ACTUAL runtime chunk (mrows==-2, was kPrefillMax): a
    // chunk-512 run on a kPrefillMax-1024 build processed 1024 grid rows for 512
    // tokens - quantize has no dyn[4] mask, half the work was garbage rows
    // (pp512 184.9 -> 160.7 t/s, measured 2026-10-31).
    build_prefill_graph(true, -2);
    build_prefill_graph(false, -2);
    if (const char* nsnode = getenv("AULTRAI_DUMP_NODE"); nsnode && *nsnode) {
        const char* nsdir = getenv("AULTRAI_DUMP_DIR");
        ns_ = new NodeSampler(*this, nsnode, (nsdir && *nsdir) ? nsdir : ".agents/samples");
    }
    build_prefill_graph(true, -1);  // decode: M=1 grids, batched numerics
    build_prefill_graph(false, -1);
    if (!caps_.inkling) build_prefill_graph(false, 32, &cmd_pre_small_); // short prompts
    if (!caps_.inkling) build_prefill_graph(true, 32, &cmd_pre_small_head_); // short prompts + head
    if (!caps_.inkling) build_prefill_graph(false, 8, &cmd_pre_tiny_); // tiny prompts (<=8)
    if (!caps_.inkling) build_prefill_graph(true, 8, &cmd_pre_tiny_head_); // tiny prompts + head
    }
    if (dspark_) {
        build_dspark_graph();  // P4.3: ctx projection + 7-row draft block
        build_dspark_verify(); // P4.5: 8-row target verify + batched head
    }

    start_ram_guard();
    trim_memory(1);

    t_load_ = now_ms() - t0;
    logi("[model] ready in %.0f ms (gpu mem %.0f MB)", t_load_, vk.mem_used_mb);
}































































void Engine::shutdown() {
    ds41_stream_.shutdown();
    stop_ram_guard();
    delete ns_;
    ns_ = nullptr;
    if (vk.dev) {
        vkDeviceWaitIdle(vk.dev);
        if (vision_) {
            vision_->release(vk);
            vision_.reset();
        }
        vk.save_pipeline_cache(pcache_path().c_str());
        if (cmd_) {
            vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cmd_);
            cmd_ = VK_NULL_HANDLE;
        }
        if (cmd_nohead_) {
            vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cmd_nohead_);
            cmd_nohead_ = VK_NULL_HANDLE;
        }
        if (cmd_pre_) {
            vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cmd_pre_);
            cmd_pre_ = VK_NULL_HANDLE;
        }
        if (cmd_pre_nohead_) {
            vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cmd_pre_nohead_);
            cmd_pre_nohead_ = VK_NULL_HANDLE;
        }
        if (cmd_pre_small_) {
            vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cmd_pre_small_);
            cmd_pre_small_ = VK_NULL_HANDLE;
        }
        if (cmd_pre_small_head_) {
            vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cmd_pre_small_head_);
            cmd_pre_small_head_ = VK_NULL_HANDLE;
        }
        if (cmd_pre_tiny_) {
            vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cmd_pre_tiny_);
            cmd_pre_tiny_ = VK_NULL_HANDLE;
        }
        if (cmd_pre_tiny_head_) {
            vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cmd_pre_tiny_head_);
            cmd_pre_tiny_head_ = VK_NULL_HANDLE;
        }
        VkPipeline pipes[] = {p_gemv_, p_gemv_q4k_, p_gemm_q4k_, p_quant_, p_rms_, p_rope_, p_kvstore_, p_attn_, p_swiglu_, p_add_, p_argmax_,
                              p_gemm_, p_rms_heads_, p_rms_last_, p_rope_b_, p_kvstore_b_, p_attn_pre_,
                              p_swiglu_b_, p_add_b_, p_gemm_f16_cm_iq2xxs_c66_,
                              p_gemm_f16_cm_q4k_, p_gemm_f16_cm_q2k_, p_gemm_f16_cm_q6k_,
                              p_gemv_iq2xxs_c66_m_, p_dflash_q4_0_m_, p_gemv_q5k_m_,
                              p_dflash_kv_, p_dflash_attn_};
        for (auto p : pipes)
            if (p) vkDestroyPipeline(vk.dev, p, nullptr);
        wq_release(); vk.release(ws_); vk.release(wf_); vk.release(act_);
        vk.release(aq_); vk.release(asc_); vk.release(asum_); vk.release(dyn_); vk.release(kc_); vk.release(vc_);
    }
    vk.shutdown();
}

} // namespace aul















