// Inference drivers: embed lookup, decode step, chunked prefill, reset.
#include "model.h"
#include "model/internal.h"
#include "model/node_samples.h"
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace aul {
void Engine::embed_to(int32_t token, uint32_t off) {
    const int E = cfg.n_embd;
    if (getenv("AULTRAI_EMB_CONST")) { // debug: constant embedding, isolates the graph
        float* o = (float*)act_.ptr + off;
        for (int i = 0; i < E; i++) o[i] = 0.5f;
        return;
    }
    const int blocks = E / 32;
    float* out = (float*)act_.ptr + off;
    // Muse weightless embedding RMSNorm (eps = rms_eps) + Granite embedding_scale.
    // AULTRAI_MUSE_NO_EMBNORM=1 disables the embedding norm for A/B numerical checks.
    auto apply_emb_scale = [&]() {
        if (arch_ == "muse-glimmer" && !getenv("AULTRAI_MUSE_NO_EMBNORM")) {
            double ss = 0.0;
            for (int i = 0; i < E; i++) ss += (double)out[i] * (double)out[i];
            const float rstd = 1.0f / std::sqrt((float)(ss / (double)E) + cfg.rms_eps);
            for (int i = 0; i < E; i++) out[i] *= rstd;
        }
        if (cfg.emb_scale != 1.0f)
            for (int i = 0; i < E; i++) out[i] *= cfg.emb_scale;
    };
    if (emb_fmt_ == 2) { // raw quantized rows, dequantized on the CPU (one row/token)
        const uint8_t* src = nullptr;
        std::vector<uint8_t> row((size_t)emb_rowbytes_);
        if (emb_host_) {
            src = emb_host_ + (size_t)token * emb_rowbytes_;
        } else {
            wq_read(row.data(), emb_q_ + (uint64_t)token * emb_rowbytes_, emb_rowbytes_);
            src = row.data();
        }
        dequant_blocks(emb_type_, src, E, out);
        apply_emb_scale();
        if (getenv("AULTRAI_DBG_EMB"))
            logi("[dbg] emb tok=%d type=%d rb=%u raw=%02x%02x%02x%02x out=%.4f %.4f %.4f %.4f",
                 token, (int)emb_type_, emb_rowbytes_, src[0], src[1], src[2], src[3], out[0], out[1],
                 out[2], out[3]);
        return;
    }
    if (emb_fmt_) { // native Q4_K embedding table (untied models only)
        const uint8_t* p = wq_ptr(emb_q_ + (size_t)token * (E / 256) * 144);
        dequant_blocks(12, p, E, out);
        apply_emb_scale();
        return;
    }
    const uint8_t* q = wq_ptr(emb_q_ + (size_t)token * E);
    const uint16_t* s = (const uint16_t*)((const uint8_t*)ws_.ptr + emb_s_ + (size_t)token * blocks * 2);
    for (int b = 0; b < blocks; b++) {
        float d = half_to_float(s[b]);
        for (int i = 0; i < 32; i++) out[b * 32 + i] = (float)(int8_t)q[b * 32 + i] * d;
    }
    apply_emb_scale();
}

void Engine::embed_row(int32_t token, int row) {
    embed_to(token, act_off_.X + (uint32_t)row * (uint32_t)cfg.n_embd);
}

// qwen4exp PLE: hash the last n-gram of tokens, gather ple_n_heads rows of
// 128 values from the shared table, and flatten head-major into [E] floats.
// The hash runs on the CPU because it is int64 xor; only 16 x 128 values/token.
void Engine::ple_row(int32_t token, uint32_t out_off) {
    if (!caps_.qwen4 || !ple_table_ || cfg.ple_n_heads <= 0) return;
    const int ngram = cfg.ple_ngram, per = cfg.ple_heads_per_ngram, nh = cfg.ple_n_heads;
    const int eos = cfg.ple_eos;
    std::vector<int64_t> ctx((size_t)ngram);
    ctx[0] = token;
    bool cut = false;
    for (int s = 1; s < ngram; s++) {
        int32_t t = (ple_tok_.size() >= (size_t)s) ? ple_tok_[ple_tok_.size() - (size_t)s] : -1;
        cut = cut || t < 0 || t == eos;
        ctx[(size_t)s] = cut ? eos : t;
    }
    float* out = (float*)act_.ptr + out_off;
    for (int h = 0; h < nh; h++) {
        // head h belongs to n-gram size n = 2 + h/per
        const int n = 2 + h / per;
        uint64_t mixed = (uint64_t)ctx[0] * (uint64_t)cfg.ple_mult[0];
        for (int j = 1; j < n; j++)
            mixed ^= (uint64_t)ctx[(size_t)j] * (uint64_t)cfg.ple_mult[(size_t)j];
        const uint64_t row = mixed % (uint64_t)cfg.ple_vocab[(size_t)h] + cfg.ple_off[(size_t)h];
        if (row >= ple_rows_) continue;
        const uint8_t* p = ple_table_ + row * ple_row_bytes_;
        float* o = out + (size_t)h * (size_t)cfg.ple_head_dim;
        const int nblk = cfg.ple_head_dim / 32;
        if (ple_type_ == 2) { // Q4_0 fast path (the 4B table)
            for (int b = 0; b < nblk; b++) {
                uint16_t dh;
                memcpy(&dh, p + (size_t)b * 18, 2);
                const float d = half_to_float(dh);
                const uint8_t* q = p + (size_t)b * 18 + 2;
                for (int j = 0; j < 16; j++) {
                    o[b * 32 + j] = (float)((int)(q[j] & 0x0F) - 8) * d;
                    o[b * 32 + j + 16] = (float)((int)(q[j] >> 4) - 8) * d;
                }
            }
        } else if (ple_type_ == 8 || ple_type_ == 20 || ple_type_ == 30) { // Q8_0 / IQ4_NL / BF16
            dequant_blocks(ple_type_, p, cfg.ple_head_dim, o);
        } else {
            static bool warned = false;
            if (!warned) {
                logi("[ple] unsupported PLE type %u; n-gram features disabled", ple_type_);
                warned = true;
            }
        }
    }
    if (getenv("AULTRAI_DBG_PLE") && ple_type_ == 2) { // validate the real table rows against the reference hash
        for (int h = 0; h < nh; h++) {
            const int n = 2 + h / per;
            uint64_t mixed = (uint64_t)ctx[0] * (uint64_t)cfg.ple_mult[0];
            for (int j = 1; j < n; j++)
                mixed ^= (uint64_t)ctx[(size_t)j] * (uint64_t)cfg.ple_mult[(size_t)j];
            const uint64_t row = mixed % (uint64_t)cfg.ple_vocab[(size_t)h] + cfg.ple_off[(size_t)h];
            logi("[ple] tok=%d h=%d n=%d row=%llu v=%g %g %g %g", token, h, n,
                 (unsigned long long)row, out[h * cfg.ple_head_dim], out[h * cfg.ple_head_dim + 1],
                 out[h * cfg.ple_head_dim + 2], out[h * cfg.ple_head_dim + 3]);
        }
    }
    if (token == eos) {
        ple_tok_.clear();
    ds41_tok_hist_.clear();
    } else {
        ple_tok_.push_back(token);
        if ((int)ple_tok_.size() > ngram - 1) ple_tok_.erase(ple_tok_.begin());
    }
}

bool Engine::kv_full() {
    if ((int)pos_ < cfg.ctx) return false;
    if (!kv_warned_) {
        logi("[kv] pos %u >= ctx %d - refusing to write", pos_, cfg.ctx);
        kv_warned_ = true;
    }
    return true;
}

void Engine::run_token(int32_t token, bool need_logits) {
    if (kv_full()) return; // never submit a KV write past the cache
    if (caps_.ds41) { ds41_run_token(token, need_logits); return; }
    double t0 = now_ms();
    embed_row(token);
    if (caps_.qwen4) ple_row(token, act_off_.PLE_EMB);
    vk.flush_range(act_, (uint64_t)act_off_.X * 4, (uint64_t)cfg.n_embd * 4);
    if (caps_.qwen4)
        vk.flush_range(act_, (uint64_t)act_off_.PLE_EMB * 4, (uint64_t)cfg.n_embd * 4);
    if (getenv("AULTRAI_DBG_X")) {
        const float* a = (const float*)act_.ptr;
        logi("[dbg] X after embed+flush: %.5f %.5f %.5f %.5f", a[act_off_.X], a[act_off_.X + 1],
             a[act_off_.X + 2], a[act_off_.X + 3]);
    }
    double t1 = now_ms();
    uint32_t* dyn = (uint32_t*)dyn_.ptr;
    dyn[0] = pos_;
    dyn[1] = pos_ + 1;
    dyn[2] = 0;
    dyn[3] = 0;
    dyn[4] = 1;
    dyn[9] = pos_;
    dyn[10] = rope_pos_;
    dyn[11] = prompt_mrope_ ? 2u : 0u;
    // Active Split-K attention chunks for this decode position (attn_prefill
    // tile_k = 32 for head_dim 256, 64 otherwise; capped at ATTN_S_MAX=48).
    // dyn[6] is free; dyn[5] holds the MoE compact-list offset set at allocation.
    const uint32_t chunk_k = (cfg.head_dim == 256) ? 32u : 64u;
    uint32_t active_splits = (pos_ + 1u + chunk_k - 1u) / chunk_k;
    if (active_splits < 1u) active_splits = 1u;
    if (active_splits > 48u) active_splits = 48u;
    dyn[6] = active_splits;
    vk.flush(dyn_);
    double t2 = now_ms();
    // Decode runs through the M=1 batched graph: bit-consistent with prefill,
    // which teacher-forced parity proved to match the reference (the seq MoE gemv
    // path drifted ~0.06 residual/layer and caused early-EOS truncation).
    const bool dec_batch = cmd_dec_ != VK_NULL_HANDLE && !getenv("AULTRAI_DECODE_SEQ");
    vk.submit(dec_batch ? (need_logits ? cmd_dec_ : cmd_dec_nohead_)
                        : (need_logits ? cmd_ : cmd_nohead_));
    vk.wait();
    double t3 = now_ms();
    // The host reads only the logits (and X in the debug build) after the wait;
    // a full-arena invalidate is hundreds of MB per token. Captures and dumps
    // still need the whole arena.
    static const bool dbg_x = getenv("AULTRAI_DBG_X") != nullptr;
    static const bool ink_dump = getenv("AULTRAI_INK_LOOP_DUMP") != nullptr;
    static const bool dump_each = getenv("AULTRAI_DUMP_EACH") != nullptr;
    if (ns_ != nullptr || ink_dump || dump_each) {
        vk.invalidate(act_);
    } else {
        if (dbg_x)
            vk.invalidate_range(act_, (uint64_t)act_off_.X * 4, (size_t)cfg.n_embd * 4);
        if (need_logits)
            vk.invalidate_range(act_, (uint64_t)act_off_.LOGITS * 4, (size_t)n_vocab_ * 4);
    }
    // NODE-SAMPLES: the first M=1 token that ran the with-head decode graph is
    // the capture. finish() is a no-op on later tokens / when capture is off.
    if (ns_ && dec_batch && need_logits) ns_->finish();
    if (const char* ld = getenv("AULTRAI_INK_LOOP_DUMP")) dump_loop(ld);
    double t4 = now_ms();
    gpu_ms_last_ = t3 - t2;
    dbg_embed += t1 - t0;
    dbg_flush += t2 - t1;
    dbg_wait += t3 - t2;
    dbg_inv += t4 - t3;
    if (profile_ && !profile_done_) {
        profile_done_ = true;
        dump_profile((cmd_dec_ && !getenv("AULTRAI_DECODE_SEQ"))
                         ? (need_logits ? cmd_dec_ : cmd_dec_nohead_)
                         : (need_logits ? cmd_ : cmd_nohead_));
    }
    if (has_mtp_ && !prompt_mrope_) mtp_ingest(std::vector<int32_t>{token}, pos_);
    if (const char* de = getenv("AULTRAI_DUMP_EACH")) {
        vk.invalidate(dyn_);
        FILE* f = fopen(de, "ab");
        if (f) { dump_row_state(f, pos_); fclose(f); }
    }
    pos_++;
    rope_pos_++;
}

void Engine::ingest(int32_t token, bool need_logits) { run_token(token, need_logits); }

// Batched expert GEMV exists for Q4_K / Q6_K / Q8_0 and the compact IQ3 forms.
// 2026-10-30: the batched MoE block is NOT numerically equal to the sequential
// path for non-final token rows (state dump: L1 last-token X bit-exact, L2 sst
// diverges by 1.7 -> chat collapses to ","). Until that parity is found, the
// server runs the sequential-MoE prefill; AULTRAI_MOE_BATCH=1 re-enables the
// fast path for the parity investigation, AULTRAI_MOE_NO_BATCH still forces it.
bool Engine::moe_batch_ok() const {
    if (!cfg.n_expert || layers_.empty()) return true;
    if (getenv("AULTRAI_MOE_NO_BATCH")) return false;
    // Default ON (2026-10-31): teacher-forced reference parity proved the batched
    // grouped MoE graph is the ACCURATE one; the per-token gemv path drifts
    // ~0.06/layer and truncated chat with an early EOS. AULTRAI_MOE_NO_BATCH=1
    // restores the old path for A/B.
    for (const auto& L : layers_) {
        if (!L.rt_q && !L.ge_q) continue; // no experts in this layer
        for (uint8_t f : {L.fmt_ge, L.fmt_ue, L.fmt_de}) {
            // Q2_K (10) is opt-in: the grouped Q2_K prefill kernels are ~5.5x
            // faster (pp512 21 -> 118 t/s on qwen4exp) but the batched graph's
            // qwen4 PLE/HC state still drifts from the decode path, so the
            // sequential (decode-equivalent) prefill stays the default.
            const bool q2k_ok = (f == 10) && getenv("AULTRAI_MOE_BATCH_Q2K");
            if (!q2k_ok && f != 0 && f != 1 && f != 2 && f != 4 && f != 5 && f != 7 && f != 8 &&
                f != 9 && f != 11 && f != 12 && f != 13 && f != 20 && f != 22) {
                if (getenv("AULTRAI_MOE_B_DEBUG")) logi("[moe] batch disabled: fmt %u", (unsigned)f);
                return false;
            }
        }
    }
    if (getenv("AULTRAI_CHECK_GRAPH") || getenv("AULTRAI_MOE_B_DEBUG"))
        logi("[moe] batch path %s", "enabled");
    return true;
}

void Engine::prefill(const std::vector<int32_t>& tokens, bool need_logits) {
    if (caps_.ds41) {
        for (size_t i = 0; i < tokens.size(); i++)
            ingest(tokens[i], need_logits && i + 1 == tokens.size());
        return;
    }
    if (caps_.inkling) {
        // Inkling has no batched prefill graph; the M=1 decode graph runs once
        // per prompt token so the KV/conv state matches the reference.
        for (size_t i = 0; i < tokens.size(); i++)
            ingest(tokens[i], need_logits && i + 1 == tokens.size());
        return;
    }
    // The batched graph used to disagree with the decode path in the MoE router
    // (it picked different experts). Both graphs now compute the router with the
    // same GEMM kernel, and the per-layer X comparison matches, so the batched
    // path is the default again. AULTRAI_NO_BATCHED_PREFILL=1 forces the old
    // token-by-token prefill (slower, but a useful A/B switch).
    if (caps_.hybrid && (getenv("AULTRAI_NO_BATCHED_PREFILL") || tokens.size() < 2)) {
        for (size_t i = 0; i < tokens.size(); i++)
            ingest(tokens[i], need_logits && i + 1 == tokens.size());
        return;
    }
    if (cfg.n_expert && (!moe_batch_ok() || getenv("AULTRAI_MOE_NO_BATCH"))) {
        for (size_t i = 0; i < tokens.size(); i++)
            ingest(tokens[i], need_logits && i + 1 == tokens.size());
        return;
    }
    // The batched graph's last row can differ from the decode path (SSM chunk
    // boundary), which corrupts the first sampled token. Process the prefix in
    // batch and let the decode path handle the final token.
    std::vector<int32_t> toks = tokens;
    int32_t tail = -1;
    if (need_logits && toks.size() >= 2 && caps_.hybrid && !getenv("AULTRAI_NO_TAIL_DECODE")) {
        tail = toks.back();
        toks.pop_back();
    }
    const std::vector<int32_t>& use = toks;
    static const bool ph = getenv("AULTRAI_PHASES") != nullptr; // phase timing (diag)
    // Batched MTP KV prime (qwen4exp): mtp_ingest() used to run one full M=1 MTP
    // layer per prompt token inside this loop (a 20-25 % pp512 tax, see
    // PREFILL-1A-RESULTS.md). The prime graph does the same KV work for a whole
    // chunk in one batched pass. AULTRAI_MTP_PREFILL_OLD=1 restores the old
    // per-token ingest; AULTRAI_MTP_NO_PREFILL=1 skips priming entirely (diag).
    // Image prompts use mRoPE text positions that lag the KV slots, so the MTP
    // block's KV (which keys off dyn[0]) is not primed; speculation is skipped
    // for that generation in sampling.cpp.
    const bool mtp_prime = has_mtp_ && !prompt_mrope_ && cmd_mtp_prime_ != VK_NULL_HANDLE &&
                           getenv("AULTRAI_MTP_PREFILL_OLD") == nullptr &&
                           getenv("AULTRAI_MTP_NO_PREFILL") == nullptr;
    size_t off = 0;
    int chunk_no = 0;
    bool prefill_head_ran = false; // which graph the chunks actually submitted
    VkCommandBuffer ran_cb = VK_NULL_HANDLE;
    while (off < use.size()) {
        if (kv_full()) break;
        int m = std::min<int>(prefill_chunk_, (int)(use.size() - off));
        // Never cross the KV end; the final chunk is clamped to the remaining room.
        const int room = cfg.ctx - (int)pos_;
        if (m > room) m = room;
        // Bound one submission's work: attn_prefill3 streams the whole KV range
        // per query row, so rows*span grows with position. Keep
        // m*(pos+m) <= kPrefillMax*prefill_kv_span_ by shrinking the chunk.
        if (pos_ > 0) {
            const uint64_t budget = (uint64_t)kPrefillMax * (uint64_t)prefill_kv_span_;
            const uint64_t p = pos_;
            if ((uint64_t)m * (p + (uint64_t)m) > budget) {
                const double root = (-(double)p + std::sqrt((double)p * (double)p +
                                                            4.0 * (double)budget)) * 0.5;
                int capped = (int)root;
                if (capped < 1) capped = 1;
                if (capped < m) m = capped;
            }
        }
        logi("[prefill] chunk %d pos %u..%u", chunk_no, pos_, pos_ + (uint32_t)m - 1u);
        const bool last = (off + (size_t)m == use.size());
        double tA = ph ? now_ms() : 0.0;
        for (int r = 0; r < m; r++) embed_row(use[off + (size_t)r], r);
        if (prompt_mrope_) {
            // Overwrite the decoder input embeddings of the 576 image tokens
            // with the projector output (the token id itself is image_pad).
            const size_t per_img = (size_t)vision_->config().tokens *
                                   (size_t)vision_->config().proj_dim;
            for (int r = 0; r < m; r++) {
                const size_t gi = (size_t)pos_ + (size_t)r;
                if (gi >= tok_img_.size()) break;
                const int32_t im = tok_img_[gi];
                if (im < 0) continue;
                const size_t src = (size_t)im * per_img +
                                   (size_t)tok_img_i_[gi] * (size_t)cfg.n_embd;
                memcpy((float*)act_.ptr + act_off_.X + (uint32_t)r * cfg.n_embd,
                       img_emb_.data() + src, (size_t)cfg.n_embd * sizeof(float));
            }
        }
        if (mtp_prime) {
            // keep the chunk's token embeddings for the MTP eh_proj activations
            const uint32_t E = (uint32_t)cfg.n_embd;
            for (int r = 0; r < m; r++)
                memcpy((float*)act_.ptr + act_off_.MTP_E + (uint32_t)r * E,
                       (const float*)act_.ptr + act_off_.X + (uint32_t)r * E, (size_t)E * 4);
        }
        if (caps_.qwen4)
            for (int r = 0; r < m; r++)
                ple_row(use[off + (size_t)r], act_off_.PLE_EMB + (uint32_t)r * (uint32_t)cfg.n_embd);
        double tB = ph ? now_ms() : 0.0;
        vk.flush_range(act_, (uint64_t)act_off_.X * 4, (uint64_t)m * (uint64_t)cfg.n_embd * 4);
        if (mtp_prime)
            vk.flush_range(act_, (uint64_t)act_off_.MTP_E * 4,
                           (uint64_t)m * (uint64_t)cfg.n_embd * 4);
        if (caps_.qwen4)
            vk.flush_range(act_, (uint64_t)act_off_.PLE_EMB * 4,
                           (uint64_t)m * (uint64_t)cfg.n_embd * 4);
        double tC = ph ? now_ms() : 0.0;
        if (getenv("AULTRAI_DBG_X")) {
            const float* a = (const float*)act_.ptr;
            logi("[dbg] prefill X after embed+flush: %.5f %.5f %.5f %.5f (m=%d)",
                 a[act_off_.X], a[act_off_.X + 1], a[act_off_.X + 2], a[act_off_.X + 3], m);
        }
        uint32_t* dyn = (uint32_t*)dyn_.ptr;
        dyn[0] = pos_;              // first position of this chunk
        dyn[1] = pos_ + (uint32_t)m; // n_kv after the chunk
        dyn[2] = 0;
        dyn[3] = (uint32_t)(m - 1); // row of the last token in the chunk
        dyn[4] = (uint32_t)m;       // token rows actually valid in this chunk
        dyn[10] = rope_pos_;        // text position of the first row
        dyn[11] = prompt_mrope_ ? 1u : 0u;
        dyn[6] = 0u;                // prefill/verify: legacy 48-split attention
        if (prompt_mrope_) {
            const uint32_t cap = 65536u;
            for (int r = 0; r < m; r++) {
                const size_t gi = (size_t)pos_ + (size_t)r;
                uint32_t t, h, w;
                if (gi < tok_t_.size()) {
                    t = tok_t_[gi];
                    h = tok_h_[gi];
                    w = tok_w_[gi];
                } else {
                    t = h = w = rope_pos_ + (uint32_t)r;
                }
                dyn[imgpos_off_ + (uint32_t)r] = t;
                dyn[imgpos_off_ + cap + (uint32_t)r] = h;
                dyn[imgpos_off_ + 2u * cap + (uint32_t)r] = w;
            }
        }
        vk.flush(dyn_);
        const bool head = need_logits && tail < 0 && last;
        prefill_head_ran = prefill_head_ran || head;
        double tD = ph ? now_ms() : 0.0;
        VkCommandBuffer gcb = head ? cmd_pre_ : cmd_pre_nohead_;
        if (!getenv("AULTRAI_NO_SMALL_PREFILL")) {
            if (m <= 8) {
                if (head && cmd_pre_tiny_head_ != VK_NULL_HANDLE)
                    gcb = cmd_pre_tiny_head_;
                else if (!head && cmd_pre_tiny_ != VK_NULL_HANDLE)
                    gcb = cmd_pre_tiny_;
            } else if (m <= 32) {
                if (head && cmd_pre_small_head_ != VK_NULL_HANDLE)
                    gcb = cmd_pre_small_head_;
                else if (!head && cmd_pre_small_ != VK_NULL_HANDLE)
                    gcb = cmd_pre_small_;
            }
        }
        vk.submit(gcb);
        vk.wait();
        ran_cb = gcb;
        if (ph) logi("[phases] chunk m=%d embed=%.1f flushAct=%.1f dynFlush=%.1f submit+wait=%.1f ms",
                     m, tB - tA, tC - tB, tD - tC, now_ms() - tD);

        if (has_mtp_ && !prompt_mrope_) {
            if (mtp_prime) {
                // One batched pass over this chunk: writes the MTP block's K/V
                // for positions pos_..pos_+m-1 and the pending h. dyn[0]/[1]/[3]
                // /[4] still hold this chunk's geometry from the trunk submit.
                vk.submit((m <= 32 && cmd_mtp_prime_small_ != VK_NULL_HANDLE) ? cmd_mtp_prime_small_
                                                                             : cmd_mtp_prime_);
                vk.wait();
            } else if (getenv("AULTRAI_MTP_NO_PREFILL") == nullptr) {
                std::vector<int32_t> chunk(use.begin() + (long)off, use.begin() + (long)(off + (size_t)m));
                mtp_ingest(chunk, pos_);
            }
        }
        if (const char* dr = getenv("AULTRAI_DUMP_ROWS")) {
            vk.invalidate(act_);
            vk.invalidate(dyn_);
            FILE* f = fopen(dr, "ab");
            if (f) {
                for (uint32_t r = 0; r < (uint32_t)m; r++) dump_row_state(f, (uint32_t)(off + r));
                fclose(f);
            }
        }
        pos_ += (uint32_t)m;
        if (prompt_mrope_ && (size_t)pos_ <= tok_t_.size()) {
            const size_t last = (size_t)pos_ - 1u;
            rope_pos_ = std::max(tok_t_[last], std::max(tok_h_[last], tok_w_[last])) + 1u;
        } else {
            rope_pos_ += (uint32_t)m;
        }
        off += (size_t)m;
        chunk_no++;
        if (head) {
            vk.invalidate_range(act_, (uint64_t)act_off_.LOGITS * 4, (size_t)n_vocab_ * 4);
            vk.invalidate(dyn_);
            if (getenv("AULTRAI_DBG_X")) {
                vk.invalidate_range(act_, (uint64_t)act_off_.X * 4, (size_t)cfg.n_embd * 4);
                const float* a = (const float*)act_.ptr;
                logi("[dbg] X after graph+invalidate: %.5f %.5f %.5f %.5f", a[act_off_.X],
                     a[act_off_.X + 1], a[act_off_.X + 2], a[act_off_.X + 3]);
            }
        }
    }
    // Dump the prefill profile *before* the tail token runs the decode graph:
    // otherwise the decode step claims profile_done_ and we never see prefill
    // kernel times. Dump the graph that ACTUALLY ran - with tail-decode cmd_pre_
    // was never submitted, and vkGetQueryPoolResults(WAIT_BIT) on its unretired
    // queries hangs forever (this was the "--profile freezes prefill" bug).
    if (profile_pre_ && profile_ && !profile_done_ && !getenv("AULTRAI_PROFILE_DEC") && ran_cb) {
        profile_done_ = true;
        dump_profile(ran_cb);
    }
    if (tail >= 0) ingest(tail, true);
}

void Engine::reset() {
    if (!in_generate_reset_) {
        live_kv_ids_.clear();
        live_kv_img_.clear();
        prefix_slots_.clear();
    }
    forced_.clear(); // a stale forced token must never leak into the next request
    pos_ = 0; // KV reads restart at 0; stale entries past n_kv are never read (§4)
    rope_pos_ = 0;
    if (!image_pending_) prompt_mrope_ = false;
    if (caps_.qwen4) {
        const uint32_t hist_n = (uint32_t)((cfg.ple_conv - 1) * cfg.ple_ngram) *
                                (uint32_t)cfg.hc_count * (uint32_t)cfg.n_embd;
        memset((float*)act_.ptr + act_off_.PLE_HIST, 0, (size_t)hist_n * 4);
        vk.flush_range(act_, (uint64_t)act_off_.PLE_HIST * 4, (size_t)hist_n * 4);
    }
    ple_tok_.clear();
    // qwen35 recurrent state must start from zero for every sequence
    if (ssm_state_.buf) {
        memset(ssm_state_.ptr, 0, (size_t)ssm_state_.size);
        vk.flush(ssm_state_);
    }
    if (ssm_conv_.buf) {
        memset(ssm_conv_.ptr, 0, (size_t)ssm_conv_.size);
        vk.flush(ssm_conv_);
    }
    // LFM2 shortconv state (tail of the activation arena)
    if (caps_.shortconv && act_.buf) {
        const uint32_t n = act_off_.total - act_off_.SC_STATE;
        if (n) {
            memset((float*)act_.ptr + act_off_.SC_STATE, 0, (size_t)n * 4);
            vk.flush_range(act_, (uint64_t)act_off_.SC_STATE * 4, (size_t)n * 4);
        }
    }
    // Inkling loop conv state: [n_cache_slots][3][n_sconv_channels], one slice
    // per visit. Zero every slot so pass 1/2 starts without stale K/V/A/FFN taps.
    if (caps_.inkling && act_.buf) {
        const uint64_t n = (uint64_t)cfg.ink.n_cache_slots * 3ull *
                           (uint64_t)cfg.ink.n_sconv_channels;
        if (n) {
            memset((float*)act_.ptr + act_off_.SC_STATE, 0, (size_t)n * 4);
            vk.flush_range(act_, (uint64_t)act_off_.SC_STATE * 4, (size_t)n * 4);
        }
    }
    // The MTP block is trained with a zero-padded h for the first position; leaving a
    // stale h here cost the first drafts after prefill their accuracy (rank 22+ misses).
    if (has_mtp_) {
        memset((float*)act_.ptr + act_off_.MTP_H, 0, (size_t)cfg.n_embd * (caps_.qwen4 ? cfg.hc_count : 1) * 4);
        vk.flush_range(act_, (uint64_t)act_off_.MTP_H * 4, (size_t)cfg.n_embd * (caps_.qwen4 ? cfg.hc_count : 1) * 4);
    }
}

const float* Engine::logits() const {
    return (const float*)act_.ptr + act_off_.LOGITS;
}

int32_t Engine::argmax_last() {
    vk.invalidate(dyn_);
    const uint32_t* d = (const uint32_t*)dyn_.ptr;
    int best = (int)d[8];
    if (best < 0 || best >= n_vocab_) return 0;
    return best;
}

} // namespace aul
