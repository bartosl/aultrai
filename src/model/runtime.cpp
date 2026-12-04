// Inference drivers: embed lookup, decode step, chunked prefill, reset.
#include "model.h"
#include "model/internal.h"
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
    if (emb_fmt_ == 2) { // raw quantized rows, dequantized on the CPU (one row/token)
        std::vector<uint8_t> row((size_t)emb_rowbytes_);
        wq_read(row.data(), emb_q_ + (uint64_t)token * emb_rowbytes_, emb_rowbytes_);
        dequant_blocks(emb_type_, row.data(), E, out);
        if (getenv("AULTRAI_DBG_EMB"))
            logi("[dbg] emb tok=%d type=%d rb=%u raw=%02x%02x%02x%02x out=%.4f %.4f %.4f %.4f",
                 token, (int)emb_type_, emb_rowbytes_, row[0], row[1], row[2], row[3], out[0], out[1],
                 out[2], out[3]);
        return;
    }
    if (emb_fmt_) { // native Q4_K embedding table (untied models only)
        const uint8_t* p = wq_ptr(emb_q_ + (size_t)token * (E / 256) * 144);
        dequant_blocks(12, p, E, out);
        return;
    }
    const uint8_t* q = wq_ptr(emb_q_ + (size_t)token * E);
    const uint16_t* s = (const uint16_t*)((const uint8_t*)ws_.ptr + emb_s_ + (size_t)token * blocks * 2);
    for (int b = 0; b < blocks; b++) {
        float d = half_to_float(s[b]);
        for (int i = 0; i < 32; i++) out[b * 32 + i] = (float)(int8_t)q[b * 32 + i] * d;
    }
}

void Engine::embed_row(int32_t token, int row) {
    embed_to(token, act_off_.X + (uint32_t)row * (uint32_t)cfg.n_embd);
}

void Engine::run_token(int32_t token, bool need_logits) {
    double t0 = now_ms();
    embed_row(token);
    vk.flush(act_);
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
    vk.flush(dyn_);
    double t2 = now_ms();
    // Decode runs through the M=1 batched graph: bit-consistent with prefill,
    // which teacher-forced parity proved to match baseline (the seq MoE gemv
    // path drifted ~0.06 residual/layer and caused early-EOS truncation).
    const bool dec_batch = cmd_dec_ != VK_NULL_HANDLE && !getenv("AULTRAI_DECODE_SEQ");
    vk.submit(dec_batch ? (need_logits ? cmd_dec_ : cmd_dec_nohead_)
                        : (need_logits ? cmd_ : cmd_nohead_));
    vk.wait();
    double t3 = now_ms();
    vk.invalidate(act_);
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
    if (has_mtp_) mtp_ingest(std::vector<int32_t>{token}, pos_);
    if (const char* de = getenv("AULTRAI_DUMP_EACH")) {
        vk.invalidate(dyn_);
        FILE* f = fopen(de, "ab");
        if (f) { dump_row_state(f, pos_); fclose(f); }
    }
    pos_++;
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
    // Default ON (2026-10-31): teacher-forced baseline parity proved the batched
    // grouped MoE graph is the ACCURATE one; the per-token gemv path drifts
    // ~0.06/layer and truncated chat with an early EOS. AULTRAI_MOE_NO_BATCH=1
    // restores the old path for A/B.
    for (const auto& L : layers_) {
        if (!L.rt_q && !L.ge_q) continue; // no experts in this layer
        for (uint8_t f : {L.fmt_ge, L.fmt_ue, L.fmt_de})
            if (f != 0 && f != 1 && f != 4 && f != 5 && f != 7 && f != 20 && f != 22) {
                if (getenv("AULTRAI_MOE_B_DEBUG")) logi("[moe] batch disabled: fmt %u", (unsigned)f);
                return false;
            }
    }
    if (getenv("AULTRAI_CHECK_GRAPH") || getenv("AULTRAI_MOE_B_DEBUG"))
        logi("[moe] batch path %s", "enabled");
    return true;
}

void Engine::prefill(const std::vector<int32_t>& tokens, bool need_logits) {
    // The batched graph used to disagree with the decode path in the MoE router
    // (it picked different experts). Both graphs now compute the router with the
    // same GEMM kernel, and the per-layer X comparison matches, so the batched
    // path is the default again. AULTRAI_NO_BATCHED_PREFILL=1 forces the old
    // token-by-token prefill (slower, but a useful A/B switch).
    if (caps_.hybrid && getenv("AULTRAI_NO_BATCHED_PREFILL")) {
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
    size_t off = 0;
    bool prefill_head_ran = false; // which graph the chunks actually submitted
    while (off < use.size()) {
        const int m = std::min<int>(prefill_chunk_, (int)(use.size() - off));
        const bool last = (off + (size_t)m == use.size());
        double tA = ph ? now_ms() : 0.0;
        for (int r = 0; r < m; r++) embed_row(use[off + (size_t)r], r);
        double tB = ph ? now_ms() : 0.0;
        vk.flush(act_);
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
        vk.flush(dyn_);
        const bool head = need_logits && tail < 0 && last;
        prefill_head_ran = prefill_head_ran || head;
        double tD = ph ? now_ms() : 0.0;
        vk.submit(head ? cmd_pre_ : cmd_pre_nohead_);
        vk.wait();
        if (ph) logi("[phases] chunk m=%d embed=%.1f flushAct=%.1f dynFlush=%.1f submit+wait=%.1f ms",
                     m, tB - tA, tC - tB, tD - tC, now_ms() - tD);

        if (has_mtp_) {
            std::vector<int32_t> chunk(use.begin() + (long)off, use.begin() + (long)(off + (size_t)m));
            mtp_ingest(chunk, pos_);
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
        off += (size_t)m;
        if (head) {
            vk.invalidate(act_);
            vk.invalidate(dyn_);
            if (getenv("AULTRAI_DBG_X")) {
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
    if (profile_pre_ && profile_ && !profile_done_ && !getenv("AULTRAI_PROFILE_DEC")) {
        profile_done_ = true;
        dump_profile(prefill_head_ran ? cmd_pre_ : cmd_pre_nohead_);
    }
    if (tail >= 0) ingest(tail, true);
}

void Engine::reset() {
    pos_ = 0;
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
            vk.flush(act_);
        }
    }
    // The MTP block is trained with a zero-padded h for the first position; leaving a
    // stale h here cost the first drafts after prefill their accuracy (rank 22+ misses).
    if (has_mtp_) {
        memset((float*)act_.ptr + act_off_.MTP_H, 0, (size_t)cfg.n_embd * 4);
        vk.flush(act_);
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
