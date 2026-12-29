// Logit post-processing and sampling (shared by decode + verify).
#include "model.h"
#include "model/internal.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>

namespace aul {

uint32_t find_tools_anchor_len_tok(const Tokenizer& tok, const std::vector<int32_t>& prompt, uint32_t sys_anchor);
std::string build_shared_sysprefix_path(const std::string& session_ckpt_path, const std::string& model_path,
                                        const std::vector<int32_t>& prefix_ids, const char* tag);
bool context_checkpoint_probe_match(const std::string& path, const std::string& model_path,
                                    const std::string& arch, uint32_t cur_ctx,
                                    const std::vector<int32_t>& prompt, uint32_t min_len,
                                    std::string* out_resolved_path = nullptr,
                                    uint32_t* out_matched_len = nullptr);

// Repeat penalty (reference semantics: positive logits are divided, negative ones
// multiplied) over the recently generated tokens, plus the presence/frequency
// penalties over the full context. Applied in place to one row of logits and
// shared with the speculative path, which needs it per verify row.
void Engine::apply_penalties(float* lg, int n_vocab, const std::vector<int32_t>& recent, float pen,
                             const PenaltyCounts& counts, float presence, float frequency) {
    apply_sampling_penalties(lg, n_vocab, counts, presence, frequency, recent, pen);
}

int32_t Engine::sample(float temp, int top_k, float top_p, uint64_t& rng) {
    // A forced token (reasoning budget think-close) wins over the logits and is
    // consumed once; the caller decodes it like any other sampled token.
    if (!forced_.empty()) {
        const int32_t t = forced_.front();
        forced_.erase(forced_.begin());
        return t;
    }
    // Greedy with neutral penalties: GPU argmax already wrote dyn[8] in 0.05 ms.
    if (temp <= 0.0f && repeat_penalty_ == 1.0f && presence_penalty_ == 0.0f &&
        frequency_penalty_ == 0.0f && !caps_.inkling && !caps_.ds41 &&
        !getenv("AULTRAI_DECODE_SEQ"))
        return argmax_last();
    // Repeat/presence/frequency penalties. Without them this model falls into
    // "fruit = fruit = fruit" / byte-token loops. Applied on the host because the
    // GPU argmax ran before the penalties were applied.
    apply_penalties(const_cast<float*>(logits()), n_vocab_, recent_, repeat_penalty_,
                    penalty_counts_, presence_penalty_, frequency_penalty_);
    return sample_row(logits(), temp, top_k, top_p, rng);
}

int32_t Engine::sample_row(const float* lg, float temp, int top_k, float top_p, uint64_t& rng) {
    if (temp <= 0.0f) {
        // greedy over the (already penalized) logits
        int best = 0;
        for (int i = 1; i < n_vocab_; i++)
            if (lg[i] > lg[best]) best = i;
        return best;
    }
    // Only the top candidates ever matter, so never touch the whole vocab with
    // float work: one max pass + a partial selection over indices, then softmax
    // on a few dozen values (this used to cost ~230 ms/token on UMA).
    const int n = n_vocab_;
    // Keep only the best `want` logits in a small min-heap while scanning once:
    // no 600 KB scratch array, no expf over the whole vocab.
    // top_k <= 0 means "no top-k cut": keep a wide pool so top-p still sees a
    // realistic tail (max(top_k,1) used to turn 0 into a hidden top-8 cut).
    const int want = std::max(8, std::min(n, top_k > 0 ? top_k + 8 : 256));
    static std::vector<std::pair<float, int>> heap;
    heap.clear();
    heap.reserve((size_t)want + 1);
    float maxv = lg[0];
    for (int i = 0; i < n; i++) {
        float v = lg[i];
        if (v > maxv) maxv = v;
        if ((int)heap.size() < want) {
            heap.emplace_back(v, i);
            std::push_heap(heap.begin(), heap.end(), std::greater<>());
        } else if (v > heap.front().first) {
            std::pop_heap(heap.begin(), heap.end(), std::greater<>());
            heap.back() = {v, i};
            std::push_heap(heap.begin(), heap.end(), std::greater<>());
        }
    }
    static std::vector<std::pair<float, int>> cand;
    cand.clear();
    cand.reserve(heap.size());
    for (auto& kv : heap) cand.emplace_back(expf((kv.first - maxv) / temp), kv.second);
    std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    if (top_k > 0 && top_k < (int)cand.size()) cand.resize((size_t)top_k);
    double sum = 0;
    for (auto& c : cand) sum += c.first;
    if (top_p > 0.0f && top_p < 1.0f) {
        double acc = 0;
        size_t cut = cand.size();
        for (size_t i = 0; i < cand.size(); i++) {
            acc += cand[i].first / sum;
            if (acc >= top_p) {
                cut = i + 1;
                break;
            }
        }
        cand.resize(cut);
        sum = 0;
        for (auto& c : cand) sum += c.first;
    }
    double r = (double)(xorshift64(rng) >> 11) / (double)(1ull << 53);
    double acc = 0;
    for (auto& c : cand) {
        acc += c.first / sum;
        if (r <= acc) return c.second;
    }
    return cand.back().second;
}

std::vector<int32_t> Engine::generate(const std::vector<int32_t>& prompt, int n_predict, float temp,
                                      int top_k, float top_p, uint64_t seed,
                                      const std::function<void(int32_t, bool)>& on_token,
                                      const std::function<bool()>& should_stop, float presence,
                                      float frequency, float repetition, uint32_t resume_from,
                                      const std::string& context_ckpt_path, bool save_context) {
    const float saved_repeat = repeat_penalty_;
    if (repetition >= 0.0f) repeat_penalty_ = repetition;
    presence_penalty_ = presence;
    frequency_penalty_ = frequency;
    in_generate_reset_ = true;
    reset();
    in_generate_reset_ = false;
    // DSpark modes (a loaded --draft is still required for the weights):
    //   1    force the full 7-draft block on;
    //   auto / unset  adaptive controller (default when --draft is attached);
    //   0    off, plain decode.
    // Its draft context is primed from a full prefill, so when active it takes
    // precedence over the MCP5-PX1 resume path below.
    const char* dsp_env = dspark_ && !has_mtp_ ? getenv("AULTRAI_DSPARK") : nullptr;
    bool force_on = false, auto_mode = false;
    if (dspark_ && !has_mtp_) {
        if (dsp_env && !strcmp(dsp_env, "1"))
            force_on = true;
        else if (!dsp_env || !*dsp_env || !strcmp(dsp_env, "auto"))
            auto_mode = true;
    }
    const bool use_dspark = force_on || auto_mode;
    const bool dspark_draft_off = use_dspark && dspark_ && dspark_l_.ctx_window > 0 &&
                                  ((int)prompt.size() + dspark_ndraft_ + 1 > dspark_l_.ctx_window);
    const char* pr_env = getenv("AULTRAI_PREFIX_REUSE");
    const bool prefix_env_on =
        getenv("AULTRAI_NO_PREFIX_REUSE") == nullptr &&
        !(pr_env && std::strcmp(pr_env, "0") == 0);
    if (think_close_id_ < 0) think_close_id_ = tok.token_id("</think>");
    const bool ram_prefix_on =
        !prompt.empty() && prefix_env_on && !caps_.inkling && !caps_.ds41 &&
        arch_ != "gemma4" && (!use_dspark || dspark_draft_off);
    const std::vector<uint64_t> cur_img_tags =
        ram_prefix_on ? prefix_build_img_tags(prompt.size()) : std::vector<uint64_t>();
    const bool disk_prefix_on =
        ram_prefix_on && !context_ckpt_path.empty();
    const uint32_t anchor_len = ram_prefix_on ? prefix_find_anchor_len(prompt) : 0u;
    const uint64_t anchor_isig =
        (ram_prefix_on && anchor_len > 0u) ? prefix_img_sig(cur_img_tags, anchor_len) : 0ull;
    const uint32_t tools_anchor_len =
        (ram_prefix_on && anchor_len > 0u) ? find_tools_anchor_len_tok(tok, prompt, anchor_len) : 0u;
    const std::string sys_prefix_path =
        (disk_prefix_on && anchor_len > 0u && anchor_len < prompt.size() && anchor_isig == 0ull)
            ? build_shared_sysprefix_path(
                  context_ckpt_path, model_path_,
                  std::vector<int32_t>(prompt.begin(), prompt.begin() + anchor_len), "sysprefix")
            : std::string();
    const std::string tools_prefix_path =
        (disk_prefix_on && tools_anchor_len > 0u && tools_anchor_len < prompt.size() &&
         prefix_img_sig(cur_img_tags, tools_anchor_len) == 0ull)
            ? build_shared_sysprefix_path(
                  context_ckpt_path, model_path_,
                  std::vector<int32_t>(prompt.begin(), prompt.begin() + tools_anchor_len), "toolsprefix")
            : std::string();

    uint32_t start = resume_from;
    bool prefix_restored = false;
    if (ram_prefix_on && start == 0u) {
        int matched_slot = -1;
        start = prefix_match_any(prompt, cur_img_tags, &matched_slot);
        if (disk_prefix_on) {
            auto try_disk = [&](const std::string& pth, const char* label) -> bool {
                if (pth.empty()) return false;
                const uint32_t want_min = (start > 0u) ? (start + 64u) : 1u;
                std::string resolved;
                uint32_t cand_len = 0u;
                if (!context_checkpoint_probe_match(pth, model_path_, arch_, (uint32_t)cfg.ctx,
                                                    prompt, want_min, &resolved, &cand_len))
                    return false;
                if (prefix_img_sig(cur_img_tags, cand_len) != 0ull) return false;
                uint32_t glen = 0; uint64_t cbytes = 0; std::string ckerr;
                if (context_checkpoint_load_generic(resolved, prompt, &glen, &cbytes, &ckerr) && glen > start) {
                    start = glen; matched_slot = -1; prefix_restored = true;
                    logi("[context] restored %s%s (%u tokens, %.1f MB)",
                         label, resolved.c_str(), glen, (double)cbytes / 1048576.0);
                    return true;
                }
                return false;
            };
            const bool got_sess = try_disk(context_ckpt_path, "");
            if (!got_sess && !sys_prefix_path.empty() && start + 64u < anchor_len)
                try_disk(sys_prefix_path, "shared ");
            if (!got_sess && !tools_prefix_path.empty() && start + 64u < tools_anchor_len)
                try_disk(tools_prefix_path, "shared ");
        }
        if (!prefix_restored && start > 0u && matched_slot >= 0) {
            prefix_restore_slot(matched_slot);
            prefix_restored = true;
            logi("[prefix] reuse %u/%zu (slot=%d, img=%d, rope=%u)",
                 start, prompt.size(), matched_slot, (int)prompt_mrope_, rope_pos_);
        }
    } else if (!ram_prefix_on &&
               (caps_.hybrid || caps_.shortconv || caps_.inkling || caps_.qwen4 || has_mtp_ ||
                use_dspark || start >= prompt.size())) {
        start = 0;
    }
    if (start >= prompt.size()) { start = 0; prefix_restored = false; }
    if (start && !prefix_restored) { pos_ = start; rope_pos_ = start; }

    recent_.clear();
    penalty_counts_.clear();
    if ((presence_penalty_ != 0.0f || frequency_penalty_ != 0.0f) &&
        getenv("AULTRAI_PENALIZE_PROMPT") != nullptr)
        for (int32_t id : prompt)
            if (id >= 0 && !tok.is_eog(id)) penalty_counts_[id]++;
    if (seed == 0) seed = 0x9E3779B97F4A7C15ull;
    uint64_t rng = seed;
    stats = {};
    dspark_window_logged_ = false;
    double t0 = now_ms();

    auto save_disk_state = [&](const std::vector<int32_t>& ids) {
        if (!disk_prefix_on || !save_context || ids.empty()) return;
        if (prefix_img_sig(cur_img_tags, ids.size()) != 0ull) return;
        uint64_t cbytes = 0;
        std::string ckerr;
        if (context_checkpoint_save_generic(context_ckpt_path, ids, &cbytes, &ckerr)) {
            stats.ctx_saved_tokens = (int)ids.size();
            stats.ctx_saved_bytes = cbytes;
            logi("[context] saved %s (%zu tokens, %.1f MB)",
                 context_ckpt_path.c_str(), ids.size(), (double)cbytes / 1048576.0);
        } else {
            logi("[context] save failed (%s): %s", context_ckpt_path.c_str(), ckerr.c_str());
        }
    };

    auto file_absent = [](const std::string& p) {
        if (p.empty()) return false;
        std::error_code ec;
        return !std::filesystem::is_regular_file(std::filesystem::path(p), ec);
    };
    auto save_shared_disk_anchor = [&](const std::string& dst_path, const std::vector<int32_t>& ids, const char* label) {
        if (!disk_prefix_on || !save_context || dst_path.empty() || ids.empty()) return;
        if (prefix_img_sig(cur_img_tags, ids.size()) != 0ull) return;
        const double tck = now_ms(); uint64_t cbytes = 0; std::string ckerr;
        if (context_checkpoint_save_generic(dst_path, ids, &cbytes, &ckerr))
            logi("[context] saved shared %s %s (%zu tokens, %.1f MB in %.0f ms)",
                 label, dst_path.c_str(), ids.size(), (double)cbytes / 1048576.0, now_ms() - tck);
    };
    bool need_anchor = ram_prefix_on && anchor_len > start && anchor_len + 16u < prompt.size() && anchor_isig == 0ull;
    bool need_sys_disk = disk_prefix_on && save_context && anchor_len > start &&
                         anchor_len + 16u < prompt.size() && anchor_isig == 0ull && file_absent(sys_prefix_path);
    bool need_tools_disk = disk_prefix_on && save_context && tools_anchor_len > start &&
                           tools_anchor_len + 16u < prompt.size() && tools_anchor_len != anchor_len &&
                           prefix_img_sig(cur_img_tags, tools_anchor_len) == 0ull && file_absent(tools_prefix_path);
    if (need_anchor) {
        for (const auto& s : prefix_slots_) {
            if (s.is_anchor && s.valid && s.ids.size() == (size_t)anchor_len &&
                s.img_sig == 0ull &&
                std::equal(s.ids.begin(), s.ids.end(), prompt.begin())) {
                need_anchor = false;
                break;
            }
        }
    }
    const uint32_t turn_end_len = ram_prefix_on ? prefix_find_turn_end_len(prompt) : 0u;
    bool need_turn_end = ram_prefix_on && turn_end_len > start &&
                         turn_end_len < prompt.size() && turn_end_len != anchor_len;
    // Disk snapshot prefers exact turn_end_len (BPE-safe end of user/tool turn),
    // falling back to anchor_len or total - 32 for non-ChatML prompts.
    uint32_t disk_snap_len = 0u;
    if (disk_prefix_on && save_context && prompt.size() > 64u) {
        if (turn_end_len > start && turn_end_len < prompt.size() &&
            prefix_img_sig(cur_img_tags, turn_end_len) == 0ull)
            disk_snap_len = turn_end_len;
        else if (anchor_len > start && anchor_len < prompt.size() && anchor_isig == 0ull)
            disk_snap_len = anchor_len;
        else if (prompt.size() > start + 48u &&
                 prefix_img_sig(cur_img_tags, prompt.size() - 32u) == 0ull)
            disk_snap_len = (uint32_t)(prompt.size() - 32u);
    }

    if (!prompt.empty()) {
        if (use_dspark && !dspark_draft_off) {
            const int P = (int)prompt.size();
            dspark_hist_ = prompt;
            dspark_ctx_done_ = (int)start;
            for (int r = (int)start; r < P;) {
                int n = std::min(256, P - r);
                if (r > 0) {
                    const uint64_t budget = (uint64_t)kPrefillMax * (uint64_t)prefill_kv_span_;
                    while (n > 1 && (uint64_t)n * ((uint64_t)r + (uint64_t)n) > budget) n >>= 1;
                }
                std::vector<int32_t> chunk(prompt.begin() + r, prompt.begin() + r + n);
                prefill(chunk, r + n == P);
                dspark_ctx_features(r, 0, n);
                r += n;
            }
        } else if (ram_prefix_on) {
            std::vector<uint32_t> cuts;
            if (need_anchor || need_sys_disk) cuts.push_back(anchor_len);
            if (need_tools_disk) cuts.push_back(tools_anchor_len);
            if (need_turn_end) cuts.push_back(turn_end_len);
            if (disk_snap_len > start && disk_snap_len < prompt.size()) cuts.push_back(disk_snap_len);
            std::sort(cuts.begin(), cuts.end());
            cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
            uint32_t cur = start;
            for (uint32_t cp : cuts) {
                if (cp <= cur || cp >= prompt.size()) continue;
                const std::vector<int32_t> seg(prompt.begin() + cur, prompt.begin() + cp);
                prefill(seg, false);
                live_kv_record(cur, seg.data(), cur_img_tags.data() + cur, seg.size());
                const std::vector<int32_t> prefix_ids(prompt.begin(), prompt.begin() + cp);
                if (need_tools_disk && cp == tools_anchor_len) {
                    save_shared_disk_anchor(tools_prefix_path, prefix_ids, "toolsprefix");
                    need_tools_disk = false;
                }
                if ((need_anchor || need_sys_disk) && anchor_len > 0u && cp == anchor_len) {
                    if (need_anchor) {
                        prefix_store_slot(prefix_ids, true, 0ull);
                        logi("[prefix] anchor saved (%u tokens)", anchor_len);
                        need_anchor = false;
                    }
                    if (need_sys_disk) {
                        save_shared_disk_anchor(sys_prefix_path, prefix_ids, "sysprefix");
                        need_sys_disk = false;
                    }
                }
                if (need_turn_end && cp == turn_end_len) {
                    prefix_store_slot(prefix_ids, false, prefix_img_sig(cur_img_tags, cp));
                    need_turn_end = false;
                }
                if (disk_snap_len > 0u && cp == disk_snap_len) {
                    save_disk_state(prefix_ids);
                    disk_snap_len = 0u;
                }
                cur = cp;
            }
            if (cur < prompt.size()) {
                const std::vector<int32_t> tail(prompt.begin() + cur, prompt.end());
                prefill(tail, true);
                live_kv_record(cur, tail.data(), cur_img_tags.data() + cur, tail.size());
            }
        } else if (start) {
            const std::vector<int32_t> suffix(prompt.begin() + start, prompt.end());
            prefill(suffix, true);
        } else {
            prefill(prompt, true);
        }
    }
    if (ram_prefix_on && !prompt.empty() && pos_ == prompt.size()) {
        prefix_store_slot(prompt, false, prefix_img_sig(cur_img_tags, prompt.size()));
    }
    stats.prefill_ms = now_ms() - t0;
    stats.prefill_tokens = (int)(prompt.size() - (size_t)start);
    stats.ttft_ms = stats.prefill_ms;

    std::vector<int32_t> out;
    out.reserve((size_t)n_predict);
    double gpu_sum = 0;
    double td0 = now_ms();
    if (has_mtp_ && !prompt_mrope_ && !prompt.empty()) {
        // MTP speculative decoding. Unlike the reference default (--spec-type none) this
        // runs at any temperature: the drafts are greedy guesses from the nextn block,
        // but every row of the verify pass is decided by the target's own sampler, so
        // the accepted sequence is exactly what the target would have produced.
        double ts0 = now_ms();
        int32_t t = sample(temp, top_k, top_p, rng);
        dbg_sample += now_ms() - ts0;
        int produced = 0;
        bool first = true;
        int32_t acc[kMaxDraft + 1];
        // Speculation is only a win when enough drafts get accepted; on prompts
        // where the drafter disagrees often the verify pass is pure overhead. Track
        // the running acceptance and fall back to plain decode (one weight pass per
        // token, exactly the non-MTP path) when it stays below break-even.
        bool spec_on = true;
        int s_rounds = 0, s_drafts = 0, s_hits = 0;
        while (produced < n_predict && (ignore_eog || !tok.is_eog(t)) && !kv_full()) {
            if (should_stop && should_stop()) break;
            // the verify batch writes vm rows of KV/state - refuse to run off the end
            if ((int)(pos_ + (uint32_t)spec_vm_) > cfg.ctx) spec_on = false;
            if (!spec_on || !forced_.empty()) {
                // Emit the pending token first (it was sampled by the previous step
                // and never went through spec_round), then extend the trunk by it.
                // A forced token (reasoning budget) takes this plain step once so
                // it is ingested exactly like a normal decode token.
                out.push_back(t);
                push_recent(t);
                if (on_token) on_token(t, first);
                first = false;
                produced++;
                if (produced >= n_predict) break;
                double tp = now_ms();
                const uint32_t ppos = pos_;
                ingest(t, true);
                if (ram_prefix_on) live_kv_record(ppos, &t, nullptr, 1u);
                gpu_sum += gpu_ms_last_;
                t = sample(temp, top_k, top_p, rng);
                dbg_sample += now_ms() - tp;
                if (!ignore_eog && tok.is_eog(t)) break;
                continue;
            }
            const int a0 = stats.spec_accepted;
            int32_t nxt = tok.eos_id;
            double tr0 = now_ms();
            const uint32_t m_p0 = pos_;
            int n = spec_round(t, temp, top_k, top_p, rng, spec_n_draft_, acc, &nxt);
            gpu_sum += now_ms() - tr0;
            if (n <= 0) break;
            if (ram_prefix_on) live_kv_record(m_p0, acc, nullptr, (size_t)n);
            for (int k = 0; k < n && produced < n_predict; k++) {
                if (!ignore_eog && tok.is_eog(acc[k])) { produced = n_predict; break; }
                out.push_back(acc[k]);
                if (on_token) on_token(acc[k], first);
                first = false;
                produced++;
            }
            s_rounds++;
            s_drafts += spec_n_draft_;
            s_hits += stats.spec_accepted - a0;
            if (s_rounds >= 6 && s_hits * 2 < s_drafts) spec_on = false;
            t = nxt;
        }
    } else if (use_dspark && !dspark_draft_off && !prompt.empty()) {
        // DSpark proposal + target verify. Auto starts with a short k=2 probe;
        // two consecutive full short acceptances enable the wide block
        // (dspark_ndraft_), a wide round with <2 accepted drops back to short.
        // A failing draft is put on cooldown instead of being killed for the
        // whole request, so a bad <think> stretch does not disable it forever.
        double ts0 = now_ms();
        int32_t t = sample(temp, top_k, top_p, rng);
        dbg_sample += now_ms() - ts0;
        int produced = 0;
        bool first = true;
        int32_t acc[dspark::kMaxBlockRows + 1];
        int s_rounds = 0, s_drafts = 0, s_hits = 0;
        int short_rounds = 0, long_rounds = 0, low = 0;
        // Measured acceptance (accepted/k) drives the block-width choice. The
        // draft's own confidence/margin is only the fast entry hint; it says
        // nothing about whether the target actually agrees.
        float acc_ema = 0.65f;
        int consec_full_short = 0;
        // Tail-margin gate: the draft's top1-top2 margin over positions 3..7 is
        // already host-resident from the markov pass. High margin -> the long
        // verify is worth it; low -> the break-even short probe. No extra sync.
        float conf_enter = 2.2f;
        if (const char* ce = getenv("AULTRAI_DSPARK_CONF")) {
            conf_enter = (float)atof(ce);
            if (conf_enter < 0.0f) conf_enter = 0.0f;
        }
        const float conf_stay = conf_enter > 0.4f ? conf_enter - 0.4f : 0.0f;
        // Below conf_exit the draft's tail is so uncertain that even the short
        // verify loses; put drafting on cooldown.
        const float conf_exit = conf_enter > 0.6f ? conf_enter - 0.6f : 0.0f;
        const bool dflash_mode = !dspark_->info().has_markov;
        bool long_mode = force_on || dflash_mode;
        // Low measured acceptance puts drafting to sleep for a bounded number
        // of tokens instead of disabling it for the rest of the request. When
        // it wakes, it starts again with the cheap short probe.
        const int kCooldown = 16;
        int plain_cooldown = 0;
        double spec_ms = 0;
        while (produced < n_predict && (ignore_eog || !tok.is_eog(t)) && !kv_full()) {
            if (should_stop && should_stop()) break;
            // Never dispatch past the resolved context, stay on plain decode
            // when auto has decided this request is not draft-friendly, and fall
            // back to plain decode once the context passes the draft's bounded
            // ctx window (the draft cache does not hold older positions).
            const int dspark_ctx_window = dspark_l_.ctx_window;
            const bool cooling = auto_mode && plain_cooldown > 0;
            const bool forced_step = !forced_.empty(); // reasoning budget think-close
            const uint32_t need_rows = (uint32_t)(dspark_ndraft_ + 1);
            if ((int)(pos_ + need_rows) > cfg.ctx ||
                (int)(pos_ + need_rows) > dspark_ctx_window ||
                cooling || forced_step) {
                if (!dspark_window_logged_ &&
                    (int)(pos_ + need_rows) > dspark_ctx_window &&
                    (int)(pos_ + need_rows) <= cfg.ctx) {
                    logi("[dspark] ctx window %d rows passed at pos %u: plain decode for the rest",
                         dspark_ctx_window, pos_);
                    dspark_window_logged_ = true;
                }
                if (cooling) plain_cooldown--;
                out.push_back(t);
                push_recent(t);
                if (on_token) on_token(t, first);
                first = false;
                produced++;
                if (produced >= n_predict) break;
                double tp = now_ms();
                const uint32_t ppos = pos_;
                ingest(t, true);
                gpu_sum += gpu_ms_last_;
                if (cooling || forced_step) {
                    // Keep the draft history and H_ctx aligned while asleep so
                    // it can resume with the same context it would have had
                    // (same for a forced token spent on the plain path).
                    dspark_hist_.push_back(t);
                    dspark_ctx_features((int)ppos, 0, 1);
                }
                t = sample(temp, top_k, top_p, rng);
                dbg_sample += now_ms() - tp;
                if (!ignore_eog && tok.is_eog(t)) break;
                if (cooling && plain_cooldown == 0) {
                    long_mode = dflash_mode;
                    acc_ema = 0.5f;
                    s_rounds = s_drafts = s_hits = 0;
                    consec_full_short = 0;
                    low = 0;
                }
                continue;
            }
            const int a0 = stats.spec_accepted;
            int32_t nxt = tok.eos_id;
            int32_t drafts[dspark::kMaxDraftRows];
            const double tr0 = now_ms();
            dspark_propose(t, drafts);
            // Per-step gate (current draft, host-resident; no extra sync):
            // enter long above conf_enter, stay until the margin falls below
            // conf_stay for two consecutive steps.
            bool want_long = force_on;
            if (auto_mode && !dflash_mode) {
                if (long_mode) {
                    if (dspark_conf_ < conf_stay) {
                        // One low step drops to short; two consecutive below
                        // conf_exit mean this request is not worth drafting.
                        long_mode = false;
                        if (dspark_conf_ < conf_exit && ++low >= 4) plain_cooldown = kCooldown;
                    } else {
                        low = 0;
                    }
                } else if (dspark_conf_ >= conf_enter && (s_rounds < 2 || acc_ema >= 0.45f)) {
                    // Margin is only the entry hint: once we have measured
                    // acceptance, a high margin cannot override a low hit rate
                    // (that is what kept the wide block on the wrong prompts).
                    long_mode = true;
                    low = 0;
                } else if (dspark_conf_ < conf_exit) {
                    if (++low >= 4) plain_cooldown = kCooldown;
                } else {
                    low = 0;
                }
                want_long = long_mode;
            } else if (auto_mode) {
                want_long = long_mode;
            }
            const bool short_block = !want_long;
            const int k = want_long ? dspark_ndraft_ : dspark_short_k_;
            const int n = dspark_verify_round(t, drafts, k, temp, top_k, top_p, rng, acc, &nxt,
                                              short_block);
            spec_ms += now_ms() - tr0;
            gpu_sum += now_ms() - tr0;
            if (n <= 0) break;
            for (int j = 0; j < n && produced < n_predict; j++) {
                if (!ignore_eog && tok.is_eog(acc[j])) { produced = n_predict; break; }
                out.push_back(acc[j]);
                if (on_token) on_token(acc[j], first);
                first = false;
                produced++;
            }
            const int accepted = stats.spec_accepted - a0;
            s_rounds++;
            s_drafts += k;
            s_hits += accepted;
            if (short_block) short_rounds++; else long_rounds++;
            acc_ema = 0.70f * acc_ema + 0.30f * ((float)accepted / (float)std::max(1, k));
            // Block width: a long round pays for k rows and only wins when the
            // prefix keeps at least 2 drafts and the running rate stays above
            // break-even; promote back on measured acceptance, not on margin.
            if (auto_mode && !dflash_mode) {
                if (want_long) {
                    if (accepted < 2 || (s_rounds >= 3 && acc_ema < 0.35f)) {
                        long_mode = false;
                        low = 0;
                        consec_full_short = 0;
                    }
                } else {
                    consec_full_short = (accepted == k) ? consec_full_short + 1 : 0;
                    if (consec_full_short >= 2 && acc_ema >= 0.45f) long_mode = true;
                }
                // A draft round costs ~90 ms; if the first two probes cannot
                // recover even a third of the drafts, plain decode wins for a
                // while. Cooldown, not a permanent kill: it wakes later.
                if ((s_rounds >= 4 && s_hits * 4 < s_drafts) ||
                    (s_rounds >= 6 && acc_ema < 0.20f))
                    plain_cooldown = kCooldown;
            } else if (auto_mode) {
                if (want_long) {
                    if (s_rounds >= 3 && acc_ema < 0.25f) {
                        long_mode = false;
                        consec_full_short = 0;
                    }
                } else if (accepted == k || (s_rounds >= 2 && acc_ema >= 0.50f)) {
                    long_mode = true;
                }
                if ((s_rounds >= 4 && s_hits * 4 < s_drafts) ||
                    (s_rounds >= 5 && acc_ema < 0.20f))
                    plain_cooldown = kCooldown;
            }
            t = nxt;
        }
        if (stats.spec_rounds)
            logi("[dspark] %s | %d rounds (%d short, %d long) | drafts accepted %.1f%% | "
                 "%.2f emitted/step | %.2f ms/round (spec only)",
                 force_on ? "force" : "auto", stats.spec_rounds, short_rounds, long_rounds,
                 100.0 * stats.spec_accepted / std::max(1, stats.spec_drafts),
                 1.0 + (double)stats.spec_accepted / stats.spec_rounds,
                 spec_ms / stats.spec_rounds);
    } else
    for (int i = 0; i < n_predict; i++) {
        if (should_stop && should_stop()) break;
        if (kv_full()) break;
        if (const char* tk = getenv("AU_GEN_TOPK")) {
            int K = atoi(tk);
            if (K <= 0) K = 10;
            const float* lg = logits();
            std::vector<int> idx;
            idx.reserve((size_t)K);
            for (int32_t j = 0; j < n_vocab_; j++) {
                float v = lg[j];
                auto it = std::lower_bound(idx.begin(), idx.end(), j,
                                           [&](int32_t a, int32_t b) { return lg[a] > lg[b]; });
                if ((int)idx.size() < K) idx.insert(it, j);
                else if (it != idx.end()) { idx.insert(it, j); idx.pop_back(); }
            }
            const float top = idx.empty() ? 0.0f : lg[idx[0]];
            printf("[topk] step=%d", i);
            for (int32_t id : idx) printf(" %d=%.4f", id, (double)(lg[id] - top));
            printf("\n");
        }
        double ts0 = now_ms();
        int32_t t = sample(temp, top_k, top_p, rng);
        dbg_sample += now_ms() - ts0;
        if (!ignore_eog && tok.is_eog(t)) break;
        out.push_back(t);
        push_recent(t);
        if (on_token) on_token(t, i == 0);
        if (i + 1 < n_predict) {
            const uint32_t ppos = pos_;
            ingest(t, true);
            if (ram_prefix_on) live_kv_record(ppos, &t, nullptr, 1u);
            gpu_sum += gpu_ms_last_;
        }
    }
    stats.decode_ms = now_ms() - td0;
    stats.gpu_ms = gpu_sum;
    stats.decode_tokens = (int)out.size();
    stats.kv_pos = (int)pos_;
    if (getenv("AU_GEN_IDS")) {
        printf("genids:");
        for (int32_t id : out) printf(" %d", id);
        printf("\n");
    }
    repeat_penalty_ = saved_repeat;
    clear_image_prompt();
    return out;
}

} // namespace aul
