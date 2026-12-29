#pragma once
#include "server.h"
#include "server/models.h"
#include "server/tools.h"
#include "model.h"
#include "model/load_error.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <filesystem>
#include <string>
#include <thread>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>

namespace aul {

namespace fs = std::filesystem;

extern std::atomic<bool> g_stop;
extern std::atomic<uint64_t> g_gen_epoch;
extern std::atomic<uint64_t> g_gen_stop;

struct App {
    std::timed_mutex eng; // serializes generation and model (re)loads; requests queue instead of 429
    std::unique_ptr<Engine> engine;
    std::string model_path, model_name, model_ple, model_draft, last_error;
    std::string models_dir = "models";
    ServeOptions opt;

    // Model (re)load state. Loading a multi-GB GGUF takes tens of seconds, so
    // the HTTP request returns immediately and the UI polls /api/info.
    std::mutex cfg_mu;
    std::mutex load_mu;
    std::mutex start_mu; // serializes start_load() calls
    std::atomic<int> load_state{0}; // 0 idle, 1 loading, 2 error
    LoadError load_err;             // structured reason when the last load failed
    std::string load_target, load_error, load_current, load_path, load_draft, load_arch;
    double load_started = 0;
    int load_ctx = 0;
    int load_weights_ram = -1; // % of weights kept in RAM for the current/last load (<0 = use opt)
    int load_mtp = -1;         // MTP requested for the current/last load (<0 = use opt)
    int load_mtp_n = 0;        // draft depth requested (<1 = use opt)
    int load_mtp_active = -1;  // 1 = engine speculates, 0 = off (no nextn block or disabled)
    // PORT-4 auto-fit overrides for the current load (-1 = server default).
    int load_layers = 0;           // >0 = load only a prefix (plan PARTIAL)
    int load_stream_override = -1; // 0/1 = force stream_weights off/on
    int load_auto_override = -1;   // 0/1 = force auto_memory off/on
    int load_cache_override = -1;  // weight_cache_gb when streaming
    bool load_autofit = false;     // this load was started from a plan
    int autofit_failures = 0;      // consecutive failed auto-fit loads (guard, max 2)
    std::thread load_thread;

    std::string models_dir_get() {
        std::lock_guard<std::mutex> lk(cfg_mu);
        return models_dir;
    }
    void models_dir_set(const std::string& d) {
        std::lock_guard<std::mutex> lk(cfg_mu);
        models_dir = d;
    }
    // 2-tier priority gate in front of `app.eng` (BG-10):
    //   priority > 0 : active coding agents / sub-agents (tools enabled)
    //   priority <= 0: background utility / title / compaction calls (no tools)
    // Anti-starvation: after 4 consecutive high-priority turns while a low-priority
    // request is waiting, admit 1 low-priority turn. Never holds `eng_q_mu_` while
    // acquiring `app.eng`, so `start_load()` and direct `app.eng` callers can never deadlock.
    std::mutex eng_q_mu_;
    std::condition_variable eng_q_cv_;
    std::deque<uint64_t> eng_hi_q_;
    std::deque<uint64_t> eng_lo_q_;
    uint64_t eng_next_ticket_ = 0;
    bool eng_q_busy_ = false;
    int eng_hi_streak_ = 0;

    struct EnginePriorityGuard {
        App* app = nullptr;
        bool has_slot = false;
        std::unique_lock<std::timed_mutex> eng_lk;

        EnginePriorityGuard() = default;
        EnginePriorityGuard(const EnginePriorityGuard&) = delete;
        EnginePriorityGuard& operator=(const EnginePriorityGuard&) = delete;
        EnginePriorityGuard(EnginePriorityGuard&& o) noexcept
            : app(o.app), has_slot(o.has_slot), eng_lk(std::move(o.eng_lk)) {
            o.app = nullptr;
            o.has_slot = false;
        }
        EnginePriorityGuard& operator=(EnginePriorityGuard&& o) noexcept {
            if (this != &o) {
                release();
                app = o.app;
                has_slot = o.has_slot;
                eng_lk = std::move(o.eng_lk);
                o.app = nullptr;
                o.has_slot = false;
            }
            return *this;
        }
        bool owns_lock() const { return has_slot && eng_lk.owns_lock(); }
        void release() {
            if (eng_lk.owns_lock()) eng_lk.unlock();
            if (has_slot && app) {
                {
                    std::lock_guard<std::mutex> qlk(app->eng_q_mu_);
                    app->eng_q_busy_ = false;
                }
                app->eng_q_cv_.notify_all();
                has_slot = false;
            }
            app = nullptr;
        }
        ~EnginePriorityGuard() { release(); }
    };

    EnginePriorityGuard acquire_engine_priority(int priority, std::chrono::milliseconds timeout) {
        EnginePriorityGuard guard;
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        const bool is_hi = (priority > 0);
        uint64_t ticket = 0;
        {
            std::unique_lock<std::mutex> qlk(eng_q_mu_);
            ticket = ++eng_next_ticket_;
            if (is_hi) eng_hi_q_.push_back(ticket);
            else eng_lo_q_.push_back(ticket);

            auto my_turn = [&]() -> bool {
                if (eng_q_busy_) return false;
                const bool hi_waiting = !eng_hi_q_.empty();
                const bool lo_waiting = !eng_lo_q_.empty();
                const bool prefer_lo = lo_waiting && (!hi_waiting || eng_hi_streak_ >= 4);
                if (prefer_lo) return !is_hi && eng_lo_q_.front() == ticket;
                return is_hi && hi_waiting && eng_hi_q_.front() == ticket;
            };

            const bool won = eng_q_cv_.wait_until(qlk, deadline, [&]() {
                return g_stop.load() || my_turn();
            });
            if (!won || g_stop.load() || !my_turn()) {
                auto& q = is_hi ? eng_hi_q_ : eng_lo_q_;
                q.erase(std::remove(q.begin(), q.end(), ticket), q.end());
                eng_q_cv_.notify_all();
                return guard;
            }
            if (is_hi) {
                eng_hi_q_.pop_front();
                eng_hi_streak_ = eng_lo_q_.empty() ? 0 : (eng_hi_streak_ + 1);
            } else {
                eng_lo_q_.pop_front();
                eng_hi_streak_ = 0;
            }
            eng_q_busy_ = true;
            guard.app = this;
            guard.has_slot = true;
        }

        const auto now = std::chrono::steady_clock::now();
        const auto rem = (deadline > now)
                             ? std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now)
                             : std::chrono::milliseconds(0);
        std::unique_lock<std::timed_mutex> elk(eng, std::defer_lock);
        if (!elk.try_lock_for(rem)) {
            guard.release();
            return guard;
        }
        guard.eng_lk = std::move(elk);
        return guard;
    }

    // Immutable snapshot of the active engine's tokenizer/arch flags, published
    // under load_mu so concurrent /v1/chat/completions requests (e.g. parallel
    // OpenCode sub-agents) never block or 503 on app.eng just to parse messages.
    struct LoadedModelMeta {
        bool ready = false;
        bool xml_tools = false, lfm2 = false, inkling = false, muse = false, ds41 = false;
        bool qwen35moe = false, qwen35_template = false, minicpm5 = false;
        bool r1_qwen_template = false, gemma4 = false, granite = false, flint = false;
        bool llama3_chat = false, ds_chat = false, hy3_tok = false, vision_chat = false;
        std::string arch;
        std::string lfm_instr_think, lfm_instr_nothink;
    };
    LoadedModelMeta loaded_meta_;

    LoadedModelMeta model_meta() {
        std::lock_guard<std::mutex> lk(load_mu);
        return loaded_meta_;
    }

    void publish_model_meta_locked(const Engine* e) {
        LoadedModelMeta m;
        if (e) {
            m.ready = true;
            m.xml_tools = e->tok.xml_tools;
            m.lfm2 = e->tok.lfm2;
            m.inkling = e->tok.inkling;
            m.muse = e->tok.muse;
            m.ds41 = e->tok.ds41;
            m.qwen35moe = e->tok.qwen35moe;
            m.qwen35_template = e->tok.qwen35_template;
            m.minicpm5 = e->tok.minicpm5;
            m.r1_qwen_template = e->tok.r1_qwen_template;
            m.gemma4 = e->tok.gemma4;
            m.granite = e->tok.granite;
            m.flint = e->tok.flint;
            m.llama3_chat = e->tok.llama3_chat;
            m.ds_chat = e->tok.ds_chat;
            m.hy3_tok = e->tok.hy3_tok;
            m.vision_chat = e->tok.vision_chat;
            m.arch = e->arch();
            if (m.lfm2) {
                const char* t1 = e->tok.lfm_instructions(true);
                const char* t0 = e->tok.lfm_instructions(false);
                if (t1) m.lfm_instr_think = t1;
                if (t0) m.lfm_instr_nothink = t0;
            }
        }
        loaded_meta_ = std::move(m);
    }

    std::string current_model() {
        std::lock_guard<std::mutex> lk(load_mu);
        return load_current; // published under load_mu; never races model_name
    }

    bool start_load(const std::string& path, int want_ctx, int want_ram = -1,
                    const std::string& ple = "", const std::string& draft = "",
                    int want_mtp = -1, int want_mtp_n = 0,
                    int want_layers = -1, int want_stream = -1, int want_auto = -1,
                    int want_cache_gb = -1, bool autofit = false,
                    const std::string& mmproj = "") {
        std::lock_guard<std::mutex> start_lk(start_mu);
        if (load_state.load() == 1) return false;
        if (load_thread.joinable()) load_thread.join();
        {
            std::lock_guard<std::mutex> lk(load_mu);
            load_target = fs::path(path).filename().string();
            load_current = model_name;
            load_path = path;
            load_draft = draft;
            load_arch.clear();
            load_error.clear();
            load_err = LoadError{};
            load_started = now_ms();
            load_ctx = (want_ctx >= 1024 && want_ctx <= 1048576) ? want_ctx : opt.ctx;
            load_weights_ram = want_ram < 0 ? opt.weights_ram_pct : std::max(0, std::min(100, want_ram));
            load_mtp = want_mtp < 0 ? (opt.mtp ? 1 : 0) : (want_mtp ? 1 : 0);
            load_mtp_n = want_mtp_n < 1 ? opt.mtp_n
                                        : std::max(1, std::min(Engine::kMaxDraft, want_mtp_n));
            load_mtp_active = -1;
            load_layers = want_layers < 0 ? 0 : want_layers;
            load_stream_override = want_stream;
            load_auto_override = want_auto;
            load_cache_override = want_cache_gb;
            load_autofit = autofit;
            if (!autofit) autofit_failures = 0; // a manual load starts a fresh budget
            load_state.store(1); // publish state together with the fields
        }
        load_thread = std::thread([this, path, want_ctx, want_ram, ple, draft, want_mtp, want_mtp_n, mmproj]() {
            std::string err;
            LoadError lerr;
            bool ok = false;
            {
                std::lock_guard<std::timed_mutex> lk(eng);
                if (g_stop.load()) {
                    std::lock_guard<std::mutex> lk2(load_mu);
                    load_error = "server stopping";
                    load_err.code = "stopping";
                    load_err.message = load_error;
                    load_state.store(0);
                    return;
                }
                if (want_ctx >= 1024 && want_ctx <= 1048576) opt.ctx = want_ctx;
                else if (want_ctx == 0) opt.ctx = 0; // re-run auto sizing for the new model
                // weights_ram is per load (load_weights_ram): do not overwrite
                // the server default, so a later load without the field is not
                // silently streamed because of an earlier auto-fit plan.
                if (want_mtp >= 0) opt.mtp = want_mtp != 0;
                if (want_mtp_n >= 1)
                    opt.mtp_n = std::max(1, std::min(Engine::kMaxDraft, want_mtp_n));
                ok = load(path, ple, draft, mmproj, &err, &lerr);
            }
            {
                std::lock_guard<std::mutex> lk(load_mu);
                load_error = ok ? "" : (err.empty() ? "load failed" : err);
                load_err = ok ? LoadError{} : lerr;
                if (!ok && load_err.message.empty()) load_err.message = load_error;
                if (!ok && load_err.code.empty()) load_err.code = "load_failed";
                load_current = model_name;
                load_path = model_path;
                load_draft = model_draft;
                load_arch = ok && engine ? engine->arch() : std::string();
                load_ctx = opt.ctx;
                // load_weights_ram was set per load in start_load().
                load_mtp = opt.mtp ? 1 : 0;
                load_mtp_n = opt.mtp_n;
                load_mtp_active = (ok && engine && engine->mtp_active()) ? 1 : 0;
                // A failed load leaves the engine either restored or empty; the
                // error state is published so the UI can show the reason and
                // the status endpoint never stays on "loading".
                if (load_autofit) {
                    if (ok) autofit_failures = 0;
                    else autofit_failures++;
                }
                load_autofit = false;
                load_state.store(ok ? 0 : (engine ? 0 : 2));
            }
        });
        return true;
    }
    void join_load() {
        if (load_thread.joinable()) load_thread.join();
    }
    ~App() {
        if (load_thread.joinable()) load_thread.join();
    }
    std::string load_status_json() {
        const int state = load_state.load();
        std::lock_guard<std::mutex> lk(load_mu);
        // Keep the structured diagnosis even when only the legacy string was set
        // (e.g. an early "server stopping").
        LoadError le = load_err;
        if (le.message.empty() && !load_error.empty()) {
            le.message = load_error;
            if (le.code.empty()) le.code = "load_failed";
        }
        const std::string ef = load_error_fields(le);
        char buf[2048];
        const double elapsed = state == 1 ? (now_ms() - load_started) : 0.0;
        const int ram = load_weights_ram >= 0 ? load_weights_ram : opt.weights_ram_pct;
        snprintf(buf, sizeof(buf),
                 "{\"state\":\"%s\",\"target\":%s,%s,\"elapsed_ms\":%.0f,"
                 "\"current\":%s,\"draft\":%s,\"ctx\":%d,\"weights_ram\":%d,"
                 "\"mtp\":%s,\"mtp_n\":%d,\"mtp_active\":%s}",
                 state == 1 ? "loading" : (state == 2 ? "error" : "idle"), jstr(load_target).c_str(),
                 ef.c_str(), elapsed, jstr(load_current).c_str(), jstr(load_draft).c_str(),
                 load_ctx ? load_ctx : opt.ctx, ram,
                 (load_mtp < 0 ? opt.mtp : load_mtp != 0) ? "true" : "false",
                 load_mtp_n < 1 ? opt.mtp_n : load_mtp_n,
                 load_mtp_active == 1 ? "true" : "false");
        return buf;
    }

    std::mutex st_mu;
    struct Stats {
        long long requests = 0;
        long long tokens_in = 0, tokens_out = 0;
        double sum_ttft = 0, sum_pre = 0, sum_dec = 0;
        double last_ttft = 0, last_pre = 0, last_dec = 0, last_total = 0;
        double last_pre_tps = 0, last_dec_tps = 0;
        int last_prompt = 0, last_gen = 0;
        int kv_pos = 0;
    } st;
    double t_start = now_ms();

    bool load_impl(const std::string& path, const std::string& ple, const std::string& draft,
                   const std::string& mmproj, std::string* err, LoadError* lerr = nullptr) {
        auto e = std::make_unique<Engine>();
        Engine::Options eo;
        eo.model = path;
        eo.ple_path = ple.empty() ? opt.ple_path : ple;
        eo.mmproj = mmproj.empty() ? opt.mmproj : mmproj;
        eo.draft = draft;
        // Server CLI --draft is explicit; a draft sent by the UI/API is only a
        // hint and must not fail a load for an incompatible target model.
        eo.draft_explicit = !opt.draft.empty() && draft == opt.draft;
        eo.ctx = opt.ctx;
        eo.validation = opt.validation;
        eo.prefill_chunk = opt.prefill_chunk;
        eo.mtp = opt.mtp;
        eo.mtp_n = opt.mtp_n;
        eo.layers = load_layers;
        const int ram_pct = std::max(0, std::min(100, load_weights_ram));
        if (ram_pct < 100) {
            // Explicit memory split: keep `ram_pct` of the on-disk weights in
            // RAM and stream the rest. auto_memory would otherwise pick its own
            // policy, so it is forced off.
            std::error_code ec;
            const auto sz = fs::file_size(path, ec);
            const double file_gb = ec ? 0.0 : (double)sz / 1073741824.0;
            eo.stream_weights = true;
            // 0 % is the auto-fit STREAM plan: no partial blob in RAM, let the
            // engine pick the page-cache budget (weight_cache_gb = 0).
            eo.weight_cache_gb =
                ram_pct > 0 ? std::max(1, (int)std::llround(file_gb * ram_pct / 100.0)) : 0;
            eo.auto_memory = false;
            if (ram_pct > 0)
                logi("[mem] weights split: %d%% in RAM (~%d GB budget), %d%% from disk", ram_pct,
                     eo.weight_cache_gb, 100 - ram_pct);
            else
                logi("[mem] weights split: 0%% in RAM, all from disk (page cache auto)");
        } else {
            // 100% (the default) keeps the historical behaviour untouched.
            // Auto-fit plans may still force streaming without a RAM split.
            eo.stream_weights =
                load_stream_override >= 0 ? load_stream_override != 0 : opt.stream_weights;
            eo.weight_cache_gb =
                load_cache_override >= 0 ? load_cache_override : opt.weight_cache_gb;
            eo.auto_memory =
                load_auto_override >= 0 ? load_auto_override != 0 : opt.auto_memory;
        }
        eo.verbose = true;
        try {
            e->init(eo);
        } catch (const LoadFailure& lf) {
            // Allocation/capacity failure: release the partially created engine
            // (Vulkan device + all buffers) and report the structured reason.
            e->shutdown();
            if (err) *err = lf.error().message;
            if (lerr) *lerr = lf.error();
            return false;
        } catch (const std::exception& ex) {
            e->shutdown();
            if (err) *err = ex.what();
            if (lerr) {
                lerr->code = "load_failed";
                lerr->stage = "init";
                lerr->message = ex.what();
            }
            return false;
        }
        opt.ctx = e->cfg.ctx; // publish the auto-resolved context to routes/UI
        engine = std::move(e);
        {
            std::lock_guard<std::mutex> mlk(load_mu);
            publish_model_meta_locked(engine.get());
        }
        model_path = path;
        model_name = fs::path(path).filename().string();
        model_ple = ple;
        model_draft = engine->draft_active() ? draft : "";
        last_error.clear();
        return true;
    }

    // Frees the current model first (UMA machines cannot hold two of them),
    // and restores the previous one if the new file cannot be loaded.
    bool load(const std::string& path, const std::string& ple, const std::string& draft,
              const std::string& mmproj, std::string* err, LoadError* lerr = nullptr) {
        std::string prev = model_path, prev_ple = model_ple, prev_draft = model_draft;
        if (engine) {
            {
                std::lock_guard<std::mutex> mlk(load_mu);
                publish_model_meta_locked(nullptr);
            }
            engine->shutdown();
            engine.reset();
        }
        model_path.clear();
        if (load_impl(path, ple, draft, mmproj, err, lerr)) return true;
        if (!prev.empty() && prev != path) {
            // Restore the previous model with the server defaults, not with the
            // failed plan's layer/streaming overrides (they describe another
            // file and could truncate or stream it).
            load_layers = 0;
            load_stream_override = -1;
            load_auto_override = -1;
            load_cache_override = -1;
            load_weights_ram = std::max(0, std::min(100, opt.weights_ram_pct));
            std::string e2;
            LoadError l2;
            load_impl(prev, prev_ple, prev_draft, "", &e2, &l2);
        }
        return false;
    }

    std::string metrics_json() {
        std::lock_guard<std::mutex> lk(st_mu);
        const std::string mname = current_model();
        char buf[1024];
        snprintf(buf, sizeof(buf),
                 "{\"model\":%s,\"uptime_s\":%.1f,\"kv_pos\":%d,"
                 "\"last\":{\"prompt_tokens\":%d,\"gen_tokens\":%d,\"ttft_ms\":%.1f,"
                 "\"prefill_ms\":%.1f,\"prefill_tps\":%.1f,\"decode_ms\":%.1f,\"decode_tps\":%.1f,"
                 "\"total_ms\":%.1f},"
                 "\"total\":{\"requests\":%lld,\"tokens_in\":%lld,\"tokens_out\":%lld,"
                 "\"avg_ttft_ms\":%.1f,\"avg_prefill_tps\":%.1f,\"avg_decode_tps\":%.1f}}",
                 jstr(mname).c_str(), (now_ms() - t_start) / 1000.0, st.kv_pos, st.last_prompt,
                 st.last_gen, st.last_ttft, st.last_pre, st.last_pre_tps, st.last_dec, st.last_dec_tps,
                 st.last_total, st.requests, st.tokens_in, st.tokens_out,
                 st.requests ? st.sum_ttft / st.requests : 0.0,
                 st.sum_pre > 0 ? st.tokens_in * 1000.0 / st.sum_pre : 0.0,
                 st.sum_dec > 0 ? st.tokens_out * 1000.0 / st.sum_dec : 0.0);
        return buf;
    }
};

// ------------------------------------------------------------------ web UI

struct ChatReq {
    std::vector<ChatMsg> msgs;
    int n_predict = 512;
    float temp = 0.7f;
    int top_k = 40;
    float top_p = 0.9f;
    bool temp_set = false;
    bool top_k_set = false;
    bool top_p_set = false;
    float presence = 0.0f;
    float frequency = 0.0f;
    float repetition = 1.0f;
    bool presence_set = false;
    bool frequency_set = false;
    bool repetition_set = false;
    int reason_budget = 0; // 0 = automatic (server default)
    std::string chat_id;   // optional conversation id for the context checkpoint
    bool no_think = false;
    bool raw = false;
};

}
