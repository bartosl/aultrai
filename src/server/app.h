#pragma once
#include "server.h"
#include "server/models.h"
#include "server/tools.h"
#include "model.h"
#include <atomic>
#include <filesystem>
#include <string>
#include <thread>
#include <mutex>

namespace aul {

namespace fs = std::filesystem;

extern std::atomic<bool> g_stop;

struct App {
    std::timed_mutex eng; // serializes generation and model (re)loads; requests queue instead of 429
    std::unique_ptr<Engine> engine;
    std::string model_path, model_name, last_error;
    std::string models_dir = "models";
    ServeOptions opt;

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

    bool load_impl(const std::string& path, std::string* err) {
        auto e = std::make_unique<Engine>();
        Engine::Options eo;
        eo.model = path;
        eo.ctx = opt.ctx;
        eo.validation = opt.validation;
        eo.prefill_chunk = opt.prefill_chunk;
        eo.mtp = opt.mtp;
        eo.mtp_n = opt.mtp_n;
        eo.stream_weights = opt.stream_weights;
        eo.weight_cache_gb = opt.weight_cache_gb;
        eo.auto_memory = opt.auto_memory;
        eo.verbose = true;
        try {
            e->init(eo);
        } catch (const std::exception& ex) {
            if (err) *err = ex.what();
            return false;
        }
        engine = std::move(e);
        model_path = path;
        model_name = fs::path(path).filename().string();
        last_error.clear();
        return true;
    }

    // Frees the current model first (UMA machines cannot hold two of them),
    // and restores the previous one if the new file cannot be loaded.
    bool load(const std::string& path, std::string* err) {
        std::string prev = model_path;
        if (engine) {
            engine->shutdown();
            engine.reset();
        }
        model_path.clear();
        if (load_impl(path, err)) return true;
        if (!prev.empty() && prev != path) {
            std::string e2;
            load_impl(prev, &e2);
        }
        return false;
    }

    std::string metrics_json() {
        std::lock_guard<std::mutex> lk(st_mu);
        char buf[1024];
        snprintf(buf, sizeof(buf),
                 "{\"model\":%s,\"uptime_s\":%.1f,\"kv_pos\":%d,"
                 "\"last\":{\"prompt_tokens\":%d,\"gen_tokens\":%d,\"ttft_ms\":%.1f,"
                 "\"prefill_ms\":%.1f,\"prefill_tps\":%.1f,\"decode_ms\":%.1f,\"decode_tps\":%.1f,"
                 "\"total_ms\":%.1f},"
                 "\"total\":{\"requests\":%lld,\"tokens_in\":%lld,\"tokens_out\":%lld,"
                 "\"avg_ttft_ms\":%.1f,\"avg_prefill_tps\":%.1f,\"avg_decode_tps\":%.1f}}",
                 jstr(model_name).c_str(), (now_ms() - t_start) / 1000.0, st.kv_pos, st.last_prompt,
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
    bool no_think = false;
    bool raw = false;
};

}
