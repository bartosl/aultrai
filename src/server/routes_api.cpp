// Generated module split from server.cpp (2026-10-31 refactor); edit as a normal module.
#include "server/routes.h"
#include "server/app.h"
#include "server/gen.h"
#include "server/json.h"
#include "server/models.h"
#include "server/tools.h"
#include "model.h"
#include <httplib.h>

namespace aul {

void route_api_chat(App& app, const httplib::Request& req, httplib::Response& res) {
        if (app.load_state.load() != 0 || !app.engine) {
            res.status = 503;
            res.set_content("{\"error\":{\"message\":\"model is not ready\"}}", "application/json");
            return;
        }
        ChatReq rq;
        JV j;
        const bool inkling = app.engine && app.engine->tok.inkling;
        if (json_parse(req.body, j)) {
            std::vector<ChatMsg> parsed;
            parse_chat_messages(j, parsed, app.engine && app.engine->tok.lfm2,
                                app.engine && app.engine->tok.xml_tools, inkling);
            for (auto& cm : parsed) {
                const bool keep = inkling ? (!cm.content.empty() || !cm.parts.empty() || !cm.calls.empty() ||
                                             !cm.reasoning_content.empty())
                                          : !cm.content.empty();
                if (keep) rq.msgs.push_back(std::move(cm));
            }
            if (auto* v = j.get("n_predict")) rq.n_predict = std::max(1, std::min(8192, (int)v->n(512)));
            if (auto* v = j.get("temp")) rq.temp = (float)v->n(0.7);
            if (auto* v = j.get("top_k")) rq.top_k = (int)v->n(40);
            if (auto* v = j.get("top_p")) rq.top_p = (float)v->n(0.9);
            if (auto* v = j.get("no_think")) rq.no_think = v->flag(false);
            if (auto* v = j.get("raw")) rq.raw = v->flag(false);
        }
        res.set_header("Cache-Control", "no-cache");
        res.set_header("X-Accel-Buffering", "no");
        auto req_ptr = std::make_shared<ChatReq>(std::move(rq));
        res.set_chunked_content_provider("text/event-stream", [&app, req_ptr](size_t,
                                                                             httplib::DataSink& sink) {
            if (app.load_state.load() != 0 || !app.engine) {
                sse(sink, "error", "{\"error\":\"model is not ready\"}");
                return finish_stream(sink);
            }
            // keep the SSE connection alive while waiting for the engine and during
            // the prefill (a long prompt can take tens of seconds with no bytes)
            std::atomic<bool> ka_on{true};
            std::thread ka([&sink, &ka_on]() {
                for (int i = 0; i < 7200 && ka_on.load(); i++) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(500));
                    if (!ka_on.load()) break;
                    if ((i % 10) == 9) {
                        static const char k[] = ": ping\n\n";
                        if (!sink.write(k, sizeof(k) - 1)) break;
                    }
                }
            });
            auto ka_stop = [&]() {
                ka_on = false;
                if (ka.joinable()) ka.join();
            };
            struct KaGuard {
                std::thread& t;
                std::atomic<bool>& on;
                ~KaGuard() {
                    on = false;
                    if (t.joinable()) t.join();
                }
            } ka_guard{ka, ka_on};
            std::unique_lock<std::timed_mutex> lk(app.eng, std::defer_lock);
            lk.try_lock_for(std::chrono::minutes(30));
            if (!lk.owns_lock()) {
                ka_stop();
                sse(sink, "error", "{\"error\":\"engine busy\"}");
                return finish_stream(sink);
            }
            if (app.load_state.load() != 0 || !app.engine) {
                sse(sink, "error", "{\"error\":\"model is not ready\"}");
                return finish_stream(sink);
            }
            Engine& e = *app.engine;
            try {
                if (e.tok.inkling) {
                    // Inkling: reasoning and text are separate content types, so
                    // drive gen_run (not the raw token loop) even for raw=true and
                    // split them into `think` / `tok` events.
                    std::string raw_text =
                        req_ptr->msgs.empty() ? std::string() : req_ptr->msgs.back().content;
                    if (raw_text.empty() && !req_ptr->msgs.empty())
                        for (const ChatPart& p : req_ptr->msgs.back().parts)
                            if (p.type.empty() || p.type == "text" || p.type == "input_text") {
                                raw_text = p.text;
                                break;
                            }
                    std::vector<int32_t> ids =
                        e.tok.encode(req_ptr->raw ? raw_text
                                                  : e.tok.chat_prompt(req_ptr->msgs, true,
                                                                      !req_ptr->no_think));
                    if (ids.empty()) {
                        sse(sink, "error", "{\"error\":\"empty prompt\"}");
                        return finish_stream(sink);
                    }
                    if ((int)ids.size() + req_ptr->n_predict > app.opt.ctx) {
                        char b[360];
                        snprintf(b, sizeof(b),
                                 "{\"error\":\"context length exceeded: prompt %zu tokens + n_predict %d > ctx %d. "
                                 "Start the server with a bigger --ctx (e.g. --ctx 16384) or clear the chat.\"}",
                                 ids.size(), req_ptr->n_predict, app.opt.ctx);
                        sse(sink, "error", b);
                        return finish_stream(sink);
                    }
                    logi("[api] chat(inkling): prompt=%zu ctx=%d max=%d", ids.size(), app.opt.ctx,
                         req_ptr->n_predict);
                    sse(sink, "meta",
                        "{\"prompt_tokens\":" + std::to_string(ids.size()) + ",\"model\":" +
                            jstr(app.current_model()) + "}");
                    GenOut g;
                    auto on_d = [&](const std::string& d) {
                        std::string c = utf8_clean(d);
                        if (c.empty()) return true;
                        ka_stop();
                        return sse_ok(sink, "tok", "{\"t\":" + jstr(c) + "}");
                    };
                    auto on_r = [&](const std::string& r) {
                        std::string c = utf8_clean(r);
                        if (c.empty()) return true;
                        ka_stop();
                        return sse_ok(sink, "think", "{\"t\":" + jstr(c) + "}");
                    };
                    gen_run(app, ids, req_ptr->n_predict, req_ptr->temp, req_ptr->top_k, req_ptr->top_p,
                            1234, {}, on_d, g, false, nullptr,
                            [&sink] { return sink.is_writable(); }, on_r);
                    note_gen_stats(app, g);
                    if (!g.aborted) sse(sink, "done", metrics_json(g));
                    return finish_stream(sink);
                }
                std::vector<int32_t> ids;
                if (req_ptr->raw) {
                    ids = e.tok.encode(req_ptr->msgs.empty() ? "" : req_ptr->msgs.back().content);
                } else {
                    ids = e.tok.encode(e.tok.chat_prompt(req_ptr->msgs, true, !req_ptr->no_think));
                }
                if (ids.empty()) {
                    sse(sink, "error", "{\"error\":\"empty prompt\"}");
                    return finish_stream(sink);
                }
                // same guard as /v1: a prompt + n_predict that does not fit the KV
                // cache would run off its end and hang/crash the server
                if ((int)ids.size() + req_ptr->n_predict > app.opt.ctx) {
                    char b[360];
                    snprintf(b, sizeof(b),
                             "{\"error\":\"context length exceeded: prompt %zu tokens + n_predict %d > ctx %d. "
                             "Start the server with a bigger --ctx (e.g. --ctx 16384) or clear the chat.\"}",
                             ids.size(), req_ptr->n_predict, app.opt.ctx);
                    sse(sink, "error", b);
                    return finish_stream(sink);
                }
                logi("[api] chat: prompt=%zu ctx=%d max=%d", ids.size(), app.opt.ctx, req_ptr->n_predict);
                sse(sink, "meta",
                    "{\"prompt_tokens\":" + std::to_string(ids.size()) + ",\"model\":" +
                        jstr(app.current_model()) + "}");

                std::vector<int32_t> out_ids;
                std::string all, pend;
                bool think_done = false;
                bool aborted = false;
                auto emit_ev = [&](bool think, const std::string& s) {
                    std::string c = utf8_clean(s);
                    if (c.empty()) return true;
                    ka_stop(); // first real data: stop the keepalive pings
                    return sse_ok(sink, think ? "think" : "tok", "{\"t\":" + jstr(c) + "}");
                };
                auto flush_pend = [&](bool final) {
                    if (think_done) {
                        size_t n = final ? pend.size() : utf8_safe_len(pend);
                        if (n) {
                            if (!emit_ev(false, pend.substr(0, n))) aborted = true;
                            pend.erase(0, n);
                        }
                        return;
                    }
                    size_t p = pend.find("</think>");
                    if (p != std::string::npos) {
                        std::string r = pend.substr(0, p);
                        size_t q = r.find("<think>");
                        if (q != std::string::npos) r.erase(0, q + 7);
                        if (!r.empty() && !emit_ev(true, r)) aborted = true;
                        std::string rest = pend.substr(p + 8);
                        pend.clear();
                        think_done = true;
                        if (!rest.empty() && !emit_ev(false, rest)) aborted = true;
                        return;
                    }
                    if (!final) {
                        if (pend.size() <= 8) return;
                        size_t n = utf8_safe_len(pend.substr(0, pend.size() - 8));
                        if (n) {
                            if (!emit_ev(true, pend.substr(0, n))) aborted = true;
                            pend.erase(0, n);
                        }
                    } else {
                        if (!pend.empty() && !emit_ev(false, pend)) aborted = true;
                        pend.clear();
                    }
                };
                double t0 = now_ms();
                auto on_token = [&](int32_t t, bool) {
                    out_ids.push_back(t);
                    std::string piece = e.tok.decode_stream(t);
                    all += piece;
                    pend += piece;
                    if (!aborted) flush_pend(false);
                };

                auto stop = [&]() {
                    // A client that hangs up (Stop button, closed window) does not
                    // make sink.write() fail for a long time: the tiny SSE chunks
                    // just sit in the socket buffer and generation would keep the
                    // engine busy for the whole answer. is_writable() polls the
                    // socket and reports the half-closed peer immediately.
                    if (g_stop.load()) aborted = true;
                    if (!aborted && !sink.is_writable()) aborted = true;
                    return aborted;
                };
                g_stop = false;
                e.generate(ids, req_ptr->n_predict, req_ptr->temp, req_ptr->top_k, req_ptr->top_p, 1234,
                           on_token, stop);
                if (!aborted) flush_pend(true);
                double total = now_ms() - t0;
                const GenStats& gs = e.stats;
                double pre_tps = gs.prefill_ms > 0 ? gs.prefill_tokens * 1000.0 / gs.prefill_ms : 0.0;
                double dec_tps = gs.decode_ms > 0 && gs.decode_tokens > 1
                                     ? (gs.decode_tokens - 1) * 1000.0 / gs.decode_ms
                                     : 0.0;
                {
                    std::lock_guard<std::mutex> slk(app.st_mu);
                    app.st.requests++;
                    app.st.tokens_in += gs.prefill_tokens;
                    app.st.tokens_out += gs.decode_tokens;
                    app.st.sum_ttft += gs.ttft_ms;
                    app.st.sum_pre += gs.prefill_ms;
                    app.st.sum_dec += gs.decode_ms;
                    app.st.last_ttft = gs.ttft_ms;
                    app.st.last_pre = gs.prefill_ms;
                    app.st.last_dec = gs.decode_ms;
                    app.st.last_pre_tps = pre_tps;
                    app.st.last_dec_tps = dec_tps;
                    app.st.last_prompt = gs.prefill_tokens;
                    app.st.last_gen = gs.decode_tokens;
                    app.st.last_total = total;
                    app.st.kv_pos = gs.kv_pos;
                }
                char buf[512];
                snprintf(buf, sizeof(buf),
                         "{\"ttft_ms\":%.1f,\"prefill_ms\":%.1f,\"prefill_tps\":%.1f,\"prompt_tokens\":%d,"
                         "\"decode_ms\":%.1f,\"decode_tps\":%.1f,\"gen_tokens\":%d,\"total_ms\":%.1f,"
                         "\"aborted\":%s}",
                         gs.ttft_ms, gs.prefill_ms, pre_tps, gs.prefill_tokens, gs.decode_ms, dec_tps,
                         gs.decode_tokens, total, aborted ? "true" : "false");
                if (!aborted) sse(sink, "done", buf);
            } catch (const std::exception& ex) {
                sse(sink, "error", "{\"error\":" + jstr(ex.what()) + "}");
            }
            return finish_stream(sink);
        });

        (void)req;
}

} // namespace aul

