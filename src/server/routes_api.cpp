// Generated module split from server.cpp (2026-10-31 refactor); edit as a normal module.
#include "server/routes.h"
#include "server/app.h"
#include "server/chats.h"
#include "server/gen.h"
#include "server/json.h"
#include "server/models.h"
#include "model/sampling_defaults.h"
#include "server/sampling_gguf.h"
#include "server/tools.h"
#include "model.h"
#include <httplib.h>
#include <cstdlib>

namespace aul {

static std::string api_messages_context_basis(const std::vector<ChatMsg>& msgs) {
    for (const auto& m : msgs) {
        if (m.role == "user" && !m.content.empty()) return m.content;
    }
    return msgs.empty() ? std::string() : msgs[0].content;
}

void route_api_chat(App& app, const httplib::Request& req, httplib::Response& res) {
        if (app.load_state.load() == 1 || !app.engine) {
            res.status = 503;
            res.set_content("{\"error\":{\"message\":\"model is not ready\"}}", "application/json");
            return;
        }
        // Acquire the generation lock BEFORE reading tokenizer flags: a concurrent
        // /api/load resets app.engine. The shared_ptr is captured by the streaming
        // provider, so the engine stays alive for the whole generation.
        auto lk = std::make_shared<std::unique_lock<std::timed_mutex>>(app.eng, std::defer_lock);
        if (!lk->try_lock_for(std::chrono::minutes(30))) {
            res.status = 503;
            res.set_content("{\"error\":{\"message\":\"engine busy\"}}", "application/json");
            return;
        }
        if (!app.engine) {
            res.status = 503;
            res.set_content("{\"error\":{\"message\":\"no model loaded\"}}", "application/json");
            return;
        }
        ChatReq rq;
        rq.no_think = app.opt.no_think;
        std::string reasoning_effort;
        std::vector<ChatTool> chat_tools;
        JV j;
        const bool inkling = app.engine->tok.inkling;
        const bool muse = app.engine->tok.muse;
        if (json_parse(req.body, j)) {
            std::vector<ChatMsg> parsed;
            parse_chat_messages(j, parsed, app.engine->tok.lfm2,
                                app.engine->tok.xml_tools, inkling || muse, app.engine->tok.minicpm5,
                                false, app.engine->tok.r1_qwen_template);
            for (auto& cm : parsed) {
                const bool keep = (inkling || muse)
                                      ? (!cm.content.empty() || !cm.parts.empty() || !cm.calls.empty() ||
                                         !cm.reasoning_content.empty())
                                      : !cm.content.empty();
                if (keep) rq.msgs.push_back(std::move(cm));
            }
            if (auto* v = j.get("n_predict")) { const int cap = app.opt.ctx > 0 ? app.opt.ctx : 100000; rq.n_predict = std::max(1, std::min(cap, (int)v->n(512))); }
            if (auto* v = j.get("temp")) { rq.temp = (float)v->n(0.7); rq.temp_set = true; }
            if (auto* v = j.get("top_k")) { rq.top_k = (int)v->n(40); rq.top_k_set = true; }
            if (auto* v = j.get("top_p")) { rq.top_p = (float)v->n(0.9); rq.top_p_set = true; }
            if (auto* v = j.get("presence_penalty")) {
                rq.presence = (float)v->n(0.0);
                rq.presence_set = true;
            }
            if (auto* v = j.get("frequency_penalty")) {
                rq.frequency = (float)v->n(0.0);
                rq.frequency_set = true;
            }
            if (auto* v = j.get("repeat_penalty")) {
                rq.repetition = (float)v->n(1.0);
                rq.repetition_set = true;
            }
            if (auto* v = j.get("repetition_penalty")) {
                rq.repetition = (float)v->n(1.0);
                rq.repetition_set = true;
            }
            if (auto* v = j.get("reason_budget")) rq.reason_budget = (int)v->n(0);
            else if (auto* v = j.get("reasoning_budget")) rq.reason_budget = (int)v->n(0);
            else if (auto* v = j.get("thinking_budget")) rq.reason_budget = (int)v->n(0);
            if (rq.reason_budget < 0) rq.reason_budget = 0;
            if (auto* v = j.get("chat_id")) {
                const std::string cid = v->s();
                if (chat_id_valid(cid)) rq.chat_id = cid;
            }
            if (auto* v = j.get("no_think")) rq.no_think = v->flag(false);
            // OpenAI-style toggle: only an explicit false turns thinking off.
            if (auto* k = j.get("chat_template_kwargs"))
                if (auto* e2 = k->get("enable_thinking")) rq.no_think = !e2->flag(true);
            if (auto* v = j.get("raw")) rq.raw = v->flag(false);
            if (auto* v = j.get("reasoning_effort")) reasoning_effort = v->s();
            else if (auto* k = j.get("chat_template_kwargs"))
                if (auto* v = k->get("reasoning_effort")) reasoning_effort = v->s();
            if ((inkling || muse) && j.get("tools") && j.get("tools")->type == JV::ARR) {
                for (const auto& t : j.get("tools")->arr) {
                    const JV* f = t.get("function");
                    if (!f) f = &t;
                    const JV* nm = f->get("name");
                    if (!nm || nm->s().empty()) continue;
                    ChatTool ct;
                    ct.name = nm->s();
                    if (auto* d = f->get("description")) ct.description = d->s();
                    if (auto* p = f->get("parameters")) ct.parameters_json = jv_json(*p);
                    ct.type = "function";
                    chat_tools.push_back(std::move(ct));
                }
            }
        }
        res.set_header("Cache-Control", "no-cache");
        res.set_header("X-Accel-Buffering", "no");
        auto req_ptr = std::make_shared<ChatReq>(std::move(rq));
        res.set_chunked_content_provider("text/event-stream", [&app, req_ptr, lk, reasoning_effort, chat_tools](size_t,
                                                                             httplib::DataSink& sink) {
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
            Engine& e = *app.engine;
            try {
                if (e.tok.inkling || e.tok.muse) {
                    // Inkling / Muse: reasoning and text are separate content types,
                    // so drive gen_run (not the raw token loop) even for raw=true and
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
                        e.tok.encode(req_ptr->raw
                                         ? raw_text
                                         : e.tok.chat_prompt(req_ptr->msgs, true, !req_ptr->no_think,
                                                             "", chat_tools, reasoning_effort));
                    if (ids.empty()) {
                        sse(sink, "error", "{\"error\":\"empty prompt\"}");
                        return finish_stream(sink);
                    }
                    const int room = app.opt.ctx - (int)ids.size();
                    if (room <= 0) {
                        char b[360];
                        snprintf(b, sizeof(b),
                                 "{\"error\":\"context length exceeded: prompt %zu tokens >= ctx %d. "
                                 "Start the server with a bigger --ctx (e.g. --ctx 16384) or clear the chat.\"}",
                                 ids.size(), app.opt.ctx);
                        sse(sink, "error", b);
                        return finish_stream(sink);
                    }
                    if (req_ptr->n_predict > room) req_ptr->n_predict = room;
                    logi("[api] chat(%s): prompt=%zu ctx=%d max=%d",
                         e.tok.muse ? "muse" : "inkling", ids.size(), app.opt.ctx, req_ptr->n_predict);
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
                    SamplingDefaults sd = sampling_defaults_for(e.arch(), !req_ptr->no_think);
                    if (e.arch() == "granite" || e.arch() == "muse-glimmer")
                        apply_vendor_sampling(read_vendor_sampling(e.gguf), sd);
                    const float temp = req_ptr->temp_set ? req_ptr->temp : sd.temp;
                    const int top_k = req_ptr->top_k_set ? req_ptr->top_k : sd.top_k;
                    const float top_p = req_ptr->top_p_set ? req_ptr->top_p : sd.top_p;
                    const float presence = req_ptr->presence_set ? req_ptr->presence : sd.presence_penalty;
                    const float frequency = req_ptr->frequency_set ? req_ptr->frequency : sd.frequency_penalty;
                    float repetition = sd.repetition_penalty;
                    if (const char* rp = getenv("AULTRAI_REPEAT_PENALTY")) repetition = (float)atof(rp);
                    if (req_ptr->repetition_set) repetition = req_ptr->repetition;
                    auto on_t = [&](const ToolCallOut& tc) {
                        ka_stop();
                        return sse_ok(sink, "tool_call",
                                      "{\"id\":" + jstr(tc.id) + ",\"name\":" + jstr(tc.name) +
                                          ",\"arguments\":" + jstr(tc.arguments) + "}");
                    };
                    const std::string context_ckpt =
                        !req_ptr->chat_id.empty()
                            ? chat_context_path(req_ptr->chat_id, !chat_tools.empty())
                            : context_api_path(app.current_model(),
                                                api_messages_context_basis(req_ptr->msgs),
                                                !chat_tools.empty());
                    gen_run(app, ids, req_ptr->n_predict, temp, top_k, top_p,
                            1234, {}, on_d, g, !chat_tools.empty(), on_t,
                            [&sink] { return sink.is_writable(); }, on_r,
                            presence, frequency, repetition, req_ptr->reason_budget, context_ckpt);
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
                const int room = app.opt.ctx - (int)ids.size();
                if (room <= 0) {
                    char b[360];
                    snprintf(b, sizeof(b),
                             "{\"error\":\"context length exceeded: prompt %zu tokens >= ctx %d. "
                             "Start the server with a bigger --ctx (e.g. --ctx 16384) or clear the chat.\"}",
                             ids.size(), app.opt.ctx);
                    sse(sink, "error", b);
                    return finish_stream(sink);
                }
                if (req_ptr->n_predict > room) req_ptr->n_predict = room;
                logi("[api] chat: prompt=%zu ctx=%d max=%d", ids.size(), app.opt.ctx, req_ptr->n_predict);
                sse(sink, "meta",
                    "{\"prompt_tokens\":" + std::to_string(ids.size()) + ",\"model\":" +
                        jstr(app.current_model()) + "}");

                std::vector<int32_t> out_ids;
                std::string all, pend;
                // no_think prompts already contain the closed think block: the
                // generated text is answer, not reasoning.
                bool think_done = req_ptr->no_think;
                bool think_open_seen = think_done; // the opening marker is stripped once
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
                    // The reasoning panel must never show the opening marker,
                    // even when it arrives split across tokens.
                    if (!think_open_seen) {
                        size_t q = pend.find(" thinking");
                        if (q != std::string::npos) {
                            pend.erase(0, q + 8);
                            think_open_seen = true;
                        } else if (pend.size() <= 8 &&
                                   std::string("</think>").compare(0, pend.size(), pend) == 0) {
                            if (!final) return; // wait for the rest of the marker
                            pend.clear();
                            return;
                        }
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
                        // generation ended inside the think block (max_tokens):
                        // the tail is still reasoning, never the answer.
                        if (!pend.empty() && !emit_ev(true, pend)) aborted = true;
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

                const uint64_t my_epoch = g_gen_epoch.fetch_add(1, std::memory_order_relaxed) + 1;
                auto stop = [&]() {
                    // A client that hangs up (Stop button, closed window) does not
                    // make sink.write() fail for a long time: the tiny SSE chunks
                    // just sit in the socket buffer and generation would keep the
                    // engine busy for the whole answer. is_writable() polls the
                    // socket and reports the half-closed peer immediately.
                    if (g_gen_stop.load(std::memory_order_relaxed) >= my_epoch) aborted = true;
                    if (!aborted && !sink.is_writable()) aborted = true;
                    return aborted;
                };
                SamplingDefaults sd = sampling_defaults_for(e.arch(), !req_ptr->no_think);
                if (e.arch() == "granite" || e.arch() == "muse-glimmer")
                    apply_vendor_sampling(read_vendor_sampling(e.gguf), sd);
                const float temp = req_ptr->temp_set ? req_ptr->temp : sd.temp;
                const int top_k = req_ptr->top_k_set ? req_ptr->top_k : sd.top_k;
                const float top_p = req_ptr->top_p_set ? req_ptr->top_p : sd.top_p;
                const float presence =
                    req_ptr->presence_set ? req_ptr->presence : sd.presence_penalty;
                const float frequency =
                    req_ptr->frequency_set ? req_ptr->frequency : sd.frequency_penalty;
                float repetition = sd.repetition_penalty;
                if (const char* rp = getenv("AULTRAI_REPEAT_PENALTY")) repetition = (float)atof(rp);
                if (req_ptr->repetition_set) repetition = req_ptr->repetition;
                logi("[sampling] arch=%s thinking=%d temp=%.2f top_p=%.2f top_k=%d presence=%.2f "
                     "frequency=%.2f repetition=%.3f",
                     e.arch().c_str(), req_ptr->no_think ? 0 : 1, (double)temp, (double)top_p,
                     top_k, (double)presence, (double)frequency, (double)repetition);
                const std::string context_ckpt =
                    !req_ptr->chat_id.empty()
                        ? chat_context_path(req_ptr->chat_id, false)
                        : context_api_path(app.current_model(),
                                            api_messages_context_basis(req_ptr->msgs), false);
                e.generate(ids, req_ptr->n_predict, temp, top_k, top_p, 1234, on_token, stop, presence,
                           frequency, repetition, 0, context_ckpt);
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

