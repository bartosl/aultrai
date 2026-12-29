// Generated module split from server.cpp (2026-10-31 refactor); edit as a normal module.
#include "server/routes.h"
#include "server/app.h"
#include "server/chats.h"
#include "server/gen.h"
#include "server/image_input.h"
#include "server/model_caps.h"
#include "server/json.h"
#include "server/models.h"
#include "model/sampling_defaults.h"
#include "server/sampling_gguf.h"
#include "server/tools.h"
#include "model.h"
#include <httplib.h>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <ctime>

namespace aul {


namespace {

struct MuseDateGuard {
    bool active = false;
    void set(const std::string& d) {
        set_muse_prompt_date_override(d);
        active = true;
    }
    ~MuseDateGuard() {
        if (active) set_muse_prompt_date_override("");
    }
};

static bool is_iso_date_10(const std::string& s, size_t pos) {
    if (pos + 10 > s.size()) return false;
    auto dig = [&](size_t k) { return s[pos + k] >= '0' && s[pos + k] <= '9'; };
    return dig(0) && dig(1) && dig(2) && dig(3) && s[pos + 4] == '-' &&
           dig(5) && dig(6) && s[pos + 7] == '-' && dig(8) && dig(9);
}

static bool looks_like_date_val(const std::string& v) {
    if (v.size() < 6 || v.size() > 48) return false;
    if (v.find('\n') != std::string::npos || v.find('\r') != std::string::npos) return false;
    // Must contain a 4-digit year (e.g. 2026)
    for (size_t i = 0; i + 4 <= v.size(); i++) {
        if (v[i] == '2' && v[i + 1] == '0' &&
            v[i + 2] >= '0' && v[i + 2] <= '9' &&
            v[i + 3] >= '0' && v[i + 3] <= '9')
            return true;
    }
    return false;
}

static bool extract_line_after_prefix(const std::string& text, const char* prefix,
                                      size_t& val_pos, size_t& val_len, std::string& val_out) {
    const size_t plen = std::strlen(prefix);
    size_t p = text.find(prefix);
    while (p != std::string::npos) {
        size_t vs = p + plen;
        size_t ve = vs;
        while (ve < text.size() && text[ve] != '\n' && text[ve] != '\r') ve++;
        std::string cand = trim_ws(text.substr(vs, ve - vs));
        // Trim trailing period only if it matches a full sentence date
        if (looks_like_date_val(cand)) {
            val_pos = vs;
            val_len = ve - vs;
            val_out = cand;
            return true;
        }
        p = text.find(prefix, vs);
    }
    return false;
}

static bool replace_date_line(std::string& dst, const std::string& saved_head,
                              const char* prefix, std::string& old_v, std::string& new_v) {
    size_t sp = 0, sl = 0, dp = 0, dl = 0;
    std::string sval, dval;
    if (!extract_line_after_prefix(saved_head, prefix, sp, sl, sval)) return false;
    if (!extract_line_after_prefix(dst, prefix, dp, dl, dval)) return false;
    if (sval == dval) return false;
    dst.replace(dp, dl, sval);
    old_v = dval;
    new_v = sval;
    return true;
}

// Before encoding a prompt, peek the existing context checkpoint's first 4096
// tokens and pin midnight-sensitive dates (Muse's `Current date: YYYY-MM-DD.`
// and OpenCode's `Today's date: ...` in the system prompt) so long sessions
// keep 100% KV cache reuse across midnight. Opt-out: AULTRAI_NO_DATE_PIN=1.
static void pin_prompt_dates_from_checkpoint(const std::string& context_ckpt, const Engine& e,
                                             std::vector<ChatMsg>& msgs, std::string* system_block,
                                             MuseDateGuard& muse_guard) {
    if (context_ckpt.empty() || getenv("AULTRAI_NO_DATE_PIN") != nullptr) return;
    std::vector<int32_t> head_ids;
    std::string matched;
    if (!context_checkpoint_peek_ids(context_ckpt, e.arch(), 4096u, head_ids, &matched)) return;
    const std::string saved_head = e.tok.decode(head_ids, false);
    if (saved_head.empty()) return;

    // 1. Muse template `Current date: YYYY-MM-DD.` (lives near token ~20 right after Knowledge cutoff)
    if (e.tok.muse && getenv("AULTRAI_MUSE_DATE") == nullptr) {
        const size_t kc = saved_head.find("Knowledge cutoff:");
        const size_t scan_end = std::min<size_t>(saved_head.size(), kc == std::string::npos ? 320u : kc + 160u);
        const std::string hdr_slice = saved_head.substr(0, scan_end);
        const size_t cd = hdr_slice.find("Current date: ");
        if (cd != std::string::npos && is_iso_date_10(hdr_slice, cd + 14)) {
            const std::string pinned = hdr_slice.substr(cd + 14, 10);
            muse_guard.set(pinned);
            // Log only when different from today's local date
            const std::time_t now = std::time(nullptr);
            std::tm tmv{};
#ifdef _WIN32
            localtime_s(&tmv, &now);
#else
            localtime_r(&now, &tmv);
#endif
            char today[32] = {};
            std::strftime(today, sizeof(today), "%Y-%m-%d", &tmv);
            if (pinned != today) {
                logi("[ckpt] pinned Muse date %s -> %s from %s", today, pinned.c_str(), matched.c_str());
            }
        } else if (kc != std::string::npos) {
            // Checkpoint was built with AULTRAI_MUSE_DATE=none (no Current date line after cutoff)
            muse_guard.set("none");
        }
    }

    // 2. Client system prompt date lines (e.g. OpenCode's `Today's date: Mon Dec 28 2026`)
    static const char* kDatePrefixes[] = {"Today's date: ", "Today is ", "Current date: "};
    if (!msgs.empty() && (msgs[0].role == "system" || msgs[0].role == "developer")) {
        for (const char* pref : kDatePrefixes) {
            std::string old_v, new_v;
            if (replace_date_line(msgs[0].content, saved_head, pref, old_v, new_v)) {
                for (ChatPart& p : msgs[0].parts) {
                    if (p.type.empty() || p.type == "text" || p.type == "input_text") {
                        std::string po, pn;
                        replace_date_line(p.text, saved_head, pref, po, pn);
                    }
                }
                if (system_block && !system_block->empty()) {
                    std::string so, sn;
                    replace_date_line(*system_block, saved_head, pref, so, sn);
                }
                logi("[ckpt] pinned system date '%s' -> '%s' from %s",
                     old_v.c_str(), new_v.c_str(), matched.c_str());
                break;
            }
        }
    }
}

} // namespace

static JV canonicalize_jv_schema(const JV& in) {
    JV out = in;
    if (out.type == JV::OBJ) {
        std::stable_sort(out.obj.begin(), out.obj.end(),
                         [](const auto& a, const auto& b) { return a.first < b.first; });
        for (auto& kv : out.obj) {
            kv.second = canonicalize_jv_schema(kv.second);
            if (kv.first == "required" && kv.second.type == JV::ARR) {
                bool all_str = true;
                for (const JV& it : kv.second.arr)
                    if (it.type != JV::STR) { all_str = false; break; }
                if (all_str) {
                    std::sort(kv.second.arr.begin(), kv.second.arr.end(),
                              [](const JV& a, const JV& b) { return a.str < b.str; });
                }
            }
        }
    } else if (out.type == JV::ARR) {
        for (JV& item : out.arr) item = canonicalize_jv_schema(item);
    }
    return out;
}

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
        const bool ds41 = app.engine->tok.ds41;
        const bool gemma4 = app.engine->tok.gemma4;
        std::vector<ToolSpec> api_tools;
        if (json_parse(req.body, j)) {
            std::vector<ChatMsg> parsed;
            parse_chat_messages(j, parsed, app.engine->tok.lfm2,
                                app.engine->tok.xml_tools, inkling || muse, app.engine->tok.minicpm5,
                                app.engine->tok.vision_chat, app.engine->tok.r1_qwen_template,
                                ds41, gemma4);
            for (auto& cm : parsed) {
                const bool keep = !cm.content.empty() || !cm.parts.empty() || !cm.calls.empty() ||
                                  !cm.reasoning_content.empty();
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
            if (j.get("tools") && j.get("tools")->type == JV::ARR) {
                const bool sort_tools = (getenv("AULTRAI_NO_SORT_TOOLS") == nullptr);
                for (const auto& t_raw : j.get("tools")->arr) {
                    JV t_norm = sort_tools ? canonicalize_jv_schema(t_raw) : t_raw;
                    const JV* f = t_norm.get("function");
                    if (!f) f = &t_norm;
                    const JV* nm = f->get("name");
                    if (!nm || nm->s().empty()) continue;
                    ToolSpec ts;
                    ts.name = nm->s();
                    if (auto* d = f->get("description")) ts.desc = d->s();
                    if (auto* p = f->get("parameters")) ts.params = jv_json(*p);
                    ts.raw = tojson_hf_str(t_norm);
                    api_tools.push_back(std::move(ts));
                }
                if (sort_tools && api_tools.size() > 1u) {
                    std::stable_sort(api_tools.begin(), api_tools.end(),
                                     [](const ToolSpec& a, const ToolSpec& b) { return a.name < b.name; });
                }
                for (const auto& ts : api_tools) {
                    ChatTool ct;
                    ct.name = ts.name;
                    ct.description = ts.desc;
                    ct.parameters_json = ts.params;
                    ct.type = "function";
                    chat_tools.push_back(std::move(ct));
                }
            }
        }
        res.set_header("Cache-Control", "no-cache");
        res.set_header("X-Accel-Buffering", "no");
        auto req_ptr = std::make_shared<ChatReq>(std::move(rq));
        res.set_chunked_content_provider("text/event-stream", [&app, req_ptr, lk, reasoning_effort, chat_tools, api_tools](size_t,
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
                const ModelCaps caps = model_caps_for_engine(e);
                std::vector<ImageInput> api_images;
                std::string ierr;
                if (!req_ptr->raw &&
                    !prepare_chat_media_and_files(req_ptr->msgs, caps, api_images, ierr)) {
                    ka_stop();
                    sse(sink, "error", "{\"error\":" + jstr(ierr) + "}");
                    return finish_stream(sink);
                }
                const bool native_chat_tools =
                    e.tok.inkling || e.tok.ds41 || e.tok.muse || e.tok.gemma4 || e.tok.hy3_tok;
                std::string sys_blk;
                if (!api_tools.empty() && !native_chat_tools) {
                    std::string sys;
                    if (!req_ptr->msgs.empty() && req_ptr->msgs[0].role == "system")
                        sys = req_ptr->msgs[0].content;
                    if (e.tok.lfm2) {
                        sys_blk = system_block_lfm(sys, api_tools,
                                                   e.tok.lfm_instructions(!req_ptr->no_think));
                    } else if (e.tok.r1_qwen_template || e.tok.granite || e.tok.flint ||
                               e.tok.llama3_chat || e.tok.ds_chat) {
                        sys_blk = render_tools_plain_block(sys, api_tools);
                    } else if (e.tok.minicpm5) {
                        sys_blk = system_block_minicpm5(sys, api_tools);
                    } else if (e.tok.qwen35moe || e.tok.qwen35_template) {
                        sys_blk = system_block_qwen35moe(sys, api_tools);
                    } else {
                        sys_blk = system_block_with_tools(sys, api_tools, e.tok.xml_tools);
                    }
                }
                std::string raw_text =
                    req_ptr->msgs.empty() ? std::string() : req_ptr->msgs.back().content;
                if (raw_text.empty() && !req_ptr->msgs.empty())
                    for (const ChatPart& p : req_ptr->msgs.back().parts)
                        if (p.type.empty() || p.type == "text" || p.type == "input_text") {
                            raw_text = p.text;
                            break;
                        }
                const std::string context_ckpt =
                    !req_ptr->chat_id.empty()
                        ? chat_context_path(req_ptr->chat_id, !api_tools.empty(), app.current_model())
                        : context_api_path(app.current_model(),
                                            api_messages_context_basis(req_ptr->msgs),
                                            !api_tools.empty());
                MuseDateGuard muse_date_guard;
                if (!req_ptr->raw) {
                    pin_prompt_dates_from_checkpoint(context_ckpt, e, req_ptr->msgs, &sys_blk,
                                                     muse_date_guard);
                }
                std::string prompt_str =
                    req_ptr->raw
                        ? raw_text
                        : (native_chat_tools
                               ? e.tok.chat_prompt(req_ptr->msgs, true, !req_ptr->no_think, "",
                                                   chat_tools, reasoning_effort)
                               : e.tok.chat_prompt(req_ptr->msgs, true, !req_ptr->no_think,
                                                   sys_blk));
                std::vector<int32_t> ids = e.tok.encode(prompt_str);
                if (!api_images.empty() && !e.prepare_image_prompt(ids, api_images, ierr)) {
                    ka_stop();
                    sse(sink, "error", "{\"error\":" + jstr(ierr) + "}");
                    return finish_stream(sink);
                }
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
                     e.arch().c_str(), ids.size(), app.opt.ctx, req_ptr->n_predict);
                sse(sink, "meta",
                    "{\"prompt_tokens\":" + std::to_string(ids.size()) + ",\"model\":" +
                        jstr(app.current_model()) + "}");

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
                auto on_t = [&](const ToolCallOut& tc) {
                    ka_stop();
                    return sse_ok(sink, "tool_call",
                                  "{\"id\":" + jstr(tc.id) + ",\"name\":" + jstr(tc.name) +
                                      ",\"arguments\":" + jstr(tc.arguments) + "}");
                };
                gen_run(app, ids, req_ptr->n_predict, temp, top_k, top_p,
                        1234, {}, on_d, g, !api_tools.empty(), on_t,
                        [&sink] { return sink.is_writable(); }, on_r,
                        presence, frequency, repetition, req_ptr->reason_budget, context_ckpt,
                        true, &api_tools);
                note_gen_stats(app, g);
                if (!g.aborted) sse(sink, "done", metrics_json(g));
                return finish_stream(sink);
            } catch (const std::exception& ex) {
                sse(sink, "error", "{\"error\":" + jstr(ex.what()) + "}");
            }
            return finish_stream(sink);
        });

        (void)req;
}

} // namespace aul

