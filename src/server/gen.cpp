#include "model/ds41_chat.h"
// Generated module split from server.cpp (2026-10-31 refactor); edit as a normal module.
#include "server/gen.h"
#include "server/json.h"
#include "server/prefix_reuse.h"
#include "server/reason_budget.h"
#include "server/tools.h"
#include "model.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace aul {

void sse(httplib::DataSink& sink, const char* ev, const std::string& json) {
    std::string s = "event: ";
    s += ev;
    s += "\ndata: ";
    s += json;
    s += "\n\n";
    sink.write(s.data(), s.size());
}

// write an SSE event, true if the client is still connected
bool sse_ok(httplib::DataSink& sink, const char* ev, const std::string& json) {
    std::string s = "event: ";
    s += ev;
    s += "\ndata: ";
    s += json;
    s += "\n\n";
    return sink.write(s.data(), s.size());
}

// This vendored cpp-httplib only terminates a chunked body in sink.done();
// returning false from the provider drops the connection mid-body, which
// clients report as "response ended prematurely".
bool finish_stream(httplib::DataSink& sink) {
    sink.done();
    return true;
}

std::string ctx_check(App& app, size_t prompt_tokens, int& max_tokens) {
    const int ctx = app.opt.ctx;
    const int room = ctx - (int)prompt_tokens;
    if (room <= 0) {
        char b[320];
        snprintf(b, sizeof(b),
                 "context length exceeded: prompt %zu tokens >= ctx %d. "
                 "Start the server with a bigger --ctx (e.g. --ctx 16384) or send less history.",
                 prompt_tokens, ctx);
        return std::string(b);
    }
    if (max_tokens > room) max_tokens = room;
    return std::string();
}

// Earliest tool-call function opener: Qwen's "<function=name>" or MiniCPM5's
// "<function name=\"name\">". A bare "<function" without a delimiter is held
// by held_tag() until the next token arrives.
static size_t find_fn_open(const std::string& s) {
    static const std::string k = "<function";
    size_t i = 0;
    while ((i = s.find(k, i)) != std::string::npos) {
        const size_t j = i + k.size();
        if (j < s.size()) {
            const char c = s[j];
            if (c == '=' || c == ' ' || c == '>' || c == '\t' || c == '\r' || c == '\n') return i;
        }
        i = j;
    }
    return std::string::npos;
}

void gen_run(App& app, const std::vector<int32_t>& ids, int max_tokens, float temp,
               int top_k, float top_p, uint64_t seed, const std::vector<std::string>& stops,
               const std::function<bool(const std::string&)>& on_delta, GenOut& g, bool tools,
               const std::function<bool(const ToolCallOut&)>& on_tool,
               const std::function<bool()>& peer_alive,
               const std::function<bool(const std::string&)>& on_reason, float presence,
               float frequency, float repetition) {
    Engine& e = *app.engine;
    g = GenOut{};
    const bool lfm = e.tok.lfm2;
    // Inkling's end-of-turn token is normally eos_id (200006), so the sampler
    // already stops. Keep a second guard for a GGUF that omits it: never decode
    // or emit it, and end generation with finish_reason=stop.
    const int32_t inkling_model_end = e.tok.token_id("<|content_model_end_sampling|>");
    const bool inkling = e.tok.inkling;
    const int32_t ink_model = inkling ? e.tok.token_id("<|message_model|>") : -1;
    const int32_t ink_text = inkling ? e.tok.token_id("<|content_text|>") : -1;
    const int32_t ink_think = inkling ? e.tok.token_id("<|content_thinking|>") : -1;
    const int32_t ink_invoke = inkling ? e.tok.token_id("<|content_invoke_tool_json|>") : -1;
    const int32_t ink_end = inkling ? e.tok.token_id("<|end_message|>") : -1;
    // Reasoning budget: a thinking model with tools can reason until
    // max_tokens and never reach the answer or a tool call. Track the think
    // block from the decoded text and, once the budget is spent, force the
    // model's own close token; generation then continues with the rest of the
    // budget, so the turn can still answer or call a tool.
    int reason_budget = reason_budget_tokens(max_tokens);
    if (const char* rb_env = getenv("AULTRAI_REASON_BUDGET")) {
        const int v = atoi(rb_env);
        if (v > 0) reason_budget = v;
    }
    std::vector<int32_t> think_close_ids;
    if (tools && !inkling) {
        const int32_t one = e.tok.token_id(think_close_tag());
        if (one >= 0) think_close_ids.push_back(one);
        else think_close_ids = e.tok.encode(think_close_tag());
    }
    const bool reason_on = tools && !inkling && !think_close_ids.empty();
    const bool reason_starts_inside =
        reason_on && starts_inside_think(e.tok.decode(ids));
    ReasonBudget reason(reason_on, reason_starts_inside, reason_budget);
    if (tools && getenv("AULTRAI_DBG_TOKENS"))
        logi("[reason] on=%d starts_inside=%d close_ids=%zu budget=%d", reason_on ? 1 : 0,
             reason_starts_inside ? 1 : 0, think_close_ids.size(), reason_budget);
    std::string buf; // decoded, not yet emitted/classified
    std::string rbuf; // Inkling reasoning, decoded but not yet flushed
    std::string ink_name, ink_args;
    enum class Ink { NONE, HEADER, THINK, TEXT, INVOKE };
    Ink ink = Ink::NONE;
    int n_calls = 0;
    size_t stop_hold = 0;
    for (const auto& st : stops) stop_hold = std::max(stop_hold, st.empty() ? 0 : st.size() - 1);
    auto emit = [&](const std::string& s) {
        if (s.empty()) return;
        g.text += s;
        if (on_delta && !on_delta(s)) g.aborted = true;
    };
    // Inkling reasoning: same utf8-safe prefix rule as text, but never stop-matched.
    auto flush_reason = [&](bool final) {
        size_t n = utf8_safe_len(rbuf);
        if (n) {
            std::string s = rbuf.substr(0, n);
            rbuf.erase(0, n);
            g.reasoning += s;
            if (on_reason && !on_reason(s)) g.aborted = true;
        }
        (void)final;
    };
    // trailing bytes that could still become "<tool_call>"
    auto held_tag = [](const std::string& s, size_t n) -> size_t {
        static const char kTag[] = "<tool_call>";
        static const char kFn[] = "<function=";
        size_t best = 0;
        for (size_t k = std::min<size_t>(sizeof(kTag) - 2, n); k > 0; k--)
            if (s.compare(n - k, k, kTag, k) == 0) { best = k; break; }
        for (size_t k = std::min<size_t>(sizeof(kFn) - 2, n); k > best; k--)
            if (s.compare(n - k, k, kFn, k) == 0) { best = k; break; }
        return best;
    };
    // same for LFM2's (control) tool-call marker
    auto held_lfm = [](const std::string& s, size_t n) -> size_t {
        static const char kTag[] = "<|tool_call_start|>";
        for (size_t k = std::min<size_t>(sizeof(kTag) - 2, n); k > 0; k--)
            if (s.compare(n - k, k, kTag, k) == 0) return k;
        return 0;
    };
    std::function<void(bool)> flush = [&](bool final) {
        if (inkling) {
            // Inkling never runs the Qwen XML / LFM tool parsers: markers are
            // already dropped by decode_stream and the state machine splits
            // reasoning from text, so only the utf8/stop hold applies here.
            size_t n = utf8_safe_len(buf);
            if (!final) n -= std::min(stop_hold, n);
            if (n) { emit(buf.substr(0, n)); buf.erase(0, n); }
            return;
        }
        if (!tools) {
            size_t n = utf8_safe_len(buf);
            if (!final) n -= std::min(stop_hold, n);
            if (n) { emit(buf.substr(0, n)); buf.erase(0, n); }
            return;
        }
        if (e.tok.ds41) {
            for (;;) {
                size_t p = find_ds41_calls_open(buf);
                if (p == std::string::npos) {
                    size_t n = utf8_safe_len(buf);
                    if (!final) {
                        size_t hold = std::max(held_ds41_tag(buf, n), std::min(stop_hold, n));
                        n -= hold;
                    }
                    if (n) { emit(buf.substr(0, n)); buf.erase(0, n); }
                    return;
                }
                if (p) { emit(buf.substr(0, p)); buf.erase(0, p); }
                size_t qend = find_ds41_calls_close(buf, 0);
                if (qend == std::string::npos) {
                    if (final) {
                        std::vector<ToolCallOut> calls;
                        if (parse_ds41_tool_calls(buf, calls)) {
                            for (auto& tc : calls) {
                                tc.id = "call_" + std::to_string(++n_calls);
                                g.calls.push_back(tc);
                                if (on_tool && !on_tool(tc)) g.aborted = true;
                            }
                        } else {
                            emit(buf);
                        }
                        buf.clear();
                    }
                    return;
                }
                std::string block = buf.substr(0, qend);
                buf.erase(0, qend);
                std::vector<ToolCallOut> calls;
                if (parse_ds41_tool_calls(block, calls)) {
                    for (auto& tc : calls) {
                        tc.id = "call_" + std::to_string(++n_calls);
                        g.calls.push_back(tc);
                        if (on_tool && !on_tool(tc)) g.aborted = true;
                    }
                } else {
                    emit(block);
                }
            }
        }
        if (lfm) {
            static const char kStart[] = "<|tool_call_start|>";
            static const char kEnd[] = "<|tool_call_end|>";
            const size_t kSL = sizeof(kStart) - 1, kEL = sizeof(kEnd) - 1;
            for (;;) {
                size_t p = buf.find(kStart);
                if (p == std::string::npos) {
                    size_t n = utf8_safe_len(buf);
                    if (!final) {
                        size_t hold = held_lfm(buf, n);
                        hold = std::max(hold, std::min(stop_hold, n));
                        n -= hold;
                    }
                    if (n) { emit(buf.substr(0, n)); buf.erase(0, n); }
                    return;
                }
                if (p) { emit(buf.substr(0, p)); buf.erase(0, p); }
                size_t q = buf.find(kEnd);
                if (q == std::string::npos) {
                    if (final) {
                        // Unterminated call: salvage what we can, but never leak
                        // the control-token markers into the answer.
                        std::vector<ToolCallOut> calls;
                        if (parse_lfm_tool_call(buf.substr(kSL), calls)) {
                            for (auto& tc : calls) {
                                tc.id = "call_" + std::to_string(++n_calls);
                                g.calls.push_back(tc);
                                if (on_tool && !on_tool(tc)) g.aborted = true;
                            }
                        } else {
                            emit(buf.substr(kSL)); // unparsable: show the payload
                        }
                        buf.clear();
                    }
                    return;
                }
                std::string body = buf.substr(kSL, q - kSL);
                buf.erase(0, q + kEL);
                std::vector<ToolCallOut> calls;
                if (parse_lfm_tool_call(body, calls)) {
                    for (auto& tc : calls) {
                        tc.id = "call_" + std::to_string(++n_calls);
                        g.calls.push_back(tc);
                        if (on_tool && !on_tool(tc)) g.aborted = true;
                    }
                } else {
                    emit(body); // unparsable: show the payload, not the markers
                }
            }
        }
        auto push_call = [&](ToolCallOut& tc) -> bool {
            // Never hand the client an empty-name/argument call: finish_reason
            // becomes tool_calls and the tool result goes nowhere.
            if (trim_ws(tc.name).empty() || tc.arguments.empty()) return false;
            tc.id = "call_" + std::to_string(++n_calls);
            g.calls.push_back(tc);
            if (on_tool && !on_tool(tc)) g.aborted = true;
            return true;
        };
        for (;;) {
            size_t p = buf.find("<tool_call>");
            size_t pf = find_fn_open(buf);
            // Bare / fenced JSON calls (DeepSeek-R1 distills and similar). The
            // scanner holds a '{' candidate until the object closes, so a
            // token chunk never leaks a partial call as answer text.
            JsonToolScan js = scan_json_tool_call(buf, final);
            size_t pj = js.start;
            size_t best = p;
            int kind = 0; // 0 = <tool_call>, 1 = bare <function, 2 = JSON
            if (pf != std::string::npos && (best == std::string::npos || pf < best)) {
                best = pf;
                kind = 1;
            }
            if (pj != std::string::npos && (best == std::string::npos || pj < best)) {
                best = pj;
                kind = 2;
            }
            if (best == std::string::npos) {
                size_t n = utf8_safe_len(buf);
                if (!final) {
                    size_t hold = held_tag(buf, n);
                    // hold a trailing partial fence opener ("`" / "``") so a
                    // split ```json is not emitted before its body arrives
                    size_t bt = 0;
                    while (bt < n && bt < 2 && buf[n - 1 - bt] == '`') bt++;
                    hold = std::max(hold, bt);
                    hold = std::max(hold, std::min(stop_hold, n));
                    n -= hold;
                }
                if (n) { emit(buf.substr(0, n)); buf.erase(0, n); }
                return;
            }
            if (best) {
                emit(buf.substr(0, best));
                buf.erase(0, best);
                continue;
            }
            if (kind == 2) {
                if (js.pending) return; // hold until the object closes / final
                bool pushed = js.is_call && push_call(js.call);
                if (!pushed) emit(buf.substr(0, js.end));
                buf.erase(0, js.end);
                continue;
            }
            if (kind == 1) {
                // Some Qwen-family models emit the inner <function=..> block
                // without the <tool_call> wrapper; accept it instead of leaking
                // the raw XML into the answer.
                size_t q = buf.find("</function>");
                if (q == std::string::npos) {
                    if (!final) return; // wait for the closing tag
                    std::string body = buf;
                    ToolCallOut tc;
                    if (!(parse_tool_call(body, tc) && push_call(tc))) emit(body);
                    buf.clear();
                    return;
                }
                std::string body = buf.substr(0, q + 11);
                buf.erase(0, q + 11);
                ToolCallOut tc;
                if (!(parse_tool_call(body, tc) && push_call(tc))) emit(body);
                continue;
            }
            size_t q = buf.find("</tool_call>");
            if (q == std::string::npos) {
                if (final) {
                    // Unterminated call: try to salvage it, but never leak the
                    // raw XML into the answer (that used to show up as
                    // "</parameter></function></to ol_call>" in the chat).
                    std::string body = buf.substr(11);
                    ToolCallOut tc;
                    // A failed parse must not swallow the remaining text.
                    if (!(parse_tool_call(body, tc) && push_call(tc))) emit(body);
                    buf.clear();
                }
                return;
            }
            std::string body = buf.substr(11, q - 11);
            buf.erase(0, q + 12);
            ToolCallOut tc;
            if (!(parse_tool_call(body, tc) && push_call(tc)))
                emit("<tool_call>" + body + "</tool_call>");
        }
    };
    auto on_token = [&](int32_t t, bool) {
        if (t == inkling_model_end) {
            // model ended the turn; no text after this token
            if (inkling) { flush_reason(true); flush(true); }
            g.aborted = true;
            return;
        }
        g.n_out++;
        if (inkling) {
            // <|message_model|>{name}<|content_*|>...<|end_message|>. The header
            // and control markers are never emitted; thinking goes to
            // g.reasoning, text through the normal stops/utf8 path, and tool
            // JSON is buffered until end_message (parsed only when tools is on).
            if (t == ink_model) {
                flush_reason(true);
                flush(true);
                ink = Ink::HEADER;
                ink_name.clear();
                return;
            }
            if (t == ink_think) {
                flush(true);
                rbuf.clear();
                ink = Ink::THINK;
                return;
            }
            if (t == ink_text) {
                flush_reason(true);
                ink = Ink::TEXT;
                return;
            }
            if (t == ink_invoke) {
                flush_reason(true);
                flush(true);
                ink = Ink::INVOKE;
                ink_args.clear();
                return;
            }
            if (t == ink_end) {
                if (ink == Ink::INVOKE && tools) {
                    ToolCallOut tc;
                    if (parse_inkling_tool_call(ink_name + ink_args, tc)) {
                        tc.id = "call_" + std::to_string(++n_calls);
                        g.calls.push_back(tc);
                        if (on_tool && !on_tool(tc)) g.aborted = true;
                    }
                    // malformed invoke payload is dropped, never shown as text
                }
                ink_name.clear();
                ink_args.clear();
                flush_reason(true);
                flush(true);
                ink = Ink::NONE;
                return;
            }
            if (ink == Ink::HEADER) {
                ink_name += e.tok.decode_stream(t);
                return;
            }
            if (ink == Ink::THINK) {
                rbuf += e.tok.decode_stream(t);
                flush_reason(false);
                return;
            }
            if (ink == Ink::INVOKE) {
                ink_args += e.tok.decode_stream(t);
                return;
            }
            // TEXT (and NONE, e.g. stray text after end_message): normal path.
        }
        if (tools && getenv("AULTRAI_DBG_TOKENS"))
            logi("[tok] %d '%s'", t, e.tok.token_str(t).c_str());
        const std::string dec = e.tok.decode_stream(t); // raw bytes: may end mid-character
        buf += dec;
        if (reason.on_token(dec)) {
            for (int32_t id : think_close_ids) e.set_forced_token(id);
            logi("[reason] budget %d reached -> forced %s", reason_budget, think_close_tag());
        }
        for (const auto& st : stops) {
            if (st.empty()) continue;
            size_t p = buf.find(st);
            if (p != std::string::npos) {
                buf.resize(p);
                g.aborted = true;
            }
        }
        flush(false);
    };
    const uint64_t my_epoch = g_gen_epoch.fetch_add(1, std::memory_order_relaxed) + 1;
    auto stop = [&]() {
        // a client that hangs up (Stop button, closed window) does not make
        // sink.write() fail for a long time: the tiny SSE chunks just sit in
        // the socket buffer and generation keeps the engine busy for the whole
        // answer. The provider passes a peer check that polls the socket.
        if (g_gen_stop.load(std::memory_order_relaxed) >= my_epoch) g.aborted = true;
        if (!g.aborted && peer_alive && !peer_alive()) g.aborted = true;
        return g.aborted;
    };
    // MCP5-PX1 prefix KV reuse. Off by default; only the server chat path may
    // use it, and only for architectures whose only cross-chunk prefill state is
    // KV. MTP/DSpark are primed during prefill, so a reused trunk prefix would
    // leave their state stale: gate them off (plus recurrent-state archs).
    const bool prefix_opt_in = getenv("AULTRAI_PREFIX_REUSE") != nullptr;
    const bool prefix_batched = getenv("AULTRAI_NO_BATCHED_PREFILL") == nullptr &&
                                getenv("AULTRAI_MOE_NO_BATCH") == nullptr;
    const int pchunk = e.prefill_chunk();
    const bool prefix_eligible =
        prefix_opt_in && prefix_batched && !e.caps_.hybrid && !e.caps_.shortconv &&
        !e.caps_.inkling && !e.caps_.qwen4 && !e.has_mtp_block() && !e.draft_active() &&
        e.moe_batch_ok();
    uint32_t resume_from = 0;
    std::string prefix_key;
    if (prefix_eligible) {
        prefix_key = e.arch() + "|" + app.model_path + "|" + std::to_string(app.opt.ctx) + "|" +
                     std::to_string(pchunk);
        const PrefixMatch pm = prefix_cache().prepare(ids, pchunk, prefix_key);
        resume_from = (uint32_t)pm.resume;
        if (pm.resume > 0)
            logi("[prefix] reuse %zu/%zu (matched %zu, chunk %d)", pm.resume, ids.size(),
                 pm.matched, pchunk);
        else if (pm.matched >= (size_t)pchunk)
            logi("[prefix] no reuse: matched %zu floored below chunk %d", pm.matched, pchunk);
    }
    e.generate(ids, max_tokens, temp, top_k, top_p, seed, on_token, stop, presence, frequency,
               repetition, resume_from);
    // The full prompt is now written: positions < resume_from came from the slot,
    // the suffix from this run. Remember it for the next turn.
    if (prefix_eligible) prefix_cache().remember(ids, ids.size(), pchunk, prefix_key);
    flush_reason(true);
    flush(true);
    g.hit_limit = !g.aborted && g.n_out >= max_tokens;
    {
        const GenStats& gs = e.stats;
        g.ttft_ms = gs.ttft_ms;
        g.prefill_ms = gs.prefill_ms;
        g.decode_ms = gs.decode_ms;
        g.prefill_tokens = gs.prefill_tokens;
        g.decode_tokens = gs.decode_tokens;
        g.kv_pos = gs.kv_pos;
    }
}

void note_gen_stats(App& app, const GenOut& g) {
    double pre_tps = g.prefill_ms > 0 ? (double)g.prefill_tokens * 1000.0 / g.prefill_ms : 0.0;
    double dec_tps = (g.decode_ms > 0 && g.decode_tokens > 1)
                         ? (double)(g.decode_tokens - 1) * 1000.0 / g.decode_ms
                         : 0.0;
    std::lock_guard<std::mutex> slk(app.st_mu);
    app.st.requests++;
    app.st.tokens_in += g.prefill_tokens;
    app.st.tokens_out += g.decode_tokens;
    app.st.sum_ttft += g.ttft_ms;
    app.st.sum_pre += g.prefill_ms;
    app.st.sum_dec += g.decode_ms;
    app.st.last_ttft = g.ttft_ms;
    app.st.last_pre = g.prefill_ms;
    app.st.last_dec = g.decode_ms;
    app.st.last_pre_tps = pre_tps;
    app.st.last_dec_tps = dec_tps;
    app.st.last_prompt = (int)g.prefill_tokens;
    app.st.last_gen = (int)g.decode_tokens;
    app.st.last_total = g.ttft_ms + g.decode_ms;  // close enough for /v1 (UI shows
                                                  // ttft+decode anyway)
    app.st.kv_pos = g.kv_pos;
}

std::string metrics_json(const GenOut& g) {
    double pre = g.prefill_ms > 0 ? (double)g.prefill_tokens * 1000.0 / g.prefill_ms : 0.0;
    double dec = (g.decode_ms > 0 && g.decode_tokens > 1)
                     ? (double)(g.decode_tokens - 1) * 1000.0 / g.decode_ms
                     : 0.0;
    char b[384];
    snprintf(b, sizeof(b),
             "{\"ttft_ms\":%.1f,\"prefill_ms\":%.1f,\"prefill_tps\":%.1f,\"prompt_tokens\":%lld,"
             "\"decode_ms\":%.1f,\"decode_tps\":%.1f,\"gen_tokens\":%lld}",
             g.ttft_ms, g.prefill_ms, pre, g.prefill_tokens, g.decode_ms, dec, g.decode_tokens);
    return std::string(b);
}

} // namespace aul
