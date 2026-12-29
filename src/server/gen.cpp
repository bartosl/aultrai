#include "model/ds41_chat.h"
// Generated module split from server.cpp (2026-10-31 refactor); edit as a normal module.
#include "server/gen.h"
#include "server/json.h"
#include "server/prefix_reuse.h"
#include "server/reason_budget.h"
#include "server/tool_runtime.h"
#include "server/tools.h"
#include "model.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace aul {

void sse(httplib::DataSink& sink, const char* ev, const std::string& json) {
    std::string s = "event: ";
    s += ev;
    s += "\ndata: ";
    s += json;
    s += "\n\n";
    sink.write(s.data(), s.size());
}

bool sse_ok(httplib::DataSink& sink, const char* ev, const std::string& json) {
    std::string s = "event: ";
    s += ev;
    s += "\ndata: ";
    s += json;
    s += "\n\n";
    return sink.write(s.data(), s.size());
}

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

void gen_run(App& app, const std::vector<int32_t>& ids, int max_tokens, float temp,
               int top_k, float top_p, uint64_t seed, const std::vector<std::string>& stops,
               const std::function<bool(const std::string&)>& on_delta, GenOut& g, bool tools,
               const std::function<bool(const ToolCallOut&)>& on_tool,
               const std::function<bool()>& peer_alive,
               const std::function<bool(const std::string&)>& on_reason, float presence,
               float frequency, float repetition, int reason_budget_override,
               const std::string& context_ckpt, bool save_context,
               const std::vector<ToolSpec>* tool_specs) {
    Engine& e = *app.engine;
    g = GenOut{};
    const bool lfm = e.tok.lfm2;
    const int32_t inkling_model_end = e.tok.token_id("<|content_model_end_sampling|>");
    const bool inkling = e.tok.inkling;
    const int32_t ink_model = inkling ? e.tok.token_id("<|message_model|>") : -1;
    const int32_t ink_text = inkling ? e.tok.token_id("<|content_text|>") : -1;
    const int32_t ink_think = inkling ? e.tok.token_id("<|content_thinking|>") : -1;
    const int32_t ink_invoke = inkling ? e.tok.token_id("<|content_invoke_tool_json|>") : -1;
    const int32_t ink_end = inkling ? e.tok.token_id("<|end_message|>") : -1;

    const bool muse = e.tok.muse;
    const int32_t muse_start = muse ? e.tok.token_id("<|start|>") : -1;
    const int32_t muse_msg = muse ? e.tok.token_id("<|message|>") : -1;
    const int32_t muse_eom = muse ? e.tok.token_id("<|eom|>") : -1;
    const int32_t muse_eot = muse ? e.tok.eot_id : -1;

    const bool gemma4 = e.tok.gemma4;
    const int32_t g4_chan_open = gemma4 ? e.tok.token_id("<|channel>") : -1;
    const int32_t g4_chan_close = gemma4 ? e.tok.token_id("<channel|>") : -1;
    const int32_t g4_tc_open = gemma4 ? e.tok.token_id("<|tool_call>") : -1;
    const int32_t g4_tc_close = gemma4 ? e.tok.token_id("<tool_call|>") : -1;
    const int32_t g4_turn_end = gemma4 ? e.tok.token_id("<turn|>") : -1;

    const ToolRegistry tool_reg = ToolRegistry::build(tool_specs);

    int reason_budget = reason_budget_tokens(max_tokens);
    if (const char* rb_env = getenv("AULTRAI_REASON_BUDGET")) {
        const int v = atoi(rb_env);
        if (v > 0) reason_budget = v;
    }
    if (reason_budget_override > 0) reason_budget = reason_budget_override;
    std::vector<int32_t> think_close_ids;
    if (!inkling && !muse && !gemma4) {
        const int32_t one = e.tok.token_id(think_close_tag());
        if (one >= 0) think_close_ids.push_back(one);
        else think_close_ids = e.tok.encode(think_close_tag());
    }
    const bool structured_tok_reason = inkling || muse || gemma4;
    const bool reason_on = !structured_tok_reason && !think_close_ids.empty();
    const std::string prompt_text = !structured_tok_reason ? e.tok.decode(ids) : std::string();
    const bool reason_starts_inside = !structured_tok_reason && starts_inside_think(prompt_text);
    ReasonBudget reason(reason_on, reason_starts_inside, reason_budget);
    ThinkStreamSplitter think_split(!structured_tok_reason, reason_starts_inside);
    if (tools && getenv("AULTRAI_DBG_TOKENS"))
        logi("[reason] on=%d starts_inside=%d close_ids=%zu budget=%d", reason_on ? 1 : 0,
             reason_starts_inside ? 1 : 0, think_close_ids.size(), reason_budget);

    std::string buf;
    std::string rbuf;
    std::string ink_name, ink_args;
    enum class Ink { NONE, HEADER, THINK, TEXT, INVOKE };
    Ink ink = Ink::NONE;

    enum class Muse { HEADER, THINK, TEXT, INVOKE, WAIT_START };
    Muse muse_st = Muse::TEXT;
    int muse_think_tokens = 0;
    std::string muse_hdr, muse_recipient, muse_invoke_buf;

    enum class Gemma { TEXT, CHAN_NAME, THINK, TOOL_CALL };
    Gemma g4_st = Gemma::TEXT;
    int g4_think_tokens = 0;
    std::string g4_chan_name, g4_tc_buf;

    MarkdownFenceTracker ans_fence;

    if (muse) {
        size_t last_open = SIZE_MAX;
        for (size_t i = ids.size(); i > 0; i--) {
            const int32_t id = ids[i - 1];
            if (id == muse_msg || id == muse_eom || id == muse_eot) break;
            if (id == muse_start) {
                last_open = i - 1;
                break;
            }
        }
        if (last_open != SIZE_MAX) {
            muse_st = Muse::HEADER;
            if (last_open + 1 < ids.size()) {
                std::vector<int32_t> tail(ids.begin() + (long)(last_open + 1), ids.end());
                muse_hdr = e.tok.decode(tail, true);
            }
        }
    }

    int n_calls = 0;
    size_t stop_hold = 0;
    for (const auto& st : stops) stop_hold = std::max(stop_hold, st.empty() ? 0 : st.size() - 1);

    auto emit = [&](const std::string& s) {
        if (s.empty()) return;
        g.text += s;
        if (on_delta && !on_delta(s)) g.aborted = true;
    };
    auto emit_tracked = [&](const std::string& s) {
        if (s.empty()) return;
        ans_fence.advance(s, 0, s.size());
        emit(s);
    };
    auto flush_reason = [&](bool final) {
        size_t n = final ? rbuf.size() : utf8_safe_len(rbuf);
        if (n) {
            std::string s = rbuf.substr(0, n);
            rbuf.erase(0, n);
            g.reasoning += s;
            if (on_reason && !on_reason(s)) g.aborted = true;
        }
    };

    auto dispatch_call = [&](ToolCallOut& tc, const std::string& fallback_name = std::string()) -> bool {
        std::string why;
        if (!tool_reg.normalize_call(tc, fallback_name, &why)) {
            if (tool_reg.debug_log && !why.empty())
                logi("[tool-rt] rejected call '%s' (%s)", tc.name.c_str(), why.c_str());
            return false;
        }
        tc.id = "call_" + std::to_string(++n_calls);
        g.calls.push_back(tc);
        if (on_tool && !on_tool(tc)) g.aborted = true;
        return true;
    };

    auto held_tag = [](const std::string& s, size_t n) -> size_t {
        static const char kTag[] = "<tool_call>";
        static const char kFn[] = "<function";
        size_t best = 0;
        for (size_t k = std::min<size_t>(sizeof(kTag) - 2, n); k > 0; k--)
            if (s.compare(n - k, k, kTag, k) == 0) { best = k; break; }
        for (size_t k = std::min<size_t>(sizeof(kFn) - 1, n); k > best; k--)
            if (s.compare(n - k, k, kFn, k) == 0) { best = k; break; }
        return best;
    };
    auto held_lfm = [](const std::string& s, size_t n) -> size_t {
        static const char kTag[] = "<|tool_call_start|>";
        for (size_t k = std::min<size_t>(sizeof(kTag) - 2, n); k > 0; k--)
            if (s.compare(n - k, k, kTag, k) == 0) return k;
        return 0;
    };
    auto held_g4_tc = [](const std::string& s, size_t n) -> size_t {
        static const char kTag[] = "<|tool_call>";
        for (size_t k = std::min<size_t>(sizeof(kTag) - 2, n); k > 0; k--)
            if (s.compare(n - k, k, kTag, k) == 0) return k;
        return 0;
    };

    std::function<void(bool)> flush = [&](bool final) {
        if (inkling || (muse && !tools)) {
            size_t n = utf8_safe_len(buf);
            if (!final) {
                const size_t hold = muse ? std::max(held_muse_atem_tag(buf, n), std::min(stop_hold, n))
                                         : std::min(stop_hold, n);
                n -= hold;
            }
            if (n) {
                std::string chunk_s = buf.substr(0, n);
                buf.erase(0, n);
                emit(muse ? strip_muse_stray_specials(chunk_s) : chunk_s);
            }
            return;
        }
        if (muse && tools) {
            static const std::string kWrapClose = "</atem:function_calls>";
            static const std::string kInvClose = "</atem:invoke>";
            auto emit_muse_tracked = [&](const std::string& raw) {
                const std::string clean = strip_muse_stray_specials(raw);
                if (!clean.empty()) emit_tracked(clean);
            };
            auto dispatch_atem_block = [&](const std::string& block) {
                std::vector<ToolCallOut> calls;
                std::string why;
                if (parse_muse_atem_calls_schema(block, "", tool_reg, calls, &why)) {
                    for (auto& tc : calls) {
                        tc.id = "call_" + std::to_string(++n_calls);
                        g.calls.push_back(tc);
                        if (on_tool && !on_tool(tc)) g.aborted = true;
                    }
                } else {
                    if (tool_reg.debug_log && !why.empty())
                        logi("[muse-atem] inline block kept as text (%s)", why.c_str());
                    emit_muse_tracked(block);
                }
            };
            for (;;) {
                bool is_wrapper = false;
                const size_t p = find_muse_atem_open_unmasked(buf, ans_fence, is_wrapper);
                if (p == std::string::npos) {
                    size_t n = utf8_safe_len(buf);
                    if (!final) {
                        const size_t hold = std::max(held_muse_atem_tag(buf, n), std::min(stop_hold, n));
                        n -= hold;
                    }
                    if (n) {
                        emit_muse_tracked(buf.substr(0, n));
                        buf.erase(0, n);
                    }
                    return;
                }
                if (p > 0) {
                    emit_muse_tracked(buf.substr(0, p));
                    buf.erase(0, p);
                }
                if (is_wrapper) {
                    const size_t q = buf.find(kWrapClose);
                    if (q == std::string::npos) {
                        if (!final) return;
                        dispatch_atem_block(buf);
                        buf.clear();
                        return;
                    }
                    const std::string block = buf.substr(0, q + kWrapClose.size());
                    buf.erase(0, q + kWrapClose.size());
                    dispatch_atem_block(block);
                } else {
                    const size_t q = buf.find(kInvClose);
                    if (q == std::string::npos) {
                        if (!final) return;
                        emit_muse_tracked(buf);
                        buf.clear();
                        return;
                    }
                    const std::string block = buf.substr(0, q + kInvClose.size());
                    buf.erase(0, q + kInvClose.size());
                    size_t ws = 0;
                    while (ws < buf.size() && (buf[ws] == ' ' || buf[ws] == '\t' || buf[ws] == '\r' || buf[ws] == '\n'))
                        ws++;
                    if (buf.compare(ws, kWrapClose.size(), kWrapClose) == 0)
                        buf.erase(0, ws + kWrapClose.size());
                    dispatch_atem_block(block);
                }
            }
        }
        if (!tools) {
            size_t n = utf8_safe_len(buf);
            if (!final) n -= std::min(stop_hold, n);
            if (n) { emit(buf.substr(0, n)); buf.erase(0, n); }
            return;
        }
        if (gemma4) {
            static const char kG4Open[] = "<|tool_call>";
            static const char kG4Close[] = "<tool_call|>";
            const size_t kOL = sizeof(kG4Open) - 1, kCL = sizeof(kG4Close) - 1;
            for (;;) {
                const size_t p = find_unmasked_literal(buf, kG4Open, ans_fence);
                if (p == std::string::npos) {
                    size_t n = utf8_safe_len(buf);
                    if (!final) {
                        const size_t hold = std::max(held_g4_tc(buf, n), std::min(stop_hold, n));
                        n -= hold;
                    }
                    if (n) { emit_tracked(buf.substr(0, n)); buf.erase(0, n); }
                    return;
                }
                if (p) { emit_tracked(buf.substr(0, p)); buf.erase(0, p); }
                const size_t q = buf.find(kG4Close, kOL);
                if (q == std::string::npos) {
                    if (!final) return;
                    ToolCallOut tc;
                    std::string why;
                    if (parse_gemma4_tool_call(buf.substr(kOL), tool_reg, tc, &why)) {
                        tc.id = "call_" + std::to_string(++n_calls);
                        g.calls.push_back(tc);
                        if (on_tool && !on_tool(tc)) g.aborted = true;
                    } else if (!tool_reg.strict_mode) {
                        emit_tracked(buf.substr(kOL));
                    }
                    buf.clear();
                    return;
                }
                const std::string body = buf.substr(kOL, q - kOL);
                buf.erase(0, q + kCL);
                ToolCallOut tc;
                std::string why;
                if (parse_gemma4_tool_call(body, tool_reg, tc, &why)) {
                    tc.id = "call_" + std::to_string(++n_calls);
                    g.calls.push_back(tc);
                    if (on_tool && !on_tool(tc)) g.aborted = true;
                } else if (!tool_reg.strict_mode) {
                    emit_tracked(body);
                }
            }
        }
        if (e.tok.ds41) {
            static const char kDsOpen[] = "<\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C" " calls>";
            for (;;) {
                const size_t p = find_unmasked_literal(buf, kDsOpen, ans_fence);
                if (p == std::string::npos) {
                    size_t n = utf8_safe_len(buf);
                    if (!final) {
                        size_t hold = std::max(held_ds41_tag(buf, n), std::min(stop_hold, n));
                        n -= hold;
                    }
                    if (n) { emit_tracked(buf.substr(0, n)); buf.erase(0, n); }
                    return;
                }
                if (p) { emit_tracked(buf.substr(0, p)); buf.erase(0, p); }
                size_t qend = find_ds41_calls_close(buf, 0);
                if (qend == std::string::npos) {
                    if (final) {
                        std::vector<ToolCallOut> calls;
                        bool any = false;
                        if (parse_ds41_tool_calls(buf, calls)) {
                            for (auto& tc : calls)
                                if (dispatch_call(tc)) any = true;
                        }
                        if (!any && !tool_reg.strict_mode) emit_tracked(buf);
                        buf.clear();
                    }
                    return;
                }
                std::string block = buf.substr(0, qend);
                buf.erase(0, qend);
                std::vector<ToolCallOut> calls;
                bool any = false;
                if (parse_ds41_tool_calls(block, calls)) {
                    for (auto& tc : calls)
                        if (dispatch_call(tc)) any = true;
                }
                if (!any && !tool_reg.strict_mode) emit_tracked(block);
            }
        }
        if (lfm) {
            static const char kStart[] = "<|tool_call_start|>";
            static const char kEnd[] = "<|tool_call_end|>";
            const size_t kSL = sizeof(kStart) - 1, kEL = sizeof(kEnd) - 1;
            for (;;) {
                const size_t p = find_unmasked_literal(buf, kStart, ans_fence);
                if (p == std::string::npos) {
                    size_t n = utf8_safe_len(buf);
                    if (!final) {
                        size_t hold = held_lfm(buf, n);
                        hold = std::max(hold, std::min(stop_hold, n));
                        n -= hold;
                    }
                    if (n) { emit_tracked(buf.substr(0, n)); buf.erase(0, n); }
                    return;
                }
                if (p) { emit_tracked(buf.substr(0, p)); buf.erase(0, p); }
                size_t q = buf.find(kEnd);
                if (q == std::string::npos) {
                    if (final) {
                        std::vector<ToolCallOut> calls;
                        bool any = false;
                        if (parse_lfm_tool_call(buf.substr(kSL), calls)) {
                            for (auto& tc : calls)
                                if (dispatch_call(tc)) any = true;
                        }
                        if (!any && !tool_reg.strict_mode) emit_tracked(buf.substr(kSL));
                        buf.clear();
                    }
                    return;
                }
                std::string body = buf.substr(kSL, q - kSL);
                buf.erase(0, q + kEL);
                std::vector<ToolCallOut> calls;
                bool any = false;
                if (parse_lfm_tool_call(body, calls)) {
                    for (auto& tc : calls)
                        if (dispatch_call(tc)) any = true;
                }
                if (!any && !tool_reg.strict_mode) emit_tracked(body);
            }
        }
        for (;;) {
            const size_t p = find_unmasked_literal(buf, "<tool_call>", ans_fence);
            const size_t pf = find_unmasked_fn_open(buf, ans_fence);
            JsonToolScan js = scan_json_tool_call(buf, final);
            const size_t pj = js.start;
            size_t best = p;
            int kind = 0;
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
                    size_t bt = 0;
                    while (bt < n && bt < 2 && buf[n - 1 - bt] == '`') bt++;
                    hold = std::max(hold, bt);
                    hold = std::max(hold, std::min(stop_hold, n));
                    n -= hold;
                }
                if (n) { emit_tracked(buf.substr(0, n)); buf.erase(0, n); }
                return;
            }
            if (best) {
                emit_tracked(buf.substr(0, best));
                buf.erase(0, best);
                continue;
            }
            if (kind == 2) {
                if (js.pending) return;
                const bool name_known = tool_reg.tools.empty() ||
                                        (tool_reg.resolve(js.call.name) != nullptr);
                bool pushed = js.is_call && name_known && dispatch_call(js.call);
                if (!pushed) emit_tracked(buf.substr(0, js.end));
                buf.erase(0, js.end);
                continue;
            }
            if (kind == 1) {
                size_t q = buf.find("</function>");
                if (q == std::string::npos) {
                    if (!final) return;
                    std::string body = buf;
                    ToolCallOut tc;
                    std::string why;
                    if (!(parse_tool_call_schema(body, tool_reg, tc, &why) && dispatch_call(tc))) {
                        if (!tool_reg.strict_mode) emit_tracked(body);
                    }
                    buf.clear();
                    return;
                }
                std::string body = buf.substr(0, q + 11);
                buf.erase(0, q + 11);
                ToolCallOut tc;
                std::string why;
                if (!(parse_tool_call_schema(body, tool_reg, tc, &why) && dispatch_call(tc))) {
                    if (!tool_reg.strict_mode) emit_tracked(body);
                }
                continue;
            }
            size_t q = buf.find("</tool_call>");
            if (q == std::string::npos) {
                if (final) {
                    std::string body = buf.substr(11);
                    std::vector<ToolCallOut> calls;
                    std::string why;
                    bool any = false;
                    if (parse_tool_calls_schema(body, tool_reg, calls, &why)) {
                        for (auto& tc : calls)
                            if (dispatch_call(tc)) any = true;
                    }
                    if (!any && !tool_reg.strict_mode) emit_tracked(body);
                    buf.clear();
                }
                return;
            }
            std::string body = buf.substr(11, q - 11);
            buf.erase(0, q + 12);
            std::vector<ToolCallOut> calls;
            std::string why;
            bool any = false;
            if (parse_tool_calls_schema(body, tool_reg, calls, &why)) {
                for (auto& tc : calls)
                    if (dispatch_call(tc)) any = true;
            }
            if (!any && !tool_reg.strict_mode) emit_tracked("<tool_call>" + body + "</tool_call>");
        }
    };

    auto finalize_muse_invoke = [&]() {
        if (!muse || muse_st != Muse::INVOKE || muse_invoke_buf.empty()) return;
        std::vector<ToolCallOut> calls;
        std::string why;
        if (tools && parse_muse_atem_calls_schema(muse_invoke_buf, muse_recipient, tool_reg, calls, &why)) {
            for (auto& tc : calls) {
                tc.id = "call_" + std::to_string(++n_calls);
                g.calls.push_back(tc);
                if (on_tool && !on_tool(tc)) g.aborted = true;
            }
        } else {
            if (tool_reg.debug_log && !why.empty())
                logi("[muse-atem] invoke segment fallback (%s, recipient=%s)",
                     why.c_str(), muse_recipient.c_str());
            if (!tool_reg.strict_mode) emit(strip_muse_stray_specials(muse_invoke_buf));
        }
        muse_invoke_buf.clear();
    };

    auto finalize_gemma4_tool = [&]() {
        if (!gemma4 || g4_st != Gemma::TOOL_CALL || g4_tc_buf.empty()) return;
        ToolCallOut tc;
        std::string why;
        if (tools && parse_gemma4_tool_call(g4_tc_buf, tool_reg, tc, &why)) {
            tc.id = "call_" + std::to_string(++n_calls);
            g.calls.push_back(tc);
            if (on_tool && !on_tool(tc)) g.aborted = true;
        } else {
            if (tool_reg.debug_log && !why.empty())
                logi("[gemma4] tool call fallback (%s)", why.c_str());
            if (!tool_reg.strict_mode) emit_tracked(g4_tc_buf);
        }
        g4_tc_buf.clear();
    };

    auto feed_answer_text = [&](const std::string& dec) {
        if (dec.empty()) return;
        buf += dec;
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

    auto on_token = [&](int32_t t, bool) {
        if (t == inkling_model_end) {
            if (inkling) { flush_reason(true); flush(true); }
            g.aborted = true;
            return;
        }
        if (muse && muse_eot >= 0 && t == muse_eot) {
            finalize_muse_invoke();
            flush_reason(true);
            flush(true);
            g.aborted = true;
            return;
        }
        if (gemma4 && g4_turn_end >= 0 && t == g4_turn_end) {
            finalize_gemma4_tool();
            flush_reason(true);
            flush(true);
            g.aborted = true;
            return;
        }
        g.n_out++;
        if (inkling) {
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
                        dispatch_call(tc, ink_name);
                    } else if (tool_reg.debug_log) {
                        logi("[inkling] dropped malformed invoke payload (name=%s)", ink_name.c_str());
                    }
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
        }
        if (muse) {
            if (t == muse_eom) {
                finalize_muse_invoke();
                flush_reason(true);
                flush(true);
                muse_hdr.clear();
                muse_recipient.clear();
                muse_st = Muse::WAIT_START;
                return;
            }
            if (t == muse_start) {
                finalize_muse_invoke();
                flush_reason(true);
                flush(true);
                muse_hdr.clear();
                muse_recipient.clear();
                muse_st = Muse::HEADER;
                return;
            }
            if (t == muse_msg) {
                flush_reason(true);
                flush(true);
                ans_fence.reset();
                const MuseHeaderInfo hi = parse_muse_header(muse_hdr);
                muse_recipient = hi.recipient;
                if (tool_reg.debug_log) {
                    logi("[muse-atem] header recipient='%s' constrain='%s'",
                         muse_recipient.c_str(), hi.constrain.c_str());
                }
                if (muse_recipient == "self") {
                    muse_st = Muse::THINK;
                } else if (tools && !muse_recipient.empty() &&
                           muse_recipient != "user" && muse_recipient != "commentary") {
                    muse_invoke_buf.clear();
                    muse_st = Muse::INVOKE;
                } else {
                    muse_st = Muse::TEXT;
                }
                return;
            }
            if (muse_st == Muse::WAIT_START) {
                const std::string piece = e.tok.decode({t}, false);
                if (!trim_ws(piece).empty()) {
                    muse_hdr = piece;
                    muse_st = Muse::HEADER;
                }
                return;
            }
            if (muse_st == Muse::HEADER) {
                muse_hdr += e.tok.decode({t}, false);
                return;
            }
            if (muse_st == Muse::THINK) {
                rbuf += e.tok.decode_stream(t);
                flush_reason(false);
                if (++muse_think_tokens == reason_budget &&
                    muse_eom >= 0 && muse_start >= 0 && muse_msg >= 0) {
                    e.set_forced_token(muse_eom);
                    e.set_forced_token(muse_start);
                    for (int32_t hid : e.tok.encode("assistant to=user", false))
                        e.set_forced_token(hid);
                    e.set_forced_token(muse_msg);
                    logi("[reason] muse think budget %d reached -> forced assistant to=user",
                         reason_budget);
                }
                return;
            }
            if (muse_st == Muse::INVOKE) {
                muse_invoke_buf += e.tok.decode_stream(t);
                return;
            }
        }
        if (gemma4) {
            if (g4_chan_open >= 0 && t == g4_chan_open) {
                finalize_gemma4_tool();
                flush_reason(true);
                flush(true);
                g4_chan_name.clear();
                g4_st = Gemma::CHAN_NAME;
                return;
            }
            if (g4_chan_close >= 0 && t == g4_chan_close) {
                flush_reason(true);
                g4_chan_name.clear();
                g4_st = Gemma::TEXT;
                return;
            }
            if (g4_tc_open >= 0 && t == g4_tc_open) {
                flush_reason(true);
                flush(true);
                g4_tc_buf.clear();
                g4_st = Gemma::TOOL_CALL;
                return;
            }
            if (g4_tc_close >= 0 && t == g4_tc_close) {
                finalize_gemma4_tool();
                g4_st = Gemma::TEXT;
                return;
            }
            if (g4_st == Gemma::CHAN_NAME) {
                const std::string piece = e.tok.decode({t}, false);
                const size_t nl = piece.find('\n');
                if (nl != std::string::npos) {
                    g4_chan_name += piece.substr(0, nl);
                    const std::string rem = piece.substr(nl + 1);
                    const std::string cname = trim_ws(g4_chan_name);
                    g4_st = (cname == "thought" || cname == "thinking" || cname == "reasoning")
                                ? Gemma::THINK
                                : Gemma::TEXT;
                    if (!rem.empty()) {
                        if (g4_st == Gemma::THINK) { rbuf += rem; flush_reason(false); }
                        else feed_answer_text(rem);
                    }
                } else {
                    g4_chan_name += piece;
                    if (g4_chan_name.size() > 32) g4_st = Gemma::TEXT;
                }
                return;
            }
            if (g4_st == Gemma::THINK) {
                rbuf += e.tok.decode_stream(t);
                flush_reason(false);
                if (++g4_think_tokens == reason_budget && g4_chan_close >= 0) {
                    e.set_forced_token(g4_chan_close);
                    logi("[reason] gemma4 think budget %d reached -> forced <channel|>", reason_budget);
                }
                return;
            }
            if (g4_st == Gemma::TOOL_CALL) {
                g4_tc_buf += e.tok.decode_stream(t);
                return;
            }
        }
        if (tools && getenv("AULTRAI_DBG_TOKENS"))
            logi("[tok] %d '%s'", t, e.tok.token_str(t).c_str());
        const std::string dec = e.tok.decode_stream(t);
        if (reason.on_token(dec)) {
            for (int32_t id : think_close_ids) e.set_forced_token(id);
            logi("[reason] budget %d reached -> forced %s", reason_budget, think_close_tag());
        }
        if (!structured_tok_reason) {
            think_split.feed(
                dec,
                [&](const std::string& r) { rbuf += r; flush_reason(false); },
                [&](const std::string& a) { feed_answer_text(a); });
        } else {
            feed_answer_text(dec);
        }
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
               repetition, resume_from, context_ckpt, save_context);
    g.context_tokens = (long long)ids.size();
    // The full prompt is now written: positions < resume_from came from the slot,
    // the suffix from this run. Remember it for the next turn.
    if (prefix_eligible) prefix_cache().remember(ids, ids.size(), pchunk, prefix_key);
    if (!structured_tok_reason) {
        think_split.finish(
            [&](const std::string& r) { rbuf += r; flush_reason(false); },
            [&](const std::string& a) { feed_answer_text(a); });
    }
    finalize_gemma4_tool();
    finalize_muse_invoke();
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
        g.ctx_saved_tokens = gs.ctx_saved_tokens;
        g.ctx_saved_bytes = (long long)gs.ctx_saved_bytes;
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
    app.st.kv_pos = (int)g.kv_pos;
}

std::string metrics_json(const GenOut& g) {
    double pre = g.prefill_ms > 0 ? (double)g.prefill_tokens * 1000.0 / g.prefill_ms : 0.0;
    double dec = (g.decode_ms > 0 && g.decode_tokens > 1)
                     ? (double)(g.decode_tokens - 1) * 1000.0 / g.decode_ms
                     : 0.0;
    char b[512];
    snprintf(b, sizeof(b),
             "{\"ttft_ms\":%.1f,\"prefill_ms\":%.1f,\"prefill_tps\":%.1f,\"prompt_tokens\":%lld,"
             "\"context_tokens\":%lld,\"decode_ms\":%.1f,\"decode_tps\":%.1f,\"gen_tokens\":%lld,"
             "\"ctx_saved_tokens\":%lld,\"ctx_saved_bytes\":%lld}",
             g.ttft_ms, g.prefill_ms, pre, g.prefill_tokens, g.context_tokens, g.decode_ms, dec,
             g.decode_tokens, g.ctx_saved_tokens, g.ctx_saved_bytes);
    return std::string(b);
}

} // namespace aul
