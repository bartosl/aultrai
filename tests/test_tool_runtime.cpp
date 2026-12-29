// Automated CPU regression suite for Aultrai's unified Tool + Thinking + Media runtime.
// Covers all 11 supported model families (Muse 1.5, Qwen4, Qwen3.5/MoE, MiniCPM5,
// DeepSeek 4.1, Gemma 4, LFM2, Inkling 2, DeepSeek-R1, Granite 4, Llama 3, Flint).
// Runs in < 1 s on CPU with zero GPU / GGUF dependencies.
#include "model/ds41_chat.h"
#include "server/chat_msg.h"
#include "server/image_input.h"
#include "server/json.h"
#include "server/model_caps.h"
#include "server/reason_budget.h"
#include "server/tool_runtime.h"
#include "server/tools.h"
#include "tokenizer.h"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using namespace aul;

namespace {

static int g_passed = 0;

#define CHECK(cond)                                                                             \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);              \
            return 1;                                                                           \
        }                                                                                       \
    } while (0)

#define PASS(name)                                                                              \
    do {                                                                                        \
        g_passed++;                                                                             \
        std::printf("  [OK] %s\n", (name));                                                     \
    } while (0)

JV j_parse(const std::string& s) {
    JV v;
    bool ok = json_parse_full(s, v);
    assert(ok);
    return v;
}

std::vector<ToolSpec> make_test_specs() {
    return {
        {"execute", "Execute JavaScript snippet in sandbox",
         R"({"type":"object","properties":{"code":{"type":"string"},"timeout":{"type":"integer"},"dry_run":{"type":"boolean"},"tags":{"type":"array"},"meta":{"type":"object"},"note":{"type":["string","null"]}},"required":["code"]})",
         ""},
        {"read", "Read a workspace file",
         R"({"type":"object","properties":{"path":{"type":"string"},"limit":{"type":"integer"}},"required":["path"]})",
         ""}
    };
}

struct PipeResult {
    std::string reasoning;
    std::string text;
    std::vector<ToolCallOut> calls;
};

PipeResult run_stream_pipeline(const std::string& family, const std::string& raw_stream,
                               bool starts_in_think, const ToolRegistry& reg, size_t chunk_sz) {
    PipeResult out;
    std::string buf;
    MarkdownFenceTracker fence;
    int n_calls = 0;

    const bool structured_tok = (family == "muse");
    ThinkStreamSplitter splitter(!structured_tok, starts_in_think);

    auto emit_tracked = [&](const std::string& s) {
        if (s.empty()) return;
        fence.advance(s, 0, s.size());
        out.text += s;
    };

    auto dispatch = [&](ToolCallOut& tc) -> bool {
        if (!reg.normalize_call(tc)) return false;
        tc.id = "call_" + std::to_string(++n_calls);
        out.calls.push_back(tc);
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

    auto flush = [&](bool final) {
        if (family == "muse") {
            static const std::string kWrapClose = "</atem:function_calls>";
            static const std::string kInvClose = "</atem:invoke>";
            auto emit_m = [&](const std::string& raw) {
                std::string c = strip_muse_stray_specials(raw);
                if (!c.empty()) emit_tracked(c);
            };
            auto run_blk = [&](const std::string& blk) {
                std::vector<ToolCallOut> cs;
                if (parse_muse_atem_calls_schema(blk, "", reg, cs)) {
                    for (auto& tc : cs) {
                        tc.id = "call_" + std::to_string(++n_calls);
                        out.calls.push_back(tc);
                    }
                } else {
                    emit_m(blk);
                }
            };
            for (;;) {
                bool is_wrap = false;
                size_t p = find_muse_atem_open_unmasked(buf, fence, is_wrap);
                if (p == std::string::npos) {
                    size_t n = buf.size();
                    if (!final) n -= std::min(n, held_muse_atem_tag(buf, n));
                    if (n) { emit_m(buf.substr(0, n)); buf.erase(0, n); }
                    return;
                }
                if (p) { emit_m(buf.substr(0, p)); buf.erase(0, p); }
                if (is_wrap) {
                    size_t q = buf.find(kWrapClose);
                    if (q == std::string::npos) {
                        if (!final) return;
                        run_blk(buf);
                        buf.clear();
                        return;
                    }
                    std::string blk = buf.substr(0, q + kWrapClose.size());
                    buf.erase(0, q + kWrapClose.size());
                    run_blk(blk);
                } else {
                    size_t q = buf.find(kInvClose);
                    if (q == std::string::npos) {
                        if (!final) return;
                        emit_m(buf);
                        buf.clear();
                        return;
                    }
                    std::string blk = buf.substr(0, q + kInvClose.size());
                    buf.erase(0, q + kInvClose.size());
                    run_blk(blk);
                }
            }
        }
        if (family == "ds41") {
            static const char kDsOpen[] = "<\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C" " calls>";
            for (;;) {
                size_t p = find_unmasked_literal(buf, kDsOpen, fence);
                if (p == std::string::npos) {
                    size_t n = buf.size();
                    if (!final) n -= std::min(n, held_ds41_tag(buf, n));
                    if (n) { emit_tracked(buf.substr(0, n)); buf.erase(0, n); }
                    return;
                }
                if (p) { emit_tracked(buf.substr(0, p)); buf.erase(0, p); }
                size_t qend = find_ds41_calls_close(buf, 0);
                if (qend == std::string::npos) {
                    if (!final) return;
                    std::vector<ToolCallOut> cs;
                    bool any = false;
                    if (parse_ds41_tool_calls(buf, cs))
                        for (auto& tc : cs) if (dispatch(tc)) any = true;
                    if (!any) emit_tracked(buf);
                    buf.clear();
                    return;
                }
                std::string blk = buf.substr(0, qend);
                buf.erase(0, qend);
                std::vector<ToolCallOut> cs;
                bool any = false;
                if (parse_ds41_tool_calls(blk, cs))
                    for (auto& tc : cs) if (dispatch(tc)) any = true;
                if (!any) emit_tracked(blk);
            }
        }
        if (family == "lfm2") {
            static const char kS[] = "<|tool_call_start|>";
            static const char kE[] = "<|tool_call_end|>";
            const size_t kSL = sizeof(kS) - 1, kEL = sizeof(kE) - 1;
            for (;;) {
                size_t p = find_unmasked_literal(buf, kS, fence);
                if (p == std::string::npos) {
                    size_t n = buf.size();
                    if (!final) {
                        size_t hold = 0;
                        for (size_t k = std::min<size_t>(kSL - 1, n); k > 0; k--)
                            if (buf.compare(n - k, k, kS, k) == 0) { hold = k; break; }
                        n -= hold;
                    }
                    if (n) { emit_tracked(buf.substr(0, n)); buf.erase(0, n); }
                    return;
                }
                if (p) { emit_tracked(buf.substr(0, p)); buf.erase(0, p); }
                size_t q = buf.find(kE);
                if (q == std::string::npos) {
                    if (!final) return;
                    std::vector<ToolCallOut> cs;
                    bool any = false;
                    if (parse_lfm_tool_call(buf.substr(kSL), cs))
                        for (auto& tc : cs) if (dispatch(tc)) any = true;
                    if (!any) emit_tracked(buf.substr(kSL));
                    buf.clear();
                    return;
                }
                std::string body = buf.substr(kSL, q - kSL);
                buf.erase(0, q + kEL);
                std::vector<ToolCallOut> cs;
                bool any = false;
                if (parse_lfm_tool_call(body, cs))
                    for (auto& tc : cs) if (dispatch(tc)) any = true;
                if (!any) emit_tracked(body);
            }
        }
        for (;;) {
            size_t p = find_unmasked_literal(buf, "<tool_call>", fence);
            size_t pf = find_unmasked_fn_open(buf, fence);
            JsonToolScan js = scan_json_tool_call(buf, final);
            size_t pj = js.start;
            size_t best = p;
            int kind = 0;
            if (pf != std::string::npos && (best == std::string::npos || pf < best)) { best = pf; kind = 1; }
            if (pj != std::string::npos && (best == std::string::npos || pj < best)) { best = pj; kind = 2; }
            if (best == std::string::npos) {
                size_t n = buf.size();
                if (!final) {
                    size_t hold = held_tag(buf, n);
                    size_t bt = 0;
                    while (bt < n && bt < 2 && buf[n - 1 - bt] == '`') bt++;
                    hold = std::max(hold, bt);
                    n -= hold;
                }
                if (n) { emit_tracked(buf.substr(0, n)); buf.erase(0, n); }
                return;
            }
            if (best) { emit_tracked(buf.substr(0, best)); buf.erase(0, best); continue; }
            if (kind == 2) {
                if (js.pending) return;
                bool known = reg.tools.empty() || (reg.resolve(js.call.name) != nullptr);
                if (!(js.is_call && known && dispatch(js.call))) emit_tracked(buf.substr(0, js.end));
                buf.erase(0, js.end);
                continue;
            }
            if (kind == 1) {
                size_t q = buf.find("</function>");
                if (q == std::string::npos) {
                    if (!final) return;
                    ToolCallOut tc;
                    if (!(parse_tool_call_schema(buf, reg, tc) && dispatch(tc))) emit_tracked(buf);
                    buf.clear();
                    return;
                }
                std::string body = buf.substr(0, q + 11);
                buf.erase(0, q + 11);
                ToolCallOut tc;
                if (!(parse_tool_call_schema(body, reg, tc) && dispatch(tc))) emit_tracked(body);
                continue;
            }
            size_t q = buf.find("</tool_call>");
            if (q == std::string::npos) {
                if (!final) return;
                std::string body = buf.substr(11);
                ToolCallOut tc;
                if (!(parse_tool_call_schema(body, reg, tc) && dispatch(tc))) emit_tracked(body);
                buf.clear();
                return;
            }
            std::string body = buf.substr(11, q - 11);
            buf.erase(0, q + 12);
            ToolCallOut tc;
            if (!(parse_tool_call_schema(body, reg, tc) && dispatch(tc)))
                emit_tracked("<tool_call>" + body + "</tool_call>");
        }
    };

    auto on_r = [&](const std::string& r) { out.reasoning += r; };
    auto on_a = [&](const std::string& a) { buf += a; flush(false); };

    for (size_t i = 0; i < raw_stream.size(); i += chunk_sz) {
        std::string piece = raw_stream.substr(i, std::min(chunk_sz, raw_stream.size() - i));
        if (structured_tok) on_a(piece);
        else splitter.feed(piece, on_r, on_a);
    }
    if (!structured_tok) splitter.finish(on_r, on_a);
    flush(true);
    return out;
}

} // namespace

int main() {
    std::printf("=== Aultrai Universal Tool + Thinking + Media Runtime Test Suite ===\n");
    const auto specs = make_test_specs();
    const ToolRegistry reg = ToolRegistry::build(&specs);

    // 1. Wire-name resolution
    {
        CHECK(reg.resolve("execute") && reg.resolve("execute")->client_name == "execute");
        CHECK(reg.resolve("execute.execute") && reg.resolve("execute.execute")->client_name == "execute");
        CHECK(reg.resolve("functions.execute") && reg.resolve("functions.execute")->client_name == "execute");
        CHECK(reg.resolve("default.execute") && reg.resolve("default.execute")->client_name == "execute");
        CHECK(reg.resolve("call:execute") && reg.resolve("call:execute")->client_name == "execute");
        CHECK(reg.resolve("blender.read") && reg.resolve("blender.read")->client_name == "read");
        CHECK(reg.resolve("EXECUTE") && reg.resolve("EXECUTE")->client_name == "execute");
        CHECK(reg.resolve("unknown_tool") == nullptr);
        PASS("ToolRegistry wire-name resolution (all prefixes/namespaces)");
    }

    // 2. Think isolation for Qwen4 / Qwen3.5: tool tag inside <think> MUST NOT fire!
    {
        const std::string stream =
            "Rozmýšľam: môžem skúsiť <tool_call><function=execute><parameter=code>fake</parameter></function></tool_call> "
            "ale radšej napíšem čistý kód.\n</think>\n\n"
            "Spúšťam skript:\n"
            "<tool_call>\n<function=execute.execute>\n"
            "<parameter=code>\n12345\n</parameter>\n"
            "<parameter=timeout>\n45\n</parameter>\n"
            "<parameter=dry_run>\ntrue\n</parameter>\n"
            "</function>\n</tool_call>";
        for (size_t step : {1u, 2u, 5u, 13u, 64u}) {
            auto r = run_stream_pipeline("qwen", stream, /*starts_in_think=*/true, reg, step);
            CHECK(r.reasoning.find("Rozmýšľam") != std::string::npos);
            CHECK(r.reasoning.find("<tool_call>") != std::string::npos);
            CHECK(r.calls.size() == 1);
            CHECK(r.calls[0].name == "execute");
            JV args = j_parse(r.calls[0].arguments);
            CHECK(args.get("code")->type == JV::STR && args.get("code")->str == "12345");
            CHECK(args.get("timeout")->type == JV::NUM && args.get("timeout")->num == 45);
            CHECK(args.get("dry_run")->type == JV::BOOL && args.get("dry_run")->b == true);
            CHECK(r.text.find("Spúšťam skript:") != std::string::npos);
            CHECK(r.text.find("fake") == std::string::npos);
        }
        PASS("Qwen4/Qwen3.5 <think> isolation + schema string preservation + 1B..64B streaming");
    }

    // 3. Non-thinking model (Granite 4 / Llama 3 / no_think)
    {
        const std::string stream = "Ahoj, toto je priama odpoveď bez think bloku (čšžťďňľ).";
        for (size_t step : {1u, 3u, 7u, 64u}) {
            auto r = run_stream_pipeline("granite", stream, /*starts_in_think=*/false, reg, step);
            CHECK(r.reasoning.empty());
            CHECK(r.text == stream);
            CHECK(r.calls.empty());
        }
        PASS("Non-thinking models (Granite/Llama3/no_think): zero answer leak to reasoning_content");
    }

    // 4. DeepSeek-R1 style (no prompt prefill) + fenced JSON vs prose JSON
    {
        const std::string stream =
            "<think>Overujem formát: {\"name\":\"execute\",\"arguments\":{\"code\":\"in_think\"}}</think>\n\n"
            "Príklad objektu v texte:\n"
            "```json\n{\"name\":\"demo_widget\",\"arguments\":{\"x\":1}}\n```\n"
            "Teraz skutočné volanie:\n"
            "```json\n{\"name\":\"functions.execute\",\"arguments\":{\"code\":\"999\",\"timeout\":\"15\"}}\n```";
        for (size_t step : {1u, 4u, 17u}) {
            auto r = run_stream_pipeline("r1", stream, /*starts_in_think=*/false, reg, step);
            CHECK(r.reasoning.find("in_think") != std::string::npos);
            CHECK(r.text.find("demo_widget") != std::string::npos);
            CHECK(r.calls.size() == 1);
            CHECK(r.calls[0].name == "execute");
            JV args = j_parse(r.calls[0].arguments);
            CHECK(args.get("code")->type == JV::STR && args.get("code")->str == "999");
            CHECK(args.get("timeout")->type == JV::NUM && args.get("timeout")->num == 15);
        }
        PASS("DeepSeek-R1 DETECT <think> + declared-tool JSON guard vs prose JSON");
    }

    // 5. MiniCPM5: CDATA `]]>` escape round-trip + FenceTracker
    {
        JV tcs = j_parse(R"([{"id":"c1","type":"function","function":{"name":"execute","arguments":"{\"code\":\"x = arr[a[0]]>1 && true\",\"timeout\":10}"}}])");
        const std::string rendered = render_assistant_tool_calls_minicpm5(tcs);
        CHECK(rendered.find("]]]]><![CDATA[>") != std::string::npos);
        ToolCallOut parsed;
        CHECK(parse_tool_call_schema(rendered, reg, parsed));
        CHECK(parsed.name == "execute");
        JV pargs = j_parse(parsed.arguments);
        CHECK(pargs.get("code")->type == JV::STR && pargs.get("code")->str == "x = arr[a[0]]>1 && true");
        CHECK(pargs.get("timeout")->type == JV::NUM && pargs.get("timeout")->num == 10);

        const std::string stream =
            "Ukážka syntaxe:\n```xml\n<function name=\"execute\"><param name=\"code\">quoted</param></function>\n```\n"
            "<function name=\"execute\"><param name=\"code\">real_mcp5</param></function>";
        auto r = run_stream_pipeline("minicpm5", stream, false, reg, 3);
        CHECK(r.text.find("quoted") != std::string::npos);
        CHECK(r.calls.size() == 1 && r.calls[0].name == "execute");
        CHECK(j_parse(r.calls[0].arguments).get("code")->str == "real_mcp5");
        PASS("MiniCPM5 CDATA `]]>` escape round-trip + FenceTracker + schema coercion");
    }

    // 6. Muse Glimmer 1.5 (meta-models/muse-inference parity)
    {
        auto h1 = parse_muse_header("assistant to=execute.execute constrain=xml");
        CHECK(h1.valid && h1.recipient == "execute.execute" && h1.constrain == "xml");
        const std::string stream =
            "Pozri príklad:\n```xml\n<atem:function_calls><atem:invoke name=\"execute\"><atem:parameter name=\"code\">quoted</atem:parameter></atem:invoke></atem:function_calls>\n```\n"
            "Pokračujem.<|eom|>atem:function_calls <atem:invoke name=\"execute.execute\">"
            "<atem:parameter name=\"code\">true</atem:parameter>"
            "<atem:parameter name=\"dry_run\">true</atem:parameter>"
            "</atem:invoke></atem:function_calls>";
        for (size_t step : {1u, 2u, 9u}) {
            auto r = run_stream_pipeline("muse", stream, false, reg, step);
            CHECK(r.text.find("quoted") != std::string::npos);
            CHECK(r.text.find("<|eom|>") == std::string::npos);
            CHECK(r.calls.size() == 1 && r.calls[0].name == "execute");
            JV args = j_parse(r.calls[0].arguments);
            CHECK(args.get("code")->type == JV::STR && args.get("code")->str == "true");
            CHECK(args.get("dry_run")->type == JV::BOOL && args.get("dry_run")->b == true);
        }
        PASS("Muse Glimmer 1.5 ATEM + constrain= + FenceTracker + stray control strip");
    }

    // 7. DeepSeek 4.1 DSML
    {
        const std::string ds_open = "<\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C" " calls>";
        const std::string ds_close = "</\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C" " calls>";
        const std::string ds_inv_o = "<\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C" " invoke";
        const std::string ds_inv_c = "</\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C" " invoke>";
        const std::string ds_par_o = "<\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C" " parameter";
        const std::string ds_par_c = "</\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C" " parameter>";

        const std::string stream =
            "Myslím si niečo...</think>\n" + ds_open + "\n" +
            ds_inv_o + " name=\"execute.execute\">\n" +
            ds_par_o + " name=\"code\" string=\"true\">42" + ds_par_c + "\n" +
            ds_par_o + " name=\"timeout\" string=\"false\">12" + ds_par_c + "\n" +
            ds_inv_c + "\n" + ds_close;
        auto r = run_stream_pipeline("ds41", stream, true, reg, 5);
        CHECK(r.reasoning.find("Myslím") != std::string::npos);
        CHECK(r.calls.size() == 1 && r.calls[0].name == "execute");
        JV args = j_parse(r.calls[0].arguments);
        CHECK(args.get("code")->type == JV::STR && args.get("code")->str == "42");
        CHECK(args.get("timeout")->type == JV::NUM && args.get("timeout")->num == 12);

        JV hist = j_parse(R"({"messages":[{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"execute","arguments":"{\"code\":\"ok\"}"}}]}]})");
        std::vector<ChatMsg> msgs;
        parse_chat_messages(hist, msgs, false, false, false, false, false, false, /*ds41=*/true, false);
        CHECK(msgs.size() == 1);
        CHECK(msgs[0].tool_calls.find("DSML") != std::string::npos);
        CHECK(msgs[0].tool_calls.find("<tool_call>") == std::string::npos);
        PASS("DeepSeek 4.1 DSML parsing + <think> isolation + 2nd-turn DSML history");
    }

    // 8. Gemma 4 native DSL + chat_prompt_gemma4
    {
        const std::string g4_call =
            "<|tool_call>call:execute.execute{code:<|\"|>12345<|\"|>,timeout:20,dry_run:true,tags:[<|\"|>a<|\"|>,<|\"|>b<|\"|>]}<tool_call|>";
        ToolCallOut tc;
        CHECK(parse_gemma4_tool_call(g4_call, reg, tc));
        CHECK(tc.name == "execute");
        JV args = j_parse(tc.arguments);
        CHECK(args.get("code")->type == JV::STR && args.get("code")->str == "12345");
        CHECK(args.get("timeout")->type == JV::NUM && args.get("timeout")->num == 20);
        CHECK(args.get("dry_run")->type == JV::BOOL && args.get("dry_run")->b == true);
        CHECK(args.get("tags")->type == JV::ARR && args.get("tags")->arr.size() == 2);

        JV hist = j_parse(R"({"messages":[
            {"role":"user","content":"Run it"},
            {"role":"assistant","content":"","reasoning_content":"Thinking first","tool_calls":[{"id":"c1","type":"function","function":{"name":"execute","arguments":"{\"code\":\"hi\",\"timeout\":5}"}}]},
            {"role":"tool","name":"execute","content":"done"}
        ]})");
        std::vector<ChatMsg> msgs;
        parse_chat_messages(hist, msgs, false, false, false, false, false, false, false, /*gemma4=*/true);
        CHECK(msgs.size() == 3);
        CHECK(msgs[1].tool_calls == "<|tool_call>call:execute{code:<|\"|>hi<|\"|>,timeout:5}<tool_call|>");

        Tokenizer tok;
        tok.gemma4 = true;
        std::vector<ChatTool> ctools = {{"execute", "Run JS", specs[0].params, "function"}};
        const std::string pr = tok.chat_prompt(msgs, true, true, "", ctools);
        CHECK(pr.find("<|tool>execute{") != std::string::npos);
        CHECK(pr.find("<|channel>thought\nThinking first\n<channel|>") != std::string::npos);
        CHECK(pr.find("<|tool_call>call:execute{code:<|\"|>hi<|\"|>,timeout:5}<tool_call|>") != std::string::npos);
        CHECK(pr.find("<tool_call|><tool_call|>") == std::string::npos);
        CHECK(pr.find("<|tool_response><|tool_response>") == std::string::npos);
        PASS("Gemma 4 native DSL parser + renderer + multi-turn chat_prompt");
    }

    // 9. LFM2 & Inkling normalized through ToolRegistry
    {
        const std::string stream =
            "Planujem...</think><|tool_call_start|>[execute.execute(code='777', timeout=8)]<|tool_call_end|>";
        auto r = run_stream_pipeline("lfm2", stream, true, reg, 4);
        CHECK(r.calls.size() == 1 && r.calls[0].name == "execute");
        JV args = j_parse(r.calls[0].arguments);
        CHECK(args.get("code")->type == JV::STR && args.get("code")->str == "777");
        CHECK(args.get("timeout")->type == JV::NUM && args.get("timeout")->num == 8);

        ToolCallOut itc;
        CHECK(parse_inkling_tool_call("execute{\"name\":\"execute\",\"args\":{\"code\":123,\"timeout\":\"9\"}}", itc));
        CHECK(reg.normalize_call(itc));
        JV iargs = j_parse(itc.arguments);
        CHECK(iargs.get("code")->type == JV::STR && iargs.get("code")->str == "123");
        CHECK(iargs.get("timeout")->type == JV::NUM && iargs.get("timeout")->num == 9);
        PASS("LFM2 & Inkling schema normalization + wire-name resolution");
    }

    // 10. Non-ChatML templates (Granite 4, Llama 3, Flint, DeepSeek-Llama)
    {
        const std::string plain = render_tools_plain_block("You are helpful.", specs);
        CHECK(plain.find("<|im_start|>") == std::string::npos);
        CHECK(plain.find("<|im_end|>") == std::string::npos);
        CHECK(plain.find("<tools>") != std::string::npos);

        std::vector<ChatMsg> msgs = {{"system", "You are helpful.", "", "", "", "", {}, {}},
                                     {"user", "Hi", "", "", "", "", {}, {}}};

        Tokenizer t_granite; t_granite.granite = true;
        std::string p_g = t_granite.chat_prompt(msgs, true, false, plain);
        CHECK(p_g.find("<|start_of_role|>system<|end_of_role|>") != std::string::npos);
        CHECK(p_g.find("<|im_start|>") == std::string::npos && p_g.find("<|im_end|>") == std::string::npos);

        Tokenizer t_llama3; t_llama3.llama3_chat = true;
        std::string p_l = t_llama3.chat_prompt(msgs, true, false, plain);
        CHECK(p_l.find("<|start_header_id|>system<|end_header_id|>") != std::string::npos);
        CHECK(p_l.find("<tools>") != std::string::npos);
        CHECK(p_l.find("<|im_start|>") == std::string::npos && p_l.find("<|im_end|>") == std::string::npos);

        Tokenizer t_flint; t_flint.flint = true;
        std::string p_f = t_flint.chat_prompt(msgs, true, false, plain);
        CHECK(p_f.rfind("<|system|>", 0) == 0);
        CHECK(p_f.find("<tools>") != std::string::npos);
        CHECK(p_f.find("<|im_start|>") == std::string::npos && p_f.find("<|im_end|>") == std::string::npos);

        Tokenizer t_ds; t_ds.ds_chat = true;
        std::string p_d = t_ds.chat_prompt(msgs, true, false, plain);
        CHECK(p_d.find("<tools>") != std::string::npos);
        CHECK(p_d.find("<|im_end|>") == std::string::npos);
        PASS("Non-ChatML templates (Granite/Llama3/Flint/DeepSeek-Llama): clean tools, zero ChatML leak");
    }

    // 11. Strict mode vs recoverable mode
    {
        ToolRegistry strict_reg = reg;
        strict_reg.strict_mode = true;

        const std::string dup_qwen =
            "<function=execute><parameter=code>first</parameter><parameter=code>second</parameter></function>";
        ToolCallOut tc_rec;
        CHECK(parse_tool_call_schema(dup_qwen, reg, tc_rec));
        CHECK(j_parse(tc_rec.arguments).get("code")->str == "second");

        ToolCallOut tc_str;
        std::string why;
        CHECK(!parse_tool_call_schema(dup_qwen, strict_reg, tc_str, &why));
        CHECK(why == "duplicate_parameter:code");

        why.clear();
        CHECK(!parse_tool_call_schema("<function=bogus><parameter=x>1</parameter></function>",
                                      strict_reg, tc_str, &why));
        CHECK(why == "undefined_tool:bogus");

        why.clear();
        CHECK(!parse_tool_call_schema("<function=execute><parameter=timeout>5</parameter></function>",
                                      strict_reg, tc_str, &why));
        CHECK(why == "missing_required:code");
        PASS("Strict mode vs recoverable mode (duplicate param, undefined tool, missing required)");
    }

    // 12. ModelCaps + Universal Media / Fallback regression
    {
        ModelCaps muse_caps = model_caps_for_arch("muse-glimmer", true, 256, true);
        CHECK(muse_caps.vision && muse_caps.video && muse_caps.files && muse_caps.tool_images);
        CHECK(model_caps_json(muse_caps).find("\"video\":true") != std::string::npos);

        ModelCaps qwen_novis = model_caps_for_arch("qwen4exp", false, 0, true);
        CHECK(!qwen_novis.vision && !qwen_novis.video && qwen_novis.files);

        JV mreq = j_parse(R"({"messages":[{"role":"user","content":[
            {"type":"text","text":"Inspect this:"},
            {"type":"image_url","image_url":{"url":"data:image/x-portable-pixmap;base64,UDYKMiAyCjI1NQp////AAAAAAAA"}},
            {"type":"file","file":{"filename":"note.txt","file_data":"data:text/plain;base64,SGVsbG8gV29ybGQh"}}
        ]}]})");
        std::vector<ChatMsg> msgs;
        parse_chat_messages(mreq, msgs, false, false, true, false, true, false);
        std::vector<ImageInput> imgs;
        std::string ierr;
        MediaPrepSummary sum;
        CHECK(prepare_chat_media_and_files(msgs, qwen_novis, imgs, ierr, &sum));
        CHECK(imgs.empty());
        CHECK(sum.files_extracted == 1 && sum.fallback_notes == 1);
        CHECK(msgs[0].content.find("Hello World!") != std::string::npos);
        CHECK(msgs[0].content.find("has no vision projector loaded") != std::string::npos);
        PASS("ModelCaps + universal file/image fallback without HTTP 400");
    }

    std::printf("=== ALL %d TEST GROUPS PASSED ===\n", g_passed);
    return 0;
}
