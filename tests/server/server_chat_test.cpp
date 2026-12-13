// Server chat integration unit tests (INK-040). No engine/GPU:
//  - request JSON -> ChatMsg/ChatTool -> chat_prompt matches the pinned
//    Inkling fixtures (C1-C6) byte-for-byte;
//  - Inkling parser fields (parts, reasoning, name, tool ids/args);
//  - Qwen/LFM message flattening regression;
//  - OpenAI SSE chunk wire shape (oai_chunk).
//
// Build: tests\server\build_server.bat
// Run:   build\server\server_chat_test.exe [model.gguf] [chat-cases.json]
#include "gguf.h"
#include "model/autofit.h"
#include "model/fit_plan.h"
#include "model/load_error.h"
#include "server/chat_msg.h"
#include "server/json.h"
#include "server/oai_chunk.h"
#include "server/tools.h"
#include "tokenizer.h"

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

using namespace aul;

// Defined in sampling_defaults_test.cpp; shares the counters with this runner.
void run_sampling_defaults_tests(int& g_pass, int& g_fail);
// Defined in prefix_reuse_test.cpp; pure LCP/floor/slot checks (no GPU).
void run_prefix_reuse_tests(int& g_pass, int& g_fail);
// Defined in ctx_budget_test.cpp; pure explicit-ctx budget arithmetic (no GPU).
void run_ctx_budget_tests(int& g_pass, int& g_fail);
// Defined in sched_test.cpp; cron-lite matcher + schedules.json store (no GPU).
void run_sched_tests(int& g_pass, int& g_fail);
// Defined in reason_budget_test.cpp; think-block tracker + budget decision (no GPU).
void run_reason_budget_tests(int& g_pass, int& g_fail);

static int g_fail = 0;
static int g_pass = 0;

static void check(bool ok, const std::string& name, const std::string& want = "",
                  const std::string& got = "") {
    if (ok) {
        g_pass++;
        printf("[ OK ] %s\n", name.c_str());
        return;
    }
    g_fail++;
    printf("[FAIL] %s\n", name.c_str());
    if (!want.empty() || !got.empty()) {
        printf("       want: %s\n", want.c_str());
        printf("       got : %s\n", got.c_str());
    }
}

static void canon(const JV& v, std::string& o) {
    switch (v.type) {
        case JV::NUL: o += "null"; break;
        case JV::BOOL: o += v.b ? "true" : "false"; break;
        case JV::NUM: {
            char b[40];
            snprintf(b, sizeof(b), "%.15g", v.num);
            o += b;
            break;
        }
        case JV::STR: o += jstr(v.str); break;
        case JV::ARR:
            o += '[';
            for (size_t i = 0; i < v.arr.size(); i++) {
                if (i) o += ',';
                canon(v.arr[i], o);
            }
            o += ']';
            break;
        case JV::OBJ: {
            std::vector<size_t> idx(v.obj.size());
            for (size_t i = 0; i < idx.size(); i++) idx[i] = i;
            std::sort(idx.begin(), idx.end(),
                      [&](size_t a, size_t b) { return v.obj[a].first < v.obj[b].first; });
            o += '{';
            for (size_t i = 0; i < idx.size(); i++) {
                if (i) o += ',';
                o += jstr(v.obj[idx[i]].first);
                o += ':';
                canon(v.obj[idx[i]].second, o);
            }
            o += '}';
            break;
        }
    }
}

static std::string canon_str(const JV& v) {
    std::string o;
    canon(v, o);
    return o;
}

static void build_tools(const JV& arr, std::vector<ChatTool>& out) {
    for (const JV& jt : arr.arr) {
        const JV* fn = jt.get("function");
        if (!fn) fn = &jt;
        ChatTool t;
        if (const JV* n = fn->get("name")) t.name = n->s();
        if (const JV* d = fn->get("description")) t.description = d->s();
        if (const JV* p = fn->get("parameters")) t.parameters_json = canon_str(*p);
        if (const JV* ty = jt.get("type")) t.type = ty->s();
        out.push_back(std::move(t));
    }
}

static JV parse(const std::string& s) {
    JV v;
    json_parse_full(s, v);
    return v;
}

// Pure tool-rendering/parsing checks: no model, no GPU. Called by the normal
// run and by --unit-only (so the parser contract can be tested without Inkling).
static void run_tool_unit_tests() {
    // (a) MiniCPM5 system block: exact <tools> JSON + call instruction.
    {
        ToolSpec ts;
        ts.name = "write_file";
        ts.raw = R"({"type": "function", "function": {"name": "write_file", "description": "Write a file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}})";
        const std::string sb = system_block_minicpm5("You are a helpful assistant.", {ts});
        check(sb.rfind("<|im_start|>system\nYou are a helpful assistant.\n\n# Tools\n\n", 0) == 0,
              "minicpm5: system block prefix");
        check(sb.find("You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n" +
                          ts.raw + "\n</tools>") != std::string::npos,
              "minicpm5: <tools> JSON line", "one JSON per line", sb);
        check(sb.find("<function name=\"function-name\"><param name=\"param-name\">param-value</param></function>") !=
                  std::string::npos,
              "minicpm5: call-format instruction");
        check(sb.size() >= 11 && sb.compare(sb.size() - 11, 11, "<|im_end|>\n") == 0,
              "minicpm5: <|im_end|> terminator");

        ToolSpec fb;
        fb.name = "ping";
        fb.desc = "Ping";
        const std::string sb2 = system_block_minicpm5("", {fb});
        check(sb2.find("<tools>\n{\"function\": {") != std::string::npos &&
                  sb2.find("}, \"type\": \"function\"}\n</tools>") != std::string::npos,
              "minicpm5: fallback tool shape (no raw)");
    }

    // (a2) Qwen35moe/Qwen4 system block: with ws_write offered, the block must
    // tell the model to create files through ws_write instead of pasting
    // file contents into the chat (the Qwen4 snake-game regression).
    {
        ToolSpec ws;
        ws.name = "ws_write";
        ws.desc = "Write a whole text file in the conversation workspace";
        ws.raw = R"({"type": "function", "function": {"name": "ws_write", "description": "Write a file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}}}})";
        const std::string sb = system_block_qwen35moe("Be concise.", {ws});
        check(sb.find("you MUST create each file by calling ws_write right away") != std::string::npos,
              "qwen35moe: ws_write MUST instruction present with ws_write tool");
        check(sb.find("Do not paste file contents into the chat") != std::string::npos,
              "qwen35moe: no-paste-into-chat instruction");
        ToolSpec other;
        other.name = "get_time";
        const std::string sb2 = system_block_qwen35moe("", {other});
        check(sb2.find("calling ws_write right away") == std::string::npos,
              "qwen35moe: no ws_write instruction without ws_write tool");
    }

    // (b) <function name=..><param name=..> form.
    {
        ToolCallOut tc;
        const std::string call =
            "<function name=\"write_file\"><param name=\"path\">a.txt</param>"
            "<param name=\"content\">hi</param></function>";
        const bool ok = parse_tool_call(call, tc);
        check(ok && tc.name == "write_file", "minicpm5: function name", "write_file", tc.name);
        check(tc.arguments == "{\"path\":\"a.txt\",\"content\":\"hi\"}",
              "minicpm5: param arguments", "{\"path\":\"a.txt\",\"content\":\"hi\"}", tc.arguments);
    }

    // (c) CDATA value survives intact (newline, ampersand, angle bracket).
    {
        ToolCallOut tc;
        const std::string call =
            "<function name=\"write_file\"><param name=\"path\">b.txt</param>"
            "<param name=\"content\"><![CDATA[\nline1\nline2 & <tag>\n]]></param></function>";
        const bool ok = parse_tool_call(call, tc);
        JV args;
        const bool parsed = json_parse_full(tc.arguments, args);
        const JV* c = args.get("content");
        check(ok && parsed && c && c->s() == "\nline1\nline2 & <tag>\n",
              "minicpm5: CDATA value (leading/trailing newlines intact)",
              "\\nline1\\nline2 & <tag>\\n", c ? c->s() : std::string());
    }

    // Existing <parameter=> forms must keep working.
    {
        ToolCallOut tc;
        const std::string compact =
            "<tool_call>\n<function=write_file<parameter=path>hello.txt</parameter>"
            "<parameter=content>hi</parameter></function>\n</tool_call>";
        const bool ok = parse_tool_call(compact, tc);
        check(ok && tc.name == "write_file", "tool: compact <function=name<parameter=", "write_file",
              tc.name);
        check(tc.arguments.find("\"path\"") != std::string::npos &&
                  tc.arguments.find("hello.txt") != std::string::npos,
              "tool: compact args parsed", "{\"path\":\"hello.txt\"}", tc.arguments);

        ToolCallOut tc2;
        const bool ok2 = parse_tool_call(
            "<tool_call>\n<function=write_file>\n<parameter=path>a.txt</parameter>\n"
            "</function>\n</tool_call>",
            tc2);
        check(ok2 && tc2.name == "write_file", "tool: canonical <function=name>", "write_file", tc2.name);
        check(tc2.arguments.find("\"path\"") != std::string::npos, "tool: canonical args parsed",
              "{\"path\":\"a.txt\"}", tc2.arguments);
    }

    // A missing/blank function name is not a tool call. Before this check the
    // XML parser returned the quoted name verbatim, so <function name=" ">
    // reached the client as an empty-name call and ate the rest of the answer.
    {
        ToolCallOut tc;
        const bool bare = parse_tool_call("<function", tc);
        check(!bare, "tool: bare <function rejected");
        const bool blank = parse_tool_call(
            "<function name=\" \"><param name=\"path\">a.txt</param></function>", tc);
        check(!blank, "tool: blank function name rejected");
        const bool empty = parse_tool_call(
            "<function name=\"\"><param name=\"path\">a.txt</param></function>", tc);
        check(!empty, "tool: empty function name rejected");
        const bool valid = parse_tool_call(
            "<function name=\"write_file\"><param name=\"path\">a.txt</param></function>", tc);
        check(valid && tc.name == "write_file", "tool: valid call still parses", "write_file", tc.name);
    }

    // Assistant history uses the same <function name=..><param> form.
    {
        std::vector<ChatMsg> msgs;
        parse_chat_messages(parse(R"({"messages":[{"role":"assistant","content":"","tool_calls":[
          {"id":"c1","type":"function","function":{"name":"write_file","arguments":{"path":"a.txt","content":"hi"}}}]}]})"),
                            msgs, false, false, false, true);
        const std::string want =
            "<function name=\"write_file\"><param name=\"path\">a.txt</param>"
            "<param name=\"content\">hi</param></function>";
        check(msgs.size() == 1 && msgs[0].tool_calls == want, "minicpm5: history render", want,
              msgs.empty() ? std::string() : msgs[0].tool_calls);
    }
}

// Replicates gen.cpp's tools-mode handling for the JSON detector: chunks are
// fed one by one, text before/instead of a call is emitted exactly once, and a
// complete {"name":..,"arguments":..} object becomes a call.
namespace {
struct StreamPump {
    std::string buf;
    std::vector<std::string> text;
    std::vector<ToolCallOut> calls;
    void feed(const std::string& chunk, bool final) {
        buf += chunk;
        for (;;) {
            const JsonToolScan js = scan_json_tool_call(buf, final);
            if (js.start == std::string::npos) {
                if (final && !buf.empty()) { text.push_back(buf); buf.clear(); }
                return;
            }
            if (js.start > 0) {
                text.push_back(buf.substr(0, js.start));
                buf.erase(0, js.start);
                continue;
            }
            if (js.pending) return;
            if (js.is_call) calls.push_back(js.call);
            else text.push_back(buf.substr(0, js.end));
            buf.erase(0, js.end);
        }
    }
    std::string all_text() const {
        std::string o;
        for (const auto& t : text) o += t;
        return o;
    }
    int count_text(const std::string& needle) const {
        int n = 0;
        const std::string all = all_text();
        for (size_t p = all.find(needle); p != std::string::npos; p = all.find(needle, p + 1)) n++;
        return n;
    }
};
} // namespace

// JSON streaming detector: bare call, fenced ```json, many tiny chunks, nested
// braces/escaped quotes, and text that must stay text (no empty-name call).
static void run_tool_stream_tests() {
    // (a) Bare object call, one chunk.
    {
        StreamPump p;
        p.feed(R"({"name":"ws_write","arguments":{"path":"index.html","content":"<h1>Hello</h1>"}})", false);
        p.feed("", true);
        check(p.calls.size() == 1 && p.calls[0].name == "ws_write",
              "json stream: bare call", "ws_write", p.calls.empty() ? std::string() : p.calls[0].name);
        check(p.calls.size() == 1 &&
                  p.calls[0].arguments == R"({"path":"index.html","content":"<h1>Hello</h1>"})",
              "json stream: bare args", R"({"path":"index.html","content":"<h1>Hello</h1>"})",
              p.calls.empty() ? std::string() : p.calls[0].arguments);
        check(p.all_text().empty(), "json stream: no text leaked", "", p.all_text());
    }

    // (b) ```json fenced call; fences are consumed, not leaked.
    {
        StreamPump p;
        p.feed("```json\n{\"name\":\"ws_write\",\"arguments\":{\"path\":\"a.html\",\"content\":\"hi\"}}\n```",
               false);
        p.feed("", true);
        check(p.calls.size() == 1 && p.calls[0].name == "ws_write",
              "json stream: fenced call", "ws_write", p.calls.empty() ? std::string() : p.calls[0].name);
        check(p.all_text().empty(), "json stream: fences not leaked", "", p.all_text());
    }

    // (c) One byte per chunk: the detector holds the partial object.
    {
        StreamPump p;
        const std::string call =
            R"({"name":"ws_write","arguments":{"path":"index.html","content":"<p>hi</p>"}})";
        for (size_t i = 0; i + 1 < call.size(); i++) {
            p.feed(std::string(1, call[i]), false);
            check(p.calls.empty() && p.all_text().empty(), "json stream: held mid-chunk");
        }
        p.feed(std::string(1, call.back()), false);
        p.feed("", true);
        check(p.calls.size() == 1 && p.calls[0].name == "ws_write",
              "json stream: split call", "ws_write", p.calls.empty() ? std::string() : p.calls[0].name);
        check(p.all_text().empty(), "json stream: split no leak", "", p.all_text());
    }

    // (d) Nested braces + escaped quotes inside a string value.
    {
        StreamPump p;
        const std::string call =
            R"({"name":"ws_write","arguments":{"path":"a.js","content":"function f(){ return {\"a\":1}; } // \"x\""}})";
        const size_t half = call.size() / 2;
        p.feed(call.substr(0, half), false);
        check(p.calls.empty() && p.all_text().empty(), "json stream: nested held");
        p.feed(call.substr(half), false);
        p.feed("", true);
        check(p.calls.size() == 1 && p.calls[0].name == "ws_write", "json stream: nested call",
              "ws_write", p.calls.empty() ? std::string() : p.calls[0].name);
        JV args;
        const bool parsed = p.calls.size() == 1 && json_parse_full(p.calls[0].arguments, args);
        const std::string content = parsed && args.get("content") ? args.get("content")->s() : "";
        check(content == "function f(){ return {\"a\":1}; } // \"x\"",
              "json stream: escaped quotes + nested braces", "function f(){ return {\"a\":1}; } // \"x\"",
              content);
        check(p.all_text().empty(), "json stream: nested no leak", "", p.all_text());
    }

    // (e) Name-only / empty-name / no-arguments objects stay text.
    {
        const char* kBad[] = {R"({"name":"ws_write"})", R"({"name":"","arguments":{}})",
                              R"({"arguments":{"path":"x"}})", R"({"name":"ws_write","arguments":)"};
        for (const char* bad : kBad) {
            StreamPump p;
            p.feed(bad, false);
            p.feed("", true);
            check(p.calls.empty(), std::string("json stream: not a call -> text: ") + bad, "0 calls",
                  std::to_string((int)p.calls.size()));
            check(p.all_text() == bad, std::string("json stream: text preserved once: ") + bad, bad,
                  p.all_text());
        }
    }

    // (f) Prose with an empty object and a name-only object must not become a call.
    {
        StreamPump p;
        const std::string prose = "Here is an empty object {} and {\"name\":\"Bob\",\"age\":30} in prose.";
        p.feed(prose.substr(0, 17), false);
        p.feed(prose.substr(17), false);
        p.feed("", true);
        check(p.calls.empty(), "json stream: prose not a call", "0 calls",
              std::to_string((int)p.calls.size()));
        check(p.all_text() == prose, "json stream: prose preserved", prose, p.all_text());
    }

    // (g) Parsed text before a valid call is emitted once; the call still runs.
    {
        StreamPump p;
        p.feed("Sure, writing it now. {\"name\":\"x\"} ", false);
        p.feed(R"({"name":"ws_write","arguments":{"path":"b.html","content":"y"}})", false);
        p.feed("", true);
        check(p.calls.size() == 1 && p.calls[0].name == "ws_write", "json stream: call after text",
              "ws_write", p.calls.empty() ? std::string() : p.calls[0].name);
        check(p.count_text(R"({"name":"x"})") == 1, "json stream: bad object once",
              "1", std::to_string(p.count_text(R"({"name":"x"})")));
        check(p.count_text("Sure, writing it now.") == 1, "json stream: leading prose once", "1",
              std::to_string(p.count_text("Sure, writing it now.")));
    }
}

// PORT-3: the structured load-error contract the server returns after an
// out-of-memory model load (shape + failed-load retry semantics live in App).
static void run_load_error_tests() {
    LoadError e;
    e.code = "out_of_device_memory";
    e.message = "alloc(wqx): out_of_device_memory (needs 6144 MB, budget 4096 MB)";
    e.needed_bytes = 6442450944ull;
    e.budget_bytes = 4294967296ull;
    e.stage = "alloc";

    const std::string js = load_error_json(e);
    JV v;
    const bool parsed = json_parse_full(js, v);
    check(parsed, "load error: valid json", "{}", js);
    check(parsed && v.get("error") && v.get("stage") && v.get("needed_bytes") &&
              v.get("budget_bytes") && v.get("code"),
          "load error: all diagnosis keys present", "error/stage/needed_bytes/budget_bytes/code",
          js);
    check(parsed && v.get("stage")->s() == "alloc", "load error: stage", "alloc",
          parsed ? v.get("stage")->s() : std::string());
    check(parsed && v.get("needed_bytes")->n(0) == 6442450944.0,
          "load error: needed_bytes", "6442450944",
          parsed ? std::to_string((long long)v.get("needed_bytes")->n(0)) : std::string());
    check(parsed && v.get("budget_bytes")->n(0) == 4294967296.0,
          "load error: budget_bytes", "4294967296",
          parsed ? std::to_string((long long)v.get("budget_bytes")->n(0)) : std::string());

    // The legacy string must remain usable as the "error" text, so an existing
    // UI that only reads `error` still shows the reason.
    check(parsed && v.get("error")->s() == e.message, "load error: message in error field",
          e.message, parsed ? v.get("error")->s() : std::string());

    // Escaping survives a quote/newline in the message.
    LoadError q;
    q.message = "a\"b\nc";
    q.code = "load_failed";
    q.stage = "init";
    JV qv;
    check(json_parse_full(load_error_json(q), qv) && qv.get("error") &&
              qv.get("error")->s() == q.message,
          "load error: escapes quotes/newlines", q.message,
          json_parse_full(load_error_json(q), qv) && qv.get("error") ? qv.get("error")->s()
                                                                     : std::string());

    // LoadFailure carries the struct through the catch path used by App::load.
    bool carried = false;
    try {
        throw LoadFailure(e);
    } catch (const LoadFailure& lf) {
        carried = lf.error().code == "out_of_device_memory" &&
                  lf.error().needed_bytes == e.needed_bytes &&
                  lf.error().budget_bytes == e.budget_bytes;
    }
    check(carried, "load error: LoadFailure carries code/bytes");
}

// PORT-4: the two JSON shapes /api/load returns with auto_fit: the applied plan
// and a refusal (same diagnosis keys as the PORT-3 load error).
static void run_autofit_tests() {
    FitPlan p;
    p.placement = Placement::Stream;
    p.ctx = 8192;
    p.layers = 0;
    p.weights_ram_pct = 0;
    p.changes = {"weights streamed from disk, 9.0 GB stays on the SSD"};
    p.warnings = {"disk streaming: much slower decode than a RAM load"};
    const std::string js = autofit_applied_json(p, 0);
    JV v;
    const bool parsed = json_parse_full(js, v);
    check(parsed, "autofit: applied JSON valid", "{}", js);
    check(parsed && v.get("ctx") && v.get("ctx")->n(0) == 8192,
          "autofit: applied ctx", "8192", js);
    check(parsed && v.get("layers") && v.get("layers")->n(-1) == 0,
          "autofit: applied layers", "0", js);
    check(parsed && v.get("placement") && v.get("placement")->s() == "stream",
          "autofit: applied placement", "stream", js);
    check(parsed && v.get("weights_ram") && v.get("weights_ram")->n(-1) == 0,
          "autofit: applied weights_ram", "0", js);
    check(parsed && v.get("changes") && v.get("changes")->arr.size() == 1 &&
              v.get("changes")->arr[0].s() == p.changes[0],
          "autofit: applied changes", p.changes[0], js);
    check(parsed && v.get("warnings") && v.get("warnings")->arr.size() == 1 &&
              v.get("warnings")->arr[0].s() == p.warnings[0],
          "autofit: applied warnings", p.warnings[0], js);

    FitInput in;
    in.weights_bytes = 9ull * 1000 * 1000 * 1000;
    in.kv_bytes_per_token = 81920;
    in.act_bytes = 300ull << 20;
    in.scratch_bytes = 100ull << 20;
    in.ctx_requested = 16384;
    in.device_budget = 4ull << 30;
    FitPlan r;
    r.placement = Placement::Refuse;
    r.reason = "model 9.0 GB + KV/act do not fit 4.0 GB of device memory";
    const std::string rj = autofit_refuse_json(r, in);
    JV rv;
    const bool rp = json_parse_full(rj, rv);
    check(rp, "autofit refuse: valid JSON", "{}", rj);
    check(rp && rv.get("ok") && rv.get("ok")->b == false && rv.get("state") &&
              rv.get("state")->s() == "error",
          "autofit refuse: ok=false state=error", "false/error", rj);
    check(rp && rv.get("error") && rv.get("error")->s() == r.reason,
          "autofit refuse: reason in error field", r.reason, rj);
    check(rp && rv.get("code") && rv.get("code")->s() == "autofit_refuse" &&
              rv.get("stage") && rv.get("stage")->s() == "plan",
          "autofit refuse: code/stage", "autofit_refuse/plan", rj);
    check(rp && rv.get("budget_bytes") &&
              rv.get("budget_bytes")->n(0) == (double)in.device_budget,
          "autofit refuse: budget_bytes", "4294967296", rj);
    check(rp && rv.get("needed_bytes") &&
              rv.get("needed_bytes")->n(0) > rv.get("budget_bytes")->n(0),
          "autofit refuse: needed_bytes > budget", "", rj);
}

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--unit-only") {
        run_tool_unit_tests();
        run_tool_stream_tests();
        run_load_error_tests();
        run_autofit_tests();
        run_sampling_defaults_tests(g_pass, g_fail);
        run_prefix_reuse_tests(g_pass, g_fail);
        run_ctx_budget_tests(g_pass, g_fail);
        run_sched_tests(g_pass, g_fail);
        run_reason_budget_tests(g_pass, g_fail);
        printf("\n%s: %d passed, %d failed\n",
               g_fail ? "SERVER CHAT TEST FAIL" : "SERVER CHAT TEST PASS", g_pass, g_fail);
        return g_fail ? 1 : 0;
    }
    std::string model = argc > 1 ? argv[1] : "C:\\RSI\\llm\\Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf";
    std::string fixture = argc > 2 ? argv[2] : "tests\\reference\\inkling\\chat-cases.json";

    GGUF g;
    g.open(model, true);
    Tokenizer tok;
    tok.load(g);
    if (!tok.inkling) {
        printf("FAIL: model is not Inkling\n");
        return 1;
    }

    FILE* f = fopen(fixture.c_str(), "rb");
    if (!f) {
        printf("FAIL: cannot open %s\n", fixture.c_str());
        return 1;
    }
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::string body((size_t)n, '\0');
    body.resize(fread(body.data(), 1, (size_t)n, f));
    fclose(f);
    JV doc;
    if (!json_parse_full(body, doc) || !doc.get("cases")) {
        printf("FAIL: invalid fixture\n");
        return 1;
    }

    // ---- request JSON -> ChatMsg/ChatTool -> prompt == fixture render -------
    for (const JV& c : doc.get("cases")->arr) {
        std::vector<ChatMsg> msgs;
        std::vector<ChatTool> tools;
        if (const JV* m = c.get("messages")) parse_chat_messages(*m, msgs, false, false, true);
        if (const JV* t = c.get("tools")) build_tools(*t, tools);
        const std::string want = c.get("render") ? c.get("render")->s() : "";
        const std::string got = tok.chat_prompt(msgs, true, true, "", tools, "");
        const std::string id = c.get("id") ? c.get("id")->s() : "?";
        check(got == want, id + " request->ChatMsg->prompt", want, got);
    }

    // ---- Inkling parser fields --------------------------------------------
    {
        const std::string req = R"({
          "messages": [
            {"role": "system", "content": "sys"},
            {"role": "developer", "content": "dev"},
            {"role": "user", "content": [
              {"type": "text", "text": "hi"},
              {"type": "image_url", "image_url": {"url": "x"}}
            ]},
            {"role": "assistant", "reasoning_content": "because", "name": "helper",
             "tool_calls": [{"id": "call_7", "type": "function",
               "function": {"name": "get_weather", "arguments": "{\"city\":\"BA\",\"n\":3}"}}]},
            {"role": "tool", "tool_call_id": "call_7", "name": "get_weather", "content": "ok"}
          ]
        })";
        std::vector<ChatMsg> msgs;
        parse_chat_messages(parse(req), msgs, false, false, true);
        check(msgs.size() == 5, "inkling: message count");
        check(msgs.size() > 1 && msgs[1].role == "system", "inkling: developer -> system");
        check(msgs.size() > 2 && msgs[2].parts.size() == 2 && msgs[2].parts[0].type == "text" &&
                  msgs[2].parts[0].text == "hi" && msgs[2].parts[1].type == "image_url" &&
                  msgs[2].parts[1].text.empty(),
              "inkling: content parts (text + image)");
        check(msgs.size() > 3 && msgs[3].reasoning_content == "because" && msgs[3].name == "helper",
              "inkling: reasoning_content + name");
        bool order = msgs.size() > 3 && msgs[3].calls.size() == 1;
        if (order) {
            const ChatToolCall& c = msgs[3].calls[0];
            order = c.id == "call_7" && c.name == "get_weather" && c.args.size() == 2 &&
                    c.args[0].key == "city" && c.args[0].value_json == "\"BA\"" &&
                    c.args[1].key == "n" && c.args[1].value_json == "3";
        }
        check(order, "inkling: tool_call id/name/arguments (order preserved)");
        check(msgs.size() > 4 && msgs[4].tool_call_id == "call_7" && msgs[4].name == "get_weather",
              "inkling: tool_call_id + tool name");
    }
    {
        // Object-form arguments (some clients send them parsed already).
        std::vector<ChatMsg> msgs;
        parse_chat_messages(parse(R"({"messages":[{"role":"assistant","content":"",
          "tool_calls":[{"id":"a","function":{"name":"f","arguments":{"z":1,"a":"x"}}}]}]})"),
                            msgs, false, false, true);
        const bool ok = msgs.size() == 1 && msgs[0].calls.size() == 1 &&
                        msgs[0].calls[0].args.size() == 2 && msgs[0].calls[0].args[0].key == "z" &&
                        msgs[0].calls[0].args[1].key == "a";
        check(ok, "inkling: object arguments accepted");
    }

    // ---- Qwen/LFM regression: flatten text parts, keep roles ----------------
    {
        std::vector<ChatMsg> msgs;
        parse_chat_messages(parse(
                                R"({"messages":[{"role":"developer","content":"d"},
            {"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}]})"),
                            msgs, true, true, false);
        check(msgs.size() == 2 && msgs[0].role == "developer" && msgs[0].content == "d",
              "qwen/lfm: role + string content unchanged");
        check(msgs.size() == 2 && msgs[1].content == "ab", "qwen/lfm: text parts flattened");

        std::vector<ChatMsg> msgs2;
        parse_chat_messages(parse(R"({"messages":[{"role":"assistant","content":"","tool_calls":[
          {"id":"c1","type":"function","function":{"name":"f","arguments":{"a":1}}}]}]})"),
                            msgs2, false, true, false);
        check(msgs2.size() == 1 && msgs2[0].tool_calls.find("<tool_call>") != std::string::npos,
              "qwen: assistant tool_calls pre-rendered");
    }

    // ---- OpenAI SSE chunk wire shape --------------------------------------
    {
        const std::string want =
            "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"model\":\"m\","
            "\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]}\n\n";
        check(oai_chunk("chatcmpl-1", "m", R"({"content":"hi"})", nullptr) == want, "sse: content chunk",
              want, oai_chunk("chatcmpl-1", "m", R"({"content":"hi"})", nullptr));
        const std::string rwant =
            "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"model\":\"m\","
            "\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"why\"},\"finish_reason\":null}]}\n\n";
        check(oai_chunk("chatcmpl-1", "m", R"({"reasoning_content":"why"})", nullptr) == rwant,
              "sse: reasoning chunk",
              rwant, oai_chunk("chatcmpl-1", "m", R"({"reasoning_content":"why"})", nullptr));
        const std::string fwant =
            "data: {\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"model\":\"m\","
            "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"aultrai\":{\"n\":1}}\n\n";
        check(oai_chunk("x", "m", "{}", "stop", "{\"n\":1}") == fwant, "sse: finish chunk + metrics",
              fwant, oai_chunk("x", "m", "{}", "stop", "{\"n\":1}"));
    }

    // ---- tool rendering/parsing (shared with --unit-only) -----------------
    run_tool_unit_tests();
    run_tool_stream_tests();
    run_load_error_tests();
    run_autofit_tests();
    run_sampling_defaults_tests(g_pass, g_fail);
    run_prefix_reuse_tests(g_pass, g_fail);
    run_ctx_budget_tests(g_pass, g_fail);
    run_reason_budget_tests(g_pass, g_fail);

    printf("\n%s: %d passed, %d failed\n", g_fail ? "SERVER CHAT TEST FAIL" : "SERVER CHAT TEST PASS",
           g_pass, g_fail);
    return g_fail ? 1 : 0;
}
