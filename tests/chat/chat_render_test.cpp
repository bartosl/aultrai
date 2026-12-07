// Chat-template render unit test for the Inkling (`inkling2_loop`) model.
// Compares Tokenizer::chat_prompt() byte-for-byte with the external reference
// fixtures in tests/reference/inkling/chat-cases.json (C1-C6), then runs extra
// edge cases (effort names/bounds, tool ids, parts, unknown role/part).
//
// Build: tests\chat\build_chat.bat
// Run:   build\chat\chat_render_test.exe [model.gguf] [chat-cases.json]
#include "gguf.h"
#include "server/json.h"
#include "server/tools.h"
#include "tokenizer.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace aul;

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

// Recursively sorted, compact JSON (the fixture's tojson(sort_keys=true)).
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

static std::string canon_str(const JV& v) { std::string o; canon(v, o); return o; }

static void add_part(ChatMsg& m, const std::string& type, const std::string& text) {
    ChatPart p;
    p.type = type;
    p.text = text;
    m.parts.push_back(std::move(p));
}

static void build_msgs(const JV& arr, std::vector<ChatMsg>& out) {
    for (const JV& jm : arr.arr) {
        ChatMsg m;
        m.role = jm.get("role") ? jm.get("role")->s() : "";
        if (const JV* c = jm.get("content")) {
            if (c->type == JV::STR) m.content = c->str;
            else if (c->type == JV::ARR) {
                for (const JV& part : c->arr) {
                    if (part.type == JV::STR) {
                        add_part(m, "text", part.str);
                    } else {
                        const JV* t = part.get("type");
                        const JV* x = part.get("text");
                        add_part(m, t ? t->s() : "", x ? x->s() : "");
                    }
                }
            }
        }
        if (const JV* r = jm.get("reasoning_content")) m.reasoning_content = r->s();
        if (const JV* n = jm.get("name")) m.name = n->s();
        if (const JV* id = jm.get("tool_call_id")) m.tool_call_id = id->s();
        if (const JV* tcs = jm.get("tool_calls")) {
            for (const JV& tc : tcs->arr) {
                ChatToolCall call;
                if (const JV* id = tc.get("id")) call.id = id->s();
                const JV* fn = tc.get("function");
                if (!fn) fn = &tc;
                if (const JV* n = fn->get("name")) call.name = n->s();
                if (const JV* args = fn->get("arguments"); args && args->type == JV::OBJ) {
                    for (const auto& kv : args->obj) call.args.push_back({kv.first, jv_json(kv.second)});
                }
                m.calls.push_back(std::move(call));
            }
        }
        out.push_back(std::move(m));
    }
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

static std::string render(const Tokenizer& tok, const std::vector<ChatMsg>& msgs,
                          const std::vector<ChatTool>& tools = {},
                          const std::string& effort = "") {
    return tok.chat_prompt(msgs, true, true, "", tools, effort); // gen flag must not append
}

static bool throws(const Tokenizer& tok, const std::vector<ChatMsg>& msgs,
                   const std::string& effort = "") {
    try {
        render(tok, msgs, {}, effort);
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

static void parse_check(const std::string& name, const std::string& body, bool want_ok,
                        const std::string& want_name = "", const std::string& want_args = "") {
    ToolCallOut out;
    const bool ok = parse_inkling_tool_call(body, out);
    const bool good = ok == want_ok && (!ok || (out.name == want_name && out.arguments == want_args));
    check(good, name, want_ok ? (want_name + " " + want_args) : "false",
          ok ? (out.name + " " + out.arguments) : "false");
}

int main(int argc, char** argv) {
    std::string model = argc > 1 ? argv[1] : "C:\\RSI\\llm\\Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf";
    std::string fixture = argc > 2 ? argv[2] : "tests\\reference\\inkling\\chat-cases.json";

    GGUF g;
    g.open(model, true);
    Tokenizer tok;
    tok.load(g);
    if (!tok.inkling) {
        printf("FAIL: model is not Inkling (arch/pre mismatch)\n");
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
    const size_t got = fread(body.data(), 1, (size_t)n, f);
    fclose(f);
    body.resize(got);

    JV doc;
    if (!json_parse_full(body, doc)) {
        printf("FAIL: invalid fixture JSON\n");
        return 1;
    }
    const JV* cases = doc.get("cases");
    if (!cases) {
        printf("FAIL: fixture has no cases\n");
        return 1;
    }

    // C1-C6: exact characters (ids follow because the prompt is identical).
    for (const JV& c : cases->arr) {
        std::vector<ChatMsg> msgs;
        std::vector<ChatTool> tools;
        if (const JV* m = c.get("messages")) build_msgs(*m, msgs);
        if (const JV* t = c.get("tools")) build_tools(*t, tools);
        const std::string want = c.get("render") ? c.get("render")->s() : "";
        const std::string got = render(tok, msgs, tools);
        const std::string id = c.get("id") ? c.get("id")->s() : "?";
        check(got == want, id + " render", want, got);
    }

    // ---- edge cases -------------------------------------------------------
    {
        ChatMsg m;
        m.role = "user";
        m.content = "Hello";
        std::vector<ChatMsg> msgs{m};
        check(render(tok, msgs, {}, "high") == render(tok, msgs), "effort name high == 0.9");
        check(render(tok, msgs, {}, "none").find("Thinking effort level: 0<") != std::string::npos,
              "effort none -> 0");
        check(render(tok, msgs, {}, "0.99").find("Thinking effort level: 0.99<") != std::string::npos,
              "effort 0.99");
        check(throws(tok, msgs, "bogus"), "unknown effort throws");
        check(throws(tok, msgs, "1.0"), "effort out of range throws");
    }
    {
        ChatMsg s1, s2;
        s1.role = "system";
        s1.content = "a";
        s2.role = "system";
        s2.content = "b";
        std::vector<ChatMsg> msgs{s1, s2};
        const std::string got = render(tok, msgs);
        check(got == "<|message_system|><|content_text|>a<|end_message|>"
                     "<|message_system|><|content_text|>b<|end_message|>"
                     "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>",
              "all-system chat appends effort at the end", "", "");
    }
    {
        ChatMsg bad;
        bad.role = "developer";
        std::vector<ChatMsg> msgs{bad};
        check(throws(tok, msgs), "unknown role throws");
    }
    {
        ChatMsg u, a, t;
        u.role = "user";
        u.content = "q";
        a.role = "assistant";
        ChatToolCall c;
        c.id = "call_9";
        c.name = "lookup";
        c.args.push_back({"z", "1"});
        c.args.push_back({"a", "\"x\""});
        a.calls.push_back(c);
        t.role = "tool";
        t.tool_call_id = "call_9";
        t.content = "ok";
        std::vector<ChatMsg> msgs{u, a, t};
        const std::string got = render(tok, msgs);
        check(got.find("<|message_tool|>lookup<|content_text|>ok<|end_message|>") != std::string::npos,
              "tool_call_id resolves the tool name");
        check(got.find("\"args\":{\"a\":\"x\",\"z\":1}") != std::string::npos,
              "tool arguments sorted case-sensitively");
    }
    {
        ChatMsg a;
        a.role = "assistant";
        a.name = "helper";
        a.content = "hi";
        std::vector<ChatMsg> msgs{a};
        check(render(tok, msgs).find("<|message_model|>helper<|content_text|>hi") != std::string::npos,
              "assistant name in header");
    }
    {
        ChatMsg m;
        m.role = "user";
        add_part(m, "text", "one");
        add_part(m, "input_text", "two");
        std::vector<ChatMsg> msgs{m};
        const std::string got = render(tok, msgs);
        check(got.find("<|message_user|><|content_text|>one<|end_message|>"
                       "<|message_user|><|content_text|>two<|end_message|>") != std::string::npos,
              "text content parts");
    }
    {
        ChatMsg m;
        m.role = "user";
        add_part(m, "image_url", "");
        std::vector<ChatMsg> msgs{m};
        check(render(tok, msgs).find("<|content_image|><|unused_200054|><|end_message|>") != std::string::npos,
              "image part for user");
        m.role = "assistant";
        check(throws(tok, {m}), "image part for assistant throws");
        m.role = "user";
        m.parts.clear();
        add_part(m, "input_audio", "");
        check(throws(tok, {m}), "audio part throws");
        m.parts.clear();
        add_part(m, "video", "");
        check(throws(tok, {m}), "unknown part throws");
    }
    {
        ChatMsg m;
        m.role = "user";
        m.content.clear();
        std::vector<ChatMsg> msgs{m};
        check(render(tok, msgs) == "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
                                   "<|message_user|><|content_text|><|end_message|>",
              "empty user content still renders a text block", "", "");
    }

    // ---- Inkling tool parser (INK-041) ------------------------------------
    parse_check("tool json", R"({"name":"get_weather","args":{"city":"Bratislava"}})", true,
                "get_weather", R"({"city":"Bratislava"})");
    parse_check("tool json with visible name prefix",
                R"(get_weather{"name":"get_weather","args":{"city":"Bratislava"}})", true,
                "get_weather", R"({"city":"Bratislava"})");
    parse_check("tool no args", R"({"name":"ping","args":{}})", true, "ping", "{}");
    parse_check("tool numeric and string args", R"({"name":"f","args":{"n":3,"s":"a\"b"}})", true,
                "f", R"({"n":3,"s":"a\"b"})");
    parse_check("tool malformed json", R"({"name":"f","args":)", false);
    parse_check("tool missing name", R"({"args":{}})", false);
    parse_check("tool args must be object", R"({"name":"f","args":[1]})", false);
    parse_check("tool prefix mismatch", R"(other{"name":"f","args":{}})", false);
    parse_check("tool prose prefix", R"(I will call f{"name":"f","args":{}})", false);

    {
        ChatMsg u;
        u.role = "user";
        u.content = "What is the weather in Bratislava?";
        std::vector<ChatMsg> msgs{u};
        check(render(tok, msgs, {}).find("tool_declare") == std::string::npos,
              "empty tools render no tool_declare");
    }
    {
        ChatMsg u, a, t;
        u.role = "user";
        u.content = "q";
        a.role = "assistant";
        ChatToolCall c;
        c.name = "get_weather";
        c.args.push_back({"city", "\"Bratislava\""});
        a.calls.push_back(c);
        t.role = "tool";
        t.name = "get_weather";
        t.content = "{\"temperature_c\": 12}";
        std::vector<ChatMsg> msgs{u, a, t};
        const std::string got = render(tok, msgs);
        const size_t call = got.find("<|content_invoke_tool_json|>");
        const size_t end = got.find("<|content_model_end_sampling|>");
        const size_t tool = got.find("<|message_tool|>get_weather");
        check(call != std::string::npos && end != std::string::npos && tool != std::string::npos &&
                  call < end && end < tool,
              "tool result renders after the assistant call");
    }

    printf("\n%s: %d passed, %d failed\n", g_fail ? "CHAT TEST FAIL" : "CHAT TEST PASS", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
