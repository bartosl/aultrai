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

int main(int argc, char** argv) {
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

    // ---- tool call parsing ------------------------------------------------
    {
        // qwen35moe omits the '>' after the function name and goes straight to
        // the first parameter; the name must not absorb "<parameter=path".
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

    printf("\n%s: %d passed, %d failed\n", g_fail ? "SERVER CHAT TEST FAIL" : "SERVER CHAT TEST PASS",
           g_pass, g_fail);
    return g_fail ? 1 : 0;
}
