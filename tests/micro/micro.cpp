// tests/micro/micro.cpp - component microbench (T-micro tier, docs/ENGINEERING.md sec.5).
// One row per measurable method of the CPU components: throughput (ops/s, MB/s),
// latency (ns/op), work per op ("trips" = nodes visited / bytes touched) and
// capacity (RSS). GPU-free by design: json/tools/utf8/quant/trace are the
// reference-comparison hot spots OUTSIDE the GPU. Run via tests/run_micro.ps1
// which diffs against tests/micro/baseline.json.
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "model/internal.h"
#include "server/json.h"
#include "server/tools.h"
#include "server/v1_trace.h"

using namespace aul;

static double now_ns() {
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart * 1e9 / (double)f.QuadPart;
}
static size_t rss_kb() {
    PROCESS_MEMORY_COUNTERS pmc{};
    GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc));
    return pmc.WorkingSetSize / 1024;
}
static void row(const char* name, double total_ns, double ops, double bytes, double trips) {
    double ns = total_ns / ops;
    double ops_s = ops / (total_ns * 1e-9);
    double mbps = bytes / ns / 1e6;   // bytes-per-op / ns-per-op => GB/s scale in MB
    printf("{\"m\":\"%s\",\"ns\":%.2f,\"ops\":%.1f,\"mbps\":%.3f,\"trips_per_op\":%.2f,"
           "\"trips_s\":%.1f,\"rss_kb\":%zu}\n",
           name, ns, ops_s, mbps, trips, trips * ops_s, rss_kb());
}

// ---------- fixtures ----------
static std::string openai_payload() {
    std::string m;
    m += "{\"model\":\"m\",\"messages\":[{\"role\":\"system\",\"content\":\"You are an agent. Follow the rules and call tools.\"}";
    for (int i = 0; i < 6; i++) {
        char b[512];
        snprintf(b, sizeof(b),
                 ",{\"role\":\"user\",\"content\":\"step %d: read the file and report the first line back please\"}"
                 ",{\"role\":\"assistant\",\"content\":\"Reading it now.\",\"tool_calls\":[{\"id\":\"c%d\","
                 "\"type\":\"function\",\"function\":{\"name\":\"Read\",\"arguments\":\"{\\\"file_path\\\":\\\"C:\\\\\\\\dir\\\\\\\\file.txt\\\"}\"}}]}"
                 ",{\"role\":\"tool\",\"tool_call_id\":\"c%d\",\"content\":\"line one\\nline two\\nline three\"}",
                 i, i, i);
        m += b;
    }
    m += ",{\"role\":\"user\",\"content\":\"continue\"}],\"tools\":[";
    for (int t = 0; t < 4; t++) {
        char b[1024];
        snprintf(b, sizeof(b),
                 "%s{\"type\":\"function\",\"function\":{\"name\":\"Tool%d\","
                 "\"description\":\"does the thing number %d with a fairly long description to stress the parser\","
                 "\"parameters\":{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"string\"},"
                 "\"b\":{\"type\":\"number\"},\"c\":{\"type\":\"boolean\"}},\"required\":[\"a\"]}}}",
                 t ? "," : "", t, t);
        m += b;
    }
    m += "],\"stream\":true,\"temperature\":0,\"max_tokens\":1024}";
    return m;
}
static long long count_nodes(const JV& v) {
    long long n = 1;
    for (auto& a : v.arr) n += count_nodes(a);
    for (auto& kv : v.obj) n += 1 + count_nodes(kv.second);
    return n;
}
static std::string utf8_frame() {  // realistic SSE delta: SK diacritics + emoji
    std::string s;
    for (int i = 0; i < 40; i++) s += "Priemern\xe1 teplota v Canberre je pr\xedjemn\xe1 \xf0\x9f\x98\x80 ";
    return s;
}
static std::string xml_tool_body() {
    std::string s = "Alright.\n";
    s += "<tool_call>assistant\n<function=Read>\n<parameter=file_path>\nC:\\dir\\file.txt\n</parameter>\n</function>\n</tool_call>";
    return s;
}
static std::vector<ToolSpec> tool_specs() {
    std::vector<ToolSpec> specs;
    for (int i = 0; i < 6; i++) {
        ToolSpec ts;
        ts.name = "Tool" + std::to_string(i);
        ts.desc = "description of tool number " + std::to_string(i) + " that edits files";
        ts.params = "{\"type\":\"object\",\"properties\":{\"file_path\":{\"type\":\"string\"}},\"required\":[\"file_path\"]}";
        ts.raw = "{\"type\":\"function\",\"function\":{\"name\":\"" + ts.name +
                 "\",\"parameters\":" + ts.params + "}}";
        specs.push_back(ts);
    }
    return specs;
}

int main() {
    std::string body = openai_payload();

    // --- json.parse: every v1 request body (AI-SDK sends ~4-8 KB). One parse
    // per request; must stay sub-100us even at decode 22 t/s.
    {
        double t0 = now_ns();
        int ok = 0;
        for (int i = 0; i < 4000; i++) { JV j; ok += json_parse(body, j) ? 1 : 0; }
        row("json.parse", now_ns() - t0, 4000, (double)body.size(), 1);
        if (!ok) { printf("ERR json.parse\n"); return 1; }
        JV tree;
        json_parse(body, tree);
        long long nodes = count_nodes(tree);
        printf("{\"m\":\"json.nodes\",\"value\":%lld}\n", nodes);
        // --- json.traverse: "trips" = every node touched per walk. vector<JV>
        // keeps this linear; a future map/refactor must not regress it.
        {
            double t1 = now_ns();
            long long acc = 0;
            for (int i = 0; i < 40000; i++) acc += count_nodes(tree);
            row("json.traverse", now_ns() - t1, 40000, (double)body.size(), (double)nodes);
            if (!acc) printf("ERR\n");
        }
        // --- json.get: linear obj key scan. Object size is the capacity knob:
        // deep trees would need a map - measure so we KNOW when.
        {
            double t1 = now_ns();
            const JV* x = nullptr;
            for (int i = 0; i < 200000; i++) x = tree.get("messages");
            row("json.get_root", now_ns() - t1, 200000, 0, 1);
            if (!x) printf("ERR json.get_root\n");
        }
    }

    // --- json.jstr: response escape on every SSE frame + tool args
    {
        std::string s = utf8_frame() + "\n\"q\" \\ b \x01";
        double t0 = now_ns();
        size_t out = 0;
        for (int i = 0; i < 60000; i++) out += jstr(s).size();
        row("json.jstr", now_ns() - t0, 60000, (double)s.size(), 1);
        if (!out) printf("ERR jstr\n");
    }

    // --- utf8_safe_len: per streamed frame (holdback scan)
    {
        std::string s = utf8_frame();
        double t0 = now_ns();
        size_t a = 0;
        for (int i = 0; i < 60000; i++) a += utf8_safe_len(s);
        row("utf8.safe_len", now_ns() - t0, 60000, (double)s.size(), 1);
        if (!a) printf("ERR utf8\n");
    }

    // --- tools.*: the OpenCode loop hits render (per request) + parse (per call)
    {
        auto specs = tool_specs();
        std::string sys(2000, 'x');
        size_t sz = 0;
        double t0 = now_ns();
        for (int i = 0; i < 8000; i++) sz += system_block_with_tools(sys, specs, true).size();
        row("tools.render_xml", now_ns() - t0, 8000, (double)sz / 8000, 1);
        sz = 0;
        t0 = now_ns();
        for (int i = 0; i < 8000; i++) sz += system_block_with_tools(sys, specs, false).size();
        row("tools.render_json", now_ns() - t0, 8000, (double)sz / 8000, 1);
        sz = 0;
        t0 = now_ns();
        for (int i = 0; i < 8000; i++) sz += system_block_qwen35moe(sys, specs).size();
        row("tools.render_q35moe", now_ns() - t0, 8000, (double)sz / 8000, 1);
        ToolCallOut o;
        std::string xb = xml_tool_body();
        int p = 0;
        t0 = now_ns();
        for (int i = 0; i < 40000; i++) p += parse_tool_call(xb, o) ? 1 : 0;
        row("tools.parse_call", now_ns() - t0, 40000, (double)xb.size(), 1);
        if (!p) { printf("ERR tools.parse_call fixture not recognized\n"); return 1; }
    }

    // --- quant codecs (CPU): drive cold start (repack of 20 GB) + embed row.
    {
        const int V = 2048;
        std::vector<float> f((size_t)V, 0.123f);
        std::vector<uint8_t> qb((size_t)V * 4);
        std::vector<uint8_t> q8((size_t)V);
        std::vector<uint16_t> s8((size_t)V / 32);
        std::vector<float> out((size_t)V);
        for (size_t i = 0; i < qb.size(); i++) qb[i] = (uint8_t)(i * 37 + 11);
        double t0 = now_ns();
        for (int i = 0; i < 20000; i++) quantize_row_q8(f.data(), V, (int8_t*)q8.data(), s8.data());
        row("quant.q8_row", now_ns() - t0, 20000, (double)V * 4, V);
        t0 = now_ns();
        for (int i = 0; i < 10000; i++) dequant_blocks(8, qb.data(), V, out.data());
        row("quant.dq_q8_0", now_ns() - t0, 10000, (double)V * 4, V);
        t0 = now_ns();
        for (int i = 0; i < 10000; i++) dequant_blocks(12, qb.data(), V, out.data());
        row("quant.dq_q4_k", now_ns() - t0, 10000, (double)V * 4, V);
        t0 = now_ns();
        for (int i = 0; i < 10000; i++) dequant_blocks(14, qb.data(), V, out.data());
        row("quant.dq_q6_k", now_ns() - t0, 10000, (double)V * 4, V);
        t0 = now_ns();
        float acc = 0;
        for (int i = 0; i < 10000; i++)
            for (int j = 0; j < 2048; j++) acc += half_to_float((uint16_t)((j ^ i) & 0x7FFF));
        row("quant.half_to_float", now_ns() - t0, 10000, 2048.0 * 2, 2048);
        if (acc == 12345.678f) printf("ERR\n");
    }

    // --- v1_trace OFF path (default server config): must be ~free.
    {
        std::string s = utf8_frame();
        double t0 = now_ns();
        for (int i = 0; i < 200000; i++) { v1_trace_frame(s); v1_trace_frame(s); }
        row("trace.frame_off", now_ns() - t0, 400000, 0, 1);
        printf("{\"m\":\"trace.env_on\",\"value\":%d}\n", v1_trace_on() ? 1 : 0);
        if (v1_trace_on()) {  // ON pass (runner sets env + tags rows)
            t0 = now_ns();
            for (int i = 0; i < 20000; i++) v1_trace_frame(s);
            row("trace.frame_on", now_ns() - t0, 20000, (double)s.size(), 1);
            t0 = now_ns();
            for (int i = 0; i < 2000; i++) v1_trace_request(body, body);
            row("trace.request_on", now_ns() - t0, 2000, (double)body.size() * 2, 1);
        }
    }
    printf("{\"m\":\"rss_final_kb\",\"value\":%zu}\n", rss_kb());
    fflush(stdout);
    return 0;
}
