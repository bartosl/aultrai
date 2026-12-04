// v1_trace implementation - see v1_trace.h for purpose.
#include "v1_trace.h"
#include "json.h"
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <time.h>

namespace aul {

static std::mutex g_tr_mu;
static FILE* g_tr = nullptr;
static const char* g_tr_path = getenv("AULTRAI_V1_TRACE");   // read once at load
static const bool g_tr_enabled = g_tr_path != nullptr;

static FILE* trace_open() {
    if (!g_tr_enabled) return nullptr;
    if (!g_tr) {
        g_tr = fopen(g_tr_path, "a");  // append: one file can hold many sessions
        if (!g_tr) fprintf(stderr, "[v1_trace] cannot open %s\n", g_tr_path);
    }
    return g_tr;
}

static void write_line(const char* kind, const char* a_field, const std::string& a_val,
                       const char* b_field, const std::string& b_val) {
    FILE* f = trace_open();
    if (!f) return;
    std::lock_guard<std::mutex> lk(g_tr_mu);
    std::string s = std::string("{\"kind\":\"") + kind + "\",\"t\":" +
                    std::to_string((long long)time(nullptr));
    if (a_field) s += std::string(",\"") + a_field + "\":" + jstr(a_val);
    if (b_field) s += std::string(",\"") + b_field + "\":" + jstr(b_val);
    s += "}\n";
    fwrite(s.data(), 1, s.size(), f);
    fflush(f);
}

bool v1_trace_on() { return g_tr_enabled; }

void v1_trace_request(const std::string& body, const std::string& prompt) {
    write_line("request", "prompt", prompt, "body", body);
}

void v1_trace_frame(const std::string& data) { write_line("frame", "data", data, nullptr, ""); }

} // namespace aul
