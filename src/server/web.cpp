// Generated module split from server.cpp (2026-10-31 refactor); edit as a normal module.
#include "server/web.h"
#include "platform.h"
#include "common.h"
#include <algorithm>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace aul {
// Kept under its historical name for server.cpp; outbound HTTP now goes through
// the platform layer (WinHTTP on Windows, libcurl elsewhere). No Win32 types or
// widen_utf8() live here any more.
std::string win_http_get(const std::string& raw_url, size_t max_bytes) {
    return plat::http_get(raw_url, max_bytes);
}

// Tiny TTL cache for the tool endpoints (fetch/search).
std::mutex g_cache_mu;
std::unordered_map<std::string, std::pair<double, std::string>> g_cache;
bool cache_get(const std::string& k, std::string& v) {
    std::lock_guard<std::mutex> lk(g_cache_mu);
    auto it = g_cache.find(k);
    if (it == g_cache.end()) return false;
    if (now_ms() - it->second.first > 10.0 * 60.0 * 1000.0) { g_cache.erase(it); return false; }
    v = it->second.second;
    return true;
}
void cache_put(const std::string& k, const std::string& v) {
    std::lock_guard<std::mutex> lk(g_cache_mu);
    if (g_cache.size() > 128) g_cache.clear();
    g_cache[k] = {now_ms(), v};
}

std::string html_to_text(const std::string& html, size_t max_out) {    std::string o;
    o.reserve(std::min(html.size(), max_out));
    bool in_tag = false, in_space = false;
    for (size_t i = 0; i < html.size() && o.size() < max_out; i++) {
        char c = html[i];
        if (c == '<') { in_tag = true; continue; }
        if (c == '>') { in_tag = false; in_space = true; continue; }
        if (in_tag) continue;
        if (c == '\n' || c == '\r' || c == '\t' || c == ' ') {
            if (!in_space) o += ' ';
            in_space = true;
            continue;
        }
        in_space = false;
        o += c;
    }
    // a few common entities
    auto rep = [&](const char* a, const char* b) {
        size_t p = 0;
        while ((p = o.find(a, p)) != std::string::npos) { o.replace(p, strlen(a), b); p += strlen(b); }
    };
    rep("&amp;", "&"); rep("&lt;", "<"); rep("&gt;", ">");
    rep("&quot;", "\""); rep("&#39;", "'"); rep("&nbsp;", " ");
    return o;
}

} // namespace aul
