// Generated module split from server.cpp (2026-10-31 refactor); edit as a normal module.
#include "server/web.h"
#include "common.h"
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <winhttp.h>
#include <mutex>
#include <unordered_map>

namespace aul {
std::wstring widen_utf8(const std::string& s) {
    int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    if (n <= 1) return {};
    std::wstring w((size_t)n - 1, 0);
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, w.data(), n);
    return w;
}

// Minimal GET client for the UI tools (fetch_url / web_search).
std::string win_http_get(const std::string& raw_url, size_t max_bytes) {
    std::string url = raw_url;
    if (url.rfind("http://", 0) != 0 && url.rfind("https://", 0) != 0) url = "https://" + url;
    std::wstring wurl = widen_utf8(url);
    URL_COMPONENTS uc{};
    uc.dwStructSize = sizeof(uc);
    wchar_t host[256]{}, path[4096]{}, extra[4096]{}, scheme[16]{};
    uc.lpszHostName = host; uc.dwHostNameLength = 255;
    uc.lpszUrlPath = path; uc.dwUrlPathLength = 4095;
    uc.lpszExtraInfo = extra; uc.dwExtraInfoLength = 4095;
    uc.lpszScheme = scheme; uc.dwSchemeLength = 15;
    if (!WinHttpCrackUrl(wurl.c_str(), (DWORD)wurl.size(), 0, &uc)) return {};
    std::wstring target = path;
    target += extra;
    bool https = uc.nScheme == INTERNET_SCHEME_HTTPS;
    HINTERNET ses = WinHttpOpen(L"aultrai/1.0", WINHTTP_ACCESS_TYPE_DEFAULT_PROXY, WINHTTP_NO_PROXY_NAME,
                                WINHTTP_NO_PROXY_BYPASS, 0);
    if (!ses) return {};
    HINTERNET con = WinHttpConnect(ses, host, uc.nPort, 0);
    std::string out;
    if (con) {
        DWORD flags = https ? WINHTTP_FLAG_SECURE : 0;
        HINTERNET req = WinHttpOpenRequest(con, L"GET", target.c_str(), nullptr, WINHTTP_NO_REFERER,
                                           WINHTTP_DEFAULT_ACCEPT_TYPES, flags);
        if (req) {
            const wchar_t* hdr = L"User-Agent: Mozilla/5.0 (aultrai)\r\nAccept: text/html,text/plain,*/*\r\n";
            WinHttpAddRequestHeaders(req, hdr, (DWORD)-1L, WINHTTP_ADDREQ_FLAG_ADD);
            if (WinHttpSendRequest(req, WINHTTP_NO_ADDITIONAL_HEADERS, 0, WINHTTP_NO_REQUEST_DATA, 0, 0, 0) &&
                WinHttpReceiveResponse(req, nullptr)) {
                DWORD avail = 0;
                while (WinHttpQueryDataAvailable(req, &avail) && avail > 0) {
                    std::string buf(avail, '\0');
                    DWORD read = 0;
                    if (!WinHttpReadData(req, buf.data(), avail, &read) || read == 0) break;
                    out.append(buf.data(), read);
                    if (out.size() >= max_bytes) break;
                }
            }
            WinHttpCloseHandle(req);
        }
        WinHttpCloseHandle(con);
    }
    WinHttpCloseHandle(ses);
    if (out.size() > max_bytes) out.resize(max_bytes);
    return out;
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
