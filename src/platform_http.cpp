// POSIX outbound HTTP backend — design linux-port.md §1.1/§2.2/§3.
//
// libcurl implementation of aul::plat::http_get(), used by the server UI tools
// (fetch_url / web_search). Windows keeps the WinHTTP implementation in
// platform_win.cpp; this translation unit compiles to nothing there, so no
// libcurl dependency or symbol leaks into a Windows build.
#if !defined(_WIN32)

#include "platform.h"

#include <curl/curl.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

#include <unistd.h>

namespace aul::plat {
namespace {

// One process-wide curl_global_init; curl_easy_init/cleanup stay per request
// so concurrent /api/fetch calls each get an independent easy handle.
std::once_flag g_curl_once;
CURLcode      g_curl_init_rc = CURLE_OK;

long env_ms(const char* name, long fallback, long lo, long hi) {
    const char* v = std::getenv(name);
    if (!v || !*v) return fallback;
    char* end = nullptr;
    long n = std::strtol(v, &end, 10);
    if (end == v || n <= 0) return fallback;
    return std::min(std::max(n, lo), hi);
}

// First existing system CA bundle. libcurl has a compiled-in default, but
// probing the common distro paths keeps behaviour explicit on minimal images.
const char* system_ca_bundle() {
    static const char* kCandidates[] = {
        "/etc/ssl/certs/ca-certificates.crt", // Debian/Ubuntu
        "/etc/pki/tls/certs/ca-bundle.crt",   // Fedora/RHEL
        "/etc/ssl/ca-bundle.pem",             // openSUSE
        "/etc/ssl/cert.pem",                  // Alpine/BSD
    };
    for (const char* p : kCandidates) {
        if (::access(p, R_OK) == 0) return p;
    }
    return nullptr;
}

struct Body {
    std::string data;
    size_t      cap = 0;
    bool        overflow = false;
};

size_t write_cb(char* ptr, size_t size, size_t nmemb, void* userdata) {
    Body* b = static_cast<Body*>(userdata);
    const size_t n = size * nmemb;
    if (b->data.size() >= b->cap) {
        b->overflow = true;
        return 0; // stop the transfer; caller keeps the capped prefix
    }
    const size_t take = std::min(n, b->cap - b->data.size());
    b->data.append(ptr, take);
    if (take < n) {
        b->overflow = true;
        return 0;
    }
    return n;
}

void log_error(const std::string& url, const char* what, const std::string& detail) {
    std::fprintf(stderr, "aul::plat::http_get: %s (%s): %s\n", what, url.c_str(),
                 detail.c_str());
}

} // namespace

std::string http_get(const std::string& raw_url, size_t max_bytes) {
    if (max_bytes == 0) return {};

    std::string url = raw_url;
    if (url.rfind("http://", 0) != 0 && url.rfind("https://", 0) != 0) {
        url = "https://" + url;
    }
    const bool https = url.rfind("https://", 0) == 0;

    std::call_once(g_curl_once, [] { g_curl_init_rc = curl_global_init(CURL_GLOBAL_DEFAULT); });
    if (g_curl_init_rc != CURLE_OK) {
        log_error(url, "curl_global_init", curl_easy_strerror(g_curl_init_rc));
        return {};
    }

    CURL* h = curl_easy_init();
    if (!h) {
        log_error(url, "curl_easy_init", "out of memory");
        return {};
    }

    Body body;
    body.cap = max_bytes;
    body.data.reserve(std::min<size_t>(max_bytes, 64 * 1024));

    char errbuf[CURL_ERROR_SIZE] = {0};
    curl_slist* headers = nullptr;

    curl_easy_setopt(h, CURLOPT_URL, url.c_str());
    curl_easy_setopt(h, CURLOPT_HTTPGET, 1L);
    curl_easy_setopt(h, CURLOPT_NOSIGNAL, 1L); // safe from httplib worker threads
    curl_easy_setopt(h, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(h, CURLOPT_MAXREDIRS, 5L);
    curl_easy_setopt(h, CURLOPT_ACCEPT_ENCODING, ""); // gzip/deflate/br when built in
    curl_easy_setopt(h, CURLOPT_USERAGENT, "Mozilla/5.0 (aultrai)");
    curl_easy_setopt(h, CURLOPT_ERRORBUFFER, errbuf);
    curl_easy_setopt(h, CURLOPT_WRITEFUNCTION, write_cb);
    curl_easy_setopt(h, CURLOPT_WRITEDATA, &body);
    curl_easy_setopt(h, CURLOPT_TIMEOUT_MS,
                     env_ms("AULTRAI_HTTP_TIMEOUT_MS", 15000L, 1L, 600000L));
    curl_easy_setopt(h, CURLOPT_CONNECTTIMEOUT_MS,
                     env_ms("AULTRAI_HTTP_CONNECT_TIMEOUT_MS", 5000L, 1L, 300000L));

#if LIBCURL_VERSION_NUM >= 0x075500 // 7.85.0
    curl_easy_setopt(h, CURLOPT_PROTOCOLS_STR, "http,https");
    curl_easy_setopt(h, CURLOPT_REDIR_PROTOCOLS_STR, "http,https");
#else
    curl_easy_setopt(h, CURLOPT_PROTOCOLS, CURLPROTO_HTTP | CURLPROTO_HTTPS);
    curl_easy_setopt(h, CURLOPT_REDIR_PROTOCOLS, CURLPROTO_HTTP | CURLPROTO_HTTPS);
#endif

    // System trust store; AULTRAI_HTTP_CA_BUNDLE wins (private/test CAs).
    if (const char* ca = std::getenv("AULTRAI_HTTP_CA_BUNDLE")) {
        if (*ca) curl_easy_setopt(h, CURLOPT_CAINFO, ca);
    } else if (const char* ca = system_ca_bundle()) {
        curl_easy_setopt(h, CURLOPT_CAINFO, ca);
    }
    curl_easy_setopt(h, CURLOPT_SSL_VERIFYPEER, 1L);
    curl_easy_setopt(h, CURLOPT_SSL_VERIFYHOST, 2L);

    // libcurl honours proxy environment variables automatically; reading them
    // explicitly makes the contract visible and applies all_proxy as fallback.
    // CURLOPT_NOPROXY stays at its default, so NO_PROXY is still honoured.
    const char* proxy = nullptr;
    if (https) {
        proxy = std::getenv("https_proxy");
        if (!proxy || !*proxy) proxy = std::getenv("HTTPS_PROXY");
    } else {
        proxy = std::getenv("http_proxy");
        if (!proxy || !*proxy) proxy = std::getenv("HTTP_PROXY");
    }
    if (!proxy || !*proxy) proxy = std::getenv("all_proxy");
    if (!proxy || !*proxy) proxy = std::getenv("ALL_PROXY");
    if (proxy && *proxy) curl_easy_setopt(h, CURLOPT_PROXY, proxy);

    headers = curl_slist_append(headers, "Accept: text/html,text/plain,*/*");
    if (headers) curl_easy_setopt(h, CURLOPT_HTTPHEADER, headers);

    CURLcode rc = curl_easy_perform(h);
    long status = 0;
    curl_easy_getinfo(h, CURLINFO_RESPONSE_CODE, &status);

    if (headers) curl_slist_free_all(headers);
    curl_easy_cleanup(h);

    // A write abort at the byte cap is expected truncation, not a failure.
    if (rc != CURLE_OK && !(rc == CURLE_WRITE_ERROR && body.overflow)) {
        std::string detail = errbuf[0] ? errbuf : curl_easy_strerror(rc);
        if (status > 0) detail += " (HTTP " + std::to_string(status) + ")";
        log_error(url, "request failed", detail);
        return {};
    }

    if (body.data.size() > max_bytes) body.data.resize(max_bytes);
    return body.data;
}

} // namespace aul::plat
#endif // !defined(_WIN32)
