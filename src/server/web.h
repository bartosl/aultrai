#pragma once
#include <cstddef>
#include <string>

namespace aul {
// Historical name retained for server.cpp; delegates to plat::http_get()
// (WinHTTP on Windows, libcurl on POSIX). See src/platform_http.cpp.
std::string win_http_get(const std::string& url, size_t cap);
std::string html_to_text(const std::string& html, size_t max_out);
bool cache_get(const std::string& key, std::string& out);
void cache_put(const std::string& key, const std::string& body);
}
