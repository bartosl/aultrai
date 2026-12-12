#include "server/ws_static.h"

#include <cctype>

namespace aul {

static std::string lower_ext(const std::string& path) {
    const size_t dot = path.rfind('.');
    const size_t slash = path.find_last_of("/\\");
    if (dot == std::string::npos || (slash != std::string::npos && dot < slash)) return {};
    std::string ext = path.substr(dot + 1);
    for (auto& c : ext) c = (char)std::tolower((unsigned char)c);
    return ext;
}

bool ws_mime_type(const std::string& path, std::string& type, bool& attachment) {
    const std::string ext = lower_ext(path);
    attachment = false;
    if (ext == "html" || ext == "htm") { type = "text/html; charset=utf-8"; return true; }
    if (ext == "css") { type = "text/css; charset=utf-8"; return true; }
    if (ext == "js" || ext == "mjs") { type = "text/javascript; charset=utf-8"; return true; }
    if (ext == "json") { type = "application/json; charset=utf-8"; return true; }
    if (ext == "svg") { type = "image/svg+xml"; return true; }
    if (ext == "png") { type = "image/png"; return true; }
    if (ext == "jpg" || ext == "jpeg") { type = "image/jpeg"; return true; }
    if (ext == "gif") { type = "image/gif"; return true; }
    if (ext == "webp") { type = "image/webp"; return true; }
    if (ext == "ico") { type = "image/x-icon"; return true; }
    if (ext == "txt" || ext == "md" || ext == "markdown") {
        type = "text/plain; charset=utf-8";
        return true;
    }
    if (ext == "wasm") { type = "application/wasm"; return true; }
    type = "application/octet-stream";
    attachment = true;
    return false;
}

} // namespace aul
