#include "server/image_input.h"
#include "common.h"
#include "platform.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <unordered_map>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <ole2.h>
#include <propidl.h>
#include <mfapi.h>
#include <mfidl.h>
#include <mfreadwrite.h>
#include <mferror.h>
#endif

namespace aul {

namespace {

namespace fs = std::filesystem;

// C++20-clean UTF-8 std::string -> std::filesystem::path (avoids deprecated fs::u8path)
fs::path u8_fs_path(const std::string& s) {
    return fs::path(std::u8string(reinterpret_cast<const char8_t*>(s.data()), s.size()));
}

// ---- Small string / env helpers ----

std::string lower_ascii(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    }
    return s;
}

bool starts_with_ci(const std::string& s, const char* prefix) {
    size_t i = 0;
    for (; prefix[i]; i++) {
        if (i >= s.size()) return false;
        char a = s[i], b = prefix[i];
        if (a >= 'A' && a <= 'Z') a = (char)(a - 'A' + 'a');
        if (b >= 'A' && b <= 'Z') b = (char)(b - 'A' + 'a');
        if (a != b) return false;
    }
    return true;
}

std::string trim_ws(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (unsigned char)s[a] <= ' ') a++;
    while (b > a && (unsigned char)s[b - 1] <= ' ') b--;
    return s.substr(a, b - a);
}

bool env_flag(const char* name, bool def) {
    const char* v = std::getenv(name);
    if (!v || !*v) return def;
    if (std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 || std::strcmp(v, "off") == 0)
        return false;
    return true;
}

size_t env_size_clamped(const char* name, size_t def, size_t lo, size_t hi) {
    const char* v = std::getenv(name);
    if (!v || !*v) return def;
    char* end = nullptr;
    unsigned long long n = std::strtoull(v, &end, 10);
    if (end == v) return def;
    if (n < lo) return lo;
    if (n > hi) return hi;
    return (size_t)n;
}

std::string format_bytes(uint64_t n) {
    char buf[64];
    if (n >= 1024ull * 1024ull) {
        std::snprintf(buf, sizeof(buf), "%.2f MB", (double)n / (1024.0 * 1024.0));
    } else if (n >= 1024ull) {
        std::snprintf(buf, sizeof(buf), "%.1f KB", (double)n / 1024.0);
    } else {
        std::snprintf(buf, sizeof(buf), "%llu B", (unsigned long long)n);
    }
    return buf;
}

std::string format_timestamp(double sec) {
    if (sec < 0.0) sec = 0.0;
    int total_ms = (int)std::llround(sec * 1000.0);
    int mins = total_ms / 60000;
    int rem_ms = total_ms % 60000;
    int secs = rem_ms / 1000;
    int tenths = (rem_ms % 1000) / 100;
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%02d:%02d.%d", mins, secs, tenths);
    return buf;
}

int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

std::string percent_decode(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    for (size_t i = 0; i < in.size(); i++) {
        if (in[i] == '%' && i + 2 < in.size()) {
            int hi = hex_val(in[i + 1]);
            int lo = hex_val(in[i + 2]);
            if (hi >= 0 && lo >= 0) {
                out.push_back((char)((hi << 4) | lo));
                i += 2;
                continue;
            }
        }
        out.push_back(in[i]);
    }
    return out;
}

std::string file_ext_lower(const std::string& name) {
    size_t q = name.find_first_of("?#");
    std::string clean = (q == std::string::npos) ? name : name.substr(0, q);
    size_t slash = clean.find_last_of("/\\");
    size_t dot = clean.find_last_of('.');
    if (dot == std::string::npos || (slash != std::string::npos && dot < slash)) return {};
    return lower_ascii(clean.substr(dot));
}

std::string basename_from_url(const std::string& url) {
    if (url.empty() || starts_with_ci(url, "data:")) return {};
    size_t q = url.find_first_of("?#");
    std::string clean = (q == std::string::npos) ? url : url.substr(0, q);
    while (!clean.empty() && (clean.back() == '/' || clean.back() == '\\')) clean.pop_back();
    size_t slash = clean.find_last_of("/\\");
    std::string base = (slash == std::string::npos) ? clean : clean.substr(slash + 1);
    return percent_decode(base);
}

uint64_t fnv1a_64(const uint8_t* data, size_t n) {
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < n; i++) {
        h ^= data[i];
        h *= 1099511628211ull;
    }
    return h;
}

struct PartMeta {
    std::string filename;
    std::string mime;
    int max_frames_hint = 0;
};

PartMeta parse_part_meta(const std::string& meta_str) {
    PartMeta m;
    if (meta_str.rfind("\x1fMETA\x1f", 0) != 0) return m;
    size_t p1 = 6;
    size_t s1 = meta_str.find('\x1f', p1);
    if (s1 == std::string::npos) {
        m.filename = meta_str.substr(p1);
        return m;
    }
    m.filename = meta_str.substr(p1, s1 - p1);
    size_t p2 = s1 + 1;
    size_t s2 = meta_str.find('\x1f', p2);
    if (s2 == std::string::npos) {
        m.mime = meta_str.substr(p2);
        return m;
    }
    m.mime = meta_str.substr(p2, s2 - p2);
    std::string hint = meta_str.substr(s2 + 1);
    if (hint.rfind("frames=", 0) == 0) {
        m.max_frames_hint = std::atoi(hint.c_str() + 7);
    }
    return m;
}

// ---- Base64 + data: / file:// / local path / http(s):// loader ----

bool decode_base64_str(const char* data, size_t len, std::vector<uint8_t>& bytes, std::string& err) {
    static int8_t tab[256];
    static std::once_flag once;
    std::call_once(once, [] {
        std::memset(tab, -1, sizeof(tab));
        const char* a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int i = 0; i < 64; i++) tab[(uint8_t)a[i]] = (int8_t)i;
        tab[(uint8_t)'-'] = 62;
        tab[(uint8_t)'_'] = 63;
    });
    bytes.clear();
    bytes.reserve((len * 3) / 4 + 4);
    uint32_t acc = 0;
    int bits = 0;
    for (size_t i = 0; i < len; i++) {
        const uint8_t c = (uint8_t)data[i];
        if (c == '=' || c == ' ' || c == '\n' || c == '\r' || c == '\t') continue;
        if (tab[c] < 0) {
            err = "invalid base64 payload";
            return false;
        }
        acc = (acc << 6) | (uint32_t)tab[c];
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            bytes.push_back((uint8_t)((acc >> bits) & 0xff));
        }
    }
    return true;
}

bool decode_data_url_with_mime(const std::string& url, std::vector<uint8_t>& bytes,
                               std::string& mime_out, std::string& err) {
    bytes.clear();
    mime_out.clear();
    if (!starts_with_ci(url, "data:")) {
        err = "not a data: URL";
        return false;
    }
    const size_t comma = url.find(',');
    if (comma == std::string::npos) {
        err = "malformed data: URL (missing comma)";
        return false;
    }
    const std::string meta = url.substr(5, comma - 5);
    const std::string meta_lo = lower_ascii(meta);
    const size_t semi = meta.find(';');
    mime_out = trim_ws(semi == std::string::npos ? meta : meta.substr(0, semi));

    const bool is_b64 = (meta_lo.find(";base64") != std::string::npos || meta_lo == "base64");
    if (is_b64) {
        if (!decode_base64_str(url.data() + comma + 1, url.size() - comma - 1, bytes, err))
            return false;
    } else {
        std::string decoded = percent_decode(url.substr(comma + 1));
        bytes.assign(decoded.begin(), decoded.end());
    }
    if (bytes.empty()) {
        err = "empty data: payload";
        return false;
    }
    return true;
}

bool file_url_to_path(const std::string& url, std::string& out_path) {
    if (!starts_with_ci(url, "file://")) return false;
    std::string rest = url.substr(7);
    if (starts_with_ci(rest, "localhost/")) rest = rest.substr(9);
    rest = percent_decode(rest);
#ifdef _WIN32
    if (rest.size() >= 3 && rest[0] == '/' &&
        ((rest[1] >= 'A' && rest[1] <= 'Z') || (rest[1] >= 'a' && rest[1] <= 'z')) &&
        rest[2] == ':') {
        rest.erase(0, 1);
    } else if (!rest.empty() && rest[0] != '/') {
        rest = "\\\\" + rest;
    }
    for (char& c : rest) {
        if (c == '/') c = '\\';
    }
#endif
    out_path = rest;
    return !out_path.empty();
}

bool looks_like_local_path(const std::string& s) {
    if (s.empty() || s.size() > 4096 || s.find('\n') != std::string::npos) return false;
    if (starts_with_ci(s, "data:") || starts_with_ci(s, "http://") ||
        starts_with_ci(s, "https://") || starts_with_ci(s, "file://"))
        return false;
    if (s.size() >= 3 && ((s[0] >= 'A' && s[0] <= 'Z') || (s[0] >= 'a' && s[0] <= 'z')) &&
        s[1] == ':' && (s[2] == '\\' || s[2] == '/'))
        return true;
    if (s.size() >= 2 && s[0] == '\\' && s[1] == '\\') return true;
    if (s[0] == '/') return true;
    std::error_code ec;
    return fs::is_regular_file(u8_fs_path(s), ec);
}

bool read_local_file_bytes(const std::string& path, size_t max_bytes,
                           std::vector<uint8_t>& bytes, std::string& err) {
    bytes.clear();
    std::error_code ec;
    const fs::path p = u8_fs_path(path);
    if (!fs::exists(p, ec) || !fs::is_regular_file(p, ec)) {
        err = "local file not found: " + path;
        return false;
    }
    const auto sz = fs::file_size(p, ec);
    if (ec) {
        err = "cannot stat local file: " + path;
        return false;
    }
    if (sz > max_bytes) {
        err = "file exceeds size limit (" + format_bytes(sz) + " > " + format_bytes(max_bytes) + ")";
        return false;
    }
    std::ifstream f(p, std::ios::binary);
    if (!f) {
        err = "cannot open local file: " + path;
        return false;
    }
    bytes.resize((size_t)sz);
    if (sz > 0) {
        f.read(reinterpret_cast<char*>(bytes.data()), (std::streamsize)sz);
        if (!f) {
            bytes.clear();
            err = "failed reading local file: " + path;
            return false;
        }
    }
    return true;
}

struct LoadedPayload {
    std::vector<uint8_t> bytes;
    std::string mime;
    std::string filename;
    std::string local_path;
    std::string source_label;
};

bool load_media_payload(const std::string& url, const PartMeta& meta, LoadedPayload& out,
                        std::string& err) {
    out = LoadedPayload{};
    out.mime = meta.mime;
    out.filename = meta.filename;
    const size_t max_mb = env_size_clamped("AULTRAI_MAX_FILE_MB", 64, 1, 512);
    const size_t max_bytes = max_mb * 1024ull * 1024ull;

    if (url.empty()) {
        err = "empty media/file URL";
        return false;
    }

    if (starts_with_ci(url, "data:")) {
        std::string dmime;
        if (!decode_data_url_with_mime(url, out.bytes, dmime, err)) return false;
        if (out.mime.empty()) out.mime = dmime;
        out.source_label = out.filename.empty() ? "inline data" : out.filename;
        return true;
    }

    std::string fpath;
    if (file_url_to_path(url, fpath) || (looks_like_local_path(url) && (fpath = url, true))) {
        if (!env_flag("AULTRAI_ALLOW_LOCAL_FILES", true)) {
            err = "local file URLs are disabled (AULTRAI_ALLOW_LOCAL_FILES=0)";
            return false;
        }
        out.local_path = fpath;
        if (out.filename.empty()) out.filename = basename_from_url(fpath);
        out.source_label = fpath;
        return read_local_file_bytes(fpath, max_bytes, out.bytes, err);
    }

    if (starts_with_ci(url, "http://") || starts_with_ci(url, "https://")) {
        if (!env_flag("AULTRAI_ALLOW_HTTP_MEDIA", true)) {
            err = "remote HTTP media URLs are disabled (AULTRAI_ALLOW_HTTP_MEDIA=0)";
            return false;
        }
        if (out.filename.empty()) out.filename = basename_from_url(url);
        out.source_label = url;
        std::string body = plat::http_get(url, max_bytes);
        if (body.empty()) {
            err = "failed to download media from URL: " + url;
            return false;
        }
        out.bytes.assign(body.begin(), body.end());
        return true;
    }

    if (url.size() >= 16 && url.find(' ') == std::string::npos) {
        std::string berr;
        if (decode_base64_str(url.data(), url.size(), out.bytes, berr) && !out.bytes.empty()) {
            out.source_label = out.filename.empty() ? "base64" : out.filename;
            return true;
        }
    }

    err = "unsupported media URL scheme";
    return false;
}

// ---- Content-type detection (magic bytes -> MIME -> extension) ----

enum class MediaKind {
    Image,
    Video,
    Audio,
    Pdf,
    ZipArchive,
    Text,
    Binary
};

bool has_magic(const std::vector<uint8_t>& b, size_t off, const char* sig, size_t len) {
    return b.size() >= off + len && std::memcmp(b.data() + off, sig, len) == 0;
}

bool is_utf16_bom(const std::vector<uint8_t>& b) {
    return b.size() >= 2 && ((b[0] == 0xFF && b[1] == 0xFE) || (b[0] == 0xFE && b[1] == 0xFF));
}

bool looks_like_text_bytes(const std::vector<uint8_t>& b) {
    if (b.empty()) return true;
    if (is_utf16_bom(b)) return true;
    const size_t n = std::min<size_t>(b.size(), 8192);
    size_t ctrl = 0;
    for (size_t i = 0; i < n; i++) {
        const uint8_t c = b[i];
        if (c == 0) return false;
        if (c < 0x20 && c != '\n' && c != '\r' && c != '\t' && c != '\f' && c != '\b') ctrl++;
    }
    return (ctrl * 20 <= n);
}

MediaKind detect_media_kind(const std::string& part_type, const LoadedPayload& p,
                            std::string& fmt_label) {
    const auto& b = p.bytes;
    const std::string mime = lower_ascii(p.mime);
    const std::string ext = file_ext_lower(p.filename.empty() ? p.source_label : p.filename);

    if (has_magic(b, 0, "\x89PNG\r\n\x1a\n", 8)) { fmt_label = "PNG"; return MediaKind::Image; }
    if (b.size() >= 3 && b[0] == 0xFF && b[1] == 0xD8 && b[2] == 0xFF) { fmt_label = "JPEG"; return MediaKind::Image; }
    if (has_magic(b, 0, "GIF87a", 6) || has_magic(b, 0, "GIF89a", 6)) { fmt_label = "GIF"; return MediaKind::Image; }
    if (has_magic(b, 0, "RIFF", 4) && has_magic(b, 8, "WEBP", 4)) { fmt_label = "WebP"; return MediaKind::Image; }
    if (has_magic(b, 0, "BM", 2) && b.size() >= 26) { fmt_label = "BMP"; return MediaKind::Image; }
    if (has_magic(b, 0, "II*\0", 4) || has_magic(b, 0, "MM\0*", 4)) { fmt_label = "TIFF"; return MediaKind::Image; }
    if (b.size() >= 4 && b[0] == 0 && b[1] == 0 && b[2] == 1 && b[3] == 0 && ext == ".ico") { fmt_label = "ICO"; return MediaKind::Image; }
    if ((has_magic(b, 0, "P6", 2) || has_magic(b, 0, "P5", 2)) && b.size() > 10 &&
        (b[2] == '\n' || b[2] == '\r' || b[2] == ' ' || b[2] == '\t')) {
        fmt_label = "PNM";
        return MediaKind::Image;
    }

    if (has_magic(b, 0, "%PDF-", 5)) { fmt_label = "PDF"; return MediaKind::Pdf; }
    if (has_magic(b, 0, "PK\x03\x04", 4) || has_magic(b, 0, "PK\x05\x06", 4)) {
        fmt_label = "ZIP";
        return MediaKind::ZipArchive;
    }

    if (has_magic(b, 4, "ftyp", 4) && b.size() >= 12) {
        std::string brand((const char*)b.data() + 8, 4);
        std::string bl = lower_ascii(brand);
        if (bl == "avif" || bl == "avis" || bl == "heic" || bl == "heix" || bl == "mif1" || bl == "msf1") {
            fmt_label = "HEIF/AVIF";
            return MediaKind::Image;
        }
        if (bl == "m4a " || bl == "m4b ") {
            fmt_label = "M4A";
            return MediaKind::Audio;
        }
        fmt_label = (bl == "qt  ") ? "MOV" : "MP4";
        return MediaKind::Video;
    }
    if (has_magic(b, 0, "\x1a\x45\xdf\xa3", 4)) { fmt_label = "MKV/WebM"; return MediaKind::Video; }
    if (has_magic(b, 0, "RIFF", 4) && has_magic(b, 8, "AVI ", 4)) { fmt_label = "AVI"; return MediaKind::Video; }
    if (has_magic(b, 0, "\x30\x26\xb2\x75", 4)) { fmt_label = "WMV/ASF"; return MediaKind::Video; }
    if (has_magic(b, 0, "FLV\x01", 4)) { fmt_label = "FLV"; return MediaKind::Video; }

    if (has_magic(b, 0, "RIFF", 4) && has_magic(b, 8, "WAVE", 4)) { fmt_label = "WAV"; return MediaKind::Audio; }
    if (has_magic(b, 0, "fLaC", 4)) { fmt_label = "FLAC"; return MediaKind::Audio; }
    if (has_magic(b, 0, "ID3", 3) || (b.size() >= 2 && b[0] == 0xFF && (b[1] & 0xE0) == 0xE0 &&
        (mime.rfind("audio/", 0) == 0 || ext == ".mp3" || ext == ".aac"))) {
        fmt_label = "MP3/AAC";
        return MediaKind::Audio;
    }
    if (has_magic(b, 0, "OggS", 4)) {
        if (ext == ".ogv" || mime.rfind("video/", 0) == 0 || part_type == "video_url") {
            fmt_label = "OGV";
            return MediaKind::Video;
        }
        fmt_label = "OGG";
        return MediaKind::Audio;
    }

    if (ext == ".svg" || mime == "image/svg+xml") { fmt_label = "SVG"; return MediaKind::Text; }
    if (ext == ".tga" || mime == "image/x-tga" || mime == "image/tga") { fmt_label = "TGA"; return MediaKind::Image; }
    if (mime.rfind("video/", 0) == 0 || part_type == "video_url" ||
        ext == ".mp4" || ext == ".mov" || ext == ".m4v" || ext == ".mkv" || ext == ".webm" ||
        ext == ".avi" || ext == ".wmv" || ext == ".flv" || ext == ".mpeg" || ext == ".mpg" ||
        ext == ".3gp" || ext == ".ts" || ext == ".ogv") {
        fmt_label = ext.empty() ? "VIDEO" : ext.substr(1);
        return MediaKind::Video;
    }
    if (mime.rfind("audio/", 0) == 0 || part_type == "audio" ||
        ext == ".wav" || ext == ".mp3" || ext == ".flac" || ext == ".ogg" || ext == ".opus" ||
        ext == ".m4a" || ext == ".aac" || ext == ".wma" || ext == ".aiff") {
        fmt_label = ext.empty() ? "AUDIO" : ext.substr(1);
        return MediaKind::Audio;
    }
    if (mime.rfind("image/", 0) == 0 ||
        ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".webp" || ext == ".bmp" ||
        ext == ".gif" || ext == ".tif" || ext == ".tiff" || ext == ".ico" || ext == ".heic" ||
        ext == ".avif" || ext == ".ppm" || ext == ".pgm") {
        fmt_label = ext.empty() ? "IMAGE" : ext.substr(1);
        return MediaKind::Image;
    }
    if (mime == "application/pdf" || ext == ".pdf") { fmt_label = "PDF"; return MediaKind::Pdf; }
    if (mime.rfind("text/", 0) == 0 || mime == "application/json" || mime == "application/xml" ||
        mime == "application/javascript" || mime == "application/x-yaml" || looks_like_text_bytes(b)) {
        fmt_label = ext.empty() ? "TEXT" : ext.substr(1);
        return MediaKind::Text;
    }

    fmt_label = ext.empty() ? (mime.empty() ? "BINARY" : mime) : ext.substr(1);
    return MediaKind::Binary;
}

// ---- Pure C++ PPM/PGM & TGA fallback image decoders ----

bool decode_pnm_rgb(const uint8_t* data, size_t size, std::vector<uint8_t>& rgb, int& w, int& h) {
    if (size < 8 || data[0] != 'P' || (data[1] != '5' && data[1] != '6')) return false;
    const bool gray = (data[1] == '5');
    size_t pos = 2;
    auto skip_ws_comments = [&]() {
        while (pos < size) {
            if (data[pos] == '#') {
                while (pos < size && data[pos] != '\n') pos++;
            } else if (data[pos] <= ' ') {
                pos++;
            } else {
                break;
            }
        }
    };
    auto read_int = [&](int& out) -> bool {
        skip_ws_comments();
        if (pos >= size || data[pos] < '0' || data[pos] > '9') return false;
        int v = 0;
        while (pos < size && data[pos] >= '0' && data[pos] <= '9') {
            v = v * 10 + (data[pos++] - '0');
            if (v > 65535) return false;
        }
        out = v;
        return true;
    };
    int maxv = 0;
    if (!read_int(w) || !read_int(h) || !read_int(maxv)) return false;
    if (w <= 0 || h <= 0 || w > 16384 || h > 16384 || maxv <= 0 || maxv > 255) return false;
    if (pos >= size) return false;
    pos++;
    const size_t pix = (size_t)w * (size_t)h;
    const size_t need = gray ? pix : pix * 3;
    if (size - pos < need) return false;
    rgb.resize(pix * 3);
    if (gray) {
        for (size_t i = 0; i < pix; i++) {
            uint8_t g = data[pos + i];
            rgb[i * 3 + 0] = g;
            rgb[i * 3 + 1] = g;
            rgb[i * 3 + 2] = g;
        }
    } else {
        std::memcpy(rgb.data(), data + pos, pix * 3);
    }
    return true;
}

bool decode_tga_rgb(const uint8_t* data, size_t size, std::vector<uint8_t>& rgb, int& w, int& h) {
    if (size < 18) return false;
    const uint8_t id_len = data[0];
    const uint8_t color_map = data[1];
    const uint8_t img_type = data[2];
    if (color_map != 0 || (img_type != 2 && img_type != 10)) return false;
    w = (int)(data[12] | (data[13] << 8));
    h = (int)(data[14] | (data[15] << 8));
    const uint8_t bpp = data[16];
    const uint8_t desc = data[17];
    if (w <= 0 || h <= 0 || w > 16384 || h > 16384 || (bpp != 24 && bpp != 32)) return false;
    const int ch = bpp / 8;
    const bool top_origin = (desc & 0x20) != 0;
    size_t pos = 18u + id_len;
    if (pos >= size) return false;
    const size_t pix = (size_t)w * (size_t)h;
    rgb.resize(pix * 3);

    auto put_px = [&](size_t idx, const uint8_t* bgra) {
        size_t x = idx % (size_t)w;
        size_t y = idx / (size_t)w;
        if (!top_origin) y = (size_t)h - 1 - y;
        size_t dst = (y * (size_t)w + x) * 3;
        rgb[dst + 0] = bgra[2];
        rgb[dst + 1] = bgra[1];
        rgb[dst + 2] = bgra[0];
    };

    if (img_type == 2) {
        if (size - pos < pix * (size_t)ch) return false;
        for (size_t i = 0; i < pix; i++) put_px(i, data + pos + i * (size_t)ch);
        return true;
    }
    size_t idx = 0;
    while (idx < pix && pos < size) {
        uint8_t hdr = data[pos++];
        size_t count = (size_t)(hdr & 0x7F) + 1;
        if (hdr & 0x80) {
            if (pos + (size_t)ch > size) return false;
            const uint8_t* px = data + pos;
            pos += (size_t)ch;
            for (size_t k = 0; k < count && idx < pix; k++) put_px(idx++, px);
        } else {
            if (pos + count * (size_t)ch > size) return false;
            for (size_t k = 0; k < count && idx < pix; k++) {
                put_px(idx++, data + pos);
                pos += (size_t)ch;
            }
        }
    }
    return idx == pix;
}

bool decode_any_image_rgb(const uint8_t* data, size_t size, ImageInput& img, std::string& err) {
    if (plat::decode_image_rgb(data, size, img.rgb, img.width, img.height, err)) return true;
    if (decode_pnm_rgb(data, size, img.rgb, img.width, img.height)) {
        err.clear();
        return true;
    }
    if (decode_tga_rgb(data, size, img.rgb, img.width, img.height)) {
        err.clear();
        return true;
    }
    if (err.empty()) err = "unsupported or corrupted image format";
    return false;
}

void downscale_rgb_if_large(ImageInput& img, int max_side = 1280) {
    if (img.width <= max_side && img.height <= max_side) return;
    if (img.width <= 0 || img.height <= 0) return;
    const double scale = (double)max_side / (double)std::max(img.width, img.height);
    const int nw = std::max(1, (int)std::lround(img.width * scale));
    const int nh = std::max(1, (int)std::lround(img.height * scale));
    std::vector<uint8_t> dst((size_t)nw * (size_t)nh * 3);
    for (int y = 0; y < nh; y++) {
        const double sy = ((y + 0.5) * img.height) / nh - 0.5;
        const int y0 = std::clamp((int)std::floor(sy), 0, img.height - 1);
        const int y1 = std::min(y0 + 1, img.height - 1);
        const double fy = std::clamp(sy - y0, 0.0, 1.0);
        for (int x = 0; x < nw; x++) {
            const double sx = ((x + 0.5) * img.width) / nw - 0.5;
            const int x0 = std::clamp((int)std::floor(sx), 0, img.width - 1);
            const int x1 = std::min(x0 + 1, img.width - 1);
            const double fx = std::clamp(sx - x0, 0.0, 1.0);
            const size_t i00 = ((size_t)y0 * img.width + x0) * 3;
            const size_t i10 = ((size_t)y0 * img.width + x1) * 3;
            const size_t i01 = ((size_t)y1 * img.width + x0) * 3;
            const size_t i11 = ((size_t)y1 * img.width + x1) * 3;
            const size_t od = ((size_t)y * nw + x) * 3;
            for (int c = 0; c < 3; c++) {
                double top = img.rgb[i00 + c] * (1.0 - fx) + img.rgb[i10 + c] * fx;
                double bot = img.rgb[i01 + c] * (1.0 - fx) + img.rgb[i11 + c] * fx;
                int v = (int)std::lround(top * (1.0 - fy) + bot * fy);
                dst[od + c] = (uint8_t)std::clamp(v, 0, 255);
            }
        }
    }
    img.rgb.swap(dst);
    img.width = nw;
    img.height = nh;
}

// ---- Pure C++ RFC 1951 DEFLATE / zlib decompressor (zero external deps) ----

namespace deflate {

struct BitReader {
    const uint8_t* data;
    size_t size;
    size_t pos = 0;
    uint32_t buf = 0;
    int bits = 0;

    bool ensure(int n) {
        while (bits < n) {
            if (pos >= size) return false;
            buf |= ((uint32_t)data[pos++]) << bits;
            bits += 8;
        }
        return true;
    }
    bool read(int n, uint32_t& out) {
        if (n == 0) { out = 0; return true; }
        if (!ensure(n)) return false;
        out = buf & ((1u << n) - 1u);
        buf >>= n;
        bits -= n;
        return true;
    }
    void align_byte() {
        int drop = bits & 7;
        buf >>= drop;
        bits -= drop;
    }
};

struct Huff {
    static constexpr int kMaxBits = 15;
    int count[kMaxBits + 1]{};
    int symbol[320]{};

    bool build(const int* lengths, int n) {
        std::memset(count, 0, sizeof(count));
        for (int i = 0; i < n; i++) {
            if (lengths[i] < 0 || lengths[i] > kMaxBits) return false;
            count[lengths[i]]++;
        }
        if (count[0] == n) return true;
        int left = 1;
        for (int len = 1; len <= kMaxBits; len++) {
            left <<= 1;
            left -= count[len];
            if (left < 0) return false;
        }
        int offs[kMaxBits + 1]{};
        for (int len = 1; len < kMaxBits; len++) offs[len + 1] = offs[len] + count[len];
        for (int s = 0; s < n; s++) {
            if (lengths[s] != 0) symbol[offs[lengths[s]]++] = s;
        }
        return true;
    }

    int decode(BitReader& br) const {
        int code = 0, first = 0, index = 0;
        for (int len = 1; len <= kMaxBits; len++) {
            uint32_t bit = 0;
            if (!br.read(1, bit)) return -1;
            code |= (int)bit;
            int cnt = count[len];
            if (code - cnt < first) return symbol[index + (code - first)];
            index += cnt;
            first += cnt;
            first <<= 1;
            code <<= 1;
        }
        return -1;
    }
};

bool inflate_raw(const uint8_t* src, size_t src_len, std::vector<uint8_t>& out,
                 size_t max_out = 16 * 1024 * 1024) {
    out.clear();
    BitReader br{src, src_len};
    static const int kLenBase[29] = {
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
        35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258
    };
    static const int kLenExtra[29] = {
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
        3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0
    };
    static const int kDistBase[30] = {
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
        257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577
    };
    static const int kDistExtra[30] = {
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
        7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13
    };
    static const int kOrder[19] = {
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15
    };

    uint32_t bfinal = 0;
    do {
        uint32_t btype = 0;
        if (!br.read(1, bfinal) || !br.read(2, btype)) return false;
        if (btype == 0) {
            br.align_byte();
            uint32_t lo = 0, hi = 0, nlo = 0, nhi = 0;
            if (!br.read(8, lo) || !br.read(8, hi) || !br.read(8, nlo) || !br.read(8, nhi))
                return false;
            uint16_t len = (uint16_t)(lo | (hi << 8));
            uint16_t nlen = (uint16_t)(nlo | (nhi << 8));
            if ((uint16_t)(len ^ 0xFFFFu) != nlen) return false;
            if (out.size() + len > max_out) return false;
            for (uint16_t i = 0; i < len; i++) {
                uint32_t b = 0;
                if (!br.read(8, b)) return false;
                out.push_back((uint8_t)b);
            }
        } else if (btype == 1 || btype == 2) {
            Huff litlen, dist;
            if (btype == 1) {
                int ll[288], dl[32];
                for (int i = 0; i <= 143; i++) ll[i] = 8;
                for (int i = 144; i <= 255; i++) ll[i] = 9;
                for (int i = 256; i <= 279; i++) ll[i] = 7;
                for (int i = 280; i <= 287; i++) ll[i] = 8;
                for (int i = 0; i < 32; i++) dl[i] = 5;
                if (!litlen.build(ll, 288) || !dist.build(dl, 32)) return false;
            } else {
                uint32_t hlit = 0, hdist = 0, hclen = 0;
                if (!br.read(5, hlit) || !br.read(5, hdist) || !br.read(4, hclen)) return false;
                hlit += 257;
                hdist += 1;
                hclen += 4;
                if (hlit > 286 || hdist > 30) return false;
                int clen[19]{};
                for (uint32_t i = 0; i < hclen; i++) {
                    uint32_t v = 0;
                    if (!br.read(3, v)) return false;
                    clen[kOrder[i]] = (int)v;
                }
                Huff code_huff;
                if (!code_huff.build(clen, 19)) return false;
                int lens[320]{};
                uint32_t idx = 0;
                const uint32_t total = hlit + hdist;
                while (idx < total) {
                    int sym = code_huff.decode(br);
                    if (sym < 0) return false;
                    if (sym < 16) {
                        lens[idx++] = sym;
                    } else {
                        int rep_val = 0;
                        uint32_t extra = 0, rep = 0;
                        if (sym == 16) {
                            if (idx == 0 || !br.read(2, extra)) return false;
                            rep_val = lens[idx - 1];
                            rep = 3 + extra;
                        } else if (sym == 17) {
                            if (!br.read(3, extra)) return false;
                            rep = 3 + extra;
                        } else {
                            if (!br.read(7, extra)) return false;
                            rep = 11 + extra;
                        }
                        if (idx + rep > total) return false;
                        while (rep--) lens[idx++] = rep_val;
                    }
                }
                if (!litlen.build(lens, (int)hlit) || !dist.build(lens + hlit, (int)hdist))
                    return false;
            }

            while (true) {
                int sym = litlen.decode(br);
                if (sym < 0) return false;
                if (sym < 256) {
                    if (out.size() >= max_out) return false;
                    out.push_back((uint8_t)sym);
                } else if (sym == 256) {
                    break;
                } else {
                    int li = sym - 257;
                    if (li < 0 || li >= 29) return false;
                    uint32_t lex = 0;
                    if (!br.read(kLenExtra[li], lex)) return false;
                    int length = kLenBase[li] + (int)lex;
                    int di = dist.decode(br);
                    if (di < 0 || di >= 30) return false;
                    uint32_t dex = 0;
                    if (!br.read(kDistExtra[di], dex)) return false;
                    size_t distance = (size_t)(kDistBase[di] + (int)dex);
                    if (distance == 0 || distance > out.size() || out.size() + (size_t)length > max_out)
                        return false;
                    for (int k = 0; k < length; k++) {
                        out.push_back(out[out.size() - distance]);
                    }
                }
            }
        } else {
            return false;
        }
    } while (!bfinal);
    return true;
}

bool inflate_zlib(const uint8_t* src, size_t src_len, std::vector<uint8_t>& out,
                  size_t max_out = 16 * 1024 * 1024) {
    if (src_len >= 6) {
        uint8_t cmf = src[0], flg = src[1];
        if ((cmf & 0x0F) == 8 && (((uint32_t)cmf * 256u + flg) % 31u) == 0) {
            size_t off = 2;
            if (flg & 0x20) off += 4;
            if (off < src_len && inflate_raw(src + off, src_len - off, out, max_out))
                return true;
        }
    }
    return inflate_raw(src, src_len, out, max_out);
}

} // namespace deflate

// ---- UTF-16 -> UTF-8 + XML/HTML/Office/ZIP/PDF text extractors ----

std::string bytes_to_utf8_text(const std::vector<uint8_t>& b) {
    if (b.size() >= 3 && b[0] == 0xEF && b[1] == 0xBB && b[2] == 0xBF) {
        return std::string((const char*)b.data() + 3, b.size() - 3);
    }
    if (b.size() >= 2 && ((b[0] == 0xFF && b[1] == 0xFE) || (b[0] == 0xFE && b[1] == 0xFF))) {
        const bool le = (b[0] == 0xFF);
        std::string out;
        out.reserve(b.size());
        for (size_t i = 2; i + 1 < b.size(); i += 2) {
            uint32_t cp = le ? (uint32_t)(b[i] | (b[i + 1] << 8))
                             : (uint32_t)((b[i] << 8) | b[i + 1]);
            if (cp >= 0xD800 && cp <= 0xDBFF && i + 3 < b.size()) {
                uint32_t lo = le ? (uint32_t)(b[i + 2] | (b[i + 3] << 8))
                                 : (uint32_t)((b[i + 2] << 8) | b[i + 3]);
                if (lo >= 0xDC00 && lo <= 0xDFFF) {
                    cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                    i += 2;
                }
            }
            if (cp < 0x80) {
                out.push_back((char)cp);
            } else if (cp < 0x800) {
                out.push_back((char)(0xC0 | (cp >> 6)));
                out.push_back((char)(0x80 | (cp & 0x3F)));
            } else if (cp < 0x10000) {
                out.push_back((char)(0xE0 | (cp >> 12)));
                out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                out.push_back((char)(0x80 | (cp & 0x3F)));
            } else {
                out.push_back((char)(0xF0 | (cp >> 18)));
                out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
                out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                out.push_back((char)(0x80 | (cp & 0x3F)));
            }
        }
        return out;
    }
    return std::string((const char*)b.data(), b.size());
}

void append_utf8_cp(std::string& out, uint32_t cp) {
    if (cp == 0) return;
    if (cp < 0x80) {
        out.push_back((char)cp);
    } else if (cp < 0x800) {
        out.push_back((char)(0xC0 | (cp >> 6)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back((char)(0xE0 | (cp >> 12)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp <= 0x10FFFF) {
        out.push_back((char)(0xF0 | (cp >> 18)));
        out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    }
}

std::string xml_unescape(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); i++) {
        if (s[i] == '&') {
            size_t semi = s.find(';', i + 1);
            if (semi != std::string::npos && semi - i <= 10) {
                std::string ent = s.substr(i + 1, semi - i - 1);
                if (ent == "amp") { out.push_back('&'); i = semi; continue; }
                if (ent == "lt") { out.push_back('<'); i = semi; continue; }
                if (ent == "gt") { out.push_back('>'); i = semi; continue; }
                if (ent == "quot") { out.push_back('"'); i = semi; continue; }
                if (ent == "apos") { out.push_back('\''); i = semi; continue; }
                if (ent == "nbsp") { out.push_back(' '); i = semi; continue; }
                if (!ent.empty() && ent[0] == '#') {
                    uint32_t cp = 0;
                    if (ent.size() > 2 && (ent[1] == 'x' || ent[1] == 'X')) {
                        cp = (uint32_t)std::strtoul(ent.c_str() + 2, nullptr, 16);
                    } else {
                        cp = (uint32_t)std::strtoul(ent.c_str() + 1, nullptr, 10);
                    }
                    append_utf8_cp(out, cp);
                    i = semi;
                    continue;
                }
            }
        }
        out.push_back(s[i]);
    }
    return out;
}

std::string strip_xml_to_text(const std::string& xml) {
    std::string out;
    out.reserve(xml.size() / 2);
    size_t i = 0;
    while (i < xml.size()) {
        if (xml[i] == '<') {
            size_t end = xml.find('>', i + 1);
            if (end == std::string::npos) break;
            std::string tag = lower_ascii(xml.substr(i + 1, end - i - 1));
            if (tag.rfind("/w:p", 0) == 0 || tag.rfind("/a:p", 0) == 0 ||
                tag.rfind("/text:p", 0) == 0 || tag.rfind("/p", 0) == 0 ||
                tag.rfind("/div", 0) == 0 || tag.rfind("/li", 0) == 0 ||
                tag.rfind("/tr", 0) == 0 || tag.rfind("/w:tr", 0) == 0 ||
                tag.rfind("w:br", 0) == 0 || tag.rfind("a:br", 0) == 0 ||
                tag.rfind("br", 0) == 0 || tag.rfind("/h1", 0) == 0 ||
                tag.rfind("/h2", 0) == 0 || tag.rfind("/h3", 0) == 0) {
                if (!out.empty() && out.back() != '\n') out.push_back('\n');
            } else if (tag.rfind("w:tab", 0) == 0 || tag.rfind("/w:tc", 0) == 0 ||
                       tag.rfind("/td", 0) == 0 || tag.rfind("/th", 0) == 0) {
                out.push_back('\t');
            }
            i = end + 1;
        } else {
            size_t next = xml.find('<', i);
            if (next == std::string::npos) next = xml.size();
            out += xml_unescape(xml.substr(i, next - i));
            i = next;
        }
    }
    return trim_ws(out);
}

struct ZipEntry {
    std::string name;
    uint16_t method = 0;
    uint32_t comp_size = 0;
    uint32_t uncomp_size = 0;
    uint32_t local_off = 0;
};

uint16_t rd16(const uint8_t* p) { return (uint16_t)(p[0] | (p[1] << 8)); }
uint32_t rd32(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

bool parse_zip_directory(const std::vector<uint8_t>& b, std::vector<ZipEntry>& entries) {
    entries.clear();
    if (b.size() < 22) return false;
    const size_t min_pos = b.size() > 65558 ? b.size() - 65558 : 0;
    size_t eocd = std::string::npos;
    for (size_t i = b.size() - 22; ; i--) {
        if (b[i] == 0x50 && b[i + 1] == 0x4B && b[i + 2] == 0x05 && b[i + 3] == 0x06) {
            eocd = i;
            break;
        }
        if (i == min_pos) break;
    }
    if (eocd == std::string::npos) return false;
    uint16_t total = rd16(b.data() + eocd + 10);
    uint32_t cd_size = rd32(b.data() + eocd + 12);
    uint32_t cd_off = rd32(b.data() + eocd + 16);
    if ((uint64_t)cd_off + cd_size > b.size()) return false;

    size_t pos = cd_off;
    for (uint16_t k = 0; k < total && pos + 46 <= b.size(); k++) {
        if (rd32(b.data() + pos) != 0x02014B50u) break;
        ZipEntry e;
        e.method = rd16(b.data() + pos + 10);
        e.comp_size = rd32(b.data() + pos + 20);
        e.uncomp_size = rd32(b.data() + pos + 24);
        uint16_t nlen = rd16(b.data() + pos + 28);
        uint16_t xlen = rd16(b.data() + pos + 30);
        uint16_t clen = rd16(b.data() + pos + 32);
        e.local_off = rd32(b.data() + pos + 42);
        if (pos + 46 + nlen > b.size()) break;
        e.name.assign((const char*)b.data() + pos + 46, nlen);
        entries.push_back(std::move(e));
        pos += 46u + nlen + xlen + clen;
    }
    return !entries.empty();
}

bool extract_zip_entry(const std::vector<uint8_t>& b, const ZipEntry& e, std::vector<uint8_t>& out) {
    out.clear();
    if ((size_t)e.local_off + 30 > b.size()) return false;
    if (rd32(b.data() + e.local_off) != 0x04034B50u) return false;
    uint16_t nlen = rd16(b.data() + e.local_off + 26);
    uint16_t xlen = rd16(b.data() + e.local_off + 28);
    size_t data_off = (size_t)e.local_off + 30u + nlen + xlen;
    if (data_off + e.comp_size > b.size()) return false;
    if (e.method == 0) {
        out.assign(b.data() + data_off, b.data() + data_off + e.comp_size);
        return true;
    }
    if (e.method == 8) {
        return deflate::inflate_raw(b.data() + data_off, e.comp_size, out);
    }
    return false;
}

std::string extract_xlsx_text(const std::vector<uint8_t>& b, const std::vector<ZipEntry>& entries) {
    std::vector<std::string> shared;
    for (const auto& e : entries) {
        if (lower_ascii(e.name) == "xl/sharedstrings.xml") {
            std::vector<uint8_t> raw;
            if (extract_zip_entry(b, e, raw)) {
                std::string xml((const char*)raw.data(), raw.size());
                size_t p = 0;
                while ((p = xml.find("<si", p)) != std::string::npos) {
                    size_t end = xml.find("</si>", p);
                    if (end == std::string::npos) break;
                    shared.push_back(strip_xml_to_text(xml.substr(p, end - p)));
                    p = end + 5;
                }
            }
            break;
        }
    }
    std::vector<const ZipEntry*> sheets;
    for (const auto& e : entries) {
        std::string lo = lower_ascii(e.name);
        if (lo.rfind("xl/worksheets/sheet", 0) == 0 && lo.size() > 4 &&
            lo.compare(lo.size() - 4, 4, ".xml") == 0) {
            sheets.push_back(&e);
        }
    }
    std::sort(sheets.begin(), sheets.end(),
              [](const ZipEntry* a, const ZipEntry* b) { return a->name < b->name; });
    std::string out;
    int sidx = 1;
    for (const ZipEntry* se : sheets) {
        std::vector<uint8_t> raw;
        if (!extract_zip_entry(b, *se, raw)) continue;
        std::string xml((const char*)raw.data(), raw.size());
        out += "--- Sheet " + std::to_string(sidx++) + " (" + se->name + ") ---\n";
        size_t rpos = 0;
        while ((rpos = xml.find("<row", rpos)) != std::string::npos) {
            size_t rend = xml.find("</row>", rpos);
            if (rend == std::string::npos) break;
            std::string row_xml = xml.substr(rpos, rend - rpos);
            std::string line;
            size_t cpos = 0;
            while ((cpos = row_xml.find("<c", cpos)) != std::string::npos) {
                if (cpos + 2 < row_xml.size() && row_xml[cpos + 2] != ' ' && row_xml[cpos + 2] != '>') {
                    cpos += 2;
                    continue;
                }
                size_t cend = row_xml.find("</c>", cpos);
                size_t ctag_end = row_xml.find('>', cpos);
                if (ctag_end == std::string::npos) break;
                if (row_xml[ctag_end - 1] == '/') { cpos = ctag_end + 1; continue; }
                if (cend == std::string::npos) break;
                std::string open_tag = row_xml.substr(cpos, ctag_end - cpos);
                std::string cell_body = row_xml.substr(ctag_end + 1, cend - ctag_end - 1);
                bool is_shared = (open_tag.find("t=\"s\"") != std::string::npos);
                std::string val;
                size_t vp = cell_body.find("<v>");
                if (vp != std::string::npos) {
                    size_t ve = cell_body.find("</v>", vp + 3);
                    if (ve != std::string::npos) {
                        val = xml_unescape(cell_body.substr(vp + 3, ve - vp - 3));
                        if (is_shared) {
                            size_t idx = (size_t)std::strtoull(val.c_str(), nullptr, 10);
                            if (idx < shared.size()) val = shared[idx];
                        }
                    }
                } else {
                    val = strip_xml_to_text(cell_body);
                }
                if (!line.empty()) line += '\t';
                line += val;
                cpos = cend + 4;
            }
            if (!line.empty()) out += line + "\n";
            rpos = rend + 6;
        }
    }
    return trim_ws(out);
}

std::string extract_zip_or_office_text(const std::vector<uint8_t>& b, std::string& kind_out,
                                       size_t max_chars) {
    std::vector<ZipEntry> entries;
    if (!parse_zip_directory(b, entries)) {
        kind_out = "ZIP (unreadable)";
        return {};
    }

    const ZipEntry* word_doc = nullptr;
    const ZipEntry* odf_content = nullptr;
    bool has_ppt = false, has_xls = false, has_epub = false;
    std::vector<const ZipEntry*> slides, epub_docs;

    for (const auto& e : entries) {
        const std::string lo = lower_ascii(e.name);
        if (lo == "word/document.xml") word_doc = &e;
        else if (lo == "content.xml") odf_content = &e;
        else if (lo.rfind("ppt/slides/slide", 0) == 0 && lo.size() > 4 &&
                 lo.compare(lo.size() - 4, 4, ".xml") == 0) {
            has_ppt = true;
            slides.push_back(&e);
        } else if (lo.rfind("xl/worksheets/sheet", 0) == 0) {
            has_xls = true;
        } else if (lo == "meta-inf/container.xml") {
            has_epub = true;
        } else if (lo.size() > 5 &&
                   (lo.compare(lo.size() - 6, 6, ".xhtml") == 0 ||
                    lo.compare(lo.size() - 5, 5, ".html") == 0 ||
                    lo.compare(lo.size() - 4, 4, ".htm") == 0)) {
            epub_docs.push_back(&e);
        }
    }

    if (word_doc) {
        kind_out = "DOCX";
        std::vector<uint8_t> raw;
        if (extract_zip_entry(b, *word_doc, raw)) {
            return strip_xml_to_text(std::string((const char*)raw.data(), raw.size()));
        }
        return {};
    }
    if (has_ppt) {
        kind_out = "PPTX";
        auto slide_num = [](const std::string& n) {
            int num = 0;
            for (char c : n) if (c >= '0' && c <= '9') num = num * 10 + (c - '0');
            return num;
        };
        std::sort(slides.begin(), slides.end(), [&](const ZipEntry* a, const ZipEntry* b) {
            return slide_num(a->name) < slide_num(b->name);
        });
        std::string out;
        int idx = 1;
        for (const ZipEntry* se : slides) {
            std::vector<uint8_t> raw;
            if (!extract_zip_entry(b, *se, raw)) continue;
            std::string txt = strip_xml_to_text(std::string((const char*)raw.data(), raw.size()));
            if (!txt.empty()) {
                out += "--- Slide " + std::to_string(idx++) + " ---\n" + txt + "\n";
            }
            if (out.size() >= max_chars) break;
        }
        return trim_ws(out);
    }
    if (has_xls) {
        kind_out = "XLSX";
        return extract_xlsx_text(b, entries);
    }
    if (odf_content) {
        kind_out = "ODF";
        std::vector<uint8_t> raw;
        if (extract_zip_entry(b, *odf_content, raw)) {
            return strip_xml_to_text(std::string((const char*)raw.data(), raw.size()));
        }
        return {};
    }
    if (has_epub && !epub_docs.empty()) {
        kind_out = "EPUB";
        std::sort(epub_docs.begin(), epub_docs.end(),
                  [](const ZipEntry* a, const ZipEntry* b) { return a->name < b->name; });
        std::string out;
        for (const ZipEntry* ee : epub_docs) {
            std::vector<uint8_t> raw;
            if (!extract_zip_entry(b, *ee, raw)) continue;
            std::string txt = strip_xml_to_text(std::string((const char*)raw.data(), raw.size()));
            if (!txt.empty()) out += txt + "\n\n";
            if (out.size() >= max_chars) break;
        }
        return trim_ws(out);
    }

    kind_out = "ZIP";
    std::string out = "Archive entries (" + std::to_string(entries.size()) + "):\n";
    for (size_t i = 0; i < entries.size() && i < 64; i++) {
        out += " - " + entries[i].name + " (" + format_bytes(entries[i].uncomp_size) + ")\n";
    }
    if (entries.size() > 64) {
        out += " - ... (" + std::to_string(entries.size() - 64) + " more entries)\n";
    }
    for (const auto& e : entries) {
        if (out.size() >= max_chars) break;
        if (e.name.empty() || e.name.back() == '/' || e.uncomp_size == 0 || e.uncomp_size > 256 * 1024)
            continue;
        std::vector<uint8_t> raw;
        if (!extract_zip_entry(b, e, raw)) continue;
        if (!looks_like_text_bytes(raw)) continue;
        std::string txt = bytes_to_utf8_text(raw);
        if (txt.empty()) continue;
        out += "\n--- " + e.name + " ---\n" + txt + "\n";
    }
    return trim_ws(out);
}

std::string parse_pdf_literal(const std::string& s, size_t& i) {
    std::string out;
    i++;
    int depth = 1;
    while (i < s.size() && depth > 0) {
        char c = s[i++];
        if (c == '\\' && i < s.size()) {
            char n = s[i++];
            if (n == 'n') out.push_back('\n');
            else if (n == 'r') out.push_back('\r');
            else if (n == 't') out.push_back('\t');
            else if (n == 'b') out.push_back('\b');
            else if (n == 'f') out.push_back('\f');
            else if (n == '\n' || n == '\r') {
                if (n == '\r' && i < s.size() && s[i] == '\n') i++;
            } else if (n >= '0' && n <= '7') {
                int oct = n - '0';
                for (int k = 0; k < 2 && i < s.size() && s[i] >= '0' && s[i] <= '7'; k++) {
                    oct = oct * 8 + (s[i++] - '0');
                }
                out.push_back((char)(oct & 0xFF));
            } else {
                out.push_back(n);
            }
        } else if (c == '(') {
            depth++;
            out.push_back(c);
        } else if (c == ')') {
            depth--;
            if (depth > 0) out.push_back(c);
        } else {
            out.push_back(c);
        }
    }
    return out;
}

void extract_pdf_stream_text(const std::string& content, std::string& out, size_t max_chars) {
    size_t pos = 0;
    while (pos < content.size() && out.size() < max_chars) {
        size_t bt = content.find("BT", pos);
        if (bt == std::string::npos) break;
        if (bt > 0 && std::isalnum((unsigned char)content[bt - 1])) { pos = bt + 2; continue; }
        if (bt + 2 < content.size() && std::isalnum((unsigned char)content[bt + 2])) { pos = bt + 2; continue; }
        size_t et = content.find("ET", bt + 2);
        if (et == std::string::npos) et = content.size();
        std::string blk = content.substr(bt + 2, et - bt - 2);
        size_t i = 0;
        std::string chunk;
        while (i < blk.size()) {
            if (blk[i] == '(') {
                chunk += parse_pdf_literal(blk, i);
            } else if (blk[i] == '<' && (i + 1 >= blk.size() || blk[i + 1] != '<')) {
                size_t end = blk.find('>', i + 1);
                if (end == std::string::npos) break;
                std::string hex;
                for (size_t k = i + 1; k < end; k++) {
                    if (hex_val(blk[k]) >= 0) hex.push_back(blk[k]);
                }
                if (hex.size() >= 4 && (hex.size() % 4 == 0) && hex[0] == '0' && hex[1] == '0') {
                    for (size_t k = 0; k + 3 < hex.size(); k += 4) {
                        uint32_t cp = (uint32_t)((hex_val(hex[k]) << 12) | (hex_val(hex[k + 1]) << 8) |
                                                 (hex_val(hex[k + 2]) << 4) | hex_val(hex[k + 3]));
                        append_utf8_cp(chunk, cp);
                    }
                } else {
                    for (size_t k = 0; k + 1 < hex.size(); k += 2) {
                        uint8_t ch = (uint8_t)((hex_val(hex[k]) << 4) | hex_val(hex[k + 1]));
                        if (ch >= 0x20 || ch == '\n' || ch == '\t') chunk.push_back((char)ch);
                    }
                }
                i = end + 1;
            } else if (i + 1 < blk.size() &&
                       ((blk[i] == 'T' && (blk[i + 1] == 'd' || blk[i + 1] == 'D' || blk[i + 1] == '*')))) {
                if (!chunk.empty() && chunk.back() != '\n' && chunk.back() != ' ') chunk.push_back('\n');
                i += 2;
            } else {
                i++;
            }
        }
        chunk = trim_ws(chunk);
        if (!chunk.empty()) {
            if (!out.empty()) out.push_back('\n');
            out += chunk;
        }
        pos = et + 2;
    }
}

std::string extract_pdf_text(const std::vector<uint8_t>& b, size_t max_chars) {
    std::string raw((const char*)b.data(), b.size());
    std::string out;
    size_t pos = 0;
    while (pos < raw.size() && out.size() < max_chars) {
        size_t s = raw.find("stream", pos);
        if (s == std::string::npos) break;
        size_t dict_start = (s > 512) ? (s - 512) : 0;
        std::string dict = raw.substr(dict_start, s - dict_start);
        size_t data_start = s + 6;
        if (data_start < raw.size() && raw[data_start] == '\r') data_start++;
        if (data_start < raw.size() && raw[data_start] == '\n') data_start++;
        size_t e = raw.find("endstream", data_start);
        if (e == std::string::npos) break;
        size_t data_end = e;
        while (data_end > data_start && (raw[data_end - 1] == '\n' || raw[data_end - 1] == '\r'))
            data_end--;

        const bool flate = (dict.find("/FlateDecode") != std::string::npos);
        const bool is_img = (dict.find("/Subtype /Image") != std::string::npos ||
                             dict.find("/Subtype/Image") != std::string::npos);
        if (!is_img && data_end > data_start) {
            if (flate) {
                std::vector<uint8_t> dec;
                if (deflate::inflate_zlib(b.data() + data_start, data_end - data_start, dec)) {
                    std::string sdec((const char*)dec.data(), dec.size());
                    extract_pdf_stream_text(sdec, out, max_chars);
                }
            } else {
                extract_pdf_stream_text(raw.substr(data_start, data_end - data_start), out, max_chars);
            }
        }
        pos = e + 9;
    }
    return trim_ws(out);
}

// ---- Video frame extraction (Windows Media Foundation + ffmpeg CLI fallback) ----

struct VideoFrame {
    ImageInput img;
    double time_sec = 0.0;
};

struct TempFileGuard {
    fs::path path;
    bool owned = false;
    ~TempFileGuard() {
        if (owned && !path.empty()) {
            std::error_code ec;
            fs::remove(path, ec);
        }
    }
};

struct TempDirGuard {
    fs::path path;
    ~TempDirGuard() {
        if (!path.empty()) {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    }
};

static std::atomic<uint64_t> g_tmp_seq{1};

bool ensure_video_on_disk(const LoadedPayload& p, TempFileGuard& guard, std::string& err) {
    if (!p.local_path.empty()) {
        std::error_code ec;
        fs::path lp = u8_fs_path(p.local_path);
        if (fs::exists(lp, ec)) {
            guard.path = lp;
            guard.owned = false;
            return true;
        }
    }
    std::string ext = file_ext_lower(p.filename.empty() ? p.source_label : p.filename);
    if (ext.empty()) {
        std::string ml = lower_ascii(p.mime);
        if (ml.find("webm") != std::string::npos) ext = ".webm";
        else if (ml.find("matroska") != std::string::npos) ext = ".mkv";
        else if (ml.find("quicktime") != std::string::npos) ext = ".mov";
        else if (ml.find("avi") != std::string::npos) ext = ".avi";
        else ext = ".mp4";
    }
    const uint64_t seq = g_tmp_seq.fetch_add(1, std::memory_order_relaxed);
    fs::path dir = u8_fs_path(plat::temp_dir());
    std::error_code ec;
    fs::create_directories(dir, ec);
    guard.path = dir / ("aultrai_vid_" + std::to_string(seq) + ext);
    guard.owned = true;
    std::ofstream f(guard.path, std::ios::binary);
    if (!f) {
        err = "cannot create temporary video file";
        return false;
    }
    f.write(reinterpret_cast<const char*>(p.bytes.data()), (std::streamsize)p.bytes.size());
    if (!f) {
        err = "failed writing temporary video file";
        return false;
    }
    return true;
}

#ifdef _WIN32
template <typename T>
struct ComPtr {
    T* ptr = nullptr;
    ~ComPtr() { reset(); }
    void reset() {
        if (ptr) { ptr->Release(); ptr = nullptr; }
    }
    T** put() { reset(); return &ptr; }
    T* operator->() const { return ptr; }
    explicit operator bool() const { return ptr != nullptr; }
};

bool decode_video_windows_mf(const fs::path& video_path, int target_frames,
                             std::vector<VideoFrame>& frames, double& duration_sec,
                             std::string& err) {
    frames.clear();
    duration_sec = 0.0;
    const HRESULT co_hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    const bool need_co_uninit = SUCCEEDED(co_hr);
    struct CoGuard {
        bool on;
        ~CoGuard() { if (on) CoUninitialize(); }
    } co_guard{need_co_uninit};

    const HRESULT mf_hr = MFStartup(MF_VERSION, MFSTARTUP_LITE);
    if (FAILED(mf_hr)) {
        err = "Media Foundation startup failed";
        return false;
    }
    struct MfGuard {
        ~MfGuard() { MFShutdown(); }
    } mf_guard;

    ComPtr<IMFAttributes> attrs;
    if (FAILED(MFCreateAttributes(attrs.put(), 1))) {
        err = "MFCreateAttributes failed";
        return false;
    }
    attrs->SetUINT32(MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING, TRUE);

    ComPtr<IMFSourceReader> reader;
    const std::wstring wpath = video_path.wstring();
    HRESULT hr = MFCreateSourceReaderFromURL(wpath.c_str(), attrs.ptr, reader.put());
    if (FAILED(hr)) {
        err = "Media Foundation could not open video container";
        return false;
    }

    reader->SetStreamSelection((DWORD)MF_SOURCE_READER_ALL_STREAMS, FALSE);
    hr = reader->SetStreamSelection((DWORD)MF_SOURCE_READER_FIRST_VIDEO_STREAM, TRUE);
    if (FAILED(hr)) {
        err = "no video stream found";
        return false;
    }

    ComPtr<IMFMediaType> out_type;
    if (FAILED(MFCreateMediaType(out_type.put()))) {
        err = "MFCreateMediaType failed";
        return false;
    }
    out_type->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video);
    out_type->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_RGB32);
    hr = reader->SetCurrentMediaType((DWORD)MF_SOURCE_READER_FIRST_VIDEO_STREAM, nullptr, out_type.ptr);
    if (FAILED(hr)) {
        err = "Media Foundation could not negotiate RGB32 output";
        return false;
    }

    ComPtr<IMFMediaType> cur_type;
    hr = reader->GetCurrentMediaType((DWORD)MF_SOURCE_READER_FIRST_VIDEO_STREAM, cur_type.put());
    if (FAILED(hr)) {
        err = "failed to query decoded video format";
        return false;
    }
    UINT32 w = 0, h = 0;
    if (FAILED(MFGetAttributeSize(cur_type.ptr, MF_MT_FRAME_SIZE, &w, &h)) || w == 0 || h == 0) {
        err = "invalid video frame dimensions";
        return false;
    }
    LONG default_stride = (LONG)(w * 4);
    UINT32 stride_u32 = 0;
    if (SUCCEEDED(cur_type->GetUINT32(MF_MT_DEFAULT_STRIDE, &stride_u32))) {
        default_stride = (LONG)stride_u32;
    }

    LONGLONG dur_100ns = 0;
    PROPVARIANT pvar;
    PropVariantInit(&pvar);
    if (SUCCEEDED(reader->GetPresentationAttribute((DWORD)MF_SOURCE_READER_MEDIASOURCE,
                                                   MF_PD_DURATION, &pvar))) {
        if (pvar.vt == VT_UI8) dur_100ns = (LONGLONG)pvar.uhVal.QuadPart;
        else if (pvar.vt == VT_I8) dur_100ns = pvar.hVal.QuadPart;
    }
    PropVariantClear(&pvar);
    if (dur_100ns > 0) duration_sec = (double)dur_100ns / 1e7;

    auto extract_sample = [&](IMFSample* sample, LONGLONG ts_100ns) -> bool {
        ComPtr<IMFMediaBuffer> buf;
        if (FAILED(sample->ConvertToContiguousBuffer(buf.put()))) return false;
        BYTE* raw_ptr = nullptr;
        LONG pitch = default_stride;
        DWORD cur_len = 0;
        ComPtr<IMF2DBuffer> buf2d;
        bool locked_2d = false;
        if (SUCCEEDED(buf->QueryInterface(IID_PPV_ARGS(buf2d.put()))) &&
            SUCCEEDED(buf2d->Lock2D(&raw_ptr, &pitch))) {
            locked_2d = true;
        } else {
            if (FAILED(buf->Lock(&raw_ptr, nullptr, &cur_len))) return false;
        }
        const LONG abs_pitch = pitch < 0 ? -pitch : pitch;
        if ((DWORD)abs_pitch < w * 4) {
            if (locked_2d) buf2d->Unlock2D();
            else buf->Unlock();
            return false;
        }
        VideoFrame vf;
        vf.time_sec = ts_100ns > 0 ? (double)ts_100ns / 1e7 : 0.0;
        vf.img.width = (int)w;
        vf.img.height = (int)h;
        vf.img.rgb.resize((size_t)w * (size_t)h * 3);
        for (UINT32 y = 0; y < h; y++) {
            const BYTE* row = nullptr;
            if (locked_2d) {
                row = raw_ptr + (ptrdiff_t)y * (ptrdiff_t)pitch;
            } else if (pitch < 0) {
                row = raw_ptr + (size_t)(h - 1 - y) * (size_t)abs_pitch;
            } else {
                row = raw_ptr + (size_t)y * (size_t)abs_pitch;
            }
            uint8_t* dst = vf.img.rgb.data() + (size_t)y * (size_t)w * 3;
            for (UINT32 x = 0; x < w; x++) {
                dst[x * 3 + 0] = row[x * 4 + 2];
                dst[x * 3 + 1] = row[x * 4 + 1];
                dst[x * 3 + 2] = row[x * 4 + 0];
            }
        }
        if (locked_2d) buf2d->Unlock2D();
        else buf->Unlock();

        downscale_rgb_if_large(vf.img, 1280);
        frames.push_back(std::move(vf));
        return true;
    };

    const int want = std::max(1, target_frames);
    if (dur_100ns > 0) {
        for (int i = 0; i < want; i++) {
            const LONGLONG target_ts =
                (want == 1) ? (dur_100ns / 2)
                            : (LONGLONG)((double)dur_100ns * ((double)i + 0.5) / (double)want);
            PROPVARIANT pos;
            PropVariantInit(&pos);
            pos.vt = VT_I8;
            pos.hVal.QuadPart = target_ts;
            const HRESULT seek_hr = reader->SetCurrentPosition(GUID_NULL, pos);
            PropVariantClear(&pos);
            if (FAILED(seek_hr) && i > 0) break;

            for (int tries = 0; tries < 64; tries++) {
                DWORD stream_idx = 0, flags = 0;
                LONGLONG ts = 0;
                ComPtr<IMFSample> sample;
                hr = reader->ReadSample((DWORD)MF_SOURCE_READER_FIRST_VIDEO_STREAM, 0,
                                        &stream_idx, &flags, &ts, sample.put());
                if (FAILED(hr) || (flags & MF_SOURCE_READERF_ENDOFSTREAM)) break;
                if (!sample) continue;
                if (ts + 250000ll < target_ts && tries < 48) continue;
                extract_sample(sample.ptr, ts > 0 ? ts : target_ts);
                break;
            }
        }
    }

    if (frames.empty()) {
        std::vector<VideoFrame> seq;
        for (int k = 0; k < 240; k++) {
            DWORD stream_idx = 0, flags = 0;
            LONGLONG ts = 0;
            ComPtr<IMFSample> sample;
            hr = reader->ReadSample((DWORD)MF_SOURCE_READER_FIRST_VIDEO_STREAM, 0,
                                    &stream_idx, &flags, &ts, sample.put());
            if (FAILED(hr) || (flags & MF_SOURCE_READERF_ENDOFSTREAM)) break;
            if (!sample) continue;
            if (k % 5 == 0 || (int)seq.size() < want) {
                extract_sample(sample.ptr, ts);
                if (!frames.empty()) {
                    seq.push_back(std::move(frames.back()));
                    frames.pop_back();
                }
            }
        }
        if ((int)seq.size() <= want) {
            frames = std::move(seq);
        } else {
            for (int i = 0; i < want; i++) {
                size_t idx = (size_t)i * (seq.size() - 1) / (size_t)std::max(1, want - 1);
                frames.push_back(std::move(seq[idx]));
            }
        }
    }

    if (frames.empty()) {
        err = "Media Foundation decoded 0 frames";
        return false;
    }
    return true;
}
#endif

bool decode_video_ffmpeg_cli(const fs::path& video_path, int target_frames,
                             std::vector<VideoFrame>& frames, double& duration_sec,
                             std::string& err) {
    frames.clear();
    duration_sec = 0.0;
    const int want = std::max(1, target_frames);
    const uint64_t seq = g_tmp_seq.fetch_add(1, std::memory_order_relaxed);
    TempDirGuard tdir;
    tdir.path = u8_fs_path(plat::temp_dir()) / ("aultrai_vframes_" + std::to_string(seq));
    std::error_code ec;
    fs::create_directories(tdir.path, ec);
    const fs::path out_pat = tdir.path / "f_%03d.ppm";

    bool ok_exec = false;
#ifdef _WIN32
    std::wstring cmd = L"ffmpeg -hide_banner -loglevel error -y -i \"" + video_path.wstring() +
                       L"\" -vf \"fps=1,scale='min(1024,iw)':-2\" -frames:v " +
                       std::to_wstring(want) + L" \"" + out_pat.wstring() + L"\"";
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    std::vector<wchar_t> buf(cmd.begin(), cmd.end());
    buf.push_back(0);
    if (CreateProcessW(nullptr, buf.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW,
                       nullptr, nullptr, &si, &pi)) {
        const DWORD wr = WaitForSingleObject(pi.hProcess, 30000);
        DWORD exit_code = 1;
        if (wr == WAIT_OBJECT_0) {
            GetExitCodeProcess(pi.hProcess, &exit_code);
            ok_exec = (exit_code == 0);
        } else {
            TerminateProcess(pi.hProcess, 1);
        }
        CloseHandle(pi.hProcess);
        CloseHandle(pi.hThread);
    }
#else
    auto sh_quote = [](const std::string& s) {
        std::string r = "'";
        for (char c : s) {
            if (c == '\'') r += "'\\''";
            else r.push_back(c);
        }
        r.push_back('\'');
        return r;
    };
    std::string cmd = "ffmpeg -hide_banner -loglevel error -y -i " + sh_quote(video_path.string()) +
                      " -vf \"fps=1,scale='min(1024,iw)':-2\" -frames:v " + std::to_string(want) +
                      " " + sh_quote(out_pat.string()) + " >/dev/null 2>&1";
    ok_exec = (std::system(cmd.c_str()) == 0);
#endif

    if (!ok_exec) {
        err = "ffmpeg fallback unavailable or failed";
        return false;
    }

    std::vector<fs::path> ppm_files;
    for (auto& de : fs::directory_iterator(tdir.path, ec)) {
        if (de.is_regular_file() && lower_ascii(de.path().extension().string()) == ".ppm") {
            ppm_files.push_back(de.path());
        }
    }
    std::sort(ppm_files.begin(), ppm_files.end());
    for (size_t i = 0; i < ppm_files.size() && (int)frames.size() < want; i++) {
        std::vector<uint8_t> raw;
        std::string rerr;
        if (!read_local_file_bytes(ppm_files[i].string(), 32 * 1024 * 1024, raw, rerr)) continue;
        VideoFrame vf;
        vf.time_sec = (double)i;
        if (decode_pnm_rgb(raw.data(), raw.size(), vf.img.rgb, vf.img.width, vf.img.height)) {
            downscale_rgb_if_large(vf.img, 1280);
            frames.push_back(std::move(vf));
        }
    }
    if (frames.empty()) {
        err = "ffmpeg produced 0 frames";
        return false;
    }
    return true;
}

bool decode_video_frames(const LoadedPayload& payload, int target_frames,
                         std::vector<VideoFrame>& frames, double& duration_sec,
                         std::string& err) {
    TempFileGuard guard;
    if (!ensure_video_on_disk(payload, guard, err)) return false;

#ifdef _WIN32
    std::string mf_err;
    if (decode_video_windows_mf(guard.path, target_frames, frames, duration_sec, mf_err)) {
        return true;
    }
    std::string ff_err;
    if (decode_video_ffmpeg_cli(guard.path, target_frames, frames, duration_sec, ff_err)) {
        return true;
    }
    err = "video decode failed (" + mf_err + "; " + ff_err + ")";
    return false;
#else
    return decode_video_ffmpeg_cli(guard.path, target_frames, frames, duration_sec, err);
#endif
}

// ---- Text / file formatting helpers ----

std::string clip_text_budget(const std::string& txt, size_t max_chars) {
    if (txt.size() <= max_chars) return txt;
    return txt.substr(0, max_chars) + "\n[... truncated at " + std::to_string(max_chars) +
           " chars of " + std::to_string(txt.size()) + " total ...]";
}

std::string format_file_block(const std::string& label, const std::string& kind,
                              uint64_t bytes_size, const std::string& body) {
    return "\n[Attached " + kind + ": " + label + " (" + format_bytes(bytes_size) + ")]\n" +
           body + "\n[/Attached " + kind + "]\n";
}

std::string format_binary_note(const LoadedPayload& p, const std::string& fmt_label,
                               const char* kind_name) {
    char hash_buf[24];
    std::snprintf(hash_buf, sizeof(hash_buf), "%016llx",
                  (unsigned long long)fnv1a_64(p.bytes.data(), p.bytes.size()));
    std::string note = "\n[Attached " + std::string(kind_name) + ": " +
                       (p.filename.empty() ? p.source_label : p.filename) +
                       " | type=" + fmt_label +
                       " | size=" + format_bytes(p.bytes.size()) +
                       " | fnv1a=" + hash_buf;
    if (!p.local_path.empty()) note += " | path=" + p.local_path;
    note += "]\n";
    return note;
}

bool is_visual_part_type(const std::string& t) {
    return t == "image" || t == "input_image" || t == "image_url" ||
           t == "video" || t == "input_video" || t == "video_url";
}

bool is_media_or_file_part_type(const std::string& t) {
    return is_visual_part_type(t) ||
           t == "audio" || t == "input_audio" || t == "audio_url" ||
           t == "file" || t == "input_file" || t == "document" || t == "attachment";
}

} // namespace

// ---- Public API ----

bool decode_data_url(const std::string& url, std::vector<uint8_t>& bytes, std::string& err) {
    std::string mime;
    return decode_data_url_with_mime(url, bytes, mime, err);
}

bool collect_images(const std::vector<ChatMsg>& msgs, std::vector<ImageInput>& out,
                    std::string& err) {
    out.clear();
    for (const ChatMsg& m : msgs) {
        for (const ChatPart& p : m.parts) {
            if (p.type != "image" && p.type != "input_image" && p.type != "image_url") continue;
            LoadedPayload payload;
            if (!load_media_payload(p.image_url, parse_part_meta(p.text), payload, err))
                return false;
            ImageInput img;
            if (!decode_any_image_rgb(payload.bytes.data(), payload.bytes.size(), img, err))
                return false;
            out.push_back(std::move(img));
        }
    }
    return true;
}

bool prepare_chat_media_and_files(std::vector<ChatMsg>& msgs, const ModelCaps& caps,
                                  std::vector<ImageInput>& images, std::string& err,
                                  MediaPrepSummary* summary) {
    images.clear();
    err.clear();
    MediaPrepSummary local_sum;
    const size_t max_file_chars = env_size_clamped("AULTRAI_MAX_FILE_CHARS", 32768, 1024, 512 * 1024);

    bool any_non_text = false;
    for (const auto& cm : msgs) {
        for (const auto& cp : cm.parts) {
            if (is_media_or_file_part_type(cp.type)) {
                any_non_text = true;
                break;
            }
        }
        if (any_non_text) break;
    }
    if (!any_non_text) {
        if (summary) *summary = local_sum;
        return true;
    }

    struct VisualSlot {
        size_t msg_idx = 0;
        size_t part_idx = 0;
        ImageInput img;
        std::string label;
        bool kept = true;
    };
    std::vector<VisualSlot> visual_slots;

    for (size_t mi = 0; mi < msgs.size(); mi++) {
        ChatMsg& cm = msgs[mi];
        if (cm.parts.empty()) continue;

        const bool role_allows_visual =
            (cm.role == "user") || (cm.role == "tool" && caps.tool_images);

        std::vector<ChatPart> resolved;
        resolved.reserve(cm.parts.size());

        auto push_text = [&](std::string txt) {
            ChatPart tp;
            tp.type = "text";
            tp.text = std::move(txt);
            resolved.push_back(std::move(tp));
        };

        for (const ChatPart& cp : cm.parts) {
            if (cp.type.empty() || cp.type == "text" || cp.type == "input_text" ||
                cp.type == "output_text") {
                ChatPart tp;
                tp.type = "text";
                tp.text = cp.text;
                resolved.push_back(std::move(tp));
                continue;
            }

            const PartMeta meta = parse_part_meta(cp.text);
            LoadedPayload payload;
            std::string lerr;
            if (!load_media_payload(cp.image_url, meta, payload, lerr)) {
                if (caps.strict_media) {
                    err = lerr;
                    return false;
                }
                local_sum.fallback_notes++;
                push_text("\n[Attachment unavailable: " +
                          (meta.filename.empty() ? cp.type : meta.filename) + " (" + lerr + ")]\n");
                continue;
            }

            std::string fmt_label;
            const MediaKind kind = detect_media_kind(cp.type, payload, fmt_label);
            const std::string display_name =
                !payload.filename.empty() ? payload.filename : payload.source_label;

            if (kind == MediaKind::Image) {
                if (caps.vision && role_allows_visual) {
                    ImageInput img;
                    std::string derr;
                    if (!decode_any_image_rgb(payload.bytes.data(), payload.bytes.size(), img, derr)) {
                        if (caps.strict_media) {
                            err = derr;
                            return false;
                        }
                        local_sum.fallback_notes++;
                        push_text("\n[Image could not be decoded: " + display_name + " (" + derr + ")]\n");
                        continue;
                    }
                    ChatPart ip;
                    ip.type = "image_url";
                    ip.image_url = cp.image_url;
                    const size_t pidx = resolved.size();
                    resolved.push_back(std::move(ip));
                    visual_slots.push_back({mi, pidx, std::move(img), display_name, true});
                    local_sum.images_encoded++;
                } else {
                    if (caps.strict_media) {
                        err = "this model (" + caps.arch + ") has no vision projector loaded";
                        return false;
                    }
                    std::string dim_info;
                    ImageInput probe;
                    std::string perr;
                    if (decode_any_image_rgb(payload.bytes.data(), payload.bytes.size(), probe, perr)) {
                        dim_info = ", " + std::to_string(probe.width) + "x" + std::to_string(probe.height);
                    }
                    local_sum.fallback_notes++;
                    push_text("\n[Image attachment omitted: active model '" + caps.arch +
                              "' has no vision projector loaded | " + display_name +
                              " (" + fmt_label + dim_info + ", " + format_bytes(payload.bytes.size()) +
                              ")]\n");
                }
            } else if (kind == MediaKind::Video) {
                if (caps.video && caps.vision && role_allows_visual) {
                    int want = caps.default_video_frames > 0 ? caps.default_video_frames : 8;
                    if (meta.max_frames_hint > 0) {
                        want = std::clamp(meta.max_frames_hint, 1,
                                          std::max(1, caps.max_video_frames));
                    }
                    std::vector<VideoFrame> vframes;
                    double dur_s = 0.0;
                    std::string verr;
                    if (!decode_video_frames(payload, want, vframes, dur_s, verr)) {
                        if (caps.strict_media) {
                            err = verr;
                            return false;
                        }
                        local_sum.fallback_notes++;
                        push_text("\n[Video attachment could not be decoded: " + display_name +
                                  " (" + fmt_label + ", " + format_bytes(payload.bytes.size()) +
                                  ") — " + verr + "]\n");
                        continue;
                    }
                    local_sum.videos_decoded++;
                    std::string hdr = "\n[Video: " + display_name + " (" + fmt_label + ", " +
                                      std::to_string(vframes.size()) + " sampled frames";
                    if (dur_s > 0.05) hdr += ", duration " + format_timestamp(dur_s);
                    hdr += ")]\n";
                    push_text(std::move(hdr));
                    for (size_t fi = 0; fi < vframes.size(); fi++) {
                        push_text("[Frame " + std::to_string(fi + 1) + "/" +
                                  std::to_string(vframes.size()) + " @ " +
                                  format_timestamp(vframes[fi].time_sec) + "]\n");
                        ChatPart ip;
                        ip.type = "image_url";
                        const size_t pidx = resolved.size();
                        resolved.push_back(std::move(ip));
                        visual_slots.push_back({mi, pidx, std::move(vframes[fi].img),
                                                display_name + " frame " + std::to_string(fi + 1),
                                                true});
                        local_sum.video_frames_encoded++;
                    }
                    push_text("[/Video]\n");
                } else {
                    if (caps.strict_media) {
                        err = "this model (" + caps.arch + ") does not support video input";
                        return false;
                    }
                    local_sum.fallback_notes++;
                    push_text("\n[Video attachment omitted: active model '" + caps.arch +
                              "' has no active video/vision projector | " + display_name +
                              " (" + fmt_label + ", " + format_bytes(payload.bytes.size()) + ")]\n");
                }
            } else if (kind == MediaKind::Pdf) {
                std::string txt = extract_pdf_text(payload.bytes, max_file_chars);
                if (!txt.empty()) {
                    local_sum.files_extracted++;
                    push_text(format_file_block(display_name, "PDF", payload.bytes.size(),
                                                clip_text_budget(txt, max_file_chars)));
                } else {
                    local_sum.fallback_notes++;
                    push_text("\n[Attached PDF: " + display_name + " (" +
                              format_bytes(payload.bytes.size()) +
                              ") — no extractable text layer found (possibly scanned PDF)]\n");
                }
            } else if (kind == MediaKind::ZipArchive) {
                std::string zkind = "ZIP";
                std::string txt = extract_zip_or_office_text(payload.bytes, zkind, max_file_chars);
                if (!txt.empty()) {
                    local_sum.files_extracted++;
                    push_text(format_file_block(display_name, zkind, payload.bytes.size(),
                                                clip_text_budget(txt, max_file_chars)));
                } else {
                    local_sum.fallback_notes++;
                    push_text(format_binary_note(payload, zkind, "archive"));
                }
            } else if (kind == MediaKind::Text) {
                std::string txt = bytes_to_utf8_text(payload.bytes);
                local_sum.files_extracted++;
                push_text(format_file_block(display_name, fmt_label, payload.bytes.size(),
                                            clip_text_budget(txt, max_file_chars)));
            } else if (kind == MediaKind::Audio) {
                if (caps.strict_media && !caps.audio) {
                    err = "this model (" + caps.arch + ") does not have an audio encoder loaded";
                    return false;
                }
                local_sum.fallback_notes++;
                push_text(format_binary_note(payload, fmt_label, "audio (no native audio encoder)"));
            } else {
                local_sum.fallback_notes++;
                push_text(format_binary_note(payload, fmt_label, "binary file"));
            }
        }
        cm.parts.swap(resolved);
    }

    if (caps.max_images > 0 && (int)visual_slots.size() > caps.max_images) {
        const size_t drop = visual_slots.size() - (size_t)caps.max_images;
        for (size_t i = 0; i < drop; i++) {
            visual_slots[i].kept = false;
            ChatPart& p = msgs[visual_slots[i].msg_idx].parts[visual_slots[i].part_idx];
            p.type = "text";
            p.image_url.clear();
            p.text = "[Earlier visual frame omitted to stay within max_images=" +
                     std::to_string(caps.max_images) + ": " + visual_slots[i].label + "]";
            local_sum.fallback_notes++;
        }
    }

    images.reserve(visual_slots.size());
    for (auto& slot : visual_slots) {
        if (slot.kept) images.push_back(std::move(slot.img));
    }

    const bool qwen4_family = (caps.family == "qwen4");
    const bool keep_parts_model =
        (caps.family == "muse-glimmer" || caps.family == "inkling2" ||
         caps.family == "gemma4" || qwen4_family);

    for (auto& cm : msgs) {
        if (cm.parts.empty()) continue;

        bool has_active_img = false;
        std::string flat;
        for (const auto& p : cm.parts) {
            if (p.type == "image_url") {
                has_active_img = true;
                if (qwen4_family && cm.role == "tool" && !caps.image_placeholder.empty()) {
                    flat += caps.image_placeholder;
                }
            } else {
                flat += p.text;
            }
        }
        cm.content = flat;

        if (!has_active_img && !keep_parts_model) {
            cm.parts.clear();
        } else if (qwen4_family && cm.role == "tool") {
            cm.parts.clear();
        }
    }

    if (local_sum.images_encoded || local_sum.videos_decoded || local_sum.files_extracted ||
        local_sum.fallback_notes) {
        logi("[media] arch=%s imgs=%d videos=%d(frames=%d) files=%d fallbacks=%d active_vit=%zu",
             caps.arch.c_str(), local_sum.images_encoded, local_sum.videos_decoded,
             local_sum.video_frames_encoded, local_sum.files_extracted,
             local_sum.fallback_notes, images.size());
    }

    if (summary) *summary = local_sum;
    return true;
}

} // namespace aul
