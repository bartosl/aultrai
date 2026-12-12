#include "server/image_input.h"
#include "platform.h"
#include <cstring>

namespace aul {

bool decode_data_url(const std::string& url, std::vector<uint8_t>& bytes, std::string& err) {
    bytes.clear();
    if (url.rfind("data:", 0) != 0) {
        err = "image_url must be a base64 data: URL";
        return false;
    }
    const size_t comma = url.find(',');
    if (comma == std::string::npos) {
        err = "image_url must be a base64 data: URL";
        return false;
    }
    const std::string meta = url.substr(0, comma);
    if (meta.find(";base64") == std::string::npos) {
        err = "image_url must be base64 encoded";
        return false;
    }
    static int8_t tab[256];
    static bool init = false;
    if (!init) {
        memset(tab, -1, sizeof tab);
        const char* a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int i = 0; i < 64; i++) tab[(uint8_t)a[i]] = (int8_t)i;
        init = true;
    }
    uint32_t acc = 0;
    int bits = 0;
    for (size_t i = comma + 1; i < url.size(); i++) {
        const uint8_t c = (uint8_t)url[i];
        if (c == '=' || c == ' ' || c == '\n' || c == '\r' || c == '\t') continue;
        if (tab[c] < 0) {
            err = "invalid base64 in image_url";
            return false;
        }
        acc = (acc << 6) | (uint32_t)tab[c];
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            bytes.push_back((uint8_t)((acc >> bits) & 0xff));
        }
    }
    if (bytes.empty()) {
        err = "empty image payload";
        return false;
    }
    return true;
}

bool collect_images(const std::vector<ChatMsg>& msgs, std::vector<ImageInput>& out,
                    std::string& err) {
    out.clear();
    for (const ChatMsg& m : msgs) {
        for (const ChatPart& p : m.parts) {
            if (p.type != "image" && p.type != "input_image" && p.type != "image_url") continue;
            std::vector<uint8_t> bytes;
            if (!decode_data_url(p.image_url, bytes, err)) return false;
            ImageInput img;
            if (!plat::decode_image_rgb(bytes.data(), bytes.size(), img.rgb, img.width, img.height,
                                        err))
                return false;
            out.push_back(std::move(img));
        }
    }
    return true;
}

} // namespace aul
