#include "server/model_caps.h"
#include "model.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace aul {

namespace {

int env_int_clamped(const char* name, int fallback, int lo, int hi) {
    const char* v = std::getenv(name);
    if (!v || !*v) return fallback;
    char* end = nullptr;
    long n = std::strtol(v, &end, 10);
    if (end == v) return fallback;
    if (n < lo) return lo;
    if (n > hi) return hi;
    return (int)n;
}

bool env_flag_on(const char* name, bool fallback = false) {
    const char* v = std::getenv(name);
    if (!v || !*v) return fallback;
    if (std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 || std::strcmp(v, "off") == 0)
        return false;
    return true;
}

std::string lower_ascii(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    }
    return s;
}

} // namespace

ModelCaps model_caps_for_arch(const std::string& arch_raw, bool vision_ready,
                              int vision_tokens, bool reasoning_hint) {
    ModelCaps c;
    c.arch = arch_raw;
    const std::string a = lower_ascii(arch_raw);
    c.files = true;
    c.tools = true;
    c.audio = false;
    c.strict_media = env_flag_on("AULTRAI_STRICT_MEDIA", false);
    c.tokens_per_image = vision_ready ? vision_tokens : 0;

    if (a == "muse-glimmer" || a == "muse-glimmer-1.5" || a == "muse") {
        c.family = "muse-glimmer";
        c.vision_arch = true;
        c.vision = vision_ready;
        c.video = vision_ready;
        c.reasoning = true;
        c.tool_images = vision_ready;
        c.image_placeholder = "<|patch|>";
        if (vision_ready) {
            c.max_images = 24;
            c.default_video_frames = 8;
            c.max_video_frames = 16;
        }
    } else if (a == "qwen4exp" || a == "qwen3vl" || a == "qwen4") {
        c.family = "qwen4";
        c.vision_arch = true;
        c.vision = vision_ready;
        c.video = vision_ready;
        c.reasoning = true;
        c.tool_images = vision_ready;
        c.image_placeholder = "<|vision_start|><|image_pad|><|vision_end|>";
        if (vision_ready) {
            c.max_images = 16;
            c.default_video_frames = 6;
            c.max_video_frames = 12;
        }
    } else if (a == "minicpm5_2b" || a == "minicpm5") {
        c.family = "minicpm5";
        c.reasoning = true;
    } else if (a == "qwen35" || a == "qwen35moe" || a == "qwen3next") {
        c.family = "qwen35";
        c.reasoning = true;
    } else if (a == "qwen2") {
        c.family = "qwen2";
        c.reasoning = reasoning_hint;
    } else if (a == "inkling2_loop" || a == "inkling") {
        c.family = "inkling2";
        c.reasoning = true;
    } else if (a == "deepseek41" || a == "ds41") {
        c.family = "deepseek41";
        c.reasoning = true;
    } else if (a == "gemma4") {
        c.family = "gemma4";
        c.reasoning = true;
    } else if (a == "granite") {
        c.family = "granite";
        c.reasoning = reasoning_hint;
    } else if (a == "lfm2") {
        c.family = "lfm2";
        c.reasoning = reasoning_hint;
    } else {
        c.family = a.empty() ? "generic" : a;
        c.reasoning = reasoning_hint;
    }

    if (c.vision) {
        c.max_images = env_int_clamped("AULTRAI_MAX_IMAGES", c.max_images, 1, 64);
    }
    if (c.video) {
        const int def_f = env_int_clamped("AULTRAI_VIDEO_MAX_FRAMES", c.default_video_frames, 1, 32);
        c.default_video_frames = std::min(def_f, c.max_images);
        c.max_video_frames = std::min(std::max(c.max_video_frames, c.default_video_frames),
                                      c.max_images);
    }
    return c;
}

namespace {
template <typename Eng>
int engine_vision_tokens_compat(const Eng& eng) {
    if constexpr (requires { eng.vision_tokens(); }) {
        return eng.vision_tokens();
    } else {
        return 0;
    }
}
} // namespace

ModelCaps model_caps_for_engine(const Engine& engine) {
    const bool r_hint = engine.tok.qwen35_template || engine.tok.muse || engine.tok.inkling ||
                        engine.tok.minicpm5 || engine.tok.ds41 || engine.tok.r1_qwen_template;
    const int vtoks = engine_vision_tokens_compat(engine);
    ModelCaps c = model_caps_for_arch(engine.arch(), engine.vision_ready(), vtoks, r_hint);
    if (engine.tok.muse && c.family != "muse-glimmer") {
        c = model_caps_for_arch("muse-glimmer", engine.vision_ready(), vtoks, true);
    }
    return c;
}

std::string model_caps_json(const ModelCaps& c) {
    std::string s = "{";
    s += "\"vision\":";
    s += c.vision ? "true" : "false";
    s += ",\"video\":";
    s += c.video ? "true" : "false";
    s += ",\"audio\":";
    s += c.audio ? "true" : "false";
    s += ",\"files\":";
    s += c.files ? "true" : "false";
    s += ",\"tools\":";
    s += c.tools ? "true" : "false";
    s += ",\"reasoning\":";
    s += c.reasoning ? "true" : "false";
    s += ",\"tool_images\":";
    s += c.tool_images ? "true" : "false";
    s += ",\"max_images\":" + std::to_string(c.max_images);
    s += ",\"max_video_frames\":" + std::to_string(c.max_video_frames);
    s += ",\"supported_inputs\":[\"text\",\"file\"";
    if (c.vision) s += ",\"image\"";
    if (c.video) s += ",\"video\"";
    if (c.audio) s += ",\"audio\"";
    s += "]}";
    return s;
}

std::string model_caps_api_v1_json(const ModelCaps& c) {
    std::string s = "{";
    s += "\"vision\":";
    s += c.vision ? "true" : "false";
    s += ",\"video\":";
    s += c.video ? "true" : "false";
    s += ",\"audio\":";
    s += c.audio ? "true" : "false";
    s += ",\"files\":";
    s += c.files ? "true" : "false";
    s += ",\"trained_for_tool_use\":";
    s += c.tools ? "true" : "false";
    s += ",\"max_images\":" + std::to_string(c.max_images);
    s += ",\"max_video_frames\":" + std::to_string(c.max_video_frames);
    if (c.reasoning) {
        s += ",\"reasoning\":{\"allowed_options\":[\"off\",\"on\"],\"default\":\"on\"}";
    }
    s += "}";
    return s;
}

} // namespace aul
