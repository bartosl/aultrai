#pragma once
#include <string>

namespace aul {

class Engine;

// Central capability profile for a model architecture + live runtime state.
// Used by /v1/models, /api/v1/models, and the universal media/file preprocessor
// so every incoming attachment (image, video, audio, document, archive, code)
// is routed according to what the loaded model actually supports.
struct ModelCaps {
    std::string arch;
    std::string family;

    bool vision_arch = false;      // architecture has a vision projector path
    bool vision = false;           // mmproj is loaded and ready for images
    bool video = false;            // video frame extraction -> ViT is active
    bool audio = false;            // native audio encoder active (false -> fallback note)
    bool files = true;             // server extracts text/docs/archives/metadata
    bool tools = true;             // tool calling supported
    bool reasoning = false;        // native thinking/reasoning channel
    bool tool_images = false;      // images inside role="tool" messages are supported
    bool strict_media = false;     // AULTRAI_STRICT_MEDIA=1: error instead of text fallback

    int max_images = 0;            // max visual frames kept per request (0 = none)
    int default_video_frames = 0;  // default sampled frames per video
    int max_video_frames = 0;      // upper cap on sampled frames per video
    int tokens_per_image = 0;      // ViT tokens per frame when mmproj is loaded

    // Placeholder emitted per visual frame when inlining (e.g. Qwen4 tool messages).
    std::string image_placeholder;
};

// Baseline capability profile for an architecture name (also usable for unloaded
// models listed by /v1/models and /api/v1/models).
ModelCaps model_caps_for_arch(const std::string& arch, bool vision_ready = false,
                              int vision_tokens = 0, bool reasoning_hint = false);

// Live capability profile derived from the currently loaded Engine.
ModelCaps model_caps_for_engine(const Engine& engine);

// JSON object for /v1/models ("capabilities":{...}).
std::string model_caps_json(const ModelCaps& c);

// JSON object for /api/v1/models (extended schema with trained_for_tool_use/reasoning).
std::string model_caps_api_v1_json(const ModelCaps& c);

} // namespace aul
