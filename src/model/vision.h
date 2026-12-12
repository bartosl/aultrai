// Qwen4 vision projector (mmproj) sidecar: clip ViT + qwen3vl_merger.
//
// The loader parses clip.* metadata and converts every BF16 matmul to F16 in
// one host buffer; norms/biases/position embeddings stay F32. The host copy is
// dropped after the GPU upload, so the sidecar costs one F16 copy in VRAM and
// one F32 side table.
#pragma once
#include "common.h"
#include "gguf.h"
#include "vk/vk_ctx.h"
#include <cstdint>
#include <string>
#include <vector>

namespace aul {

class Vision {
public:
    struct Cfg {
        int image_size = 0, patch = 0, hidden = 0, blocks = 0, heads = 0, head_dim = 0;
        int ffn = 0, proj_dim = 0, merge = 0, grid = 0, patches = 0, tokens = 0;
        float eps = 1e-6f, rope_theta = 10000.0f;
        bool gelu = true;
    };

    // Tensor offsets in the F16 weight buffer (elements, not bytes).
    struct Off {
        uint32_t conv = 0;
        std::vector<uint32_t> qkv, attn_out, up, down;
        uint32_t mm0 = 0, mm2 = 0;
        uint32_t total = 0;
    };
    // Offsets in the F32 side table (floats).
    struct FOff {
        uint32_t conv_bias = 0, pos = 0;
        struct Layer {
            uint32_t ln1w = 0, ln1b = 0, ln2w = 0, ln2b = 0;
            uint32_t qkv_b = 0, out_b = 0, up_b = 0, down_b = 0;
        };
        std::vector<Layer> layers;
        uint32_t post_w = 0, post_b = 0, mm0_b = 0, mm2_b = 0, rope_inv = 0;
        uint32_t total = 0;
    };

    // Parse, validate and convert. No GPU work; safe on any machine. Returns
    // false with `err` set (never throws) so auto-discovery can skip quietly.
    bool load(const std::string& path, std::string& err);
    void upload(VkCtx& vk);
    void release_host();
    void release(VkCtx& vk);

    bool ready() const { return ready_; }
    const std::string& path() const { return path_; }
    const Cfg& config() const { return cfg_; }
    const Off& offsets() const { return off_; }
    const FOff& foffsets() const { return foff_; }
    const std::vector<uint16_t>& host_weights16() const { return hw16_; }
    const std::vector<float>& host_weights_f32() const { return hwf_; }
    GpuBuffer& weights16() { return w16_; }
    GpuBuffer& weights_f32() { return wf_; }

    // First mmproj-*.gguf next to `model_path`, or "" when none exists.
    static std::string discover(const std::string& model_path);

private:
    Cfg cfg_;
    Off off_;
    FOff foff_;
    std::string path_;
    std::vector<uint16_t> hw16_;
    std::vector<float> hwf_;
    GpuBuffer w16_, wf_;
    bool ready_ = false;
};

// --mmproj-load-test: run the host loader and print the validated layout.
int vision_load_test(const std::string& path);

} // namespace aul
