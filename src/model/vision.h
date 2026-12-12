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
    // Build the F16 activation buffers, pipelines and the two fixed command
    // buffers (encoder M=2304, merger M=576). Needs the weights uploaded.
    bool init_graph(VkCtx& vk, GpuBuffer& dyn);
    void release_graph(VkCtx& vk);
    // Full image path: RGB bytes (any size) -> bicubic 768px -> 576 x 2048.
    bool encode(const uint8_t* rgb, int w, int h, std::vector<float>& out, std::string& err);
    double last_ms() const { return last_ms_; }
    // Vision activation offsets in the F32/F16 buffers (diagnostics/tests).
    uint32_t image_off() const { return a_.img; }
    uint32_t output_off() const { return a_.mm; }

    bool ready() const { return ready_; }
    bool graph_ready() const { return graph_ready_; }
    // True only after the encoder graph completed at least one image. The
    // server advertises capabilities.vision from this, never from load alone.
    bool ran_ok() const { return ran_ok_; }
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
    struct AOff {
        uint32_t img = 0, x = 0, qkv = 0, attn = 0, up = 0, mm = 0, total = 0;
    };
    struct A16Off {
        uint32_t qkv = 0, hid = 0, up = 0, merge = 0, total = 0;
    };
    void record_encoder(VkCtx& vk, VkCommandBuffer cb);
    void record_merger(VkCtx& vk, VkCommandBuffer cb);

    Cfg cfg_;
    Off off_;
    FOff foff_;
    std::string path_;
    std::vector<uint16_t> hw16_;
    std::vector<float> hwf_;
    GpuBuffer w16_, wf_;
    GpuBuffer vact_, vaf_;
    GpuBuffer* dyn_ = nullptr;
    VkCtx* vk_ = nullptr;
    std::vector<GpuBuffer*> bind_;
    VkCommandBuffer cmd_enc_ = VK_NULL_HANDLE, cmd_merger_ = VK_NULL_HANDLE;
    VkPipeline p_patch_ = VK_NULL_HANDLE, p_ln_ = VK_NULL_HANDLE, p_bias_ = VK_NULL_HANDLE,
               p_gelu_ = VK_NULL_HANDLE, p_rope_ = VK_NULL_HANDLE, p_attn_ = VK_NULL_HANDLE,
               p_add_ = VK_NULL_HANDLE, p_gemm_ = VK_NULL_HANDLE;
    AOff a_;
    A16Off a16_;
    double last_ms_ = 0;
    bool ran_ok_ = false;
    bool graph_ready_ = false;
    bool ready_ = false;
};

// --mmproj-load-test: run the host loader and print the validated layout.
int vision_load_test(const std::string& path);
// --vision-bench PATH: standalone GPU probe (no text model / server).
int vision_bench(const std::string& mmproj_path, bool validation);

} // namespace aul
