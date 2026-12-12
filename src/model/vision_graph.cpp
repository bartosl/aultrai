// Vision encoder graph: patch conv, 27 ViT blocks, merger and the image
// preprocessor. Recorded once; one submit per image at prefill time.
#include "model/vision.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace aul {

namespace {

struct PCPatch {
    uint32_t img, out16, out32, pos, bias, w, grid, hidden, patch, img_w, img_h, pad;
};
struct PCLn {
    uint32_t in, instr, n, w, b, out16, outstr, row_div, col_mod, eps_bits, rows, pad;
};
struct PCBias {
    uint32_t in, instr, out32, out32str, out16, out16str, bias, n, rows, pad[3];
};
struct PCGelu {
    uint32_t in, instr, out16, out16str, n, rows;
};
struct PCRope {
    uint32_t qkv, row_stride, n_heads, head_dim, n_pairs, inv, q_col, k_col, grid2, pad[3];
};
struct PCAttn {
    uint32_t qkv, out, row_stride, out_stride, n_heads, head_dim, tokens, k_col, v_col,
        scale_bits, pad;
};
struct PCAdd {
    uint32_t src, dst, n, sstride, dstride, rows;
};
struct PCGemm {
    uint32_t a_off, w_off, out_off, cols, rows, ostride, m, pad;
};

template <typename T>
void push(VkCtx& vk, VkCommandBuffer cb, VkPipeline p, uint32_t gx, uint32_t gy, const T& pc) {
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0, nullptr);
    vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t)sizeof(T), &pc);
    vkCmdDispatch(cb, gx, gy, 1);
    vk.barrier(cb);
}

float catmull(float a, float b, float c, float d, float t) {
    return b + 0.5f * t * (c - a + t * (2.0f * a - 5.0f * b + 4.0f * c - d +
                                       t * (3.0f * (b - c) + d - a)));
}

// Bicubic RGB -> 768x768, x/255*2-1.
bool preprocess(const uint8_t* rgb, int w, int h, std::vector<float>& out, std::string& err) {
    constexpr int T = 768;
    if (!rgb || w <= 0 || h <= 0) {
        err = "empty image";
        return false;
    }
    out.resize((size_t)T * T * 3);
    const float sx = (float)w / (float)T;
    const float sy = (float)h / (float)T;
    for (int oy = 0; oy < T; oy++) {
        const float fy = (oy + 0.5f) * sy - 0.5f;
        const int y0 = (int)std::floor(fy);
        const float ty = fy - (float)y0;
        const int ym = std::clamp(y0 - 1, 0, h - 1), y1 = std::clamp(y0, 0, h - 1);
        const int y2 = std::clamp(y0 + 1, 0, h - 1), y3 = std::clamp(y0 + 2, 0, h - 1);
        for (int ox = 0; ox < T; ox++) {
            const float fx = (ox + 0.5f) * sx - 0.5f;
            const int x0 = (int)std::floor(fx);
            const float tx = fx - (float)x0;
            const int xm = std::clamp(x0 - 1, 0, w - 1), x1 = std::clamp(x0, 0, w - 1);
            const int x2 = std::clamp(x0 + 1, 0, w - 1), x3 = std::clamp(x0 + 2, 0, w - 1);
            const int xs[4] = {xm, x1, x2, x3};
            const int ys[4] = {ym, y1, y2, y3};
            for (int c = 0; c < 3; c++) {
                float rows[4];
                for (int j = 0; j < 4; j++) {
                    float v[4];
                    for (int i = 0; i < 4; i++)
                        v[i] = (float)rgb[((size_t)ys[j] * w + xs[i]) * 3 + c];
                    rows[j] = catmull(v[0], v[1], v[2], v[3], tx);
                }
                const float val = catmull(rows[0], rows[1], rows[2], rows[3], ty);
                // The reference resize returns 8-bit pixels (overshoot clamped)
                // before mean/std normalisation.
                const float px = std::clamp(val, 0.0f, 255.0f);
                out[((size_t)oy * T + ox) * 3 + c] = px * (2.0f / 255.0f) - 1.0f;
            }
        }
    }
    return true;
}

} // namespace

bool Vision::init_graph(VkCtx& vk, GpuBuffer& dyn) {
    if (!ready_ || !w16_.buf) return false;
    vk_ = &vk;
    dyn_ = &dyn;
    (void)dyn_;
    const uint32_t E = (uint32_t)cfg_.hidden, K3 = 3u * E, FF = (uint32_t)cfg_.ffn;
    const uint32_t T = (uint32_t)cfg_.patches, MT = (uint32_t)cfg_.tokens;
    const uint32_t P = (uint32_t)cfg_.proj_dim, M4 = 4u * E;
    a_.img = 0;
    a_.x = a_.img + 768u * 768u * 3u;
    a_.qkv = a_.x + T * E;
    a_.attn = a_.qkv + T * K3;
    a_.up = a_.attn + T * E;
    a_.mm = a_.up + T * FF;
    a_.total = a_.mm + MT * P;
    a16_.qkv = 0;
    a16_.hid = a16_.qkv + T * K3;
    a16_.up = a16_.hid + T * E;
    a16_.merge = a16_.up + T * FF;
    a16_.total = a16_.merge + MT * M4;

    vact_ = vk.alloc((VkDeviceSize)a_.total * 4, "mmproj_act");
    vaf_ = vk.alloc((VkDeviceSize)a16_.total * 2, "mmproj_af16");
    p_patch_ = vk.make_pipeline("vision_patch", 48);
    p_ln_ = vk.make_pipeline("vision_ln", 48);
    p_bias_ = vk.make_pipeline("vision_bias", 48);
    p_gelu_ = vk.make_pipeline("vision_gelu", 32);
    p_rope_ = vk.make_pipeline("vision_rope2d", 48);
    p_attn_ = vk.make_pipeline("vision_attn", 48);
    p_add_ = vk.make_pipeline("vision_add", 32);
    p_gemm_ = vk.make_pipeline("vision_gemm", 32);

    bind_.assign(32, &vact_);
    bind_[2] = &wf_;
    bind_[3] = &vact_;
    bind_[6] = dyn_;
    bind_[30] = &vaf_;
    bind_[31] = &w16_;

    cmd_enc_ = vk.begin(false);
    record_encoder(vk, cmd_enc_);
    vk.end(cmd_enc_);
    graph_ready_ = true;
    logi("[mmproj] graph: act %.1f MB + f16 %.1f MB", (double)a_.total * 4.0 / 1048576.0,
         (double)a16_.total * 2.0 / 1048576.0);
    return true;
}

void Vision::record_encoder(VkCtx& vk, VkCommandBuffer cb) {
    const uint32_t E = (uint32_t)cfg_.hidden, K3 = 3u * E, FF = (uint32_t)cfg_.ffn;
    const uint32_t T = (uint32_t)cfg_.patches, MT = (uint32_t)cfg_.tokens;
    const uint32_t P = (uint32_t)cfg_.proj_dim, M4 = 4u * E;
    const uint32_t HD = (uint32_t)cfg_.head_dim, NH = (uint32_t)cfg_.heads;
    const uint32_t pairs = HD / 2u;
    uint32_t eps = 0;
    memcpy(&eps, &cfg_.eps, 4);
    float scale = 1.0f / sqrtf((float)HD);
    uint32_t scale_bits = 0;
    memcpy(&scale_bits, &scale, 4);
    auto bias3 = [&](uint32_t in, uint32_t instr, uint32_t out32, uint32_t out32str,
                     uint32_t out16, uint32_t out16str, uint32_t boff, uint32_t n, uint32_t rows) {
        PCBias pc{in, instr, out32, out32str, out16, out16str, boff, n, rows, {0, 0, 0}};
        push(vk, cb, p_bias_, rows * ((n + 255u) / 256u), 1, pc);
    };
    auto gemm = [&](uint32_t a_off, uint32_t w_off, uint32_t out_off, uint32_t cols,
                    uint32_t rows, uint32_t m) {
        PCGemm pc{a_off, w_off, out_off, cols, rows, rows, m, 0};
        push(vk, cb, p_gemm_, (m + 63u) / 64u, (rows + 63u) / 64u, pc);
    };
    auto ln = [&](uint32_t in, uint32_t w, uint32_t b, uint32_t out16, uint32_t outstr,
                  uint32_t row_div, uint32_t col_mod, uint32_t rows) {
        PCLn pc{in, E, E, w, b, out16, outstr, row_div, col_mod, eps, rows, 0};
        push(vk, cb, p_ln_, rows, 1, pc);
    };
    auto add = [&](uint32_t src, uint32_t dst, uint32_t rows) {
        PCAdd pc{src, dst, E, E, E, rows};
        push(vk, cb, p_add_, rows * ((E + 255u) / 256u), 1, pc);
    };
    auto gelu = [&](uint32_t in, uint32_t out16, uint32_t n, uint32_t rows) {
        PCGelu pc{in, n, out16, n, n, rows};
        push(vk, cb, p_gelu_, rows * ((n + 255u) / 256u), 1, pc);
    };

    {
        PCPatch pc{a_.img, a16_.qkv, a_.x, foff_.pos, foff_.conv_bias, off_.conv,
                   (uint32_t)cfg_.grid, E, (uint32_t)cfg_.patch,
                   (uint32_t)cfg_.image_size, (uint32_t)cfg_.image_size, 0};
        push(vk, cb, p_patch_, T, 1, pc);
    }
    for (int l = 0; l < cfg_.blocks; l++) {
        const FOff::Layer& L = foff_.layers[(size_t)l];
        ln(a_.x, L.ln1w, L.ln1b, a16_.hid, E, 1, 0, T);
        gemm(a16_.hid, off_.qkv[(size_t)l], a_.qkv, E, K3, T);
        bias3(a_.qkv, K3, 0xFFFFFFFFu, 0, a16_.qkv, K3, L.qkv_b, K3, T);
        {
            PCRope pc{a16_.qkv, K3, NH, HD, pairs, foff_.rope_inv, 0, E,
                      (uint32_t)(cfg_.grid / 2), {0, 0, 0}};
            push(vk, cb, p_rope_, T * NH, 1, pc);
        }
        {
            PCAttn pc{a16_.qkv, a16_.hid, K3, E, NH, HD, T, E, 2u * E, scale_bits, 0};
            push(vk, cb, p_attn_, T * NH, 1, pc);
        }
        gemm(a16_.hid, off_.attn_out[(size_t)l], a_.attn, E, E, T);
        bias3(a_.attn, E, a_.attn, E, 0xFFFFFFFFu, 0, L.out_b, E, T);
        add(a_.attn, a_.x, T);
        ln(a_.x, L.ln2w, L.ln2b, a16_.hid, E, 1, 0, T);
        gemm(a16_.hid, off_.up[(size_t)l], a_.up, E, FF, T);
        bias3(a_.up, FF, a_.up, FF, 0xFFFFFFFFu, 0, L.up_b, FF, T);
        gelu(a_.up, a16_.up, FF, T);
        gemm(a16_.up, off_.down[(size_t)l], a_.attn, FF, E, T);
        bias3(a_.attn, E, a_.attn, E, 0xFFFFFFFFu, 0, L.down_b, E, T);
        add(a_.attn, a_.x, T);
    }
    ln(a_.x, foff_.post_w, foff_.post_b, a16_.merge, M4, 4, 4, T);
    gemm(a16_.merge, off_.mm0, a_.qkv, M4, M4, MT);
    bias3(a_.qkv, M4, a_.qkv, M4, 0xFFFFFFFFu, 0, foff_.mm0_b, M4, MT);
    gelu(a_.qkv, a16_.merge, M4, MT);
    gemm(a16_.merge, off_.mm2, a_.mm, M4, P, MT);
    bias3(a_.mm, P, a_.mm, P, 0xFFFFFFFFu, 0, foff_.mm2_b, P, MT);
}

void Vision::record_merger(VkCtx&, VkCommandBuffer) {}

bool Vision::encode(const uint8_t* rgb, int w, int h, std::vector<float>& out, std::string& err) {
    if (!graph_ready_ || !vk_) {
        err = "vision graph not initialised";
        return false;
    }
    const double t0 = now_ms();
    std::vector<float> img;
    if (!preprocess(rgb, w, h, img, err)) return false;
    memcpy((float*)vact_.ptr + a_.img, img.data(), img.size() * sizeof(float));
    vk_->flush_range(vact_, (uint64_t)a_.img * 4, img.size() * sizeof(float));
    vk_->bind_all(bind_);
    vk_->submit(cmd_enc_);
    vk_->wait();
    last_ms_ = now_ms() - t0;
    const size_t n = (size_t)cfg_.tokens * (size_t)cfg_.proj_dim;
    out.resize(n);
    vk_->invalidate_range(vact_, (uint64_t)a_.mm * 4, n * sizeof(float));
    memcpy(out.data(), (const float*)vact_.ptr + a_.mm, n * sizeof(float));
    ran_ok_ = true;
    return true;
}

void Vision::release_graph(VkCtx& vk) {
    if (!vk.dev) return;
    if (cmd_enc_) {
        vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cmd_enc_);
        cmd_enc_ = VK_NULL_HANDLE;
    }
    VkPipeline ps[] = {p_patch_, p_ln_, p_bias_, p_gelu_, p_rope_, p_attn_, p_add_, p_gemm_};
    for (auto p : ps)
        if (p) vkDestroyPipeline(vk.dev, p, nullptr);
    p_patch_ = p_ln_ = p_bias_ = p_gelu_ = p_rope_ = p_attn_ = p_add_ = p_gemm_ = VK_NULL_HANDLE;
    if (vact_.buf) vk.release(vact_);
    if (vaf_.buf) vk.release(vaf_);
    graph_ready_ = false;
}

int vision_bench(const std::string& mmproj_path, bool validation) {
    Vision v;
    std::string err;
    if (!v.load(mmproj_path, err)) {
        fprintf(stderr, "vision-bench: %s\n", err.c_str());
        return 1;
    }
    VkCtx vk;
    vk.init(validation);
    v.upload(vk);
    v.release_host();
    GpuBuffer dyn = vk.alloc(64, "vision_dyn");
    memset(dyn.ptr, 0, 64);
    vk.flush(dyn);
    if (!v.init_graph(vk, dyn)) {
        fprintf(stderr, "vision-bench: graph init failed\n");
        return 1;
    }
    std::vector<uint8_t> rgb(768u * 768u * 3u);
    for (int y = 0; y < 768; y++)
        for (int x = 0; x < 768; x++) {
            uint8_t* p = &rgb[((size_t)y * 768 + x) * 3];
            p[0] = (uint8_t)(x * 255 / 767);
            p[1] = (uint8_t)(y * 255 / 767);
            p[2] = (uint8_t)((x + y) * 255 / 1534);
        }
    std::vector<float> out;
    v.encode(rgb.data(), 768, 768, out, err);
    double warm = v.last_ms();
    double best = 1e9, sum = 0;
    const int runs = 3;
    for (int i = 0; i < runs; i++) {
        if (!v.encode(rgb.data(), 768, 768, out, err)) {
            fprintf(stderr, "vision-bench: %s\n", err.c_str());
            return 1;
        }
        best = std::min(best, v.last_ms());
        sum += v.last_ms();
    }
    float vmin = 1e30f, vmax = -1e30f;
    double vnorm = 0;
    for (size_t t = 0; t < (size_t)v.config().tokens; t++) {
        double s = 0;
        for (int i = 0; i < v.config().proj_dim; i++) {
            const float x = out[t * (size_t)v.config().proj_dim + (size_t)i];
            vmin = std::min(vmin, x);
            vmax = std::max(vmax, x);
            s += (double)x * x;
        }
        vnorm += sqrt(s);
    }
    printf("vision-bench: warmup %.1f ms, %.1f ms/image (avg %.1f, %d runs)\n", warm, best,
           sum / runs, runs);
    printf("  vectors=%d dim=%d value[%.3f..%.3f] norm/token avg %.2f\n", v.config().tokens,
           v.config().proj_dim, vmin, vmax, vnorm / v.config().tokens);
    v.release_graph(vk);
    v.release(vk);
    vk.release(dyn);
    vk.shutdown();
    return 0;
}

} // namespace aul
