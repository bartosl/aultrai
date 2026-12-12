#include "model/vision.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>

namespace aul {

namespace {

uint16_t f32_to_f16(float v) {
    uint32_t x;
    memcpy(&x, &v, sizeof x);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int exp = (int)((x >> 23) & 0xffu) - 127;
    uint32_t mant = x & 0x7fffffu;
    if (exp > 15) return (uint16_t)(sign | 0x7c00u); // inf / overflow
    if (exp >= -14) {
        uint32_t out = sign | (uint32_t)(exp + 15) << 10 | (mant >> 13);
        const uint32_t rem = mant & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (out & 1u))) out++;
        return (uint16_t)out;
    }
    if (exp < -24) return (uint16_t)sign;
    mant |= 0x800000u;
    const int shift = -exp - 14;
    uint32_t out = sign | (mant >> (13 + shift));
    const uint32_t rem = mant & ((1u << (13 + shift)) - 1u);
    const uint32_t halfway = 1u << (12 + shift);
    if (rem > halfway || (rem == halfway && (out & 1u))) out++;
    return (uint16_t)out;
}

float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

bool dims_eq(const GGUFTensor* t, std::initializer_list<uint64_t> d) {
    if (!t || t->ne.size() != d.size()) return false;
    size_t i = 0;
    for (uint64_t v : d)
        if (t->ne[i++] != v) return false;
    return true;
}

} // namespace

std::string Vision::discover(const std::string& model_path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path dir = fs::path(model_path).parent_path();
    if (dir.empty()) dir = ".";
    if (!fs::is_directory(dir, ec)) return {};
    std::vector<std::string> found;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        if (!it->is_regular_file(ec)) continue;
        const std::string name = it->path().filename().string();
        if (name.rfind("mmproj-", 0) == 0 && ends_with(name, ".gguf"))
            found.push_back(it->path().string());
    }
    if (found.empty()) return {};
    std::sort(found.begin(), found.end());
    if (found.size() > 1)
        logi("[mmproj] %zu projectors found next to the model; using %s", found.size(),
             found.front().c_str());
    return found.front();
}

bool Vision::load(const std::string& path, std::string& err) {
    try {
        GGUF g;
        g.open(path, true, true);
        if (g.get<std::string>("general.type", "") != "mmproj") {
            err = "not an mmproj file";
            return false;
        }
        const std::string proj = g.get<std::string>("clip.projector_type", "");
        if (proj != "qwen3vl_merger") {
            err = "unsupported projector '" + proj + "'";
            return false;
        }
        Cfg& c = cfg_;
        c.image_size = (int)g.get<int64_t>("clip.vision.image_size", 0);
        c.patch = (int)g.get<int64_t>("clip.vision.patch_size", 0);
        c.hidden = (int)g.get<int64_t>("clip.vision.embedding_length", 0);
        c.blocks = (int)g.get<int64_t>("clip.vision.block_count", 0);
        c.heads = (int)g.get<int64_t>("clip.vision.attention.head_count", 0);
        c.ffn = (int)g.get<int64_t>("clip.vision.feed_forward_length", 0);
        c.proj_dim = (int)g.get<int64_t>("clip.vision.projection_dim", 0);
        c.merge = (int)g.get<int64_t>("clip.vision.spatial_merge_size", 2);
        c.eps = g.get<float>("clip.vision.attention.layer_norm_epsilon", 1e-6f);
        c.gelu = g.get<bool>("clip.use_gelu", true);
        if (c.image_size != 768 || c.patch != 16 || c.hidden != 1152 || c.blocks != 27 ||
            c.heads != 16 || c.ffn != 4304 || c.proj_dim != 2048 || c.merge != 2) {
            err = "unexpected clip geometry (only Qwen4 768/16/1152/27 is supported)";
            return false;
        }
        c.head_dim = c.hidden / c.heads; // 72
        c.grid = c.image_size / c.patch; // 48
        c.patches = c.grid * c.grid;     // 2304
        c.tokens = c.patches / (c.merge * c.merge); // 576

        const uint64_t H = (uint64_t)c.hidden, FF = (uint64_t)c.ffn;
        const uint64_t K3 = 3 * H, M4 = 4 * H;
        const uint64_t conv_left = (uint64_t)c.patch * c.patch * 3 * H;
        const uint64_t per_layer = K3 * H + H * H + H * FF + FF * H;
        off_.conv = 0;
        off_.total = (uint32_t)(conv_left + per_layer * c.blocks + M4 * M4 + M4 * c.proj_dim);
        off_.qkv.assign((size_t)c.blocks, 0);
        off_.attn_out.assign((size_t)c.blocks, 0);
        off_.up.assign((size_t)c.blocks, 0);
        off_.down.assign((size_t)c.blocks, 0);
        hw16_.clear();
        hw16_.reserve(off_.total);

        auto tensor = [&](const std::string& name) -> const GGUFTensor* {
            const GGUFTensor* t = g.find(name);
            if (!t) err = "missing tensor " + name;
            return t;
        };
        auto bf16_block = [&](const std::string& name, uint64_t k, uint64_t n) -> bool {
            const GGUFTensor* t = tensor(name);
            if (!t) return false;
            if (t->type != 30 || !dims_eq(t, {k, n})) {
                err = name + ": expected BF16 [" + std::to_string(k) + "," +
                      std::to_string(n) + "]";
                return false;
            }
            const uint8_t* p = g.tensor_data(*t);
            for (uint64_t i = 0; i < k * n; i++) {
                uint16_t b;
                memcpy(&b, p + i * 2, 2);
                hw16_.push_back(f32_to_f16(bf16_to_f32(b)));
            }
            return true;
        };
        // Two convs are summed, so the patch embed is one F16 GEMM.
        const GGUFTensor* conv0 = g.find("v.patch_embd.weight");
        const GGUFTensor* conv1 = g.find("v.patch_embd.weight.1");
        if (!conv0 || !conv1) {
            err = "missing patch embedding conv weights";
            return false;
        }
        if (conv0->type != 0 || conv1->type != 0 ||
            !dims_eq(conv0, {(uint64_t)c.patch, (uint64_t)c.patch, 3, H}) ||
            !dims_eq(conv1, {(uint64_t)c.patch, (uint64_t)c.patch, 3, H})) {
            err = "unexpected patch embedding conv shapes";
            return false;
        }
        {
            const float* a = (const float*)g.tensor_data(*conv0);
            const float* b = (const float*)g.tensor_data(*conv1);
            for (uint64_t i = 0; i < conv_left; i++) hw16_.push_back(f32_to_f16(a[i] + b[i]));
        }

        for (int l = 0; l < c.blocks; l++) {
            const std::string p = "v.blk." + std::to_string(l) + ".";
            off_.qkv[(size_t)l] = (uint32_t)hw16_.size();
            if (!bf16_block(p + "attn_qkv.weight", H, K3)) return false;
            off_.attn_out[(size_t)l] = (uint32_t)hw16_.size();
            if (!bf16_block(p + "attn_out.weight", H, H)) return false;
            off_.up[(size_t)l] = (uint32_t)hw16_.size();
            if (!bf16_block(p + "ffn_up.weight", H, FF)) return false;
            off_.down[(size_t)l] = (uint32_t)hw16_.size();
            if (!bf16_block(p + "ffn_down.weight", FF, H)) return false;
        }
        off_.mm0 = (uint32_t)hw16_.size();
        if (!bf16_block("mm.0.weight", M4, M4)) return false;
        off_.mm2 = (uint32_t)hw16_.size();
        if (!bf16_block("mm.2.weight", M4, (uint64_t)c.proj_dim)) return false;
        if ((uint64_t)hw16_.size() != off_.total) {
            err = "weight element count mismatch";
            return false;
        }

        // F32 side table: conv bias, learned position grid, then per-layer
        // norms/biases, merger norms/biases and the vision RoPE frequencies.
        const uint32_t per_layer_f =
            (uint32_t)(2 * H + 2 * H + K3 + H + FF + H);
        foff_.layers.assign((size_t)c.blocks, FOff::Layer{});
        foff_.conv_bias = 0;
        foff_.pos = (uint32_t)H;
        uint32_t cur = foff_.pos + (uint32_t)(H * (uint64_t)c.patches);
        for (int l = 0; l < c.blocks; l++) {
            FOff::Layer& L = foff_.layers[(size_t)l];
            L.ln1w = cur;
            L.ln1b = (cur += (uint32_t)H);
            L.ln2w = (cur += (uint32_t)H);
            L.ln2b = (cur += (uint32_t)H);
            L.qkv_b = (cur += (uint32_t)H);
            L.out_b = (cur += (uint32_t)K3);
            L.up_b = (cur += (uint32_t)H);
            L.down_b = (cur += (uint32_t)FF);
            cur += (uint32_t)H;
        }
        foff_.post_w = cur;
        foff_.post_b = (cur += (uint32_t)H);
        foff_.mm0_b = (cur += (uint32_t)H);
        foff_.mm2_b = (cur += (uint32_t)M4);
        foff_.rope_inv = (cur += (uint32_t)c.proj_dim);
        cur += (uint32_t)(c.head_dim / 2);
        foff_.total = cur;
        hwf_.assign(foff_.total, 0.0f);

        auto copy_f32 = [&](const std::string& name, uint32_t dst, uint64_t count) -> bool {
            const GGUFTensor* t = tensor(name);
            if (!t) return false;
            if (t->type != 0 || t->n_elements != count) {
                err = name + ": expected " + std::to_string(count) + " F32 values";
                return false;
            }
            memcpy(hwf_.data() + dst, g.tensor_data(*t), count * sizeof(float));
            return true;
        };
        if (!copy_f32("v.patch_embd.bias", foff_.conv_bias, H)) return false;
        if (!copy_f32("v.position_embd.weight", foff_.pos, H * (uint64_t)c.patches)) return false;
        for (int l = 0; l < c.blocks; l++) {
            const std::string p = "v.blk." + std::to_string(l) + ".";
            const FOff::Layer& L = foff_.layers[(size_t)l];
            if (!copy_f32(p + "ln1.weight", L.ln1w, H)) return false;
            if (!copy_f32(p + "ln1.bias", L.ln1b, H)) return false;
            if (!copy_f32(p + "ln2.weight", L.ln2w, H)) return false;
            if (!copy_f32(p + "ln2.bias", L.ln2b, H)) return false;
            if (!copy_f32(p + "attn_qkv.bias", L.qkv_b, K3)) return false;
            if (!copy_f32(p + "attn_out.bias", L.out_b, H)) return false;
            if (!copy_f32(p + "ffn_up.bias", L.up_b, FF)) return false;
            if (!copy_f32(p + "ffn_down.bias", L.down_b, H)) return false;
        }
        if (!copy_f32("v.post_ln.weight", foff_.post_w, H)) return false;
        if (!copy_f32("v.post_ln.bias", foff_.post_b, H)) return false;
        if (!copy_f32("mm.0.bias", foff_.mm0_b, M4)) return false;
        if (!copy_f32("mm.2.bias", foff_.mm2_b, (uint64_t)c.proj_dim)) return false;
        // Vision rotary table: 18 frequencies per axis (head_dim/4 pairs use the
        // row position, the next 18 the column position, each restarting the
        // exponent). Stored with the restart already applied: entry k uses
        // exponent (k % 18) over a 36-wide pair space.
        for (int k = 0; k < c.head_dim / 2; k++) {
            const int kk = k % (c.head_dim / 4);
            hwf_[foff_.rope_inv + (uint32_t)k] =
                1.0f / powf(c.rope_theta, (float)(2 * kk) / (float)(c.head_dim / 2));
        }
        (void)per_layer_f;

        path_ = path;
        ready_ = true;
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

void Vision::upload(VkCtx& vk) {
    if (!ready_ || hw16_.empty()) return;
    w16_ = vk.alloc((VkDeviceSize)hw16_.size() * 2, "mmproj_w16");
    memcpy(w16_.ptr, hw16_.data(), hw16_.size() * 2);
    vk.flush(w16_);
    wf_ = vk.alloc((VkDeviceSize)hwf_.size() * 4, "mmproj_wf32");
    memcpy(wf_.ptr, hwf_.data(), hwf_.size() * 4);
    vk.flush(wf_);
    logi("[mmproj] weights: %.1f MB F16 + %.1f MB F32",
         (double)hw16_.size() * 2.0 / 1048576.0, (double)hwf_.size() * 4.0 / 1048576.0);
}

void Vision::release_host() {
    std::vector<uint16_t>().swap(hw16_);
    std::vector<float>().swap(hwf_);
}

void Vision::release(VkCtx& vk) {
    if (graph_ready_) release_graph(vk);
    if (w16_.buf) vk.release(w16_);
    if (wf_.buf) vk.release(wf_);
    ready_ = false;
}

int vision_load_test(const std::string& path) {
    Vision v;
    std::string err;
    if (!v.load(path, err)) {
        fprintf(stderr, "vision-load-test: %s\n", err.c_str());
        return 1;
    }
    const Vision::Cfg& c = v.config();
    const Vision::Off& o = v.offsets();
    printf("vision-load-test: OK\n");
    printf("  %dpx patch%d hidden%d %d blocks -> %d tokens/image\n", c.image_size, c.patch,
           c.hidden, c.blocks, c.tokens);
    printf("  f16 weights: %llu elements (%.1f MB)\n",
           (unsigned long long)v.host_weights16().size(),
           (double)v.host_weights16().size() * 2.0 / 1048576.0);
    printf("  f32 side:    %u floats (%.2f MB)\n", v.foffsets().total,
           (double)v.foffsets().total * 4.0 / 1048576.0);
    printf("  merger: mm.0 %u mm.2 %u\n", o.mm0, o.mm2);
    return 0;
}

} // namespace aul
