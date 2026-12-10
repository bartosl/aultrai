// NODE-SAMPLES file format + read/write, shared by the engine sampler and the
// replay bench. No engine/vulkan dependency: just the bytes and the metadata.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace aul {
namespace nsf {

// Descriptor binding ids used by spans (same numbers as vk_ctx.h).
enum Buf : uint8_t { B_WQ = 0, B_WS = 1, B_WF = 2, B_ACT = 3, B_AQ = 4, B_ASC = 5, B_DYN = 6, B_ASUM = 24 };

static const char kMagic[8] = {'N', 'S', 'A', 'M', 'P', 'L', 'E', '1'};
static const uint32_t kVersion = 1;

struct Span {
    uint8_t buf = 0;       // descriptor binding
    uint64_t off = 0;      // byte offset in that binding buffer
    uint64_t cap = 0;      // in-memory only: capture-buffer slot (not serialized)
    std::vector<uint8_t> data;
};

struct Weight {
    uint8_t which = 0;     // 0 = wq, 1 = ws, 2 = wf
    uint32_t slot = 0;     // dense slot for MoE (0..k-1), or matrix index
    uint64_t off = 0;      // original byte offset (diagnostic)
    std::vector<uint8_t> data;
};

struct Disp {
    std::string pipe;
    uint32_t gx = 0, gy = 0, gz = 1;
    uint32_t pc[12] = {};
    std::vector<Span> in;
    bool has_out = false;
    uint64_t out_off = 0;  // byte offset in act
    std::vector<uint8_t> pre, post;
    std::vector<Weight> w;
};

struct Layer {
    uint32_t index = 0;
    std::vector<Disp> d;
};

struct Sample {
    uint32_t node_id = 0;
    uint32_t E = 0, n_expert = 0, n_expert_used = 0, n_ff_exp = 0, n_vocab = 0;
    uint32_t flags = 0;               // bit0: MoE dense-slot remap
    std::string build, model_hash, node;
    std::vector<Layer> layers;
};

static inline bool wr(FILE* f, const void* p, size_t n) { return std::fwrite(p, 1, n, f) == n; }
static inline bool rd(FILE* f, void* p, size_t n) { return std::fread(p, 1, n, f) == n; }
static inline bool wr_u32(FILE* f, uint32_t v) { return wr(f, &v, 4); }
static inline bool wr_u64(FILE* f, uint64_t v) { return wr(f, &v, 8); }
static inline bool wr_str(FILE* f, const std::string& s) {
    uint32_t n = (uint32_t)s.size();
    return wr_u32(f, n) && wr(f, s.data(), n);
}
static inline bool rd_u32(FILE* f, uint32_t& v) { return rd(f, &v, 4); }
static inline bool rd_u64(FILE* f, uint64_t& v) { return rd(f, &v, 8); }
static inline bool rd_str(FILE* f, std::string& s) {
    uint32_t n = 0;
    if (!rd_u32(f, n) || n > (1u << 20)) return false;
    s.resize(n);
    return n == 0 || rd(f, s.data(), n);
}
static inline bool wr_blob(FILE* f, const std::vector<uint8_t>& b) {
    uint32_t n = (uint32_t)b.size();
    return wr_u32(f, n) && (n == 0 || wr(f, b.data(), n));
}
static inline bool rd_blob(FILE* f, std::vector<uint8_t>& b) {
    uint32_t n = 0;
    if (!rd_u32(f, n) || n > (1u << 31)) return false;
    b.resize(n);
    return n == 0 || rd(f, b.data(), n);
}

static inline bool write_sample(FILE* f, const Sample& s) {
    if (!wr(f, kMagic, 8)) return false;
    wr_u32(f, kVersion);
    wr_u32(f, s.node_id);
    wr_u32(f, s.E);
    wr_u32(f, s.n_expert);
    wr_u32(f, s.n_expert_used);
    wr_u32(f, s.n_ff_exp);
    wr_u32(f, s.n_vocab);
    wr_u32(f, s.flags);
    wr_str(f, s.build);
    wr_str(f, s.model_hash);
    wr_str(f, s.node);
    uint32_t nl = (uint32_t)s.layers.size();
    wr_u32(f, nl);
    for (const Layer& L : s.layers) {
        wr_u32(f, L.index);
        wr_u32(f, (uint32_t)L.d.size());
        for (const Disp& D : L.d) {
            wr_str(f, D.pipe);
            wr_u32(f, D.gx); wr_u32(f, D.gy); wr_u32(f, D.gz);
            for (uint32_t v : D.pc) wr_u32(f, v);
            wr_u32(f, (uint32_t)D.in.size());
            for (const Span& sp : D.in) {
                uint8_t b = sp.buf;
                wr(f, &b, 1);
                wr_u64(f, sp.off);
                wr_blob(f, sp.data);
            }
            uint32_t ho = D.has_out ? 1u : 0u;
            wr_u32(f, ho);
            if (ho) {
                wr_u64(f, D.out_off);
                wr_blob(f, D.pre);
                wr_blob(f, D.post);
            }
            wr_u32(f, (uint32_t)D.w.size());
            for (const Weight& W : D.w) {
                uint8_t wh = W.which;
                wr(f, &wh, 1);
                wr_u32(f, W.slot);
                wr_u64(f, W.off);
                wr_blob(f, W.data);
            }
        }
    }
    return true;
}

static inline bool read_sample(FILE* f, Sample& s) {
    char magic[8];
    if (!rd(f, magic, 8) || std::memcmp(magic, kMagic, 8) != 0) return false;
    uint32_t ver = 0;
    if (!rd_u32(f, ver) || ver != kVersion) return false;
    rd_u32(f, s.node_id);
    rd_u32(f, s.E);
    rd_u32(f, s.n_expert);
    rd_u32(f, s.n_expert_used);
    rd_u32(f, s.n_ff_exp);
    rd_u32(f, s.n_vocab);
    rd_u32(f, s.flags);
    if (!rd_str(f, s.build) || !rd_str(f, s.model_hash) || !rd_str(f, s.node)) return false;
    uint32_t nl = 0;
    if (!rd_u32(f, nl) || nl > 100000) return false;
    s.layers.resize(nl);
    for (Layer& L : s.layers) {
        rd_u32(f, L.index);
        uint32_t nd = 0;
        if (!rd_u32(f, nd) || nd > 100000) return false;
        L.d.resize(nd);
        for (Disp& D : L.d) {
            if (!rd_str(f, D.pipe)) return false;
            rd_u32(f, D.gx); rd_u32(f, D.gy); rd_u32(f, D.gz);
            for (uint32_t& v : D.pc) rd_u32(f, v);
            uint32_t ni = 0;
            if (!rd_u32(f, ni) || ni > 100000) return false;
            D.in.resize(ni);
            for (Span& sp : D.in) {
                uint8_t b = 0;
                if (!rd(f, &b, 1)) return false;
                sp.buf = b;
                rd_u64(f, sp.off);
                if (!rd_blob(f, sp.data)) return false;
            }
            uint32_t ho = 0;
            rd_u32(f, ho);
            D.has_out = ho != 0;
            if (ho) {
                rd_u64(f, D.out_off);
                if (!rd_blob(f, D.pre) || !rd_blob(f, D.post)) return false;
            }
            uint32_t nw = 0;
            if (!rd_u32(f, nw) || nw > 100000) return false;
            D.w.resize(nw);
            for (Weight& W : D.w) {
                uint8_t wh = 0;
                if (!rd(f, &wh, 1)) return false;
                W.which = wh;
                rd_u32(f, W.slot);
                rd_u64(f, W.off);
                if (!rd_blob(f, W.data)) return false;
            }
        }
    }
    return true;
}

}  // namespace nsf
}  // namespace aul
