// NODE-SAMPLES capture: env-gated recording of one decode-graph node.
// Build a sample with AULTRAI_DUMP_NODE=<node> AULTRAI_DUMP_DIR=<dir>.
#include "model/node_samples.h"
#include "model.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#if __has_include("build_id.h")
#include "build_id.h"
#endif

#ifndef AULTRAI_VERSION
#define AULTRAI_VERSION "dev"
#endif
#ifndef AULTRAI_BUILD_NO
#define AULTRAI_BUILD_NO 0
#endif
#ifndef AULTRAI_BUILD_STAMP
#define AULTRAI_BUILD_STAMP "?"
#endif

namespace aul {

namespace {
constexpr uint32_t kDynBytes = 32000u * 4u;  // routing + map + compact worklists
constexpr uint64_t kCapBytes = 128ull << 20;
}  // namespace

// ---------------------------------------------------------------------------

NodeSampler::NodeSampler(Engine& e, std::string node, std::string dir)
    : e_(e), node_(std::move(node)), dir_(std::move(dir)) {
    node_id_ = node_id_of_name(node_);
    if (node_id_ < 0) {
        logi("[ns] unknown AULTRAI_DUMP_NODE '%s' (see .agens/backlog/items/NODE-SAMPLES.md)",
             node_.c_str());
        return;
    }
    if (dir_.empty()) dir_ = ".";
    cap_ = e_.vk.alloc(kCapBytes, "ns_cap", true);
    on_ = true;
    logi("[ns] capturing '%s' into %s", node_.c_str(), dir_.c_str());
}

NodeSampler::~NodeSampler() {
    if (cap_.buf) e_.vk.release(cap_);
}

bool NodeSampler::matches(const char* label) const {
    if (!on_) return false;
    const char* n = node_of_label(label);
    return n && node_ == n;
}

const GpuBuffer& NodeSampler::buffer_of(uint8_t buf) const {
    switch (buf) {
        case nsf::B_ACT: return e_.act_;
        case nsf::B_AQ: return e_.aq_;
        case nsf::B_ASC: return e_.asc_;
        case nsf::B_DYN: return e_.dyn_;
        case nsf::B_ASUM: return e_.asum_;
        case nsf::B_WF: return e_.wf_;
        default: fail("[ns] span buf %u has no host copy", (unsigned)buf);
    }
}

uint64_t NodeSampler::alloc_cap(uint64_t bytes) {
    uint64_t off = (cap_used_ + 15u) & ~15ull;
    cap_used_ = off + bytes;
    if (cap_used_ > cap_.size) fail("[ns] capture buffer overflow (%llu > %llu)",
                                    (unsigned long long)cap_used_,
                                    (unsigned long long)cap_.size);
    return off;
}

void NodeSampler::copy_in(VkCommandBuffer cb, uint8_t buf, uint64_t off, uint64_t bytes,
                          uint64_t cap) {
    if (!bytes) return;
    const GpuBuffer& src = buffer_of(buf);
    if (off + bytes > src.size) fail("[ns] span %u+%llu out of buffer", (unsigned)buf,
                                     (unsigned long long)bytes);
    VkMemoryBarrier a{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    a.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    a.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 1, &a, 0, nullptr, 0, nullptr);
    VkBufferCopy rc{off, cap, bytes};
    vkCmdCopyBuffer(cb, src.buf, cap_.buf, 1, &rc);
    VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &b, 0, nullptr, 0, nullptr);
}

void NodeSampler::copy_out(VkCommandBuffer cb, uint64_t off, uint64_t bytes, uint64_t cap) {
    copy_in(cb, nsf::B_ACT, off, bytes, cap);
}

bool NodeSampler::plan(Rec& r, int layer) {
    const uint32_t* pc = r.pc;
    const int E = e_.cfg.n_embd;
    const uint32_t nslot = (uint32_t)std::max(1, e_.cfg.n_expert_used);
    r.nslot = nslot;
    r.layer = layer;
    auto in = [&](uint8_t buf, uint64_t off, uint64_t bytes) {
        if (!bytes) return;
        nsf::Span s;
        s.buf = buf;
        s.off = off;
        s.data.resize((size_t)bytes);
        r.in.push_back(std::move(s));
    };
    auto dyn = [&]() {
        uint64_t n = std::min<uint64_t>(e_.dyn_.size, (uint64_t)kDynBytes);
        in(nsf::B_DYN, 0, n);
        r.dyn_span = (int)r.in.size() - 1;
    };
    switch (r.kind) {
        case NodePc::GemvB:
        case NodePc::GemvB2: {
            uint32_t cols = pc[2], outoff = pc[3], rows = pc[4], flags = pc[5];
            uint32_t stride = pc[7];
            const bool per = (flags & 2u) != 0u;
            uint64_t words = (per ? nslot : 1u) * (cols / 16u);
            in(nsf::B_AQ, 0, words * 16);
            in(nsf::B_ASC, 0, ((per ? nslot : 1u) * (cols / 32u)) * 2);
            in(nsf::B_ASUM, 0, words * 4);
            r.has_out = true;
            r.out_off = (uint64_t)outoff * 4;
            r.out_bytes = ((flags & 4u) ? (uint64_t)nslot * rows : rows) * 4;
            r.moe_weight = true;
            r.wq_bytes = (uint64_t)pc[0] * 16;
            r.ws_bytes = (uint64_t)pc[1] * 2;
            r.stride_uvec = stride;
            r.rows = rows;
            r.cols = cols;
            int fmt = node_pipe_fmt(r.pipe);
            r.has_ws = (fmt == 4 || fmt == 0);
            if (r.has_ws) r.ws_stride_f16 = (fmt == 4) ? stride / 13u : stride / 2u;
            dyn();
            break;
        }
        case NodePc::MoeM8wdf: {
            uint32_t cols = pc[2], outoff = pc[3], rows = pc[4];
            uint32_t stride = pc[7];
            in(nsf::B_AQ, 0, (uint64_t)nslot * (cols / 16u) * 16);
            in(nsf::B_ASC, 0, ((uint64_t)nslot * (cols / 32u)) * 2);
            in(nsf::B_ASUM, 0, (uint64_t)nslot * (cols / 16u) * 4);
            r.has_out = true;
            r.out_off = (uint64_t)outoff * 4;
            r.out_bytes = (uint64_t)nslot * rows * 4;
            r.moe_weight = true;
            r.wq_bytes = (uint64_t)pc[0] * 16;
            r.stride_uvec = stride;
            r.rows = rows;
            r.cols = cols;
            dyn();
            break;
        }
        case NodePc::MoeCm: {
            uint32_t cols = pc[3], outoff = pc[4], rows = pc[5];
            uint32_t stride = pc[6];
            in(nsf::B_AQ, 0, (uint64_t)nslot * (cols / 16u) * 16);
            in(nsf::B_ASC, 0, ((uint64_t)nslot * (cols / 32u)) * 2);
            in(nsf::B_ASUM, 0, (uint64_t)nslot * (cols / 16u) * 4);
            r.has_out = true;
            r.out_off = (uint64_t)outoff * 4;
            r.out_bytes = (uint64_t)nslot * rows * 4;
            r.moe_weight = true;
            r.wq_bytes = (uint64_t)pc[0] * 16;
            r.ws_bytes = (uint64_t)pc[2] * 2;
            r.stride_uvec = stride;
            r.rows = rows;
            r.cols = cols;
            r.has_ws = true;
            r.ws_stride_f16 = stride / 13u;
            dyn();
            break;
        }
        case NodePc::MoeReduce: {
            uint32_t part = pc[0], outoff = pc[1], rows = pc[2];
            in(nsf::B_ACT, (uint64_t)part * 4, (uint64_t)nslot * rows * 4);
            r.has_out = true;
            r.out_off = (uint64_t)outoff * 4;
            r.out_bytes = (uint64_t)rows * 4;
            break;
        }
        case NodePc::GemmDense: {
            uint32_t outoff = pc[2], cols = pc[5], rows = pc[6];
            in(nsf::B_AQ, 0, (uint64_t)cols);
            in(nsf::B_ASC, (uint64_t)pc[4] * 2, (uint64_t)(cols / 32u) * 2);
            r.has_out = true;
            r.out_off = (uint64_t)outoff * 4;
            r.out_bytes = (uint64_t)rows * 4;
            r.dense_weight = true;
            r.wq_bytes = (uint64_t)pc[0] * 16;
            r.ws_bytes = (uint64_t)pc[1] * 2;
            r.rows = rows;
            r.cols = cols;
            break;
        }
        case NodePc::GemvDense: {
            uint32_t cols = pc[4], outoff = pc[5], rows = pc[6];
            in(nsf::B_AQ, (uint64_t)pc[2] * 16, (uint64_t)cols);
            in(nsf::B_ASC, (uint64_t)pc[3] * 2, (uint64_t)(cols / 32u) * 2);
            r.has_out = true;
            r.out_off = (uint64_t)outoff * 4;
            r.out_bytes = (uint64_t)rows * 4;
            r.dense_weight = true;
            r.wq_bytes = (uint64_t)pc[0] * 16;
            r.ws_bytes = (uint64_t)pc[1] * 2;
            r.rows = rows;
            r.cols = cols;
            break;
        }
        case NodePc::RouteChain: {
            uint32_t wf = pc[1], x = pc[2], logits = pc[3], rows = pc[4], cols = pc[5];
            uint32_t bias = pc[9];
            in(nsf::B_ACT, (uint64_t)x * 4, (uint64_t)cols * 4);
            in(nsf::B_WF, (uint64_t)wf * 4, (uint64_t)rows * cols * 4);
            in(nsf::B_WF, (uint64_t)bias * 4, (uint64_t)rows * 4);
            r.has_out = true;
            r.out_off = (uint64_t)logits * 4;
            r.out_bytes = (uint64_t)rows * 4;
            r.has_wf = true;
            r.wf_float = wf;
            r.bias_float = bias;
            r.wf_rows = rows;
            r.wf_cols = cols;
            dyn();
            break;
        }
        default:
            return false;
    }
    return true;
}

void NodeSampler::pre(VkCommandBuffer cb, VkPipeline p, uint32_t gx, uint32_t gy, uint32_t gz,
                      const PC& pc, const char* label, int layer) {
    if (!matches(label)) return;
    Rec r;
    r.pipe = e_.vk.pipeline_name(p);
    r.kind = node_pc_kind(r.pipe);
    if (r.kind == NodePc::Unknown) {
        fail("[ns] node '%s' hit unsupported production pipeline '%s'", node_.c_str(),
             r.pipe.c_str());
        return;
    }
    r.gx = gx;
    r.gy = gy;
    r.gz = gz ? gz : 1u;
    std::memcpy(r.pc, pc.u, sizeof(r.pc));
    if (!plan(r, layer)) {
        fail("[ns] cannot plan node '%s' for pipeline '%s'", node_.c_str(), r.pipe.c_str());
        return;
    }
    for (auto& s : r.in) {
        s.cap = alloc_cap(s.data.size());
        copy_in(cb, s.buf, s.off, s.data.size(), s.cap);
    }
    if (r.has_out) {
        r.pre_cap = alloc_cap(r.out_bytes);
        r.post_cap = alloc_cap(r.out_bytes);
        copy_out(cb, r.out_off, r.out_bytes, r.pre_cap);
    }
    recs_.push_back(std::move(r));
    cur_ = &recs_.back();
}

void NodeSampler::post(VkCommandBuffer cb, VkPipeline, uint32_t, uint32_t, uint32_t, const PC&,
                       const char* label, int) {
    if (!cur_ || !matches(label)) return;
    if (cur_->has_out) copy_out(cb, cur_->out_off, cur_->out_bytes, cur_->post_cap);
    cur_ = nullptr;
}

// ---------------------------------------------------------------------------

static uint64_t fnv1a_file(const std::string& path) {
    // Cheap but collision-resistant fingerprint: first 8 MiB + last 8 MiB + size.
    // A full 9 GB hash costs more than the capture itself; the sample only needs
    // to identify the weight file it was taken from.
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return 0;
    std::vector<uint8_t> buf(8u << 20);
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](size_t n) {
        for (size_t i = 0; i < n; i++) {
            h ^= buf[i];
            h *= 1099511628211ull;
        }
    };
    size_t n0 = std::fread(buf.data(), 1, buf.size(), f);
    mix(n0);
    uint64_t sz = (uint64_t)n0;
#ifdef _WIN32
    long long end = _ftelli64(f);
    if (end < 0) end = 0;
#else
    long long end = (long long)ftello(f);
    if (end < 0) end = 0;
#endif
    if (end > 0) {
        sz = (uint64_t)end;
        long long start = end > (long long)buf.size() ? end - (long long)buf.size() : 0;
#ifdef _WIN32
        bool moved = _fseeki64(f, start, SEEK_SET) == 0;
#else
        bool moved = fseeko(f, (off_t)start, SEEK_SET) == 0;
#endif
        if (moved) {
            size_t n1 = std::fread(buf.data(), 1, buf.size(), f);
            mix(n1);
        }
    }
    std::fclose(f);
    h ^= sz;
    h *= 1099511628211ull;
    return h;
}

static bool atomic_write(const std::string& path, const std::function<void(FILE*)>& body) {
    std::string tmp = path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) return false;
    body(f);
    bool ok = std::fflush(f) == 0;
    ok = (std::fclose(f) == 0) && ok;
    if (!ok) return false;
#ifdef _WIN32
    std::remove(path.c_str());
#endif
    return std::rename(tmp.c_str(), path.c_str()) == 0;
}

void NodeSampler::read_weight(Rec& r) {
    auto push = [&](uint8_t which, uint32_t slot, uint64_t off, uint64_t bytes) {
        if (!bytes) return;
        nsf::Weight w;
        w.which = which;
        w.slot = slot;
        w.off = off;
        w.data.resize((size_t)bytes);
        if (which == 0)
            e_.wq_read(w.data.data(), off, (size_t)bytes);
        else if (which == 1)
            std::memcpy(w.data.data(), (const char*)e_.ws_.ptr + off, (size_t)bytes);
        else
            std::memcpy(w.data.data(), (const char*)e_.wf_.ptr + off, (size_t)bytes);
        r.w.push_back(std::move(w));
    };
    if (r.has_wf) {
        push(2, 0, r.wf_float * 4, (uint64_t)r.wf_rows * r.wf_cols * 4);
        push(2, 1, r.bias_float * 4, (uint64_t)r.wf_rows * 4);
        return;
    }
    if (r.moe_weight) {
        const auto& ds = r.in[(size_t)r.dyn_span].data;
        const uint32_t* dyn = (const uint32_t*)ds.data();
        const uint64_t stride_bytes = (uint64_t)r.stride_uvec * 16;
        for (uint32_t s = 0; s < r.nslot; s++) {
            uint32_t exp = dyn[16u + 2u * s];
            push(0, s, r.wq_bytes + (uint64_t)exp * stride_bytes, stride_bytes);
            if (r.has_ws)
                push(1, s, r.ws_bytes + (uint64_t)exp * r.ws_stride_f16 * 2,
                     (uint64_t)r.ws_stride_f16 * 2);
        }
        return;
    }
    if (r.dense_weight) {
        const uint32_t nblk = (uint32_t)r.cols / 256u;
        const uint64_t bytes = (uint64_t)r.rows * nblk * (uint64_t)fmt_row_uvec(0) * 16u;
        push(0, 0, r.wq_bytes, bytes);
        push(1, 0, r.ws_bytes, (uint64_t)r.rows * ((uint64_t)r.cols / 32u) * 2u);
    }
}

void NodeSampler::finish() {
    if (!on_ || finished_) return;
    finished_ = true;
    e_.vk.invalidate(e_.act_);
    e_.vk.invalidate(e_.aq_);
    e_.vk.invalidate(e_.asc_);
    e_.vk.invalidate(e_.asum_);
    e_.vk.invalidate(e_.dyn_);
    e_.vk.invalidate(e_.wf_);
    e_.vk.invalidate(e_.ws_);
    for (auto& r : recs_) {
        for (auto& s : r.in)
            std::memcpy(s.data.data(), (const char*)cap_.ptr + s.cap, s.data.size());
        read_weight(r);
    }
    nsf::Sample s;
    s.node_id = (uint32_t)node_id_;
    s.node = node_;
    s.E = (uint32_t)e_.cfg.n_embd;
    s.n_expert = (uint32_t)e_.cfg.n_expert;
    s.n_expert_used = (uint32_t)e_.cfg.n_expert_used;
    s.n_ff_exp = (uint32_t)e_.cfg.n_ff_exp;
    s.n_vocab = (uint32_t)e_.cfg.n_vocab;
    s.flags = (s.n_expert > 0) ? 1u : 0u;
    char build[128];
    std::snprintf(build, sizeof build, "aultrai %s (build %d, %s)", AULTRAI_VERSION,
                  (int)AULTRAI_BUILD_NO, AULTRAI_BUILD_STAMP);
    s.build = build;
    char hx[32];
    std::snprintf(hx, sizeof hx, "%016llx", (unsigned long long)fnv1a_file(e_.model_path_));
    s.model_hash = hx;
    uint64_t weight_bytes = 0;
    std::vector<uint64_t> layer_bytes;
    for (auto& r : recs_) {
        if (s.layers.empty() || s.layers.back().index != (uint32_t)r.layer) {
            s.layers.push_back(nsf::Layer{});
            s.layers.back().index = (uint32_t)r.layer;
            layer_bytes.push_back(0);
        }
        uint64_t bytes = 0;
        for (auto& sp : r.in) bytes += sp.data.size();
        for (auto& w : r.w) bytes += w.data.size();
        layer_bytes.back() += bytes;
        nsf::Disp d;
        d.pipe = r.pipe;
        d.gx = r.gx;
        d.gy = r.gy;
        d.gz = r.gz;
        std::memcpy(d.pc, r.pc, sizeof(d.pc));
        d.in = std::move(r.in);
        d.has_out = r.has_out;
        d.out_off = r.out_off;
        if (r.has_out) {
            d.pre.assign((size_t)r.out_bytes, 0);
            d.post.assign((size_t)r.out_bytes, 0);
            std::memcpy(d.pre.data(), (const char*)cap_.ptr + r.pre_cap, (size_t)r.out_bytes);
            std::memcpy(d.post.data(), (const char*)cap_.ptr + r.post_cap, (size_t)r.out_bytes);
        }
        d.w = std::move(r.w);
        s.layers.back().d.push_back(std::move(d));
    }
    for (auto& L : s.layers)
        for (auto& d : L.d)
            for (auto& w : d.w) weight_bytes += w.data.size();
    std::string base = dir_ + "/" + node_;
    std::string spath = base + ".nsample";
    bool ok = atomic_write(spath, [&](FILE* f) { nsf::write_sample(f, s); });
    std::string arr;
    for (size_t i = 0; i < layer_bytes.size(); i++) {
        if (i) arr += ",";
        arr += std::to_string(layer_bytes[i]);
    }
    char js[1024];
    std::snprintf(js, sizeof js,
                  "{\"node\":\"%s\",\"dtype\":\"mixed-quant\",\"layers\":%zu,"
                  "\"E\":%u,\"n_expert\":%u,\"top_k\":%u,\"n_ff_exp\":%u,\"n_vocab\":%u,"
                  "\"weight_bytes\":%llu,\"layer_bytes\":[%s],\"build\":\"%s\",\"model\":\"%s\"}\n",
                  node_.c_str(), s.layers.size(), s.E, s.n_expert, s.n_expert_used, s.n_ff_exp,
                  s.n_vocab, (unsigned long long)weight_bytes, arr.c_str(), s.build.c_str(),
                  s.model_hash.c_str());
    atomic_write(base + ".json", [&](FILE* f) { std::fwrite(js, 1, std::strlen(js), f); });
    // Top-level manifest: list every .nsample in the directory (this process
    // only writes one node, other captures may already be present).
    std::string list;
    std::error_code ec;
    for (auto& de : std::filesystem::directory_iterator(dir_, ec)) {
        if (ec) break;
        std::string fn = de.path().filename().string();
        if (fn.size() > 9 && fn.compare(fn.size() - 9, 9, ".nsample") == 0) {
            if (!list.empty()) list += ",";
            list += "\"" + fn + "\"";
        }
    }
    std::string mj = "{\"format\":\"nsample\",\"version\":1,\"build\":\"" + s.build +
                     "\",\"model\":\"" + s.model_hash + "\",\"files\":[" + list + "]}\n";
    atomic_write(dir_ + "/manifest.json",
                 [&](FILE* f) { std::fwrite(mj.data(), 1, mj.size(), f); });
    logi("[ns] %s: %zu layers, %llu weight bytes -> %s (%s)", node_.c_str(), s.layers.size(),
         (unsigned long long)weight_bytes, spath.c_str(), ok ? "ok" : "WRITE FAILED");
}

}  // namespace aul
