// NODE-SAMPLES replay bench: load a captured node set, dispatch the production
// kernels over every captured layer, and report ms/token + GB/s + correctness.
//
// Usage: node_bench <sample_dir> <node> [iters]
//   AULTRAI_NODE_ITERS overrides iters (default 200).
// Prints one JSON line and a short human line. Exit 1 on a correctness failure.
#include "vk/vk_ctx.h"
#include "model/node_sample_format.h"
#include "model/node_samples.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using namespace aul;

namespace {

constexpr uint64_t kL2GuardBytes = 16ull << 20; // conservative floor above any L2

struct DispPlan {
    NodePc kind = NodePc::Unknown;
    VkPipeline pipe = VK_NULL_HANDLE;
    uint32_t pc[12] = {};
    uint32_t gx = 0, gy = 1, gz = 1;
    bool has_out = false;
    uint64_t out_off = 0;
    std::vector<uint8_t> pre, post;
    std::vector<nsf::Span> in;
    std::vector<nsf::Weight> w;
    uint64_t wq_base = 0, ws_base = 0, wf_bias_floats = 0;
};

struct LayerPlan {
    uint32_t index = 0;
    std::vector<DispPlan> d;
    GpuBuffer wq, ws, wf, aq, asc, asum, dyn;
    VkDescriptorSet ds = VK_NULL_HANDLE;
    bool moe = false;
};

uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

void bind_set(VkDevice dev, VkDescriptorSet ds, GpuBuffer* const* b, int n) {
    VkDescriptorBufferInfo info[kBindingCount];
    VkWriteDescriptorSet wr[kBindingCount];
    for (int i = 0; i < n; i++) info[i] = {b[i]->buf, 0, VK_WHOLE_SIZE};
    for (int i = 0; i < n; i++) {
        wr[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        wr[i].dstSet = ds;
        wr[i].dstBinding = (uint32_t)i;
        wr[i].descriptorCount = 1;
        wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wr[i].pBufferInfo = &info[i];
    }
    vkUpdateDescriptorSets(dev, (uint32_t)n, wr, 0, nullptr);
}

void push_dispatch(VkCommandBuffer cb, const DispPlan& d, VkDescriptorSet ds, VkPipelineLayout pl) {
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, d.pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
    vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PC), d.pc);
    vkCmdDispatch(cb, d.gx, d.gy, d.gz);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: node_bench <dir> <node> [iters]\n");
        return 2;
    }
    const std::string dir = argv[1];
    const std::string node = argv[2];
    int iters = (argc > 3) ? std::atoi(argv[3]) : 200;
    if (const char* e = std::getenv("AULTRAI_NODE_ITERS")) iters = std::atoi(e);
    if (iters < 200) iters = 200;

    nsf::Sample s;
    {
        std::string path = dir + "/" + node + ".nsample";
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) {
            std::fprintf(stderr, "node_bench: cannot open %s\n", path.c_str());
            return 2;
        }
        bool ok = nsf::read_sample(f, s);
        std::fclose(f);
        if (!ok) {
            std::fprintf(stderr, "node_bench: bad sample %s\n", path.c_str());
            return 2;
        }
    }

    VkCtx vk;
    vk.init(false);

    // Pipelines by name (the exact production SPIR-V).
    std::map<std::string, VkPipeline> pipes;
    auto pipe = [&](const std::string& name) -> VkPipeline {
        auto it = pipes.find(name);
        if (it != pipes.end()) return it->second;
        VkPipeline p = vk.make_pipeline(name.c_str(), 32);
        pipes[name] = p;
        return p;
    };

    std::vector<LayerPlan> layers(s.layers.size());
    uint64_t act_bytes = 64 << 10;
    uint64_t weight_bytes = 0;

    // Resolve pipelines and compute the per-layer packing.
    for (size_t li = 0; li < s.layers.size(); li++) {
        LayerPlan& L = layers[li];
        L.index = s.layers[li].index;
        uint64_t wq_sz = 0, ws_sz = 0, wf_sz = 0, aq_sz = 0, asc_sz = 0, asum_sz = 0, dyn_sz = 0;
        for (auto& sd : s.layers[li].d) {
            DispPlan d;
            d.kind = node_pc_kind(sd.pipe);
            if (d.kind == NodePc::Unknown) {
                std::fprintf(stderr, "node_bench: unsupported pipeline '%s'\n", sd.pipe.c_str());
                return 2;
            }
            d.pipe = pipe(sd.pipe);
            std::memcpy(d.pc, sd.pc, sizeof(d.pc));
            d.gx = sd.gx;
            d.gy = sd.gy;
            d.gz = sd.gz ? sd.gz : 1u;
            d.has_out = sd.has_out;
            d.out_off = sd.out_off;
            d.pre = sd.pre;
            d.post = sd.post;
            d.in = sd.in;
            d.w = sd.w;
            if (d.kind == NodePc::GemvB || d.kind == NodePc::GemvB2 ||
                d.kind == NodePc::MoeM8wdf || d.kind == NodePc::MoeCm)
                L.moe = true;
            // pack weights: per dispatch, MoE slots are already 0..k-1
            uint64_t wbase = align_up(wq_sz, 16);
            uint64_t sbase = align_up(ws_sz, 2);
            uint64_t wend = wbase, send = sbase;
            for (auto& w : d.w) {
                if (w.which == 0) {
                    uint64_t off = wbase + (uint64_t)w.slot * w.data.size();
                    wend = std::max(wend, off + w.data.size());
                } else if (w.which == 1) {
                    uint64_t off = sbase + (uint64_t)w.slot * w.data.size();
                    send = std::max(send, off + w.data.size());
                }
            }
            d.wq_base = wbase;
            d.ws_base = sbase;
            wq_sz = wend;
            ws_sz = send;
            // router wf: matrix at 0, bias after
            if (d.kind == NodePc::RouteChain) {
                uint64_t mat = 0, bias = 0;
                for (auto& w : d.w) {
                    if (w.which != 2) continue;
                    if (w.slot == 0) mat = w.data.size();
                    if (w.slot == 1) bias = w.data.size();
                }
                d.wf_bias_floats = mat / 4;
                wf_sz = std::max(wf_sz, mat + bias);
            }
            PcBases bases{d.wq_base, d.ws_base, 0, d.wf_bias_floats};
            node_rewrite_pc(d.kind, d.pc, bases);
            for (auto& in : d.in) {
                switch (in.buf) {
                    case nsf::B_AQ: aq_sz = std::max(aq_sz, in.off + in.data.size()); break;
                    case nsf::B_ASC: asc_sz = std::max(asc_sz, in.off + in.data.size()); break;
                    case nsf::B_ASUM: asum_sz = std::max(asum_sz, in.off + in.data.size()); break;
                    case nsf::B_DYN: dyn_sz = std::max(dyn_sz, in.off + in.data.size()); break;
                    case nsf::B_ACT: act_bytes = std::max(act_bytes, in.off + in.data.size()); break;
                    default: break;
                }
            }
            if (d.has_out) act_bytes = std::max(act_bytes, d.out_off + d.post.size());
            for (auto& w : d.w) weight_bytes += w.data.size();
            L.d.push_back(std::move(d));
        }
        L.wq = vk.alloc(std::max<uint64_t>(wq_sz, 16), "nb_wq", true);
        L.ws = vk.alloc(std::max<uint64_t>(ws_sz, 16), "nb_ws", true);
        L.wf = vk.alloc(std::max<uint64_t>(wf_sz, 16), "nb_wf", true);
        L.aq = vk.alloc(std::max<uint64_t>(aq_sz, 16), "nb_aq", true);
        L.asc = vk.alloc(std::max<uint64_t>(asc_sz, 16), "nb_asc", true);
        L.asum = vk.alloc(std::max<uint64_t>(asum_sz, 16), "nb_asum", true);
        L.dyn = vk.alloc(std::max<uint64_t>(dyn_sz, 64), "nb_dyn", true);
        std::memset(L.wq.ptr, 0, (size_t)L.wq.size);
        std::memset(L.ws.ptr, 0, (size_t)L.ws.size);
        std::memset(L.wf.ptr, 0, (size_t)L.wf.size);
        std::memset(L.aq.ptr, 0, (size_t)L.aq.size);
        std::memset(L.asc.ptr, 0, (size_t)L.asc.size);
        std::memset(L.asum.ptr, 0, (size_t)L.asum.size);
        std::memset(L.dyn.ptr, 0, (size_t)L.dyn.size);
        for (auto& d : L.d) {
            for (auto& in : d.in) {
                GpuBuffer* b = nullptr;
                switch (in.buf) {
                    case nsf::B_AQ: b = &L.aq; break;
                    case nsf::B_ASC: b = &L.asc; break;
                    case nsf::B_ASUM: b = &L.asum; break;
                    case nsf::B_DYN: b = &L.dyn; break;
                    default: break;
                }
                if (b && !in.data.empty())
                    std::memcpy((char*)b->ptr + in.off, in.data.data(), in.data.size());
            }
            for (auto& w : d.w) {
                if (w.which == 0 && !w.data.empty())
                    std::memcpy((char*)L.wq.ptr + d.wq_base + (uint64_t)w.slot * w.data.size(),
                                w.data.data(), w.data.size());
                else if (w.which == 1 && !w.data.empty())
                    std::memcpy((char*)L.ws.ptr + d.ws_base + (uint64_t)w.slot * w.data.size(),
                                w.data.data(), w.data.size());
                else if (w.which == 2 && !w.data.empty()) {
                    uint64_t off = (w.slot == 1) ? d.wf_bias_floats * 4 : 0;
                    std::memcpy((char*)L.wf.ptr + off, w.data.data(), w.data.size());
                }
            }
        }
        if (L.moe && dyn_sz) {
            uint32_t* d = (uint32_t*)L.dyn.ptr;
            const uint32_t nslot = s.n_expert_used;
            const uint32_t map_off = 16u + 2u * nslot;
            const uint32_t co = d[5];
            d[4] = 1; // ntok
            for (uint32_t sl = 0; sl < nslot; sl++) d[16u + 2u * sl] = sl;
            d[map_off] = nslot;
            for (uint32_t e = 0; e <= nslot; e++) d[map_off + 1u + e] = e;
            for (uint32_t e = 0; e < nslot; e++) {
                d[map_off + 2u + 2u * nslot + e] = e;      // list[e] = e
                d[co + 1u + e] = e;                        // compact touched list
                d[co + 513u + e] = e;                      // flat (expert,0) worklist
            }
            d[co] = nslot;
            d[co + 512u] = nslot;
        }
        // Every replay layer is one M=1 token (the graph sets dyn[4] before the
        // submit; dense gemm kernels read it as ntok).
        ((uint32_t*)L.dyn.ptr)[4] = 1;
        vk.flush(L.wq);
        vk.flush(L.ws);
        vk.flush(L.wf);
        vk.flush(L.aq);
        vk.flush(L.asc);
        vk.flush(L.asum);
        vk.flush(L.dyn);
    }

    GpuBuffer act = vk.alloc(act_bytes, "nb_act", true);
    GpuBuffer dummy = vk.alloc(64 << 10, "nb_one", true);
    std::memset(act.ptr, 0, (size_t)act.size);
    std::memset(dummy.ptr, 0, (size_t)dummy.size);
    vk.flush(act);
    vk.flush(dummy);

    // One descriptor set per layer (same 32-binding production layout).
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, (uint32_t)layers.size() * kBindingCount};
    VkDescriptorPoolCreateInfo dci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dci.maxSets = (uint32_t)layers.size();
    dci.poolSizeCount = 1;
    dci.pPoolSizes = &ps;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    if (vkCreateDescriptorPool(vk.dev, &dci, nullptr, &pool) != VK_SUCCESS) {
        std::fprintf(stderr, "node_bench: descriptor pool failed\n");
        return 2;
    }
    for (auto& L : layers) {
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &vk.dsl;
        if (vkAllocateDescriptorSets(vk.dev, &ai, &L.ds) != VK_SUCCESS) {
            std::fprintf(stderr, "node_bench: descriptor set failed\n");
            return 2;
        }
        GpuBuffer* b[kBindingCount];
        b[0] = &L.wq;
        b[1] = &L.ws;
        b[2] = &L.wf;
        b[3] = &act;
        b[4] = &L.aq;
        b[5] = &L.asc;
        b[6] = &L.dyn;
        for (int i = 7; i < kBindingCount; i++) b[i] = &dummy;
        for (int i = 9; i <= 23; i++) b[i] = &L.wq;
        b[24] = &L.asum;
        bind_set(vk.dev, L.ds, b, kBindingCount);
    }

    auto one = [&](const DispPlan& d, VkDescriptorSet ds) {
        VkCommandBuffer c = vk.begin(true);
        push_dispatch(c, d, ds, vk.pl);
        vk.end(c);
        vk.submit(c);
        vk.wait();
        vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &c);
    };

    // ---- correctness pass: replay each layer, compare to the captured output.
    uint64_t mismatches = 0, checked = 0;
    double max_abs = 0.0;
    for (size_t li = 0; li < layers.size(); li++) {
        LayerPlan& L = layers[li];
        for (auto& d : L.d) {
            if (d.has_out) {
                std::memcpy((char*)act.ptr + d.out_off, d.pre.data(), d.pre.size());
                vk.flush_range(act, d.out_off, d.pre.size());
            }
            for (size_t k = 0; k < d.in.size(); k++) {
                const auto& in = d.in[k];
                if (in.buf == nsf::B_ACT && !in.data.empty()) {
                    std::memcpy((char*)act.ptr + in.off, in.data.data(), in.data.size());
                    vk.flush_range(act, in.off, in.data.size());
                }
            }
            one(d, L.ds);
            if (!d.has_out) continue;
            vk.invalidate_range(act, d.out_off, d.post.size());
            const char* got = (const char*)act.ptr + d.out_off;
            checked++;
            if (std::memcmp(got, d.post.data(), d.post.size()) != 0) {
                mismatches++;
                size_t nf = d.post.size() / 4;
                const float* g = (const float*)got;
                const float* r = (const float*)d.post.data();
                for (size_t i = 0; i < nf; i++) {
                    double ad = std::fabs((double)g[i] - (double)r[i]);
                    if (ad > max_abs) max_abs = ad;
                }
            }
        }
    }

    // ---- timing: all layers, all dispatches, `iters` times.
    VkCommandBuffer cb = vk.begin(true);
    for (int it = 0; it < iters; it++) {
        for (size_t li = 0; li < layers.size(); li++) {
            LayerPlan& L = layers[li];
            for (auto& d : L.d) {
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, d.pipe);
                vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &L.ds,
                                        0, nullptr);
                vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PC), d.pc);
                vkCmdDispatch(cb, d.gx, d.gy, d.gz);
                vk.barrier(cb);
            }
        }
    }
    vk.end(cb);
    double t0 = now_ms();
    vk.submit(cb);
    vk.wait();
    double t1 = now_ms();
    double ms_tok = (t1 - t0) / (double)iters;
    bool l2_ok = weight_bytes >= kL2GuardBytes;
    double gbps = (l2_ok && ms_tok > 0) ? (double)weight_bytes / (ms_tok * 1e6) : 0.0;

    std::printf(
        "{\"m\":\"node_bench\",\"node\":\"%s\",\"layers\":%zu,\"iters\":%d,"
        "\"weight_bytes\":%llu,\"ms_per_token\":%.4f,\"gbps\":%s%.3f%s,"
        "\"l2_guard_bytes\":%llu,\"l2_ok\":%s,\"checked\":%llu,\"mismatch\":%llu,"
        "\"max_abs_diff\":%.6g,\"build\":\"%s\",\"model\":\"%s\"}\n",
        s.node.c_str(), layers.size(), iters, (unsigned long long)weight_bytes, ms_tok,
        l2_ok ? "" : "null", gbps, l2_ok ? "" : "", (unsigned long long)kL2GuardBytes,
        l2_ok ? "true" : "false", (unsigned long long)checked, (unsigned long long)mismatches,
        max_abs, s.build.c_str(), s.model_hash.c_str());
    std::printf("%s: %.3f ms/token, %llu bytes, %s%.1f GB/s, %llu/%llu exact\n", node.c_str(),
                ms_tok, (unsigned long long)weight_bytes, l2_ok ? "" : "(L2 guard) ", gbps,
                (unsigned long long)(checked - mismatches), (unsigned long long)checked);
    std::fflush(stdout);

    vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cb);
    vkDestroyDescriptorPool(vk.dev, pool, nullptr);
    for (auto& kv : pipes) vkDestroyPipeline(vk.dev, kv.second, nullptr);
    for (auto& L : layers) {
        vk.release(L.wq);
        vk.release(L.ws);
        vk.release(L.wf);
        vk.release(L.aq);
        vk.release(L.asc);
        vk.release(L.asum);
        vk.release(L.dyn);
    }
    vk.release(act);
    vk.release(dummy);
    vk.shutdown();
    return (mismatches == 0) ? 0 : 1;
}
