// NODE-SAMPLES: env-gated capture of one decode-graph node into a .nsample set,
// plus the shared PC-relocation helpers used by the replay bench.
#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include <vulkan/vulkan.h>
#include "model/internal.h"
#include "model/node_sample_format.h"
#include "vk/vk_ctx.h"

namespace aul {
class Engine;

// Production pipeline families a captured dispatch can belong to.
enum class NodePc : uint8_t {
    GemvB,      // gemv_{q4k,q5k,q6k,q8}_moe_b
    GemvB2,     // gemv_{q4k,q6k}_moe_b2
    MoeM8wdf,   // moe_gemm_q4k_m8wdf
    MoeCm,      // moe_gemm_q6k_cm
    MoeReduce,  // moe_reduce_b
    GemmDense,  // gemm_q8_0 (dense)
    GemvDense,  // gemv_q8_0 (dense / head)
    RouteChain, // route_chain mode 2
    Unknown
};

NodePc node_pc_kind(const std::string& pipe);
// Q8_0 (0), Q4_K (1), Q5_K (2), Q6_K (4) for the pipelines we capture.
int node_pipe_fmt(const std::string& pipe);
// Recognized AULTRAI_DUMP_NODE values; returns the node index or -1.
int node_id_of_name(const std::string& node);
const char* node_name_of_id(int id);
// Node a graph dispatch label belongs to (nullptr for non-node dispatches).
const char* node_of_label(const char* label);

// Relocated bases (bytes for wq/ws; float units for wf) applied to a captured
// push-constant block. Only the fields the captured kernels use are touched.
struct PcBases {
    uint64_t wq = 0, ws = 0;
    uint64_t wf = 0, wf_bias = 0;
};
void node_rewrite_pc(NodePc kind, uint32_t pc[12], const PcBases& b);

// ---- inline helpers (shared by the engine capture and the replay bench) ----
namespace nsdetail {
inline bool has(const std::string& s, const char* t) { return s.find(t) != std::string::npos; }
}
inline NodePc node_pc_kind(const std::string& p) {
    using nsdetail::has;
    if (has(p, "moe_reduce_b")) return NodePc::MoeReduce;
    if (has(p, "moe_gemm_q4k_m8wdf")) return NodePc::MoeM8wdf;
    if (has(p, "moe_gemm_q6k_cm")) return NodePc::MoeCm;
    if (has(p, "moe_b2")) return NodePc::GemvB2;
    if (has(p, "gemv_q4k_moe_b") || has(p, "gemv_q5k_moe_b") || has(p, "gemv_q6k_moe_b") ||
        has(p, "gemv_q8_moe_b"))
        return NodePc::GemvB;
    if (has(p, "route_chain")) return NodePc::RouteChain;
    if (p == "gemm_q8_0") return NodePc::GemmDense;
    if (p == "gemv_q8_0") return NodePc::GemvDense;
    return NodePc::Unknown;
}
inline int node_pipe_fmt(const std::string& p) {
    using nsdetail::has;
    if (has(p, "q4k")) return 1;
    if (has(p, "q5k")) return 2;
    if (has(p, "q6k")) return 4;
    return 0;
}
inline int node_id_of_name(const std::string& n) {
    static const char* kNames[] = {"moe_down", "moe_up", "moe_gate", "qkv",       "wo",
                                   "attn_gate", "shexp", "router", "head", "dense_ff"};
    for (int i = 0; i < 10; i++)
        if (n == kNames[i]) return i;
    return -1;
}
inline const char* node_name_of_id(int id) {
    static const char* kNames[] = {"moe_down", "moe_up", "moe_gate", "qkv",       "wo",
                                   "attn_gate", "shexp", "router", "head", "dense_ff"};
    return (id >= 0 && id < 10) ? kNames[id] : "?";
}
inline const char* node_of_label(const char* label) {
    if (!label) return nullptr;
    using nsdetail::has;
    std::string s(label);
    if (has(s, "shexp")) {
        if (has(s, "swiglu") || has(s, "shexp add")) return nullptr;
        return "shexp";
    }
    if (s == "pre gemm qkv" || s == "pre gemm k" || s == "pre gemm v") return "qkv";
    if (s == "pre gemm wo") return "wo";
    if (s == "pre attn gate") return "attn_gate";
    if (has(s, "head gemv")) return "head";
    if (has(s, "route_chain") || has(s, "pre moe router") || has(s, "pre moe route_b"))
        return "router";
    if (has(s, "moe")) {
        if (has(s, "gate")) return "moe_gate";
        if (has(s, "up")) return "moe_up";
        if (has(s, "down") || has(s, "dn sum")) return "moe_down";
        return nullptr;
    }
    if (s == "pre gemm gate" || s == "pre gemm up" || s == "pre gemm down") return "dense_ff";
    return nullptr;
}
inline void node_rewrite_pc(NodePc k, uint32_t pc[12], const PcBases& b) {
    switch (k) {
        case NodePc::GemvB:
        case NodePc::GemvB2:
            pc[0] = (uint32_t)(b.wq / 16);
            pc[1] = (uint32_t)(b.ws / 2);
            break;
        case NodePc::MoeM8wdf:
            pc[0] = (uint32_t)(b.wq / 16);
            break;
        case NodePc::MoeCm:
            pc[0] = (uint32_t)(b.wq / 16);
            pc[2] = (uint32_t)(b.ws / 2);
            break;
        case NodePc::GemmDense:
        case NodePc::GemvDense:
            pc[0] = (uint32_t)(b.wq / 16);
            pc[1] = (uint32_t)(b.ws / 2);
            break;
        case NodePc::RouteChain:
            pc[1] = (uint32_t)b.wf;
            pc[9] = (uint32_t)b.wf_bias;
            break;
        default:
            break;
    }
}

// Captures one node of the M=1 decode graph. Engine is a friend.
class NodeSampler {
public:
    NodeSampler(Engine& e, std::string node, std::string dir);
    ~NodeSampler();
    bool active() const { return on_; }
    bool matches(const char* label) const;
    void pre(VkCommandBuffer cb, VkPipeline p, uint32_t gx, uint32_t gy, uint32_t gz, const PC& pc,
             const char* label, int layer);
    void post(VkCommandBuffer cb, VkPipeline p, uint32_t gx, uint32_t gy, uint32_t gz, const PC& pc,
              const char* label, int layer);
    void finish();

private:
    struct Rec {
        int layer = 0;
        std::string pipe;
        NodePc kind = NodePc::Unknown;
        uint32_t gx = 0, gy = 1, gz = 1;
        uint32_t pc[12] = {};
        std::vector<nsf::Span> in;
        bool has_out = false;
        uint64_t out_off = 0;
        uint64_t out_bytes = 0;
        uint64_t pre_cap = 0, post_cap = 0;
        std::vector<nsf::Weight> w;   // data filled in finish()
        // weight descriptor params (resolved in finish())
        bool moe_weight = false, dense_weight = false, has_ws = false, has_wf = false;
        uint64_t wq_bytes = 0, ws_bytes = 0;   // base byte offset into wq_/ws_
        uint32_t stride_uvec = 0, nslot = 1;
        uint32_t rows = 0, cols = 0;
        uint64_t wf_float = 0, bias_float = 0;
        uint32_t wf_rows = 0, wf_cols = 0;
        int dyn_span = -1;            // index into `in`
        uint32_t ws_stride_f16 = 0;
    };

    bool plan(Rec& r, int layer);
    uint64_t alloc_cap(uint64_t bytes);
    void copy_in(VkCommandBuffer cb, uint8_t buf, uint64_t off, uint64_t bytes, uint64_t cap);
    void copy_out(VkCommandBuffer cb, uint64_t off, uint64_t bytes, uint64_t cap);
    const GpuBuffer& buffer_of(uint8_t buf) const;
    void read_weight(Rec& r);

    Engine& e_;
    std::string node_, dir_;
    int node_id_ = -1;
    bool on_ = false, finished_ = false;
    GpuBuffer cap_;
    uint64_t cap_used_ = 0;
    std::vector<Rec> recs_;
    Rec* cur_ = nullptr;
};

}  // namespace aul
