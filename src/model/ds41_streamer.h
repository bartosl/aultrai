// DeepSeek-V4.1 3-tier disk-to-Vulkan expert streamer + async SSD Engram reader.
//   Tier 1: Vulkan GPU slot buffer (hot experts, ~3.5 GiB -> ~360 expert slots).
//   Tier 2: Host RAM LRU cache (~38 GiB on 64 GiB machine -> ~4,400 experts).
//   Tier 3: Direct NVMe pread_file() + native SoA repack from shards 00002..00005.
//   Engram: Async background thread prefetching 48 x 144 B IQ4_NL rows per token.
#pragma once
#include "gguf.h"
#include "vk/vk_ctx.h"
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <list>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace aul {

struct Ds41ExpertLoc {
    const GGUFTensor* gate = nullptr;
    const GGUFTensor* up   = nullptr;
    const GGUFTensor* down = nullptr;
    uint8_t fmt_ge = 0, fmt_ue = 0, fmt_de = 0;
    uint32_t ge_stride = 0, ue_stride = 0, de_stride = 0; // uvec4 units per expert
    uint64_t total_bytes = 0; // aligned SoA slot bytes (gate + up + down)
};

struct Ds41GpuSlotInfo {
    uint32_t slot = 0;
    uint32_t ge_uvec_off = 0; // offset inside GPU slot pool in uvec4 units
    uint32_t ue_uvec_off = 0;
    uint32_t de_uvec_off = 0;
};

class Ds41Streamer {
public:
    // Defined inline so header-only users (loader_check) do not need the .cpp.
    ~Ds41Streamer() { shutdown(); }
    void shutdown() {
        if (eng_thread_.joinable()) {
            {
                std::lock_guard<std::mutex> lk(eng_mu_);
                eng_stop_ = true;
                eng_cv_.notify_all();
            }
            eng_thread_.join();
        }
        gpu_map_.clear();
        gpu_lru_.clear();
        gpu_slots_.clear();
        ram_map_.clear();
        ram_lru_.clear();
    }

    // Initialize expert slot pool (in GPU buffer `slot_buf`) + Host RAM LRU cache.
    bool init_experts(const GGUF& gguf,
                      int n_layers,
                      int n_experts,
                      int n_embd,
                      int n_ff_exp,
                      GpuBuffer* slot_buf,
                      uint64_t host_ram_budget_bytes,
                      std::string& err);

    // Ensure `experts[0..k-1]` for `layer` are resident in GPU slots (fetching
    // from Host LRU or NVMe SSD on miss) and fill `out_slots[0..k-1]`.
    void stage_layer_experts(int layer,
                             const uint32_t* experts,
                             int k,
                             Ds41GpuSlotInfo* out_slots);

    // Initialize async SSD reader for `per_layer_token_embd.weight` (IQ4_NL).
    bool init_engram(const GGUF& gguf,
                     int n_engram_layers,
                     int heads_per_layer,
                     int head_dim,
                     std::string& err);

    // Kick off async NVMe read + IQ4_NL dequant for `rows[0..total_heads-1]`.
    void prefetch_engram(const uint64_t* rows, int count);

    // Wait for prefetched Engram rows of `engram_layer_idx` (0 or 1) and copy
    // `heads_per_layer * head_dim` floats into `dst`.
    void collect_engram(int engram_layer_idx, float* dst);

    const Ds41ExpertLoc& layer_loc(int layer) const { return layer_locs_[(size_t)layer]; }
    uint64_t slot_bytes() const { return slot_bytes_; }

    uint64_t stat_gpu_hits = 0;
    uint64_t stat_ram_hits = 0;
    std::atomic<uint64_t> stat_ssd_reads{0};
    std::atomic<uint64_t> stat_ssd_bytes{0};

private:
    const GGUF* gguf_ = nullptr;
    GpuBuffer* slot_buf_ = nullptr;
    int n_layers_ = 0;
    int n_experts_ = 0;
    int n_embd_ = 0;
    int n_ff_exp_ = 0;
    uint64_t slot_bytes_ = 0;
    uint32_t num_gpu_slots_ = 0;
    std::vector<Ds41ExpertLoc> layer_locs_;

    // Tier 1: GPU Slot LRU
    struct GpuSlotMeta {
        uint64_t key = UINT64_MAX;
        uint32_t slot = 0;
        bool pinned_this_step = false;
    };
    std::vector<GpuSlotMeta> gpu_slots_;
    std::list<uint32_t> gpu_lru_;
    std::unordered_map<uint64_t, std::list<uint32_t>::iterator> gpu_map_;

    // Tier 2: Host RAM LRU
    size_t max_ram_entries_ = 0;
    struct RamEntry {
        uint64_t key = 0;
        std::vector<uint8_t> blob;
    };
    std::list<RamEntry> ram_lru_;
    std::unordered_map<uint64_t, std::list<RamEntry>::iterator> ram_map_;

    const std::vector<uint8_t>& fetch_expert_soa(int layer, uint32_t expert);
    void repack_single_expert(int layer, uint32_t expert, std::vector<uint8_t>& out);

    // Async Engram worker
    const GGUFTensor* engram_tensor_ = nullptr;
    int engram_layers_ = 0;
    int engram_heads_per_layer_ = 0;
    int engram_head_dim_ = 0;
    uint64_t engram_row_bytes_ = 0;
    std::vector<uint64_t> pending_rows_;
    std::vector<float> engram_out_;
    std::mutex eng_mu_;
    std::condition_variable eng_cv_;
    bool eng_has_job_ = false;
    bool eng_done_ = true;
    bool eng_stop_ = false;
    std::thread eng_thread_;
    void engram_worker();
};

} // namespace aul
