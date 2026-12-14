#include "model/ds41_streamer.h"
#include "model/internal.h"
#include "vk/iq3xxs_tables.h"
#include <algorithm>
#include <cstring>
#include <thread>

namespace aul {

namespace {

uint64_t make_exp_key(int layer, uint32_t expert) {
    return ((uint64_t)(uint32_t)layer << 32) | (uint64_t)expert;
}

uint64_t round_up64(uint64_t v, uint64_t a) {
    return (v + a - 1) & ~(a - 1);
}

// Repack one expert's [rows, cols] slice from raw GGUF format (IQ1_M=29, IQ2_XXS=16, IQ2_XS=17)
// into the native SoA uvec4 layout expected by gemv_iq*_moe_b.comp.
void repack_expert_slice(uint32_t ggml_type, const uint8_t* src, uint32_t rows, uint32_t cols,
                         uint8_t* dst) {
    const uint32_t nblk = cols / 256u;
    if (ggml_type == 29) { // IQ1_M: 56 B -> 80 B
        const uint64_t row_bytes = (uint64_t)nblk * 80u;
        memset(dst, 0, (size_t)(rows * row_bytes));
        for (uint32_t r = 0; r < rows; r++) {
            const uint8_t* sr = src + (size_t)r * nblk * 56u;
            uint8_t* dr = dst + (size_t)r * row_bytes;
            for (uint32_t k = 0; k < nblk; k++) {
                const uint8_t* b = sr + (size_t)k * 56u;
                uint8_t* o = dr + (size_t)k * 80u;
                memcpy(o, b + 48, 8);
                for (int g = 0; g < 8; g++) {
                    memcpy(o + 16 + g * 8 + 0, b + 4 * g, 4);
                    memcpy(o + 16 + g * 8 + 4, b + 32 + 2 * g, 2);
                }
            }
        }
    } else if (ggml_type == 16) { // IQ2_XXS: 66 B -> 80 B
        const uint64_t row_bytes = (uint64_t)nblk * 80u;
        memset(dst, 0, (size_t)(rows * row_bytes));
        for (uint32_t r = 0; r < rows; r++) {
            const uint8_t* sr = src + (size_t)r * nblk * 66u;
            uint8_t* dr = dst + (size_t)r * row_bytes;
            for (uint32_t k = 0; k < nblk; k++) {
                const uint8_t* b = sr + (size_t)k * 66u;
                uint8_t* o = dr + (size_t)k * 80u;
                for (int g = 0; g < 8; g++) {
                    uint32_t gridw, auxw;
                    memcpy(&gridw, b + 2 + 8 * g, 4);
                    memcpy(&auxw, b + 6 + 8 * g, 4);
                    memcpy(o + 8 * g, &gridw, 4);
                    for (int l = 0; l < 4; l++) {
                        uint32_t idx = (auxw >> (7 * l)) & 127u;
                        o[8 * g + 4 + l] =
                            (uint8_t)((kIq3xxsTbl[256 + (idx >> 2)] >> ((idx & 3) * 8)) & 0xFF);
                    }
                    o[64 + g] = (uint8_t)((auxw >> 28) & 0xF);
                }
                memcpy(o + 72, b, 2);
            }
        }
    } else if (ggml_type == 17) { // IQ2_XS: 74 B -> 96 B
        const uint64_t row_bytes = (uint64_t)nblk * 96u;
        memset(dst, 0, (size_t)(rows * row_bytes));
        for (uint32_t r = 0; r < rows; r++) {
            const uint8_t* sr = src + (size_t)r * nblk * 74u;
            uint8_t* dr = dst + (size_t)r * row_bytes;
            for (uint32_t k = 0; k < nblk; k++) {
                const uint8_t* b = sr + (size_t)k * 74u;
                uint8_t* o = dr + (size_t)k * 96u;
                uint16_t d16;
                memcpy(&d16, b, 2);
                for (int g = 0; g < 8; g++) {
                    uint8_t* rec = o + g * 12;
                    uint32_t gi[4], sg[4];
                    for (int l = 0; l < 4; l++) {
                        uint16_t q16;
                        memcpy(&q16, b + 2 + 8 * g + 2 * l, 2);
                        gi[l] = q16 & 511u;
                        uint32_t idx = q16 >> 9;
                        sg[l] = (kIq3xxsTbl[256 + (idx >> 2)] >> ((idx & 3) * 8)) & 0xFF;
                    }
                    uint32_t w0 = gi[0] | (gi[1] << 9) | (gi[2] << 18) | ((gi[3] & 31u) << 27);
                    uint32_t w1 = (gi[3] >> 5) | (sg[0] << 4) | (sg[1] << 12) | (sg[2] << 20);
                    uint32_t w2 = sg[3] | ((uint32_t)b[66 + g] << 8) | ((uint32_t)d16 << 16);
                    memcpy(rec + 0, &w0, 4);
                    memcpy(rec + 4, &w1, 4);
                    memcpy(rec + 8, &w2, 4);
                }
            }
        }
    } else {
        fail("Ds41Streamer: unsupported routed expert type %u (%s)",
             ggml_type, gguf_type_name(ggml_type));
    }
}

} // namespace

Ds41Streamer::~Ds41Streamer() { shutdown(); }

void Ds41Streamer::shutdown() {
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

bool Ds41Streamer::init_experts(const GGUF& gguf,
                                 int n_layers,
                                 int n_experts,
                                 int n_embd,
                                 int n_ff_exp,
                                 GpuBuffer* slot_buf,
                                 uint64_t host_ram_budget_bytes,
                                 std::string& err) {
    err.clear();
    gguf_ = &gguf;
    slot_buf_ = slot_buf;
    n_layers_ = n_layers;
    n_experts_ = n_experts;
    n_embd_ = n_embd;
    n_ff_exp_ = n_ff_exp;
    layer_locs_.resize((size_t)n_layers);

    uint64_t max_slot = 0;
    for (int i = 0; i < n_layers; i++) {
        std::string p = "blk." + std::to_string(i) + ".";
        Ds41ExpertLoc& L = layer_locs_[(size_t)i];
        L.gate = gguf.find(p + "ffn_gate_exps.weight");
        L.up   = gguf.find(p + "ffn_up_exps.weight");
        L.down = gguf.find(p + "ffn_down_exps.weight");
        if (!L.gate || !L.up || !L.down) {
            err = "missing routed expert tensors in layer " + std::to_string(i);
            return false;
        }
        L.fmt_ge = native_fmt_of(L.gate->type);
        L.fmt_ue = native_fmt_of(L.up->type);
        L.fmt_de = native_fmt_of(L.down->type);
        uint64_t gb = (uint64_t)(n_embd / 256) * native_row_bytes(L.gate->type) * (uint64_t)n_ff_exp;
        uint64_t ub = (uint64_t)(n_embd / 256) * native_row_bytes(L.up->type)   * (uint64_t)n_ff_exp;
        uint64_t db = (uint64_t)(n_ff_exp / 256) * native_row_bytes(L.down->type) * (uint64_t)n_embd;
        L.ge_stride = (uint32_t)(gb / 16u);
        L.ue_stride = (uint32_t)(ub / 16u);
        L.de_stride = (uint32_t)(db / 16u);
        L.total_bytes = round_up64(gb + ub + db, 256u);
        max_slot = std::max(max_slot, L.total_bytes);
    }
    slot_bytes_ = max_slot;
    if (!slot_buf_ || slot_buf_->size < slot_bytes_ * 16u) {
        err = "GPU expert slot buffer too small";
        return false;
    }
    num_gpu_slots_ = (uint32_t)(slot_buf_->size / slot_bytes_);
    gpu_slots_.resize(num_gpu_slots_);
    gpu_lru_.clear();
    gpu_map_.clear();
    for (uint32_t s = 0; s < num_gpu_slots_; s++) {
        gpu_slots_[s].key = UINT64_MAX;
        gpu_slots_[s].slot = s;
        gpu_lru_.push_back(s);
    }

    max_ram_entries_ = (size_t)std::max<uint64_t>(64u, host_ram_budget_bytes / slot_bytes_);
    logi("[ds41-stream] expert slot size %.2f MB | GPU cache: %u slots (%.2f GiB) | Host LRU: %zu slots (%.2f GiB)",
         (double)slot_bytes_ / 1048576.0,
         num_gpu_slots_, (double)(num_gpu_slots_ * slot_bytes_) / (1024.0 * 1024.0 * 1024.0),
         max_ram_entries_, (double)(max_ram_entries_ * slot_bytes_) / (1024.0 * 1024.0 * 1024.0));
    return true;
}

void Ds41Streamer::repack_single_expert(int layer, uint32_t expert, std::vector<uint8_t>& out) {
    const Ds41ExpertLoc& L = layer_locs_[(size_t)layer];
    out.resize((size_t)L.total_bytes);

    auto read_and_pack = [&](const GGUFTensor* t, uint32_t rows, uint32_t cols,
                             uint64_t dst_byte_off) {
        const uint64_t raw_row = (uint64_t)(cols / 256u) * gguf_type_block_bytes(t->type);
        const uint64_t raw_exp = raw_row * rows;
        std::vector<uint8_t> raw((size_t)raw_exp);
        gguf_->read_tensor(*t, (uint64_t)expert * raw_exp, raw.data(), (size_t)raw_exp);
        repack_expert_slice(t->type, raw.data(), rows, cols, out.data() + dst_byte_off);
        stat_ssd_reads++;
        stat_ssd_bytes += raw_exp;
    };

    const uint64_t ge_off = 0;
    const uint64_t ue_off = (uint64_t)L.ge_stride * 16u;
    const uint64_t de_off = ue_off + (uint64_t)L.ue_stride * 16u;
    read_and_pack(L.gate, (uint32_t)n_ff_exp_, (uint32_t)n_embd_, ge_off);
    read_and_pack(L.up,   (uint32_t)n_ff_exp_, (uint32_t)n_embd_, ue_off);
    read_and_pack(L.down, (uint32_t)n_embd_,   (uint32_t)n_ff_exp_, de_off);
}

const std::vector<uint8_t>& Ds41Streamer::fetch_expert_soa(int layer, uint32_t expert) {
    const uint64_t key = make_exp_key(layer, expert);
    auto it = ram_map_.find(key);
    if (it != ram_map_.end()) {
        stat_ram_hits++;
        ram_lru_.splice(ram_lru_.begin(), ram_lru_, it->second);
        return it->second->blob;
    }
    if (ram_lru_.size() >= max_ram_entries_ && !ram_lru_.empty()) {
        auto last = std::prev(ram_lru_.end());
        ram_map_.erase(last->key);
        ram_lru_.pop_back();
    }
    ram_lru_.push_front(RamEntry{key, {}});
    auto front = ram_lru_.begin();
    repack_single_expert(layer, expert, front->blob);
    ram_map_[key] = front;
    return front->blob;
}

void Ds41Streamer::stage_layer_experts(int layer,
                                        const uint32_t* experts,
                                        int k,
                                        Ds41GpuSlotInfo* out_slots) {
    const Ds41ExpertLoc& L = layer_locs_[(size_t)layer];
    for (int s = 0; s < k; s++) {
        uint64_t key = make_exp_key(layer, experts[s]);
        auto it = gpu_map_.find(key);
        if (it != gpu_map_.end()) gpu_slots_[*it->second].pinned_this_step = true;
    }
    uint8_t* gpu_base = static_cast<uint8_t*>(slot_buf_->ptr);
    struct StageJob {
        uint32_t slot = 0;
        uint32_t exp = 0;
        const std::vector<uint8_t>* blob = nullptr;
        std::vector<uint8_t> fetched;
        bool need_fetch = false;
    };
    std::vector<StageJob> jobs;
    jobs.reserve((size_t)k);
    for (int s = 0; s < k; s++) {
        const uint32_t exp_id = experts[s];
        const uint64_t key = make_exp_key(layer, exp_id);
        uint32_t chosen_slot = 0;
        auto it = gpu_map_.find(key);
        if (it != gpu_map_.end()) {
            stat_gpu_hits++;
            chosen_slot = *it->second;
            gpu_lru_.splice(gpu_lru_.begin(), gpu_lru_, it->second);
        } else {
            auto rit = gpu_lru_.rbegin();
            while (rit != gpu_lru_.rend() && gpu_slots_[*rit].pinned_this_step) ++rit;
            chosen_slot = (rit != gpu_lru_.rend()) ? *rit : gpu_lru_.back();
            if (gpu_slots_[chosen_slot].key != UINT64_MAX)
                gpu_map_.erase(gpu_slots_[chosen_slot].key);
            gpu_slots_[chosen_slot].key = key;
            gpu_slots_[chosen_slot].pinned_this_step = true;
            auto lit = std::find(gpu_lru_.begin(), gpu_lru_.end(), chosen_slot);
            gpu_lru_.splice(gpu_lru_.begin(), gpu_lru_, lit);
            gpu_map_[key] = gpu_lru_.begin();
            jobs.push_back(StageJob{chosen_slot, exp_id});
        }
        const uint32_t base_uvec = (uint32_t)(((uint64_t)chosen_slot * slot_bytes_) / 16u);
        out_slots[s].slot        = chosen_slot;
        out_slots[s].ge_uvec_off = base_uvec;
        out_slots[s].ue_uvec_off = base_uvec + L.ge_stride;
        out_slots[s].de_uvec_off = base_uvec + L.ge_stride + L.ue_stride;
    }
    // Resolve host-LRU hits, then fetch all misses from disk in parallel (they are
    // independent pread/repack jobs; previously 6 sequential reads per layer).
    for (auto& j : jobs) {
        auto it = ram_map_.find(make_exp_key(layer, j.exp));
        if (it != ram_map_.end()) {
            stat_ram_hits++;
            ram_lru_.splice(ram_lru_.begin(), ram_lru_, it->second);
            j.blob = &it->second->blob;
        } else {
            j.need_fetch = true;
        }
    }
    {
        const bool par = getenv("AULTRAI_DS41_NO_PARFETCH") == nullptr;
        std::vector<std::thread> th;
        for (auto& j : jobs) {
            if (!j.need_fetch) continue;
            if (!par) {
                j.fetched.resize((size_t)L.total_bytes);
                repack_single_expert(layer, j.exp, j.fetched);
                continue;
            }
            th.emplace_back([this, layer, &j]() {
                j.fetched.resize((size_t)layer_locs_[(size_t)layer].total_bytes);
                repack_single_expert(layer, j.exp, j.fetched);
            });
        }
        for (auto& t : th) t.join();
    }
    for (auto& j : jobs) {
        const std::vector<uint8_t>* src = j.blob;
        if (!src) {
            const uint64_t key = make_exp_key(layer, j.exp);
            if (ram_lru_.size() >= max_ram_entries_ && !ram_lru_.empty()) {
                auto last = std::prev(ram_lru_.end());
                ram_map_.erase(last->key);
                ram_lru_.pop_back();
            }
            ram_lru_.push_front(RamEntry{key, std::move(j.fetched)});
            ram_map_[key] = ram_lru_.begin();
            src = &ram_lru_.front().blob;
        }
        memcpy(gpu_base + (uint64_t)j.slot * slot_bytes_, src->data(), src->size());
    }
    for (int s = 0; s < k; s++)
        gpu_slots_[out_slots[s].slot].pinned_this_step = false;
}

bool Ds41Streamer::init_engram(const GGUF& gguf,
                                int n_engram_layers,
                                int heads_per_layer,
                                int head_dim,
                                std::string& err) {
    err.clear();
    gguf_ = &gguf;
    engram_tensor_ = gguf.find("per_layer_token_embd.weight");
    if (!engram_tensor_) {
        err = "per_layer_token_embd.weight not found in GGUF shards";
        return false;
    }
    engram_layers_ = n_engram_layers;
    engram_heads_per_layer_ = heads_per_layer;
    engram_head_dim_ = head_dim;
    engram_row_bytes_ = (uint64_t)(head_dim / 32) * 18u; // IQ4_NL = 18 B / 32 elems
    const size_t total_heads = (size_t)n_engram_layers * (size_t)heads_per_layer;
    pending_rows_.assign(total_heads, 0);
    engram_out_.assign(total_heads * (size_t)head_dim, 0.0f);
    eng_stop_ = false;
    eng_has_job_ = false;
    eng_done_ = true;
    eng_thread_ = std::thread(&Ds41Streamer::engram_worker, this);
    logi("[ds41-stream] async SSD Engram reader armed (%d layers x %d heads x %d dim, %llu B/row)",
         engram_layers_, engram_heads_per_layer_, engram_head_dim_,
         (unsigned long long)engram_row_bytes_);
    return true;
}

void Ds41Streamer::engram_worker() {
    std::vector<uint8_t> raw((size_t)engram_row_bytes_);
    for (;;) {
        std::unique_lock<std::mutex> lk(eng_mu_);
        eng_cv_.wait(lk, [&] { return eng_stop_ || eng_has_job_; });
        if (eng_stop_) return;
        const size_t n = pending_rows_.size();
        lk.unlock();

        for (size_t i = 0; i < n; i++) {
            gguf_->read_tensor(*engram_tensor_, pending_rows_[i] * engram_row_bytes_,
                               raw.data(), (size_t)engram_row_bytes_);
            dequant_blocks(20, raw.data(), engram_head_dim_,
                           engram_out_.data() + i * (size_t)engram_head_dim_);
        }

        lk.lock();
        eng_has_job_ = false;
        eng_done_ = true;
        eng_cv_.notify_all();
    }
}

void Ds41Streamer::prefetch_engram(const uint64_t* rows, int count) {
    if (!engram_tensor_ || count <= 0) return;
    std::lock_guard<std::mutex> lk(eng_mu_);
    pending_rows_.assign(rows, rows + count);
    eng_done_ = false;
    eng_has_job_ = true;
    eng_cv_.notify_one();
}

void Ds41Streamer::collect_engram(int engram_layer_idx, float* dst) {
    if (!engram_tensor_) return;
    std::unique_lock<std::mutex> lk(eng_mu_);
    eng_cv_.wait(lk, [&] { return eng_done_; });
    const size_t floats_per_layer = (size_t)engram_heads_per_layer_ * (size_t)engram_head_dim_;
    memcpy(dst, engram_out_.data() + (size_t)engram_layer_idx * floats_per_layer,
           floats_per_layer * sizeof(float));
}

} // namespace aul
