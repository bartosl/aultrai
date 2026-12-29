// Persistent per-conversation context checkpoint + generic in-RAM multi-slot
// prefix cache (standard KV layout: [kv_slot][kv_head][pos][head_dim]).
// Stores active KV slices plus optional recurrent/conv/PLE/shortconv/MTP/DS41
// state buffers, so consecutive chat turns, tool rounds, and image follow-ups
// skip redundant prefill across all standard architectures.
#include "model.h"
#include "common.h"
#include "platform.h"
#include "server/chats.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <cstdio>
#include <mutex>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;

namespace aul {

namespace {

struct ContextCkptHeader {
    char magic[8];
    uint32_t version;
    uint32_t header_bytes;
    uint64_t file_bytes;
    uint64_t model_size;
    uint64_t model_mtime;
    uint32_t model_path_len;
    uint32_t arch_len;
    uint32_t n_layers;
    uint32_t n_embd;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t ctx;
    uint32_t layout_version;
    uint32_t kv_layout; // 0 = standard [slot][kvh][ctx][hd]
    uint32_t n_ids;
    uint32_t kv_len;
    uint32_t kv_slots;
    uint32_t kv_row_bytes;
    uint32_t rope_pos;
    uint32_t reserved_slot;
    uint32_t g_mtp_h_len;    // optional MTP_H bytes (0 on v3 / non-MTP checkpoints)
    uint32_t reserved_u32[4];
    uint32_t g_ssm_state_len;
    uint32_t g_ssm_conv_len;
    uint32_t g_act_ple_len;
    uint32_t g_sc_state_len;
    uint32_t g_ple_hist_buf_len;
    uint32_t g_ds41_state_len;
    uint32_t gd_dspark_ctx_done;
    uint32_t gd_dspark_layers;
    uint32_t gd_hctx_len;
    uint32_t gd_hctxn_len;
    uint32_t gd_ctxk_len;
    uint32_t gd_ctxv_len;
};

constexpr char kMagic[8] = {'A', 'U', 'L', 'T', 'X', 'C', 'T', 'X'};
constexpr uint32_t kVersion = 3u;

bool valid_common(const ContextCkptHeader& h) {
    if (h.model_path_len == 0u || h.model_path_len > 4096u) return false;
    if (h.arch_len == 0u || h.arch_len > 256u) return false;
    if (h.n_ids == 0u || h.n_ids > 10000000u) return false;
    if (h.kv_len != h.n_ids) return false;
    if (h.kv_slots == 0u || h.kv_slots > 4096u) return false;
    if (h.kv_row_bytes == 0u || h.kv_row_bytes > (1u << 20)) return false;
    if (h.ctx == 0u || h.kv_len > h.ctx) return false;
    if (h.kv_layout != 0u) return false;
    return true;
}

template <typename T>
void write_vec(std::ofstream& f, const std::vector<T>& v) {
    if (!v.empty())
        f.write(reinterpret_cast<const char*>(v.data()),
                (std::streamsize)(v.size() * sizeof(T)));
}

template <typename T>
bool read_vec(std::ifstream& f, std::vector<T>& v, size_t n) {
    v.resize(n);
    if (n)
        f.read(reinterpret_cast<char*>(v.data()), (std::streamsize)(n * sizeof(T)));
    return (bool)f;
}

bool file_stat(const std::string& path, uint64_t* size, uint64_t* mtime) {
    uint64_t s = 0, m = 0;
    if (!plat::file_size(path, s)) return false;
    (void)plat::file_mtime_ns(path, m);
    if (size) *size = s;
    if (mtime) *mtime = m;
    return true;
}

void set_err(std::string* err, const std::string& msg) {
    if (err) *err = msg;
}

bool write_header(std::ofstream& f, const ContextCkptHeader& h) {
    f.write(reinterpret_cast<const char*>(&h), sizeof(h));
    return (bool)f;
}


std::string norm_ckpt_path(std::string s) {
    for (char& c : s) {
        if (c == '\\') c = '/';
#ifdef _WIN32
        else if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
#endif
    }
    return s;
}
std::string path_base_norm(const std::string& s) {
    const std::string n = norm_ckpt_path(s);
    const size_t sl = n.rfind('/');
    return sl == std::string::npos ? n : n.substr(sl + 1);
}
bool same_model_id(const std::string& saved, const std::string& cur, uint64_t saved_sz, uint64_t cur_sz) {
    if (saved == cur || norm_ckpt_path(saved) == norm_ckpt_path(cur)) return true;
    return saved_sz != 0 && cur_sz != 0 && saved_sz == cur_sz && path_base_norm(saved) == path_base_norm(cur);
}
bool is_api_context_dir_path(const std::string& path) {
    const fs::path p(path);
    if (!p.has_parent_path()) return false;
    const fs::path parent = p.parent_path();
    if (parent.filename().string() == ".context") return true;
    if (const char* env = std::getenv("AULTRAI_CONTEXT_DIR"); env && *env) {
        std::string a = norm_ckpt_path(parent.string()), b = norm_ckpt_path(std::string(env));
        while (a.size() > 1 && a.back() == '/') a.pop_back();
        while (b.size() > 1 && b.back() == '/') b.pop_back();
        if (a == b) return true;
    }
    return false;
}
bool is_shared_prefix_ckpt(const std::string& path) {
    const std::string fn = path_base_norm(path);
    return fn.find("__sysprefix_") != std::string::npos || fn.find("__toolsprefix_") != std::string::npos;
}
std::string ckpt_tools_kind(const std::string& path) {
    const std::string fn = path_base_norm(path);
    auto ends_with = [&](const char* suf) {
        const size_t sl = std::strlen(suf);
        return fn.size() >= sl && fn.compare(fn.size() - sl, sl, suf) == 0;
    };
    if (ends_with("_notools.bin")) return "notools";
    if (ends_with("_tools.bin") || fn == "context.bin") return "tools";
    return {};
}
std::vector<std::string> list_sibling_context_bins(const std::string& primary_path, size_t max_files = 16u) {
    if (is_shared_prefix_ckpt(primary_path)) return {};
    const fs::path p(primary_path);
    if (!p.has_parent_path()) return {};
    const fs::path dir = p.parent_path();
    const std::string skip_norm = norm_ckpt_path(primary_path);
    const std::string want_kind = ckpt_tools_kind(primary_path);
    if (!is_api_context_dir_path(primary_path)) {
        if (want_kind.empty()) return {};
        const fs::path legacy = dir / (want_kind == "tools" ? "context.bin" : "context_notools.bin");
        if (norm_ckpt_path(legacy.string()) == skip_norm) return {};
        std::error_code ec;
        if (fs::is_regular_file(legacy, ec)) return {legacy.string()};
        return {};
    }
    std::vector<std::pair<fs::file_time_type, std::string>> found;
    std::error_code ec;
    for (auto it = fs::directory_iterator(dir, fs::directory_options::skip_permission_denied, ec);
         !ec && it != fs::directory_iterator(); it.increment(ec)) {
        if (!it->is_regular_file(ec) || it->path().extension() != ".bin") continue;
        const std::string s = it->path().string();
        if (norm_ckpt_path(s) == skip_norm || is_shared_prefix_ckpt(s)) continue;
        if (!want_kind.empty() && ckpt_tools_kind(s) != want_kind) continue;
        std::error_code tec;
        found.push_back({tec ? fs::file_time_type::min() : it->last_write_time(tec), s});
    }
    std::sort(found.begin(), found.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    std::vector<std::string> out;
    for (size_t i = 0; i < std::min(found.size(), max_files); i++) out.push_back(std::move(found[i].second));
    return out;
}
std::string ckpt_model_slug(const std::string& model_path) {
    size_t slash = model_path.find_last_of("/\\");
    std::string base = (slash == std::string::npos) ? model_path : model_path.substr(slash + 1);
    if (base.size() > 5) {
        std::string tail = base.substr(base.size() - 5);
        for (char& c : tail) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
        if (tail == ".gguf") base.resize(base.size() - 5);
    }
    std::string slug;
    bool prev_us = false;
    for (unsigned char ch : base) {
        const bool ok = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
                        (ch >= '0' && ch <= '9') || ch == '-' || ch == '.' || ch == '_';
        if (ok) {
            if (ch == '_' && prev_us) continue;
            slug.push_back((char)ch); prev_us = (ch == '_');
        } else if (!slug.empty() && !prev_us) { slug.push_back('_'); prev_us = true; }
        if (slug.size() >= 64u) break;
    }
    while (!slug.empty() && (slug.back() == '_' || slug.back() == '.' || slug.back() == '-')) slug.pop_back();
    while (!slug.empty() && (slug.front() == '_' || slug.front() == '.' || slug.front() == '-')) slug.erase(0, 1);
    return slug;
}
size_t sweep_orphan_tmp_files(const fs::path& dir) {
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return 0u;
    size_t removed = 0u; uint64_t freed = 0ull;
    for (auto it = fs::directory_iterator(dir, fs::directory_options::skip_permission_denied, ec);
         !ec && it != fs::directory_iterator(); it.increment(ec)) {
        if (!it->is_regular_file(ec)) continue;
        const std::string ext = it->path().extension().string();
        std::error_code sec;
        const uint64_t sz = (uint64_t)it->file_size(sec);
        if (ext != ".tmp" && !(ext == ".bin" && !sec && sz == 0ull)) continue;
        std::error_code rec;
        if (fs::remove(it->path(), rec) && !rec) { removed++; if (!sec) freed += sz; }
    }
    if (removed > 0u)
        logi("[ckpt] boot sweep: removed %zu orphan temp/empty file(s), freed %.1f MB in %s",
             removed, (double)freed / 1048576.0, dir.string().c_str());
    return removed;
}
void ensure_boot_sweep_once(const std::string& ckpt_path) {
    if (ckpt_path.empty() || !is_api_context_dir_path(ckpt_path)) return;
    const fs::path dir = fs::path(ckpt_path).parent_path();
    const std::string key = norm_ckpt_path(dir.string());
    static std::mutex mu;
    static std::unordered_set<std::string> swept;
    { std::lock_guard<std::mutex> lk(mu); if (swept.count(key)) return; swept.insert(key); }
    (void)sweep_orphan_tmp_files(dir);
}
void prune_context_cache_dir(const std::string& just_saved_path) {
    if (!is_api_context_dir_path(just_saved_path)) return;
    ensure_boot_sweep_once(just_saved_path);
    double max_gb = 16.0; bool enforce_gb = true;
    if (const char* ev = std::getenv("AULTRAI_CONTEXT_MAX_GB")) {
        const double v = std::atof(ev);
        if (v <= 0.0) enforce_gb = false; else max_gb = v;
    }
    const uint64_t budget_bytes = enforce_gb ? (uint64_t)(max_gb * 1024.0 * 1024.0 * 1024.0) : 0ull;
    size_t max_shared = 8u;
    if (const char* ev = std::getenv("AULTRAI_MAX_SHARED_ANCHORS")) {
        const int v = std::atoi(ev);
        max_shared = (v <= 0) ? 0u : (size_t)v;
    }
    if (!enforce_gb && max_shared == 0u) return;
    const fs::path dir = fs::path(just_saved_path).parent_path();
    const std::string protect_norm = norm_ckpt_path(just_saved_path);
    struct Entry { fs::path path; uint64_t size; fs::file_time_type mtime; bool is_shared; bool is_protected; bool removed; };
    std::vector<Entry> entries; uint64_t total_bytes = 0; size_t shared_count = 0; std::error_code ec;
    for (auto it = fs::directory_iterator(dir, fs::directory_options::skip_permission_denied, ec);
         !ec && it != fs::directory_iterator(); it.increment(ec)) {
        if (!it->is_regular_file(ec) || it->path().extension() != ".bin") continue;
        std::error_code sec, tec;
        const uint64_t sz = (uint64_t)it->file_size(sec);
        if (sec) continue;
        const std::string s = it->path().string();
        const bool sh = is_shared_prefix_ckpt(s);
        total_bytes += sz; if (sh) shared_count++;
        entries.push_back({it->path(), sz, tec ? fs::file_time_type::min() : it->last_write_time(tec), sh, norm_ckpt_path(s) == protect_norm, false});
    }
    if (max_shared > 0u && shared_count > max_shared) {
        std::vector<size_t> sidx;
        for (size_t i = 0; i < entries.size(); i++) if (entries[i].is_shared) sidx.push_back(i);
        std::sort(sidx.begin(), sidx.end(), [&](size_t a, size_t b) { return entries[a].mtime < entries[b].mtime; });
        size_t removed_anc = 0; uint64_t freed_anc = 0;
        for (size_t idx : sidx) {
            if (shared_count <= max_shared) break;
            if (entries[idx].is_protected) continue;
            std::error_code rec;
            if (fs::remove(entries[idx].path, rec) && !rec) {
                entries[idx].removed = true; total_bytes -= entries[idx].size; freed_anc += entries[idx].size; shared_count--; removed_anc++;
            }
        }
        if (removed_anc > 0)
            logi("[ckpt] pruned %zu stale shared anchor(s), freed %.1f MB (cap %zu)",
                 removed_anc, (double)freed_anc / 1048576.0, max_shared);
    }
    if (!enforce_gb || total_bytes <= budget_bytes || entries.size() <= 1u) return;
    std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
        if (a.is_shared != b.is_shared) return !a.is_shared && b.is_shared;
        return a.mtime < b.mtime;
    });
    size_t removed = 0; uint64_t freed = 0;
    for (Entry& e : entries) {
        if (total_bytes <= budget_bytes) break;
        if (e.removed || e.is_protected) continue;
        std::error_code rec;
        if (fs::remove(e.path, rec) && !rec) { e.removed = true; total_bytes -= e.size; freed += e.size; removed++; }
    }
    if (removed > 0)
        logi("[ckpt] LRU pruned %zu old checkpoint(s), freed %.1f MB (budget %.2f GB)",
             removed, (double)freed / 1048576.0, max_gb);
}

} // namespace

// ---------------------------------------------------------------------------
// Generic In-RAM Multi-Slot Prefix Cache (standard KV + recurrent/PLE state)
// ---------------------------------------------------------------------------

void Engine::rebuild_ple_tok(const std::vector<int32_t>& ids) {
    ple_tok_.clear();
    if (!caps_.qwen4 || cfg.ple_ngram <= 1 || ids.empty()) return;
    const size_t keep = (size_t)(cfg.ple_ngram - 1);
    const int32_t eos = cfg.ple_eos;
    size_t start = (ids.size() > keep) ? (ids.size() - keep) : 0u;
    for (size_t i = start; i < ids.size(); i++) {
        if (ids[i] == eos) {
            ple_tok_.clear();
        } else {
            ple_tok_.push_back(ids[i]);
        }
    }
}

void Engine::live_kv_record(uint32_t p0, const int32_t* ids, const uint64_t* img_tags, size_t n) {
    if (!ids || n == 0u) return;
    if (live_kv_img_.size() != live_kv_ids_.size())
        live_kv_img_.assign(live_kv_ids_.size(), 0ull);
    if ((size_t)p0 < live_kv_ids_.size()) {
        live_kv_ids_.resize((size_t)p0);
        live_kv_img_.resize((size_t)p0);
    } else if ((size_t)p0 > live_kv_ids_.size()) {
        live_kv_ids_.clear();
        live_kv_img_.clear();
        return;
    }
    live_kv_ids_.insert(live_kv_ids_.end(), ids, ids + n);
    if (img_tags)
        live_kv_img_.insert(live_kv_img_.end(), img_tags, img_tags + n);
    else
        live_kv_img_.insert(live_kv_img_.end(), n, 0ull);
}

std::vector<uint64_t> Engine::prefix_build_img_tags(size_t prompt_len) const {
    std::vector<uint64_t> tags(prompt_len, 0ull);
    if (!prompt_mrope_ || !vision_ || tok_img_.empty() || img_emb_.empty()) return tags;
    const size_t per_img = (size_t)vision_->config().tokens * (size_t)vision_->config().proj_dim;
    if (per_img == 0u) return tags;
    const size_t n_imgs = img_emb_.size() / per_img;
    std::vector<uint64_t> per_img_hash(n_imgs, 0ull);
    for (size_t im = 0u; im < n_imgs; im++) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(img_emb_.data() + im * per_img);
        const size_t nwords = (per_img * sizeof(float)) / 8u;
        const uint64_t* pw = reinterpret_cast<const uint64_t*>(p);
        uint64_t h = 14695981039346656037ull;
        for (size_t w = 0u; w < nwords; w++) {
            h ^= pw[w];
            h *= 1099511628211ull;
        }
        per_img_hash[im] = h | 1ull;
    }
    const size_t lim = std::min(prompt_len, tok_img_.size());
    for (size_t i = 0u; i < lim; i++) {
        const int32_t im = tok_img_[i];
        if (im >= 0 && (size_t)im < n_imgs) tags[i] = per_img_hash[(size_t)im];
    }
    return tags;
}

uint64_t Engine::prefix_img_sig(const std::vector<uint64_t>& tags, size_t len) {
    const size_t lim = std::min(len, tags.size());
    bool any = false;
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0u; i < lim; i++) {
        const uint64_t v = tags[i];
        if (v != 0ull) {
            any = true;
            h ^= (v ^ ((uint64_t)i * 0x9E3779B97F4A7C15ull));
            h *= 1099511628211ull;
        }
    }
    return any ? (h | 1ull) : 0ull;
}

uint32_t Engine::prefix_find_anchor_len(const std::vector<int32_t>& prompt) const {
    if (prompt.size() < 300u) return 0u;
    const size_t limit = prompt.size() - 16u;
    int32_t delim = -1;
    bool include_delim = true;
    if (tok.muse) {
        delim = tok.eot_id >= 0 ? tok.eot_id : tok.token_id("<|eot|>");
    } else if (tok.gemma4) {
        delim = tok.token_id("<turn|>");
    } else if (tok.llama3_chat) {
        delim = tok.token_id("<|eot_id|>");
    } else if (tok.granite) {
        delim = tok.token_id("<|end_of_text|>");
    } else if (tok.ds41 || tok.r1_qwen_template || tok.ds_chat) {
        delim = tok.token_id("<\xEF\xBD\x9C" "User" "\xEF\xBD\x9C" ">");
        include_delim = false;
    } else if (tok.inkling) {
        delim = tok.token_id("<|message_user|>");
        include_delim = false;
    } else {
        delim = tok.token_id("<|im_end|>");
        if (delim < 0) delim = tok.eot_id;
    }
    if (delim < 0) return 0u;
    for (size_t i = 256u; i < limit; i++) {
        if (prompt[i] == delim) return (uint32_t)(include_delim ? (i + 1u) : i);
    }
    return 0u;
}

uint32_t Engine::prefix_find_turn_end_len(const std::vector<int32_t>& prompt) const {
    if (prompt.size() < 32u) return 0u;
    int32_t im_end = tok.token_id("<|im_end|>");
    if (im_end < 0) im_end = tok.eot_id;
    if (im_end < 0) return 0u;
    for (size_t i = prompt.size() - 1u; i >= 16u; i--) {
        if (prompt[i] == im_end) {
            const uint32_t len = (uint32_t)(i + 1u);
            if (len < prompt.size()) return len;
        }
        if (i == 16u) break;
    }
    return 0u;
}

uint32_t Engine::prefix_match_any(const std::vector<int32_t>& prompt,
                                  const std::vector<uint64_t>& img_tags,
                                  int* out_slot) const {
    if (out_slot) *out_slot = -1;
    if (prompt.size() < 2u) return 0u;
    uint32_t best_len = 0u;
    int best_slot = -1;
    for (int i = 0; i < (int)prefix_slots_.size(); i++) {
        const PrefixSlot& s = prefix_slots_[(size_t)i];
        const size_t n = s.ids.size();
        if (!s.valid || n == 0u || n >= prompt.size()) continue;
        if (n <= (size_t)best_len) continue;
        if (!std::equal(s.ids.begin(), s.ids.end(), prompt.begin())) continue;
        if (prefix_img_sig(img_tags, n) != s.img_sig) continue;
        const bool vram_ok = (n <= live_kv_ids_.size()) &&
                             (n <= live_kv_img_.size()) &&
                             std::equal(s.ids.begin(), s.ids.end(), live_kv_ids_.begin()) &&
                             std::equal(img_tags.begin(), img_tags.begin() + (long)n, live_kv_img_.begin());
        const bool ram_kv_ok = !s.kv_k.empty() && !s.kv_v.empty() && s.kv_slots > 0u && (s.img_sig == 0ull);
        if (!vram_ok && !ram_kv_ok) continue;
        best_len = (uint32_t)n;
        best_slot = i;
    }
    if (best_slot >= 0) {
        if (out_slot) *out_slot = best_slot;
        return best_len;
    }
    return 0u;
}

void Engine::prefix_restore_slot(int slot) {
    if (slot < 0 || slot >= (int)prefix_slots_.size()) return;
    PrefixSlot& sl = prefix_slots_[(size_t)slot];
    sl.stamp = ++prefix_tick_;
    const size_t n = sl.ids.size();
    const bool vram_ok = (n <= live_kv_ids_.size()) &&
                         (n <= live_kv_img_.size()) &&
                         std::equal(sl.ids.begin(), sl.ids.end(), live_kv_ids_.begin()) &&
                         (prefix_img_sig(live_kv_img_, n) == sl.img_sig);
    if (!vram_ok && !sl.kv_k.empty() && !sl.kv_v.empty() && sl.kv_slots > 0u &&
        sl.img_sig == 0ull && kc_.buf && vc_.buf && sl.kv_row_bytes > 0u) {
        const uint64_t row_bytes = (uint64_t)sl.kv_row_bytes;
        const uint64_t active_per_head = (uint64_t)n * row_bytes;
        const uint64_t total_need = (uint64_t)sl.kv_slots * (uint64_t)cfg.n_kv_heads * active_per_head;
        if (total_need == sl.kv_k.size() && total_need == sl.kv_v.size()) {
            const double tk0 = now_ms();
            uint64_t src_off = 0u;
            for (uint32_t s = 0u; s < sl.kv_slots; s++) {
                for (uint32_t hh = 0u; hh < (uint32_t)cfg.n_kv_heads; hh++) {
                    const uint64_t dst_off = ((uint64_t)s * (uint64_t)cfg.n_kv_heads + hh) *
                                             (uint64_t)cfg.ctx * row_bytes;
                    std::memcpy((uint8_t*)kc_.ptr + dst_off, sl.kv_k.data() + src_off, (size_t)active_per_head);
                    std::memcpy((uint8_t*)vc_.ptr + dst_off, sl.kv_v.data() + src_off, (size_t)active_per_head);
                    vk.flush_range(kc_, dst_off, active_per_head);
                    vk.flush_range(vc_, dst_off, active_per_head);
                    src_off += active_per_head;
                }
            }
            live_kv_ids_ = sl.ids;
            live_kv_img_.assign(n, 0ull);
            logi("[prefix] anchor KV restored from RAM (%zu tokens, %.1f MB in %.1f ms)",
                 n, (double)(sl.kv_k.size() + sl.kv_v.size()) / 1048576.0, now_ms() - tk0);
        }
    }
    auto restore_buf = [&](GpuBuffer& b, uint64_t off, const std::vector<uint8_t>& src) {
        if (src.empty() || !b.buf || off + src.size() > b.size) return;
        std::memcpy((uint8_t*)b.ptr + off, src.data(), src.size());
        vk.flush_range(b, off, (uint64_t)src.size());
    };
    restore_buf(ssm_state_, 0u, sl.ssm_state);
    restore_buf(ssm_conv_, 0u, sl.ssm_conv);
    restore_buf(act_, (uint64_t)act_off_.PLE_HIST * 4ull, sl.act_ple);
    restore_buf(act_, (uint64_t)act_off_.SC_STATE * 4ull, sl.act_sc);
    restore_buf(ple_hist_, 0u, sl.ple_hist_buf);
    restore_buf(act_, (uint64_t)act_off_.MTP_H * 4ull, sl.mtp_h);
    ple_tok_ = sl.ple_tok;
    pos_ = (uint32_t)n;
    rope_pos_ = sl.rope_pos;
}

void Engine::prefix_store_slot(const std::vector<int32_t>& ids, bool is_anchor, uint64_t img_sig) {
    if (ids.empty() || !kc_.buf || !vc_.buf || cfg.ctx <= 0) return;
    auto capture_buf = [&](GpuBuffer& b, uint64_t off, uint64_t nbytes, std::vector<uint8_t>& dst) {
        dst.clear();
        if (!nbytes || !b.buf || off + nbytes > b.size) return;
        vk.invalidate_range(b, off, nbytes);
        dst.resize((size_t)nbytes);
        std::memcpy(dst.data(), (const uint8_t*)b.ptr + off, (size_t)nbytes);
    };
    auto capture_state = [&](PrefixSlot& dst) {
        dst.valid = true;
        dst.ids = ids;
        dst.img_sig = img_sig;
        dst.rope_pos = rope_pos_;
        dst.ple_tok = ple_tok_;
        capture_buf(ssm_state_, 0u, ssm_state_.buf ? ssm_state_.size : 0u, dst.ssm_state);
        capture_buf(ssm_conv_, 0u, ssm_conv_.buf ? ssm_conv_.size : 0u, dst.ssm_conv);
        if (caps_.qwen4 && act_.buf && act_off_.total > act_off_.PLE_HIST) {
            const uint64_t ple_bytes = (uint64_t)((size_t)(cfg.ple_conv - 1) * (size_t)cfg.ple_ngram *
                                                  (size_t)cfg.hc_count * (size_t)cfg.n_embd) * 4ull;
            capture_buf(act_, (uint64_t)act_off_.PLE_HIST * 4ull, ple_bytes, dst.act_ple);
        }
        if (caps_.shortconv && act_.buf && act_off_.total > act_off_.SC_STATE) {
            const uint64_t sc_bytes = (uint64_t)(act_off_.total - act_off_.SC_STATE) * 4ull;
            capture_buf(act_, (uint64_t)act_off_.SC_STATE * 4ull, sc_bytes, dst.act_sc);
        }
        capture_buf(ple_hist_, 0u, ple_hist_.buf ? ple_hist_.size : 0u, dst.ple_hist_buf);
        if (has_mtp_ && act_.buf) {
            const uint64_t mh_bytes = (uint64_t)cfg.n_embd * (uint64_t)(caps_.qwen4 ? cfg.hc_count : 1) * 4ull;
            capture_buf(act_, (uint64_t)act_off_.MTP_H * 4ull, mh_bytes, dst.mtp_h);
        }
    };
    auto capture_anchor_kv = [&](PrefixSlot& dst) {
        if (!is_anchor || img_sig != 0ull || !kc_.buf || !vc_.buf || cfg.ctx <= 0) return;
        uint64_t max_mb = 1024ull;
        if (const char* ev = getenv("AULTRAI_ANCHOR_KV_MAX_MB")) {
            const long long v = std::atoll(ev);
            max_mb = (v > 0) ? (uint64_t)v : 0ull;
        }
        if (max_mb == 0ull) return;
        const uint64_t row_bytes = (uint64_t)cfg.head_dim * 2ull;
        const uint64_t slot_bytes = (uint64_t)cfg.n_kv_heads * (uint64_t)cfg.ctx * row_bytes;
        if (slot_bytes == 0u || (kc_.size % slot_bytes) != 0u || vc_.size != kc_.size) return;
        const uint32_t kv_slots = (uint32_t)(kc_.size / slot_bytes);
        if (kv_slots == 0u) return;
        const uint64_t active_per_head = (uint64_t)ids.size() * row_bytes;
        const uint64_t side_bytes = (uint64_t)kv_slots * (uint64_t)cfg.n_kv_heads * active_per_head;
        const uint64_t total_kv = side_bytes * 2ull;
        if (total_kv == 0ull || total_kv > max_mb * 1048576ull) return;
        const double tk0 = now_ms();
        dst.kv_k.resize((size_t)side_bytes);
        dst.kv_v.resize((size_t)side_bytes);
        dst.kv_slots = kv_slots;
        dst.kv_row_bytes = (uint32_t)row_bytes;
        uint64_t dst_off = 0u;
        for (uint32_t s = 0u; s < kv_slots; s++) {
            for (uint32_t hh = 0u; hh < (uint32_t)cfg.n_kv_heads; hh++) {
                const uint64_t src_off = ((uint64_t)s * (uint64_t)cfg.n_kv_heads + hh) *
                                         (uint64_t)cfg.ctx * row_bytes;
                vk.invalidate_range(kc_, src_off, active_per_head);
                vk.invalidate_range(vc_, src_off, active_per_head);
                std::memcpy(dst.kv_k.data() + dst_off, (const uint8_t*)kc_.ptr + src_off, (size_t)active_per_head);
                std::memcpy(dst.kv_v.data() + dst_off, (const uint8_t*)vc_.ptr + src_off, (size_t)active_per_head);
                dst_off += active_per_head;
            }
        }
        logi("[prefix] anchor KV backed up to RAM (%zu tokens, %.1f MB in %.1f ms)",
             ids.size(), (double)total_kv / 1048576.0, now_ms() - tk0);
    };

    for (auto& s : prefix_slots_) {
        if (s.valid && s.ids.size() == ids.size() && s.img_sig == img_sig &&
            std::equal(s.ids.begin(), s.ids.end(), ids.begin())) {
            capture_state(s);
            s.is_anchor = s.is_anchor || is_anchor;
            s.stamp = ++prefix_tick_;
            if (s.is_anchor && s.kv_k.empty()) capture_anchor_kv(s);
            return;
        }
    }
    PrefixSlot ns;
    ns.is_anchor = is_anchor;
    ns.stamp = ++prefix_tick_;
    capture_state(ns);
    capture_anchor_kv(ns);
    constexpr size_t kMaxAnchors = 4u;
    constexpr size_t kMaxRolling = 6u;
    size_t cnt_same = 0u;
    int oldest = -1;
    uint64_t oldest_stamp = UINT64_MAX;
    for (int i = 0; i < (int)prefix_slots_.size(); i++) {
        if (prefix_slots_[(size_t)i].is_anchor == is_anchor) {
            cnt_same++;
            if (prefix_slots_[(size_t)i].stamp < oldest_stamp) {
                oldest_stamp = prefix_slots_[(size_t)i].stamp;
                oldest = i;
            }
        }
    }
    const size_t cap = is_anchor ? kMaxAnchors : kMaxRolling;
    if (cnt_same >= cap && oldest >= 0) {
        prefix_slots_[(size_t)oldest] = std::move(ns);
    } else {
        prefix_slots_.push_back(std::move(ns));
    }
}

// ---------------------------------------------------------------------------
// Persistent Disk Context Checkpoint (context.bin)
// ---------------------------------------------------------------------------

bool Engine::context_checkpoint_save_generic(const std::string& path,
                                             const std::vector<int32_t>& ids,
                                             uint64_t* out_bytes,
                                             std::string* err) {
    if (out_bytes) *out_bytes = 0;
    if (err) err->clear();
    if (path.empty() || ids.empty()) { set_err(err, "empty path or ids"); return false; }
    if (!kc_.buf || !vc_.buf || kc_.size == 0 || vc_.size != kc_.size ||
        cfg.ctx <= 0 || cfg.n_kv_heads <= 0 || cfg.head_dim <= 0) {
        set_err(err, "KV cache unavailable");
        return false;
    }
    if (ids.size() > (size_t)cfg.ctx) {
        set_err(err, "prompt length outside KV context");
        return false;
    }
    const uint64_t row_bytes = (uint64_t)cfg.head_dim * 2ull;
    const uint64_t slot_bytes = (uint64_t)cfg.n_kv_heads * (uint64_t)cfg.ctx * row_bytes;
    if (slot_bytes == 0 || (kc_.size % slot_bytes) != 0) {
        set_err(err, "unexpected KV cache layout");
        return false;
    }
    const uint32_t kv_slots = (uint32_t)(kc_.size / slot_bytes);
    if (kv_slots == 0u) { set_err(err, "zero KV slots"); return false; }

    uint32_t ssm_n = 0, conv_n = 0, act_ple_n = 0, sc_n = 0, ple_buf_n = 0, ds41_n = 0, mtp_h_n = 0;
    if (ssm_state_.buf && ssm_state_.size) {
        if (ssm_state_.size > UINT32_MAX) { set_err(err, "ssm_state too large"); return false; }
        ssm_n = (uint32_t)ssm_state_.size;
    }
    if (ssm_conv_.buf && ssm_conv_.size) {
        if (ssm_conv_.size > UINT32_MAX) { set_err(err, "ssm_conv too large"); return false; }
        conv_n = (uint32_t)ssm_conv_.size;
    }
    if (caps_.qwen4 && act_.buf && act_off_.total > act_off_.PLE_HIST) {
        const uint32_t ple_n = (uint32_t)((size_t)(cfg.ple_conv - 1) * (size_t)cfg.ple_ngram *
                                          (size_t)cfg.hc_count * (size_t)cfg.n_embd);
        const uint64_t bytes = (uint64_t)ple_n * 4ull;
        if (bytes && (uint64_t)act_off_.PLE_HIST * 4ull + bytes <= act_.size) {
            if (bytes > UINT32_MAX) { set_err(err, "PLE history too large"); return false; }
            act_ple_n = (uint32_t)bytes;
        }
    }
    if (caps_.shortconv && act_.buf) {
        const uint32_t n = act_off_.total - act_off_.SC_STATE;
        const uint64_t bytes = (uint64_t)n * 4ull;
        if (n && (uint64_t)act_off_.SC_STATE * 4ull + bytes <= act_.size) {
            if (bytes > UINT32_MAX) { set_err(err, "shortconv state too large"); return false; }
            sc_n = (uint32_t)bytes;
        }
    }
    if (ple_hist_.buf && ple_hist_.size) {
        if (ple_hist_.size > UINT32_MAX) { set_err(err, "PLE buffer too large"); return false; }
        ple_buf_n = (uint32_t)ple_hist_.size;
    }
    if (ds41_comp_state_.buf && ds41_comp_state_.size) {
        if (ds41_comp_state_.size > UINT32_MAX) { set_err(err, "DS41 state too large"); return false; }
        ds41_n = (uint32_t)ds41_comp_state_.size;
    }
    if (has_mtp_ && act_.buf) {
        const uint64_t bytes = (uint64_t)cfg.n_embd * (uint64_t)(caps_.qwen4 ? cfg.hc_count : 1) * 4ull;
        if (bytes && (uint64_t)act_off_.MTP_H * 4ull + bytes <= act_.size)
            mtp_h_n = (uint32_t)bytes;
    }
    uint32_t dspark_done = 0, dspark_layers = 0, hctx_n = 0, hctxn_n = 0, ctxkv_layer_n = 0;
    uint64_t hctx_total = 0, hctxn_total = 0, ctxkv_total = 0;
    if (dspark_ && dspark_ctx_done_ > 0) {
        const int E_d = dspark_->info().hidden;
        const int L_d = dspark_->info().layers;
        const uint32_t rows_cap = (uint32_t)std::max(0, dspark_l_.ctx_rows);
        dspark_done = (uint32_t)std::min({dspark_ctx_done_, (int)rows_cap, (int)ids.size()});
        if (dspark_done > 0u) {
            const uint64_t hb = (uint64_t)dspark_done * (uint64_t)E_d * 4ull;
            const uint32_t ctx_row_u32 = (rows_cap > 0u) ? (dspark_l_.ctx_layer / rows_cap) : 0u;
            const uint64_t cvb = (uint64_t)dspark_done * (uint64_t)ctx_row_u32 * 4ull;
            if (hb > UINT32_MAX || cvb > UINT32_MAX) {
                set_err(err, "dspark state too large");
                return false;
            }
            hctx_n = (uint32_t)hb;
            hctxn_n = dspark_l_.ctx_norm ? (uint32_t)hb : 0u;
            ctxkv_layer_n = (uint32_t)cvb;
            dspark_layers = (uint32_t)L_d;
            hctx_total = hb;
            hctxn_total = hctxn_n;
            ctxkv_total = (uint64_t)L_d * cvb * 2ull;
        }
    }

    ContextCkptHeader h{};
    std::memcpy(h.magic, kMagic, sizeof(kMagic));
    h.version = kVersion;
    h.header_bytes = (uint32_t)sizeof(ContextCkptHeader);
    h.model_path_len = (uint32_t)model_path_.size();
    h.arch_len = (uint32_t)arch_.size();
    h.n_layers = (uint32_t)cfg.n_layers;
    h.n_embd = (uint32_t)cfg.n_embd;
    h.n_heads = (uint32_t)cfg.n_heads;
    h.n_kv_heads = (uint32_t)cfg.n_kv_heads;
    h.head_dim = (uint32_t)cfg.head_dim;
    h.ctx = (uint32_t)cfg.ctx;
    h.layout_version = 0u;
    h.kv_layout = 0u;
    h.n_ids = (uint32_t)ids.size();
    h.kv_len = (uint32_t)ids.size();
    h.kv_slots = kv_slots;
    h.kv_row_bytes = (uint32_t)row_bytes;
    h.rope_pos = rope_pos_;
    h.reserved_slot = 0u;
    h.g_mtp_h_len = mtp_h_n;
    h.g_ssm_state_len = ssm_n;
    h.g_ssm_conv_len = conv_n;
    h.g_act_ple_len = act_ple_n;
    h.g_sc_state_len = sc_n;
    h.g_ple_hist_buf_len = ple_buf_n;
    h.g_ds41_state_len = ds41_n;
    h.gd_dspark_ctx_done = dspark_done;
    h.gd_dspark_layers = dspark_layers;
    h.gd_hctx_len = hctx_n;
    h.gd_hctxn_len = hctxn_n;
    h.gd_ctxk_len = ctxkv_layer_n;
    h.gd_ctxv_len = ctxkv_layer_n;
    uint64_t msz = 0, mmt = 0;
    if (file_stat(model_path_, &msz, &mmt)) {
        h.model_size = msz;
        h.model_mtime = mmt;
    }
    const uint64_t kv_total =
        (uint64_t)kv_slots * (uint64_t)cfg.n_kv_heads * (uint64_t)ids.size() * row_bytes * 2ull;
    h.file_bytes = (uint64_t)sizeof(ContextCkptHeader) + h.model_path_len + h.arch_len +
                   (uint64_t)h.n_ids * sizeof(int32_t) +
                   (uint64_t)ssm_n + conv_n + act_ple_n + sc_n + ple_buf_n + ds41_n + mtp_h_n +
                   hctx_total + hctxn_total + ctxkv_total + kv_total;

    std::error_code ec;
    const fs::path target(path);
    if (target.has_parent_path()) fs::create_directories(target.parent_path(), ec);
    const std::string tmp = path + ".tmp";
    std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
    if (!f) { set_err(err, "cannot open checkpoint for writing"); return false; }
    if (!write_header(f, h)) { set_err(err, "header write failed"); return false; }
    f.write(model_path_.data(), (std::streamsize)model_path_.size());
    f.write(arch_.data(), (std::streamsize)arch_.size());
    write_vec(f, ids);
    auto write_buf = [&](GpuBuffer& b, uint64_t off, uint64_t n) {
        if (!n) return;
        vk.invalidate_range(b, off, n);
        f.write(reinterpret_cast<const char*>(b.ptr) + off, (std::streamsize)n);
    };
    write_buf(ssm_state_, 0, ssm_n);
    write_buf(ssm_conv_, 0, conv_n);
    if (act_ple_n) write_buf(act_, (uint64_t)act_off_.PLE_HIST * 4ull, act_ple_n);
    if (sc_n) write_buf(act_, (uint64_t)act_off_.SC_STATE * 4ull, sc_n);
    write_buf(ple_hist_, 0, ple_buf_n);
    write_buf(ds41_comp_state_, 0, ds41_n);
    if (mtp_h_n) write_buf(act_, (uint64_t)act_off_.MTP_H * 4ull, mtp_h_n);
    if (dspark_done > 0u) {
        write_buf(act_, (uint64_t)dspark_l_.HCTX * 4ull, hctx_n);
        if (hctxn_n) write_buf(act_, (uint64_t)dspark_l_.HCTXN * 4ull, hctxn_n);
        for (uint32_t i = 0; i < dspark_layers; ++i)
            write_buf(act_, ((uint64_t)dspark_l_.CTXK +
                             (uint64_t)i * (uint64_t)dspark_l_.ctx_layer) * 4ull,
                      ctxkv_layer_n);
        for (uint32_t i = 0; i < dspark_layers; ++i)
            write_buf(act_, ((uint64_t)dspark_l_.CTXV +
                             (uint64_t)i * (uint64_t)dspark_l_.ctx_layer) * 4ull,
                      ctxkv_layer_n);
    }

    const uint64_t active_per_head = (uint64_t)ids.size() * row_bytes;
    for (uint32_t s = 0; s < kv_slots; ++s) {
        for (uint32_t hh = 0; hh < (uint32_t)cfg.n_kv_heads; ++hh) {
            const uint64_t off = ((uint64_t)s * (uint64_t)cfg.n_kv_heads + hh) *
                                 (uint64_t)cfg.ctx * row_bytes;
            write_buf(kc_, off, active_per_head);
        }
    }
    for (uint32_t s = 0; s < kv_slots; ++s) {
        for (uint32_t hh = 0; hh < (uint32_t)cfg.n_kv_heads; ++hh) {
            const uint64_t off = ((uint64_t)s * (uint64_t)cfg.n_kv_heads + hh) *
                                 (uint64_t)cfg.ctx * row_bytes;
            write_buf(vc_, off, active_per_head);
        }
    }
    f.flush();
    const bool ok = (bool)f;
    f.close();
    if (!ok) {
        std::error_code ec2;
        fs::remove(tmp, ec2);
        set_err(err, "checkpoint write failed");
        return false;
    }
    fs::rename(tmp, target, ec);
    if (ec) {
        std::error_code ec2;
        fs::remove(target, ec2);
        fs::rename(tmp, target, ec);
    }
    if (ec) {
        std::error_code ec2;
        fs::remove(tmp, ec2);
        set_err(err, "checkpoint replace failed: " + ec.message());
        return false;
    }
    if (out_bytes) *out_bytes = h.file_bytes;
    prune_context_cache_dir(path);
    return true;
}

bool Engine::context_checkpoint_load_generic(const std::string& path,
                                             const std::vector<int32_t>& prompt,
                                             uint32_t* out_len,
                                             uint64_t* out_bytes,
                                             std::string* err) {
    if (out_len) *out_len = 0;
    if (out_bytes) *out_bytes = 0;
    if (err) err->clear();
    if (path.empty()) return false;
    ensure_boot_sweep_once(path);
    std::string chosen_path = path;
    std::error_code ec;
    if (!fs::is_regular_file(fs::path(chosen_path), ec)) {
        for (const std::string& sib : list_sibling_context_bins(path)) {
            ContextCkptHeader sh{};
            std::ifstream sf(sib, std::ios::binary);
            if (!sf) continue;
            sf.read(reinterpret_cast<char*>(&sh), sizeof(sh));
            if (!sf || sh.version != kVersion || sh.header_bytes != (uint32_t)sizeof(ContextCkptHeader) ||
                std::memcmp(sh.magic, kMagic, sizeof(kMagic)) != 0 || !valid_common(sh))
                continue;
            if (sh.kv_len > (uint32_t)cfg.ctx || prompt.size() <= sh.n_ids) continue;
            std::string sm(sh.model_path_len, '\0'), sa(sh.arch_len, '\0');
            sf.read(sm.data(), (std::streamsize)sm.size());
            sf.read(sa.data(), (std::streamsize)sa.size());
            uint64_t fsz = 0; (void)file_stat(model_path_, &fsz, nullptr);
            if (!sf || sa != arch_ || !same_model_id(sm, model_path_, sh.model_size, fsz)) continue;
            std::vector<int32_t> sids;
            if (read_vec(sf, sids, (size_t)sh.n_ids) && std::equal(sids.begin(), sids.end(), prompt.begin())) {
                chosen_path = sib; break;
            }
        }
        if (!fs::is_regular_file(fs::path(chosen_path), ec)) return false;
    }
    std::ifstream f(chosen_path, std::ios::binary);
    if (!f) return false;
    ContextCkptHeader h{};
    f.read(reinterpret_cast<char*>(&h), sizeof(h));
    if (!f || h.version != kVersion || h.header_bytes != (uint32_t)sizeof(ContextCkptHeader) ||
        std::memcmp(h.magic, kMagic, sizeof(kMagic)) != 0) {
        set_err(err, "bad checkpoint header");
        return false;
    }
    if (!valid_common(h)) {
        set_err(err, "bad checkpoint counts");
        return false;
    }
    uint64_t fsize = 0, fmtime = 0;
    if (!file_stat(model_path_, &fsize, &fmtime)) {
        set_err(err, "model file not accessible");
        return false;
    }
    const uint64_t dspark_total =
        (uint64_t)h.gd_hctx_len + h.gd_hctxn_len +
        (uint64_t)h.gd_dspark_layers * ((uint64_t)h.gd_ctxk_len + h.gd_ctxv_len);
    const uint64_t expected =
        (uint64_t)sizeof(ContextCkptHeader) + h.model_path_len + h.arch_len +
        (uint64_t)h.n_ids * sizeof(int32_t) +
        (uint64_t)h.g_ssm_state_len + h.g_ssm_conv_len + h.g_act_ple_len +
        h.g_sc_state_len + h.g_ple_hist_buf_len + h.g_ds41_state_len + h.g_mtp_h_len +
        dspark_total +
        (uint64_t)h.kv_slots * (uint64_t)h.n_kv_heads * (uint64_t)h.kv_len *
            h.kv_row_bytes * 2ull;
    uint64_t actual = 0;
    try { actual = (uint64_t)fs::file_size(fs::path(chosen_path), ec); } catch (...) { actual = 0; }
    if (ec || actual != expected || h.file_bytes != expected) {
        set_err(err, "checkpoint size mismatch");
        return false;
    }
    if (h.n_layers != (uint32_t)cfg.n_layers ||
        h.n_embd != (uint32_t)cfg.n_embd ||
        h.n_heads != (uint32_t)cfg.n_heads ||
        h.n_kv_heads != (uint32_t)cfg.n_kv_heads ||
        h.head_dim != (uint32_t)cfg.head_dim ||
        h.kv_len > (uint32_t)cfg.ctx ||
        h.layout_version != 0u) {
        set_err(err, "checkpoint was made for a different model/context");
        return false;
    }
    if (h.model_size != 0 && h.model_size != fsize) {
        set_err(err, "model file changed (size)");
        return false;
    }
    std::string saved_model(h.model_path_len, '\0');
    std::string saved_arch(h.arch_len, '\0');
    f.read(saved_model.data(), (std::streamsize)saved_model.size());
    f.read(saved_arch.data(), (std::streamsize)saved_arch.size());
    if (!f) { set_err(err, "truncated checkpoint"); return false; }
    if (!same_model_id(saved_model, model_path_, h.model_size, fsize) || saved_arch != arch_) {
        set_err(err, "checkpoint was made for a different model");
        return false;
    }
    std::vector<int32_t> ids;
    if (!read_vec(f, ids, (size_t)h.n_ids)) {
        set_err(err, "truncated checkpoint ids");
        return false;
    }
    size_t lcp = 0;
    while (lcp < ids.size() && lcp < prompt.size() && ids[lcp] == prompt[lcp]) lcp++;
    if (lcp < ids.size()) {
        set_err(err, "prompt shares only " + std::to_string(lcp) + "/" +
                         std::to_string(ids.size()) + " tokens");
        return false;
    }
    if (prompt.size() <= ids.size()) {
        set_err(err, "no suffix after saved prefix");
        return false;
    }
    if (!kc_.buf || !vc_.buf || kc_.size == 0 || vc_.size != kc_.size) {
        set_err(err, "KV cache unavailable");
        return false;
    }
    const uint64_t row_bytes = (uint64_t)cfg.head_dim * 2ull;
    const uint64_t slot_bytes = (uint64_t)cfg.n_kv_heads * (uint64_t)cfg.ctx * row_bytes;
    if (h.kv_row_bytes != (uint32_t)row_bytes || slot_bytes == 0 ||
        (kc_.size % slot_bytes) != 0 ||
        (uint32_t)(kc_.size / slot_bytes) != h.kv_slots) {
        set_err(err, "different KV cache layout");
        return false;
    }
    if (h.g_ssm_state_len > (ssm_state_.buf ? ssm_state_.size : 0) ||
        h.g_ssm_conv_len > (ssm_conv_.buf ? ssm_conv_.size : 0) ||
        h.g_ple_hist_buf_len > (ple_hist_.buf ? ple_hist_.size : 0) ||
        h.g_ds41_state_len > (ds41_comp_state_.buf ? ds41_comp_state_.size : 0) ||
        (h.g_act_ple_len &&
         (!act_.buf || (uint64_t)act_off_.PLE_HIST * 4ull + h.g_act_ple_len > act_.size)) ||
        (h.g_sc_state_len &&
         (!act_.buf || (uint64_t)act_off_.SC_STATE * 4ull + h.g_sc_state_len > act_.size)) ||
        (h.g_mtp_h_len &&
         (!act_.buf || (uint64_t)act_off_.MTP_H * 4ull + h.g_mtp_h_len > act_.size))) {
        set_err(err, "checkpoint state does not fit this model");
        return false;
    }
    if (h.gd_dspark_ctx_done > 0u) {
        if (!dspark_) {
            set_err(err, "checkpoint has draft context but no draft is loaded");
            return false;
        }
        const uint32_t E_d = (uint32_t)dspark_->info().hidden;
        const uint32_t L_d = (uint32_t)dspark_->info().layers;
        const uint32_t rows_cap = (uint32_t)std::max(0, dspark_l_.ctx_rows);
        const uint32_t per_layer_row_u32 =
            rows_cap > 0u ? (dspark_l_.ctx_layer / rows_cap) : 0u;
        if (h.gd_dspark_ctx_done > rows_cap ||
            h.gd_dspark_layers != L_d ||
            h.gd_hctx_len != h.gd_dspark_ctx_done * E_d * 4ull ||
            h.gd_hctxn_len != (dspark_l_.ctx_norm ? h.gd_hctx_len : 0u) ||
            h.gd_ctxk_len != h.gd_dspark_ctx_done * per_layer_row_u32 * 4ull ||
            h.gd_ctxv_len != h.gd_ctxk_len) {
            set_err(err, "dspark context does not fit this model");
            return false;
        }
        if ((uint64_t)dspark_l_.HCTX * 4ull + h.gd_hctx_len > act_.size ||
            (h.gd_hctxn_len &&
             (uint64_t)dspark_l_.HCTXN * 4ull + h.gd_hctxn_len > act_.size)) {
            set_err(err, "dspark context buffer too small");
            return false;
        }
    }
    auto read_buf = [&](GpuBuffer& b, uint64_t off, uint64_t n) {
        if (!n) return true;
        f.read(reinterpret_cast<char*>(b.ptr) + off, (std::streamsize)n);
        if (!f) return false;
        vk.flush_range(b, off, n);
        return true;
    };
    if (!read_buf(ssm_state_, 0, h.g_ssm_state_len) ||
        !read_buf(ssm_conv_, 0, h.g_ssm_conv_len) ||
        !read_buf(act_, (uint64_t)act_off_.PLE_HIST * 4ull, h.g_act_ple_len) ||
        !read_buf(act_, (uint64_t)act_off_.SC_STATE * 4ull, h.g_sc_state_len) ||
        !read_buf(ple_hist_, 0, h.g_ple_hist_buf_len) ||
        !read_buf(ds41_comp_state_, 0, h.g_ds41_state_len) ||
        !read_buf(act_, (uint64_t)act_off_.MTP_H * 4ull, h.g_mtp_h_len)) {
        set_err(err, "truncated checkpoint state");
        return false;
    }
    if (h.gd_dspark_ctx_done > 0u) {
        bool ok = read_buf(act_, (uint64_t)dspark_l_.HCTX * 4ull, h.gd_hctx_len);
        if (ok) ok = read_buf(act_, (uint64_t)dspark_l_.HCTXN * 4ull, h.gd_hctxn_len);
        for (uint32_t i = 0; ok && i < h.gd_dspark_layers; ++i)
            ok = read_buf(act_, ((uint64_t)dspark_l_.CTXK +
                                 (uint64_t)i * (uint64_t)dspark_l_.ctx_layer) * 4ull,
                          h.gd_ctxk_len);
        for (uint32_t i = 0; ok && i < h.gd_dspark_layers; ++i)
            ok = read_buf(act_, ((uint64_t)dspark_l_.CTXV +
                                 (uint64_t)i * (uint64_t)dspark_l_.ctx_layer) * 4ull,
                          h.gd_ctxv_len);
        if (!ok) { set_err(err, "truncated checkpoint dspark state"); return false; }
        dspark_ctx_done_ = (int)std::min<uint32_t>(h.gd_dspark_ctx_done, (uint32_t)ids.size());
        dspark_hist_ = ids;
    }
    const uint64_t active_per_head = (uint64_t)h.kv_len * row_bytes;
    for (uint32_t s = 0; s < h.kv_slots; ++s) {
        for (uint32_t hh = 0; hh < h.n_kv_heads; ++hh) {
            const uint64_t off = ((uint64_t)s * (uint64_t)h.n_kv_heads + hh) *
                                 (uint64_t)cfg.ctx * row_bytes;
            if (!read_buf(kc_, off, active_per_head)) {
                set_err(err, "truncated checkpoint K cache"); return false;
            }
        }
    }
    for (uint32_t s = 0; s < h.kv_slots; ++s) {
        for (uint32_t hh = 0; hh < h.n_kv_heads; ++hh) {
            const uint64_t off = ((uint64_t)s * (uint64_t)h.n_kv_heads + hh) *
                                 (uint64_t)cfg.ctx * row_bytes;
            if (!read_buf(vc_, off, active_per_head)) {
                set_err(err, "truncated checkpoint V cache"); return false;
            }
        }
    }
    rebuild_ple_tok(ids);
    live_kv_ids_ = ids;
    live_kv_img_.assign(ids.size(), 0ull);
    pos_ = h.kv_len;
    rope_pos_ = h.rope_pos;
    if (out_len) *out_len = h.kv_len;
    if (out_bytes) *out_bytes = expected;
    return true;
}


uint32_t find_tools_anchor_len_tok(const Tokenizer& tok, const std::vector<int32_t>& prompt, uint32_t sys_anchor) {
    if (!(tok.qwen35_template || tok.qwen35moe) || sys_anchor < 768u || sys_anchor >= prompt.size()) return 0u;
    const std::vector<int32_t> marker = tok.encode("</IMPORTANT>", false);
    if (marker.empty() || marker.size() > 16u) return 0u;
    const size_t search_end = (size_t)sys_anchor - marker.size();
    for (size_t i = 256u; i <= search_end; i++) {
        if (std::equal(marker.begin(), marker.end(), prompt.begin() + (long)i)) {
            const uint32_t end_pos = (uint32_t)(i + marker.size());
            return (end_pos >= 512u && end_pos + 128u <= sys_anchor) ? end_pos : 0u;
        }
    }
    return 0u;
}
std::string build_shared_sysprefix_path(const std::string& session_ckpt_path, const std::string& model_path,
                                        const std::vector<int32_t>& prefix_ids, const char* tag) {
    if (session_ckpt_path.empty() || prefix_ids.empty() || std::getenv("AULTRAI_NO_SYSPREFIX")) return {};
    const fs::path sp(session_ckpt_path);
    if (!sp.has_parent_path()) return {};
    fs::path cdir = is_api_context_dir_path(session_ckpt_path)
                        ? sp.parent_path()
                        : ((std::getenv("AULTRAI_CONTEXT_DIR") && *std::getenv("AULTRAI_CONTEXT_DIR"))
                               ? fs::path(std::getenv("AULTRAI_CONTEXT_DIR"))
                               : (sp.parent_path().has_parent_path() ? (sp.parent_path().parent_path() / ".context")
                                                                     : sp.parent_path()));
    uint64_t h = 14695981039346656037ull;
    for (int32_t id : prefix_ids) {
        uint32_t u = (uint32_t)id;
        for (int b = 0; b < 4; b++) { h ^= (uint64_t)(u & 0xFFu); h *= 1099511628211ull; u >>= 8; }
    }
    char hbuf[32]; std::snprintf(hbuf, sizeof(hbuf), "%016llx", (unsigned long long)h);
    const std::string slug = ckpt_model_slug(model_path);
    const char* t = (tag && *tag) ? tag : "sysprefix";
    std::error_code ec; fs::create_directories(cdir, ec);
    return (cdir / (!slug.empty() ? (slug + "__" + t + "_" + hbuf + ".bin") : (std::string("__") + t + "_" + hbuf + ".bin"))).string();
}
bool context_checkpoint_probe_match(const std::string& path, const std::string& model_path,
                                    const std::string& arch, uint32_t cur_ctx,
                                    const std::vector<int32_t>& prompt, uint32_t min_len,
                                    std::string* out_resolved_path, uint32_t* out_matched_len) {
    if (out_resolved_path) out_resolved_path->clear();
    if (out_matched_len) *out_matched_len = 0u;
    if (path.empty()) return false;
    ensure_boot_sweep_once(path);
    uint64_t fsz = 0; (void)file_stat(model_path, &fsz, nullptr);
    auto probe_one = [&](const std::string& cand) -> uint32_t {
        std::error_code ec;
        if (!fs::is_regular_file(fs::path(cand), ec)) return 0u;
        std::ifstream f(cand, std::ios::binary);
        ContextCkptHeader h{};
        f.read(reinterpret_cast<char*>(&h), sizeof(h));
        if (!f || h.version != kVersion || h.header_bytes != (uint32_t)sizeof(ContextCkptHeader) ||
            std::memcmp(h.magic, kMagic, sizeof(kMagic)) != 0 || !valid_common(h))
            return 0u;
        if (h.kv_len > cur_ctx || h.kv_len < min_len || prompt.size() <= h.n_ids) return 0u;
        if (h.model_size != 0 && fsz != 0 && h.model_size != fsz) return 0u;
        std::string sm(h.model_path_len, '\0'), sa(h.arch_len, '\0');
        f.read(sm.data(), (std::streamsize)sm.size());
        f.read(sa.data(), (std::streamsize)sa.size());
        if (!f || sa != arch || !same_model_id(sm, model_path, h.model_size, fsz)) return 0u;
        std::vector<int32_t> ids;
        if (!read_vec(f, ids, (size_t)h.n_ids) || !std::equal(ids.begin(), ids.end(), prompt.begin())) return 0u;
        return h.kv_len;
    };
    uint32_t best_len = probe_one(path);
    std::string best_path = best_len > 0u ? path : std::string();
    for (const std::string& sib : list_sibling_context_bins(path)) {
        const uint32_t slen = probe_one(sib);
        if (slen > best_len) { best_len = slen; best_path = sib; }
    }
    if (best_len == 0u) return false;
    if (out_resolved_path) *out_resolved_path = std::move(best_path);
    if (out_matched_len) *out_matched_len = best_len;
    return true;
}
bool context_checkpoint_peek_ids(const std::string& path, const std::string& arch,
                                 size_t max_ids, std::vector<int32_t>& out_ids,
                                 std::string* matched_file) {
    out_ids.clear();
    if (matched_file) matched_file->clear();
    if (path.empty() || max_ids == 0u) return false;
    ensure_boot_sweep_once(path);

    auto peek_one = [&](const std::string& cand) -> bool {
        std::error_code ec;
        if (!fs::is_regular_file(fs::path(cand), ec)) return false;
        std::ifstream f(cand, std::ios::binary);
        if (!f) return false;
        ContextCkptHeader h{};
        f.read(reinterpret_cast<char*>(&h), sizeof(h));
        if (!f || h.version != kVersion || h.header_bytes != (uint32_t)sizeof(ContextCkptHeader) ||
            std::memcmp(h.magic, kMagic, sizeof(kMagic)) != 0 || !valid_common(h)) {
            return false;
        }
        std::string saved_model(h.model_path_len, '\0'), saved_arch(h.arch_len, '\0');
        f.read(saved_model.data(), (std::streamsize)saved_model.size());
        f.read(saved_arch.data(), (std::streamsize)saved_arch.size());
        if (!f) return false;
        if (!arch.empty() && saved_arch != arch) return false;
        const size_t take = std::min<size_t>((size_t)h.n_ids, max_ids);
        if (!read_vec(f, out_ids, take)) {
            out_ids.clear();
            return false;
        }
        if (matched_file) *matched_file = fs::path(cand).filename().string();
        return !out_ids.empty();
    };

    if (peek_one(path)) return true;
    for (const std::string& sib : list_sibling_context_bins(path, 8u)) {
        if (peek_one(sib)) return true;
    }
    return false;
}
size_t context_checkpoint_sweep_dir(const std::string& dir) {
    return dir.empty() ? 0u : sweep_orphan_tmp_files(fs::path(dir));
}
} // namespace aul
