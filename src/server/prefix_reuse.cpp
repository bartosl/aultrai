// MCP5-PX1: exact single-slot prefix KV reuse. See prefix_reuse.h.
#include "server/prefix_reuse.h"

#include <algorithm>

namespace aul {

size_t prefix_lcp(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    const size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i]) i++;
    return i;
}

size_t prefix_floor(size_t n, int chunk) {
    if (chunk <= 0) return 0;
    return (n / (size_t)chunk) * (size_t)chunk;
}

size_t prefix_resume_len(const std::vector<int32_t>& prompt,
                         const std::vector<int32_t>& prev_ids, size_t prev_prefill_len,
                         int chunk) {
    if (chunk <= 0 || prompt.empty() || prev_ids.empty()) return 0;
    size_t len = prefix_lcp(prompt, prev_ids);
    len = std::min(len, prev_prefill_len); // never reuse a decode-written position
    len = std::min(len, prompt.size() - 1); // leave one token so logits are fresh
    if (len < (size_t)chunk) return 0;      // below one chunk: cold
    return prefix_floor(len, chunk);
}

void PrefixCache::clear() {
    ids_.clear();
    prefill_len_ = 0;
    chunk_ = 0;
    key_.clear();
    have_ = false;
}

PrefixMatch PrefixCache::prepare(const std::vector<int32_t>& prompt, int chunk,
                                 const std::string& key) {
    if (have_ && (key != key_ || chunk != chunk_)) clear();
    if (!have_) return {};
    PrefixMatch m;
    m.matched = prefix_lcp(prompt, ids_);
    m.resume = prefix_resume_len(prompt, ids_, prefill_len_, chunk);
    return m;
}

void PrefixCache::remember(const std::vector<int32_t>& prompt, size_t prefill_len, int chunk,
                           const std::string& key) {
    if (have_ && key != key_) clear();
    ids_ = prompt;
    prefill_len_ = prefill_len;
    chunk_ = chunk;
    key_ = key;
    have_ = true;
}

PrefixCache& prefix_cache() {
    static PrefixCache slot;
    return slot;
}

} // namespace aul
