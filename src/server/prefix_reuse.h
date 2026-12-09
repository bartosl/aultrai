// MCP5-PX1: exact single-slot prefix KV reuse for the server chat path.
//
// A request whose prompt shares a token prefix with the previous request can
// skip prefill of that prefix. Reuse is capped at the previous prompt's
// prefill-written length (never a decode-written position) and floored onto
// the 512-token prefill chunk grid, so every reused KV row came from the same
// chunk grid a cold run uses.
//
// The slot is host-side only and has no GPU dependency. The server serializes
// generations with App::eng, so one process-wide slot is enough.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace aul {

// Longest common prefix of a and b (token ids).
size_t prefix_lcp(const std::vector<int32_t>& a, const std::vector<int32_t>& b);

// Largest multiple of `chunk` that is <= n. Returns 0 when chunk <= 0.
size_t prefix_floor(size_t n, int chunk);

// Safe resume length for `prompt` against the previous request's ids.
//   L = LCP(prompt, prev_ids)
//   capped at prev_prefill_len (decode-written positions are never reused)
//   and at prompt.size() - 1 (the suffix must still produce fresh logits)
//   then floored to the chunk grid. Below one chunk means a cold prefill.
size_t prefix_resume_len(const std::vector<int32_t>& prompt,
                         const std::vector<int32_t>& prev_ids, size_t prev_prefill_len,
                         int chunk);

struct PrefixMatch {
    size_t matched = 0; // raw LCP, for the log line
    size_t resume = 0;  // floored, safe resume length
};

// Single-slot cache. Not thread-safe; the caller holds the engine lock.
class PrefixCache {
public:
    void clear();
    // Match `prompt` against the slot. A different model/context key or chunk
    // size invalidates the slot (cold prefill).
    PrefixMatch prepare(const std::vector<int32_t>& prompt, int chunk, const std::string& key);
    // Store the prompt whose prefill just completed. `prefill_len` is the full
    // prompt length: a resumed prefix plus this run's suffix are both written.
    void remember(const std::vector<int32_t>& prompt, size_t prefill_len, int chunk,
                  const std::string& key);

    bool empty() const { return !have_; }
    size_t stored_len() const { return ids_.size(); }
    int chunk() const { return chunk_; }

private:
    std::vector<int32_t> ids_;
    size_t prefill_len_ = 0;
    int chunk_ = 0;
    std::string key_;
    bool have_ = false;
};

// Process-wide single slot used by the server chat path.
PrefixCache& prefix_cache();

} // namespace aul
