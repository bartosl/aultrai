// Longest-suffix lookup drafter. See dspark_lookup.h for the contract.
//
// Index: one entry per 8-gram start position that still leaves at least one
// token after the 8-gram (pos + 8 <= n - 1, i.e. pos <= n - 9). A suffix match
// longer than 8 necessarily contains the last 8 tokens, so only occurrences of
// the last 8-gram can extend to the longest suffix. For every such occurrence
// we extend backwards to its full match length and keep the longest (ties go to
// the more recent occurrence). The proposal always starts at pos + 8: extending
// the match backwards moves the occurrence start by the same amount, so the
// token after the occurrence does not change.
#include "model/dspark_lookup.h"

#include <unordered_map>

namespace aul {
namespace dspark {
namespace {

constexpr int kNgram = 8;

inline uint64_t gram_hash(const int32_t* p) {
    uint64_t h = 1469598103934665603ull; // FNV-1a offset basis
    for (int i = 0; i < kNgram; i++) {
        h ^= (uint32_t)p[i];
        h *= 1099511628211ull;
    }
    return h;
}

} // namespace

int lookup_propose(const std::vector<int32_t>& hist, int k, int nmin, int32_t* out,
                   LookupResult* res) {
    if (res) *res = LookupResult{};
    const int n = (int)hist.size();
    if (k <= 0 || n < nmin + 1 || n < kNgram + 1) return 0;
    if (nmin < 1) nmin = 1;
    if (nmin < kNgram) nmin = kNgram; // the index keys on 8-grams
    const int limit = n - kNgram - 1; // largest 8-gram start with a token after it
    if (limit < 0) return 0;

    // Index every earlier 8-gram that still leaves room for one continuation
    // token. Hash collisions are resolved by the exact token comparison below.
    std::unordered_map<uint64_t, std::vector<int>> index;
    index.reserve((size_t)n);
    for (int pos = 0; pos <= limit; pos++)
        index[gram_hash(&hist[(size_t)pos])].push_back(pos);

    const int sfx = n - kNgram; // start of the last 8 tokens
    auto it = index.find(gram_hash(&hist[(size_t)sfx]));
    if (it == index.end()) return 0;

    int best_len = 0, best_pos = -1;
    for (int pos : it->second) {
        bool ok = true;
        for (int j = 0; j < kNgram; j++) {
            if (hist[(size_t)pos + (size_t)j] != hist[(size_t)sfx + (size_t)j]) {
                ok = false;
                break;
            }
        }
        if (!ok) continue;
        // Backwards extension: hist[pos-d] == hist[sfx-d].
        int d = 0;
        while (pos - d - 1 >= 0 && sfx - d - 1 >= 0 &&
               hist[(size_t)(pos - d - 1)] == hist[(size_t)(sfx - d - 1)])
            d++;
        const int len = kNgram + d;
        if (len > best_len || (len == best_len && pos > best_pos)) {
            best_len = len;
            best_pos = pos;
        }
    }
    if (best_pos < 0 || best_len < nmin) return 0;

    const int start = best_pos + kNgram;
    int count = n - start;
    if (count > k) count = k;
    if (count <= 0) return 0;
    for (int i = 0; i < count; i++) out[i] = hist[(size_t)start + (size_t)i];
    if (res) {
        res->count = count;
        res->match_len = best_len;
        res->start = start;
    }
    return count;
}

} // namespace dspark
} // namespace aul
