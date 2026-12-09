// Longest-suffix lookup drafter (MCP5-P4.5 second proposal source).
//
// Pure host-side n-gram matcher over the request's own token history. Given
// `hist` (prompt + generated tokens, the last token is the anchor), find the
// most recent earlier occurrence of the longest suffix of `hist` of at least
// `nmin` tokens and return the tokens that followed that occurrence. The match
// may overlap its own suffix (a period-p run proposes from p), which is what
// makes it useful for verbatim copy / repeated structure.
//
// No model, no GPU, no allocation beyond the local index. The engine and the
// offline agreement harness share this one function so the measured accept
// rate is the wired accept rate.
#pragma once

#include <cstdint>
#include <vector>

namespace aul {
namespace dspark {

constexpr int kLookupMin = 8; // minimum suffix match (tokens)

struct LookupResult {
    int count = 0;     // proposed tokens written to out[]
    int match_len = 0; // length of the matched suffix
    int start = -1;    // history index of the proposed first token
};

// Propose up to `k` tokens after the most recent earlier occurrence of the
// longest suffix of `hist` (length >= nmin). Returns the number written to
// out[] (0 when no usable match). `res` may be null.
int lookup_propose(const std::vector<int32_t>& hist, int k, int nmin, int32_t* out,
                   LookupResult* res = nullptr);

} // namespace dspark
} // namespace aul
