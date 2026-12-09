// Weight-cache file layout: places the q blob on the host-import alignment so
// every VK_EXT_external_memory_host import starts on an aligned file offset.
#pragma once

#include <cstdint>

namespace aul {

struct WqCacheLayout {
    uint64_t blob_start; // file offset of the q blob
    uint64_t q_pad;      // q rounded up to the host-import alignment
    uint64_t side_off;   // ws_ scale sidecar
    uint64_t wsc_off;    // wsc_ sidecar
    uint64_t want;       // total file bytes
};

inline uint64_t wq_round_up(uint64_t v, uint64_t align) {
    if (align <= 1) return v;
    return (v + align - 1) & ~(align - 1);
}

// Pure layout math; align is the driver's minImportedHostPointerAlignment
// (rounded power of two). hdr is the reserved header (64 KiB).
inline WqCacheLayout wq_cache_layout(uint64_t q, uint64_t s, uint64_t wsc, uint64_t align,
                                     uint64_t hdr = 65536) {
    const uint64_t a = align > 1 ? align : 1;
    WqCacheLayout l{};
    l.blob_start = wq_round_up(hdr, a);
    l.q_pad = wq_round_up(q, a);
    l.side_off = l.blob_start + l.q_pad;
    l.wsc_off = l.side_off + s;
    l.want = l.wsc_off + wsc;
    return l;
}

} // namespace aul
