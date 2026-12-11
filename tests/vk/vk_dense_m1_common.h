// Shared fixtures for the dense-attention M=1 vk cases (NODE-qkv / NODE-wo /
// NODE-attn_gate). Included by vk_cases_qkv_m1.cpp and vk_cases_wo_gate_m1.cpp.
#pragma once
#include "vk_harness.h"
#include <algorithm>
#include <cmath>
#include <vector>

namespace aul {

// Copy the layer-0 weight/scale bytes to L-1 further layers. refw keeps only
// layer 0, so the exactness check compares the first `rows` outputs.
static void layers_q8(H& h, int rows, int cols, int L) {
    const size_t qb = (size_t)rows * cols;
    const size_t sb = (size_t)rows * (cols / 32) * 2;
    std::vector<uint8_t> b(std::max(qb, sb));
    for (int l = 1; l < L; l++) {
        h.rd(h.wq, 0, b.data(), qb);
        h.wr(h.wq, (size_t)l * qb, b.data(), qb);
    }
    for (int l = 1; l < L; l++) {
        h.rd(h.ws, 0, b.data(), sb);
        h.wr(h.ws, (size_t)l * sb, b.data(), sb);
    }
}
static void layers_q4k(H& h, int rows, int cols, int L) {
    const size_t rb = (size_t)rows * (cols / 256) * 144;
    std::vector<uint8_t> b(rb);
    for (int l = 1; l < L; l++) {
        h.rd(h.wq, 0, b.data(), rb);
        h.wr(h.wq, (size_t)l * rb, b.data(), rb);
    }
}

static void dyn_ntok(H& h, uint32_t n) {
    uint32_t d[16] = {0};
    d[4] = n;
    h.wr(h.dyn, 0, d, sizeof(d));
}

}  // namespace aul
