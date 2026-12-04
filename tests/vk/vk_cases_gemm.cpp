// VK microtests: GEMV/GEMM quantized matmul kernels, incl. the MoE grouped
// dispatch family at BOTH toy shape (contract checking) and Distill
// production shape (kernel tuning loop - the numbers here are what a kernel
// change must beat). Reference = dequant of the exact fixture bytes times
// the exact quantized activations; production-shape MoE cases build their
// dyn map with the REAL route_b/sort_b chain and verify sampled full rows by
// seeded regeneration (q4k_row).
#include "vk_harness.h"
#include "cpu_gemv_q4k.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <thread>

namespace aul {

// rows/wg for a gemv kernel given its packing rule (gemv_q4k_moe only)
static uint32_t gemv_gx(const char* spv, int rows, int cols) {
    if (std::string(spv) == "gemv_q4k_moe" || std::string(spv) == "gemv_q4k_moe_b") {
        uint32_t lpr = std::min(64u, (uint32_t)(cols / 256) * 8u);
        uint32_t rpw = 64u / lpr;
        return (uint32_t)rows / (4 * rpw) + ((rows % (4 * rpw)) ? 1 : 0);
    }
    return (uint32_t)(rows + 3) / 4;
}

static bool gemv_case(H& h, const char* name, const char* spv, int fmt,
                      int rows, int cols) {
    std::vector<float> refw;
    std::vector<float> x(cols);
    for (auto& v : x) v = h.rndf();
    if (fmt == 12) h.put_q4k(rows, cols, refw);
    else if (fmt == 14) h.put_q6k(rows, cols, refw);
    else h.put_q8(rows, cols, refw);
    std::vector<double> xq;
    h.feed_act_q8(x, xq);
    PC pc{};
    if (fmt == 8) {
        pc.u[4] = cols; pc.u[5] = A_LOGITS; pc.u[6] = rows;
    } else {
        pc.u[0] = 0; pc.u[1] = A_LOGITS; pc.u[2] = cols; pc.u[3] = rows;
        if (fmt == 14) pc.u[5] = 0;  // ws_off f16 units
    }
    VkPipeline p = h.pipe(spv);
    uint32_t gx = gemv_gx(spv, rows, cols);
    h.dispatch(p, gx, 1, 1, pc);
    auto got = h.get_act(A_LOGITS, rows);
    std::vector<double> ref(rows, 0.0);
    for (int r = 0; r < rows; r++) {
        const float* w = refw.data() + (size_t)r * cols;
        double acc = 0;
        for (int k = 0; k < cols; k++) acc += (double)w[k] * xq[k];
        ref[r] = acc;
    }
    bool ok = h.cmp(name, got.data(), ref.data(), rows, 3e-3, 2e-3);
    double wb = (double)rows * cols * (fmt == 8 ? 1.0 : fmt == 14 ? 210.0 / 256 : 144.0 / 256);
    double ns = h.bench(p, gx, 1, 1, pc, h.iters);
    h.report(name, ok, ns, wb + cols * 4.0 + rows * 4.0);
    return ok;
}

static bool c_gemv_q4k(H& h) { return gemv_case(h, "gemv_q4k", "gemv_q4k", 12, 2048, 2048); }
static bool c_gemv_q6k(H& h) { return gemv_case(h, "gemv_q6k", "gemv_q6k", 14, 2048, 2048); }
static bool c_gemv_q8_0(H& h) { return gemv_case(h, "gemv_q8_0", "gemv_q8_0", 8, 2048, 2048); }

// GEMM batch (prefill dense), dyn[4]=M
static bool gemm_case(H& h, const char* name, const char* spv, int M, int rows, int cols) {
    std::vector<float> refw;
    h.put_q4k(rows, cols, refw);
    std::vector<float> x((size_t)M * cols);
    for (auto& v : x) v = h.rndf();
    std::vector<double> xq;
    h.feed_act_q8(x, xq);
    uint32_t d[16] = {0};
    d[4] = M;
    h.wr(h.dyn, 0, d, sizeof(d));
    PC pc{};
    pc.u[0] = 0; pc.u[1] = A_OUT; pc.u[2] = cols; pc.u[3] = rows;
    pc.u[4] = rows; pc.u[5] = 0;
    VkPipeline p = h.pipe(spv);
    uint32_t gx = (rows + 7) / 8;
    h.dispatch(p, gx, 1, 1, pc);
    auto got = h.get_act(A_OUT, (size_t)rows * M);
    std::vector<double> ref((size_t)rows * M);
    for (int t = 0; t < M; t++)
        for (int r = 0; r < rows; r++) {
            const float* w = refw.data() + (size_t)r * cols;
            const double* a = xq.data() + (size_t)t * cols;
            double acc = 0;
            for (int k = 0; k < cols; k++) acc += (double)w[k] * a[k];
            ref[(size_t)t * rows + r] = acc;
        }
    bool ok = h.cmp(name, got.data(), ref.data(), ref.size(), 3e-3, 2e-3);
    double ns = h.bench(p, gx, 1, 1, pc, h.iters);
    h.report(name, ok, ns, (double)rows * cols * 144.0 / 256 + (double)x.size() * 4 + ref.size() * 4);
    return ok;
}

static bool c_gemm_q4k(H& h)    { return gemm_case(h, "gemm_q4k_M32", "gemm_q4k", 32, 512, 2048); }
static bool c_gemm_q4k_m1(H& h) { return gemm_case(h, "gemm_q4k_M1", "gemm_q4k", 1, 2048, 2048); }
static bool c_gemm_q4k_m3(H& h) { return gemm_case(h, "gemm_q4k_M3", "gemm_q4k", 3, 2048, 2048); }
static bool c_gemm_q4k_t20(H& h) { return gemm_case(h, "gemm_q4k_M20tail", "gemm_q4k", 20, 512, 2048); }
static bool c_gemm_q4k_m3_qkv(H& h) { return gemm_case(h, "gemm_q4k_M3_qkv", "gemm_q4k", 3, 4608, 2048); }

// Small-M batched GEMV (gemv_q4k_m): one weight read for M token rows.
// PC is the gemv_q4k layout with u[5] = ostride; dyn[4] = M.
static bool gemv_m_case(H& h, const char* name, const char* spv, int M, int rows, int cols) {
    std::vector<float> refw;
    h.put_q4k(rows, cols, refw);
    std::vector<float> x((size_t)M * cols);
    for (auto& v : x) v = h.rndf();
    std::vector<double> xq;
    h.feed_act_q8(x, xq);
    uint32_t d[16] = {0};
    d[4] = (uint32_t)M;
    h.wr(h.dyn, 0, d, sizeof(d));
    PC pc{};
    pc.u[0] = 0; pc.u[1] = A_OUT; pc.u[2] = cols; pc.u[3] = rows;
    pc.u[4] = 0; pc.u[5] = rows;
    VkPipeline p = h.pipe(spv);
    uint32_t gx = (rows + 3) / 4;
    h.dispatch(p, gx, 1, 1, pc);
    auto got = h.get_act(A_OUT, (size_t)rows * M);
    std::vector<double> ref((size_t)rows * M);
    for (int t = 0; t < M; t++)
        for (int r = 0; r < rows; r++) {
            const float* w = refw.data() + (size_t)r * cols;
            const double* a = xq.data() + (size_t)t * cols;
            double acc = 0;
            for (int k = 0; k < cols; k++) acc += (double)w[k] * a[k];
            ref[(size_t)t * rows + r] = acc;
        }
    bool ok = h.cmp(name, got.data(), ref.data(), ref.size(), 3e-3, 2e-3);
    double ns = h.bench(p, gx, 1, 1, pc, h.iters);
    h.report(name, ok, ns, (double)rows * cols * 144.0 / 256 + (double)x.size() * 4 + ref.size() * 4);
    return ok;
}
static bool c_gemv_q4k_m1(H& h) { return gemv_m_case(h, "gemv_q4k_m1", "gemv_q4k_m", 1, 2048, 2048); }
static bool c_gemv_q4k_m3(H& h) { return gemv_m_case(h, "gemv_q4k_m3", "gemv_q4k_m", 3, 2048, 2048); }
static bool c_gemv_q4k_m3_qkv(H& h) { return gemv_m_case(h, "gemv_q4k_m3_qkv", "gemv_q4k_m", 3, 4608, 2048); }
static bool c_gemv_q4k_m1_qkv(H& h) { return gemv_m_case(h, "gemv_q4k_m1_qkv", "gemv_q4k_m", 1, 4608, 2048); }
static bool c_gemv_q4k_qkv(H& h) { return gemv_case(h, "gemv_q4k_qkv", "gemv_q4k", 12, 4608, 2048); }

// Q6_K small-M batched GEMV (gemv_q6k_m): u[5] = block-scale offset, u[6] = ostride.
static bool gemv_q6k_m_case(H& h, const char* name, int M, int rows, int cols) {
    std::vector<float> refw;
    h.put_q6k(rows, cols, refw);
    std::vector<float> x((size_t)M * cols);
    for (auto& v : x) v = h.rndf();
    std::vector<double> xq;
    h.feed_act_q8(x, xq);
    uint32_t d[16] = {0};
    d[4] = (uint32_t)M;
    h.wr(h.dyn, 0, d, sizeof(d));
    PC pc{};
    pc.u[0] = 0; pc.u[1] = A_OUT; pc.u[2] = cols; pc.u[3] = rows;
    pc.u[4] = 0; pc.u[5] = 0; pc.u[6] = rows;
    VkPipeline p = h.pipe("gemv_q6k_m");
    uint32_t gx = (rows + 3) / 4;
    h.dispatch(p, gx, 1, 1, pc);
    auto got = h.get_act(A_OUT, (size_t)rows * M);
    std::vector<double> ref((size_t)rows * M);
    for (int t = 0; t < M; t++)
        for (int r = 0; r < rows; r++) {
            const float* w = refw.data() + (size_t)r * cols;
            const double* a = xq.data() + (size_t)t * cols;
            double acc = 0;
            for (int k = 0; k < cols; k++) acc += (double)w[k] * a[k];
            ref[(size_t)t * rows + r] = acc;
        }
    bool ok = h.cmp(name, got.data(), ref.data(), ref.size(), 3e-3, 2e-3);
    double ns = h.bench(p, gx, 1, 1, pc, h.iters);
    h.report(name, ok, ns, (double)rows * cols * 210.0 / 256 + (double)x.size() * 4 + ref.size() * 4);
    return ok;
}
static bool c_gemv_q6k_m1_qkv(H& h) { return gemv_q6k_m_case(h, "gemv_q6k_m1_qkv", 1, 8192, 2048); }
static bool c_gemv_q6k_m3_qkv(H& h) { return gemv_q6k_m_case(h, "gemv_q6k_m3_qkv", 3, 8192, 2048); }

// ---- decode-path MoE gemv (slot map in dyn, graph_seq contract) ----
static bool gemv_moe_case(H& h, const char* name, const char* spv, int fmt, int E,
                          int rows, int cols) {
    const int nslot = 3;
    std::vector<float> refw;
    uint64_t ws_per_expert = 0;
    uint64_t estride = (uint64_t)rows * (cols / 256) * (fmt == 14 ? 208 : 144);
    if (fmt == 8) estride = (uint64_t)rows * cols;
    if (fmt == 14) ws_per_expert = (uint64_t)rows * (cols / 256) * 2;
    if (fmt == 8) ws_per_expert = (uint64_t)rows * (cols / 32) * 2;
    for (int e = 0; e < E; e++) {
        if (fmt == 12) h.put_q4k(rows, cols, refw, estride * e);
        else if (fmt == 14) h.put_q6k(rows, cols, refw, estride * e, ws_per_expert * e);
        else h.put_q8(rows, cols, refw, estride * e, ws_per_expert * e);
    }
    std::vector<float> x(cols);
    for (auto& v : x) v = h.rndf();
    std::vector<double> xq;
    h.feed_act_q8(x, xq);
    uint32_t d[64] = {0};
    int slots[3] = {E - 3, 1, 5};
    float wts[3] = {0.55f, 0.30f, 0.15f};
    for (int s = 0; s < nslot; s++) {
        d[16 + 2 * s] = slots[s];
        d[16 + 2 * s + 1] = uint_bits(wts[s]);
    }
    h.wr(h.dyn, 0, d, sizeof(d));
    PC pc{};
    pc.u[0] = 0; pc.u[2] = cols; pc.u[3] = A_LOGITS; pc.u[4] = rows;
    pc.u[5] = 8u; pc.u[6] = nslot; pc.u[7] = (uint32_t)(estride / 16);
    if (fmt != 12) pc.u[1] = 0;  // ws_off
    VkPipeline p = h.pipe(spv);
    uint32_t gx = gemv_gx(spv, rows, cols);
    h.dispatch(p, gx, 1, 1, pc);
    auto got = h.get_act(A_LOGITS, rows);
    std::vector<double> ref(rows, 0.0);
    for (int s = 0; s < nslot; s++) {
        const float* we = refw.data() + (size_t)slots[s] * rows * cols;
        for (int r = 0; r < rows; r++) {
            double acc = 0;
            for (int k = 0; k < cols; k++) acc += (double)we[(size_t)r * cols + k] * xq[k];
            ref[r] += wts[s] * acc;
        }
    }
    bool ok = h.cmp(name, got.data(), ref.data(), rows, 5e-3, 3e-3);
    double ns = h.bench(p, gx, 1, 1, pc, h.iters);
    h.report(name, ok, ns, (estride + ws_per_expert) * nslot);
    return ok;
}

static bool c_gemv_q4k_moe(H& h) { return gemv_moe_case(h, "gemv_q4k_moe", "gemv_q4k_moe", 12, 8, 2048, 512); }
static bool c_gemv_q6k_moe(H& h) { return gemv_moe_case(h, "gemv_q6k_moe", "gemv_q6k_moe", 14, 8, 2048, 512); }
static bool c_gemv_q8_moe(H& h)  { return gemv_moe_case(h, "gemv_q8_moe", "gemv_q8_moe", 8, 8, 2048, 512); }

// ---- grouped kernels with the REAL route_b -> sort_b map ----
// toy shape contract checks (down arms) + production-shape timing arms.
// Flags contract (kernel headers, gemm_q4k_moe_g documented):
//   bit1 per-entry activation rows, bit2 per-entry out, bit3 fold routing weight
// m8 additionally REQUIRES cols%1024==0 (kernel guard, mirrors host rule).

// deterministic single Q4_K row: seed -> (nblk*144 B repacked bytes | deq)
struct Q4kRow {
    std::vector<uint8_t> bytes;
    std::vector<float> deq;
};
static Q4kRow q4k_row(uint64_t seed, int nblk) {
    Q4kRow out;
    out.bytes.assign((size_t)nblk * 144, 0);
    out.deq.assign((size_t)nblk * 256, 0.0f);
    uint64_t rs = seed * 0x9E3779B97F4A7C15ull + 12345u;
    std::vector<float> xr(256);
    for (int b = 0; b < nblk; b++) {
        for (int i = 0; i < 256; i++) {
            uint32_t r = (uint32_t)(xorshift64(rs) >> 32);
            xr[i] = ((float)(int(r % 2000001) - 1000000)) / 1000000.0f;
        }
        uint8_t* o = out.bytes.data() + (size_t)b * 144;
        quantize_row_q4k(xr.data(), 256, o);
        dequant_blocks(12, o, 256, out.deq.data() + (size_t)b * 256);
    }
    return out;
}

// Build the route+sort chain into dyn for M tokens / K slots / E experts
// (NC first experts are the only routable ones). Returns dyn readback.
struct Chain {
    std::vector<uint32_t> d;
    uint32_t mb = 0, co = 13568, nco = 0, listb = 0, n_exp = 0;
};
static Chain build_chain(H& h, int E, int NC, int K, int M,
                         const std::vector<float>& x_unused) {
    (void)x_unused;
    Chain c;
    const int nent = M * K;
    c.mb = 16u + 2u * (uint32_t)nent;
    std::vector<float> lo((size_t)M * E, -50.0f);
    // PRODUCTION-SHAPE routing (lesson 2026-11-01 round 2): real Distill
    // layers show HOT experts with 60-128 entries while the median is small.
    // A uniform cnt=16 fixture HID the extra m8b barrier rounds in hot tiles
    // and mispriced both cmz/m8 ratios (micro said -36%, model said +4%).
    // Half the slots now route to the last HOT experts, half spread cold.
    const int HOT = NC >= 32 ? NC / 16 : 0;         // toy shapes stay uniform
    for (int t = 0; t < M; t++) {
        for (int j = 0; j < K; j++) {
            int e = (HOT && ((t + j) & 1)) ? (NC - HOT) + (int)(((uint64_t)t * K + j) % (uint32_t)HOT)
                                           : (int)(((uint64_t)t * K + j) % (uint32_t)(NC - HOT));
            lo[(size_t)t * E + e] = 5.0f + 0.11f * (float)j + 0.0013f * (float)t;
        }
    }
    h.set_act(A_LOGITS, lo.data(), lo.size());
    c.d.assign(16000, 0);
    c.d[4] = (uint32_t)M;
    c.d[5] = c.co;
    h.wr(h.dyn, 0, c.d.data(), c.d.size() * 4);
    PC pr{}; pr.u[0] = A_LOGITS; pr.u[1] = E; pr.u[2] = K; pr.u[3] = E;
    h.dispatch(h.pipe("moe_route_b"), 1, M, 1, pr);
    PC ps{}; ps.u[0] = c.mb; ps.u[1] = E; ps.u[2] = K; ps.u[3] = M;
    h.dispatch(h.pipe("moe_sort_b"), 1, 1, 1, ps);
    h.rd(h.dyn, 0, c.d.data(), c.d.size() * 4);
    c.n_exp = c.d[c.mb];
    c.nco = c.d[c.co];
    c.listb = c.mb + 2u + 2u * c.n_exp;
    return c;
}

// GU arm at production shape: rows=n_ff_exp(512), cols=n_embd(2048), M tokens
// x K slots, per-token activations (aqo=entry/nslot), no rw (gate/up must stay
// unscaled before swiglu). NC=256 (ALL experts touched, ~16 entries each) is
// the production reality the earlier NC=64 fixture got wrong (lesson 0.1:
// cmz/m8 ratio flips with entries-per-expert, so the z-tile + re-read balance
// must match). Arms: m8 (dp4a), m8b (dp4a + LDS aq staging), cmz, grouped.
static std::vector<uint8_t>& gu_blob() {   // 151 MB, built once
    static std::vector<uint8_t> b;
    if (b.empty()) {
        const int NC = 256, rows = 512, nblk = 8;
        b.assign((size_t)NC * rows * nblk * 144, 0);
        for (int e = 0; e < NC; e++)
            for (int r = 0; r < rows; r++) {
                Q4kRow rw = q4k_row((uint64_t)e * 100003 + r, nblk);
                memcpy(b.data() + ((size_t)e * rows + r) * nblk * 144,
                       rw.bytes.data(), rw.bytes.size());
            }
    }
    return b;
}
static bool gu_scale_case(H& h, const char* spv, const char* name, int NC = 256, int row_tile = 16) {
    const int E = 256, K = 8, M = 512;
    const int rows = 512, cols = 2048, nblk = cols / 256;   // GU shape blob reuse
    const uint64_t estride = (uint64_t)rows * nblk * 144;
    h.wr(h.wq, 0, gu_blob().data(), gu_blob().size());
    std::vector<float> xt((size_t)M * cols);
    for (auto& v : xt) v = h.rndf();
    std::vector<double> xq;
    h.feed_act_q8(xt, xq);
    Chain c = build_chain(h, E, NC, K, M, xt);
    bool ok = c.nco > 0 && c.n_exp == (uint32_t)E;
    // token activations (aqo=entry/nslot), NO rw here (bit2 only): arms compared
    PC pg{};
    pg.u[0] = 0; pg.u[1] = c.mb; pg.u[2] = cols; pg.u[3] = A_TMP; pg.u[4] = rows;
    pg.u[5] = 4u; pg.u[6] = K; pg.u[7] = (uint32_t)(estride / 16);
    VkPipeline p = h.pipe(spv);
    uint32_t gx = c.nco, gy = (rows + (uint32_t)row_tile - 1u) / (uint32_t)row_tile, gz = 1;
    if (std::string(spv) == "moe_gemm_q4k_cmz") {
        gy = (rows + 63u) / 64u;
        gx = c.d[c.co + 512u];   // flat (expert,tile) worklist from sort_b:
                                 // one wg per REAL 16-entry tile, no empty z
    }
    if (std::string(spv) == "gemm_q4k_moe_g") gy = (rows + 3u) / 4u;
    h.dispatch(p, gx, gy, gz, pg);
    const int NS = 6;
    std::vector<float> gotr(rows);
    for (int si = 0; si < NS && ok; si++) {
        uint32_t entry = 17u + (uint32_t)si * ((uint32_t)(M * K) / NS);
        uint32_t e = c.d[16 + 2 * entry], tok = entry / K;
        if (e >= (uint32_t)NC) { ok = false; break; }
        h.rd(h.act, ((size_t)A_TMP + (size_t)entry * rows) * 4, gotr.data(), rows * 4);
        const double* a = xq.data() + (size_t)tok * cols;
        // Per-arm tolerance: cmz carries act+weight through f16 staging, so a
        // 2048-dot with cancellation shows ~2% rel error on small results
        // (sampled -0.288 vs -0.281). Layout bugs are O(1), so 2e-2/1e-2 still
        // catches them; dp4a arms (m8/m8b/g) are the int path -> keep tight.
        const bool f16_arm = std::string(spv) == "moe_gemm_q4k_cmz";
        const double atol = f16_arm ? 1e-2 : 3e-3, rtol = f16_arm ? 2e-2 : 5e-3;
        for (int rr = 0; rr < rows; rr += 128) {
            Q4kRow rw = q4k_row((uint64_t)e * 100003 + rr, nblk);
            double acc = 0;
            for (int k = 0; k < cols; k++) acc += (double)rw.deq[k] * a[k];
            double err = fabs((double)gotr[rr] - acc);
            if (err > atol + rtol * fabs(acc)) {
                printf("{\"m\":\"vk.%s.MISMATCH\",\"entry\":%u,\"row\":%d,\"got\":%.6g,"
                       "\"ref\":%.6g}\n", name, entry, rr, gotr[rr], acc);
                ok = false;
                break;
            }
        }
    }
    // gz MUST match the dispatch: the old hard-coded 1 benched a fraction of
    // the cmz grid (why micro said cmz-gu wins and the model said m8 wins).
    double ns = h.bench(p, gx, gy, gz, pg, h.iters);
    h.report(name, ok, ns, estride * c.nco);
    return ok;
}

// DN arm at production shape (q4k down): rows=n_embd(2048), cols=n_ff_exp(512),
// per-entry activations (flags bit1), rw folded (bit3), per-entry partial out.
// This is the exact mode of the 345 ms "pre moe cm down" bucket; the number
// here gates any further DN kernel work (z-re-stream fix etc).
static std::vector<uint8_t>& dn_blob() {   // 256 x (2048 rows x 2 blk x 144)
    static std::vector<uint8_t> b;
    if (b.empty()) {
        const int NC = 256, rows = 2048, nblk = 2;
        b.assign((size_t)NC * rows * nblk * 144, 0);
        for (int e = 0; e < NC; e++)
            for (int r = 0; r < rows; r++) {
                Q4kRow rw = q4k_row((uint64_t)(e * 7 + 1) * 100003 + r, nblk);  // != GU seeds
                memcpy(b.data() + ((size_t)e * rows + r) * nblk * 144,
                       rw.bytes.data(), rw.bytes.size());
            }
    }
    return b;
}
static bool dn_scale_case(H& h, const char* spv, const char* name, int row_tile = 64) {
    const int E = 256, NC = 256, K = 8, M = 512;
    const int rows = 2048, cols = 512, nblk = cols / 256;
    const uint64_t estride = (uint64_t)rows * nblk * 144;
    h.wr(h.wq, 0, dn_blob().data(), dn_blob().size());
    std::vector<float> xe((size_t)M * K * cols);      // entry-major (post-swiglu) rows
    for (auto& v : xe) v = h.rndf();
    std::vector<double> xq;
    h.feed_act_q8(xe, xq);
    Chain c = build_chain(h, E, NC, K, M, xe);
    bool ok = c.nco > 0 && c.n_exp == (uint32_t)E;
    PC pg{};
    pg.u[0] = 0; pg.u[1] = c.mb; pg.u[2] = cols; pg.u[3] = A_DNOUT; pg.u[4] = rows;
    pg.u[5] = 2u | 4u | 8u; pg.u[6] = K; pg.u[7] = (uint32_t)(estride / 16);
    VkPipeline p = h.pipe(spv);
    uint32_t gx = c.nco, gy = (uint32_t)((rows + row_tile - 1) / row_tile), gz = 1;
    if (std::string(spv).find("cmz") != std::string::npos) {
        gx = c.d[c.co + 512u];               // flat (expert,tile) worklist
        gy = (rows + 63u) / 64u;
    }
    h.dispatch(p, gx, gy, gz, pg);
    const int NS = 4;
    std::vector<float> gotr(rows);
    for (int si = 0; si < NS && ok; si++) {
        uint32_t entry = 31u + si * ((M * K) / NS);
        uint32_t e = c.d[16 + 2 * entry];
        float rw = uintBitsToFloat(c.d[16 + 2 * entry + 1]);
        h.rd(h.act, ((size_t)A_DNOUT + (size_t)entry * rows) * 4, gotr.data(), rows * 4);
        const double* a = xq.data() + (size_t)entry * cols;
        for (int rr = 0; rr < rows; rr += 512) {
            Q4kRow rwq = q4k_row((uint64_t)(e * 7 + 1) * 100003 + rr, nblk);
            double acc = 0;
            for (int k = 0; k < cols; k++) acc += (double)rwq.deq[k] * a[k];
            acc *= rw;
            double err = fabs((double)gotr[rr] - acc);
            if (err > 3e-3 + 5e-3 * fabs(acc)) {
                printf("{\"m\":\"vk.%s.MISMATCH\",\"entry\":%u,\"row\":%d,\"got\":%.6g,"
                       "\"ref\":%.6g}\n", name, entry, rr, gotr[rr], acc);
                ok = false;
                break;
            }
        }
    }
    double ns = h.bench(p, gx, gy, gz, pg, h.iters);
    h.report(name, ok, ns, estride * c.nco);
    return ok;
}

// ---- q6k down at production shape (the ACTIVE Distill path) ----------------
// ffn_down_exps is Q6_K, so the q4k cmz case above does not cover the matrix
// that actually runs. This case gives moe_gemm_q6k_cm and moe_gemm_q6k_m8 the
// same routing map, grid and reference, so the arm choice is micro-gated
// instead of resting on an old (drifted) model A/B.
//
// The 192 MB harness wq buffer fits 128 experts at rows=2048/cols=512 (256
// would need 218 MB). All kernel dimensions stay production-shaped; only the
// number of touched experts is halved, so compare the two arms, not absolute
// per-model ms.
static uint64_t q6k_seed(uint32_t e, int r) {
    return ((uint64_t)e * 11u + 3u) * 100003ull + (uint64_t)r;
}
// Fill one deterministic Q6_K row; any output pointer may be null.
static void q6k_fill(uint64_t seed, int nblk, uint8_t* bytes, uint16_t* ds, float* deq) {
    uint64_t rs = seed * 0x9E3779B97F4A7C15ull + 12345u;
    uint8_t raw[210];
    for (int b = 0; b < nblk; b++) {
        for (int i = 0; i < 208; i++) raw[i] = (uint8_t)(xorshift64(rs) >> 32);
        uint16_t d = float_to_half(
            0.001f + (float)(xorshift64(rs) % 100000u) / 100000.0f * 0.01f);
        memcpy(raw + 208, &d, 2);   // dequant reads d at 208
        if (bytes) memcpy(bytes + (size_t)b * 208, raw, 208);
        if (ds) ds[b] = d;
        if (deq) dequant_blocks(14, raw, 256, deq + (size_t)b * 256);
    }
}
static bool dn_q6k_case(H& h, const char* spv, const char* name, int row_tile = 0) {
    const int E = 256, NC = 128, K = 8, M = 512;
    const int rows = 2048, cols = 512, nblk = cols / 256;
    const uint64_t estride = (uint64_t)rows * nblk * 208;   // wq bytes per expert
    const uint64_t sstride = (uint64_t)rows * nblk;         // f16 scales per expert
    static std::vector<uint8_t> blob;
    static std::vector<uint16_t> scales;
    if (blob.empty()) {
        blob.assign((size_t)NC * estride, 0);
        scales.assign((size_t)NC * sstride, 0);
        for (int e = 0; e < NC; e++)
            for (int r = 0; r < rows; r++)
                q6k_fill(q6k_seed((uint32_t)e, r), nblk,
                         blob.data() + (size_t)e * estride + (size_t)r * nblk * 208,
                         scales.data() + (size_t)e * sstride + (size_t)r * nblk, nullptr);
    }
    h.wr(h.wq, 0, blob.data(), blob.size());
    h.wr(h.ws, 0, scales.data(), scales.size() * 2);

    std::vector<float> xe((size_t)M * K * cols);   // entry-major post-swiglu rows
    for (auto& v : xe) v = h.rndf();
    std::vector<double> xq;
    h.feed_act_q8(xe, xq);
    Chain c = build_chain(h, E, NC, K, M, xe);
    bool ok = c.nco > 0;

    const bool is_m8 = std::string(spv) == "moe_gemm_q6k_m8";
    const bool is_wd = std::string(spv) == "moe_gemm_q6k_m8wd";
    const bool tight = is_m8 || is_wd;
    PC pg{};
    if (is_m8) {  // wq, ws, map, out, cols, rows, stride
        pg.u[0] = 0; pg.u[1] = 0; pg.u[2] = c.mb; pg.u[3] = A_DNOUT;
        pg.u[4] = cols; pg.u[5] = rows; pg.u[6] = (uint32_t)(estride / 16);
    } else {      // wq, map, ws, cols, out, rows, stride
        pg.u[0] = 0; pg.u[1] = c.mb; pg.u[2] = 0; pg.u[3] = cols;
        pg.u[4] = A_DNOUT; pg.u[5] = rows; pg.u[6] = (uint32_t)(estride / 16);
    }
    VkPipeline p = h.pipe(spv);
    const uint32_t gx = c.nco;
    const uint32_t gy = row_tile ? (uint32_t)((rows + row_tile - 1) / row_tile)
                                 : (is_m8 ? (rows + 15u) / 16u : (rows + 63u) / 64u);
    h.dispatch(p, gx, gy, 1, pg);

    const int NS = 4;
    std::vector<float> gotr(rows);
    std::vector<float> deq((size_t)nblk * 256);
    for (int si = 0; si < NS && ok; si++) {
        uint32_t entry = 31u + si * ((M * K) / NS);
        uint32_t e = c.d[16 + 2 * entry];
        float rw = uintBitsToFloat(c.d[16 + 2 * entry + 1]);
        h.rd(h.act, ((size_t)A_DNOUT + (size_t)entry * rows) * 4, gotr.data(), rows * 4);
        const double* a = xq.data() + (size_t)entry * cols;
        const double atol = tight ? 3e-3 : 1e-2;
        const double rtol = tight ? 5e-3 : 2e-2;
        for (int rr = 0; rr < rows; rr += 512) {
            q6k_fill(q6k_seed(e, rr), nblk, nullptr, nullptr, deq.data());
            double acc = 0;
            for (int k = 0; k < cols; k++) acc += (double)deq[k] * a[k];
            acc *= rw;
            double err = fabs((double)gotr[rr] - acc);
            if (err > atol + rtol * fabs(acc)) {
                printf("{\"m\":\"vk.%s.MISMATCH\",\"entry\":%u,\"row\":%d,\"got\":%.6g,"
                       "\"ref\":%.6g}\n", name, entry, rr, gotr[rr], acc);
                ok = false;
                break;
            }
        }
    }
    double ns = h.bench(p, gx, gy, 1, pg, h.iters);
    h.report(name, ok, ns, (estride + sstride * 2) * c.nco);
    return ok;
}
static bool c_dn_q6k_cm(H& h) {
    return dn_q6k_case(h, "moe_gemm_q6k_cm", "moe_dn_q6k_cm_scale");
}
static bool c_dn_q6k_m8(H& h) {
    return dn_q6k_case(h, "moe_gemm_q6k_m8", "moe_dn_q6k_m8_scale");
}

// toy chain proving the DOWN contract end-to-end: per-entry activations
// (bit1) + rw folded (bit3) + moe_reduce-style per-entry partials. This is
// the exact mode the 2026-10-31 production fix enabled on q4k.
static bool c_moe_chain_down_toy(H& h) {
    const int E = 8, K = 4, M = 2, rows = 64, cols = 256;
    const int nblk = cols / 256;
    const uint64_t estride = (uint64_t)rows * nblk * 144;
    for (int e = 0; e < E; e++) {
        std::vector<uint8_t> blob((size_t)rows * nblk * 144);
        for (int r = 0; r < rows; r++) {
            Q4kRow rw = q4k_row((uint64_t)e * 100003 + r, nblk);
            memcpy(blob.data() + (size_t)r * nblk * 144, rw.bytes.data(), rw.bytes.size());
        }
        h.wr(h.wq, estride * e, blob.data(), blob.size());
    }
    std::vector<float> x((size_t)(M * K) * cols);   // entry-major rows
    for (auto& v : x) v = h.rndf();
    std::vector<double> xq;
    h.feed_act_q8(x, xq);
    Chain c = build_chain(h, E, E, K, M, x);
    bool ok = c.nco > 0 && c.n_exp == (uint32_t)E;
    PC pg{};
    pg.u[0] = 0; pg.u[1] = c.mb; pg.u[2] = cols; pg.u[3] = A_TMP; pg.u[4] = rows;
    pg.u[5] = 2u | 4u | 8u; pg.u[6] = K; pg.u[7] = (uint32_t)(estride / 16);
    VkPipeline p = h.pipe("moe_gemm_q4k_cmz");
    uint32_t gx = c.nco, gy = (rows + 63u) / 64u;
    h.dispatch(p, gx, gy, 1, pg);
    std::vector<double> ref((size_t)M * K * rows, 0.0);
    std::vector<float> got((size_t)M * K * rows);
    h.rd(h.act, (size_t)A_TMP * 4, got.data(), got.size() * 4);
    for (uint32_t e = 0; e < c.n_exp && ok; e++) {
        uint32_t st = c.d[c.mb + 1 + e], nx = c.d[c.mb + 2 + e];
        for (uint32_t j = st; j < nx; j++) {
            uint32_t entry = c.d[c.listb + j];
            float rwf = uintBitsToFloat(c.d[16 + 2 * entry + 1]);
            Q4kRow erow = q4k_row((uint64_t)e * 100003 + 0, nblk);  // row 0..rows-1:
            for (int r = 0; r < rows; r++) {
                Q4kRow rw = q4k_row((uint64_t)e * 100003 + r, nblk);
                const double* a = xq.data() + (size_t)entry * cols;
                double acc = 0;
                for (int k = 0; k < cols; k++) acc += (double)rw.deq[k] * a[k];
                ref[(size_t)entry * rows + r] = (double)rwf * acc;
                (void)erow;
            }
        }
    }
    ok = h.cmp("moe_cmz_down_toy", got.data(), ref.data(), ref.size(), 5e-3, 3e-3) && ok;
    double ns = h.bench(p, gx, gy, 1, pg, h.iters);
    h.report("moe_cmz_down_toy", ok, ns, estride * c.nco);
    return ok;
}

static bool c_gu_m8_scale(H& h)  { return gu_scale_case(h, "moe_gemm_q4k_m8", "moe_gu_m8_scale"); }
static bool c_gu_m8b_scale(H& h) { return gu_scale_case(h, "moe_gemm_q4k_m8b", "moe_gu_m8b_scale"); }
static bool c_gu_m8b_nc128(H& h) { return gu_scale_case(h, "moe_gemm_q4k_m8b", "moe_gu_m8b_nc128", 128); }
static bool c_gu_m8w_scale(H& h) { return gu_scale_case(h, "moe_gemm_q4k_m8w", "moe_gu_m8w_scale", 256, 64); }
static bool c_gu_m8w2_scale(H& h) { return gu_scale_case(h, "moe_gemm_q4k_m8w2", "moe_gu_m8w2_scale", 256, 128); }
static bool c_gu_m8w1_scale(H& h) { return gu_scale_case(h, "moe_gemm_q4k_m8w1", "moe_gu_m8w1_scale", 256, 256); }
static bool c_gu_cmz_scale(H& h) { return gu_scale_case(h, "moe_gemm_q4k_cmz", "moe_gu_cmz_scale"); }
static bool c_gu_g_scale(H& h)   { return gu_scale_case(h, "gemm_q4k_moe_g", "moe_gu_grouped_scale"); }
static bool c_dn_cmz_scale(H& h) { return dn_scale_case(h, "moe_gemm_q4k_cmz", "moe_dn_cmz_scale"); }
static bool c_dn_m8wd_scale(H& h) { return dn_scale_case(h, "moe_gemm_q4k_m8wd", "moe_dn_m8wd_scale", 256); }


// Interleaved A/B for the GU kernels: same fixtures as gu_scale_case, but every
// arm is timed in alternating rounds so iGPU clock drift cancels out. Absolute
// micro numbers move ~20 % between processes; only paired deltas are usable.
static bool c_gu_ab(H& h) {
    const int E = 256, K = 8, M = 512;
    const int rows = 512, cols = 2048, nblk = cols / 256;
    const uint64_t estride = (uint64_t)rows * nblk * 144;
    h.wr(h.wq, 0, gu_blob().data(), gu_blob().size());
    std::vector<float> xt((size_t)M * cols);
    for (auto& v : xt) v = h.rndf();
    std::vector<double> xq;
    h.feed_act_q8(xt, xq);
    Chain c = build_chain(h, E, 256, K, M, xt);
    PC pg{};
    pg.u[0] = 0; pg.u[1] = c.mb; pg.u[2] = cols; pg.u[3] = A_TMP; pg.u[4] = rows;
    pg.u[5] = 4u; pg.u[6] = K; pg.u[7] = (uint32_t)(estride / 16);

    struct Arm { const char* name; const char* spv; int tile; };
    const Arm arms[] = {
        {"m8b",  "moe_gemm_q4k_m8b", 16},
        {"m8w1", "moe_gemm_q4k_m8w1", 256},
        {"m8w2", "moe_gemm_q4k_m8w2", 128},
        {"m8w4", "moe_gemm_q4k_m8w4", 64},
    };
    const int NA = (int)(sizeof(arms) / sizeof(arms[0])), ROUNDS = 9, WARM = 2;
    std::vector<std::vector<double>> t(NA);
    for (int r = 0; r < ROUNDS; r++)
        for (int a = 0; a < NA; a++) {
            VkPipeline p = h.pipe(arms[a].spv);
            uint32_t gx = c.nco, gy = (uint32_t)((rows + arms[a].tile - 1) / arms[a].tile);
            t[a].push_back(h.bench(p, gx, gy, 1, pg, 5) / 1e6);
        }
    double base = 0.0;
    for (int a = 0; a < NA; a++) {
        std::vector<double> v(t[a].begin() + WARM, t[a].end());
        std::sort(v.begin(), v.end());
        double med = v[v.size() / 2];
        if (a == 0) base = med;
        printf("{\"m\":\"vk.gu_ab.%s\",\"ms\":%.3f,\"vs_base_pct\":%+.1f}\n",
               arms[a].name, med, 100.0 * (med - base) / base);
    }
    return true;
}

// ---- split_gemv: CPU Q4_K GEMV + GPU gemv_q4k on one big matrix -------------
// The point is the real question for a CPU+GPU split: on a DRAM-sized matrix,
// can a CPU row slice run CONCURRENTLY with the GPU without slowing either side
// enough to erase the gain? Both read the same quantized activations; the split
// is by output rows, so no result merging is needed beyond writing disjoint
// ranges of the output buffer.
struct CpuGemvPool {
    std::vector<std::thread> th;
    std::atomic<int> gen{0}, done{0}, stopf{0};
    const uint8_t* w = nullptr;
    int cols = 0, r0 = 0, r1 = 0, n = 0;
    const int8_t* aq = nullptr;
    const uint16_t* asc = nullptr;
    const int32_t* asum = nullptr;
    float* out = nullptr;

    void worker(int id) {
        int seen = 0;
        while (true) {
            while (gen.load(std::memory_order_acquire) == seen) {
                if (stopf.load(std::memory_order_relaxed)) return;
                _mm_pause();
            }
            if (stopf.load(std::memory_order_relaxed)) return;
            seen = gen.load(std::memory_order_relaxed);
            int b = r0 + (int)((int64_t)(r1 - r0) * id / n);
            int e = r0 + (int)((int64_t)(r1 - r0) * (id + 1) / n);
            q4k_gemv_rows(w, cols, b, e, aq, asc, asum, out);
            done.fetch_add(1, std::memory_order_release);
        }
    }
    void start(int nthreads) {
        n = nthreads;
        th.reserve(nthreads);
        for (int i = 0; i < n; i++) th.emplace_back(&CpuGemvPool::worker, this, i);
    }
    void kick(int a, int b, const uint8_t* wp, int cols_, const int8_t* aq_,
              const uint16_t* asc_, const int32_t* asum_, float* out_) {
        w = wp; cols = cols_; aq = aq_; asc = asc_; asum = asum_; out = out_;
        r0 = a; r1 = b;
        done.store(0, std::memory_order_relaxed);
        gen.fetch_add(1, std::memory_order_release);
    }
    void wait() {
        while (done.load(std::memory_order_acquire) < n) _mm_pause();
    }
    void shutdown() {
        stopf.store(1);
        gen.fetch_add(1);
        for (auto& t : th) t.join();
        th.clear();
    }
};

static uint16_t f2h(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000;
    int exp = (int)((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = x & 0x7FFFFF;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static bool c_split_gemv(H& h) {
    const int cols = 4096;
    const int rows = 24576;                       // 56.6 MB of Q4_K weights
    int nthreads = 8;
    if (const char* e = getenv("AULTRAI_SPLIT_THREADS")) nthreads = atoi(e);
    if (nthreads < 1) nthreads = 1;
    const int sb_row = cols / 256;
    const size_t wbytes = (size_t)rows * sb_row * 144;

    // Valid Q4_K blocks: small d/dmin, random scales and quants.
    uint8_t* w = (uint8_t*)h.wq.ptr;
    uint32_t r = 0x1234567u;
    auto nx = [&]() { r ^= r << 13; r ^= r >> 17; r ^= r << 5; return r; };
    for (int row = 0; row < rows; row++) {
        for (int s = 0; s < sb_row; s++) {
            uint8_t* b = w + ((size_t)row * sb_row + s) * 144;
            *(uint16_t*)b = f2h(0.010f + 0.002f * (float)(nx() % 5));
            *(uint16_t*)(b + 2) = f2h(0.004f + 0.001f * (float)(nx() % 5));
            for (int i = 0; i < 12; i++) b[4 + i] = (uint8_t)nx();
            for (int i = 0; i < 128; i++) b[16 + i] = (uint8_t)nx();
        }
    }
    h.vk.flush(h.wq);

    std::vector<float> x((size_t)cols);
    for (auto& v : x) v = h.rndf();
    std::vector<double> xq;
    h.feed_act_q8(x, xq);

    const uint8_t* wc = (const uint8_t*)h.wq.ptr;
    const int8_t* aq = (const int8_t*)h.aq.ptr;
    const uint16_t* asc = (const uint16_t*)h.asc.ptr;
    const int32_t* asum = (const int32_t*)h.asum.ptr;
    float* outg = (float*)h.act.ptr + A_OUT;

    VkPipeline p = h.pipe("gemv_q4k");
    PC pc{};
    pc.u[0] = 0; pc.u[1] = A_OUT; pc.u[2] = cols; pc.u[3] = rows; pc.u[4] = 0;
    uint32_t gx = (rows + 3) / 4;
    h.dispatch(p, gx, 1, 1, pc);
    std::vector<float> gpuOut(rows);
    h.rd(h.act, (size_t)A_OUT * 4, gpuOut.data(), (size_t)rows * 4);

    // CPU reference against the GPU output (same quantized activations).
    std::vector<float> cpuOut(rows);
    q4k_gemv_rows(wc, cols, 0, rows, aq, asc, asum, cpuOut.data());
    bool ok = true;
    size_t bad = 0;
    double maxrel = 0;
    for (int i = 0; i < rows; i++) {
        double a = (double)gpuOut[i], b = (double)cpuOut[i];
        double d = fabs(a - b), den = fmax(fabs(a), fabs(b));
        double rel = den > 1e-6 ? d / den : d;
        if (rel > maxrel) maxrel = rel;
        if (rel > 2e-3 && d > 2e-3) bad++;
    }
    if (bad) ok = false;
    printf("{\"m\":\"vk.split_gemv_check\",\"rows\":%d,\"bad\":%zu,\"maxrel\":%.2e}\n", rows, bad, maxrel);
    fflush(stdout);

    CpuGemvPool pool;
    pool.start(nthreads);

    const int reps = 3;
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto ms = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };

    auto bench_gpu = [&](int a, int b) {
        PC q{};
        q.u[0] = (uint32_t)((size_t)a * sb_row * 144 / 16);   // wq_off in uvec4
        q.u[1] = A_OUT + a;
        q.u[2] = cols;
        q.u[3] = b - a;
        q.u[4] = 0;
        double best = 1e9;
        for (int i = 0; i < reps + 1; i++) {
            auto t0 = now();
            h.dispatch(p, ((b - a) + 3) / 4, 1, 1, q);
            auto t1 = now();
            double t = ms(t0, t1);
            if (i && t < best) best = t;
        }
        return best;
    };
    auto bench_cpu = [&](int a, int b) {
        double best = 1e9;
        for (int i = 0; i < reps + 1; i++) {
            auto t0 = now();
            pool.kick(a, b, wc, cols, aq, asc, asum, cpuOut.data());
            pool.wait();
            auto t1 = now();
            double t = ms(t0, t1);
            if (i && t < best) best = t;
        }
        return best;
    };
    auto bench_split = [&](int a) {
        // GPU rows [0,a), CPU rows [a,rows)
        PC q{};
        q.u[1] = A_OUT;
        q.u[2] = cols;
        q.u[3] = a;
        double best = 1e9, bg = 0, bc = 0;
        for (int i = 0; i < reps + 1; i++) {
            auto t0 = now();
            pool.kick(a, rows, wc, cols, aq, asc, asum, outg);
            h.dispatch(p, (a + 3) / 4, 1, 1, q);
            auto t1 = now();
            pool.wait();
            auto t2 = now();
            double tg = ms(t0, t1), tc = ms(t0, t2), wall = std::max(tg, tc);
            if (i && wall < best) { best = wall; bg = tg; bc = tc; }
        }
        printf("{\"m\":\"vk.split_gemv_detail\",\"gpu_rows\":%d,\"cpu_rows\":%d,"
               "\"gpu_ms\":%.3f,\"cpu_ms\":%.3f,\"wall_ms\":%.3f,"
               "\"gpu_gbs\":%.1f,\"cpu_gbs\":%.1f,\"combined_gbs\":%.1f}\n",
               a, rows - a, bg, bc, best, (double)a * sb_row * 144 / (bg * 1e6),
               (double)(rows - a) * sb_row * 144 / (bc * 1e6), wbytes / (best * 1e6));
        fflush(stdout);
        return best;
    };

    double tg = bench_gpu(0, rows);
    double tc = bench_cpu(0, rows);
    printf("{\"m\":\"vk.split_gemv_detail\",\"gpu_rows\":%d,\"cpu_rows\":0,\"gpu_ms\":%.3f,"
           "\"cpu_ms\":0,\"wall_ms\":%.3f,\"gpu_gbs\":%.1f,\"cpu_gbs\":0,\"combined_gbs\":%.1f}\n",
           rows, tg, tg, wbytes / (tg * 1e6), wbytes / (tg * 1e6));
    printf("{\"m\":\"vk.split_gemv_detail\",\"gpu_rows\":0,\"cpu_rows\":%d,\"gpu_ms\":0,"
           "\"cpu_ms\":%.3f,\"wall_ms\":%.3f,\"gpu_gbs\":0,\"cpu_gbs\":%.1f,\"combined_gbs\":%.1f}\n",
           rows, tc, tc, wbytes / (tc * 1e6), wbytes / (tc * 1e6));
    fflush(stdout);

    double t60 = bench_split((int)(rows * 0.6));
    double t50 = bench_split(rows / 2);
    double t40 = bench_split((int)(rows * 0.4));
    double t30 = bench_split((int)(rows * 0.3));
    double t65 = bench_split((int)(rows * 0.65));
    double t70 = bench_split((int)(rows * 0.7));

    h.report("split_gemv_gpu", ok, tg * 1e6, (double)wbytes);
    h.report("split_gemv_cpu", ok, tc * 1e6, (double)wbytes);
    h.report("split_gemv_60_40", ok, t60 * 1e6, (double)wbytes);
    h.report("split_gemv_50_50", ok, t50 * 1e6, (double)wbytes);
    h.report("split_gemv_40_60", ok, t40 * 1e6, (double)wbytes);
    h.report("split_gemv_30_70", ok, t30 * 1e6, (double)wbytes);
    h.report("split_gemv_65_35", ok, t65 * 1e6, (double)wbytes);
    h.report("split_gemv_70_30", ok, t70 * 1e6, (double)wbytes);

    pool.shutdown();
    return ok;
}

const std::vector<Case>& cases_gemm() {
    static std::vector<Case> v = {
        {"split_gemv", c_split_gemv},
        {"gemv_q4k", c_gemv_q4k},
        {"gemv_q6k", c_gemv_q6k},
        {"gemv_q8_0", c_gemv_q8_0},
        {"gemm_q4k", c_gemm_q4k},
        {"gemm_q4k_m1", c_gemm_q4k_m1},
        {"gemm_q4k_m3", c_gemm_q4k_m3},
        {"gemm_q4k_m3_qkv", c_gemm_q4k_m3_qkv},
        {"gemv_q4k_m1", c_gemv_q4k_m1},
        {"gemv_q4k_m3", c_gemv_q4k_m3},
        {"gemv_q4k_m1_qkv", c_gemv_q4k_m1_qkv},
        {"gemv_q4k_m3_qkv", c_gemv_q4k_m3_qkv},
        {"gemv_q6k_m1_qkv", c_gemv_q6k_m1_qkv},
        {"gemv_q6k_m3_qkv", c_gemv_q6k_m3_qkv},
        {"gemv_q4k_qkv", c_gemv_q4k_qkv},
        {"gemm_q4k_tail", c_gemm_q4k_t20},
        {"gemv_q4k_moe", c_gemv_q4k_moe},
        {"gemv_q6k_moe", c_gemv_q6k_moe},
        {"gemv_q8_moe", c_gemv_q8_moe},
        {"moe_cmz_down_toy", c_moe_chain_down_toy},
        {"moe_gu_m8_scale", c_gu_m8_scale},
        {"moe_gu_m8b_scale", c_gu_m8b_scale},
        {"moe_gu_m8b_nc128", c_gu_m8b_nc128},
        {"moe_gu_m8w_scale", c_gu_m8w_scale},
        {"gu_ab", c_gu_ab},
        {"moe_gu_m8w2_scale", c_gu_m8w2_scale},
        {"moe_gu_m8w1_scale", c_gu_m8w1_scale},
        {"moe_gu_cmz_scale", c_gu_cmz_scale},
        {"moe_gu_grouped_scale", c_gu_g_scale},
        {"moe_dn_cmz_scale", c_dn_cmz_scale},
        {"moe_dn_m8wd_scale", c_dn_m8wd_scale},
        {"moe_dn_q6k_cm_scale", c_dn_q6k_cm},
        {"moe_dn_q6k_m8_scale", c_dn_q6k_m8},
    };
    return v;
}

}  // namespace aul







