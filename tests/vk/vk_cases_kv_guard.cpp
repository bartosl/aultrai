// Safety bounds: KV writes stop at ctx, and the MoE flat worklist is sized for
// more than the old fixed 512 descriptors.
#include "vk_harness.h"

namespace aul {
namespace {

// kv_store: pos == ctx must write nothing; pos == ctx-1 writes only that row.
bool c_kv_store_ctx_guard(H& h) {
    const int nkv = 4, hd = 128, ctx = 256, layer = 1;
    const int total = nkv * hd;
    const size_t rows = (size_t)(layer + 1) * nkv;
    const size_t kv_elems = rows * ctx * hd;
    std::vector<float> k(total), v(total);
    for (auto& x : k) x = h.rndf();
    for (auto& x : v) x = h.rndf();
    h.zero();
    h.set_act(A_K, k.data(), total);
    h.set_act(A_V, v.data(), total);

    PC pc{};
    pc.u[0] = A_K; pc.u[1] = A_V; pc.u[2] = layer; pc.u[3] = nkv; pc.u[4] = hd; pc.u[5] = ctx;
    VkPipeline p = h.pipe("kv_store");

    // pos == ctx: the guard must skip every write.
    uint32_t d[16] = {0};
    d[9] = (uint32_t)ctx;
    h.wr(h.dyn, 0, d, sizeof(d));
    h.dispatch(p, (total + 255) / 256, 1, 1, pc);
    std::vector<uint16_t> gk(kv_elems), gv(kv_elems);
    h.rd(h.kc, 0, gk.data(), gk.size() * 2);
    h.rd(h.vc, 0, gv.data(), gv.size() * 2);
    bool ok = true;
    for (size_t i = 0; i < kv_elems && ok; i++) {
        if (gk[i] != 0 || gv[i] != 0) {
            printf("{\"m\":\"vk.kv_store_ctx_guard.LEAK\",\"i\":%zu}\n", i);
            ok = false;
        }
    }

    // pos == ctx-1: exactly that row per kv head, nothing else.
    d[9] = (uint32_t)(ctx - 1);
    h.wr(h.dyn, 0, d, sizeof(d));
    h.dispatch(p, (total + 255) / 256, 1, 1, pc);
    h.rd(h.kc, 0, gk.data(), gk.size() * 2);
    h.rd(h.vc, 0, gv.data(), gv.size() * 2);
    for (int hh = 0; hh < nkv && ok; hh++)
        for (int dd = 0; dd < hd && ok; dd++) {
            const size_t off = ((size_t)(layer * nkv + hh) * ctx + (ctx - 1)) * hd + dd;
            const uint16_t ek = float_to_half(k[hh * hd + dd]);
            const uint16_t ev = float_to_half(v[hh * hd + dd]);
            if (gk[off] != ek || gv[off] != ev) {
                printf("{\"m\":\"vk.kv_store_ctx_guard.MISS\",\"h\":%d,\"d\":%d}\n", hh, dd);
                ok = false;
            }
        }
    h.report("kv_store_ctx_guard", ok, 0, 0);
    return ok;
}

// kv_store_batch: a chunk that starts at ctx-1 writes only row 0 and drops the
// rows that would land at/after ctx.
bool c_kv_store_batch_ctx_guard(H& h) {
    const int nkv = 4, hd = 128, ctx = 256, layer = 0, M = 3;
    const int total = nkv * hd, stride = total * 2;
    const size_t kv_elems = (size_t)nkv * ctx * hd;
    std::vector<float> kv((size_t)M * stride);
    for (auto& x : kv) x = h.rndf();
    h.zero();
    h.set_act(A_K, kv.data(), kv.size());

    PC pc{};
    pc.u[0] = A_K; pc.u[1] = A_K + total; pc.u[2] = layer; pc.u[3] = nkv;
    pc.u[4] = hd; pc.u[5] = ctx; pc.u[6] = stride;
    uint32_t d[16] = {0};
    d[0] = (uint32_t)(ctx - 1);
    d[4] = M;
    h.wr(h.dyn, 0, d, sizeof(d));
    VkPipeline p = h.pipe("kv_store_batch");
    const uint32_t gx = (uint32_t)M * ((total + 255) / 256);
    h.dispatch(p, gx, 1, 1, pc);

    std::vector<uint16_t> gk(kv_elems), gv(kv_elems);
    h.rd(h.kc, 0, gk.data(), gk.size() * 2);
    h.rd(h.vc, 0, gv.data(), gv.size() * 2);
    bool ok = true;
    for (int hh = 0; hh < nkv && ok; hh++)
        for (int dd = 0; dd < hd && ok; dd++) {
            const size_t off = ((size_t)hh * ctx + (ctx - 1)) * hd + dd;
            const uint16_t ek = float_to_half(kv[hh * hd + dd]);
            const uint16_t ev = float_to_half(kv[(size_t)total + hh * hd + dd]);
            if (gk[off] != ek || gv[off] != ev) {
                printf("{\"m\":\"vk.kv_store_batch_ctx_guard.MISS\",\"h\":%d,\"d\":%d}\n", hh, dd);
                ok = false;
            }
        }
    // Rows 1..M-1 map to ctx/ctx+1: the guard must leave every other cell zero.
    for (size_t i = 0; i < kv_elems && ok; i++) {
        // the written row is the last row of each kv head; everything else is 0
        const size_t row = i / (size_t)hd;
        const bool written = (row % (size_t)ctx) == (size_t)(ctx - 1);
        if (!written && (gk[i] != 0 || gv[i] != 0)) {
            printf("{\"m\":\"vk.kv_store_batch_ctx_guard.LEAK\",\"i\":%zu}\n", i);
            ok = false;
        }
    }
    h.report("kv_store_batch_ctx_guard", ok, 0, 0);
    return ok;
}

// moe_sort_b flat worklist: 200 experts with 17 entries each (plus the rest on
// one expert) needs 571 descriptors, past the old fixed 512. The kernel must
// emit exactly the CPU list and leave the reserved tail untouched.
bool c_moe_flat_bound(H& h) {
    const uint32_t n_exp = 200, M = 256, top_k = 24;
    const uint32_t total = M * top_k;
    const uint32_t co = 13000; // dyn[16384]; co+513+585 < 16384
    const uint32_t cap = n_exp + total / 16u + 1u;
    const int hot = 199; // experts 0..198 get 17 entries, expert 199 the rest
    std::vector<uint32_t> d(16384, 0);
    d[4] = M;
    d[5] = co;
    const uint32_t first = (uint32_t)hot * 17u;
    for (uint32_t i = 0; i < total; i++)
        d[16u + 2u * i] = (i < first) ? i / 17u : (uint32_t)hot;
    // expected flat list in expert order (prefix scan over ceil(cnt/16))
    std::vector<uint32_t> want;
    for (uint32_t e = 0; e < n_exp; e++) {
        uint32_t cnt = (e < (uint32_t)hot) ? 17u : (total - first);
        uint32_t tiles = (cnt + 15u) / 16u;
        for (uint32_t j = 0; j < tiles; j++) want.push_back(e | (j << 16u));
    }
    const uint32_t expected = (uint32_t)want.size();
    // sentinel the descriptor region (and 16 words past the reserved cap)
    for (uint32_t i = 0; i < cap + 16u; i++) d[co + 513u + i] = 0xDEADBEEFu;
    h.zero();
    h.wr(h.dyn, 0, d.data(), d.size() * 4);

    PC pc{};
    pc.u[0] = 16u + 2u * total; // map_off
    pc.u[1] = n_exp;
    pc.u[2] = top_k;
    pc.u[3] = M;
    h.dispatch(h.pipe("moe_sort_b"), 1, 1, 1, pc);

    h.rd(h.dyn, 0, d.data(), d.size() * 4);
    bool ok = d[co + 512u] == expected;
    if (!ok)
        printf("{\"m\":\"vk.moe_flat_bound.COUNT\",\"got\":%u,\"want\":%u}\n",
               d[co + 512u], expected);
    if (expected <= 512u) {
        printf("{\"m\":\"vk.moe_flat_bound.SETUP\",\"count\":%u}\n", expected);
        ok = false;
    }
    for (uint32_t i = 0; i < expected && ok; i++) {
        if (d[co + 513u + i] != want[i]) {
            printf("{\"m\":\"vk.moe_flat_bound.DESC\",\"i\":%u,\"got\":%u,\"want\":%u}\n",
                   i, d[co + 513u + i], want[i]);
            ok = false;
        }
    }
    for (uint32_t i = expected; i < cap + 16u && ok; i++) {
        if (d[co + 513u + i] != 0xDEADBEEFu) {
            printf("{\"m\":\"vk.moe_flat_bound.OVERRUN\",\"i\":%u}\n", i);
            ok = false;
        }
    }
    h.report("moe_flat_bound", ok, 0, 0);
    return ok;
}

} // namespace

VK_REGISTER_CASE("kv_store_ctx_guard", c_kv_store_ctx_guard);
VK_REGISTER_CASE("kv_store_batch_ctx_guard", c_kv_store_batch_ctx_guard);
VK_REGISTER_CASE("moe_flat_bound", c_moe_flat_bound);

} // namespace aul
