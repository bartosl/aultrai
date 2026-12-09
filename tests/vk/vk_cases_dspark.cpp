// P4.2: dspark_capture copies m rows of act[src] into plane `plane` of a
// [m][planes][width] f32 staging arena with the destination row stride. It is
// a pure f32 copy, so the check is bit-exact. The synthetic layout matches the
// engine (plane-major inside a row: dst + row*planes*width + plane*width + i)
// and the runtime row mask dyn[4] is exercised separately.
#include "vk_harness.h"
#include <algorithm>

namespace aul {

static bool c_dspark_capture(H& h) {
    const int width = 64, rows = 3, planes = 5, stride = planes * width, plane = 2;
    std::vector<float> src((size_t)rows * width);
    for (auto& v : src) v = h.rndf();
    h.set_act(A_X, src.data(), src.size());
    std::vector<float> poison((size_t)rows * stride, -777.0f);
    PC pc{};
    pc.u[0] = A_X; pc.u[1] = A_LOGITS; pc.u[2] = width; pc.u[3] = plane; pc.u[4] = stride;
    VkPipeline p = h.pipe("dspark_capture");
    const uint32_t gx = (uint32_t)rows * ((width + 255) / 256);

    // A: dyn[4] = rows -> every row copied into the one plane, all other planes
    // and all bytes outside the destination slice stay untouched.
    uint32_t d[16] = {0};
    d[4] = (uint32_t)rows;
    h.wr(h.dyn, 0, d, sizeof(d));
    h.set_act(A_LOGITS, poison.data(), poison.size());
    h.dispatch(p, gx, 1, 1, pc);
    auto got = h.get_act(A_LOGITS, poison.size());
    std::vector<float> ref = poison;
    for (int r = 0; r < rows; r++)
        for (int i = 0; i < width; i++)
            ref[(size_t)r * stride + plane * width + i] = src[(size_t)r * width + i];
    bool ok = h.cmp_exact("dspark_capture", got.data(), ref.data(), ref.size() * 4);

    // B: dyn[4] = 2 -> row 2 is not valid in the chunk and must not be copied
    // (the last prefill chunk is shorter than the captured M).
    d[4] = 2;
    h.wr(h.dyn, 0, d, sizeof(d));
    h.set_act(A_LOGITS, poison.data(), poison.size());
    h.dispatch(p, gx, 1, 1, pc);
    got = h.get_act(A_LOGITS, poison.size());
    ref = poison;
    for (int r = 0; r < 2; r++)
        for (int i = 0; i < width; i++)
            ref[(size_t)r * stride + plane * width + i] = src[(size_t)r * width + i];
    ok = h.cmp_exact("dspark_capture_mask", got.data(), ref.data(), ref.size() * 4) && ok;

    double ns = h.bench(p, gx, 1, 1, pc, h.iters);
    h.report("dspark_capture", ok, ns, (double)src.size() * 4 * 2);
    return ok;
}

VK_REGISTER_CASE("dspark_capture", c_dspark_capture);

// P4.3/P4.3b: draft block attention. 3 context positions + 7 block rows
// (production block_size), n_rows=3 so a mix-up between the flags' n_block and
// n_rows fields cannot cancel. Fixed production shape (32/2 heads, hd 128,
// group 16). The reference uses the same packed strides; the bidirectional
// reference proves that block row 0 sees all 7 block rows and every context key
// (the causal variant must differ).
static bool c_dspark_attn(H& h) {
    const int rows = 3, nctx = 3, nblk = 7;
    const uint32_t QO = A_X, OO = A_LOGITS, CK = A_TMP, CV = A_BIG, BK = A_DNOUT, BV = A_SSMX;
    const int qstride = 4608, ostride = 4096, kvstride = 256;
    std::vector<float> q((size_t)rows * qstride), ck((size_t)nctx * kvstride),
        cv((size_t)nctx * kvstride), bk((size_t)nblk * kvstride), bv((size_t)nblk * kvstride);
    for (auto& v : q) v = h.rndf();
    for (auto& v : ck) v = h.rndf();
    for (auto& v : cv) v = h.rndf();
    for (auto& v : bk) v = h.rndf();
    for (auto& v : bv) v = h.rndf();
    h.set_act(QO, q.data(), q.size());
    h.set_act(CK, ck.data(), ck.size());
    h.set_act(CV, cv.data(), cv.size());
    h.set_act(BK, bk.data(), bk.size());
    h.set_act(BV, bv.data(), bv.size());

    auto ref = [&](bool causal, std::vector<double>& out) {
        out.assign((size_t)rows * ostride, 0.0);
        const double scale = 1.0 / std::sqrt(128.0);
        for (int r = 0; r < rows; r++)
            for (int qh = 0; qh < 32; qh++) {
                const int kvh = qh / 16;
                std::vector<double> s;
                std::vector<const float*> kv;
                for (int p = 0; p < nctx; p++) {
                    const float* k = &ck[(size_t)p * kvstride + kvh * 128];
                    double d = 0;
                    for (int i = 0; i < 128; i++) d += (double)q[(size_t)r * qstride + qh * 128 + i] * k[i];
                    s.push_back(d * scale);
                    kv.push_back(&cv[(size_t)p * kvstride + kvh * 128]);
                }
                const int lim = causal ? (r + 1) : nblk;
                for (int b = 0; b < lim; b++) {
                    const float* k = &bk[(size_t)b * kvstride + kvh * 128];
                    double d = 0;
                    for (int i = 0; i < 128; i++) d += (double)q[(size_t)r * qstride + qh * 128 + i] * k[i];
                    s.push_back(d * scale);
                    kv.push_back(&bv[(size_t)b * kvstride + kvh * 128]);
                }
                double mx = s[0];
                for (double v : s) mx = std::max(mx, v);
                double sum = 0;
                std::vector<double> w(s.size());
                for (size_t i = 0; i < s.size(); i++) { w[i] = std::exp(s[i] - mx); sum += w[i]; }
                for (int i = 0; i < 128; i++) {
                    double a = 0;
                    for (size_t j = 0; j < s.size(); j++) a += w[j] * kv[j][i];
                    out[(size_t)r * ostride + qh * 128 + i] = a / sum;
                }
            }
    };

    std::vector<double> refbi, refc;
    ref(false, refbi);
    ref(true, refc);

    PC pc{};
    pc.u[0] = QO; pc.u[1] = OO; pc.u[2] = CK; pc.u[3] = CV; pc.u[4] = BK; pc.u[5] = BV;
    pc.u[6] = 0; pc.u[7] = (uint32_t)nblk | ((uint32_t)rows << 8);
    uint32_t d[16] = {0};
    d[1] = (uint32_t)nctx;
    h.wr(h.dyn, 0, d, sizeof(d));
    VkPipeline p = h.pipe("dspark_attn");
    h.dispatch(p, (uint32_t)rows * 32u, 1, 1, pc);
    auto got = h.get_act(OO, (size_t)rows * ostride);
    bool ok = h.cmp("dspark_attn", got.data(), refbi.data(), refbi.size(), 2e-4, 2e-5);

    // Causal arm: the diagnostic flag must reproduce the causal reference and
    // must differ from the bidirectional one (row 0 sees block rows 1..6).
    pc.u[7] = (uint32_t)nblk | ((uint32_t)rows << 8) | 0x10000u;
    h.dispatch(p, (uint32_t)rows * 32u, 1, 1, pc);
    got = h.get_act(OO, (size_t)rows * ostride);
    ok = h.cmp("dspark_attn_causal", got.data(), refc.data(), refc.size(), 2e-4, 2e-5) && ok;
    double maxdiff = 0;
    for (size_t i = 0; i < refbi.size(); i++) maxdiff = std::max(maxdiff, std::fabs(refbi[i] - refc[i]));
    if (maxdiff < 1e-3) { fprintf(stderr, "dspark_attn: causal refs are identical\n"); ok = false; }

    pc.u[7] = (uint32_t)nblk | ((uint32_t)rows << 8);
    double ns = h.bench(p, (uint32_t)rows * 32u, 1, 1, pc, h.iters);
    h.report("dspark_attn", ok, ns, (double)rows * ostride * 4);
    return ok;
}

VK_REGISTER_CASE("dspark_attn", c_dspark_attn);

// P4.3: dspark_kv rotates the block K pair (j, j+64) and copies V into the
// compact [row][kv][hd] draft layout.
static bool c_dspark_kv(H& h) {
    const int rows = 2, kvh_n = 2, hd = 128, stride = 4608;
    const uint32_t KS = A_K, VS = A_V, KD = A_TMP, VD = A_BIG, WF = 64;
    const uint32_t pos0 = 5, invoff = 64;
    std::vector<float> k((size_t)rows * stride), v((size_t)rows * stride);
    for (auto& x : k) x = h.rndf();
    for (auto& x : v) x = h.rndf();
    h.set_act(KS, k.data(), k.size());
    h.set_act(VS, v.data(), v.size());
    std::vector<float> inv(64);
    for (int i = 0; i < 64; i++) inv[i] = 0.25f / (float)(i + 1);
    h.wr(h.wf, (size_t)invoff * 4, inv.data(), inv.size() * 4);

    PC pc{};
    pc.u[0] = KS; pc.u[1] = VS; pc.u[2] = KD; pc.u[3] = VD;
    pc.u[4] = stride; pc.u[5] = invoff; pc.u[6] = 0; pc.u[7] = hd;
    uint32_t d[16] = {0};
    d[0] = pos0;
    h.wr(h.dyn, 0, d, sizeof(d));
    VkPipeline p = h.pipe("dspark_kv");
    h.dispatch(p, (uint32_t)(rows * kvh_n), 1, 1, pc);
    auto gk = h.get_act(KD, (size_t)rows * kvh_n * hd);
    auto gv = h.get_act(VD, (size_t)rows * kvh_n * hd);

    std::vector<double> rk(gk.size()), rv(gv.size());
    const int halfd = hd / 2;
    for (int r = 0; r < rows; r++)
        for (int hh = 0; hh < kvh_n; hh++) {
            const int sb = r * stride + hh * hd;
            const int db = (r * kvh_n + hh) * hd;
            const double pos = (double)(pos0 + (uint32_t)r);
            for (int j = 0; j < halfd; j++) {
                const double ang = pos * (double)inv[j];
                const double c = std::cos(ang), s = std::sin(ang);
                const double x0 = k[sb + j], x1 = k[sb + j + halfd];
                rk[db + j] = x0 * c - x1 * s;
                rk[db + j + halfd] = x1 * c + x0 * s;
            }
            for (int i = 0; i < hd; i++) rv[db + i] = v[sb + i];
        }
    bool ok = h.cmp("dspark_kv_k", gk.data(), rk.data(), rk.size(), 2e-4, 2e-5);
    ok = h.cmp("dspark_kv_v", gv.data(), rv.data(), rv.size(), 0.0, 0.0) && ok;
    double ns = h.bench(p, (uint32_t)(rows * kvh_n), 1, 1, pc, h.iters);
    h.report("dspark_kv", ok, ns, (double)rows * kvh_n * hd * 2 * 4);
    return ok;
}

VK_REGISTER_CASE("dspark_kv", c_dspark_kv);

// P4.3b: k_norm covers the CONCATENATION [ctx K ; block K] per head, not the
// block part alone. The graph normalizes the cached context keys in the ctx
// command buffer (rmsnorm_heads, same per-layer weight, same per-head
// addressing) before RoPE, then the block rows with the same kernel; V is never
// normed. This case reproduces that dispatch over one tensor holding 3 context
// + 7 block rows and checks every key vector against the CPU per-head RMS.
static bool c_dspark_ctx_knorm(H& h) {
    const int nctx = 3, nblk = 7, kvh = 2, hd = 128, stride = 256, woff = 40;
    const int nrows = nctx + nblk;
    std::vector<float> k((size_t)nrows * stride);
    for (auto& v : k) v = h.rndf();
    std::vector<float> w((size_t)hd);
    for (auto& v : w) v = h.rndpos();
    h.set_act(A_X, k.data(), k.size());
    h.wr(h.wf, (size_t)woff * 4, w.data(), w.size() * 4);

    const float epsf = 1e-6f;
    PC pc{};
    pc.u[0] = A_X; pc.u[1] = A_X; pc.u[2] = woff; pc.u[3] = hd;
    pc.u[4] = kvh;
    memcpy(&pc.u[5], &epsf, 4);
    pc.u[6] = stride; pc.u[7] = 0;
    uint32_t d[16] = {0};
    d[4] = (uint32_t)nrows;
    h.wr(h.dyn, 0, d, sizeof(d));
    VkPipeline p = h.pipe("rmsnorm_heads");
    h.dispatch(p, (uint32_t)(nrows * kvh), 1, 1, pc);
    auto got = h.get_act(A_X, k.size());

    std::vector<double> ref(k.size());
    for (int t = 0; t < nrows; t++)
        for (int hh = 0; hh < kvh; hh++) {
            const size_t b = (size_t)t * stride + (size_t)hh * hd;
            double ss = 0;
            for (int i = 0; i < hd; i++) ss += (double)k[b + i] * k[b + i];
            const double rstd = 1.0 / std::sqrt(ss / hd + (double)epsf);
            for (int i = 0; i < hd; i++) ref[b + i] = (double)k[b + i] * rstd * w[i];
        }
    bool ok = h.cmp("dspark_ctx_knorm", got.data(), ref.data(), ref.size(), 1e-5, 1e-6);
    double ns = h.bench(p, (uint32_t)(nrows * kvh), 1, 1, pc, h.iters);
    h.report("dspark_ctx_knorm", ok, ns, (double)k.size() * 4 * 2);
    return ok;
}

VK_REGISTER_CASE("dspark_ctx_knorm", c_dspark_ctx_knorm);

// P4.4: markov head wiring. W2 (vocab x 256) is Q8_0 and dispatched through
// gemv_q8_0_n16 with accumulate=1 into the base logits row; W1[prev] is a host
// gather quantized with the same CPU Q8_0 math. This case reproduces the exact
// production dispatch sequence (7 rows, prev = the previous argmax) and checks
// both the logits rows and the sampled tokens against the CPU matvec.
static bool c_dspark_markov(H& h) {
    const int rows = 64, cols = 256, steps = 7;
    const int ntok = rows; // every sampled id must index a valid W1 row
    std::vector<float> refw;
    h.put_q8(rows, cols, refw); // W2 int8 -> wq, scales -> ws (offset 0)
    std::vector<float> w1((size_t)ntok * cols), base((size_t)steps * rows);
    for (auto& v : w1) v = h.rndf();
    for (auto& v : base) v = h.rndf();
    h.set_act(A_LOGITS, base.data(), base.size());

    VkPipeline p = h.pipe("gemv_q8_0_n16");
    const uint32_t gx = (uint32_t)((rows + 31) / 32); // cols 256 -> 8 rows/warp

    std::vector<std::vector<double>> ref((size_t)steps, std::vector<double>(rows));
    std::vector<int> ref_tok(steps);
    int prev = 0; // anchor token
    bool ok = true;
    for (int k = 0; k < steps; k++) {
        std::vector<float> x(w1.begin() + (size_t)prev * cols,
                            w1.begin() + (size_t)(prev + 1) * cols);
        std::vector<double> xq;
        h.feed_act_q8(x, xq);
        for (int r = 0; r < rows; r++) {
            const float* w = refw.data() + (size_t)r * cols;
            double acc = 0;
            for (int c = 0; c < cols; c++) acc += (double)w[c] * xq[c];
            ref[(size_t)k][(size_t)r] = (double)base[(size_t)k * rows + r] + acc;
        }
        ref_tok[k] = 0;
        for (int r = 1; r < rows; r++)
            if (ref[(size_t)k][(size_t)r] > ref[(size_t)k][(size_t)ref_tok[k]]) ref_tok[k] = r;

        PC pc{};
        pc.u[0] = 0; pc.u[1] = 0; pc.u[2] = 0; pc.u[3] = 0;
        pc.u[4] = (uint32_t)cols;
        pc.u[5] = (uint32_t)(A_LOGITS + k * rows);
        pc.u[6] = (uint32_t)rows;
        pc.u[7] = 1; // accumulate into the base logits row
        h.dispatch(p, gx, 1, 1, pc);
        auto got = h.get_act((uint32_t)(A_LOGITS + k * rows), rows);
        ok = h.cmp("dspark_markov_row", got.data(), ref[(size_t)k].data(), rows, 3e-3, 2e-3) &&
             ok;
        int best = 0;
        for (int r = 1; r < rows; r++)
            if (got[r] > got[best]) best = r;
        if (best != ref_tok[k]) {
            std::fprintf(stderr, "dspark_markov: step %d token %d != ref %d\n", k, best,
                         ref_tok[k]);
            ok = false;
        }
        prev = best;
    }
    PC bench_pc{};
    bench_pc.u[4] = (uint32_t)cols;
    bench_pc.u[5] = (uint32_t)A_LOGITS;
    bench_pc.u[6] = (uint32_t)rows;
    bench_pc.u[7] = 1;
    double ns = h.bench(p, gx, 1, 1, bench_pc, h.iters);
    h.report("dspark_markov", ok, ns, (double)rows * cols + cols * 4.0 + rows * 4.0);
    return ok;
}

VK_REGISTER_CASE("dspark_markov", c_dspark_markov);

// O3.1: batched markov head. One gemv_q8_0_x7 dispatch computes up to 7 bias
// rows against the same Q8_0 W2, so the weight stream is read once. The CPU
// reference is the same Q8_0 dot as dspark_markov, per activation row; the
// accumulate arm starts from the base logits, the store arm proves the n_act
// bound and the row stride.
static bool c_dspark_markov_x7(H& h) {
    const int rows = 64, cols = 256, steps = 7;
    std::vector<float> refw;
    h.put_q8(rows, cols, refw); // W2 int8 -> wq, scales -> ws (offset 0)
    std::vector<float> w1((size_t)steps * cols), base((size_t)steps * rows);
    for (auto& v : w1) v = h.rndf();
    for (auto& v : base) v = h.rndf();

    // Seven contiguous activation rows, quantized with the CPU Q8_0 math.
    std::vector<int8_t> allq((size_t)steps * cols);
    std::vector<uint16_t> alls((size_t)steps * (cols / 32));
    std::vector<std::vector<double>> xq((size_t)steps, std::vector<double>(cols));
    for (int k = 0; k < steps; k++) {
        uint16_t* ds = alls.data() + (size_t)k * (cols / 32);
        int8_t* dq = allq.data() + (size_t)k * cols;
        quantize_row_q8(w1.data() + (size_t)k * cols, cols, dq, ds);
        for (int i = 0; i < cols; i++)
            xq[(size_t)k][(size_t)i] = (double)half_to_float(ds[i / 32]) * dq[i];
    }
    h.wr(h.aq, 0, allq.data(), allq.size());
    h.wr(h.asc, 0, alls.data(), alls.size() * 2);

    VkPipeline p = h.vk.make_pipeline_optional("gemv_q8_0_x7", 48);
    if (p == VK_NULL_HANDLE) {
        std::fprintf(stderr, "dspark_markov_x7: pipeline not embedded\n");
        h.report("dspark_markov_x7", false, 0.0, 0.0);
        return false;
    }
    const uint32_t gx = (uint32_t)((rows + 31) / 32); // 8 weight rows/warp, 4 warps

    PC pc{};
    pc.u[4] = (uint32_t)cols;
    pc.u[5] = A_TMP; // out row 0
    pc.u[6] = (uint32_t)rows;
    pc.u[7] = (uint32_t)rows; // stride between activation rows
    pc.u[8] = (uint32_t)steps;
    pc.u[9] = 1; // accumulate into the base logits

    h.set_act(A_TMP, base.data(), base.size());
    h.dispatch(p, gx, 1, 1, pc);
    auto got = h.get_act(A_TMP, base.size());

    std::vector<double> ref((size_t)steps * rows);
    for (int k = 0; k < steps; k++)
        for (int r = 0; r < rows; r++) {
            double acc = 0;
            const float* w = refw.data() + (size_t)r * cols;
            for (int c = 0; c < cols; c++) acc += (double)w[c] * xq[(size_t)k][(size_t)c];
            ref[(size_t)k * rows + r] = (double)base[(size_t)k * rows + r] + acc;
        }
    bool ok = h.cmp("dspark_markov_x7", got.data(), ref.data(), ref.size(), 3e-3, 2e-3);

    // Store arm with n_act=3: only the first 3 rows may be written, at the
    // configured stride.
    pc.u[5] = A_LOGITS;
    pc.u[8] = 3;
    pc.u[9] = 0;
    std::vector<float> out((size_t)steps * rows, -5.0f);
    h.set_act(A_LOGITS, out.data(), out.size());
    h.dispatch(p, gx, 1, 1, pc);
    auto got3 = h.get_act(A_LOGITS, out.size());
    for (int k = 0; k < 3; k++)
        for (int r = 0; r < rows; r++) {
            double acc = 0;
            const float* w = refw.data() + (size_t)r * cols;
            for (int c = 0; c < cols; c++) acc += (double)w[c] * xq[(size_t)k][(size_t)c];
            ref[(size_t)k * rows + r] = acc;
        }
    ok = h.cmp("dspark_markov_x7_3rows", got3.data(), ref.data(), (size_t)3 * rows, 3e-3, 2e-3) &&
         ok;
    for (int i = 3 * rows; i < steps * rows; i++)
        if (got3[(size_t)i] != -5.0f) {
            std::fprintf(stderr, "dspark_markov_x7: wrote past n_act=3 at %d\n", i);
            ok = false;
            break;
        }

    pc.u[5] = A_TMP;
    pc.u[8] = (uint32_t)steps;
    pc.u[9] = 1;
    double ns = h.bench(p, gx, 1, 1, pc, h.iters);
    const double bytes = (double)rows * cols + (double)steps * cols +
                         (double)steps * rows * 4 * 2;
    h.report("dspark_markov_x7", ok, ns, bytes);
    return ok;
}

VK_REGISTER_CASE("dspark_markov_x7", c_dspark_markov_x7);

// O3.2: true M=7 F16 projection for the draft block. One warp per weight row,
// 64 lanes x 2 f16 per K step, all 7 activation rows accumulated from the same
// weight load. CPU reference is the f32 dot of the f16 weights; the store arm
// checks n_act and the row stride.
static bool c_dspark_f16_x7(H& h) {
    const int rows = 64, cols = 256, steps = 7;
    std::vector<uint16_t> w((size_t)rows * cols);
    std::vector<float> wf((size_t)rows * cols);
    for (int r = 0; r < rows; r++)
        for (int c = 0; c < cols; c++) {
            const float v = h.rndf() * 0.05f;
            wf[(size_t)r * cols + c] = v;
            w[(size_t)r * cols + c] = float_to_half(v);
        }
    std::vector<float> x((size_t)steps * cols);
    std::vector<uint16_t> xh((size_t)steps * cols);
    for (auto& v : x) v = h.rndf();
    for (size_t i = 0; i < x.size(); i++) xh[i] = float_to_half(x[i]);
    h.wr(h.wscr, 0, w.data(), w.size() * 2);
    h.wr(h.af16, 0, xh.data(), xh.size() * 2);

    VkPipeline p = h.vk.make_pipeline_optional("gemv_f16_x7", 32);
    if (p == VK_NULL_HANDLE) {
        std::fprintf(stderr, "dspark_f16_x7: pipeline not embedded\n");
        h.report("dspark_f16_x7", false, 0.0, 0.0);
        return false;
    }
    const uint32_t gx = (uint32_t)((rows + 15) / 16); // one warp per weight row

    PC pc{};
    pc.u[0] = 0; // af16 activation row 0
    pc.u[1] = 0; // w_off f16
    pc.u[2] = A_LOGITS;
    pc.u[3] = (uint32_t)cols;
    pc.u[4] = (uint32_t)rows;
    pc.u[5] = (uint32_t)rows; // out stride
    pc.u[6] = (uint32_t)steps;

    std::vector<float> out((size_t)steps * rows, -7.0f);
    h.set_act(A_LOGITS, out.data(), out.size());
    h.dispatch(p, gx, 1, 1, pc);
    auto got = h.get_act(A_LOGITS, out.size());

    std::vector<double> ref((size_t)steps * rows);
    for (int k = 0; k < steps; k++)
        for (int r = 0; r < rows; r++) {
            double acc = 0;
            const float* wr = wf.data() + (size_t)r * cols;
            for (int c = 0; c < cols; c++)
                acc += (double)wr[c] * (double)half_to_float(xh[(size_t)k * cols + c]);
            ref[(size_t)k * rows + r] = acc;
        }
    bool ok = h.cmp("dspark_f16_x7", got.data(), ref.data(), ref.size(), 3e-3, 2e-3);

    // n_act=3: only the first three output rows may be written.
    pc.u[2] = A_TMP;
    pc.u[6] = 3;
    std::vector<float> out3((size_t)steps * rows, -7.0f);
    h.set_act(A_TMP, out3.data(), out3.size());
    h.dispatch(p, gx, 1, 1, pc);
    auto got3 = h.get_act(A_TMP, out3.size());
    ok = h.cmp("dspark_f16_x7_3rows", got3.data(), ref.data(), (size_t)3 * rows, 3e-3, 2e-3) && ok;
    for (int i = 3 * rows; i < steps * rows; i++)
        if (got3[(size_t)i] != -7.0f) {
            std::fprintf(stderr, "dspark_f16_x7: wrote past n_act=3 at %d\n", i);
            ok = false;
            break;
        }

    pc.u[2] = A_LOGITS;
    pc.u[6] = (uint32_t)steps;
    double ns = h.bench(p, gx, 1, 1, pc, h.iters);
    const double bytes = (double)rows * cols * 2 + (double)steps * cols * 4 +
                         (double)steps * rows * 4;
    h.report("dspark_f16_x7", ok, ns, bytes);
    return ok;
}

VK_REGISTER_CASE("dspark_f16_x7", c_dspark_f16_x7);

} // namespace aul
