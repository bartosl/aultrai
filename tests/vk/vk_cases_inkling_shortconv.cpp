// INK-022: Inkling dynamic 4-tap short convolution (shortconv_dyn.comp) vs a
// CPU reference written directly from llama.cpp graph::convolve()/ggml_ssm_conv:
//   hist = [x[t-(k-1) ... x[t-1], x[t]]
//   y[t] = cur[t] + sum_{j=0..k-1} w[ch][j]*hist[j]        (tap 0 = oldest)
//   dyn:  y[t] += sum_{lag=0..k-1} tap[t][head][lag]*hist[k-1-lag] (lag 0 = current)
//   out[t] = y[t] * scale
// State is [k-1][state_stride], time-major / oldest first.
//
// Cases: static taps, dynamic taps, chunk continuity (M=1 vs M=12, 5+7 split,
// bit-identical state) and all-zero inputs. rel < 1e-5 for non-zero values.
#include "vk_harness.h"
#include <algorithm>

namespace aul {

static void fill_rand(H& h, std::vector<float>& v) {
    for (float& x : v) x = h.rndf();
}

static PC sc_pc(uint32_t in, uint32_t out, uint32_t w, uint32_t state, uint32_t dyn,
                uint32_t ntok, uint32_t nch, uint32_t k, uint32_t n_heads,
                uint32_t head_dim, float scale, uint32_t stride) {
    PC pc{};
    pc.u[0] = in;
    pc.u[1] = out;
    pc.u[2] = w;
    pc.u[3] = state;
    pc.u[4] = dyn;
    pc.u[5] = ntok;
    pc.u[6] = nch;
    pc.u[7] = k;
    pc.u[8] = n_heads;
    pc.u[9] = head_dim;
    pc.u[10] = H::float2u(scale);
    pc.u[11] = stride;
    return pc;
}

static void dispatch48(H& h, VkPipeline p, const PC& pc) {
    VkCommandBuffer cb = h.vk.begin(true);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, h.vk.pl, 0, 1, &h.vk.ds, 0,
                            nullptr);
    vkCmdPushConstants(cb, h.vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 48, pc.u);
    vkCmdDispatch(cb, (pc.u[6] + 255u) / 256u, 1, 1);
    h.vk.end(cb);
    h.vk.submit(cb);
    h.vk.wait();
    vkFreeCommandBuffers(h.vk.dev, h.vk.cmdpool, 1, &cb);
}

static double bench48(H& h, VkPipeline p, const PC& pc, int iters) {
    dispatch48(h, p, pc); // warm
    VkCommandBuffer cb = h.vk.begin(true);
    for (int i = 0; i < iters; i++) {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, h.vk.pl, 0, 1, &h.vk.ds, 0,
                                nullptr);
        vkCmdPushConstants(cb, h.vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 48, pc.u);
        vkCmdDispatch(cb, (pc.u[6] + 255u) / 256u, 1, 1);
        h.vk.barrier(cb);
    }
    h.vk.end(cb);
    const double t0 = now_ms();
    h.vk.submit(cb);
    h.vk.wait();
    const double ns = ((now_ms() - t0) * 1e6 - h.overhead_ns) / iters;
    vkFreeCommandBuffers(h.vk.dev, h.vk.cmdpool, 1, &cb);
    return ns;
}

static void run_sc(H& h, const PC& pc) { dispatch48(h, h.pipe("shortconv_dyn"), pc); }

// CPU reference: same per-token float order as the shader.
static void ref_shortconv(const std::vector<float>& in, const std::vector<float>& w,
                          const std::vector<float>* dyn, int ntok, int nch, int k,
                          int n_heads, int head_dim, float scale,
                          std::vector<float>& state, int stride,
                          std::vector<float>& out) {
    out.assign((size_t)ntok * nch, 0.0f);
    for (int ch = 0; ch < nch; ch++) {
        float st[8];
        for (int j = 0; j + 1 < k; j++) st[j] = state[(size_t)j * stride + ch];
        const int head = head_dim ? ch / head_dim : 0;
        for (int t = 0; t < ntok; t++) {
            const float cur = in[(size_t)t * nch + ch];
            float y = cur;
            for (int j = 0; j + 1 < k; j++) y += w[(size_t)ch * k + j] * st[j];
            y += w[(size_t)ch * k + k - 1] * cur;
            if (dyn) {
                for (int lag = 0; lag < k; lag++) {
                    const int idx = k - 1 - lag;
                    const float xv = (idx == k - 1) ? cur : st[idx];
                    y += (*dyn)[(size_t)(t * n_heads + head) * k + lag] * xv;
                }
            }
            out[(size_t)t * nch + ch] = y * scale;
            for (int j = 0; j + 2 < k; j++) st[j] = st[j + 1];
            st[k - 2] = cur;
        }
        for (int j = 0; j + 1 < k; j++) state[(size_t)j * stride + ch] = st[j];
    }
}

static std::vector<float> gather_state(const std::vector<float>& strided, int rows, int nch,
                                       int stride) {
    std::vector<float> out((size_t)rows * nch);
    for (int j = 0; j < rows; j++)
        for (int ch = 0; ch < nch; ch++) out[(size_t)j * nch + ch] = strided[(size_t)j * stride + ch];
    return out;
}

static std::vector<double> as_double(const std::vector<float>& v) {
    std::vector<double> d(v.size());
    for (size_t i = 0; i < v.size(); i++) d[i] = (double)v[i];
    return d;
}

// ---- static taps (k=4, nch=1024) -------------------------------------------
static bool c_shortconv_static(H& h) {
    const int ntok = 7, nch = 1024, k = 4, stride = 6656;
    std::vector<float> in((size_t)ntok * nch), w((size_t)nch * k), state((size_t)(k - 1) * stride);
    fill_rand(h, in);
    fill_rand(h, w);
    fill_rand(h, state);

    h.set_act(A_X, in.data(), in.size());
    h.wr(h.wf, 0, w.data(), w.size() * 4);
    h.set_act(A_TMP, state.data(), state.size());

    std::vector<float> state0 = state;
    const float scale = 1.0f / sqrtf((float)k + 1.0f);
    PC pc = sc_pc(A_X, A_OUT, 0, A_TMP, 0xFFFFFFFFu, ntok, nch, k, 0, 0, scale, stride);
    run_sc(h, pc);

    std::vector<float> got = h.get_act(A_OUT, (size_t)ntok * nch);
    std::vector<float> gotState = gather_state(h.get_act(A_TMP, (size_t)(k - 1) * stride),
                                               k - 1, nch, stride);
    std::vector<float> ref, refState = state0;
    ref_shortconv(in, w, nullptr, ntok, nch, k, 0, 0, scale, refState, stride, ref);

    bool ok = h.cmp("shortconv_dyn_static.out", got.data(), as_double(ref).data(),
                    ref.size(), 1e-5, 1e-6);
    std::vector<float> refStateG = gather_state(refState, k - 1, nch, stride);
    ok = h.cmp("shortconv_dyn_static.state", gotState.data(), as_double(refStateG).data(),
               refStateG.size(), 1e-5, 1e-6) && ok;

    h.set_act(A_TMP, state0.data(), state0.size());
    const double ns = bench48(h, h.pipe("shortconv_dyn"), pc, h.iters);
    const double bytes = (double)ntok * nch * 8.0 + (double)nch * k * 4.0 +
                         (double)(k - 1) * nch * 8.0;
    h.report("shortconv_dyn_static", ok, ns, bytes);
    return ok;
}

// ---- dynamic taps (k=4, nch=1024, 8 heads x 128 channels) ------------------
static bool c_shortconv_dyn(H& h) {
    const int ntok = 7, nch = 1024, k = 4, stride = 6656, n_heads = 8, head_dim = 128;
    const uint32_t dyn_off = A_TMP + 65536;
    std::vector<float> in((size_t)ntok * nch), w((size_t)nch * k), state((size_t)(k - 1) * stride);
    std::vector<float> dyn((size_t)ntok * n_heads * k);
    fill_rand(h, in);
    fill_rand(h, w);
    fill_rand(h, state);
    fill_rand(h, dyn);

    h.set_act(A_X, in.data(), in.size());
    h.wr(h.wf, 0, w.data(), w.size() * 4);
    h.set_act(A_TMP, state.data(), state.size());
    h.set_act(dyn_off, dyn.data(), dyn.size());

    std::vector<float> state0 = state;
    const float scale = 1.0f / sqrtf(2.0f * (float)k + 1.0f);
    PC pc = sc_pc(A_X, A_OUT, 0, A_TMP, dyn_off, ntok, nch, k, n_heads, head_dim, scale, stride);
    run_sc(h, pc);

    std::vector<float> got = h.get_act(A_OUT, (size_t)ntok * nch);
    std::vector<float> gotState = gather_state(h.get_act(A_TMP, (size_t)(k - 1) * stride),
                                               k - 1, nch, stride);
    std::vector<float> ref, refState = state0;
    ref_shortconv(in, w, &dyn, ntok, nch, k, n_heads, head_dim, scale, refState, stride, ref);

    bool ok = h.cmp("shortconv_dyn_dynamic.out", got.data(), as_double(ref).data(),
                    ref.size(), 1e-5, 1e-6);
    std::vector<float> refStateG = gather_state(refState, k - 1, nch, stride);
    ok = h.cmp("shortconv_dyn_dynamic.state", gotState.data(), as_double(refStateG).data(),
               refStateG.size(), 1e-5, 1e-6) && ok;

    h.set_act(A_TMP, state0.data(), state0.size());
    const double ns = bench48(h, h.pipe("shortconv_dyn"), pc, h.iters);
    const double bytes = (double)ntok * nch * 8.0 + (double)nch * k * 4.0 +
                         (double)ntok * n_heads * k * 4.0 + (double)(k - 1) * nch * 8.0;
    h.report("shortconv_dyn_dynamic", ok, ns, bytes);
    return ok;
}

// ---- chunk continuity: one M=12 call == 12 M=1 calls == 5+7 calls ----------
static bool c_shortconv_chunk(H& h) {
    const int ntok = 12, nch = 2304, k = 4, stride = 6656;
    const uint32_t state_off = A_TMP + 2048; // attn/FFN group offset in production
    std::vector<float> in((size_t)ntok * nch), w((size_t)nch * k), state((size_t)(k - 1) * stride);
    fill_rand(h, in);
    fill_rand(h, w);
    fill_rand(h, state);

    h.set_act(A_X, in.data(), in.size());
    h.wr(h.wf, 0, w.data(), w.size() * 4);
    const float scale = 1.0f / sqrtf((float)k + 1.0f);
    const uint32_t gx = (nch + 255) / 256;

    // one chunk
    h.set_act(state_off, state.data(), state.size());
    run_sc(h, sc_pc(A_X, A_OUT, 0, state_off, 0xFFFFFFFFu, ntok, nch, k, 0, 0, scale, stride));
    std::vector<float> outChunk = h.get_act(A_OUT, (size_t)ntok * nch);
    std::vector<float> stateChunk = gather_state(h.get_act(state_off, (size_t)(k - 1) * stride),
                                                 k - 1, nch, stride);

    // 12 single-row calls
    h.set_act(state_off, state.data(), state.size());
    for (int t = 0; t < ntok; t++) {
        PC pc = sc_pc(A_X + (uint32_t)t * nch, A_OUT + (uint32_t)t * nch, 0, state_off,
                      0xFFFFFFFFu, 1, nch, k, 0, 0, scale, stride);
        run_sc(h, pc);
    }
    std::vector<float> outSingle = h.get_act(A_OUT, (size_t)ntok * nch);
    std::vector<float> stateSingle = gather_state(h.get_act(state_off, (size_t)(k - 1) * stride),
                                                  k - 1, nch, stride);

    // 5 + 7 split: state must carry across dispatch calls
    h.set_act(state_off, state.data(), state.size());
    run_sc(h, sc_pc(A_X, A_OUT, 0, state_off, 0xFFFFFFFFu, 5, nch, k, 0, 0, scale, stride));
    run_sc(h, sc_pc(A_X + 5u * nch, A_OUT + 5u * nch, 0, state_off, 0xFFFFFFFFu, 7, nch, k, 0, 0,
                    scale, stride));
    std::vector<float> outSplit = h.get_act(A_OUT, (size_t)ntok * nch);
    std::vector<float> stateSplit = gather_state(h.get_act(state_off, (size_t)(k - 1) * stride),
                                                 k - 1, nch, stride);

    bool ok = h.cmp_exact("shortconv_dyn_chunk.out", outChunk.data(), outSingle.data(),
                          outChunk.size() * 4);
    ok = h.cmp_exact("shortconv_dyn_chunk.state", stateChunk.data(), stateSingle.data(),
                     stateChunk.size() * 4) && ok;
    ok = h.cmp_exact("shortconv_dyn_chunk.split", outSplit.data(), outSingle.data(),
                     outSplit.size() * 4) && ok;
    ok = h.cmp_exact("shortconv_dyn_chunk.split_state", stateSplit.data(), stateSingle.data(),
                     stateSplit.size() * 4) && ok;

    // the final state must be exactly the last k-1 input rows (oldest first)
    std::vector<float> stateWant((size_t)(k - 1) * nch);
    for (int j = 0; j < k - 1; j++)
        for (int ch = 0; ch < nch; ch++)
            stateWant[(size_t)j * nch + ch] = in[(size_t)(ntok - (k - 1) + j) * nch + ch];
    ok = h.cmp_exact("shortconv_dyn_chunk.last_rows", stateChunk.data(), stateWant.data(),
                     stateWant.size() * 4) && ok;

    h.set_act(state_off, state.data(), state.size());
    PC pc = sc_pc(A_X, A_OUT, 0, state_off, 0xFFFFFFFFu, ntok, nch, k, 0, 0, scale, stride);
    const double ns = bench48(h, h.pipe("shortconv_dyn"), pc, h.iters);
    const double bytes = (double)ntok * nch * 8.0 + (double)nch * k * 4.0 +
                         (double)(k - 1) * nch * 8.0;
    h.report("shortconv_dyn_chunk", ok, ns, bytes);
    return ok;
}

// ---- all-zero inputs (static and dynamic) ----------------------------------
static bool c_shortconv_zeros(H& h) {
    const int ntok = 5, nch = 1024, k = 4, stride = 6656, n_heads = 8, head_dim = 128;
    const uint32_t dyn_off = A_TMP + 65536;
    std::vector<float> zeros_in((size_t)ntok * nch, 0.0f);
    std::vector<float> zeros_w((size_t)nch * k, 0.0f);
    std::vector<float> zeros_state((size_t)(k - 1) * stride, 0.0f);
    std::vector<float> zeros_dyn((size_t)ntok * n_heads * k, 0.0f);

    h.set_act(A_X, zeros_in.data(), zeros_in.size());
    h.wr(h.wf, 0, zeros_w.data(), zeros_w.size() * 4);
    h.set_act(A_TMP, zeros_state.data(), zeros_state.size());
    h.set_act(dyn_off, zeros_dyn.data(), zeros_dyn.size());

    bool ok = true;
    for (int dynamic = 0; dynamic <= 1; dynamic++) {
        const uint32_t dyn = dynamic ? dyn_off : 0xFFFFFFFFu;
        const float scale = dynamic ? 1.0f / sqrtf(2.0f * (float)k + 1.0f)
                                    : 1.0f / sqrtf((float)k + 1.0f);
        PC pc = sc_pc(A_X, A_OUT, 0, A_TMP, dyn, ntok, nch, k, n_heads, head_dim, scale, stride);
        run_sc(h, pc);
        std::vector<float> out = h.get_act(A_OUT, (size_t)ntok * nch);
        std::vector<float> st = gather_state(h.get_act(A_TMP, (size_t)(k - 1) * stride),
                                             k - 1, nch, stride);
        for (float v : out) ok = ok && (v == 0.0f);
        for (float v : st) ok = ok && (v == 0.0f);
    }
    h.set_act(A_TMP, zeros_state.data(), zeros_state.size());
    PC pc = sc_pc(A_X, A_OUT, 0, A_TMP, 0xFFFFFFFFu, ntok, nch, k, 0, 0,
                  1.0f / sqrtf((float)k + 1.0f), stride);
    const double ns = bench48(h, h.pipe("shortconv_dyn"), pc, h.iters);
    h.report("shortconv_dyn_zeros", ok, ns,
             (double)ntok * nch * 8.0 + (double)nch * k * 4.0 + (double)(k - 1) * nch * 8.0);
    return ok;
}

VK_REGISTER_CASE("shortconv_dyn_static", c_shortconv_static);
VK_REGISTER_CASE("shortconv_dyn_dynamic", c_shortconv_dyn);
VK_REGISTER_CASE("shortconv_dyn_chunk", c_shortconv_chunk);
VK_REGISTER_CASE("shortconv_dyn_zeros", c_shortconv_zeros);

} // namespace aul
