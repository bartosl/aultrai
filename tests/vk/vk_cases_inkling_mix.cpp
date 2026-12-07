// INK-024: Inkling depth-wise mix (mix.comp / mix_batch.comp) vs a CPU reference
// written directly from the reference graph::mix():
//   scores[s][q][row] = dot(state[s][row], query[q]) / sqrt(E)
//   out[q][row] = sum_s softmax(scores)[s] * state[s][row]
// S=1..6 total sources: block states 0..S-2 plus cur as source S-1; all states
// and cur are pre-normalized by the caller. No residual is added.
#include "vk_harness.h"
#include <algorithm>
#include <cmath>

namespace aul {

static const int kE = 2304; // production embedding width (kernel is generic)
static const uint32_t kQueryOff = 600000;            // wf float offset (mix)
static const uint32_t kQueryOffAct = A_TMP + 65536;  // act offset (mix_batch)

// pre-normalize every source row with RMSNorm(ones, eps 1e-6) - the reference mix
// normalizes each block and cur before mixing.
static void rmsnorm_rows(std::vector<float>& v, int rows, int E) {
    for (int r = 0; r < rows; r++) {
        double ss = 0.0;
        for (int e = 0; e < E; e++) {
            const double x = v[(size_t)r * E + e];
            ss += x * x;
        }
        const float rstd = (float)(1.0 / std::sqrt(ss / (double)E + 1e-6));
        for (int e = 0; e < E; e++) v[(size_t)r * E + e] *= rstd;
    }
}

struct MixData {
    int S = 0, Q = 0, M = 0;
    std::vector<float> src;   // [S][M][E], pre-normalized
    std::vector<float> query; // [Q][E]
    std::vector<double> ref;  // [Q][M][E]
};

static void compute_ref(MixData& d) {
    d.ref.assign((size_t)d.Q * d.M * kE, 0.0);
    const double scale = 1.0 / std::sqrt((double)kE);
    for (int q = 0; q < d.Q; q++) {
        for (int row = 0; row < d.M; row++) {
            double sc[6], mx = -1e300, sum = 0.0;
            for (int s = 0; s < d.S; s++) {
                double a = 0.0;
                const size_t sb = ((size_t)s * d.M + row) * kE;
                const size_t qb = (size_t)q * kE;
                for (int e = 0; e < kE; e++) a += (double)d.src[sb + e] * d.query[qb + e];
                sc[s] = a * scale;
                mx = std::max(mx, sc[s]);
            }
            for (int s = 0; s < d.S; s++) {
                sc[s] = std::exp(sc[s] - mx);
                sum += sc[s];
            }
            const size_t ob = ((size_t)q * d.M + row) * kE;
            for (int e = 0; e < kE; e++) {
                double y = 0.0;
                for (int s = 0; s < d.S; s++)
                    y += (sc[s] / sum) * d.src[((size_t)s * d.M + row) * kE + e];
                d.ref[ob + e] = y;
            }
        }
    }
}

static void make_mix_data(H& h, MixData& d, int S, int Q, int M, bool uniform_query) {
    d.S = S;
    d.Q = Q;
    d.M = M;
    d.src.assign((size_t)S * M * kE, 0.0f);
    d.query.assign((size_t)Q * kE, 0.0f);
    for (float& x : d.src) x = h.rndf();
    for (float& x : d.query) x = uniform_query ? 0.05f : h.rndf();
    rmsnorm_rows(d.src, S * M, kE);
    compute_ref(d);
}

static PC mix_pc(uint32_t states, uint32_t cur, uint32_t query, uint32_t out, uint32_t S,
                 uint32_t Q, uint32_t M, uint32_t E, float scale) {
    PC pc{};
    pc.u[0] = states;
    pc.u[1] = cur;
    pc.u[2] = query;
    pc.u[3] = out;
    pc.u[4] = S;
    pc.u[5] = Q;
    pc.u[6] = M;
    pc.u[7] = E;
    pc.u[8] = H::float2u(scale);
    return pc;
}

static void dispatch48(H& h, VkPipeline p, const PC& pc, uint32_t gx) {
    VkCommandBuffer cb = h.vk.begin(true);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, h.vk.pl, 0, 1, &h.vk.ds, 0,
                            nullptr);
    vkCmdPushConstants(cb, h.vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 48, pc.u);
    vkCmdDispatch(cb, gx, 1, 1);
    h.vk.end(cb);
    h.vk.submit(cb);
    h.vk.wait();
    vkFreeCommandBuffers(h.vk.dev, h.vk.cmdpool, 1, &cb);
}

static double bench48(H& h, VkPipeline p, const PC& pc, uint32_t gx, int iters) {
    dispatch48(h, p, pc, gx); // warm
    VkCommandBuffer cb = h.vk.begin(true);
    for (int i = 0; i < iters; i++) {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, h.vk.pl, 0, 1, &h.vk.ds, 0,
                                nullptr);
        vkCmdPushConstants(cb, h.vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 48, pc.u);
        vkCmdDispatch(cb, gx, 1, 1);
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

static void load_mix(H& h, const MixData& d) {
    const int states = (d.S - 1) * d.M * kE;
    if (states > 0) h.set_act(A_X, d.src.data(), (size_t)states);
    h.set_act(A_TMP, d.src.data() + (size_t)(d.S - 1) * d.M * kE, (size_t)d.M * kE);
    // mix.comp reads the query from WF; mix_batch still reads it from ACT.
    h.wr(h.wf, (size_t)kQueryOff * 4, d.query.data(), (size_t)d.Q * kE * 4);
    h.set_act(kQueryOffAct, d.query.data(), (size_t)d.Q * kE);
}

static PC make_pc(const MixData& d) {
    return mix_pc(A_X, A_TMP, kQueryOff, A_OUT, (uint32_t)d.S, (uint32_t)d.Q, (uint32_t)d.M,
                  (uint32_t)kE, 1.0f / std::sqrt((float)kE));
}

static std::vector<float> run_mix(H& h, const MixData& d, bool batch) {
    load_mix(h, d);
    PC pc = make_pc(d);
    if (batch) {
        pc.u[2] = kQueryOffAct;
        const uint32_t nrb = (uint32_t)((d.M + 3) / 4);
        dispatch48(h, h.pipe("mix_batch"), pc, (uint32_t)d.Q * nrb);
    } else {
        dispatch48(h, h.pipe("mix"), pc, (uint32_t)d.Q * (uint32_t)d.M);
    }
    return h.get_act(A_OUT, (size_t)d.Q * d.M * kE);
}

static std::vector<double> as_double(const std::vector<float>& v) {
    std::vector<double> d(v.size());
    for (size_t i = 0; i < v.size(); i++) d[i] = (double)v[i];
    return d;
}

// ---- S/Q matrix, M=1 -------------------------------------------------------
static bool c_mix_sq(H& h) {
    bool ok = true;
    const int Ss[4] = {1, 2, 4, 6};
    const int Qs[3] = {1, 3, 4};
    for (int si = 0; si < 4 && ok; si++) {
        for (int qi = 0; qi < 3 && ok; qi++) {
            MixData d;
            make_mix_data(h, d, Ss[si], Qs[qi], 1, false);
            std::vector<float> got = run_mix(h, d, false);
            char who[64];
            snprintf(who, sizeof(who), "mix_sq_S%dQ%d", Ss[si], Qs[qi]);
            ok = h.cmp(who, got.data(), d.ref.data(), got.size(), 1e-5, 1e-6) && ok;
        }
    }
    if (ok) {
        MixData d;
        make_mix_data(h, d, 4, 3, 1, true); // uniform queries
        std::vector<float> got = run_mix(h, d, false);
        ok = h.cmp("mix_sq_uniform", got.data(), d.ref.data(), got.size(), 1e-5, 1e-6) && ok;
    }

    MixData d;
    make_mix_data(h, d, 6, 3, 1, false);
    const PC pc = make_pc(d);
    load_mix(h, d);
    const uint32_t gx = (uint32_t)d.Q * (uint32_t)d.M;
    const double ns = bench48(h, h.pipe("mix"), pc, gx, h.iters);
    h.report("inkling_mix_sq", ok, ns, (double)d.Q * d.M * kE * 4.0);
    return ok;
}

// ---- batched vs per-row, M=12 ---------------------------------------------
static bool c_mix_batch(H& h) {
    MixData d;
    make_mix_data(h, d, 6, 3, 12, false);
    std::vector<float> rowOut = run_mix(h, d, false);
    std::vector<float> batchOut = run_mix(h, d, true);

    bool ok = h.cmp("mix_batch.ref", batchOut.data(), d.ref.data(), batchOut.size(), 1e-5, 1e-6);
    ok = h.cmp("mix_batch.vs_row", batchOut.data(), as_double(rowOut).data(), batchOut.size(),
               1e-5, 1e-6) && ok;

    const PC pc = make_pc(d);
    load_mix(h, d);
    const uint32_t gx = (uint32_t)d.Q * (uint32_t)((d.M + 3) / 4);
    const double ns = bench48(h, h.pipe("mix_batch"), pc, gx, h.iters);
    h.report("inkling_mix_batch", ok, ns, (double)d.Q * d.M * kE * 4.0);
    return ok;
}

// ---- state-set order does not matter --------------------------------------
static bool c_mix_order(H& h) {
    MixData a;
    make_mix_data(h, a, 6, 3, 4, false);

    MixData b = a;
    for (int s = 0; s < b.S / 2; s++) {
        for (int r = 0; r < b.M; r++) {
            for (int e = 0; e < kE; e++) {
                std::swap(b.src[((size_t)s * b.M + r) * kE + e],
                          b.src[((size_t)(b.S - 1 - s) * b.M + r) * kE + e]);
            }
        }
    }
    // The set is unchanged (cur may now be a block state); only the order differs.
    compute_ref(b);

    std::vector<float> outA = run_mix(h, a, false);
    std::vector<float> outB = run_mix(h, b, false);
    bool ok = h.cmp("mix_order.permuted_ref", outB.data(), b.ref.data(), outB.size(), 1e-5,
                    1e-6);
    ok = h.cmp("mix_order.vs_original", outB.data(), as_double(outA).data(), outB.size(), 1e-5,
               1e-6) && ok;

    const PC pc = make_pc(b);
    load_mix(h, b);
    const uint32_t gx = (uint32_t)b.Q * (uint32_t)b.M;
    const double ns = bench48(h, h.pipe("mix"), pc, gx, h.iters);
    h.report("inkling_mix_order", ok, ns, (double)b.Q * b.M * kE * 4.0);
    return ok;
}

VK_REGISTER_CASE("inkling_mix_sq", c_mix_sq);
VK_REGISTER_CASE("inkling_mix_batch", c_mix_batch);
VK_REGISTER_CASE("inkling_mix_order", c_mix_order);

} // namespace aul
