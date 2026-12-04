// VK microtests: ssm_scan (gated delta net, recurrent prefill form). The last
// 144 ms/chunk bucket without a micro arm (was EXEMPT -> T2-only). Fixture =
// production Distill shapes (heads=32 dt_rank, hd=128, nk=16 group, qwen35
// cycling map) over a full 512-token chunk; reference mirrors the kernel's
// exact float order: per-token q/k L2-norm with the xor-16/8/4/2/1 butterfly,
// state row update and o-dot with the same association. inversesqrt/exp on
// the GPU are approximated -> verify tolerance 2e-3 (drift over the 512-step
// recurrence is bounded because |exp(gate)| < 1 damps it).
#include "vk_harness.h"
#include <algorithm>

namespace aul {

// butterfly sum with the kernel's exact step order (lane 0 result == any lane)
static float tree32(const float v[32]) {
    float a[32], b[32];
    for (int i = 0; i < 32; i++) a[i] = v[i];
    const int steps[5] = {16, 8, 4, 2, 1};
    for (int s = 0; s < 5; s++) {
        for (int l = 0; l < 32; l++) b[l] = a[l] + a[l ^ steps[s]];
        for (int l = 0; l < 32; l++) a[l] = b[l];
    }
    return a[0];
}

static bool c_ssm_scan(H& h) {
    const int heads = 32, hd = 128, nk = 16, ntok = 512;
    const int xstride = 2 * nk * hd + heads * hd;   // 8192 (q|k|v row)
    const int ostride = heads * hd;                 // 4096
    std::vector<float> x((size_t)ntok * xstride), ab((size_t)ntok * 2 * heads);
    std::vector<float> st0((size_t)heads * hd * hd);
    for (auto& v : x) v = h.rndf();
    for (int t = 0; t < ntok; t++)
        for (int hh = 0; hh < heads; hh++) {
            ab[(size_t)t * 2 * heads + hh] = -0.05f - h.rndpos() * 0.2f;      // decay gate
            ab[(size_t)t * 2 * heads + heads + hh] = h.rndpos();              // beta
        }
    for (auto& v : st0) v = h.rndf() * 0.2f;
    h.set_act(A_SSMX, x.data(), x.size());
    h.set_act(A_SSMAB, ab.data(), ab.size());
    h.wr(h.sst, 0, st0.data(), st0.size() * 4);
    uint32_t dy[16] = {0, 0, 0, 0, (uint32_t)ntok};
    h.wr(h.dyn, 0, dy, sizeof(dy));
    PC pc{};
    pc.u[0] = A_SSMX; pc.u[1] = A_SSMO; pc.u[2] = A_SSMAB; pc.u[3] = 0;
    pc.u[4] = ntok; pc.u[5] = heads; pc.u[6] = hd; pc.u[7] = nk;  // qwen35: cycle (no bit16)
    VkPipeline p = h.pipe("ssm_scan");
    const uint32_t gx = (uint32_t)heads * ((hd + 3) / 4);
    h.dispatch(p, gx, 1, 1, pc);

    // sample 6 (head, col) pairs across the grid + the state end
    bool ok = true;
    const int NH = 3;
    const int hs[NH] = {0, 13, 31};
    const int cs[NH] = {0, 64, 127};
    std::vector<float> out((size_t)ntok * ostride);
    h.rd(h.act, (size_t)A_SSMO * 4, out.data(), out.size() * 4);
    for (int si = 0; si < NH && ok; si++) {
        const int hh = hs[si], col = cs[si];
        const int hk = hh % nk;                              // qwen35 cycling map
        float s[128];
        for (int k = 0; k < 128; k++) s[k] = st0[((size_t)hh * hd + col) * hd + k];
        for (int t = 0; t < ntok && ok; t++) {
            const float* qrow = &x[(size_t)t * xstride + hk * hd];
            const float* krow = &x[(size_t)t * xstride + nk * hd + hk * hd];
            float p32[32];
            for (int l = 0; l < 32; l++) {
                float qa = qrow[l], qb = qrow[l + 32], qc = qrow[l + 64], qd = qrow[l + 96];
                p32[l] = ((qa * qa + qb * qb) + qc * qc) + qd * qd;
            }
            float sq = tree32(p32);
            for (int l = 0; l < 32; l++) {
                float ka = krow[l], kb = krow[l + 32], kc = krow[l + 64], kd = krow[l + 96];
                p32[l] = ((ka * ka + kb * kb) + kc * kc) + kd * kd;
            }
            float sk = tree32(p32);
            const float iq = 1.0f / sqrtf(sq + 1e-6f) * (1.0f / sqrtf((float)hd));
            const float ik = 1.0f / sqrtf(sk + 1e-6f);
            const float gexp = expf(ab[(size_t)t * 2 * heads + hh]);
            const float bet = ab[(size_t)t * 2 * heads + heads + hh];
            const float vv = x[(size_t)t * xstride + 2 * nk * hd + hh * hd + col];
            // kv = tree( gexp * ((s0*ka + s1*kb) + s2*kc) + s3*kd )
            for (int l = 0; l < 32; l++) {
                float ka = krow[l] * ik, kb = krow[l + 32] * ik;
                float kc = krow[l + 64] * ik, kd = krow[l + 96] * ik;
                float dot = ((s[l] * ka + s[l + 32] * kb) + s[l + 64] * kc) + s[l + 96] * kd;
                p32[l] = gexp * dot;
            }
            const float kv = tree32(p32);
            const float delta = (vv - kv) * bet;
            float snew[128];
            for (int k = 0; k < 128; k++) {
                float kk = krow[k] * ik;
                snew[k] = gexp * s[k] + kk * delta;
            }
            for (int k = 0; k < 128; k++) s[k] = snew[k];
            for (int l = 0; l < 32; l++) {
                float qa = qrow[l] * iq, qb = qrow[l + 32] * iq;
                float qc = qrow[l + 64] * iq, qd = qrow[l + 96] * iq;
                p32[l] = ((s[l] * qa + s[l + 32] * qb) + s[l + 64] * qc) + s[l + 96] * qd;
            }
            const float o = tree32(p32);
            // compare every 32nd token + the last (catch layout AND drift bugs)
            if ((t & 31) == 0 || t == ntok - 1) {
                float got = out[(size_t)t * ostride + hh * hd + col];
                double err = fabs((double)got - (double)o);
                if (err > 2e-3 + 2e-3 * fabs(o)) {
                    printf("{\"m\":\"vk.ssm_scan.MISMATCH\",\"h\":%d,\"col\":%d,\"t\":%d,"
                           "\"got\":%.6g,\"ref\":%.6g}\n", hh, col, t, got, o);
                    ok = false;
                }
            }
        }
        // final state must match too (it feeds the next chunk in production)
        std::vector<float> g128(128);
        h.rd(h.sst, ((size_t)hh * hd + col) * hd * 4, g128.data(), 128 * 4);
        for (int k = 0; k < 128 && ok; k++) {
            double err = fabs((double)g128[k] - (double)s[k]);
            if (err > 2e-3 + 2e-3 * fabs(s[k])) {
                printf("{\"m\":\"vk.ssm_scan.ST_MISMATCH\",\"h\":%d,\"col\":%d,\"k\":%d,"
                       "\"got\":%.6g,\"ref\":%.6g}\n", hh, col, k, g128[k], s[k]);
                ok = false;
            }
        }
    }
    // re-upload fresh state for the timing loop (bench re-runs the scan)
    h.wr(h.sst, 0, st0.data(), st0.size() * 4);
    double ns = h.bench(p, gx, 1, 1, pc, h.iters);
    // bytes: x read once per head-group? real traffic = q/k rows per head (nk
    // shared rows x heads) + v + out + state r/w
    double xbytes = (double)(2 * nk + heads) * hd * 4 * ntok * (heads / nk);
    h.report("ssm_scan", ok, ns, xbytes + (double)ntok * ostride * 4 + st0.size() * 8);
    return ok;
}

// O1 ablation of ssm_scan: names the limiter without RGP. Same production
// fixture as c_ssm_scan, timing only (correctness is covered by ssm_scan).
// mode bits (packed into pc.nk bits 24..27): 1=no q/k staging, 2=no shuffle
// reductions, 4=no exp, 8=no final state store.
static bool c_ssm_abl(H& h) {
    const int heads = 32, hd = 128, nk = 16, ntok = 512;
    const int xstride = 2 * nk * hd + heads * hd;
    const int ostride = heads * hd;
    std::vector<float> x((size_t)ntok * xstride), ab((size_t)ntok * 2 * heads);
    std::vector<float> st0((size_t)heads * hd * hd);
    for (auto& v : x) v = h.rndf();
    for (int t = 0; t < ntok; t++)
        for (int hh = 0; hh < heads; hh++) {
            ab[(size_t)t * 2 * heads + hh] = -0.05f - h.rndpos() * 0.2f;
            ab[(size_t)t * 2 * heads + heads + hh] = h.rndpos();
        }
    for (auto& v : st0) v = h.rndf() * 0.2f;
    h.set_act(A_SSMX, x.data(), x.size());
    h.set_act(A_SSMAB, ab.data(), ab.size());
    uint32_t dy[16] = {0, 0, 0, 0, (uint32_t)ntok};
    h.wr(h.dyn, 0, dy, sizeof(dy));
    VkPipeline p = h.pipe("ssm_scan_abl");
    const uint32_t gx = (uint32_t)heads * ((hd + 3) / 4);
    const double xbytes = (double)(2 * nk + heads) * hd * 4 * ntok * (heads / nk) +
                          (double)ntok * ostride * 4 + st0.size() * 8;
    struct { const char* nm; uint32_t mode; } arms[] = {
        {"ssm_abl_full", 0u},
        {"ssm_abl_nostage", 1u},
        {"ssm_abl_noreduce", 2u},
        {"ssm_abl_noexp", 4u},
        {"ssm_abl_nostate", 8u},
        {"ssm_abl_nostage_noreduce", 3u},
        {"ssm_abl_nostage_noexp_noreduce", 7u},
        {"ssm_abl_all", 15u},
    };
    for (auto& a : arms) {
        h.wr(h.sst, 0, st0.data(), st0.size() * 4);
        PC pc{};
        pc.u[0] = A_SSMX; pc.u[1] = A_SSMO; pc.u[2] = A_SSMAB; pc.u[3] = 0;
        pc.u[4] = ntok; pc.u[5] = heads; pc.u[6] = hd;
        pc.u[7] = nk | (a.mode << 24);
        h.dispatch(p, gx, 1, 1, pc);
        double ns = h.bench(p, gx, 1, 1, pc, h.iters);
        h.report(a.nm, true, ns, xbytes);
    }
    return true;
}

// S1/S3/S4 arms: same fixture, timing + output diff vs the 4-column base.
// All arms use the production pre-scaled flag (qknorm pre-pass folded the
// norms); gateexp arms get exp(gate) applied on the host once, like S2.
static bool c_ssm_arms(H& h) {
    const int heads = 32, hd = 128, nk = 16, ntok = 512;
    const int xstride = 2 * nk * hd + heads * hd;
    const int ostride = heads * hd;
    std::vector<float> x((size_t)ntok * xstride), ab((size_t)ntok * 2 * heads);
    std::vector<float> st0((size_t)heads * hd * hd);
    for (auto& v : x) v = h.rndf();
    for (int t = 0; t < ntok; t++)
        for (int hh = 0; hh < heads; hh++) {
            ab[(size_t)t * 2 * heads + hh] = -0.05f - h.rndpos() * 0.2f;
            ab[(size_t)t * 2 * heads + heads + hh] = h.rndpos();
        }
    std::vector<float> abexp = ab;
    for (int t = 0; t < ntok; t++)
        for (int hh = 0; hh < heads; hh++)
            abexp[(size_t)t * 2 * heads + hh] = expf(abexp[(size_t)t * 2 * heads + hh]);
    for (auto& v : st0) v = h.rndf() * 0.2f;
    h.set_act(A_SSMX, x.data(), x.size());
    uint32_t dy[16] = {0, 0, 0, 0, (uint32_t)ntok};
    h.wr(h.dyn, 0, dy, sizeof(dy));

    struct Arm { const char* nm; const char* spv; uint32_t ncol; bool ge; };
    const Arm arms[] = {
        {"ssm_base", "ssm_scan", 4, false},
        {"ssm_arm4t16", "ssm_scan4t16", 4, false},
        {"ssm_arm16", "ssm_scan16", 16, false},
        {"ssm_arm16t16", "ssm_scan16t16", 16, false},
        {"ssm_base_ge", "ssm_scan", 4, true},
        {"ssm_arm16_ge", "ssm_scan16", 16, true},
        {"ssm_arm16t16_ge", "ssm_scan16t16", 16, true},
    };
    const double xbytes = (double)(2 * nk + heads) * hd * 4 * ntok * (heads / nk) +
                          (double)ntok * ostride * 4 + st0.size() * 8;
    std::vector<float> ref_raw, ref_ge, got((size_t)ntok * ostride);
    bool ok = true;
    for (auto& a : arms) {
        h.set_act(A_SSMAB, (a.ge ? abexp : ab).data(), ab.size());
        h.wr(h.sst, 0, st0.data(), st0.size() * 4);
        PC pc{};
        pc.u[0] = A_SSMX; pc.u[1] = A_SSMO; pc.u[2] = A_SSMAB; pc.u[3] = 0;
        pc.u[4] = ntok; pc.u[5] = heads; pc.u[6] = hd;
        pc.u[7] = (uint32_t)nk | 0x20000u | (a.ge ? 0x40000u : 0u);
        VkPipeline p = h.pipe(a.spv);
        const uint32_t gx = (uint32_t)heads * (((uint32_t)hd + a.ncol - 1) / a.ncol);
        h.dispatch(p, gx, 1, 1, pc);
        h.rd(h.act, (size_t)A_SSMO * 4, got.data(), got.size() * 4);
        std::vector<float>& ref = a.ge ? ref_ge : ref_raw;
        if (ref.empty()) {
            ref = got;
        } else {
            double maxd = 0.0;
            for (size_t i = 0; i < got.size(); i++)
                maxd = std::max(maxd, (double)fabs(got[i] - ref[i]));
            if (maxd > 2e-3) {
                printf("{\"m\":\"vk.%s.MISMATCH\",\"maxd\":%.6g}\n", a.nm, maxd);
                ok = false;
            }
        }
        h.wr(h.sst, 0, st0.data(), st0.size() * 4);
        double ns = h.bench(p, gx, 1, 1, pc, h.iters);
        h.report(a.nm, true, ns, xbytes);
    }
    return ok;
}

const std::vector<Case>& cases_ssm() {
    static std::vector<Case> v = {
        {"ssm_scan", c_ssm_scan},
        {"ssm_abl", c_ssm_abl},
        {"ssm_arms", c_ssm_arms},
    };
    return v;
}

}  // namespace aul
