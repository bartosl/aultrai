// VK microtests: rms_q8 (DEC-NORMQ-FUSE) - the 256-thread fused residual +
// rmsnorm + quantize kernel at M=1 and M=512, against the separate rmsnorm and
// quantize_q8_0 kernels.
//
// The 4-subgroup reduction order changes the f32 sum, so XB may differ from
// rmsnorm.comp by <= 1 ulp; the check is a relative tolerance. For the SAME XB
// the aq/asc/asum payload must be byte-identical (same 32-lane block layout,
// same arithmetic) - that is the exactness contract the MoE consumers rely on.
#include "vk_harness.h"
#include <cmath>
#include <cstring>
#include <string>

namespace aul {
namespace {

constexpr float kEps = 1e-6f;  // cfg.rms_eps default

size_t diff_bytes(const void* a, const void* b, size_t bytes) {
    const unsigned char* p = (const unsigned char*)a;
    const unsigned char* q = (const unsigned char*)b;
    size_t d = 0;
    for (size_t i = 0; i < bytes; i++)
        if (p[i] != q[i]) d++;
    return d;
}

// rows*n floats are split over four disjoint arena slots so M=512 x n=8192 does
// not overrun the fixed A_X / A_XB enum spacing.
bool run_case(H& h, const char* name, int n, int rows, bool with_res) {
    const size_t cnt = (size_t)n * (size_t)rows;
    const uint32_t o_x = 0;
    const uint32_t o_xb = (uint32_t)cnt;
    const uint32_t o_q = (uint32_t)(2 * cnt);
    const uint32_t o_res = (uint32_t)(3 * cnt);

    std::vector<float> x(cnt), res(cnt), w((size_t)n);
    for (auto& v : x) v = h.rndf();
    for (auto& v : res) v = h.rndf();
    for (auto& v : w) v = h.rndpos();
    h.set_act(o_x, x.data(), cnt);
    if (with_res) h.set_act(o_res, res.data(), cnt);
    h.wr(h.wf, 0, w.data(), (size_t)n * 4);
    uint32_t d[16] = {0};
    d[4] = (uint32_t)rows;
    h.wr(h.dyn, 0, d, sizeof(d));

    // The split pipeline runs residual (f32 add) then rmsnorm; mirror the add on
    // the CPU so the separate rmsnorm sees the same X_res the fused prologue builds.
    std::vector<float> xres(cnt);
    for (size_t i = 0; i < cnt; i++) xres[i] = with_res ? x[i] + res[i] : x[i];
    h.set_act(o_q, xres.data(), cnt);

    // --- separate rmsnorm -> XB_ref ---
    PC rn{};
    rn.u[0] = o_q;
    rn.u[1] = o_xb;
    rn.u[2] = 0;
    rn.u[3] = (uint32_t)n;
    rn.u[4] = (uint32_t)rows;
    memcpy(&rn.u[5], &kEps, 4);
    rn.u[6] = 0;  // stride 0 = n
    h.dispatch(h.pipe("rmsnorm"), (uint32_t)rows, 1, 1, rn);
    std::vector<float> xb_ref = h.get_act(o_xb, cnt);

    // --- fused residual + rmsnorm + quantize ---
    PC pc{};
    pc.u[0] = o_x;
    pc.u[1] = o_xb;
    pc.u[2] = 0;
    pc.u[3] = (uint32_t)n;
    pc.u[4] = (uint32_t)rows;
    memcpy(&pc.u[5], &kEps, 4);
    pc.u[6] = with_res ? o_res : 0u;
    pc.u[7] = with_res ? 1u : 0u;
    h.dispatch(h.pipe("rms_q8"), (uint32_t)rows, 1, 1, pc);
    std::vector<float> xb_f = h.get_act(o_xb, cnt);

    bool ok = h.cmp_f((std::string(name) + ".xb").c_str(), xb_f.data(), xb_ref.data(), cnt,
                      1e-6, 1e-7);

    std::vector<int8_t> aq_f(cnt);
    std::vector<uint16_t> asc_f(cnt / 32);
    std::vector<int32_t> asum_f(cnt / 16);
    h.rd(h.aq, 0, aq_f.data(), cnt);
    h.rd(h.asc, 0, asc_f.data(), asc_f.size() * 2);
    h.rd(h.asum, 0, asum_f.data(), asum_f.size() * 4);

    // --- quantize_q8_0 on the fused XB: same-XB byte exactness ---
    PC q{};
    q.u[0] = o_xb;
    q.u[1] = 0;
    q.u[2] = 0;
    q.u[3] = (uint32_t)cnt;
    q.u[4] = 0;
    h.dispatch(h.pipe("quantize_q8_0"), (uint32_t)(cnt / 64), 1, 1, q);
    std::vector<int8_t> aq_c(cnt);
    std::vector<uint16_t> asc_c(cnt / 32);
    std::vector<int32_t> asum_c(cnt / 16);
    h.rd(h.aq, 0, aq_c.data(), cnt);
    h.rd(h.asc, 0, asc_c.data(), asc_c.size() * 2);
    h.rd(h.asum, 0, asum_c.data(), asum_c.size() * 4);
    ok = h.cmp_exact((std::string(name) + ".aq").c_str(), aq_f.data(), aq_c.data(), cnt) && ok;
    ok = h.cmp_exact((std::string(name) + ".asc").c_str(), asc_f.data(), asc_c.data(),
                     asc_f.size() * 2) && ok;
    ok = h.cmp_exact((std::string(name) + ".asum").c_str(), asum_f.data(), asum_c.data(),
                     asum_f.size() * 4) && ok;

    // --- full split pipeline (quantize the separate rmsnorm XB) ---
    // When XB is bit-identical this is the same contract as above; a 1-ulp XB
    // shift can move a rounding tie by one q step, so it is a hard check only
    // for identical XB and a reported count otherwise.
    h.set_act(o_q, xb_ref.data(), cnt);
    PC q2 = q;
    q2.u[0] = o_q;
    h.dispatch(h.pipe("quantize_q8_0"), (uint32_t)(cnt / 64), 1, 1, q2);
    std::vector<int8_t> aq_s(cnt);
    std::vector<uint16_t> asc_s(cnt / 32);
    std::vector<int32_t> asum_s(cnt / 16);
    h.rd(h.aq, 0, aq_s.data(), cnt);
    h.rd(h.asc, 0, asc_s.data(), asc_s.size() * 2);
    h.rd(h.asum, 0, asum_s.data(), asum_s.size() * 4);
    const bool xb_same = memcmp(xb_f.data(), xb_ref.data(), cnt * 4) == 0;
    const size_t qdiff = diff_bytes(aq_f.data(), aq_s.data(), cnt) +
                         diff_bytes(asc_f.data(), asc_s.data(), asc_f.size() * 2) +
                         diff_bytes(asum_f.data(), asum_s.data(), asum_f.size() * 4);
    if (xb_same)
        ok = (qdiff == 0) && ok;
    if (qdiff || !xb_same)
        printf("{\"m\":\"vk.%s.splitq\",\"xb_ident\":%d,\"qdiff\":%zu}\n", name,
               xb_same ? 1 : 0, qdiff);

    h.report(name, ok, 1.0, (double)cnt * 4 * 3 + (double)cnt);
    return ok;
}

bool c_n2048_m1_res(H& h) { return run_case(h, "rms_q8_split_n2048_m1_res", 2048, 1, true); }
bool c_n2048_m1(H& h) { return run_case(h, "rms_q8_split_n2048_m1", 2048, 1, false); }
bool c_n2048_m512_res(H& h) { return run_case(h, "rms_q8_split_n2048_m512_res", 2048, 512, true); }
bool c_n2048_m512(H& h) { return run_case(h, "rms_q8_split_n2048_m512", 2048, 512, false); }
bool c_n8192_m1_res(H& h) { return run_case(h, "rms_q8_split_n8192_m1_res", 8192, 1, true); }
bool c_n8192_m1(H& h) { return run_case(h, "rms_q8_split_n8192_m1", 8192, 1, false); }
bool c_n8192_m512_res(H& h) { return run_case(h, "rms_q8_split_n8192_m512_res", 8192, 512, true); }
bool c_n8192_m512(H& h) { return run_case(h, "rms_q8_split_n8192_m512", 8192, 512, false); }

}  // namespace

VK_REGISTER_CASE("rms_q8_split_n2048_m1_res", c_n2048_m1_res);
VK_REGISTER_CASE("rms_q8_split_n2048_m1", c_n2048_m1);
VK_REGISTER_CASE("rms_q8_split_n2048_m512_res", c_n2048_m512_res);
VK_REGISTER_CASE("rms_q8_split_n2048_m512", c_n2048_m512);
VK_REGISTER_CASE("rms_q8_split_n8192_m1_res", c_n8192_m1_res);
VK_REGISTER_CASE("rms_q8_split_n8192_m1", c_n8192_m1);
VK_REGISTER_CASE("rms_q8_split_n8192_m512_res", c_n8192_m512_res);
VK_REGISTER_CASE("rms_q8_split_n8192_m512", c_n8192_m512);

}  // namespace aul
