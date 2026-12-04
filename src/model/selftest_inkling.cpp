// INK-052: Inkling kernel-level `--selftest` rows. These run on the loaded
// (repacked) weights and the real pipeline registry but do NOT need the Inkling
// graph (INK-030): each row feeds synthetic activations / the real weight tables
// and compares against an independent CPU reference. Graph-level rows (embed ->
// layer pipeline, logits after the head, per-tensor GEMV per quant type) are
// deferred to the INK-030 graph integration; this file is the kernel-level half.
#include "model.h"
#include "model/internal.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <set>
#include <vector>

namespace aul {
namespace {

static bool ok_rel(const std::vector<float>& got, const std::vector<double>& ref, double tol,
                   double* worst = nullptr) {
    if (got.size() != ref.size()) {
        logi("[test] ok_rel size mismatch: got %zu ref %zu", got.size(), ref.size());
        return false;
    }
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < got.size(); i++) {
        const double d = (double)got[i] - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    const double rel = std::sqrt(num / std::max(1e-30, den));
    if (worst) *worst = rel;
    return rel < tol;
}

static uint32_t bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static bool ok_rel(const std::vector<float>& got, const std::vector<float>& ref, double tol,
                   double* worst = nullptr) {
    std::vector<double> d(ref.begin(), ref.end());
    return ok_rel(got, d, tol, worst);
}

static void norm_rows(std::vector<float>& v, int rows, int E) {
    for (int r = 0; r < rows; r++) {
        double ss = 0.0;
        for (int e = 0; e < E; e++) ss += (double)v[(size_t)r * E + e] * v[(size_t)r * E + e];
        const float rstd = (float)(1.0 / std::sqrt(ss / (double)E + 1e-6));
        for (int e = 0; e < E; e++) v[(size_t)r * E + e] *= rstd;
    }
}

} // namespace

void Engine::selftest_inkling() {
    if (!caps_.inkling) return;
    int failures = 0;
    auto row = [&](const char* name, bool ok, double worst) {
        logi("[test] ink.%-22s | max %.3e %s", name, worst, ok ? "OK" : "MISMATCH");
        if (!ok) failures++;
    };
    // NOTE: argument evaluation order is unspecified, so never read `worst` in the
    // same call that fills it; compute the verdict first.
    auto row_rel = [&](const char* name, const auto& got, const auto& ref, double tol) {
        double worst = 0;
        const bool ok = ok_rel(got, ref, tol, &worst);
        row(name, ok, worst);
    };
    auto dispatch = [&](VkPipeline p, uint32_t gx, const PC& pc) {
        VkCommandBuffer cb = vk.begin(true);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0,
                                nullptr);
        vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 48, pc.u);
        vkCmdDispatch(cb, gx, 1, 1);
        vk.end(cb);
        vk.submit(cb);
        vk.wait();
        vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cb);
        vk.invalidate(act_);
        vk.invalidate(dyn_);
    };
    const int E = cfg.n_embd;
    float* a = (float*)act_.ptr;
    const float* wf = (const float*)wf_.ptr;
    const int slots = cfg.ink.n_cache_slots;

    // ---- embed / head (real tables; the generic rows bail on raw/unsigned fmts)
    {
        const GGUFTensor* t = gguf.find("token_embd.weight");
        if (t) {
            const size_t be = ggml_type_block_elems(t->type);
            const size_t bb = ggml_type_block_bytes(t->type);
            if (be && bb && E % (int)be == 0) {
                const size_t rbytes = (size_t)(E / be) * bb;
                const int nrows = (int)t->ne[1];
                const int probes[] = {0, 17, nrows / 2, nrows - 1};
                std::vector<float> ref((size_t)E), got((size_t)E);
                double worst = 0;
                for (int tok : probes) {
                    const uint8_t* s = gguf.tensor_data(*t) + (size_t)tok * rbytes;
                    if (!dll_dequant((int)t->type, s, E, ref.data()))
                        dequant_blocks(t->type, s, E, ref.data());
                    embed_row(tok, 0);
                    memcpy(got.data(), a + act_off_.X, got.size() * 4);
                    double num = 0, den = 0;
                    for (int i = 0; i < E; i++) {
                        const double d = (double)got[i] - (double)ref[i];
                        num += d * d;
                        den += (double)ref[i] * (double)ref[i];
                    }
                    worst = std::max(worst, std::sqrt(num / std::max(1e-30, den)));
                }
                row("token_embd", worst < 1e-5, worst);
            }
        }
    }
    {
        const GGUFTensor* t = gguf.find("output.weight");
        if (t && head_q_ && p_quant_ != VK_NULL_HANDLE) {
            // lm_head GEMV: native formats (head_fmt_ != 0) or Q8_0 (head_fmt_ == 0).
            const int cols = E, nrows = (int)t->ne[1];
            const size_t rbytes = (size_t)(cols / ggml_type_block_elems(t->type)) *
                                  ggml_type_block_bytes(t->type);
            const uint32_t scratch = act_off_.LOGITS + (uint32_t)cfg.n_vocab + 256;
            {
                float* xb = a + act_off_.XB;
                for (int i = 0; i < cols; i++)
                    xb[i] = sinf((float)i * 0.013f) * 1.7f + 0.02f * (float)(i % 37);
                vk.flush(act_);
                VkCommandBuffer qb = vk.begin(true);
                PC q{};
                q.u[0] = act_off_.XB;
                q.u[3] = (uint32_t)cols;
                q.u[4] = 0;
                vkCmdBindPipeline(qb, VK_PIPELINE_BIND_POINT_COMPUTE, p_quant_);
                vkCmdBindDescriptorSets(qb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0,
                                        nullptr);
                vkCmdPushConstants(qb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, q.u);
                vkCmdDispatch(qb, (uint32_t)cols / 64, 1, 1);
                vk.end(qb);
                vk.submit(qb);
                vk.wait();
                vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &qb);
                vk.invalidate(aq_);
                vk.invalidate(asc_);
            }
            const int8_t* qa = (const int8_t*)aq_.ptr;
            const uint16_t* da = (const uint16_t*)asc_.ptr;
            std::vector<float> w((size_t)cols);
            double worst = 0;
            bool ok = true;
            const int probes[] = {0, 12345, nrows / 2, nrows - 1};
            for (int r : probes) {
                const uint8_t* srow = gguf.tensor_data(*t) + (size_t)r * rbytes;
                if (!dll_dequant((int)t->type, srow, cols, w.data()))
                    dequant_blocks(t->type, srow, cols, w.data());
                double ref = 0;
                for (int b = 0; b < cols / 32; b++) {
                    double acc = 0;
                    for (int i = 0; i < 32; i++)
                        acc += (double)w[(size_t)(b * 32 + i)] * (double)qa[(size_t)b * 32 + i];
                    ref += acc * half_to_float(da[b]);
                }
                VkCommandBuffer cb = vk.begin(true);
                PC pc{};
                if (head_fmt_) {
                    // native: {w, out, cols, rows, accumulate, block-scales}
                    pc.u[0] = (uint32_t)(head_q_ / 16 +
                                         (uint64_t)r * (uint64_t)(cols / 256) *
                                             fmt_row_uvec(head_fmt_));
                    pc.u[1] = scratch;
                    pc.u[2] = (uint32_t)cols;
                    pc.u[3] = 1;
                    pc.u[4] = 0;
                    pc.u[5] = (uint32_t)((head_s_ + (uint64_t)r * (cols / 256) * 2u) / 2u);
                } else {
                    // Q8_0: {w, scales, aq, asc, cols, out, rows, accumulate}
                    pc.u[0] = (uint32_t)(head_q_ / 16);
                    pc.u[1] = (uint32_t)(head_s_ / 2);
                    pc.u[4] = (uint32_t)cols;
                    pc.u[5] = scratch;
                    pc.u[6] = 1;
                }
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, gemv_pipe(head_fmt_));
                vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0,
                                        nullptr);
                vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, pc.u);
                vkCmdDispatch(cb, 1, 1, 1);
                vk.end(cb);
                vk.submit(cb);
                vk.wait();
                vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cb);
                vk.invalidate(act_);
                const double gpu = (double)((const float*)act_.ptr)[scratch];
                const double rel = std::fabs(gpu - ref) / std::max(1e-6, std::fabs(ref));
                worst = std::max(worst, rel);
                if (rel >= 2e-3) ok = false;
            }
            row("head", ok, worst);
        }
    }

    // ---- token_embd_norm ---------------------------------------------------
    if (p_rms_ != VK_NULL_HANDLE && cfg.ink.emb_norm_off != UINT32_MAX) {
        std::vector<float> x((size_t)E);
        for (int i = 0; i < E; i++) x[(size_t)i] = sinf((float)i * 0.011f) * 1.7f + 0.2f;
        memcpy(a + act_off_.X, x.data(), x.size() * 4);
        vk.flush(act_);
        PC pc{};
        pc.u[0] = act_off_.X;
        pc.u[1] = act_off_.XB;
        pc.u[2] = cfg.ink.emb_norm_off;
        pc.u[3] = (uint32_t)E;
        pc.u[4] = 1;
        pc.u[5] = bits(1e-6f);
        dispatch(p_rms_, 1, pc);
        std::vector<float> got((size_t)E);
        memcpy(got.data(), a + act_off_.XB, got.size() * 4);
        std::vector<double> ref((size_t)E);
        double ss = 0.0;
        for (int i = 0; i < E; i++) ss += (double)x[(size_t)i] * x[(size_t)i];
        const double rstd = 1.0 / std::sqrt(ss / (double)E + 1e-6);
        for (int i = 0; i < E; i++)
            ref[(size_t)i] = (double)x[(size_t)i] * rstd * (double)wf[cfg.ink.emb_norm_off + i];
        row_rel("token_embd_norm", got, ref, 1e-5);
    }

    // ---- softcap -----------------------------------------------------------
    if (p_softcap_ != VK_NULL_HANDLE) {
        const int n = 4096;
        const float edge[] = {0.0f, 1.0f, -1.0f, 30.0f, -30.0f, 1e3f, -1e6f, 1e30f};
        std::vector<float> x((size_t)n);
        for (int i = 0; i < n; i++) x[(size_t)i] = edge[i % 8] + (float)(i % 17) * 0.01f;
        memcpy(a + act_off_.LOGITS, x.data(), x.size() * 4);
        vk.flush(act_);
        PC pc{};
        pc.u[0] = act_off_.LOGITS;
        pc.u[1] = (uint32_t)n;
        pc.u[2] = bits(cfg.ink.final_logit_softcap);
        dispatch(p_softcap_, (uint32_t)((n + 255) / 256), pc);
        std::vector<float> got((size_t)n);
        memcpy(got.data(), a + act_off_.LOGITS, got.size() * 4);
        std::vector<double> ref((size_t)n);
        for (int i = 0; i < n; i++) {
            const double z = (double)x[(size_t)i] / cfg.ink.final_logit_softcap;
            const double e = std::exp(-2.0 * std::fabs(z));
            const double t = (1.0 - e) / (1.0 + e);
            ref[(size_t)i] = cfg.ink.final_logit_softcap * (z < 0.0 ? -t : t);
        }
        row_rel("softcap", got, ref, 1e-6);
    }

    // ---- SITU --------------------------------------------------------------
    if (p_situ_ != VK_NULL_HANDLE) {
        const int n = 2304;
        std::vector<float> g((size_t)n), u((size_t)n);
        for (int i = 0; i < n; i++) {
            g[(size_t)i] = sinf((float)i * 0.07f) * 9.0f;
            u[(size_t)i] = cosf((float)i * 0.05f) * 30.0f;
        }
        memcpy(a + act_off_.GU, g.data(), g.size() * 4);
        memcpy(a + act_off_.UP, u.data(), u.size() * 4);
        vk.flush(act_);
        PC pc{};
        pc.u[0] = act_off_.GU;
        pc.u[1] = act_off_.UP;
        pc.u[2] = (uint32_t)n;
        pc.u[3] = bits(cfg.ink.situ_beta);
        pc.u[4] = bits(cfg.ink.situ_linear_beta);
        dispatch(p_situ_, (uint32_t)((n + 255) / 256), pc);
        std::vector<float> got((size_t)n);
        memcpy(got.data(), a + act_off_.GU, got.size() * 4);
        std::vector<double> ref((size_t)n);
        for (int i = 0; i < n; i++) {
            const double b = cfg.ink.situ_beta, lb = cfg.ink.situ_linear_beta;
            const double gate = b * std::tanh((double)g[(size_t)i] / b) *
                                (1.0 / (1.0 + std::exp(-(double)g[(size_t)i])));
            ref[(size_t)i] = gate * (lb * std::tanh((double)u[(size_t)i] / lb));
        }
        row_rel("situ", got, ref, 1e-5);
    }

    // ---- clip_l2 (real Q scale table) --------------------------------------
    if (p_clip_l2_ != VK_NULL_HANDLE && !layers_.empty()) {
        const Layer& L = layers_[0];
        if (L.attn_q_clip) {
            const int n = cfg.head_dim, heads = cfg.n_heads, rows = heads;
            std::vector<float> x((size_t)rows * n);
            for (auto& v : x) v = sinf((float)(&v - x.data()) * 0.013f) * 3.0f;
            memcpy(a + act_off_.QKV, x.data(), x.size() * 4);
            vk.flush(act_);
            PC pc{};
            pc.u[0] = act_off_.QKV;
            pc.u[1] = act_off_.QKV;
            pc.u[2] = L.attn_q_clip;
            pc.u[3] = (uint32_t)rows;
            pc.u[4] = (uint32_t)n;
            pc.u[5] = (uint32_t)n;
            pc.u[6] = bits(cfg.ink.qk_clip);
            pc.u[7] = (uint32_t)heads;
            dispatch(p_clip_l2_, (uint32_t)rows, pc);
            std::vector<float> got((size_t)rows * n);
            memcpy(got.data(), a + act_off_.QKV, got.size() * 4);
            std::vector<double> ref((size_t)rows * n);
            for (int r = 0; r < rows; r++) {
                double ss = 0.0;
                for (int i = 0; i < n; i++) {
                    const double y = (double)x[(size_t)r * n + i] *
                                     (double)wf[L.attn_q_clip + (size_t)r * n + i];
                    ss += y * y;
                }
                const double norm = std::sqrt(ss);
                const double k = std::min(1.0, (double)cfg.ink.qk_clip /
                                                   std::max(norm, (double)cfg.ink.qk_clip));
                for (int i = 0; i < n; i++)
                    ref[(size_t)r * n + i] = (double)x[(size_t)r * n + i] *
                                             (double)wf[L.attn_q_clip + (size_t)r * n + i] * k;
            }
            row_rel("clip_q", got, ref, 1e-5);
        }
    }

    // ---- logscale ----------------------------------------------------------
    if (p_logscale_ != VK_NULL_HANDLE) {
        bool ok = true;
        double worst = 0;
        const int pos[] = {0, 8191, 8192, 16384, 65536};
        for (int p : pos) {
            uint32_t d[16] = {};
            d[0] = (uint32_t)p;
            d[4] = 1;
            memcpy(dyn_.ptr, d, sizeof(d));
            vk.flush(dyn_);
            PC pc{};
            pc.u[0] = act_off_.TAU;
            pc.u[1] = bits(cfg.ink.log_scale_alpha);
            pc.u[2] = (uint32_t)cfg.ink.log_scale_floor;
            pc.u[3] = 1;
            dispatch(p_logscale_, 1, pc);
            const float got = a[act_off_.TAU];
            const double x = std::max(1.0, (double)(p + 1) / cfg.ink.log_scale_floor);
            const double ref = 1.0 + (double)cfg.ink.log_scale_alpha * std::log(x);
            worst = std::max(worst, std::fabs((double)got - ref) /
                                        std::max(1.0, std::fabs(ref)));
            if (std::fabs((double)got - ref) > 1e-5 + 1e-5 * std::fabs(ref)) ok = false;
        }
        row("logscale", ok, worst);
    }

    // ---- mix (real attn_res_query) -----------------------------------------
    if (p_mix_ != VK_NULL_HANDLE && !layers_.empty()) {
        const Layer& L = layers_[5 < (int)layers_.size() ? 5 : 0];
        if (L.attn_res_q) {
            const int S = 4, M = 1, Q = std::max(1, L.n_queries);
            std::vector<float> src((size_t)S * M * E);
            for (auto& v : src) v = sinf((float)(&v - src.data()) * 0.017f) * 1.1f;
            norm_rows(src, S, E);
            memcpy(a + act_off_.BNK, src.data(), (size_t)(S - 1) * M * E * 4);
            memcpy(a + act_off_.MIX_CUR, src.data() + (size_t)(S - 1) * M * E,
                   (size_t)M * E * 4);
            // mix.comp reads the learned query from the ACT buffer, not wf; stage it.
            const uint32_t qoff = act_off_.MSG; // spare 4*M*E scratch (> Q*E)
            memcpy(a + qoff, wf + L.attn_res_q, (size_t)Q * E * 4);
            vk.flush(act_);
            PC pc{};
            pc.u[0] = act_off_.BNK;
            pc.u[1] = act_off_.MIX_CUR;
            pc.u[2] = qoff;
            pc.u[3] = act_off_.MIX;
            pc.u[4] = (uint32_t)S;
            pc.u[5] = (uint32_t)Q;
            pc.u[6] = (uint32_t)M;
            pc.u[7] = (uint32_t)E;
            pc.u[8] = bits(1.0f / std::sqrt((float)E));
            dispatch(p_mix_, (uint32_t)Q * M, pc);
            std::vector<float> got((size_t)Q * M * E);
            memcpy(got.data(), a + act_off_.MIX, got.size() * 4);
            std::vector<double> ref((size_t)Q * M * E);
            const double scale = 1.0 / std::sqrt((double)E);
            for (int q = 0; q < Q; q++)
                for (int rr = 0; rr < M; rr++) {
                    double sc[6], mx = -1e300, sum = 0;
                    for (int s = 0; s < S; s++) {
                        double v = 0;
                        for (int e = 0; e < E; e++)
                            v += (double)src[((size_t)s * M + rr) * E + e] *
                                 (double)a[qoff + (size_t)q * E + e];
                        sc[s] = v * scale;
                        mx = std::max(mx, sc[s]);
                    }
                    for (int s = 0; s < S; s++) { sc[s] = std::exp(sc[s] - mx); sum += sc[s]; }
                    for (int e = 0; e < E; e++) {
                        double y = 0;
                        for (int s = 0; s < S; s++)
                            y += sc[s] / sum * src[((size_t)s * M + rr) * E + e];
                        ref[((size_t)q * M + rr) * E + e] = y;
                    }
                }
            row_rel("mix", got, ref, 2e-3);
        }
    }

    // ---- loop_ctrl (real Q controller weights) ------------------------------
    if (p_loop_ctrl_ != VK_NULL_HANDLE) {
        const Layer* L = nullptr;
        for (const auto& l : layers_)
            if (l.ctrl_down[0]) { L = &l; break; }
        if (L) {
            const int rank = cfg.ink.loop_gate_rank;
            std::vector<float> cur((size_t)E), msg((size_t)E);
            for (int i = 0; i < E; i++) {
                cur[(size_t)i] = 0.2f + 0.8f * (float)((i * 37) % 101) / 101.0f;
                msg[(size_t)i] = -0.3f + 0.6f * (float)((i * 53) % 97) / 97.0f;
            }
            memcpy(a + act_off_.X, cur.data(), cur.size() * 4);
            memcpy(a + act_off_.MIX_CUR, msg.data(), msg.size() * 4);
            vk.flush(act_);
            PC pc{};
            pc.u[0] = act_off_.X;
            pc.u[1] = act_off_.MIX_CUR;
            pc.u[2] = L->ctrl_down[0];
            pc.u[3] = L->ctrl_gain[0];
            pc.u[4] = L->ctrl_forget[0];
            pc.u[5] = act_off_.AOUT;
            pc.u[6] = (uint32_t)E;
            pc.u[7] = (uint32_t)rank;
            pc.u[8] = 1;
            pc.u[9] = bits(1e-6f);
            dispatch(p_loop_ctrl_, 1, pc);
            std::vector<float> got((size_t)E);
            memcpy(got.data(), a + act_off_.AOUT, got.size() * 4);
            std::vector<double> ref((size_t)E);
            std::vector<double> g((size_t)2 * E);
            double ss = 0;
            for (int i = 0; i < 2 * E; i++) {
                const double v = i < E ? cur[(size_t)i] : msg[(size_t)i - E];
                g[(size_t)i] = v;
                ss += v * v;
            }
            const double rstd = 1.0 / std::sqrt(ss / (2.0 * E) + 1e-6);
            for (int i = 0; i < 2 * E; i++) g[(size_t)i] *= rstd;
            std::vector<double> d((size_t)rank);
            for (int r = 0; r < rank; r++) {
                double v = 0;
                for (int i = 0; i < 2 * E; i++)
                    v += (double)wf[L->ctrl_down[0] + (size_t)r * 2 * E + i] * g[(size_t)i];
                d[(size_t)r] = v;
            }
            for (int e = 0; e < E; e++) {
                double ge = 0, fe = 0;
                for (int r = 0; r < rank; r++) {
                    ge += (double)wf[L->ctrl_gain[0] + (size_t)e * rank + r] * d[(size_t)r];
                    fe += (double)wf[L->ctrl_forget[0] + (size_t)e * rank + r] * d[(size_t)r];
                }
                const double G = std::tanh(ge), F = std::tanh(fe);
                ref[(size_t)e] = (double)cur[(size_t)e] * (1.0 - F) + (double)msg[(size_t)e] * G;
            }
            row_rel("loop_ctrl", got, ref, 2e-3);
        }
    }

    // ---- shortconv_dyn: static (attn_post) + dynamic (attn_k) --------------
    if (p_shortconv_dyn_ != VK_NULL_HANDLE) {
        const int M = 4, k = cfg.ink.shortconv;
        const int stride = cfg.ink.n_sconv_channels;
        auto run_sc = [&](int nch, uint32_t w_off, int n_heads, uint32_t dyn_off, float scale,
                          int state_ch, std::vector<float>& in, std::vector<float>& ref) {
            memcpy(a + act_off_.SC_IN, in.data(), in.size() * 4);
            memset(a + act_off_.SC_STATE + 0, 0, (size_t)3 * stride * 4);
            vk.flush(act_);
            PC pc{};
            pc.u[0] = act_off_.SC_IN;
            pc.u[1] = act_off_.SC_OUT;
            pc.u[2] = w_off;
            pc.u[3] = act_off_.SC_STATE + (uint32_t)state_ch;
            pc.u[4] = dyn_off;
            pc.u[5] = (uint32_t)M;
            pc.u[6] = (uint32_t)nch;
            pc.u[7] = (uint32_t)k;
            pc.u[8] = (uint32_t)n_heads;
            pc.u[9] = n_heads ? (uint32_t)(nch / n_heads) : 0u;
            pc.u[10] = bits(scale);
            pc.u[11] = (uint32_t)stride;
            dispatch(p_shortconv_dyn_, (uint32_t)((nch + 255) / 256), pc);
        };
        const Layer& L = layers_[0];
        if (L.attn_post_conv) {
            const int nch = E;
            std::vector<float> in((size_t)M * nch);
            for (auto& v : in) v = sinf((float)(&v - in.data()) * 0.019f) * 1.3f;
            std::vector<float> ref((size_t)M * nch);
            for (int ch = 0; ch < nch; ch++) {
                float st[8] = {};
                for (int t = 0; t < M; t++) {
                    const float cur = in[(size_t)t * nch + ch];
                    float y = cur;
                    for (int j = 0; j + 1 < k; j++) y += wf[L.attn_post_conv + ch * k + j] * st[j];
                    y += wf[L.attn_post_conv + ch * k + k - 1] * cur;
                    ref[(size_t)t * nch + ch] = y * (1.0f / std::sqrt((float)k + 1.0f));
                    for (int j = 0; j + 2 < k; j++) st[j] = st[j + 1];
                    st[k - 2] = cur;
                }
            }
            run_sc(nch, L.attn_post_conv, 0, 0xFFFFFFFFu, 1.0f / std::sqrt((float)k + 1.0f), 2048, in,
                   ref);
            std::vector<float> got((size_t)M * nch);
            memcpy(got.data(), a + act_off_.SC_OUT, got.size() * 4);
            row_rel("shortconv_static", got, ref, 2e-3);
        }
        // dynamic K conv, real attn_k_conv weights + synthetic taps
        const Layer* LF = nullptr;
        for (const auto& l : layers_)
            if (l.attn_k_conv && l.n_queries == 3) { LF = &l; break; }
        if (LF && cfg.n_kv_heads == 8) {
            const int nch = cfg.n_kv_heads * cfg.head_dim, n_heads = cfg.n_kv_heads;
            const uint32_t dyn_off = act_off_.MSG;
            std::vector<float> in((size_t)M * nch), dyn((size_t)M * n_heads * k);
            for (auto& v : in) v = sinf((float)(&v - in.data()) * 0.023f) * 1.1f;
            for (auto& v : dyn) v = cosf((float)(&v - dyn.data()) * 0.031f) * 0.7f;
            memcpy(a + dyn_off, dyn.data(), dyn.size() * 4);
            std::vector<float> ref((size_t)M * nch);
            for (int ch = 0; ch < nch; ch++) {
                const int head = ch / (nch / n_heads);
                float st[8] = {};
                for (int t = 0; t < M; t++) {
                    const float cur = in[(size_t)t * nch + ch];
                    float y = cur;
                    for (int j = 0; j + 1 < k; j++) y += wf[LF->attn_k_conv + ch * k + j] * st[j];
                    y += wf[LF->attn_k_conv + ch * k + k - 1] * cur;
                    for (int lag = 0; lag < k; lag++) {
                        const int idx = k - 1 - lag;
                        const float xv = (idx == k - 1) ? cur : st[idx];
                        y += dyn[(size_t)(t * n_heads + head) * k + lag] * xv;
                    }
                    ref[(size_t)t * nch + ch] = y * (1.0f / std::sqrt(2.0f * (float)k + 1.0f));
                    for (int j = 0; j + 2 < k; j++) st[j] = st[j + 1];
                    st[k - 2] = cur;
                }
            }
            run_sc(nch, LF->attn_k_conv, n_heads, dyn_off,
                   1.0f / std::sqrt(2.0f * (float)k + 1.0f), 0, in, ref);
            std::vector<float> got((size_t)M * nch);
            memcpy(got.data(), a + act_off_.SC_OUT, got.size() * 4);
            row_rel("shortconv_dynamic", got, ref, 2e-3);
        }
    }

    // ---- rel_bias (real table; sink = ones at cfg.ink.ones_off) -------------
    if (p_rel_bias_ != VK_NULL_HANDLE && !layers_.empty() && cfg.ink.ones_off != UINT32_MAX) {
        const Layer& L = layers_[0];
        if (L.attn_rel_bias) {
            const int rows = 1, nh = cfg.n_heads, nrel = cfg.ink.n_rel, extent = cfg.ink.n_rel_extent;
            std::vector<float> R((size_t)rows * nh * nrel);
            for (auto& v : R) v = sinf((float)(&v - R.data()) * 0.07f) * 1.7f;
            memcpy(a + act_off_.REL, R.data(), R.size() * 4);
            float tau = 1.0f;
            memcpy(a + act_off_.TAU, &tau, 4);
            vk.flush(act_);
            PC pc{};
            pc.u[0] = act_off_.REL;
            pc.u[1] = L.attn_rel_bias;
            pc.u[2] = cfg.ink.ones_off;
            pc.u[3] = act_off_.BIAS;
            pc.u[4] = (uint32_t)rows;
            pc.u[5] = (uint32_t)nh;
            pc.u[6] = (uint32_t)nrel;
            pc.u[7] = (uint32_t)extent;
            pc.u[8] = act_off_.TAU;
            const size_t total = (size_t)rows * nh * (extent + 1);
            dispatch(p_rel_bias_, (uint32_t)((total + 255) / 256), pc);
            std::vector<float> got(total);
            memcpy(got.data(), a + act_off_.BIAS, got.size() * 4);
            std::vector<double> ref(total);
            for (int r = 0; r < rows; r++)
                for (int h = 0; h < nh; h++)
                    for (int j = 0; j <= extent; j++) {
                        double v = 0;
                        for (int x = 0; x < nrel; x++)
                            v += (double)wf[L.attn_rel_bias + (size_t)j * nrel + x] *
                                 (double)R[((size_t)r * nh + h) * nrel + x];
                        ref[((size_t)r * nh + h) * (extent + 1) + j] =
                            v * tau - (double)wf[cfg.ink.ones_off + h];
                    }
            row_rel("rel_bias", got, ref, 1e-5);
        }
    }

    // ---- MoE route (real bias, scale 8) ------------------------------------
    if (p_moe_route_ != VK_NULL_HANDLE && cfg.n_expert) {
        const Layer* L = nullptr;
        for (const auto& l : layers_)
            if (l.is_moe) { L = &l; break; }
        if (L) {
            const int ne = cfg.n_expert, k = cfg.n_expert_used;
            std::vector<float> logits((size_t)ne);
            for (int i = 0; i < ne; i++) logits[(size_t)i] = sinf((float)i * 0.37f) * 3.1f;
            memcpy(a + act_off_.MOE_LOG, logits.data(), logits.size() * 4);
            vk.flush(act_);
            PC pc{};
            pc.u[0] = act_off_.MOE_LOG;
            pc.u[1] = (uint32_t)ne;
            pc.u[2] = (uint32_t)k;
            pc.u[3] = 3u;
            pc.u[4] = L->exp_b;
            pc.u[5] = bits(cfg.ink.expert_weights_scale);
            dispatch(p_moe_route_, 1, pc);
            const uint32_t* d = (const uint32_t*)dyn_.ptr;
            bool ok = true;
            double worst = 0;
            std::vector<double> p((size_t)ne), score((size_t)ne);
            for (int i = 0; i < ne; i++) {
                p[(size_t)i] = 1.0 / (1.0 + std::exp(-(double)logits[(size_t)i]));
                score[(size_t)i] = p[(size_t)i] + (double)wf[L->exp_b + i];
            }
            int ids[16] = {};
            double sum = 0.0;
            for (int j = 0; j < k; j++) {
                int bi = 0;
                for (int i = 1; i < ne; i++)
                    if (score[(size_t)i] > score[(size_t)bi]) bi = i;
                ids[j] = bi;
                sum += p[(size_t)bi];
                score[(size_t)bi] = -1e30;
                const int ge = (int)d[16 + 2 * j];
                if (ge != bi) ok = false;
            }
            const double ws = std::max(sum, 6.103515625e-5);
            for (int j = 0; j < k; j++) {
                const float gw = *(const float*)&d[16 + 2 * j + 1];
                const double want = p[(size_t)ids[j]] / ws * (double)cfg.ink.expert_weights_scale;
                worst = std::max(worst, std::fabs((double)gw - want));
                if (std::fabs((double)gw - want) > 1e-5 * std::max(1.0, std::fabs(want))) ok = false;
            }
            row("moe_route", ok, worst);
        }
    }

    // ---- native GEMV per quant format (layer-0 dense mats) -----------------
    // One real row of a repacked native tensor per distinct format, run through
    // the same gemv_pipe() the graph uses, against a CPU dequant reference of the
    // GGUF source row quantized with the kernel's int8 activation quants.
    if (!layers_.empty() && p_quant_ != VK_NULL_HANDLE) {
        const Layer& L = layers_[0];
        struct C { const char* name; uint64_t off, soff; uint8_t fmt; };
        const C cands[] = {{"attn_q.weight", L.qkv_q, L.qkv_s, L.fmt_qkv},
                           {"attn_k.weight", L.k_q, L.k_s, L.fmt_k},
                           {"attn_v.weight", L.v_q, L.v_s, L.fmt_v},
                           {"attn_output.weight", L.wo_q, L.wo_s, L.fmt_wo},
                           {"attn_gate.weight", L.ag_q, L.ag_s, L.fmt_ag},
                           {"ffn_gate.weight", L.gu_q, L.gu_s, L.fmt_gu},
                           {"ffn_up.weight", L.gu2_q, L.gu2_s, L.fmt_gu2},
                           {"ffn_down.weight", L.wd_q, L.wd_s, L.fmt_wd}};
        std::set<uint8_t> seen;
        const uint32_t scratch = act_off_.LOGITS + (uint32_t)cfg.n_vocab + 256;
        for (const auto& c : cands) {
            if (!c.off || !c.fmt || seen.count(c.fmt)) continue;
            const GGUFTensor* t = gguf.find("blk.0." + std::string(c.name));
            if (!t || t->type == 0 || !native_row_bytes(t->type)) continue;
            seen.insert(c.fmt);
            const int cols = (int)t->ne[0];
            const int rows = (int)(t->ne.size() > 1 ? t->ne[1] : 1);
            const int srow_idx = rows > 4 ? rows / 2 + 1 : 0;
            // quantize a deterministic activation with the real quantize kernel
            {
                float* xb = a + act_off_.XB;
                for (int i = 0; i < cols; i++)
                    xb[i] = sinf((float)i * 0.013f) * 1.7f + 0.02f * (float)(i % 37);
                vk.flush(act_);
                VkCommandBuffer qb = vk.begin(true);
                PC q{};
                q.u[0] = act_off_.XB;
                q.u[3] = (uint32_t)cols;
                q.u[4] = 0;
                vkCmdBindPipeline(qb, VK_PIPELINE_BIND_POINT_COMPUTE, p_quant_);
                vkCmdBindDescriptorSets(qb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0,
                                        nullptr);
                vkCmdPushConstants(qb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, q.u);
                vkCmdDispatch(qb, (uint32_t)cols / 64, 1, 1);
                vk.end(qb);
                vk.submit(qb);
                vk.wait();
                vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &qb);
                vk.invalidate(aq_);
                vk.invalidate(asc_);
            }
            const size_t rbytes = (size_t)(cols / ggml_type_block_elems(t->type)) *
                                  ggml_type_block_bytes(t->type);
            std::vector<float> w((size_t)cols);
            const uint8_t* srow = gguf.tensor_data(*t) + (size_t)srow_idx * rbytes;
            if (!dll_dequant((int)t->type, srow, cols, w.data()))
                dequant_blocks(t->type, srow, cols, w.data());
            const int8_t* qa = (const int8_t*)aq_.ptr;
            const uint16_t* da = (const uint16_t*)asc_.ptr;
            double ref = 0;
            for (int b = 0; b < cols / 32; b++) {
                double acc = 0;
                for (int i = 0; i < 32; i++)
                    acc += (double)w[(size_t)(b * 32 + i)] * (double)qa[(size_t)b * 32 + i];
                ref += acc * half_to_float(da[b]);
            }
            const uint64_t roff =
                c.off + (uint64_t)srow_idx * (uint64_t)(cols / 256) * native_row_bytes(t->type);
            VkCommandBuffer cb = vk.begin(true);
            PC pc{};
            pc.u[0] = (uint32_t)(roff / 16);
            pc.u[1] = scratch;
            pc.u[2] = (uint32_t)cols;
            pc.u[3] = 1;
            pc.u[4] = 0;
            if (c.fmt == 4) // Q6_K keeps f16 block scales in the SoA array
                pc.u[5] = (uint32_t)((c.soff + (uint64_t)srow_idx * (uint64_t)(cols / 256) * 2u) / 2u);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, gemv_pipe(c.fmt));
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0,
                                    nullptr);
            vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, pc.u);
            vkCmdDispatch(cb, 1, 1, 1);
            vk.end(cb);
            vk.submit(cb);
            vk.wait();
            vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cb);
            vk.invalidate(act_);
            const double gpu = (double)((const float*)act_.ptr)[scratch];
            const double rel = std::fabs(gpu - ref) / std::max(1e-6, std::fabs(ref));
            char nm[32];
            snprintf(nm, sizeof(nm), "gemv_fmt%u", (unsigned)c.fmt);
            row(nm, rel < 2e-3, rel);
        }
    }

    // ---- 48 slots / conv state sanity --------------------------------------
    {
        bool ok = slots == 48 && cfg.ink.n_sconv_channels == 6656 && act_off_.SC_STATE != 0;
        double worst = 0;
        if (ok) {
            memset(a + act_off_.SC_STATE, 0, 16 * 4);
            vk.flush(act_);
            for (int i = 0; i < 16; i++)
                worst = std::max(worst, (double)fabs((double)a[act_off_.SC_STATE + i]));
            ok = worst == 0.0;
        }
        row("slots_48", ok, worst);
    }

    // ---- quant reachability / dequant audit --------------------------------
    {
        const uint32_t want[] = {0, 8, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 30, 42};
        bool ok = true;
        for (uint32_t type : want) {
            const GGUFTensor* t = nullptr;
            for (const auto& x : gguf.tensors)
                if (x.type == type) { t = &x; break; }
            if (!t) { ok = false; continue; }
            if (native_row_bytes(type) != 0) continue; // native GPU path, VK suite
            const int cols = (int)t->ne[0];
            const uint32_t be = (uint32_t)ggml_type_block_elems(type);
            const uint32_t bb = (uint32_t)ggml_type_block_bytes(type);
            if (!be || !bb || cols % (int)be) { ok = false; continue; }
            std::vector<float> out((size_t)cols);
            try {
                dequant_blocks(type, gguf.tensor_data(*t), cols, out.data());
            } catch (...) {
                ok = false;
                continue;
            }
            bool finite = true, nonzero = false;
            for (float v : out) {
                finite = finite && std::isfinite(v);
                nonzero = nonzero || v != 0.0f;
            }
            if (!finite || !nonzero) ok = false;
        }
        row("quant_dequant", ok, 0.0);
    }

    if (failures) fail("Inkling selftest: %d row(s) MISMATCH", failures);
}

} // namespace aul
