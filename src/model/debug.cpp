// Debug dumps: profiles, stored rows, state, activations, comparisons.
#include "model.h"
#include "model/internal.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace aul {

static float uintBitsToFloat_(uint32_t v) { float f; memcpy(&f, &v, 4); return f; }
// Structural self-check for a new architecture: every tensor we loaded must be
// reachable from the graph, and it must be projected with the row count the GGUF
// tensor actually has (a q|gate tensor used with half its rows is silently wrong).
void Engine::check_graph_coverage() {
    if (graph_used_.empty()) return;
    int missing = 0, wrong = 0;
    auto chk = [&](const char* what, int li, const char* name, uint64_t off, uint64_t rows) {
        if (!off) return;
        auto it = graph_used_.find(off);
        if (it == graph_used_.end()) {
            logi("[graph] blk.%d %-22s NOT USED (off %llu, %llu rows)", li, what,
                 (unsigned long long)off, (unsigned long long)rows);
            missing++;
            return;
        }
        // a q|gate projection legitimately uses 2x the rows of a half tensor,
        // so only flag the case where the graph used *fewer* rows than stored
        if (it->second < rows) {
            logi("[graph] blk.%d %-22s rows %u < stored %llu (off %llu)", li, what, it->second,
                 (unsigned long long)rows, (unsigned long long)off);
            wrong++;
        }
    };
    for (int i = 0; i < layers_loaded_; i++) {
        const Layer& L = layers_[(size_t)i];
        const std::string pre = "blk." + std::to_string(i) + ".";
        auto rows_of = [&](const char* nm) -> uint64_t {
            const GGUFTensor* t = gguf.find(pre + nm);
            if (!t) return 0;
            uint64_t r = 1;
            for (size_t k = 1; k < t->ne.size(); k++) r *= (uint64_t)t->ne[k];
            return r;
        };
        const uint64_t q_expect = rows_of("attn_qkv.weight") ? rows_of("attn_qkv.weight")
                                                             : rows_of("attn_q.weight");
        chk("attn_qkv", i, "attn_qkv", L.qkv_q, q_expect);
        chk("attn_q", i, "attn_q", L.fmt_qkv == 255 ? 0 : L.qkv_q, 0); // covered above
        chk("attn_k", i, "attn_k", L.k_q, rows_of("attn_k.weight"));
        chk("attn_v", i, "attn_v", L.v_q, rows_of("attn_v.weight"));
        chk("attn_output", i, "attn_output", L.wo_q, rows_of("attn_output.weight"));
        chk("attn_gate", i, "attn_gate", L.ag_q, rows_of("attn_gate.weight"));
        chk("ssm_ba", i, "ssm_ba", L.al_q, rows_of("ssm_ba.weight") * (L.fmt_al == 0 ? 1 : 1));
        chk("ssm_out", i, "ssm_out", L.so_q, rows_of("ssm_out.weight"));
        chk("ffn_gate", i, "ffn_gate", L.gu_q, rows_of("ffn_gate.weight"));
        chk("ffn_up", i, "ffn_up", L.gu2_q, rows_of("ffn_up.weight"));
        chk("ffn_down", i, "ffn_down", L.wd_q, rows_of("ffn_down.weight"));
        chk("router", i, "ffn_gate_inp", L.rt_q, rows_of("ffn_gate_inp.weight"));
        auto exp_rows = [&](const char* nm) -> uint64_t {
            const GGUFTensor* t = gguf.find(pre + nm);
            return (t && t->ne.size() > 1) ? (uint64_t)t->ne[1] : 0;
        };
        chk("gate_exps", i, "ffn_gate_exps", L.ge_q, exp_rows("ffn_gate_exps.weight"));
        chk("up_exps", i, "ffn_up_exps", L.ue_q, exp_rows("ffn_up_exps.weight"));
        chk("down_exps", i, "ffn_down_exps", L.de_q, exp_rows("ffn_down_exps.weight"));
        chk("shexp_gate", i, "ffn_gate_shexp", L.she_q, rows_of("ffn_gate_shexp.weight"));
        chk("shexp_up", i, "ffn_up_shexp", L.shu_q, rows_of("ffn_up_shexp.weight"));
        chk("shexp_down", i, "ffn_down_shexp", L.shd_q, rows_of("ffn_down_shexp.weight"));
    }
    logi("[graph] coverage: %d unused, %d with too few rows -> %s", missing, wrong,
         (missing || wrong) ? "FAIL" : "OK");
}

void Engine::dump_profile(VkCommandBuffer cb) {
    const ProfRec* rec = nullptr;
    for (auto& r : prof_recs_)
        if (r.cb == cb) rec = &r;
    if (!rec || !rec->n) return;
    std::vector<uint64_t> ts(rec->n);
    VkResult r = vkGetQueryPoolResults(vk.dev, vk.qpool, 0, rec->n, ts.size() * 8, ts.data(), 8,
                                       VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    if (r != VK_SUCCESS) return;
    double period = vk.timestamp_period / 1e6;
    double total = 0;
    double minms = 0.05;
    if (const char* e = getenv("AULTRAI_PROF_MIN")) minms = atof(e);
    for (size_t i = 0; i + 1 < ts.size(); i += 2) {
        double ms = (double)(ts[i + 1] - ts[i]) * period;
        total += ms;
        if (ms > minms)
            logi("[prof] %-14s %.3f ms", i / 2 < rec->labels.size() ? rec->labels[i / 2].c_str() : "?", ms);
    }
    double span = (ts.size() >= 2) ? (double)(ts.back() - ts.front()) * period : total;
    logi("[prof] %u queries, total kernel time %.2f ms (cb span %.2f ms, inter-dispatch %.2f ms)",
         rec->n / 2, total, span, span - total);
}

// Raw read-bandwidth microbenchmark over a 1 GiB buffer, three access widths.
// Debug helper: write the *stored* (repacked) bytes of the first rows of a
// native tensor plus its f16 scales, so the kernel's decode can be replayed.
void Engine::dump_stored(const std::string& name, int nrows) {
    const GGUFTensor* t = gguf.find(name);
    if (!t) fail("dump_stored: %s not found", name.c_str());
    uint64_t q = 0, so = 0;
    uint8_t fmt = 0;
    bool found = false;
    std::string n = name, pre;
    if (name.rfind("blk.", 0) == 0) {
        int li = atoi(name.c_str() + 4);
        pre = "blk." + std::to_string(li) + ".";
        if (li >= 0 && li < (int)layers_.size()) {
            const Layer& L = layers_[(size_t)li];
            const std::string suf = n.substr(pre.size());
            struct E { const char* n; uint64_t q, s; uint8_t f; };
            E es[] = {{"attn_output.weight", L.wo_q, L.wo_s, L.fmt_wo},
                      {"ffn_gate.weight", L.gu_q, L.gu_s, L.fmt_gu},
                      {"ffn_down.weight", L.wd_q, L.wd_s, L.fmt_wd},
                      {"attn_qkv.weight", L.qkv_q, L.qkv_s, L.fmt_qkv}};
            for (auto& e : es)
                if (suf == e.n) { q = e.q; so = e.s; fmt = e.f; found = true; }
        }
    }
    if (!found) fail("dump_stored: %s not mapped", name.c_str());
    const uint32_t cols = (uint32_t)t->ne[0];
    const uint32_t nblk = cols / 256u;
    const uint32_t rb = fmt_row_uvec(fmt) * 16u; // bytes per 256-value block
    std::vector<uint8_t> rec((size_t)nrows * nblk * rb);
    wq_read(rec.data(), q, rec.size());
    std::vector<uint16_t> sc((size_t)nrows * nblk);
    memcpy(sc.data(), (const uint8_t*)ws_.ptr + so, sc.size() * 2);
    std::string out = name;
    for (auto& c : out)
        if (c == '.' || c == '/') c = '_';
    out += ".stored";
    FILE* f = fopen(out.c_str(), "wb");
    if (!f) fail("dump_stored: cannot write %s", out.c_str());
    uint32_t hdr[4] = {cols, nblk, rb, (uint32_t)nrows};
    fwrite(hdr, 4, 4, f);
    fwrite(rec.data(), 1, rec.size(), f);
    fwrite(sc.data(), 2, sc.size(), f);
    fclose(f);
    logi("[dump] %s -> %s (fmt %u, %u B/block, %u blocks, %d rows, scales @ %llu)",
         name.c_str(), out.c_str(), (unsigned)fmt, rb, nblk, nrows, (unsigned long long)so);
}

// Debug helper for the numeric reference: write a GGUF tensor as raw f32
// (shape ne[0] fastest) so a Python model can reproduce one layer exactly.
void Engine::dump_tensor(const std::string& spec) {
    // "name" or "name:N" -> for packed expert tensors only expert N is dumped
    std::string name = spec, exp;
    int expert = -1;
    size_t colon = spec.rfind(':');
    if (colon != std::string::npos) {
        name = spec.substr(0, colon);
        exp = spec.substr(colon + 1);
        if (!exp.empty() && exp.find_first_not_of("0123456789") == std::string::npos)
            expert = atoi(exp.c_str());
    }
    const GGUFTensor* t = gguf.find(name);
    if (!t) fail("dump_tensor: %s not found", name.c_str());
    const size_t cols = (size_t)t->ne[0];
    size_t rows = 1;
    for (size_t i = 1; i < t->ne.size(); i++) rows *= (size_t)t->ne[i];
    size_t row0 = 0;
    if (expert >= 0 && t->ne.size() > 2) {
        row0 = (size_t)expert * (size_t)t->ne[1];
        rows = (size_t)t->ne[1];
    }
    const size_t belem = gguf_type_block_elems(t->type);
    const size_t bbytes = gguf_type_block_bytes(t->type);
    if (!belem || !bbytes) fail("dump_tensor: %s unsupported type", name.c_str());
    const size_t src_row = (cols / belem) * bbytes;
    const uint8_t* src = gguf.tensor_data(*t);
    std::vector<float> row(cols);
    std::string out = name;
    for (auto& c : out)
        if (c == '.' || c == '/') c = '_';
    if (expert >= 0) out += "_e" + std::to_string(expert);
    out += ".f32";
    FILE* f = fopen(out.c_str(), "wb");
    if (!f) fail("dump_tensor: cannot write %s", out.c_str());
    for (size_t r = 0; r < rows; r++) {
        dequant_blocks(t->type, src + (row0 + r) * src_row, (int)cols, row.data());
        fwrite(row.data(), 4, cols, f);
    }
    fclose(f);
    logi("[dump] %s -> %s (%zu x %zu, type %s)", name.c_str(), out.c_str(), cols, rows,
         gguf_type_name(t->type));
}

// Debug: dump the recurrent state (per-layer SSM matrices + conv history) so the
// batched prefill path can be compared against the decode path byte for byte.
void Engine::dump_row_state(FILE* f, uint32_t r) {
    const float* a = (const float*)act_.ptr;
    const uint32_t nact = (uint32_t)cfg.n_expert_used * (uint32_t)cfg.n_ff_exp;
    const uint32_t E = (uint32_t)cfg.n_embd;
    fwrite(&r, 4, 1, f);
    fwrite(a + act_off_.MOE_LOG + (size_t)r * cfg.n_expert, 4, (size_t)cfg.n_expert, f);
    fwrite(a + act_off_.MOE_GU + (size_t)r * nact, 4, (size_t)nact, f);
    fwrite(a + act_off_.X + (size_t)r * E, 4, (size_t)E, f);
    // XB = MoE input; DNP = grouped-down partials (nslot rows); SH = shexp gate
    fwrite(a + act_off_.XB + (size_t)r * E, 4, (size_t)E, f);
    fwrite(a + act_off_.MOE_SH + (size_t)r, 4, 1, f);
    fwrite(a + act_off_.RES + (size_t)r * E, 4, (size_t)E, f);
    if (act_off_.MOE_DNP)
        fwrite(a + act_off_.MOE_DNP + (size_t)r * cfg.n_expert_used * E, 4,
               (size_t)cfg.n_expert_used * E, f);
    else
        fwrite(a, 4, (size_t)cfg.n_expert_used * E, f);  // keep record size stable
    fwrite(a + act_off_.MOE_SHD + (size_t)r * E, 4, (size_t)E, f);
    { // T-071: the token's routing table (8 slots x u32 pair expert,rw) at dyn[16+16r]
        const uint32_t* d = (const uint32_t*)dyn_.ptr;
        fwrite(d + 16u + 16u * r, 4, 16, f);
    }
}

void Engine::dump_state(const char* path) {
    if (!ssm_state_.buf) return;
    vk.invalidate(ssm_state_);
    if (ssm_conv_.buf) vk.invalidate(ssm_conv_);
    FILE* f = fopen(path, "wb");
    if (!f) return;
    fwrite(ssm_state_.ptr, 1, (size_t)ssm_state_.size, f);
    if (ssm_conv_.buf) fwrite(ssm_conv_.ptr, 1, (size_t)ssm_conv_.size, f);
    // also the residual row 0 so an inter-layer divergence can be located
    vk.invalidate(act_);
    fwrite((const float*)act_.ptr + act_off_.X, 4, (size_t)cfg.n_embd, f);
    // per-layer trace (only present with AULTRAI_X_TRACE)
    if (act_off_.TRACE) {
        vk.invalidate(act_);
        const float* a = (const float*)act_.ptr;
        const int trace_rows = caps_.inkling ? cfg.ink.n_layer_visits : cfg.n_layers;
        for (int i = 0; i <= trace_rows; i++)
            fwrite(a + act_off_.TRACE + (uint32_t)i * (uint32_t)cfg.n_embd, 4,
                   (size_t)cfg.n_embd, f);
        // router logits of the last token (written by trace_x after the router)
        fwrite(a + act_off_.TRACE + (uint32_t)(trace_rows + 1) * (uint32_t)cfg.n_embd, 4,
               (size_t)cfg.n_expert, f);
    }
    if (aq_.buf) { // quantized activations, row 0 (2048 B) + 64 f16 scales
        vk.invalidate(aq_);
        fwrite(aq_.ptr, 1, 2048, f);
    }
    if (asc_.buf) {
        vk.invalidate(asc_);
        fwrite(asc_.ptr, 1, 128, f);
    }
    vk.invalidate(dyn_);
    fwrite(dyn_.ptr, 4, 64, f); // route table (experts + weights) for the last token
    fclose(f);
    logi("[state] dumped %s (%.1f MB)", path, (double)ssm_state_.size / 1e6);
}

void Engine::debug_compare(int32_t token) {    auto dump = [&](const char* tag) {
        if (const char* dxp = getenv("AULTRAI_DUMP_X")) {
            // residual after the last executed layer (start a reference here)
            vk.invalidate(act_);
            FILE* f = fopen(dxp, "wb");
            if (f) {
                fwrite((const float*)act_.ptr + act_off_.X, 4, (size_t)cfg.n_embd, f);
                fclose(f);
                logi("[dump] x -> %s (%d floats)", dxp, (int)cfg.n_embd);
            }
        }
        if (const char* rp = getenv("AULTRAI_DUMP_RES")) {
            // Debug: dump the SSM out-projection input/output so the GEMM can be
            // replayed against a CPU reference with the *real* activations.
            vk.invalidate(act_);
            std::string fn = std::string(rp) + "." + tag + ".f32";
            FILE* f = fopen(fn.c_str(), "wb");
            if (f) {
                const float* a = (const float*)act_.ptr;
                fwrite(a + act_off_.RES, 4, (size_t)cfg.n_embd, f);
                fwrite(a + act_off_.SOUT, 4, (size_t)cfg.ssm_inner, f);
                fwrite(a + act_off_.X, 4, (size_t)cfg.n_embd, f);
                fwrite(a + act_off_.SCONV, 4, (size_t)cfg.ssm_inner * 2u, f);
                fwrite(a + act_off_.SQKV, 4, (size_t)cfg.ssm_inner * 2u, f);
                fwrite(a + act_off_.SAB, 4, (size_t)cfg.ssm_dt_rank * 2u, f);
                fclose(f);
                logi("[dump] res/sout/x -> %s", fn.c_str());
            }
        }
        vk.invalidate(act_);
        const float* a = (const float*)act_.ptr;
        struct S { const char* n; uint32_t off; };
        S st[] = {{"x", act_off_.X},     {"xb", act_off_.XB},   {"qkv", act_off_.QKV},
                  {"attn", act_off_.ATTN}, {"res", act_off_.RES}, {"gate", act_off_.GU},
                  {"q", act_off_.Q}, {"g", act_off_.GATE},
                  {"up", act_off_.UP},   {"sgat", act_off_.SGATE}, {"sout", act_off_.SOUT},
                  {"sqkv", act_off_.SQKV},
                  {"qkv_k", act_off_.SQKV + (uint32_t)(cfg.ssm_group * cfg.ssm_state)},
                  {"qkv_v", act_off_.SQKV + (uint32_t)(2 * cfg.ssm_group * cfg.ssm_state)},
                  {"scon_k", act_off_.SCONV + (uint32_t)(cfg.ssm_group * cfg.ssm_state)},
                  {"scon_v", act_off_.SCONV + (uint32_t)(2 * cfg.ssm_group * cfg.ssm_state)},
                  {"scon", act_off_.SCONV}, {"sab", act_off_.SAB},
                  {"sabb", act_off_.SAB + (uint32_t)cfg.ssm_dt_rank},
                  {"mgu", act_off_.MOE_GU}, {"mup", act_off_.MOE_UP}, {"mlog", act_off_.MOE_LOG},
                  {"msh", act_off_.MOE_SH}, {"mshg", act_off_.MOE_SHG}, {"mshu", act_off_.MOE_SHU},
                  {"mshd", act_off_.MOE_SHD}};
        for (auto& s : st)
            logi("[%s] %-4s %+.6f %+.6f %+.6f %+.6f | %+.6f %+.6f", tag, s.n, a[s.off], a[s.off + 1],
                 a[s.off + 2], a[s.off + 3], a[s.off + 100], a[s.off + 101]);
        const float* lg = logits();
        logi("[%s] logit  %+.6f %+.6f %+.6f", tag, lg[0], lg[1], lg[2]);
        if (caps_.hybrid && !layers_.empty()) {
            // debug: the per-layer SSM scalar weights as the kernels see them
            vk.invalidate(wf_);
            const float* w = (const float*)wf_.ptr;
            const Layer& L0 = layers_[0];
            logi("[%s] wfA    %+.6f %+.6f %+.6f %+.6f", tag, w[L0.ssm_a], w[L0.ssm_a + 1],
                 w[L0.ssm_a + 2], w[L0.ssm_a + 3]);
            if (ssm_state_.buf) {
                vk.invalidate(ssm_state_);
                const float* st = (const float*)ssm_state_.ptr + L0.sst;
                logi("[%s] sst0   %+.6f %+.6f %+.6f %+.6f | %+.6f %+.6f", tag, st[0], st[1],
                     st[2], st[3], st[100], st[101]);
            }
            logi("[%s] wfDT   %+.6f %+.6f %+.6f %+.6f", tag, w[L0.ssm_dt], w[L0.ssm_dt + 1],
                 w[L0.ssm_dt + 2], w[L0.ssm_dt + 3]);
        }
        if (const char* dp = getenv("AULTRAI_DUMP_DEEP")) {
            vk.invalidate(act_);
            vk.invalidate(dyn_);
            FILE* f = fopen(dp, "wb");
            if (f) {
                const float* a = (const float*)act_.ptr;
                const uint32_t nact = (uint32_t)(cfg.n_expert_used * cfg.n_ff_exp);
                uint32_t hdr[6] = {(uint32_t)cfg.n_embd, (uint32_t)cfg.n_ff_exp, nact,
                                   (uint32_t)cfg.n_expert, 0u, 0u};
                fwrite(hdr, 4, 6, f);
                fwrite(a + act_off_.MOE_DBG, 4, (size_t)(2 * cfg.n_embd) + 2u * nact +
                                                  (uint32_t)cfg.n_embd + nact / 4u + nact / 64u,
                       f);
                fwrite(dyn_.ptr, 4, 32, f);
                fclose(f);
                logi("[dump] deep %s", dp);
                exit(0);
            }
        }
        if (const char* dp = getenv("AULTRAI_DUMP")) {
            vk.invalidate(act_);
            vk.invalidate(dyn_);
            FILE* f = fopen(dp, "wb");
            if (f) {
                const float* a = (const float*)act_.ptr;
                uint32_t hdr[6] = {(uint32_t)cfg.n_embd, (uint32_t)cfg.n_ff_exp,
                                   (uint32_t)(cfg.n_expert_used * cfg.n_ff_exp),
                                   (uint32_t)cfg.n_expert, 0u, 0u};
                fwrite(hdr, 4, 6, f);
                fwrite(a + act_off_.XB, 4, (size_t)cfg.n_embd, f);
                fwrite(a + act_off_.X, 4, (size_t)cfg.n_embd, f);
                fwrite(a + act_off_.MOE_LOG, 4, (size_t)cfg.n_expert, f);
                fwrite(a + act_off_.MOE_GU, 4,
                       (size_t)(cfg.n_expert_used * cfg.n_ff_exp), f);
                fwrite(a + act_off_.MOE_UP, 4,
                       (size_t)(cfg.n_expert_used * cfg.n_ff_exp), f);
                fwrite(dyn_.ptr, 4, 32, f);
                fclose(f);
                logi("[dump] wrote %s", dp);
                exit(0);
            }
        }
        if (getenv("AULTRAI_DEBUG_SAB") && caps_.hybrid) {
            vk.invalidate(act_);
            const float* a = (const float*)act_.ptr;
            const float* ab = a + act_off_.SAB;
            for (int g = 0; g < 4; g++) {
                char line[512];
                int n = 0;
                for (int k = 0; k < 16; k++)
                    n += snprintf(line + n, sizeof(line) - (size_t)n, " %+.5f", ab[g * 16 + k]);
                logi("[%s] sab64.%d %s", tag, g, line);
            }
        }
        if (cfg.n_expert) {
            vk.invalidate(dyn_);
            const uint32_t* dd = (const uint32_t*)dyn_.ptr;
            logi("[%s] moe idx %u %u %u %u %u %u %u %u | w %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f",
                 tag, dd[16], dd[17], dd[18], dd[19], dd[20], dd[21], dd[22], dd[23],
                 uintBitsToFloat_(dd[24]), uintBitsToFloat_(dd[25]), uintBitsToFloat_(dd[26]),
                 uintBitsToFloat_(dd[27]), uintBitsToFloat_(dd[28]), uintBitsToFloat_(dd[29]),
                 uintBitsToFloat_(dd[30]), uintBitsToFloat_(dd[31]));
        }
        {
            const uint16_t* as = (const uint16_t*)asc_.ptr;
            const int n = (int)(asc_.size / 2);
            int bad = -1;
            double mx = 0;
            for (int i = 0; i < n; i++) {
                float v = half_to_float(as[i]);
                if (!(v == v) || v > 3e38f || v < -3e38f) { if (bad < 0) bad = i; }
                else if (std::fabs((double)v) > mx) mx = std::fabs((double)v);
            }
            logi("[%s] asc    n=%d first_bad=%d max=%g", tag, n, bad, mx);
        }
    };
    reset();
    if (const char* txt = getenv("AULTRAI_CMP_TEXT")) {
        // debug: run the whole prompt so the SSM/conv state and the KV cache are
        // populated, then dump the *last* position's stages
        std::vector<int32_t> ids = tok.encode(txt);
        if (ids.empty()) ids.push_back(token);
        for (size_t i = 0; i + 1 < ids.size(); i++) ingest(ids[i], false);
        ingest(ids.back(), true);
        logi("[cmp] ran %zu tokens, dumping pos %zu", ids.size(), ids.size() - 1);
    } else {
        ingest(token, true);
    }
    dump("dec");
    double t0 = now_ms();
    reset();
    prefill({token}, true);
    logi("[pre] %.3f ms", now_ms() - t0);
    dump("pre");
}

void Engine::dump_loop(const std::string& dir) {
    if (!act_off_.LOOP_DBG) return;
    vk.invalidate(act_);
    const int E = cfg.n_embd;
    const int layers[3] = {cfg.ink.loop_start, cfg.ink.loop_start + 5, cfg.ink.loop_end - 1};
    const float* a = (const float*)act_.ptr;
    auto writef = [&](const std::string& name, const float* p, size_t n) {
        std::string path = dir;
        if (!path.empty() && path.back() != '\\' && path.back() != '/') path += '\\';
        path += name + ".f32";
        FILE* f = fopen(path.c_str(), "wb");
        if (!f) fail("dump_loop: cannot write %s", path.c_str());
        fwrite(p, 4, n, f);
        fclose(f);
    };
    std::vector<float> mq((size_t)4 * E);
    for (int pass = 1; pass <= 2; ++pass) {
        for (int j = 0; j < 3; ++j) {
            const uint32_t combo = act_off_.LOOP_DBG + (uint32_t)((pass - 1) * 3 + j) * 16u * (uint32_t)E;
            const std::string p = "loop_p" + std::to_string(pass) + "_l" +
                                  std::to_string(layers[j]) + "_";
            // reference mix output is [4][E] with the query index fastest.
            for (int e = 0; e < E; ++e)
                for (int q = 0; q < 4; ++q) mq[(size_t)e * 4 + q] = a[combo + (uint32_t)q * E + e];
            writef(p + "msg_query", mq.data(), mq.size());
            writef(p + "bank_out", a + combo + 4u * E, (size_t)E);
            writef(p + "bank_in_0", a + combo + 5u * E, (size_t)E);
            writef(p + "ctrl_Q_out", a + combo + 6u * E, (size_t)E);
            writef(p + "ctrl_K_out", a + combo + 7u * E, (size_t)E);
            writef(p + "ctrl_V_out", a + combo + 8u * E, (size_t)E);
            writef(p + "ctrl_FFN_out", a + combo + 9u * E, (size_t)E);
        }
    }
    logi("[dump] loop pass-1/2 stages -> %s", dir.c_str());
}

void Engine::dump_x(const std::string& path) {
    vk.invalidate(act_);
    vk.invalidate(dyn_);
    int row = 0;
    if (arch_ == "qwen35") {
        const uint32_t* d = (const uint32_t*)dyn_.ptr;
        row = (int)(d[3] < (uint32_t)kPrefillMax ? d[3] : 0);
    }
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) fail("cannot write %s", path.c_str());
    fwrite((const float*)act_.ptr + act_off_.X + (size_t)row * cfg.n_embd, 4, (size_t)cfg.n_embd, f);
    if (act_off_.TRACE) { // per-layer HC mean trace (AULTRAI_X_TRACE), one row per layer
        const float* a = (const float*)act_.ptr;
        const int trace_rows = caps_.inkling ? cfg.ink.n_layer_visits : cfg.n_layers;
        for (int i = 0; i <= trace_rows; i++)
            fwrite(a + act_off_.TRACE + (uint32_t)i * (uint32_t)cfg.n_embd, 4,
                   (size_t)cfg.n_embd, f);
        if (getenv("AULTRAI_DBG_HC"))
            fwrite(a + act_off_.TRACE + (uint32_t)(trace_rows + 1) * (uint32_t)cfg.n_embd +
                       (uint32_t)cfg.n_expert + 64u, 4,
                   128u + 3u * (size_t)cfg.n_embd * 4u + 2u * (size_t)cfg.n_embd +
                       2u * (size_t)cfg.n_expert_used * (size_t)cfg.n_ff_exp +
                       2u * (size_t)cfg.n_embd +
                       2u * (size_t)cfg.n_expert_used * (size_t)cfg.n_ff_exp, f);
    }
    if (arch_ == "qwen35") {
        const int ch = 2 * cfg.ssm_group * cfg.ssm_state + cfg.ssm_dt_rank * cfg.ssm_state;
        fwrite((const float*)act_.ptr + act_off_.SQKV + (size_t)row * ch, 4, (size_t)ch, f);
        fwrite((const float*)act_.ptr + act_off_.SGATE + (size_t)row * cfg.ssm_inner, 4,
               (size_t)cfg.ssm_inner, f);
        fwrite((const float*)act_.ptr + act_off_.SAB + (size_t)row * 96, 4, 96, f);
        fwrite((const float*)act_.ptr + act_off_.SCONV + (size_t)row * ch, 4, (size_t)ch, f);
        fwrite((const float*)act_.ptr + act_off_.SOUT + (size_t)row * cfg.ssm_inner, 4,
               (size_t)cfg.ssm_inner, f);
        const int qr = cfg.n_heads * cfg.head_dim;
        const int qkv_rows = 2 * qr + 2 * cfg.n_kv_heads * cfg.head_dim;
        fwrite((const float*)act_.ptr + act_off_.Q + (size_t)row * qr, 4, (size_t)qr, f);
        fwrite((const float*)act_.ptr + act_off_.GATE + (size_t)row * qr, 4, (size_t)qr, f);
        fwrite((const float*)act_.ptr + act_off_.ATTN + (size_t)row * qr, 4, (size_t)qr, f);
        if (ssm_state_.buf)
            fwrite(ssm_state_.ptr, 4, (size_t)(ssm_state_.size / 4), f);
        if (ssm_conv_.buf)
            fwrite(ssm_conv_.ptr, 4, (size_t)(ssm_conv_.size / 4), f);
        // first 3 positions of the KV cache (slot 0 = first attention layer)
        const size_t kvn = 3 * (size_t)cfg.n_kv_heads * cfg.head_dim;
        if (kc_.buf) fwrite(kc_.ptr, 2, kvn, f);
        if (vc_.buf) fwrite(vc_.ptr, 2, kvn, f);
        // raw K/V rows from the last layer's QKV buffer (float, after rope for K)
        for (int tt = 0; tt < 3; tt++) {
            fwrite((const float*)act_.ptr + act_off_.QKV + (size_t)tt * qkv_rows + (size_t)(2 * qr), 4,
                   (size_t)(cfg.n_kv_heads * cfg.head_dim), f);
            fwrite((const float*)act_.ptr + act_off_.QKV + (size_t)tt * qkv_rows + (size_t)(2 * qr) +
                       (size_t)(cfg.n_kv_heads * cfg.head_dim), 4,
                   (size_t)(cfg.n_kv_heads * cfg.head_dim), f);
        }
    }
    fclose(f);
    logi("[dump] x (%d floats) -> %s", cfg.n_embd, path.c_str());
}

void Engine::dump_act() {
    const float* a = (const float*)act_.ptr;
    struct R { const char* name; uint32_t off, n; };
    R rs[] = {{"x", act_off_.X, (uint32_t)cfg.n_embd},
              {"sqkv", act_off_.SQKV, (uint32_t)(caps_.hybrid ? 2 * cfg.ssm_group * cfg.ssm_state + cfg.ssm_dt_rank * cfg.ssm_state : 0)},
              {"sgate", act_off_.SGATE, (uint32_t)(caps_.hybrid ? cfg.ssm_inner : 0)},
              {"sab", act_off_.SAB, (uint32_t)(caps_.hybrid ? 96 : 0)},
              {"sconv", act_off_.SCONV, (uint32_t)(caps_.hybrid ? 2 * cfg.ssm_group * cfg.ssm_state + cfg.ssm_dt_rank * cfg.ssm_state : 0)},
              {"sout", act_off_.SOUT, (uint32_t)(caps_.hybrid ? cfg.ssm_inner : 0)},
              {"xb", act_off_.XB, (uint32_t)cfg.n_embd},
              {"qkv", act_off_.QKV, (uint32_t)(cfg.n_heads * cfg.head_dim)},
              {"attn", act_off_.ATTN, (uint32_t)(cfg.n_heads * cfg.head_dim)},
              {"res", act_off_.RES, (uint32_t)cfg.n_embd},
              {"hc", act_off_.HC, (uint32_t)(cfg.n_embd * std::max(2, cfg.hc_count))},
              {"gu", act_off_.GU, (uint32_t)cfg.n_ff},
              {"logits", act_off_.LOGITS, (uint32_t)cfg.n_vocab}};
    for (auto& r : rs) {
        float mn = 1e38f, mx = -1e38f;
        int nans = 0;
        for (uint32_t i = 0; i < r.n; i++) {
            float v = a[r.off + i];
            if (std::isnan(v)) { nans++; continue; }
            mn = std::min(mn, v);
            mx = std::max(mx, v);
        }
        logi("[act] %-7s min %+.4f max %+.4f nan %d | first: %.4f %.4f %.4f %.4f", r.name, mn, mx, nans,
             a[r.off], a[r.off + 1], a[r.off + 2], a[r.off + 3]);
    }
    {
        uint32_t voff = act_off_.QKV + cfg.n_heads * cfg.head_dim + cfg.n_kv_heads * cfg.head_dim;
        logi("[act] v0(first head) %.4f %.4f %.4f %.4f", a[voff], a[voff + 1], a[voff + 2], a[voff + 3]);
        logi("[act] attn(h0)      %.4f %.4f %.4f %.4f", a[act_off_.ATTN], a[act_off_.ATTN + 1],
             a[act_off_.ATTN + 2], a[act_off_.ATTN + 3]);
    }
    logi("[act] aq[0..3]=%d %d %d %d  asc[0..3]=%.5f %.5f %.5f %.5f",
         (int)((const int8_t*)aq_.ptr)[0], (int)((const int8_t*)aq_.ptr)[1],
         (int)((const int8_t*)aq_.ptr)[2], (int)((const int8_t*)aq_.ptr)[3],
         (double)((const uint16_t*)asc_.ptr)[0], (double)((const uint16_t*)asc_.ptr)[1],
         (double)((const uint16_t*)asc_.ptr)[2], (double)((const uint16_t*)asc_.ptr)[3]);
}

} // namespace aul
