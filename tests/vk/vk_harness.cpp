// VK microtest harness implementation - see vk_harness.h.
#include "vk_harness.h"
#include <psapi.h>

namespace aul {

namespace {
std::vector<Case>& case_registry() {
    static std::vector<Case> registry;
    return registry;
}
}  // namespace

void register_case(const char* name, bool (*fn)(struct H&)) {
    case_registry().push_back(Case{name, fn});
}

const std::vector<Case>& registered_cases() {
    return case_registry();
}

static size_t rss_kb() {
    PROCESS_MEMORY_COUNTERS pmc{};
    GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc));
    return pmc.WorkingSetSize / 1024;
}

VkPipeline H::pipe(const char* name) {
    auto it = pipes.find(name);
    if (it != pipes.end()) return it->second;
    VkPipeline p = vk.make_pipeline(name, (uint32_t)sizeof(PC));  // production path: embedded SPIR-V
    pipes[name] = p;
    return p;
}

void H::setup() {
    vk.init(false);
    act  = vk.alloc(192ull << 20, "vk_act", true);   // production-shape MoE/SSM fixtures
    wq   = vk.alloc(192ull << 20, "vk_wq", true);    // NC=256 GU blob = 151 MB
    ws   = vk.alloc(8ull << 20, "vk_ws", true);
    wf   = vk.alloc(4ull << 20, "vk_wf", true);
    aq   = vk.alloc(8ull << 20, "vk_aq", true);
    asc  = vk.alloc(1ull << 20, "vk_asc", true);
    asum = vk.alloc(1ull << 20, "vk_asum", true);
    dyn  = vk.alloc(64ull << 10, "vk_dyn", true);
    kc   = vk.alloc(16ull << 20, "vk_kc", true);
    vc   = vk.alloc(16ull << 20, "vk_vc", true);
    sst  = vk.alloc(2ull << 20, "vk_sst", true);
    scv  = vk.alloc(2ull << 20, "vk_scv", true);
    wsc  = vk.alloc(1ull << 20, "vk_wsc", true);
    af16 = vk.alloc(8ull << 20, "vk_af16", true);
    wscr = vk.alloc(64ull << 20, "vk_wscr", true);
    one  = vk.alloc(64ull << 10, "vk_one", true);

    std::vector<GpuBuffer*> bl = {&wq,  &ws,   &wf,   &act, &aq,  &asc, &dyn, &kc,  &vc};
    for (int c = 0; c < 15; c++) bl.push_back(&wq);   // bindings 9..23 (weight chunks)
    bl.push_back(&asum);                              // 24
    bl.push_back(&sst);                               // 25 ssm_state
    bl.push_back(&scv);                               // 26 ssm_conv
    bl.push_back(&one);                               // 27 iq3 grid (unused formats)
    bl.push_back(&one);                               // 28 iq3xxs tbl
    bl.push_back(&wsc);                               // 29 compact expert side
    bl.push_back(&af16);                              // 30 fp16 activations
    bl.push_back(&wscr);                              // 31 fp16 dequant scratch
    while ((int)bl.size() < kBindingCount) bl.push_back(&one);
    vk.bind_all(bl);                                  // production bind order

    // empty-submit overhead (subtracted from bench)
    double s = 0;
    for (int i = 0; i < 16; i++) {
        VkCommandBuffer cb = vk.begin(true);
        vk.end(cb);
        double t0 = now_ms();
        vk.submit(cb);
        vk.wait();
        s += now_ms() - t0;
        vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cb);
    }
    overhead_ns = s / 16.0 * 1e6;
    printf("{\"m\":\"vk.submit_overhead\",\"ns\":%.0f}\n", overhead_ns);
    fflush(stdout);
}

void H::shutdown() {
    for (auto& kv : pipes) vkDestroyPipeline(vk.dev, kv.second, nullptr);
    pipes.clear();
    GpuBuffer* bs[] = {&act, &wq, &ws, &wf, &aq, &asc, &asum, &dyn, &kc, &vc,
                       &sst, &scv, &wsc, &af16, &wscr, &one};
    for (GpuBuffer* b : bs) vk.release(*b);
    vk.shutdown();
}

void H::zero(size_t) {
    GpuBuffer* bs[] = {&act, &wq, &ws, &wf, &aq, &asc, &asum, &dyn, &kc, &vc,
                       &sst, &scv, &wsc, &af16, &wscr};
    for (GpuBuffer* b : bs) memset(b->ptr, 0, (size_t)b->size);
    for (GpuBuffer* b : bs) vk.flush(*b);
}

void H::dispatch(VkPipeline p, uint32_t gx, uint32_t gy, uint32_t gz, const PC& pc) {
    VkCommandBuffer cb = vk.begin(true);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0, nullptr);
    vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t)sizeof(PC), pc.u);
    vkCmdDispatch(cb, gx, gy, gz);
    vk.end(cb);
    vk.submit(cb);
    vk.wait();
    vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cb);
}

double H::bench(VkPipeline p, uint32_t gx, uint32_t gy, uint32_t gz, const PC& pc, int iters) {
    dispatch(p, gx, gy, gz, pc);  // warm
    VkCommandBuffer cb = vk.begin(true);
    for (int i = 0; i < iters; i++) {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &vk.ds, 0, nullptr);
        vkCmdPushConstants(cb, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t)sizeof(PC), pc.u);
        vkCmdDispatch(cb, gx, gy, gz);
        vk.barrier(cb);            // production graph always runs barriers
    }
    vk.end(cb);
    double t0 = now_ms();
    vk.submit(cb);
    vk.wait();
    double dt = (now_ms() - t0) * 1e6;
    vkFreeCommandBuffers(vk.dev, vk.cmdpool, 1, &cb);
    double ns = (dt - overhead_ns) / iters;
    return ns < 0 ? 0 : ns;
}

bool H::cmp(const char* who, const float* got, const double* ref, size_t n,
            double tolrel, double tolabs) {
    size_t bad = 0, first = (size_t)-1;
    double maxrel = 0;
    for (size_t i = 0; i < n; i++) {
        float g = got[i];
        double e = fabs((double)g - ref[i]);
        double limit = tolabs + tolrel * fabs(ref[i]);
        if (g != g || e > limit) {  // NaN or over tolerance
            if (first == (size_t)-1) first = i;
            bad++;
            if (e / (fabs(ref[i]) + 1e-30) > maxrel) maxrel = e / (fabs(ref[i]) + 1e-30);
        }
    }
    if (bad) {
        printf("{\"m\":\"vk.%s.MISMATCH\",\"nbad\":%zu,\"first\":%zu,\"got\":%.6g,"
               "\"ref\":%.6g,\"maxrel\":%.3g}\n",
               who, bad, first, got[first], ref[first], maxrel);
        fflush(stdout);
        return false;
    }
    return true;
}

bool H::cmp_exact(const char* who, const void* got, const void* ref, size_t bytes) {
    const uint8_t* a = (const uint8_t*)got;
    const uint8_t* b = (const uint8_t*)ref;
    size_t bad = 0, first = (size_t)-1;
    for (size_t i = 0; i < bytes; i++)
        if (a[i] != b[i]) {
            if (first == (size_t)-1) first = i;
            bad++;
        }
    if (bad) {
        printf("{\"m\":\"vk.%s.MISMATCH\",\"nbad\":%zu,\"first\":%zu,\"got\":%u,\"ref\":%u}\n",
               who, bad, first, a[first], b[first]);
        fflush(stdout);
        return false;
    }
    return true;
}

void H::report(const char* name, bool ok, double ns, double bytes) {
    ntotal++;
    double ops = ns > 0 ? 1e9 / ns : 1e30;
    double gbs = ns > 0 ? bytes / ns : 0;  // bytes/ns = GB/s
    printf("{\"m\":\"vk.%s\",\"ok\":%d,\"ns\":%.1f,\"ops\":%.1f,\"gbs\":%.3f,"
           "\"bytes\":%.0f,\"rss_kb\":%zu}\n",
           name, ok ? 1 : 0, ns, ops, gbs, bytes, rss_kb());
    fflush(stdout);
}

// ---- synthetic matrices -----------------------------------------------------
// Q4_K: native GGUF superblocks (quantize_row_q4k output IS the repacked
// layout - repack native path is a straight copy). 144 B / 256 values.
void H::put_q4k(int rows, int cols, std::vector<float>& refw, uint64_t wb) {
    const int nblk = cols / 256;
    const size_t rowb = (size_t)nblk * 144;
    std::vector<float> xr(256);
    std::vector<uint8_t> blob((size_t)rows * rowb);
    size_t base = refw.size();
    refw.resize(base + (size_t)rows * cols);
    for (int r = 0; r < rows; r++) {
        for (int b = 0; b < nblk; b++) {
            for (int i = 0; i < 256; i++) xr[i] = rndf();
            uint8_t* o = blob.data() + (size_t)r * rowb + (size_t)b * 144;
            quantize_row_q4k(xr.data(), 256, o);
            dequant_blocks(12, o, 256, refw.data() + base + (size_t)r * cols + (size_t)b * 256);
        }
    }
    wr(wq, wb, blob.data(), blob.size());
}

// Q6_K raw GGUF blocks are 210 B; repack = first 208 B ([ql 128][qh 64]
// [scales 16]) to wq + superblock scale d (f16) to ws, SoA.
void H::put_q6k(int rows, int cols, std::vector<float>& refw, uint64_t wb, uint64_t sb) {
    const int nblk = cols / 256;
    std::vector<uint8_t> raw((size_t)rows * nblk * 210);
    for (size_t i = 0; i < raw.size(); i++) raw[i] = (uint8_t)rnd();
    std::vector<uint16_t> ds((size_t)rows * nblk);
    size_t base = refw.size();
    refw.resize(base + (size_t)rows * cols);
    std::vector<uint8_t> blob((size_t)rows * nblk * 208);
    std::vector<float> seg(256);
    for (int r = 0; r < rows; r++) {
        uint8_t* rs = raw.data() + (size_t)r * nblk * 210;
        for (int b = 0; b < nblk; b++) {
            uint16_t d = float_to_half(rndpos() * 0.01f);
            memcpy(rs + (size_t)b * 210 + 208, &d, 2);  // dequant reads it there
            memcpy(blob.data() + ((size_t)r * nblk + b) * 208, rs + (size_t)b * 210, 208);
            ds[(size_t)r * nblk + b] = d;
            dequant_blocks(14, rs + (size_t)b * 210, 256, seg.data());
            memcpy(refw.data() + base + (size_t)r * cols + (size_t)b * 256, seg.data(), 256 * 4);
        }
    }
    wr(wq, wb, blob.data(), blob.size());
    wr(ws, sb, ds.data(), ds.size() * 2);
}

// Q8_0 SoA repack: rows*cols int8 to wq, f16 scales (1 per 32 values) to ws.
void H::put_q8(int rows, int cols, std::vector<float>& refw, uint64_t wb, uint64_t sb) {
    std::vector<float> xr(cols);
    std::vector<int8_t> dq(cols);
    std::vector<uint16_t> alls((size_t)rows * (cols / 32));
    size_t base = refw.size();
    refw.resize(base + (size_t)rows * cols);
    std::vector<int8_t> allq((size_t)rows * cols);
    for (int r = 0; r < rows; r++) {
        for (int i = 0; i < cols; i++) xr[i] = rndf();
        uint16_t* ds = alls.data() + (size_t)r * (cols / 32);
        quantize_row_q8(xr.data(), cols, dq.data(), ds);
        memcpy(allq.data() + (size_t)r * cols, dq.data(), cols);
        for (int i = 0; i < cols; i++)
            refw[base + (size_t)r * cols + i] = half_to_float(ds[i / 32]) * (float)dq[i];
    }
    wr(wq, wb, allq.data(), allq.size());
    wr(ws, sb, alls.data(), alls.size() * 2);
}

// CPU mirror of quantize_q8_0.comp output (that exactness is asserted as its
// own case c_quantize; engine repack/feed paths rely on it being bit-equal).
void H::feed_act_q8(const std::vector<float>& x, std::vector<double>& xq) {
    const int n = (int)x.size();
    set_act(A_X, x.data(), n);
    std::vector<int8_t> dq(n);
    std::vector<uint16_t> ds(n / 32);
    quantize_row_q8(x.data(), n, dq.data(), ds.data());
    wr(aq, 0, dq.data(), n);
    wr(asc, 0, ds.data(), ds.size() * 2);
    std::vector<int32_t> asm_(n / 16);
    for (int b = 0; b < n / 16; b++) {
        int s = 0;
        for (int i = 0; i < 16; i++) s += dq[b * 16 + i];
        asm_[b] = s;
    }
    wr(asum, 0, asm_.data(), asm_.size() * 4);
    xq.resize(n);
    for (int i = 0; i < n; i++) xq[i] = (double)half_to_float(ds[i / 32]) * dq[i];
}

void ref_matvec(const float* refw, int rows, int cols, const float* x, double* y) {
    for (int r = 0; r < rows; r++) {
        double acc = 0;
        const float* w = refw + (size_t)r * cols;
        for (int k = 0; k < cols; k++) acc += (double)w[k] * (double)x[k];
        y[r] = acc;
    }
}

void H::run_all(const std::vector<Case>& cases, const char* filter) {
    for (const Case& c : cases) {
        if (filter && !strstr(c.name, filter)) continue;
        zero();
        rs = 0x9E3779B97F4A7C15ull;  // deterministic per case
        bool ok = false;
        try {
            ok = c.fn(*this);
        } catch (const std::exception& ex) {
            printf("{\"m\":\"vk.%s\",\"err\":\"%s\"}\n", c.name, ex.what());
            nfail++;
            ntotal++;
            continue;
        }
        if (!ok) nfail++;
    }
}

}  // namespace aul
