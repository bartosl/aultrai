// VK component microtests (docs/ENGINEERING.md sec.5, tier "vk"). Runs each
// compute kernel through the REAL production plumbing - VkCtx init, embedded
// SPIR-V via make_pipeline, the fixed 32-binding descriptor set via bind_all,
// PC push constants, vkCmdDispatch - but with small synthetic buffers instead
// of a 20 GB engine: no GGUF, no repack, no KV allocation. Correctness vs a
// CPU reference dequant/dot; speed via timed dispatch loops (production
// barriers on); memory = allocated device bytes + process RSS.
// See tests/vk/vk_main.cpp for the runner, tests/run_vk.ps1 for baselines.
#pragma once
#define NOMINMAX
#include <windows.h>
#include "vk/vk_ctx.h"
#include "model/internal.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace aul {

// roles inside the shared act_ arena (float units) - mirrors Engine act_off_.
// Spacing must hold production-scale fixtures (M=128 tokens x cols=2048 =
// 262144 floats), hence 1M-float slots.
enum {
    A_X = 0,             // residual stream rows
    A_XB = 1u << 20,     // rmsnorm output rows
    A_Q = 2u << 20,      // q rows
    A_K = 3u << 20,      // k rows
    A_V = 4u << 20,      // v rows
    A_ATT = 5u << 20,    // attention output
    A_G = 6u << 20,      // gate scalar rows (attn gate / shexp gate)
    A_ML = 7u << 20,     // gate rows (mlp / swiglu in-place)
    A_UP = 8u << 20,     // up rows
    A_OUT = 9u << 20,    // ffn down output rows
    A_RES = 10u << 20,   // residual source rows (rms_q8 flags test)
    A_LOGITS = 11u << 20,
    A_TMP = 12u << 20,   // scratch (moe slot parts etc; GU-scale out = 2M floats here)
    A_BIG = 16u << 20,   // DN-scale arm activations (M*K x n_ff_exp = 2M floats)
    A_DNOUT = 19u << 20, // DN-scale arm output (M*K x n_embd = 8M floats)
    A_SSMX = 28u << 20,  // ssm_scan conv-out [ntok, 2*nk*hd + heads*hd] ~4.2M floats
    A_SSMO = 34u << 20,  // ssm_scan output [ntok, heads*hd]
    A_SSMAB = 37u << 20, // ssm_scan gates [ntok, 2*heads]
};

struct Case {
    const char* name;
    bool (*fn)(struct H&);
};

// Self-registration for kernel cases. A new tests/vk/vk_cases_*.cpp file only
// needs a case function plus VK_REGISTER_CASE("name", fn); build_vk.bat globs
// the file and vk_main.cpp runs registered_cases() after the legacy families.
// The registry is a function-local static, so static-init order across
// translation units is safe.
void register_case(const char* name, bool (*fn)(struct H&));
const std::vector<Case>& registered_cases();

struct CaseRegistrar {
    CaseRegistrar(const char* name, bool (*fn)(struct H&)) {
        register_case(name, fn);
    }
};

struct H {
    VkCtx vk;
    // binding mirrors: wq ws wf act aq asc dyn kc vc | 15x wq | asum sst scv
    // iq3g iq3t wsc af16 wscr
    GpuBuffer act, wq, ws, wf, aq, asc, asum, dyn, kc, vc, sst, scv, wsc, af16, wscr, one;
    std::map<std::string, VkPipeline> pipes;
    double overhead_ns = 0;
    size_t nfail = 0, ntotal = 0;
    int iters = 20;

    void setup();
    void shutdown();
    VkPipeline pipe(const char* name);

    // ---- raw buffer access (host-mapped) ----
    void wr(GpuBuffer& b, size_t byteOff, const void* src, size_t n) {
        memcpy((char*)b.ptr + byteOff, src, n);
        vk.flush(b);
    }
    void rd(GpuBuffer& b, size_t byteOff, void* dst, size_t n) {
        vk.invalidate(b);
        memcpy(dst, (char*)b.ptr + byteOff, n);
    }
    float* actF(uint32_t off) { return (float*)act.ptr + off; }
    void set_act(uint32_t off, const float* v, size_t n) { wr(act, (size_t)off * 4, v, n * 4); }
    std::vector<float> get_act(uint32_t off, size_t n) {
        std::vector<float> v(n);
        rd(act, (size_t)off * 4, v.data(), n * 4);
        return v;
    }
    uint32_t* dynU(uint32_t i = 0) { return (uint32_t*)dyn.ptr + i; }

    void zero(size_t bytes = 0);  // wipe + flush all mirrors (case isolation)

    // ---- dispatch ----
    void dispatch(VkPipeline p, uint32_t gx, uint32_t gy, uint32_t gz, const PC& pc);
    // one cmd buffer, `iters` dispatches separated by vk.barrier (= production),
    // returns ns/dispatch minus measured empty-submit overhead
    double bench(VkPipeline p, uint32_t gx, uint32_t gy, uint32_t gz, const PC& pc, int iters);

    // ---- verification ----
    bool cmp(const char* who, const float* got, const double* ref, size_t n,
             double tolrel, double tolabs);
    bool cmp_f(const char* who, const float* got, const float* ref, size_t n,
               double tolrel, double tolabs) {
        std::vector<double> d(n);
        for (size_t i = 0; i < n; i++) d[i] = (double)ref[i];
        return cmp(who, got, d.data(), n, tolrel, tolabs);
    }
    bool cmp_exact(const char* who, const void* got, const void* ref, size_t bytes);

    // report one row; ok==false counts a suite failure
    void report(const char* name, bool ok, double ns, double bytes_moved);

    // ---- deterministic random ----
    uint64_t rs = 0x9E3779B97F4A7C15ull;
    uint32_t rnd() { return (uint32_t)(xorshift64(rs) >> 32); }
    float rndf() { return ((float)(int(rnd() % 2000001) - 1000000)) / 1000000.0f; }
    float rndpos() { return 0.1f + ((float)(rnd() % 100000)) / 100000.0f; }
    static uint32_t float2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

    // ---- synthetic matrices (native GGUF block bytes -> repacked wq blob) ----
    // write rows*cols/256*rowbytes at wq byte offset wb (64K default) and the
    // SoA scales at ws byte offset sb (0); APPEND the exact dequantized float
    // weights (row-major, cols per row) to refw (refw.resize is caller's job).
    void put_q4k(int rows, int cols, std::vector<float>& refw, uint64_t wb = 0);
    void put_q6k(int rows, int cols, std::vector<float>& refw, uint64_t wb = 0,
                 uint64_t sb = 0);
    void put_q8(int rows, int cols, std::vector<float>& refw, uint64_t wb = 0,
               uint64_t sb = 0);  // SoA repacked q8
    // CPU-side activation quantization feed (aq/asc/asum = exact bytes the
    // quantize_q8_0 case proves the GPU kernel writes); also returns the
    // DEQUANTIZED activations (ds*aq8) used as the double-dot reference.
    void feed_act_q8(const std::vector<float>& x, std::vector<double>& xq);

    void run_all(const std::vector<Case>& cases, const char* filter);
};

// GLSL-named bit helpers so the CPU mirrors read like the kernels
static inline uint32_t uint_bits(float v) { uint32_t u; memcpy(&u, &v, 4); return u; }
static inline float uintBitsToFloat(uint32_t u) { float v; memcpy(&v, &u, 4); return v; }

// case families (separate translation units)
extern const std::vector<Case>& cases_elem();
extern const std::vector<Case>& cases_gemm();
extern const std::vector<Case>& cases_attn();
extern const std::vector<Case>& cases_ssm();

// dot-product CPU reference: y[r] = sum_k refw[r*cols+k] * x[k]
void ref_matvec(const float* refw, int rows, int cols, const float* x, double* y);

}  // namespace aul

// Self-registration macro. Usage (inside namespace aul or with a qualified fn):
//   VK_REGISTER_CASE("inkling_situ", c_inkling_situ);
#define VK_CONCAT_(a, b) a##b
#define VK_CONCAT(a, b) VK_CONCAT_(a, b)
#define VK_REGISTER_CASE(case_name, case_fn) \
    static ::aul::CaseRegistrar VK_CONCAT(vk_case_reg_, __COUNTER__)(case_name, case_fn)
