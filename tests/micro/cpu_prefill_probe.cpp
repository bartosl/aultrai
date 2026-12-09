// tests/micro/cpu_prefill_probe.cpp - can the CPU help prefill?
//
// Standalone probe (no engine, no GPU): AVX-512 Q4_K / Q6_K dot products on the
// real MiniCPM5 MoE expert shapes
//   gate/up: K=2048 (n_embd) -> N=512  (n_ff_exp)
//   down:    K=512  (n_ff_exp) -> N=2048 (n_embd)
// Q4_K is measured two ways: an integer VNNI dot with the engine's int8
// activations (`aq`/scale/sum), and a BF16 path that dequantizes the weight to
// bf16 on the fly and uses AVX512-BF16. Q6_K uses a signed 16-bit VNNI dot.
// Each kernel is checked against a scalar reference before timing; a mismatch
// exits non-zero, so this doubles as the micro test.
//
// Build: tests/micro/build_cpu_prefill_probe.bat
// Run:   build\micro\cpu_prefill_probe.exe
//
// Measured 2026-12-09 on the target Ryzen 9 7940HS (8C/16T, AVX512-VNNI+BF16,
// no FP16), MSVC 19.44, /arch:AVX512, median of 3 runs, weights L2-resident:
//   Q4_K int8 GEMV 8t : 54.8 GMAC/s gate/up, 54.3 down (~31 GB/s)
//   Q6_K int16 8t     : 56.8 / 61.0 GMAC/s
//   raw int8 VNNI 8t  : 311 GMAC/s (0.62 TFLOP/s) - kernel-independent ceiling
// The iGPU MoE runs at ~45 % of the 4.70 TFLOP/s f16 probe (~1058 GMAC/s), so a
// CPU slice can only take R_cpu/(R_cpu+1058) of the MoE. At the measured rate
// that is ~5 % of a 78 % MoE share => ~+4 % pp512, below the 8 % gate; reaching
// +8 % needs ~121 GMAC/s plus zero sync/contention. This probe is kept as the
// negative-result micro test; no AULTRAI_CPU_PREFILL path was shipped.
#define NOMINMAX
#include <windows.h>
#include <immintrin.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <thread>
#include <atomic>

// ---------------------------------------------------------------- fixtures --
static double now_ns() {
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart * 1e9 / (double)f.QuadPart;
}
static float h2f(uint16_t h) {
    __m128i x = _mm_cvtsi32_si128((int)h);
    return _mm_cvtss_f32(_mm_cvtph_ps(x));
}
static uint16_t f2h(float v) {
    __m128 s = _mm_set_ss(v);
    __m128i h = _mm_cvtps_ph(s, 0);
    return (uint16_t)_mm_extract_epi16(h, 0);
}
// f32 -> bf16 (round-to-nearest-even), the top half of the f32 bits.
static uint16_t f2bf(float v) {
    uint32_t b;
    memcpy(&b, &v, 4);
    const uint32_t r = b + 0x7FFFu + ((b >> 16) & 1u);
    return (uint16_t)(r >> 16);
}
static float bf2f(uint16_t b) {
    const uint32_t f = (uint32_t)b << 16;
    float out;
    memcpy(&out, &f, 4);
    return out;
}
static uint64_t g_rs = 0x9E3779B97F4A7C15ull;
static uint32_t rnd() {
    g_rs ^= g_rs << 13; g_rs ^= g_rs >> 7; g_rs ^= g_rs << 17;
    return (uint32_t)(g_rs >> 32);
}

// Q4_K GGUF superblock: 144 B / 256 values.
static void fill_q4k(uint8_t* p, size_t nblk) {
    for (size_t i = 0; i < nblk; i++) {
        uint8_t* b = p + i * 144;
        *(uint16_t*)b = f2h(0.002f + (rnd() % 97) * 0.0001f);
        *(uint16_t*)(b + 2) = f2h(0.001f + (rnd() % 53) * 0.0001f);
        for (int j = 0; j < 12; j++) b[4 + j] = (uint8_t)rnd();
        for (int j = 0; j < 128; j++) b[16 + j] = (uint8_t)rnd();
    }
}
// Q6_K GGUF superblock: 210 B / 256 values (native GGUF; engine repacks to 208
// + a sidecar scale array - same MAC/byte class, 2 B/block difference).
static void fill_q6k(uint8_t* p, size_t nblk) {
    for (size_t i = 0; i < nblk; i++) {
        uint8_t* b = p + i * 210;
        *(uint16_t*)b = f2h(0.002f + (rnd() % 97) * 0.0001f);
        for (int j = 0; j < 16; j++) b[2 + j] = (uint8_t)(rnd() % 255);
        for (int j = 0; j < 128; j++) b[18 + j] = (uint8_t)rnd();
        for (int j = 0; j < 64; j++) b[146 + j] = (uint8_t)rnd();
    }
}

struct Act {
    std::vector<int8_t> aq;      // quantized activation (engine `aq`)
    std::vector<float> asc;      // per-32 f16 scale widened
    std::vector<int32_t> asum;   // per-16 integer sum
    std::vector<uint16_t> abf;   // same values as bf16 (for the BF16 path)
    std::vector<float> af;
};
static void fill_act(Act& a, int K) {
    a.aq.resize(K); a.asc.assign(K / 32, 1.f); a.asum.assign(K / 16, 0);
    a.abf.resize(K); a.af.resize(K);
    for (int i = 0; i < K; i++) {
        int8_t v = (int8_t)((int)(rnd() % 255) - 127);
        a.aq[i] = v;
        a.af[i] = (float)v;
    }
    for (int b = 0; b < K / 32; b++) a.asc[b] = 0.02f + (rnd() % 31) * 0.002f;
    for (int b = 0; b < K / 16; b++) {
        int32_t s = 0;
        for (int j = 0; j < 16; j++) s += a.aq[b * 16 + j];
        a.asum[b] = s;
    }
    // BF16 path sees the same scaled activation the int8 path does.
    for (int i = 0; i < K; i++) a.abf[i] = f2bf((float)a.aq[i] * a.asc[i / 32]);
}

static void q4k_scale_min(const uint8_t* s, int j, int& d, int& m) {
    if (j < 4) { d = s[j] & 63; m = s[j + 4] & 63; }
    else { d = (s[j + 4] & 0x0F) | ((s[j - 4] >> 6) << 4);
           m = (s[j + 4] >> 4) | ((s[j] >> 6) << 4); }
}

// -------------------------------------------------------- scalar reference --
static float ref_q4k_int8(const uint8_t* row, int K, const Act& a) {
    const int nblk = K / 256;
    float acc = 0.f;
    for (int s = 0; s < nblk; s++) {
        const uint8_t* b = row + s * 144;
        const float d = h2f(*(const uint16_t*)b);
        const float dmin = h2f(*(const uint16_t*)(b + 2));
        const uint8_t* sc = b + 4;
        const uint8_t* qs = b + 16;
        const int v = s * 256;
        for (int g = 0; g < 4; g++)
            for (int half = 0; half < 2; half++) {
                int sc6, m6; q4k_scale_min(sc, 2 * g + half, sc6, m6);
                const float as = a.asc[(v + 64 * g + 32 * half) / 32];
                for (int i = 0; i < 32; i++) {
                    const uint8_t byte = qs[32 * g + i];
                    const int q = half ? (byte >> 4) : (byte & 0x0F);
                    const int idx = v + 64 * g + 32 * half + i;
                    const float w = d * sc6 * q - dmin * m6;
                    acc += w * as * (float)a.aq[idx];
                }
            }
    }
    return acc;
}
// Same math the BF16 kernel performs: round weight and activation to bf16,
// accumulate in f32. Isolates pair/index errors from bf16 rounding.
static float ref_q4k_bf16(const uint8_t* row, int K, const Act& a) {
    const int nblk = K / 256;
    float acc = 0.f;
    for (int s = 0; s < nblk; s++) {
        const uint8_t* b = row + s * 144;
        const float d = h2f(*(const uint16_t*)b);
        const float dmin = h2f(*(const uint16_t*)(b + 2));
        const uint8_t* sc = b + 4;
        const uint8_t* qs = b + 16;
        const int v = s * 256;
        for (int g = 0; g < 4; g++)
            for (int half = 0; half < 2; half++) {
                int sc6, m6; q4k_scale_min(sc, 2 * g + half, sc6, m6);
                for (int i = 0; i < 32; i++) {
                    const uint8_t byte = qs[32 * g + i];
                    const int q = half ? (byte >> 4) : (byte & 0x0F);
                    const int idx = v + 64 * g + 32 * half + i;
                    const float w = bf2f(f2bf(d * sc6 * q - dmin * m6));
                    acc += w * bf2f(a.abf[idx]);
                }
            }
    }
    return acc;
}
static float ref_q6k_int16(const uint8_t* row, int K, const Act& a) {
    const int nblk = K / 256;
    float acc = 0.f;
    for (int s = 0; s < nblk; s++) {
        const uint8_t* b = row + s * 210;
        const float d = h2f(*(const uint16_t*)b);
        const int8_t* sc = (const int8_t*)(b + 2);
        const uint8_t* ql = b + 18;
        const uint8_t* qh = b + 146;
        const int base = s * 256;
        for (int n = 0; n < 2; n++) {
            const uint8_t* qlh = ql + n * 64;
            const uint8_t* qhh = qh + n * 32;
            const int8_t* sch = sc + n * 8;
            for (int l0 = 0; l0 < 32; l0 += 16) {
                const int is = l0 / 16;
                for (int i = 0; i < 16; i++) {
                    const int l = l0 + i;
                    const int q1 = (int)((qlh[l] & 0xF) | ((qhh[l] & 3) << 4)) - 32;
                    const int q2 = (int)((qlh[32 + l] & 0xF) | (((qhh[l] >> 2) & 3) << 4)) - 32;
                    const int q3 = (int)((qlh[l] >> 4) | (((qhh[l] >> 4) & 3) << 4)) - 32;
                    const int q4 = (int)((qlh[32 + l] >> 4) | (((qhh[l] >> 6) & 3) << 4)) - 32;
                    const int o = base + n * 128 + l;
                    acc += d * sch[is + 0] * q1 * (float)a.aq[o + 0];
                    acc += d * sch[is + 2] * q2 * (float)a.aq[o + 32];
                    acc += d * sch[is + 4] * q3 * (float)a.aq[o + 64];
                    acc += d * sch[is + 6] * q4 * (float)a.aq[o + 96];
                }
            }
        }
    }
    return acc;
}

// ---------------------------------------------------------------- kernels ---
static inline float hsum256(__m256 v) {
    __m128 t = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    t = _mm_hadd_ps(t, t); t = _mm_hadd_ps(t, t);
    return _mm_cvtss_f32(t);
}
static inline float hsum512(__m512 v) {
    __m256 s = _mm256_add_ps(_mm512_castps512_ps256(v), _mm512_extractf32x8_ps(v, 1));
    return hsum256(s);
}

// Q4_K x int8 activation, AVX512-VNNI (unsigned weight * signed activation).
// Four independent float accumulators so the fmadd latency is hidden and the
// measurement is throughput-, not dependency-bound.
static float q4k_row_int8(const uint8_t* row, int K, const Act& a) {
    const int nblk = K / 256;
    __m256 acc0 = _mm256_setzero_ps(), acc1 = acc0, acc2 = acc0, acc3 = acc0;
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
    const __m256i mF = _mm256_set1_epi8(0x0F);
    for (int s = 0; s < nblk; s++) {
        const uint8_t* b = row + s * 144;
        const float d = h2f(*(const uint16_t*)b);
        const float dmin = h2f(*(const uint16_t*)(b + 2));
        const uint8_t* sc = b + 4;
        const uint8_t* qs = b + 16;
        const int v = s * 256;
        auto grp = [&](__m256i qb, int g, int half, __m256& accv, float& accs) {
            int sc6, m6; q4k_scale_min(sc, 2 * g + half, sc6, m6);
            const __m256i w = half ? _mm256_and_si256(_mm256_srli_epi16(qb, 4), mF)
                                   : _mm256_and_si256(qb, mF);
            const int idx = v + 64 * g + 32 * half;
            const __m256i av = _mm256_loadu_si256((const __m256i*)(a.aq.data() + idx));
            const __m256i dot = _mm256_dpbusd_epi32(_mm256_setzero_si256(), w, av);
            const float as = a.asc[idx / 32];
            accv = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), _mm256_set1_ps(d * sc6 * as), accv);
            const int b16 = idx / 16;
            accs -= dmin * (float)m6 * as * (float)(a.asum[b16] + a.asum[b16 + 1]);
        };
        for (int g = 0; g < 4; g++) {
            const __m256i qb = _mm256_loadu_si256((const __m256i*)(qs + 32 * g));
            if (g & 1) { grp(qb, g, 0, acc2, s2); grp(qb, g, 1, acc3, s3); }
            else       { grp(qb, g, 0, acc0, s0); grp(qb, g, 1, acc1, s1); }
        }
    }
    const __m256 t = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    return hsum256(t) + (s0 + s1) + (s2 + s3);
}

// Q4_K -> bf16 dequant on the fly, AVX512-BF16 dot. Four accumulators again.
static float q4k_row_bf16(const uint8_t* row, int K, const Act& a) {
    const int nblk = K / 256;
    __m512 acc0 = _mm512_setzero_ps(), acc1 = acc0, acc2 = acc0, acc3 = acc0;
    const __m256i mF = _mm256_set1_epi8(0x0F);
    for (int s = 0; s < nblk; s++) {
        const uint8_t* b = row + s * 144;
        const float d = h2f(*(const uint16_t*)b);
        const float dmin = h2f(*(const uint16_t*)(b + 2));
        const uint8_t* sc = b + 4;
        const uint8_t* qs = b + 16;
        const int v = s * 256;
        auto grp = [&](__m256i qb, int g, int half, __m512& accv) {
            int sc6, m6; q4k_scale_min(sc, 2 * g + half, sc6, m6);
            const __m256i w = half ? _mm256_and_si256(_mm256_srli_epi16(qb, 4), mF)
                                   : _mm256_and_si256(qb, mF);
            const __m128i lo = _mm256_castsi256_si128(w);
            const __m128i hi = _mm256_extracti128_si256(w, 1);
            const __m512 coef = _mm512_set1_ps(d * (float)sc6);
            const __m512 mn = _mm512_set1_ps(dmin * (float)m6);
            const __m512 f0 = _mm512_fmsub_ps(
                _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(lo)), coef, mn);
            const __m512 f1 = _mm512_fmsub_ps(
                _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(hi)), coef, mn);
            __m256bh b0 = _mm512_cvtneps_pbh(f0);
            __m256bh b1 = _mm512_cvtneps_pbh(f1);
            __m512i wb = _mm512_inserti64x4(
                _mm512_castsi256_si512((__m256i)b0), (__m256i)b1, 1);
            const int idx = v + 64 * g + 32 * half;
            __m512bh av = (__m512bh)_mm512_loadu_si512((const void*)(a.abf.data() + idx));
            accv = _mm512_dpbf16_ps(accv, (__m512bh)wb, av);
        };
        for (int g = 0; g < 4; g++) {
            const __m256i qb = _mm256_loadu_si256((const __m256i*)(qs + 32 * g));
            if (g & 1) { grp(qb, g, 0, acc2); grp(qb, g, 1, acc3); }
            else       { grp(qb, g, 0, acc0); grp(qb, g, 1, acc1); }
        }
    }
    return hsum512(_mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3)));
}

// Q6_K x int8 activation, signed 16-bit VNNI (dpwssd). Four accumulators.
static float q6k_row_int16(const uint8_t* row, int K, const Act& a) {
    const int nblk = K / 256;
    __m256 acc0 = _mm256_setzero_ps(), acc1 = acc0, acc2 = acc0, acc3 = acc0;
    const __m128i mF = _mm_set1_epi8(0x0F);
    const __m128i m3 = _mm_set1_epi8(0x03);
    const __m128i sub32 = _mm_set1_epi8(32);
    for (int s = 0; s < nblk; s++) {
        const uint8_t* b = row + s * 210;
        const float d = h2f(*(const uint16_t*)b);
        const int8_t* sc = (const int8_t*)(b + 2);
        const uint8_t* ql = b + 18;
        const uint8_t* qh = b + 146;
        const int base = s * 256;
        for (int n = 0; n < 2; n++) {
            const uint8_t* qlh = ql + n * 64;
            const uint8_t* qhh = qh + n * 32;
            const int8_t* sch = sc + n * 8;
            for (int l0 = 0; l0 < 32; l0 += 16) {
                const __m128i ql0 = _mm_loadu_si128((const __m128i*)(qlh + l0));
                const __m128i ql1 = _mm_loadu_si128((const __m128i*)(qlh + 32 + l0));
                const __m128i qh0 = _mm_loadu_si128((const __m128i*)(qhh + l0));
                __m128i q1 = _mm_or_si128(_mm_and_si128(ql0, mF),
                             _mm_slli_epi16(_mm_and_si128(qh0, m3), 4));
                __m128i q2 = _mm_or_si128(_mm_and_si128(ql1, mF),
                             _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh0, 2), m3), 4));
                __m128i q3 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql0, 4), mF),
                             _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh0, 4), m3), 4));
                __m128i q4 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql1, 4), mF),
                             _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh0, 6), m3), 4));
                q1 = _mm_sub_epi8(q1, sub32); q2 = _mm_sub_epi8(q2, sub32);
                q3 = _mm_sub_epi8(q3, sub32); q4 = _mm_sub_epi8(q4, sub32);
                const int is = l0 / 16;
                const int o = base + n * 128 + l0;
                const int off[4] = {0, 32, 64, 96};
                __m128i qq[4] = {q1, q2, q3, q4};
                __m256* ac[4] = {&acc0, &acc1, &acc2, &acc3};
                for (int k = 0; k < 4; k++) {
                    __m256i qw = _mm256_cvtepi8_epi16(qq[k]);
                    __m256i aw = _mm256_cvtepi8_epi16(
                        _mm_loadu_si128((const __m128i*)(a.aq.data() + o + off[k])));
                    __m256i dot = _mm256_dpwssd_epi32(_mm256_setzero_si256(), qw, aw);
                    const float scale = d * (float)sch[is + 2 * k];
                    *ac[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), _mm256_set1_ps(scale), *ac[k]);
                }
            }
        }
    }
    const __m256 t = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    return hsum256(t);
}

// --------------------------------------------------------------- harness ----
static std::atomic<double> g_sink{0.0};

template <class F>
static double bench_st(F fn, const uint8_t* w, int N, int K, int rowbytes,
                       const Act& a, int reps) {
    float s = 0;
    const double t0 = now_ns();
    for (int it = 0; it < reps; it++)
        for (int r = 0; r < N; r++) s += fn(w + (size_t)r * rowbytes, K, a);
    const double ns = now_ns() - t0;
    g_sink += s;
    return ns;
}
template <class F>
static double bench_mt(F fn, const uint8_t* w, int N, int K, int rowbytes,
                       const Act& a, int reps, int nthreads) {
    const double t0 = now_ns();
    std::vector<std::thread> th;
    const int chunk = (N + nthreads - 1) / nthreads;
    for (int t = 0; t < nthreads; t++) {
        const int r0 = t * chunk, r1 = (r0 + chunk < N) ? r0 + chunk : N;
        th.emplace_back([&, r0, r1]() {
            float s = 0;
            for (int it = 0; it < reps; it++)
                for (int r = r0; r < r1; r++) s += fn(w + (size_t)r * rowbytes, K, a);
            g_sink += s;
        });
    }
    for (auto& x : th) x.join();
    return now_ns() - t0;
}

// Raw 8-bit VNNI throughput: the compute ceiling any Q4_K kernel is bounded by.
static double bench_vnni_peak(int K, int rows_per_thread, int reps, int nthreads) {
    std::vector<uint8_t> w((size_t)rows_per_thread * nthreads * K);
    for (auto& b : w) b = (uint8_t)(rnd() & 0x0F);
    std::vector<int8_t> aq(K);
    for (auto& v : aq) v = (int8_t)((int)(rnd() % 255) - 127);
    std::atomic<long long> sink{0};
    const double t0 = now_ns();
    std::vector<std::thread> th;
    for (int t = 0; t < nthreads; t++) {
        th.emplace_back([&, t]() {
            __m512i acc = _mm512_setzero_si512();
            for (int it = 0; it < reps; it++)
                for (int r = 0; r < rows_per_thread; r++) {
                    const uint8_t* p = w.data() + ((size_t)t * rows_per_thread + r) * K;
                    __m512i s = _mm512_setzero_si512();
                    for (int k = 0; k < K; k += 64) {
                        __m512i wv = _mm512_loadu_si512((const void*)(p + k));
                        __m512i av = _mm512_loadu_si512((const void*)(aq.data() + k));
                        s = _mm512_dpbusd_epi32(s, wv, av);
                    }
                    acc = _mm512_add_epi32(acc, s);
                }
            sink += _mm512_reduce_add_epi32(acc);
        });
    }
    for (auto& x : th) x.join();
    const double ns = now_ns() - t0;
    g_sink += (double)sink.load();
    return ns;
}

static void report(const char* name, int K, int N, double ns, int reps, double bytes_per_row) {
    const double macs = (double)K * (double)N * (double)reps;
    const double gmacs = macs / (ns * 1e-9) / 1e9;
    const double gbs = bytes_per_row * (double)N * (double)reps / (ns * 1e-9) / 1e9;
    printf("%-14s K=%-5d N=%-5d  %7.2f GMAC/s  %6.2f GB/s  (%.3f ms)\n",
           name, K, N, gmacs, gbs, ns / 1e6);
    fflush(stdout);
}

// Validate each kernel on a small matrix before trusting the timing.
static bool selfcheck() {
    const int K = 512, N = 8;
    std::vector<uint8_t> q4((size_t)N * (K / 256) * 144);
    std::vector<uint8_t> q6((size_t)N * (K / 256) * 210);
    fill_q4k(q4.data(), q4.size() / 144);
    fill_q6k(q6.data(), q6.size() / 210);
    Act a; fill_act(a, K);
    bool ok = true;
    for (int r = 0; r < N; r++) {
        const uint8_t* r4 = q4.data() + (size_t)r * (K / 256) * 144;
        const uint8_t* r6 = q6.data() + (size_t)r * (K / 256) * 210;
        const float ref4 = ref_q4k_int8(r4, K, a);
        const float got4 = q4k_row_int8(r4, K, a);
        const float ref4b = ref_q4k_bf16(r4, K, a);
        const float got4b = q4k_row_bf16(r4, K, a);
        const float ref6 = ref_q6k_int16(r6, K, a);
        const float got6 = q6k_row_int16(r6, K, a);
        auto close = [](float x, float y, float rel) {
            const float den = fmaxf(1.f, fabsf(x) + fabsf(y));
            return fabsf(x - y) / den <= rel;
        };
        if (!close(ref4, got4, 2e-3f)) { printf("FAIL q4k_int8 r=%d ref=%.5f got=%.5f\n", r, ref4, got4); ok = false; }
        if (!close(ref4b, got4b, 2e-3f)) { printf("FAIL q4k_bf16 r=%d ref=%.5f got=%.5f\n", r, ref4b, got4b); ok = false; }
        if (!close(ref6, got6, 2e-3f)) { printf("FAIL q6k_int16 r=%d ref=%.5f got=%.5f\n", r, ref6, got6); ok = false; }
    }
    printf("selfcheck: %s\n", ok ? "PASS" : "FAIL");
    fflush(stdout);
    return ok;
}

int main() {
    if (!selfcheck()) return 1;

    struct Shape { int K, N; const char* tag; };
    const Shape shapes[2] = {{2048, 512, "gate/up"}, {512, 2048, "down"}};
    const int TH = 8;

    for (const auto& sh : shapes) {
        const int K = sh.K, N = sh.N;
        const int rb4 = (K / 256) * 144;
        const int rb6 = (K / 256) * 210;
        std::vector<uint8_t> q4((size_t)N * rb4);
        std::vector<uint8_t> q6((size_t)N * rb6);
        fill_q4k(q4.data(), q4.size() / 144);
        fill_q6k(q6.data(), q6.size() / 210);
        Act a; fill_act(a, K);

        printf("-- %s  K=%d N=%d  (weight %.2f MB Q4K / %.2f MB Q6K) --\n",
               sh.tag, K, N, N * (double)rb4 / 1e6, N * (double)rb6 / 1e6);
        // reps tuned so each block runs a few ms, keeping the probe short.
        const int reps1 = 120, repsT = 400;
        report("q4k_int8_st", K, N, bench_st(q4k_row_int8, q4.data(), N, K, rb4, a, reps1), reps1, rb4);
        report("q4k_bf16_st", K, N, bench_st(q4k_row_bf16, q4.data(), N, K, rb4, a, reps1), reps1, rb4);
        report("q6k_int16_st", K, N, bench_st(q6k_row_int16, q6.data(), N, K, rb6, a, reps1), reps1, rb6);
        report("q4k_int8_8t", K, N, bench_mt(q4k_row_int8, q4.data(), N, K, rb4, a, repsT, TH), repsT, rb4);
        report("q4k_bf16_8t", K, N, bench_mt(q4k_row_bf16, q4.data(), N, K, rb4, a, repsT, TH), repsT, rb4);
        report("q6k_int16_8t", K, N, bench_mt(q6k_row_int16, q6.data(), N, K, rb6, a, repsT, TH), repsT, rb6);
        printf("\n");
    }
    printf("sink=%.3f\n", g_sink.load());
    // Pure VNNI ceiling (weights L1-resident, no dequant bookkeeping).
    for (int nt : {1, 8}) {
        const int K = 2048, rpt = 8, reps = 2000;
        double ns = bench_vnni_peak(K, rpt, reps, nt);
        double macs = (double)K * rpt * reps * nt;
        printf("int8_vnni_peak  K=%d  %dt  %7.2f GMAC/s  (%.3f ms)\n",
               K, nt, macs / (ns * 1e-9) / 1e9, ns / 1e6);
    }
    return 0;
}
