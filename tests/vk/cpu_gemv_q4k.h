// CPU Q4_K GEMV prototype for the CPU+GPU split (AVX2).
//
// Weights use the GGUF native Q4_K superblock (144 B / 256 values), i.e. the
// exact bytes the GPU kernel reads, so a split only has to divide output rows.
// Activations use the engine's quantized form (int8 `aq`, f16 scale per 32,
// int32 sum per 16 values) - the same bytes the GPU kernel consumes, so both
// sides compute the same dequantized dot product.
//
// The accumulation stays in vectors: one f32x8 accumulator for the whole row
// (no per-block horizontal adds), so the loop is load/FMA bound.
#pragma once
#include <cstdint>
#include <immintrin.h>

namespace aul {

static inline void q4k_scale_min(const uint8_t* s, int j, int& d, int& m) {
    if (j < 4) {
        d = s[j] & 63;
        m = s[j + 4] & 63;
    } else {
        d = (s[j + 4] & 0x0F) | ((s[j - 4] >> 6) << 4);
        m = (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
    }
}

// 32 values of one Q4_K sub-block (16 quads from two 16-byte groups)
static inline __m256i q4k_dot32(const uint8_t* q, const int8_t* a, bool high,
                                __m256i ones) {
    const __m128i mask = _mm_set1_epi8(0x0F);
    __m128i q0 = _mm_loadu_si128((const __m128i*)q);
    __m128i q1 = _mm_loadu_si128((const __m128i*)(q + 16));
    if (high) {
        q0 = _mm_and_si128(_mm_srli_epi16(q0, 4), mask);
        q1 = _mm_and_si128(_mm_srli_epi16(q1, 4), mask);
    } else {
        q0 = _mm_and_si128(q0, mask);
        q1 = _mm_and_si128(q1, mask);
    }
    __m256i a0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)a));
    __m256i a1 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(a + 16)));
    __m256i d0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_cvtepu8_epi16(q0), a0), ones);
    __m256i d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_cvtepu8_epi16(q1), a1), ones);
    return _mm256_add_epi32(d0, d1);   // 8 lanes, 4 values each
}

// One output row: out[r] = sum_k w[r,k] * x[k] with x dequantized from q8.
static inline float q4k_row(const uint8_t* blk, int cols, const int8_t* aq,
                            const uint16_t* asc, const int32_t* asum) {
    const int sb_row = cols / 256;
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 accv = _mm256_setzero_ps();
    float accs = 0.f;
    for (int s = 0; s < sb_row; s++) {
        const uint8_t* b = blk + (size_t)s * 144;
        const float d = half_to_float(*(const uint16_t*)b);
        const float dmin = half_to_float(*(const uint16_t*)(b + 2));
        const uint8_t* sc = b + 4;
        const uint8_t* qs = b + 16;
        const int v = s * 256;
        const int8_t* a = aq + v;
        for (int g = 0; g < 4; g++) {
            const uint8_t* q = qs + 32 * g;
            const int8_t* al = a + 64 * g;
            for (int half = 0; half < 2; half++) {
                int sc6, m6;
                q4k_scale_min(sc, 2 * g + half, sc6, m6);
                const int8_t* aa = al + 32 * half;
                const float ascale = half_to_float(asc[v / 32 + 2 * g + half]);
                const float coef = d * (float)sc6 * ascale;
                __m256i dot = q4k_dot32(q, aa, half != 0, ones);
                accv = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), _mm256_set1_ps(coef), accv);
                const int base16 = (v + 64 * g + 32 * half) / 16;
                const int sum32 = asum[base16] + asum[base16 + 1];
                accs -= dmin * (float)m6 * ascale * (float)sum32;
            }
        }
    }
    __m128 t = _mm_add_ps(_mm256_castps256_ps128(accv), _mm256_extractf128_ps(accv, 1));
    t = _mm_hadd_ps(t, t);
    t = _mm_hadd_ps(t, t);
    return _mm_cvtss_f32(t) + accs;
}

// rows [r0,r1) of a Q4_K matrix -> out[r0..r1)
static inline void q4k_gemv_rows(const uint8_t* w, int cols, int r0, int r1,
                                 const int8_t* aq, const uint16_t* asc,
                                 const int32_t* asum, float* out) {
    const size_t row_bytes = (size_t)(cols / 256) * 144;
    for (int r = r0; r < r1; r++)
        out[r] = q4k_row(w + (size_t)r * row_bytes, cols, aq, asc, asum);
}

}  // namespace aul
