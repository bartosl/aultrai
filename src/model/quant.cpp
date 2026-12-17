// Quantization codecs: half float, dequant of all native formats,
// activation quantizers. Pure CPU, unit-tested (tests/test_quant.cpp).
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include "model.h"
#include "model/internal.h"
#include "vk/iq3s_grid.h"
#include "vk/iq3xxs_tables.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace aul {
// IQ4_NL / IQ4_XS 4-bit codebook (IQ4_NL kvalues)
static const int8_t kIq4nl[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};

float half_to_float(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 127 - 15 + 1;
            while (!(mant & 0x400u)) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3FFu;
            f = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &f, 4);
    return out;
}

uint64_t xorshift64(uint64_t& s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

uint16_t float_to_half(float v) {
    uint32_t f;
    memcpy(&f, &v, 4);
    const uint32_t sign = (f >> 16) & 0x8000u;
    const uint32_t absf = f & 0x7FFFFFFFu;
    if (absf >= 0x7F800000u) // inf / nan
        return (uint16_t)(sign | 0x7C00u | (absf > 0x7F800000u ? 0x200u : 0u));
    int32_t exp = (int32_t)(absf >> 23) - 127 + 15;
    uint32_t mant = absf & 0x7FFFFFu;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u); // overflow -> inf
    if (exp <= 0) {
        // f16 subnormal: the old version flushed these to zero, which silently
        // zeroed every 32-weight block whose Q8 scale was below 6.1e-5
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        const uint32_t shift = (uint32_t)(14 - exp);
        uint32_t m = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (m & 1u))) m++;
        return (uint16_t)(sign | m);
    }
    uint32_t m = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
        if (++m == 0x400u) {
            m = 0;
            if (++exp >= 31) return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | m);
}

// ---- GGUF dequantization (only the block formats we may meet in the wild) ----
void k_scale_min(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

// The engine is self-contained: there is no external dequantizer.
// Callers get false and either use a native codec or skip the optional probe.
bool dll_dequant(int, const uint8_t*, int, float*) { return false; }

// Native (repacked) formats: bytes per 256-value block, fmt code, and uvec4 stride.
uint32_t native_row_bytes(uint32_t type) {
    switch (type) {
        case 10: return 96;  // Q2_K   (84 B pad)
        case 11: return 112; // Q3_K   (110 B padded to 16 B)
        case 12: return 144; // Q4_K
        case 14: return 208; // Q6_K   (210 B -> ql|qh|scales, d in the scale array)
        case 13: return 176; // Q5_K
        case 16: return 80;  // IQ2_XXS (66 B -> 8x8 B records + scales)
        case 17: return 96;  // IQ2_XS  (74 B -> 8x12 B records)
        case 19: return 64;  // IQ1_S   (50 B -> 8x8 B records)
        case 29: return 80;  // IQ1_M   (56 B -> scales + 8x8 B records)
        case 18: return 128; // IQ3_XXS (98 B -> 8x16 B records)
        case 21: return 128; // IQ3_S   (110 B -> 8x16 B records)
        case 22: return 96;  // IQ2_S   (82 B -> 8x12 B records)
        case 23: return 144; // IQ4_XS  (136 B -> 144)
        default: return 0;
    }
}
uint8_t native_fmt_of(uint32_t type) {
    switch (type) {
        case 10: return 10; case 19: return 11; case 29: return 12; case 12: return 1; case 13: return 2; case 18: return 6; case 21: return 3;
        case 22: return 9; case 23: return 5; case 16: return 7; case 17: return 8; case 14: return 4; case 11: return 13;
        default: return 0;
    }
}
uint32_t fmt_row_uvec(uint8_t fmt) {
    switch (fmt) {
        case 0: return 16; // Q8_0: 256 values = 256 B = 16 uvec4
        case 4: return 13;
        case 2: return 11;
        case 3: case 6: return 8;
        case 7: return 5; case 8: return 6;
        case 14: return 4; // compact IQ2_XXS: 64 B record block = 4 uvec4
        case 9: return 6;
        case 10: return 6;
        case 11: return 4;
        case 12: return 5;
        case 13: return 7; // Q3_K: 112 B = 7 uvec4
        default: return 9; // Q4_K / IQ4_XS
    }
}

// Dequantize `n` values of `type` from src into out (n is a block multiple).
void dequant_blocks(uint32_t type, const uint8_t* src, int n, float* out) {
    if (type == 0) { // F32
        memcpy(out, src, (size_t)n * 4);
        return;
    }
    if (type == 1) { // F16
        const uint16_t* h = (const uint16_t*)src;
        for (int i = 0; i < n; i++) out[i] = half_to_float(h[i]);
        return;
    }
    if (type == 30) { // BF16
        const uint16_t* h = (const uint16_t*)src;
        for (int i = 0; i < n; i++) {
            uint32_t w = (uint32_t)h[i] << 16;
            float f;
            memcpy(&f, &w, 4);
            out[i] = f;
        }
        return;
    }
    if (type == 8) { // Q8_0
        const int nb = n / 32;
        for (int b = 0; b < nb; b++) {
            const uint8_t* p = src + (size_t)b * 34;
            float d = half_to_float(*(const uint16_t*)p);
            const int8_t* q = (const int8_t*)(p + 2);
            for (int i = 0; i < 32; i++) out[b * 32 + i] = (float)q[i] * d;
        }
        return;
    }
    if (type == 2) { // Q4_0
        const int nb = n / 32;
        for (int b = 0; b < nb; b++) {
            const uint8_t* p = src + (size_t)b * 18;
            float d = half_to_float(*(const uint16_t*)p);
            for (int i = 0; i < 16; i++) {
                int lo = (p[2 + i] & 0x0F) - 8;
                int hi = (p[2 + i] >> 4) - 8;
                out[b * 32 + i] = (float)lo * d;
                out[b * 32 + i + 16] = (float)hi * d;
            }
        }
        return;
    }
    if (type == 6) { // Q5_0: 22 B = f16 d + qh[4] + qs[16]; (q - 16) * d
        const int nb = n / 32;
        for (int b = 0; b < nb; b++) {
            const uint8_t* p = src + (size_t)b * 22;
            const float d = half_to_float(*(const uint16_t*)p);
            uint32_t qh;
            memcpy(&qh, p + 2, 4);
            const uint8_t* qs = p + 6;
            float* y = out + b * 32;
            for (int i = 0; i < 16; i++) {
                const int lo = (int)(qs[i] & 0x0F) | (int)(((qh >> i) & 1u) << 4);
                const int hi = (int)(qs[i] >> 4) | (int)(((qh >> (i + 16)) & 1u) << 4);
                y[i] = (float)(lo - 16) * d;
                y[i + 16] = (float)(hi - 16) * d;
            }
        }
        return;
    }
    if (type == 7) { // Q5_1: 24 B = f16 d + f16 m + qh[4] + qs[16]; q * d + m
        const int nb = n / 32;
        for (int b = 0; b < nb; b++) {
            const uint8_t* p = src + (size_t)b * 24;
            const float d = half_to_float(*(const uint16_t*)p);
            const float m = half_to_float(*(const uint16_t*)(p + 2));
            uint32_t qh;
            memcpy(&qh, p + 4, 4);
            const uint8_t* qs = p + 8;
            float* y = out + b * 32;
            for (int i = 0; i < 16; i++) {
                const int lo = (int)(qs[i] & 0x0F) | (int)(((qh >> i) & 1u) << 4);
                const int hi = (int)(qs[i] >> 4) | (int)(((qh >> (i + 16)) & 1u) << 4);
                y[i] = (float)lo * d + m;
                y[i + 16] = (float)hi * d + m;
            }
        }
        return;
    }
    if (type == 10) { // Q2_K: 84 B = scales[16] + qs[64] + f16 d + f16 dmin
        const int nb = n / 256;
        for (int b = 0; b < nb; b++) {
            const uint8_t* p = src + (size_t)b * 84;
            const float d = half_to_float(*(const uint16_t*)(p + 80));
            const float dmin = half_to_float(*(const uint16_t*)(p + 82));
            const uint8_t* qs = p + 16;
            float* y = out + b * 256;
            int is = 0;
            for (int half = 0; half < 2; half++) {
                const uint8_t* q = qs + 32 * half;
                int shift = 0;
                for (int j = 0; j < 4; j++) {
                    uint8_t sc = p[is++];
                    float dl = d * (float)(sc & 0xF), ml = dmin * (float)(sc >> 4);
                    for (int l = 0; l < 16; l++)
                        y[half * 128 + j * 32 + l] = dl * (float)((q[l] >> shift) & 3) - ml;
                    sc = p[is++];
                    dl = d * (float)(sc & 0xF);
                    ml = dmin * (float)(sc >> 4);
                    for (int l = 0; l < 16; l++)
                        y[half * 128 + j * 32 + 16 + l] =
                            dl * (float)((q[16 + l] >> shift) & 3) - ml;
                    shift += 2;
                }
            }
        }
        return;
    }
    if (type == 11) { // Q3_K: 110 B = hmask[32] + qs[64] + scales[12] + f16 d
        const int nb = n / 256;
        for (int b = 0; b < nb; b++) {
            const uint8_t* p = src + (size_t)b * 110;
            const uint8_t* hm = p;
            const uint8_t* qs = p + 32;
            const uint8_t* sc = p + 96;
            const float d = half_to_float(*(const uint16_t*)(p + 108));
            uint32_t a0, a1, a2;
            memcpy(&a0, sc + 0, 4);
            memcpy(&a1, sc + 4, 4);
            memcpy(&a2, sc + 8, 4);
            const uint32_t km1 = 0x03030303u, km2 = 0x0F0F0F0Fu;
            const uint32_t sw[4] = {
                (a0 & km2) | (((a2 >> 0u) & km1) << 4u),
                (a1 & km2) | (((a2 >> 2u) & km1) << 4u),
                ((a0 >> 4u) & km2) | (((a2 >> 4u) & km1) << 4u),
                ((a1 >> 4u) & km2) | (((a2 >> 6u) & km1) << 4u),
            };
            float* y = out + b * 256;
            for (int s = 0; s < 16; s++) {
                const uint32_t word = sw[s / 4];
                const int scb = (int)((word >> ((s & 3) * 8)) & 0xFFu);
                const float dl = d * (float)(scb - 32);
                const uint8_t* q = qs + 32 * (s / 8) + 16 * (s & 1);
                const uint8_t* h = hm + 16 * (s & 1);
                const int shift = 2 * ((s & 7) / 2);
                const uint8_t hbit = (uint8_t)(1u << (((s & 7) / 2) + 4 * (s / 8)));
                float* yy = y + s * 16;
                for (int l = 0; l < 16; l++) {
                    const int q2 = (q[l] >> shift) & 3;
                    const int v = q2 - ((h[l] & hbit) ? 0 : 4);
                    yy[l] = dl * (float)v;
                }
            }
        }
        return;
    }
    if (type == 12) { // Q4_K
        const int nb = n / 256;
        for (int b = 0; b < nb; b++) {
            const uint8_t* p = src + (size_t)b * 144;
            float d = half_to_float(*(const uint16_t*)p);
            float dmin = half_to_float(*(const uint16_t*)(p + 2));
            const uint8_t* scales = p + 4;
            const uint8_t* q = p + 16;
            float* y = out + b * 256;
            int is = 0;
            for (int j = 0; j < 256; j += 64) {
                uint8_t sc, m;
                k_scale_min(is + 0, scales, &sc, &m);
                float d1 = d * (float)sc, m1 = dmin * (float)m;
                k_scale_min(is + 1, scales, &sc, &m);
                float d2 = d * (float)sc, m2 = dmin * (float)m;
                for (int l = 0; l < 32; l++) *y++ = d1 * (float)(q[l] & 0x0F) - m1;
                for (int l = 0; l < 32; l++) *y++ = d2 * (float)(q[l] >> 4) - m2;
                q += 32;
                is += 2;
            }
        }
        return;
    }
    if (type == 13) { // Q5_K
        const int nb = n / 256;
        for (int b = 0; b < nb; b++) {
            const uint8_t* p = src + (size_t)b * 176;
            float d = half_to_float(*(const uint16_t*)p);
            float dmin = half_to_float(*(const uint16_t*)(p + 2));
            const uint8_t* scales = p + 4;
            const uint8_t* qh = p + 16;
            const uint8_t* ql = p + 48;
            float* y = out + b * 256;
            int is = 0;
            uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < 256; j += 64) {
                uint8_t sc, m;
                k_scale_min(is + 0, scales, &sc, &m);
                float d1 = d * (float)sc, m1 = dmin * (float)m;
                k_scale_min(is + 1, scales, &sc, &m);
                float d2 = d * (float)sc, m2 = dmin * (float)m;
                for (int l = 0; l < 32; l++)
                    *y++ = d1 * (float)((ql[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0)) - m1;
                for (int l = 0; l < 32; l++)
                    *y++ = d2 * (float)((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
                ql += 32;
                is += 2;
                u1 = (uint8_t)(u1 << 2);
                u2 = (uint8_t)(u2 << 2);
            }
        }
        return;
    }
    if (type == 14) { // Q6_K
        const int nb = n / 256;
        for (int b = 0; b < nb; b++) {
            const uint8_t* p = src + (size_t)b * 210;
            const uint8_t* ql = p;
            const uint8_t* qh = p + 128;
            const int8_t* sc = (const int8_t*)(p + 192);
            float d = half_to_float(*(const uint16_t*)(p + 208));
            float* y = out + b * 256;
            for (int h = 0; h < 2; h++) {
                for (int l = 0; l < 32; l++) {
                    int is = l / 16;
                    int q1 = (int)((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    int q3 = (int)((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    y[l + 0] = d * (float)sc[is + 0] * (float)q1;
                    y[l + 32] = d * (float)sc[is + 2] * (float)q2;
                    y[l + 64] = d * (float)sc[is + 4] * (float)q3;
                    y[l + 96] = d * (float)sc[is + 6] * (float)q4;
                }
                y += 128;
                ql += 64;
                qh += 32;
                sc += 8;
            }
        }
        return;
    }
    if (type == 20) { // IQ4_NL: 32 values / 18 B, f16 d + 16 packed 4-bit codebook indices
        const int nb = n / 32;
        for (int b = 0; b < nb; b++) {
            const uint8_t* p = src + (size_t)b * 18;
            const float d = half_to_float(*(const uint16_t*)p);
            const uint8_t* qs = p + 2;
            float* y = out + b * 32;
            for (int j = 0; j < 16; j++) {
                y[j] = d * (float)kIq4nl[qs[j] & 0x0F];
                y[j + 16] = d * (float)kIq4nl[qs[j] >> 4];
            }
        }
        return;
    }
    if (type == 23) { // IQ4_XS
        const int nb = n / 256;
        for (int b = 0; b < nb; b++) {
            const uint8_t* p = src + (size_t)b * 136;
            float d = half_to_float(*(const uint16_t*)p);
            uint32_t sh = *(const uint16_t*)(p + 2);
            const uint8_t* sl = p + 4;
            const uint8_t* qs = p + 8;
            float* y = out + b * 256;
            for (int ib = 0; ib < 8; ib++) {
                int ls = (int)((sl[ib / 2] >> (4 * (ib & 1))) & 0xF) | (int)(((sh >> (2 * ib)) & 3) << 4);
                float dl = d * (float)(ls - 32);
                const uint8_t* q = qs + 16 * ib;
                for (int j = 0; j < 16; j++) {
                    y[j] = dl * (float)kIq4nl[q[j] & 0xF];
                    y[j + 16] = dl * (float)kIq4nl[q[j] >> 4];
                }
                y += 32;
            }
        }
        return;
    }
    if (type == 16) { // IQ2_XXS: d[2] qs[32] (8 x 8 B records: 4 grid + 4 sign idx)
        // Native format is shader-only, but the CPU reference needs it for the
        // tensor selftest (AULTRAI_VERIFY_TENSOR / _MOE_W, 2026-12-06).
        const int nb = n / 256;
        for (int b = 0; b < nb; b++) {
            const uint8_t* p = src + (size_t)b * 66;
            const float d = half_to_float(*(const uint16_t*)p);
            const uint16_t* qs = (const uint16_t*)(p + 2);
            float* y = out + b * 256;
            for (int ib = 0; ib < 8; ib++) {
                const uint32_t gw = (uint32_t)qs[4 * ib] | ((uint32_t)qs[4 * ib + 1] << 16);
                const uint32_t aw = (uint32_t)qs[4 * ib + 2] | ((uint32_t)qs[4 * ib + 3] << 16);
                const float db = d * (0.5f + (float)((aw >> 28) & 0xFu)) * 0.25f;
                for (int l = 0; l < 4; l++) {
                    const uint32_t gi = (gw >> (8 * l)) & 0xFFu;
                    const uint32_t sidx = (aw >> (7 * l)) & 127u;
                    const uint8_t sg =
                        (uint8_t)(kIq3xxsTbl[256 + (sidx >> 2)] >> ((sidx & 3) * 8));
                    const uint32_t g0 = kIq3xxsTbl[292 + 2 * gi], g1 = kIq3xxsTbl[293 + 2 * gi];
                    for (int j = 0; j < 8; j++) {
                        const uint8_t gb = (j < 4) ? (uint8_t)(g0 >> (8 * j))
                                                   : (uint8_t)(g1 >> (8 * (j - 4)));
                        y[ib * 32 + l * 8 + j] = db * (float)gb * ((sg >> j) & 1u ? -1.f : 1.f);
                    }
                }
            }
        }
        return;
    }
    if (type == 17) { // IQ2_XS: d[2] qs[64] scales[8]
        static const uint8_t ksigns[128] = {
            0, 129, 130, 3, 132, 5, 6, 135, 136, 9, 10, 139, 12, 141, 142, 15,
            144, 17, 18, 147, 20, 149, 150, 23, 24, 153, 154, 27, 156, 29, 30, 159,
            160, 33, 34, 163, 36, 165, 166, 39, 40, 169, 170, 43, 172, 45, 46, 175,
            48, 177, 178, 51, 180, 53, 54, 183, 184, 57, 58, 187, 60, 189, 190, 63,
            192, 65, 66, 195, 68, 197, 198, 71, 72, 201, 202, 75, 204, 77, 78, 207,
            80, 209, 210, 83, 212, 85, 86, 215, 216, 89, 90, 219, 92, 221, 222, 95,
            96, 225, 226, 99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
            240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255};
        const int nb = n / 256;
        for (int b = 0; b < nb; b++) {
            const uint8_t* p = src + (size_t)b * 74;
            const float d = half_to_float(*(const uint16_t*)p);
            const uint16_t* qs = (const uint16_t*)(p + 2);
            const uint8_t* scales = p + 66;
            float* y = out + b * 256;
            for (int ib = 0; ib < 8; ib++) {
                const float db0 = d * (0.5f + (float)(scales[ib] & 0xF)) * 0.25f;
                const float db1 = d * (0.5f + (float)(scales[ib] >> 4)) * 0.25f;
                for (int l = 0; l < 4; l++) {
                    const uint16_t v = qs[4 * ib + l];
                    const uint32_t gi = v & 511u;
                    const uint8_t sg = ksigns[v >> 9];
                    const uint32_t g0 = kIq3xxsTbl[804 + 2 * gi], g1 = kIq3xxsTbl[805 + 2 * gi];
                    const float dl = (l < 2) ? db0 : db1;
                    for (int j = 0; j < 8; j++) {
                        const uint8_t gb = (j < 4) ? (uint8_t)(g0 >> (8 * j))
                                                   : (uint8_t)(g1 >> (8 * (j - 4)));
                        y[ib * 32 + l * 8 + j] = dl * (float)gb * ((sg >> j) & 1u ? -1.f : 1.f);
                    }
                }
            }
        }
        return;
    }
    if (type == 22) { // IQ2_S: d[2] qs[64] qh[16] scales[8]
        const int nb = n / 256;
        for (int b = 0; b < nb; b++) {
            const uint8_t* p = src + (size_t)b * 82;
            const float d = half_to_float(*(const uint16_t*)p);
            const uint8_t* qs = p + 2;
            const uint8_t* signs = p + 34;
            const uint8_t* qh = p + 66;
            const uint8_t* scales = p + 74;
            float* y = out + b * 256;
            for (int ib = 0; ib < 8; ib++) {
                const float db0 = d * (0.5f + (float)(scales[ib] & 0xF)) * 0.25f;
                const float db1 = d * (0.5f + (float)(scales[ib] >> 4)) * 0.25f;
                for (int l = 0; l < 4; l++) {
                    const uint32_t gi = (uint32_t)qs[4 * ib + l] |
                                        ((uint32_t)(qh[ib] << (8 - 2 * l)) & 0x300u);
                    const uint8_t sg = signs[4 * ib + l];
                    const uint32_t g0 = kIq3xxsTbl[1828 + 2 * gi], g1 = kIq3xxsTbl[1829 + 2 * gi];
                    const float dl = (l < 2) ? db0 : db1;
                    for (int j = 0; j < 8; j++) {
                        const uint8_t gb = (j < 4) ? (uint8_t)(g0 >> (8 * j))
                                                   : (uint8_t)(g1 >> (8 * (j - 4)));
                        y[ib * 32 + l * 8 + j] = dl * (float)gb * ((sg >> j) & 1u ? -1.f : 1.f);
                    }
                }
            }
        }
        return;
    }
    if (type == 19) { // IQ1_S: d[2] qs[32] qh[16]
        const int nb = n / 256;
        for (int b = 0; b < nb; b++) {
            const uint8_t* p = src + (size_t)b * 50;
            const float d = half_to_float(*(const uint16_t*)p);
            const uint8_t* qs = p + 2;
            const uint16_t* qh = (const uint16_t*)(p + 34);
            float* y = out + b * 256;
            for (int ib = 0; ib < 8; ib++) {
                const float dl = d * (2.f * (float)((qh[ib] >> 12) & 7u) + 1.f);
                const float delta = (qh[ib] & 0x8000u) ? -0.125f : 0.125f;
                for (int l = 0; l < 4; l++) {
                    const uint32_t gi = (uint32_t)qs[4 * ib + l] |
                                        (((uint32_t)(qh[ib] >> (3 * l)) & 7u) << 8);
                    const uint32_t g0 = kIq3xxsTbl[3876 + 2 * gi], g1 = kIq3xxsTbl[3877 + 2 * gi];
                    for (int j = 0; j < 8; j++) {
                        const int8_t gb = (j < 4) ? (int8_t)(g0 >> (8 * j))
                                                  : (int8_t)(g1 >> (8 * (j - 4)));
                        y[ib * 32 + l * 8 + j] = dl * ((float)gb + delta);
                    }
                }
            }
        }
        return;
    }
    if (type == 29) { // IQ1_M: qs[32] qh[16] scales[8] (d packed into the scales)
        const int nb = n / 256;
        for (int b = 0; b < nb; b++) {
            const uint8_t* p = src + (size_t)b * 56;
            const uint8_t* qs = p;
            const uint8_t* qh = p + 32;
            const uint16_t* sc = (const uint16_t*)(p + 48);
            const uint16_t d16 = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) |
                                            ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
            const float d = half_to_float(d16);
            float* y = out + b * 256;
            for (int ib = 0; ib < 8; ib++) {
                const uint16_t sw = sc[ib / 2];
                const uint32_t sh = 6u * (uint32_t)(ib % 2);
                const float dl1 = d * (2.f * (float)((sw >> sh) & 7u) + 1.f);
                const float dl2 = d * (2.f * (float)((sw >> (sh + 3)) & 7u) + 1.f);
                const uint8_t* q4 = qs + 4 * ib;
                const uint8_t* h2 = qh + 2 * ib;
                const uint32_t idx[4] = {
                    (uint32_t)q4[0] | ((uint32_t)(h2[0] << 8) & 0x700u),
                    (uint32_t)q4[1] | ((uint32_t)(h2[0] << 4) & 0x700u),
                    (uint32_t)q4[2] | ((uint32_t)(h2[1] << 8) & 0x700u),
                    (uint32_t)q4[3] | ((uint32_t)(h2[1] << 4) & 0x700u)};
                const float dlt[4] = {(h2[0] & 0x08) ? -0.125f : 0.125f,
                                      (h2[0] & 0x80) ? -0.125f : 0.125f,
                                      (h2[1] & 0x08) ? -0.125f : 0.125f,
                                      (h2[1] & 0x80) ? -0.125f : 0.125f};
                for (int l = 0; l < 4; l++) {
                    const uint32_t g0 = kIq3xxsTbl[3876 + 2 * idx[l]];
                    const uint32_t g1 = kIq3xxsTbl[3877 + 2 * idx[l]];
                    const float dl = (l < 2) ? dl1 : dl2;
                    for (int j = 0; j < 8; j++) {
                        const int8_t gb = (j < 4) ? (int8_t)(g0 >> (8 * j))
                                                  : (int8_t)(g1 >> (8 * (j - 4)));
                        y[ib * 32 + l * 8 + j] = dl * ((float)gb + dlt[l]);
                    }
                }
            }
        }
        return;
    }
    if (type == 21) { // IQ3_S
        const int nb = n / 256;
        for (int b = 0; b < nb; b++) {
            const uint8_t* p = src + (size_t)b * 110;
            float d = half_to_float(*(const uint16_t*)p);
            const uint8_t* qs = p + 2;
            const uint8_t* qh = p + 66;
            const uint8_t* signs = p + 74;
            const uint8_t* scales = p + 106;
            float* y = out + b * 256;
            for (int ib = 0; ib < 8; ib += 2) {
                float db1 = d * (1.0f + 2.0f * (float)(scales[ib / 2] & 0xF));
                float db2 = d * (1.0f + 2.0f * (float)(scales[ib / 2] >> 4));
                for (int half = 0; half < 2; half++) {
                    float db = half ? db2 : db1;
                    uint8_t qhb = qh[half];
                    for (int l = 0; l < 4; l++) {
                        uint32_t i0 = (uint32_t)qs[2 * l] | ((uint32_t)(qhb << (8 - 2 * l)) & 0x100u);
                        uint32_t i1 = (uint32_t)qs[2 * l + 1] | ((uint32_t)(qhb << (7 - 2 * l)) & 0x100u);
                        uint32_t g0 = kIq3sGrid[i0], g1 = kIq3sGrid[i1];
                        uint32_t sg = signs[l];
                        for (int j = 0; j < 4; j++)
                            y[j] = db * (float)((g0 >> (8 * j)) & 0xFF) * ((sg & (1u << j)) ? -1.0f : 1.0f);
                        for (int j = 0; j < 4; j++)
                            y[j + 4] = db * (float)((g1 >> (8 * j)) & 0xFF) * ((sg & (1u << (j + 4))) ? -1.0f : 1.0f);
                        y += 8;
                    }
                    qs += 8;
                    signs += 4;
                }
                qh += 2;
            }
        }
        return;
    }
    if (type == 42) { // Q2_0: 64 values / 18 B, signed 2-bit (q - 1) scaled by d
        const int nb = n / 64;
        for (int b = 0; b < nb; b++) {
            const uint8_t* p = src + (size_t)b * 18;
            float d = half_to_float(*(const uint16_t*)p);
            const uint8_t* qs = p + 2;
            float* y = out + b * 64;
            for (int j = 0; j < 16; j++) {
                uint8_t q = qs[j];
                y[4 * j + 0] = d * (float)((int)(q & 3) - 1);
                y[4 * j + 1] = d * (float)((int)((q >> 2) & 3) - 1);
                y[4 * j + 2] = d * (float)((int)((q >> 4) & 3) - 1);
                y[4 * j + 3] = d * (float)((int)(q >> 6) - 1);
            }
        }
        return;
    }
    if (dll_dequant(type, src, n, out)) return;
    fail("cannot dequantize %s weights (CPU path: F32, F16, BF16, Q8_0, Q4_0, Q5_0, Q5_1, Q2_0, Q2_K, Q3_K, "
         "Q4_K, Q5_K, Q6_K, IQ1_S, IQ1_M, IQ2_XS, IQ2_S, IQ3_S, IQ4_NL, IQ4_XS; "
         "IQ2_XXS/IQ3_XXS are native-only)",
         gguf_type_name(type));
}

// Same math as the GPU quantizer: per-32-block symmetric int8 with an f16 scale.
void quantize_row_q8(const float* x, int n, int8_t* dq, uint16_t* ds) {
    const int nb = n / 32;
    for (int b = 0; b < nb; b++) {
        const float* xb = x + b * 32;
        float amax = 0;
        for (int i = 0; i < 32; i++) amax = std::max(amax, fabsf(xb[i]));
        float d = amax / 127.0f;
        float id = d > 0 ? 1.0f / d : 0.0f;
        ds[b] = float_to_half(d);
        for (int i = 0; i < 32; i++) {
            float v = xb[i] * id;
            int q = (int)lrintf(std::max(-127.0f, std::min(127.0f, v)));
            dq[b * 32 + i] = (int8_t)q;
        }
    }
}

// Quantize one row of n floats to Q4_K superblocks (inverse of dequant type 12).
// Used only for the untied lm_head so it can stay 4-bit (0.72 GB instead of 1.27 GB).
void quantize_row_q4k(const float* x, int n, uint8_t* out) {
    const int nb = n / 256;
    for (int b = 0; b < nb; b++) {
        const float* xs = x + b * 256;
        uint8_t* p = out + (size_t)b * 144;
        float sc[8], mn[8];
        uint8_t sc6[8], m6[8];
        for (int j = 0; j < 8; j++) {
            float lo = xs[j * 32], hi = xs[j * 32];
            for (int i = 1; i < 32; i++) {
                lo = std::min(lo, xs[j * 32 + i]);
                hi = std::max(hi, xs[j * 32 + i]);
            }
            float minv = std::min(0.0f, lo); // offset subtracted by Q4_K
            sc[j] = std::max(1e-8f, (hi - minv) / 15.0f);
            mn[j] = -minv;
        }
        float max_sc = 0, max_mn = 0;
        for (int j = 0; j < 8; j++) {
            max_sc = std::max(max_sc, sc[j]);
            max_mn = std::max(max_mn, mn[j]);
        }
        float d = max_sc / 63.0f;
        float dmin = max_mn / 63.0f;
        for (int j = 0; j < 8; j++) {
            sc6[j] = (uint8_t)std::min(63.0f, std::max(0.0f, roundf(sc[j] / d)));
            m6[j] = dmin > 0
                        ? (uint8_t)std::min(63.0f, std::max(0.0f, roundf(mn[j] / dmin)))
                        : 0;
            if (sc6[j] == 0) sc6[j] = 1;
        }
        *(uint16_t*)p = float_to_half(d);
        *(uint16_t*)(p + 2) = float_to_half(dmin);
        uint8_t* scales = p + 4;
        for (int j = 0; j < 4; j++) {
            scales[j] = (uint8_t)((sc6[j] & 63) | ((sc6[j + 4] >> 4) << 6));
            scales[j + 4] = (uint8_t)((m6[j] & 63) | ((m6[j + 4] >> 4) << 6));
            scales[8 + j] = (uint8_t)((sc6[j + 4] & 0xF) | ((m6[j + 4] & 0xF) << 4));
        }
        uint8_t* qs = p + 16;
        for (int c = 0; c < 4; c++) {
            float den0 = d * (float)sc6[2 * c];
            float den1 = d * (float)sc6[2 * c + 1];
            for (int l = 0; l < 32; l++) {
                float v0 = (xs[(2 * c) * 32 + l] + dmin * (float)m6[2 * c]) / den0;
                float v1 = (xs[(2 * c + 1) * 32 + l] + dmin * (float)m6[2 * c + 1]) / den1;
                int q0 = (int)lrintf(v0);
                int q1 = (int)lrintf(v1);
                q0 = std::min(15, std::max(0, q0));
                q1 = std::min(15, std::max(0, q1));
                qs[c * 32 + l] = (uint8_t)(q0 | (q1 << 4));
            }
        }
    }
}


// ---- chunked weight blob helpers (a single allocation is capped at 2 GiB) ----
struct WqCacheHdr {
    char magic[8];      // "AULTRAIB"
    uint32_t version;   // 1
    uint32_t hdr_bytes; // 64 KiB (keeps the blob 64 KiB aligned)
    uint64_t q_bytes, s_bytes, wf_bytes;
    uint64_t key;
    uint32_t chunk_bytes;
    uint32_t _pad;
};

} // namespace aul
