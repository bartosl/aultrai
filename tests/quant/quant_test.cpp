// CPU quant tests for INK-005: IQ4_NL dequant (deterministic known blocks with
// an independent reference), Q2_0 regression, and a type-coverage audit of the
// Inkling GGUF (every type must be native or natively dequantizable, without
// an external dequantizer).
//
// Build: tests\quant\build_quant.bat
// Run:   build\quant\quant_test.exe [model.gguf]
#include "gguf.h"
#include "model/internal.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using namespace aul;

static int g_fail = 0;
static int g_pass = 0;

static void check(bool ok, const std::string& name, const std::string& detail = "") {
    if (ok) {
        g_pass++;
        printf("[ OK ] %s\n", name.c_str());
        return;
    }
    g_fail++;
    printf("[FAIL] %s%s%s\n", name.c_str(), detail.empty() ? "" : " — ", detail.c_str());
}

// Independent f16 -> f32 (bit math, deliberately not half_to_float()).
static float ref_f16(uint16_t h) {
    const uint32_t sign = (h & 0x8000u) ? 0x80000000u : 0u;
    uint32_t e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
    uint32_t bits;
    if (e == 0) {
        if (m == 0) {
            bits = sign;
        } else {
            int exp = -14;
            while (!(m & 0x400u)) {
                m <<= 1;
                exp--;
            }
            m &= 0x3FFu;
            bits = sign | ((uint32_t)(exp + 127) << 23) | (m << 13);
        }
    } else if (e == 31) {
        bits = sign | 0x7F800000u | (m << 13);
    } else {
        bits = sign | ((e - 15u + 127u) << 23) | (m << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

// IQ4_NL kvalues, written out independently from the format definition.
static const int8_t kRefIq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                    1,    13,   25,  38,  53,  69,  89,  113};

static void test_iq4_nl() {
    check(gguf_type_block_elems(20) == 32 && gguf_type_block_bytes(20) == 18,
          "IQ4_NL block layout is 32 values / 18 B");
    check(native_row_bytes(20) == 0,
          "IQ4_NL is not a native GPU format (repack dequants to Q8_0)");
    // Four hand-built blocks: d is an exactly-representable f16 and every
    // low/high nibble is covered. Reference follows the format definition
    // dequantize_row_iq4_nl: y[j] = d*table[qs[j]&15], y[j+16] = d*table[qs[j]>>4].
    struct Block { uint16_t d; uint8_t qs[16]; };
    Block blocks[4];
    memset(blocks, 0, sizeof(blocks));
    blocks[0].d = 0x3800; // 0.5
    blocks[1].d = 0xBC00; // -1.0
    blocks[2].d = 0x3000; // 0.125
    blocks[3].d = 0x3C00; // 1.0
    for (int j = 0; j < 16; j++) {
        blocks[0].qs[j] = (uint8_t)(((15 - j) & 0xF) | ((j & 0xF) << 4));
        blocks[1].qs[j] = 0x0F; // low 15, high 0
        blocks[2].qs[j] = 0xA5; // low 5, high 10
        blocks[3].qs[j] = (uint8_t)(j & 0xF); // low j, high 0
    }

    const int n = 4 * 32;
    std::vector<float> got((size_t)n);
    dequant_blocks(20, (const uint8_t*)blocks, n, got.data());

    double worst = 0;
    bool finite = true;
    for (int b = 0; b < 4; b++) {
        const float d = ref_f16(blocks[b].d);
        for (int j = 0; j < 16; j++) {
            const float want0 = d * (float)kRefIq4nl[blocks[b].qs[j] & 0xF];
            const float want1 = d * (float)kRefIq4nl[blocks[b].qs[j] >> 4];
            // Layout: low nibbles at [0..15], high nibbles at [16..31].
            const int i0 = b * 32 + j;
            const int i1 = b * 32 + j + 16;
            worst = std::max(worst, fabs((double)got[(size_t)i0] - (double)want0));
            worst = std::max(worst, fabs((double)got[(size_t)i1] - (double)want1));
        }
    }
    for (int i = 0; i < n; i++) finite = finite && std::isfinite(got[(size_t)i]);
    char detail[96];
    snprintf(detail, sizeof(detail), "max abs diff %.3e", worst);
    check(worst < 1e-6, "IQ4_NL known blocks vs independent reference", detail);
    check(finite, "IQ4_NL dequant is finite");

    // Every codebook index must appear exactly once across block 0's nibbles.
    bool seen[16] = {false};
    for (int j = 0; j < 16; j++) {
        seen[blocks[0].qs[j] & 0xF] = true;
        seen[blocks[0].qs[j] >> 4] = true;
    }
    bool all = true;
    for (bool s : seen) all = all && s;
    check(all, "IQ4_NL fixture covers all 16 codebook indices");
}

static void test_q2_0_regression() {
    // Q2_0 (type 42): 64 values / 18 B, f16 d + signed 2-bit (q-1).
    uint8_t block[18];
    const uint16_t d = 0x3400; // 0.25
    memcpy(block, &d, 2);
    for (int j = 0; j < 16; j++) block[2 + j] = (uint8_t)(j * 17 + 3);
    float got[64];
    dequant_blocks(42, block, 64, got);
    double worst = 0;
    for (int j = 0; j < 16; j++) {
        const uint8_t q = block[2 + j];
        const int v[4] = {(int)(q & 3) - 1, (int)((q >> 2) & 3) - 1, (int)((q >> 4) & 3) - 1,
                          (int)(q >> 6) - 1};
        for (int k = 0; k < 4; k++)
            worst = std::max(worst, fabs((double)got[j * 4 + k] - (double)(0.25f * (float)v[k])));
    }
    char detail[96];
    snprintf(detail, sizeof(detail), "max abs diff %.3e", worst);
    check(worst < 1e-6, "Q2_0 known block unchanged", detail);
}

static void test_q5_0_q5_1() {
    check(gguf_type_block_elems(6) == 32 && gguf_type_block_bytes(6) == 22,
          "Q5_0 block layout is 32 values / 22 B");
    check(gguf_type_block_elems(7) == 32 && gguf_type_block_bytes(7) == 24,
          "Q5_1 block layout is 32 values / 24 B");
    check(native_row_bytes(6) == 0 && native_row_bytes(7) == 0,
          "Q5_0/Q5_1 are not native GPU formats (repack dequants to Q8_0)");

    // Hand-built Q5_0 block: f16 d + qh[4] + qs[16]; each 5-bit q = low nibble
    // plus qh bit (i for values 0..15, i+16 for values 16..31), value (q-16)*d.
    uint8_t b50[22];
    memset(b50, 0, sizeof(b50));
    const uint16_t d50 = 0x3800; // 0.5
    memcpy(b50, &d50, 2);
    const uint32_t qh50 = 0x8001F00Fu; // exercises low, middle and top qh bits
    memcpy(b50 + 2, &qh50, 4);
    for (int j = 0; j < 16; j++) b50[6 + j] = (uint8_t)(((j * 7 + 1) & 0xF) | (((15 - j) & 0xF) << 4));
    float got50[32];
    dequant_blocks(6, b50, 32, got50);
    double worst50 = 0;
    for (int j = 0; j < 16; j++) {
        const int q0 = (b50[6 + j] & 0x0F) | (int)(((qh50 >> j) & 1u) << 4);
        const int q1 = (b50[6 + j] >> 4) | (int)(((qh50 >> (j + 16)) & 1u) << 4);
        worst50 = std::max(worst50, fabs((double)got50[j] - (double)((q0 - 16) * 0.5f)));
        worst50 = std::max(worst50, fabs((double)got50[j + 16] - (double)((q1 - 16) * 0.5f)));
    }
    char detail50[96];
    snprintf(detail50, sizeof(detail50), "max abs diff %.3e", worst50);
    check(worst50 < 1e-6, "Q5_0 known block vs independent reference", detail50);

    // Hand-built Q5_1 block: f16 d + f16 m + qh[4] + qs[16]; value q*d + m.
    uint8_t b51[24];
    memset(b51, 0, sizeof(b51));
    const uint16_t d51 = 0x3400; // 0.25
    const uint16_t m51 = 0xB800; // -0.5
    memcpy(b51, &d51, 2);
    memcpy(b51 + 2, &m51, 2);
    const uint32_t qh51 = 0x5A5AA5A5u;
    memcpy(b51 + 4, &qh51, 4);
    for (int j = 0; j < 16; j++) b51[8 + j] = (uint8_t)(((j * 3 + 5) & 0xF) | ((j & 0xF) << 4));
    float got51[32];
    dequant_blocks(7, b51, 32, got51);
    double worst51 = 0;
    for (int j = 0; j < 16; j++) {
        const int q0 = (b51[8 + j] & 0x0F) | (int)(((qh51 >> j) & 1u) << 4);
        const int q1 = (b51[8 + j] >> 4) | (int)(((qh51 >> (j + 16)) & 1u) << 4);
        worst51 = std::max(worst51, fabs((double)got51[j] - (double)(q0 * 0.25f - 0.5f)));
        worst51 = std::max(worst51, fabs((double)got51[j + 16] - (double)(q1 * 0.25f - 0.5f)));
    }
    char detail51[96];
    snprintf(detail51, sizeof(detail51), "max abs diff %.3e", worst51);
    check(worst51 < 1e-6, "Q5_1 known block vs independent reference", detail51);

    bool finite = true;
    for (int i = 0; i < 32; i++) finite = finite && std::isfinite(got50[i]) && std::isfinite(got51[i]);
    check(finite, "Q5_0/Q5_1 dequant is finite");
}

// ---- Q4_K encoder: must invert dequant_blocks type 12 exactly ----
// 144 B / 256 values = f16 d, f16 dmin, 12 scale bytes (8x 6-bit scale +
// 8x 6-bit min codes), then 128 B of nibbles at offset 16. Read the codes back
// with the dequantizer's own unpack so the check is against the contract.
static void q4k_codes(const uint8_t* block, uint8_t sc6[8], uint8_t m6[8]) {
    for (int j = 0; j < 8; j++) k_scale_min(j, block + 4, &sc6[j], &m6[j]);
}

// Expected 6-bit codes from the spec equations (independent of the byte packing).
static void q4k_expected_codes(const float* x, uint8_t sc6[8], uint8_t m6[8], float* d_out,
                               float* dmin_out) {
    float sc[8], mn[8];
    for (int j = 0; j < 8; j++) {
        float lo = x[j * 32], hi = x[j * 32];
        for (int i = 1; i < 32; i++) {
            lo = std::min(lo, x[j * 32 + i]);
            hi = std::max(hi, x[j * 32 + i]);
        }
        const float minv = std::min(0.0f, lo); // Q4_K subtracts a non-positive offset
        sc[j] = std::max(1e-8f, (hi - minv) / 15.0f);
        mn[j] = -minv;
    }
    float max_sc = 0, max_mn = 0;
    for (int j = 0; j < 8; j++) {
        max_sc = std::max(max_sc, sc[j]);
        max_mn = std::max(max_mn, mn[j]);
    }
    const float d = max_sc / 63.0f;
    const float dmin = max_mn / 63.0f;
    for (int j = 0; j < 8; j++) {
        sc6[j] = (uint8_t)std::min(63.0f, std::max(1.0f, roundf(sc[j] / d)));
        m6[j] = dmin > 0 ? (uint8_t)std::min(63.0f, std::max(0.0f, roundf(mn[j] / dmin))) : 0;
    }
    if (d_out) *d_out = d;
    if (dmin_out) *dmin_out = dmin;
}

static void test_q4k_distinct_subblocks() {
    // Mixed-sign ranges, one per sub-block, chosen so every sc/min code differs
    // and sub-blocks 4..7 carry real low nibbles in bytes 8..11.
    const int n = 256;
    static const float lo[8] = {-2.0f, -1.5f, -1.0f, -0.5f, -2.5f, -0.75f, -1.25f, -1.8f};
    static const float hi[8] = {0.5f, 1.0f, 1.5f, 2.0f, 0.1f, 1.75f, 1.25f, 1.8f};
    std::vector<float> x((size_t)n);
    for (int j = 0; j < 8; j++)
        for (int i = 0; i < 32; i++)
            x[(size_t)(j * 32 + i)] = lo[j] + (hi[j] - lo[j]) * (float)i / 31.0f;

    uint8_t exp_sc[8], exp_m[8];
    q4k_expected_codes(x.data(), exp_sc, exp_m, nullptr, nullptr);

    bool distinct = true, low_nibble = true;
    for (int j = 1; j < 8; j++)
        distinct = distinct && (exp_sc[j] != exp_sc[j - 1] || exp_m[j] != exp_m[j - 1]);
    for (int j = 4; j < 8; j++)
        low_nibble = low_nibble && (exp_sc[j] & 0xF) != 0 && (exp_m[j] & 0xF) != 0;
    check(distinct, "Q4_K fixture has distinct sub-block codes");
    check(low_nibble, "Q4_K fixture exercises the low nibbles of bytes 8..11");

    std::vector<uint8_t> block(144, 0xAA);
    quantize_row_q4k(x.data(), n, block.data());

    // Raw 12-byte layout straight from the spec equations (not the encoder).
    uint8_t want[12];
    for (int j = 0; j < 4; j++) {
        want[j] = (uint8_t)((exp_sc[j] & 63) | ((exp_sc[j + 4] >> 4) << 6));
        want[4 + j] = (uint8_t)((exp_m[j] & 63) | ((exp_m[j + 4] >> 4) << 6));
        want[8 + j] = (uint8_t)((exp_sc[j + 4] & 0xF) | ((exp_m[j + 4] & 0xF) << 4));
    }
    bool written = true;
    for (int i = 0; i < 12; i++) written = written && block[(size_t)(4 + i)] != 0xAA;
    check(written, "Q4_K encoder writes all 12 scale bytes");
    check(memcmp(block.data() + 4, want, 12) == 0,
          "Q4_K 12-byte scale block matches the spec packing");

    uint8_t got_sc[8], got_m[8];
    q4k_codes(block.data(), got_sc, got_m);
    int bad_sc = 0, bad_m = 0;
    for (int j = 0; j < 8; j++) {
        bad_sc += got_sc[j] != exp_sc[j];
        bad_m += got_m[j] != exp_m[j];
    }
    char codes_detail[64];
    snprintf(codes_detail, sizeof(codes_detail), "sc %d/8, min %d/8 mismatched", bad_sc, bad_m);
    check(bad_sc == 0 && bad_m == 0, "Q4_K all 8 scale and min codes unpack correctly",
          codes_detail);

    const float d = half_to_float(*(const uint16_t*)block.data());
    std::vector<float> y((size_t)n);
    dequant_blocks(12, block.data(), n, y.data());
    double worst = 0;
    bool within = true;
    for (int j = 0; j < 8; j++) {
        // Half a quant step, plus a little float slack (the f16 d/dmin round).
        const double tol = 0.5 * (double)(d * (float)exp_sc[j]) + 1e-4;
        for (int i = 0; i < 32; i++) {
            const double err =
                fabs((double)y[(size_t)(j * 32 + i)] - (double)x[(size_t)(j * 32 + i)]);
            worst = std::max(worst, err);
            within = within && err <= tol;
        }
    }
    char detail[64];
    snprintf(detail, sizeof(detail), "max abs err %.3e", worst);
    check(within, "Q4_K distinct sub-blocks round-trip within one quant step", detail);
}

static void test_q4k_positive_min() {
    // Every 32-value group is in [0.5, 1.5]: dequant must keep m = 0 and a range
    // starting at 0, not at lo (which loses ~lo per value).
    const int n = 256;
    std::vector<float> x((size_t)n);
    for (int j = 0; j < 8; j++) {
        const float lo = 0.5f + 0.1f * (float)j;
        const float hi = 1.5f - 0.05f * (float)j;
        for (int i = 0; i < 32; i++)
            x[(size_t)(j * 32 + i)] = lo + (hi - lo) * (float)i / 31.0f;
    }
    uint8_t exp_sc[8], exp_m[8];
    float exp_dmin = -1.0f;
    q4k_expected_codes(x.data(), exp_sc, exp_m, nullptr, &exp_dmin);

    std::vector<uint8_t> block(144, 0xAA);
    quantize_row_q4k(x.data(), n, block.data());
    const float dmin = half_to_float(*(const uint16_t*)(block.data() + 2));
    uint8_t got_sc[8], got_m[8];
    q4k_codes(block.data(), got_sc, got_m);
    bool mins_zero = exp_dmin == 0.0f && dmin == 0.0f;
    for (int j = 0; j < 8; j++) mins_zero = mins_zero && got_m[j] == 0;

    const float d = half_to_float(*(const uint16_t*)block.data());
    std::vector<float> y((size_t)n);
    dequant_blocks(12, block.data(), n, y.data());
    double worst = 0;
    bool within = true;
    for (int j = 0; j < 8; j++) {
        const double tol = 0.5 * (double)(d * (float)exp_sc[j]) + 1e-5;
        for (int i = 0; i < 32; i++) {
            const double err =
                fabs((double)y[(size_t)(j * 32 + i)] - (double)x[(size_t)(j * 32 + i)]);
            worst = std::max(worst, err);
            within = within && err <= tol;
        }
    }
    char detail[64];
    snprintf(detail, sizeof(detail), "max abs err %.3e (every lo >= 0.5)", worst);
    check(mins_zero, "Q4_K all-positive block clamps the minimum to 0");
    check(within, "Q4_K all-positive block round-trips without a lo offset", detail);
}

static void test_q4k_stride() {
    // 144 B per 256 values: each superblock must land at 144*b, and 1024 values
    // must equal four independent 256-value encodes.
    const int n = 1024;
    std::vector<float> x((size_t)n);
    for (int i = 0; i < n; i++) x[(size_t)i] = (float)(i % 37) / 37.0f - 0.2f;
    std::vector<uint8_t> all((size_t)144 * 4, 0xAA);
    quantize_row_q4k(x.data(), n, all.data());
    bool ok = true;
    for (int b = 0; b < 4; b++) {
        std::vector<uint8_t> one(144, 0xAA);
        quantize_row_q4k(x.data() + b * 256, 256, one.data());
        ok = ok && memcmp(all.data() + (size_t)b * 144, one.data(), 144) == 0;
    }
    check(ok, "Q4_K stride is 144 B / 256 values (n=256/512/1024)");
}

// ---- Inkling GGUF audit: 15 expected types, all handled natively ----
// Returns 0 = checked, 1 = failures, 2 = SKIP (model unavailable).
static int audit_model(const std::string& path) {
    GGUF g;
    try {
        g.open(path, true);
    } catch (const std::exception& e) {
        printf("[SKIP] model not available: %s (%s)\n", path.c_str(), e.what());
        return 2;
    }

    std::map<uint32_t, std::vector<const GGUFTensor*>> by_type;
    for (const GGUFTensor& t : g.tensors) by_type[(uint32_t)t.type].push_back(&t);

    static const uint32_t kExpected[] = {0, 8, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 30, 42};
    bool all_types = true;
    for (uint32_t type : kExpected) {
        auto it = by_type.find(type);
        if (it == by_type.end()) {
            all_types = false;
            printf("[FAIL] type %2u %-8s missing from the model\n", type, gguf_type_name(type));
            continue;
        }
        const GGUFTensor* t = it->second.front();
        const int cols = (int)t->ne[0];
        const uint32_t be = (uint32_t)gguf_type_block_elems(type);
        const uint32_t bb = (uint32_t)gguf_type_block_bytes(type);
        const bool native = native_row_bytes(type) != 0;
        if (native) {
            printf("[ OK ] type %2u %-8s %3zu tensors | native (GPU dequant)\n", type,
                   gguf_type_name(type), it->second.size());
            continue;
        }
        bool ok = be > 0 && bb > 0 && cols % (int)be == 0;
        std::string detail;
        if (!ok) {
            detail = "row not block aligned";
        } else {
            std::vector<float> out((size_t)cols);
            try {
                dequant_blocks(type, g.tensor_data(*t), cols, out.data());
                bool finite = true, nonzero = false;
                for (float v : out) {
                    finite = finite && std::isfinite(v);
                    nonzero = nonzero || v != 0.0f;
                }
                ok = finite && nonzero;
                if (!ok) detail = finite ? "all zero" : "non-finite value";
            } catch (const std::exception& e) {
                ok = false;
                detail = e.what();
            }
        }
        if (ok) {
            printf("[ OK ] type %2u %-8s %3zu tensors | dequant %s row(%d) via Q8_0 path\n", type,
                   gguf_type_name(type), it->second.size(), t->name.c_str(), cols);
        } else {
            all_types = false;
            printf("[FAIL] type %2u %-8s %3zu tensors | %s\n", type, gguf_type_name(type),
                   it->second.size(), detail.c_str());
        }
    }

    // Any type outside the expected 15 would be an unplanned format.
    for (const auto& kv : by_type) {
        bool expected = false;
        for (uint32_t type : kExpected) expected = expected || kv.first == type;
        if (!expected) {
            all_types = false;
            printf("[FAIL] unexpected type %u %s (%zu tensors)\n", kv.first,
                   gguf_type_name(kv.first), kv.second.size());
        }
    }

    auto iq4 = by_type.find(20);
    if (iq4 != by_type.end()) {
        int down_exps = 0;
        for (const GGUFTensor* t : iq4->second)
            if (t->name.find("ffn_down_exps") != std::string::npos) down_exps++;
        char detail[96];
        snprintf(detail, sizeof(detail), "%zu tensors (%d ffn_down_exps)", iq4->second.size(), down_exps);
        check(iq4->second.size() == 21 && down_exps == 21, "IQ4_NL tensors are the 21 ffn_down_exps", detail);
    }
    check(all_types, "all 15 Inkling quant types are native or natively dequantizable");
    return all_types ? 0 : 1;
}

int main(int argc, char** argv) {
    // Prove the codecs work without an external dequantizer.
    _putenv_s("AULTRAI_NO_DLL_DEQUANT", "1");

    test_iq4_nl();
    test_q2_0_regression();
    test_q5_0_q5_1();
    test_q4k_distinct_subblocks();
    test_q4k_positive_min();
    test_q4k_stride();

    const std::string model = argc > 1 ? argv[1] : "C:\\RSI\\llm\\Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf";
    const int audit = audit_model(model);

    printf("\n%s: %d passed, %d failed\n", g_fail ? "QUANT TEST FAIL" : "QUANT TEST PASS", g_pass, g_fail);
    if (g_fail || audit == 1) return 1;
    if (audit == 2) return 2; // SKIP is not PASS
    return 0;
}
