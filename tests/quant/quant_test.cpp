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

    const std::string model = argc > 1 ? argv[1] : "C:\\RSI\\llm\\Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf";
    const int audit = audit_model(model);

    printf("\n%s: %d passed, %d failed\n", g_fail ? "QUANT TEST FAIL" : "QUANT TEST PASS", g_pass, g_fail);
    if (g_fail || audit == 1) return 1;
    if (audit == 2) return 2; // SKIP is not PASS
    return 0;
}
