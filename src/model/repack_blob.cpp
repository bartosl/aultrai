// Weight repack: per-tensor blob conversion (extracted from repack_weights).
#include "model.h"
#include "model/internal.h"
#include "vk/iq3s_grid.h"
#include "vk/iq3xxs_tables.h"
#include <cmath>
#include <cstring>
#include <vector>

namespace aul {

void Engine::repack_append(const std::string& name, uint64_t& qoff, uint64_t& soff,
                           uint8_t* fmt, bool force_q8, uint32_t rows_mul, bool compact,
                           uint64_t& qcur, uint64_t& scur) {
    const GGUFTensor* t = gguf.find(name);
    if (!t) fail("Missing tensor %s", name.c_str());
    const uint32_t rows = (uint32_t)(t->ne.size() > 1 ? t->ne[1] : 1) * rows_mul,
                   cols = (uint32_t)t->ne[0];
    uint64_t qb = 0, sb = 0;
    // Only IQ3_XXS/IQ3_S use the compact side buffer; other types keep their
    // scales in ws_ even when the caller passes compact=true (expert tensors).
    const bool use_wsc = compact && (t->type == 18 || t->type == 21);
    qoff = qcur;
    soff = use_wsc ? wsc_cur_ : scur;
    const uint8_t* src_ptr = nullptr;
    std::vector<uint8_t> stream_tmp;
    if (gguf.streaming) {
        const size_t be = gguf_type_block_elems(t->type);
        const size_t bb = gguf_type_block_bytes(t->type);
        const size_t nb = (size_t)(((uint64_t)rows * (uint64_t)cols / be) * bb);
        stream_tmp.resize(nb);
        gguf.read_tensor(*t, 0, stream_tmp.data(), nb);
        src_ptr = stream_tmp.data();
    } else {
        src_ptr = gguf.tensor_data(*t);
    }
    repack_blob_at(name, src_ptr, rows, cols, t->type, qoff, soff, fmt, force_q8,
                   rows_mul > 1, compact, qb, sb);
    qcur += qb;
    if (use_wsc)
        wsc_cur_ += sb;
    else
        scur += sb;
}

// Converts `rows` rows of `cols` values into the SoA blob at an explicit offset.
// qbytes/sbytes report how much space the blob consumed, so callers can lay out
// per-expert regions (the fused gate+up tensor) before the next write.
void Engine::repack_blob_at(const std::string& name, const uint8_t* src, uint32_t rows,
                            uint32_t cols, uint32_t type, uint64_t qdst, uint64_t sdst,
                            uint8_t* fmt, bool force_q8, bool expert, bool compact,
                            uint64_t& qbytes, uint64_t& sbytes) {
    uint8_t* ws = (uint8_t*)ws_.ptr;
    uint64_t qcur = qdst, scur = sdst;
    auto done = [&]() {
        qbytes = qcur - qdst;
        sbytes = scur - sdst;
    };
    const bool dbg_t = getenv("AULTRAI_DBG_T") && name.find(getenv("AULTRAI_DBG_T")) != std::string::npos;
    if (cols % 32) fail("Tensor %s: %u cols is not a multiple of 32", name.c_str(), cols);
    uint32_t blocks = cols / 32;
    const uint64_t qbase = qcur;
    // native 4-bit path: keep the Q4_K superblocks as they are (no expansion).
    // IQ4_XS stays native only for the packed expert tensors (rows > 1): its GEMM
    // is a 32-token kernel, so the dense IQ4_XS tensors become Q8_0.
    // Dense IQ4_XS is expanded to Q8_0 by default because the IQ4_XS GEMM is a
    // 32-token kernel. qwen4exp keeps it native: decode is the dominant path and
    // its qkv bytes halve; prefill is A/B-tested with AULTRAI_NO_DENSE_IQ4XS.
    const bool dense_iq4 = (type == 23) && caps_.qwen4 && !getenv("AULTRAI_NO_DENSE_IQ4XS");
    const bool native = native_q4k_ && !force_q8 && native_row_bytes(type) &&
                        (cols % 256) == 0 && (type != 14 || cfg.n_expert || caps_.sep_qkv) &&
                        (type != 23 || expert || dense_iq4);
    if (compact && (type == 18 || type == 21)) {
        // Compact expert block: 96 B of 8x12 B records ([qs 8][signs 4]) plus
        // side words per block in wsc_ (scale codes / qh / d). 104 B (IQ3_XXS)
        // or 112 B (IQ3_S) per 256 values instead of 128 B.
        const uint32_t nblk = cols / 256;
        const uint32_t sblk = (type == 18) ? 98u : 110u;
        const uint32_t side_words = (type == 18) ? 2u : 4u;
        const uint64_t row_bytes = (uint64_t)nblk * 96u;
        if (fmt) *fmt = (type == 18) ? 20 : 22;
        if (!wq_cache_valid_) {
            std::vector<uint8_t> rec((size_t)row_bytes, 0);
            for (uint32_t r = 0; r < rows; r++) {
                const uint8_t* sr = src + (size_t)r * nblk * sblk;
                for (uint32_t k = 0; k < nblk; k++) {
                    const uint8_t* b = sr + (size_t)k * sblk;
                    uint8_t* o = rec.data() + (size_t)k * 96u;
                    uint32_t* sw = (uint32_t*)((uint8_t*)wsc_.ptr + (size_t)sdst) +
                                   (size_t)(r * nblk + k) * side_words;
                    uint32_t codes = 0;
                    if (type == 18) {
                        for (int g = 0; g < 8; g++) {
                            memcpy(o + g * 12, b + 2 + 8 * g, 8);
                            uint32_t aux;
                            memcpy(&aux, b + 66 + 4 * g, 4);
                            for (int l = 0; l < 4; l++) {
                                uint32_t idx = (aux >> (7 * l)) & 127u;
                                o[g * 12 + 8 + l] =
                                    (uint8_t)((kIq3xxsTbl[256 + (idx >> 2)] >> ((idx & 3) * 8)) & 0xFF);
                            }
                            codes |= ((aux >> 28) & 0xFu) << (4 * g);
                        }
                        sw[0] = codes;
                        uint16_t dh;
                        memcpy(&dh, b, 2);
                        sw[1] = dh;
                    } else {
                        for (int g = 0; g < 8; g++) {
                            memcpy(o + g * 12, b + 2 + 8 * g, 8);
                            memcpy(o + g * 12 + 8, b + 74 + 4 * g, 4);
                            codes |= (uint32_t)((b[106 + g / 2] >> (4 * (g & 1))) & 0xF) << (4 * g);
                        }
                        sw[0] = (uint32_t)b[66] | ((uint32_t)b[67] << 8) |
                                ((uint32_t)b[68] << 16) | ((uint32_t)b[69] << 24);
                        sw[1] = (uint32_t)b[70] | ((uint32_t)b[71] << 8) |
                                ((uint32_t)b[72] << 16) | ((uint32_t)b[73] << 24);
                        sw[2] = codes;
                        uint16_t dh;
                        memcpy(&dh, b, 2);
                        sw[3] = dh;
                    }
                }
                wq_write(qcur + (uint64_t)r * row_bytes, rec.data(), (size_t)row_bytes);
            }
        }
        qcur += (uint64_t)rows * row_bytes;
        scur += (uint64_t)rows * nblk * side_words * 4u;
        done();
        return;
    }
    // Dense IQ2_XXS -> compact 66 B/block (fmt 14) for every arch (matching
    // weights.cpp add_size). MoE experts stay on 80 B fmt 7; the Inkling and
    // DeepSeek-V4.1 custom loaders/streamers keep the 80 B fmt 7 layout.
    if (type == 16 && !force_q8 && (cols % 256) == 0 && !expert &&
        !caps_.ds41 && !caps_.inkling) {
        // Compact IQ2_XXS: 66 B per 256-value block split into
        //   64 B records (8 x [gridw 4 B | auxw 4 B]) in wq, 2 B d per block in ws_.
        // auxw carries 4 x 7-bit sign indices + the 4-bit scale code (same bits
        // as the GGUF block: d[2] + qs[32]).
        if (fmt) *fmt = 14;
        const uint32_t nblk = cols / 256;
        const uint64_t qrow = (uint64_t)nblk * 64;
        if (!wq_cache_valid_) {
            std::vector<uint8_t> tmp((size_t)qrow);
            for (uint32_t r = 0; r < rows; r++) {
                const uint8_t* sr = src + (size_t)r * nblk * 66;
                uint8_t* drow = ws + scur + (size_t)r * nblk * 2;
                for (uint32_t k = 0; k < nblk; k++) {
                    memcpy(tmp.data() + (size_t)k * 64, sr + (size_t)k * 66 + 2, 64);
                    memcpy(drow + (size_t)k * 2, sr + (size_t)k * 66, 2);
                }
                wq_write(qcur + (uint64_t)r * qrow, tmp.data(), (size_t)qrow);
            }
        }
        qcur += (uint64_t)rows * qrow;
        scur += (uint64_t)rows * nblk * 2;
        done();
        return;
    }
    if (fmt) *fmt = native ? native_fmt_of(type) : 0;
    if (wq_cache_valid_) {
        // offsets are deterministic and the bytes are already in the cache file:
        // skip the repack work (and the 30+ GB of writes) entirely
        if (native) {
            qcur += (uint64_t)rows * (uint64_t)(cols / 256) * native_row_bytes(type);
            if (type == 14) scur += (uint64_t)rows * (cols / 256) * 2;
        } else {
            qcur += (uint64_t)rows * cols;
            scur += (uint64_t)rows * blocks * 2;
        }
        done();
        return;
    }
    if (native) {
        const uint64_t row_bytes = (uint64_t)(cols / 256) * native_row_bytes(type);
        if (type == 21) {
            // IQ3_S: 110 B -> 128 B, 8 records of 16 B:
            //   [0..7] qs, [8..11] signs, [12] qh, [13] scale code, [14..15] d (f16)
            const uint32_t nblk = cols / 256;
            std::vector<uint8_t> tmp((size_t)row_bytes, 0);
            for (uint32_t r = 0; r < rows; r++) {
                const uint8_t* sr = src + (size_t)r * (size_t)nblk * 110;
                for (uint32_t k = 0; k < nblk; k++) {
                    const uint8_t* b = sr + (size_t)k * 110;
                    uint8_t* o = tmp.data() + (size_t)k * 128;
                    for (int sb = 0; sb < 8; sb++) {
                        uint8_t* rec = o + sb * 16;
                        memcpy(rec + 0, b + 2 + 8 * sb, 8);   // qs[8b..8b+7]
                        memcpy(rec + 8, b + 74 + 4 * sb, 4);  // signs[4b..4b+3]
                        rec[12] = b[66 + sb];                 // qh[b]
                        rec[13] = (uint8_t)((b[106 + sb / 2] >> (4 * (sb & 1))) & 0xF);
                        memcpy(rec + 14, b, 2);               // d
                    }
                }
                wq_write(qcur + (uint64_t)r * row_bytes, tmp.data(), (size_t)row_bytes);
            }
        } else if (type == 23) {
            // IQ4_XS: 136 B block -> 144 B (header 16 B + qs 128 B)
            const uint32_t nblk = cols / 256;
            std::vector<uint8_t> tmp((size_t)row_bytes, 0);
            for (uint32_t r = 0; r < rows; r++) {
                const uint8_t* sr = src + (size_t)r * (size_t)nblk * 136;
                for (uint32_t k = 0; k < nblk; k++) {
                    uint8_t* d = tmp.data() + (size_t)k * 144;
                    memcpy(d, sr + (size_t)k * 136, 8);
                    memcpy(d + 16, sr + (size_t)k * 136 + 8, 128);
                }
                wq_write(qcur + (uint64_t)r * row_bytes, tmp.data(), (size_t)row_bytes);
            }
        } else if (type == 29) {
            // IQ1_M: 56 B -> 80 B; scales[8] at 0, record u at 16+8u = [qs 4][qh 2][pad 2]
            const uint32_t nblk = cols / 256;
            std::vector<uint8_t> tmp((size_t)row_bytes, 0);
            for (uint32_t r = 0; r < rows; r++) {
                const uint8_t* sr = src + (size_t)r * (size_t)nblk * 56;
                for (uint32_t k = 0; k < nblk; k++) {
                    const uint8_t* b = sr + (size_t)k * 56;
                    uint8_t* o = tmp.data() + (size_t)k * 80;
                    memcpy(o, b + 48, 8); // scales
                    for (int g = 0; g < 8; g++) {
                        memcpy(o + 16 + g * 8 + 0, b + 4 * g, 4);      // qs
                        memcpy(o + 16 + g * 8 + 4, b + 32 + 2 * g, 2); // qh
                    }
                }
                wq_write(qcur + (uint64_t)r * row_bytes, tmp.data(), (size_t)row_bytes);
            }
        } else if (type == 19) {
            // IQ1_S: 50 B -> 64 B; record g = [qs 4][qh 2][d 2]
            const uint32_t nblk = cols / 256;
            std::vector<uint8_t> tmp((size_t)row_bytes, 0);
            for (uint32_t r = 0; r < rows; r++) {
                const uint8_t* sr = src + (size_t)r * (size_t)nblk * 50;
                for (uint32_t k = 0; k < nblk; k++) {
                    const uint8_t* b = sr + (size_t)k * 50;
                    uint8_t* o = tmp.data() + (size_t)k * 64;
                    for (int g = 0; g < 8; g++) {
                        memcpy(o + g * 8 + 0, b + 2 + 4 * g, 4);
                        memcpy(o + g * 8 + 4, b + 34 + 2 * g, 2);
                        memcpy(o + g * 8 + 6, b, 2);
                    }
                }
                wq_write(qcur + (uint64_t)r * row_bytes, tmp.data(), (size_t)row_bytes);
            }
        } else if (type == 10) {
            // Q2_K: 84 B -> 96 B, raw block copy + zero pad
            const uint32_t nblk = cols / 256;
            std::vector<uint8_t> tmp((size_t)row_bytes, 0);
            for (uint32_t r = 0; r < rows; r++) {
                const uint8_t* sr = src + (size_t)r * (size_t)nblk * 84;
                for (uint32_t k = 0; k < nblk; k++)
                    memcpy(tmp.data() + (size_t)k * 96, sr + (size_t)k * 84, 84);
                wq_write(qcur + (uint64_t)r * row_bytes, tmp.data(), (size_t)row_bytes);
            }
        } else if (type == 11) {
            // Q3_K: 110 B -> 112 B, raw block copy + zero pad
            const uint32_t nblk = cols / 256;
            std::vector<uint8_t> tmp((size_t)row_bytes, 0);
            for (uint32_t r = 0; r < rows; r++) {
                const uint8_t* sr = src + (size_t)r * (size_t)nblk * 110;
                for (uint32_t k = 0; k < nblk; k++)
                    memcpy(tmp.data() + (size_t)k * 112, sr + (size_t)k * 110, 110);
                wq_write(qcur + (uint64_t)r * row_bytes, tmp.data(), (size_t)row_bytes);
            }
        } else if (type == 22) {
            // IQ2_S: 82 B -> 96 B = 8 records of 12 B:
            //   [0..3] qs index, [4..7] qs2 sign, [8] qh, [9] scale, [10..11] d
            const uint32_t nblk = cols / 256;
            std::vector<uint8_t> tmp((size_t)row_bytes, 0);
            for (uint32_t r = 0; r < rows; r++) {
                const uint8_t* sr = src + (size_t)r * (size_t)nblk * 82;
                for (uint32_t k = 0; k < nblk; k++) {
                    const uint8_t* b = sr + (size_t)k * 82;
                    uint8_t* o = tmp.data() + (size_t)k * 96;
                    for (int g = 0; g < 8; g++) {
                        uint8_t* rec = o + g * 12;
                        memcpy(rec + 0, b + 2 + 4 * g, 4);
                        memcpy(rec + 4, b + 34 + 4 * g, 4);
                        rec[8] = b[66 + g];
                        rec[9] = b[74 + g];
                        memcpy(rec + 10, b, 2);
                    }
                }
                wq_write(qcur + (uint64_t)r * row_bytes, tmp.data(), (size_t)row_bytes);
            }
        } else if (type == 16) {
            // IQ2_XXS: 66 B -> 80 B:
            //   [0..63] 8 records of 8 B = [4 grid indices][4 sign bytes]
            //   [64..71] 8 scale codes, [72..73] d (f16)
            const uint32_t nblk = cols / 256;
            std::vector<uint8_t> tmp((size_t)row_bytes, 0);
            for (uint32_t r = 0; r < rows; r++) {
                const uint8_t* sr = src + (size_t)r * (size_t)nblk * 66;
                for (uint32_t k = 0; k < nblk; k++) {
                    const uint8_t* b = sr + (size_t)k * 66;
                    uint8_t* o = tmp.data() + (size_t)k * 80;
                    for (int g = 0; g < 8; g++) {
                        uint32_t gridw, auxw;
                        memcpy(&gridw, b + 2 + 8 * g, 4);
                        memcpy(&auxw, b + 6 + 8 * g, 4);
                        memcpy(o + 8 * g, &gridw, 4);
                        for (int l = 0; l < 4; l++) {
                            uint32_t idx = (auxw >> (7 * l)) & 127u;
                            o[8 * g + 4 + l] =
                                (uint8_t)((kIq3xxsTbl[256 + (idx >> 2)] >> ((idx & 3) * 8)) & 0xFF);
                        }
                        o[64 + g] = (uint8_t)((auxw >> 28) & 0xF);
                    }
                    memcpy(o + 72, b, 2);
                }
                wq_write(qcur + (uint64_t)r * row_bytes, tmp.data(), (size_t)row_bytes);
            }
        } else if (type == 17) {
            // IQ2_XS: 74 B -> 96 B = 8 records of 12 B:
            //   w0 = gi0..gi2 [9b each] + gi3 low 5,  w1 = gi3 high 4 + 3 sign
            //   bytes, w2 = last sign byte + scale byte + d (f16)
            const uint32_t nblk = cols / 256;
            std::vector<uint8_t> tmp((size_t)row_bytes, 0);
            for (uint32_t r = 0; r < rows; r++) {
                const uint8_t* sr = src + (size_t)r * (size_t)nblk * 74;
                for (uint32_t k = 0; k < nblk; k++) {
                    const uint8_t* b = sr + (size_t)k * 74;
                    uint8_t* o = tmp.data() + (size_t)k * 96;
                    uint16_t d16;
                    memcpy(&d16, b, 2);
                    for (int g = 0; g < 8; g++) {
                        uint8_t* rec = o + g * 12;
                        uint32_t gi[4], sg[4];
                        for (int l = 0; l < 4; l++) {
                            uint16_t q16;
                            memcpy(&q16, b + 2 + 8 * g + 2 * l, 2);
                            gi[l] = q16 & 511u;
                            uint32_t idx = q16 >> 9;
                            sg[l] = (kIq3xxsTbl[256 + (idx >> 2)] >> ((idx & 3) * 8)) & 0xFF;
                        }
                        uint32_t w0 = gi[0] | (gi[1] << 9) | (gi[2] << 18) | ((gi[3] & 31u) << 27);
                        uint32_t w1 = (gi[3] >> 5) | (sg[0] << 4) | (sg[1] << 12) | (sg[2] << 20);
                        uint32_t w2 = sg[3] | ((uint32_t)b[66 + g] << 8) | ((uint32_t)d16 << 16);
                        memcpy(rec + 0, &w0, 4);
                        memcpy(rec + 4, &w1, 4);
                        memcpy(rec + 8, &w2, 4);
                    }
                }
                wq_write(qcur + (uint64_t)r * row_bytes, tmp.data(), (size_t)row_bytes);
            }
        } else if (type == 18) {
            // IQ3_XXS: 98 B -> 128 B; per 32-value group 16 B record:
            //   [0..7] grid, [8..11] sign bytes, [12] scale, [13..14] d
            const uint32_t nblk = cols / 256;
            std::vector<uint8_t> tmp((size_t)row_bytes, 0);
            for (uint32_t r = 0; r < rows; r++) {
                const uint8_t* sr = src + (size_t)r * (size_t)nblk * 98;
                for (uint32_t k = 0; k < nblk; k++) {
                    const uint8_t* b = sr + (size_t)k * 98;
                    uint8_t* o = tmp.data() + (size_t)k * 128;
                    for (int gi = 0; gi < 8; gi++) {
                        uint8_t* rec = o + gi * 16;
                        memcpy(rec + 0, b + 2 + 8 * gi, 8);
                        uint32_t aux;
                        memcpy(&aux, b + 66 + 4 * gi, 4);
                        for (int l = 0; l < 4; l++) {
                            uint32_t idx = (aux >> (7 * l)) & 127u;
                            rec[8 + l] =
                                (uint8_t)((kIq3xxsTbl[256 + (idx >> 2)] >> ((idx & 3) * 8)) & 0xFF);
                        }
                        rec[12] = (uint8_t)((aux >> 28) & 0xF);
                        memcpy(rec + 13, b, 2);
                    }
                }
                wq_write(qcur + (uint64_t)r * row_bytes, tmp.data(), (size_t)row_bytes);
            }
        } else if (type == 14) {
            // Q6_K: 210 B -> 208 B ([ql 128][qh 64][scales 16]); the f16 block
            // scale goes to the SoA scale array (1 per superblock)
            const uint32_t nblk = cols / 256;
            uint16_t* ds = (uint16_t*)(ws + scur);
            std::vector<uint8_t> tmp((size_t)row_bytes, 0);
            for (uint32_t r = 0; r < rows; r++) {
                const uint8_t* sr = src + (size_t)r * (size_t)nblk * 210;
                uint16_t* drow = ds + (size_t)r * nblk;
                for (uint32_t k = 0; k < nblk; k++) {
                    memcpy(tmp.data() + (size_t)k * 208, sr + (size_t)k * 210, 208);
                    drow[k] = *(const uint16_t*)(sr + (size_t)k * 210 + 208);
                }
                wq_write(qcur + (uint64_t)r * row_bytes, tmp.data(), (size_t)row_bytes);
            }
            qcur += (uint64_t)rows * row_bytes;
            scur += (uint64_t)rows * nblk * 2;
            done();
            return;
        } else {
            for (uint32_t r = 0; r < rows; r++)
                wq_write(qcur + (uint64_t)r * row_bytes, src + (size_t)r * row_bytes,
                         (size_t)row_bytes);
        }
        qcur += (uint64_t)rows * row_bytes;
        done();
        return;
    }
    uint16_t* ds = (uint16_t*)(ws + scur);
    if (type == 8) { // Q8_0: straight repack into SoA layout
        for (uint32_t r = 0; r < rows; r++) {
            const uint8_t* sr = src + (size_t)r * blocks * 34;
            uint16_t* drow = ds + (size_t)r * blocks;
            for (uint32_t b = 0; b < blocks; b++) {
                wq_write(qbase + (uint64_t)r * cols + (uint64_t)b * 32, sr + (size_t)b * 34 + 2, 32);
                drow[b] = *(const uint16_t*)(sr + (size_t)b * 34);
            }
        }
    } else { // any other supported quantization: dequantize -> requantize Q8_0
        const size_t belem = gguf_type_block_elems(type);
        const size_t bbytes = gguf_type_block_bytes(type);
        if (!belem || !bbytes)
            fail("Tensor %s has unsupported type %s", name.c_str(), gguf_type_name(type));
        std::vector<float> row((size_t)cols);
        std::vector<int8_t> qrow((size_t)cols);
        const size_t src_row = (size_t)(cols / belem) * bbytes;
        for (uint32_t r = 0; r < rows; r++) {
            dequant_blocks(type, src + (size_t)r * src_row, (int)cols, row.data());
            if (dbg_t && r == 0)
                logi("[dbg] %s type=%s row0: %.5f %.5f %.5f %.5f | raw %02x%02x%02x%02x", name.c_str(),
                     gguf_type_name(type), row[0], row[1], row[2], row[3], src[0], src[1], src[2],
                     src[3]);
            quantize_row_q8(row.data(), (int)cols, qrow.data(), ds + (size_t)r * blocks);
            wq_write(qbase + (uint64_t)r * cols, qrow.data(), (size_t)cols);
        }
    }
    qcur += (uint64_t)rows * cols;
    scur += (uint64_t)rows * blocks * 2;
    done();
}

} // namespace aul
