// DSpark draft loader test (MCP5-P4.1).
//
// Build/run: pwsh tests\gguf\run_dspark.ps1
//            (or ctest -R dspark_load with -DAULTRAI_TEST_DSPARK=<draft.gguf>)
//
// The real draft is optional: without it the parsers/synthetic cases still run
// and the test exits 2 (SKIP) so CTest reports a skip, not a pass.
#include "model/dspark.h"
#include "platform.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using aul::dspark::DraftInfo;
using aul::dspark::DraftTensor;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(expr)                                                              \
    do {                                                                         \
        if (expr) {                                                              \
            ++g_pass;                                                            \
        } else {                                                                 \
            ++g_fail;                                                            \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr); \
        }                                                                        \
    } while (0)

static bool exists(const std::string& path) {
    uint64_t size = 0;
    return aul::plat::file_size(path, size) && size > 0;
}

static std::string temp_path(const char* tag) {
    const std::string suffix = std::to_string(
        (long long)std::chrono::steady_clock::now().time_since_epoch().count());
    return aul::plat::temp_dir() + "/aulrai-dspark-" + tag + "-" + suffix + ".gguf";
}

static bool write_bytes(const std::string& path, const std::vector<uint8_t>& bytes) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    if (!bytes.empty()) f.write(reinterpret_cast<const char*>(bytes.data()), (std::streamsize)bytes.size());
    return (bool)f;
}

static void remove_file(const std::string& path) {
    std::error_code ec;
    fs::remove(fs::path(path), ec);
}

static bool dims_are(const DraftTensor& t, std::initializer_list<uint64_t> want) {
    if (t.ne.size() != want.size()) return false;
    size_t i = 0;
    for (uint64_t d : want)
        if (t.ne[i++] != d) return false;
    return true;
}

static void check_tensor(const DraftTensor& t, const char* name,
                         std::initializer_list<uint64_t> dims) {
    CHECK(t.name == name);
    CHECK(!t.name.empty());
    CHECK(dims_are(t, dims));
    CHECK(t.nbytes > 0);
}

static void test_bad_inputs() {
    const std::string missing = temp_path("missing");
    remove_file(missing);
    {
        DraftInfo d;
        std::string err;
        CHECK(!aul::dspark::load_draft(missing, d, err));
        CHECK(!err.empty());
    }

    // "GGUF" + a cut version word: truncated before the header is complete.
    const std::string trunc = temp_path("trunc");
    const std::vector<uint8_t> trunc_bytes = {'G', 'G', 'U', 'F', 3, 0};
    CHECK(write_bytes(trunc, trunc_bytes));
    {
        DraftInfo d;
        std::string err;
        CHECK(!aul::dspark::load_draft(trunc, d, err));
        CHECK(!err.empty());
    }
    remove_file(trunc);

    // Valid-length garbage that is not a GGUF at all.
    const std::string garbage = temp_path("garbage");
    std::vector<uint8_t> junk(4096);
    uint32_t x = 0x12345678u;
    for (size_t i = 0; i < junk.size(); i++) {
        x = x * 1664525u + 1013904223u;
        junk[i] = (uint8_t)(x >> 24);
    }
    junk[0] = 0xDE; junk[1] = 0xAD; junk[2] = 0xBE; junk[3] = 0xEF;
    CHECK(write_bytes(garbage, junk));
    {
        DraftInfo d;
        std::string err;
        CHECK(!aul::dspark::load_draft(garbage, d, err));
        CHECK(!err.empty());
    }
    remove_file(garbage);
}

static void test_real_draft(const std::string& path) {
    DraftInfo d;
    std::string err;
    const bool ok = aul::dspark::load_draft(path, d, err);
    CHECK(ok);
    if (!ok) {
        std::fprintf(stderr, "load_draft(%s): %s\n", path.c_str(), err.c_str());
        return;
    }

    CHECK(d.arch == "dflash");
    CHECK(d.layers == 5);
    CHECK(d.hidden == 2048);
    CHECK(d.heads == 32);
    CHECK(d.kv_heads == 2);
    CHECK(d.head_dim == 128);
    CHECK(d.ffn == 8192);
    CHECK(d.vocab == 130560);
    CHECK(d.block_size == 7);
    CHECK(d.mask_token_id == 5);
    CHECK(d.tokenizer_pre == "minicpm5");
    CHECK(d.target_layers.size() == 5);
    CHECK(d.target_layers == std::vector<int>({2, 8, 14, 20, 26}));
    CHECK(d.sample_from_anchor);
    CHECK(d.has_confidence_head);

    check_tensor(d.fc, "fc.weight", {10240, 2048});
    check_tensor(d.enc_output_norm, "enc.output_norm.weight", {2048});
    check_tensor(d.output_norm, "output_norm.weight", {2048});
    check_tensor(d.markov_w1, "markov_w1.weight", {256, 130560});
    check_tensor(d.markov_w2, "markov_w2.weight", {256, 130560});
    check_tensor(d.conf_proj_weight, "conf_proj.weight", {2304, 1});
    check_tensor(d.conf_proj_bias, "conf_proj.bias", {1});

    CHECK(d.blk.size() == 5);
    for (int i = 0; i < 5 && i < (int)d.blk.size(); i++) {
        const std::string p = "blk." + std::to_string(i) + ".";
        const auto& b = d.blk[(size_t)i];
        check_tensor(b.attn_norm, (p + "attn_norm.weight").c_str(), {2048});
        check_tensor(b.ffn_norm, (p + "ffn_norm.weight").c_str(), {2048});
        check_tensor(b.attn_q_norm, (p + "attn_q_norm.weight").c_str(), {128});
        check_tensor(b.attn_k_norm, (p + "attn_k_norm.weight").c_str(), {128});
        check_tensor(b.attn_q, (p + "attn_q.weight").c_str(), {2048, 4096});
        check_tensor(b.attn_k, (p + "attn_k.weight").c_str(), {2048, 256});
        check_tensor(b.attn_v, (p + "attn_v.weight").c_str(), {2048, 256});
        check_tensor(b.attn_output, (p + "attn_output.weight").c_str(), {4096, 2048});
        check_tensor(b.ffn_gate, (p + "ffn_gate.weight").c_str(), {2048, 8192});
        check_tensor(b.ffn_up, (p + "ffn_up.weight").c_str(), {2048, 8192});
        check_tensor(b.ffn_down, (p + "ffn_down.weight").c_str(), {8192, 2048});
    }

    CHECK(d.tensor_count == 62);
    CHECK(d.total_bytes == 857318916ull);

    std::printf("[draft] %s\n", aul::dspark::summary(d).c_str());
}

static void test_target_rejected(const std::string& path) {
    if (!exists(path)) {
        std::printf("SKIP target-rejection test: %s not found\n", path.c_str());
        return;
    }
    DraftInfo d;
    std::string err;
    CHECK(!aul::dspark::load_draft(path, d, err));
    CHECK(!err.empty());
    CHECK(err.find("dflash") != std::string::npos || err.find("architecture") != std::string::npos);
    std::printf("[target] rejected as expected: %s\n", err.c_str());
}

static std::string pick(int argc, char** argv, int arg_index, const char* env,
                        const char* fallback) {
    if (argc > arg_index && argv[arg_index] && argv[arg_index][0]) return argv[arg_index];
    if (const char* e = std::getenv(env); e && *e) return e;
    return fallback;
}

int main(int argc, char** argv) {
    std::printf("aulrai dspark draft loader test\n");
    test_bad_inputs();

    const std::string draft = pick(argc, argv, 1, "AULTRAI_TEST_DSPARK",
                                   "llm/minicpm5-dspark-draft.gguf");
    if (!exists(draft)) {
        std::printf("SKIP real draft test: %s not found\n", draft.c_str());
        std::printf("dspark: %d passed, %d failed (SKIP)\n", g_pass, g_fail);
        return g_fail == 0 ? 2 : 1;
    }
    test_real_draft(draft);

    const std::string target = pick(argc, argv, 2, "AULTRAI_TEST_MODEL",
                                    "llm/minicpm5-15b-a2.5b-q4_k_m.gguf");
    test_target_rejected(target);

    std::printf("dspark: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
