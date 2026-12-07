// Focused GGUF reader harness for LIN-003 (POSIX mmap + read fallback).
//
// Build:
//   g++ -std=c++20 -pthread -I src tests/gguf/test_gguf.cpp
//       src/gguf.cpp src/platform_posix.cpp -o /tmp/gguf_harness
// Run:
//   /tmp/gguf_harness /mnt/c/RSI/llm/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf
#include "gguf.h"
#include "platform.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace aul;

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

static fs::path upath(const std::string& s) {
    return fs::path(std::u8string(reinterpret_cast<const char8_t*>(s.data()), s.size()));
}

static void remove_file(const std::string& path) {
    std::error_code ec;
    fs::remove(upath(path), ec);
}

#if !defined(_WIN32)
static int fd_count() {
    int n = 0;
    std::error_code ec;
    for (auto it = fs::directory_iterator("/proc/self/fd", ec);
         !ec && it != fs::directory_iterator(); it.increment(ec)) {
        ++n;
    }
    return n;
}
#endif

static void put_u32(std::vector<uint8_t>& b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back((uint8_t)(v >> (8 * i)));
}
static void put_u64(std::vector<uint8_t>& b, uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back((uint8_t)(v >> (8 * i)));
}
static void put_str(std::vector<uint8_t>& b, const std::string& s) {
    put_u64(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}

// Minimal GGUF v3 with no tensors and two metadata keys.
static std::vector<uint8_t> make_min_gguf() {
    std::vector<uint8_t> b;
    put_u32(b, 0x46554747u); // "GGUF"
    put_u32(b, 3);          // version
    put_u64(b, 0);          // n_tensors
    put_u64(b, 2);          // n_kv
    put_str(b, "general.alignment");
    put_u32(b, GGUF_I32);
    put_u32(b, 32);
    put_str(b, "general.name");
    put_u32(b, GGUF_STRING);
    put_str(b, "aulrai-lin003-test");
    while (b.size() % 32 != 0) b.push_back(0);
    return b;
}

static bool write_bytes(const std::string& path, const std::vector<uint8_t>& bytes,
                        uint64_t final_size = 0) {
    std::string err;
    if (!plat::resize_file(path, bytes.size(), err)) {
        std::fprintf(stderr, "resize_file(%s): %s\n", path.c_str(), err.c_str());
        return false;
    }
    plat::MappedFile m;
    if (!plat::map_file(path, 0, bytes.size(), 0, true, false, m, err)) {
        std::fprintf(stderr, "map_file(%s): %s\n", path.c_str(), err.c_str());
        return false;
    }
    std::memcpy(m.data, bytes.data(), bytes.size());
    bool ok = plat::flush_file(m, err);
    if (!ok) std::fprintf(stderr, "flush_file(%s): %s\n", path.c_str(), err.c_str());
    plat::unmap_file(m);
    if (ok && final_size > bytes.size()) {
        ok = plat::resize_file(path, final_size, err);
        if (!ok) std::fprintf(stderr, "resize_file(%s,%llu): %s\n", path.c_str(),
                              (unsigned long long)final_size, err.c_str());
    }
    return ok;
}

static void test_min_utf8() {
    const std::string suffix = std::to_string(
        (long long)std::chrono::steady_clock::now().time_since_epoch().count());
    const std::string path = plat::temp_dir() + "/aulrai-gguf-" + suffix + "-\xCE\xBB-\xE6\x96\x87.gguf";
    remove_file(path);

    std::vector<uint8_t> bytes = make_min_gguf();
    CHECK(write_bytes(path, bytes));

    GGUF g;
    g.open(path);
    CHECK(g.version == 3);
    CHECK(g.alignment == 32);
    CHECK(g.file_size == bytes.size());
    CHECK(g.tensors.empty());
    CHECK(g.kv.size() == 2);
    CHECK(g.get<std::string>("general.name", "") == "aulrai-lin003-test");
    CHECK(g.data_offset == bytes.size()); // bytes are already padded to alignment
    CHECK(g.data_offset <= g.file_size);

    // open() again must release the previous mapping instead of leaking it.
    g.open(path);
    CHECK(g.version == 3);
    g.release_data(); // metadata survives, mapping dropped
    CHECK(g.kv.size() == 2);
    CHECK(g.tensors.empty());

#if !defined(_WIN32)
    // Repeated open/destruct must not leak the fd (or the mapping).
    const int fds_before = fd_count();
    for (int i = 0; i < 16; ++i) {
        GGUF tmp;
        tmp.open(path);
    }
    CHECK(fd_count() == fds_before);
#endif

    remove_file(path);
}

static void test_bad_inputs() {
    const std::string suffix = std::to_string(
        (long long)std::chrono::steady_clock::now().time_since_epoch().count());
    const std::string missing = plat::temp_dir() + "/aulrai-gguf-missing-" + suffix + ".gguf";
    remove_file(missing);
    {
        GGUF g;
        bool threw = false;
        try {
            g.open(missing, true);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw);
    }

    const std::string trunc = plat::temp_dir() + "/aulrai-gguf-trunc-" + suffix + ".gguf";
    std::vector<uint8_t> bytes = make_min_gguf();
    bytes.resize(20); // cut inside the header
    CHECK(write_bytes(trunc, bytes));
    {
        GGUF g;
        bool threw = false;
        try {
            g.open(trunc, true);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw);
    }
    remove_file(trunc);
}

static void test_sparse_4gib() {
#if defined(_WIN32)
    std::printf("SKIP >4GiB sparse GGUF harness test on Windows\n");
#else
    const std::string suffix = std::to_string(
        (long long)std::chrono::steady_clock::now().time_since_epoch().count());
    const std::string path = plat::temp_dir() + "/aulrai-gguf-sparse-" + suffix + ".gguf";
    remove_file(path);

    std::vector<uint8_t> bytes = make_min_gguf();
    const uint64_t five_gib = 5ull << 30;
    if (!write_bytes(path, bytes, five_gib)) {
        std::printf("SKIP >4GiB sparse GGUF harness test: resize failed\n");
        remove_file(path);
        return;
    }
    GGUF g;
    g.open(path);
    CHECK(g.version == 3);
    CHECK(g.file_size == five_gib);
    CHECK(g.alignment == 32);
    remove_file(path);
#endif
}

static void test_real_model(const char* path) {
    uint64_t size = 0;
    if (!plat::file_size(path, size)) {
        std::printf("SKIP real model test: %s not found\n", path);
        return;
    }
    GGUF g;
    g.open(path);
    std::printf("[real] %s\n", path);
    std::printf("[real] file_size=%llu version=%u alignment=%llu kv=%zu tensors=%zu data_offset=%llu\n",
                (unsigned long long)g.file_size, g.version,
                (unsigned long long)g.alignment, g.kv.size(), g.tensors.size(),
                (unsigned long long)g.data_offset);
    std::printf("[real] arch=%s name=%s\n",
                g.get<std::string>("general.architecture", "?").c_str(),
                g.get<std::string>("general.name", "?").c_str());

    CHECK(g.version >= 2 && g.version <= 3);
    CHECK(g.file_size == size);
    CHECK(!g.tensors.empty());
    CHECK(g.data_offset <= g.file_size);

    uint64_t total = 0;
    bool bounds_ok = true;
    bool readable = true;
    for (size_t i = 0; i < g.tensors.size(); ++i) {
        const GGUFTensor& t = g.tensors[i];
        if (t.offset > g.file_size || t.nbytes > g.file_size - t.offset) {
            bounds_ok = false;
            break;
        }
        total += t.nbytes;
        volatile uint8_t first = g.tensor_data(t)[0]; // touch the first mapped page
        (void)first;
        if (g.tensor_data(t) == nullptr) readable = false;
        if (i < 5) {
            std::printf("[real] tensor[%zu] %s type=%s nbytes=%llu offset=%llu\n", i,
                        t.name.c_str(), gguf_type_name(t.type),
                        (unsigned long long)t.nbytes, (unsigned long long)t.offset);
        }
    }
    CHECK(bounds_ok);
    CHECK(readable);
    CHECK(total > 0 && total <= g.file_size);
    std::printf("[real] tensor bytes=%llu (%.2f GiB), >4GiB=%s\n",
                (unsigned long long)total, (double)total / (1024.0 * 1024.0 * 1024.0),
                g.file_size > (4ull << 30) ? "yes" : "no");
    CHECK(g.file_size > (4ull << 30));
}

int main(int argc, char** argv) {
    std::printf("aulrai gguf harness\n");
    test_min_utf8();
    test_bad_inputs();
    test_sparse_4gib();
    if (argc > 1) {
        test_real_model(argv[1]);
    } else {
        std::printf("NOTE: pass a real .gguf path to run the real-model test\n");
    }
    std::printf("gguf harness: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
