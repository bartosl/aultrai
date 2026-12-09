// Portable platform-layer tests (design linux-port.md §5.1).
// Build: g++ -std=c++20 -pthread tests/platform/test_platform.cpp
//            src/platform_posix.cpp -o /tmp/plat && /tmp/plat
#if defined(__has_include)
#  if __has_include("platform.h")
#    include "platform.h"
#  else
#    include "../../src/platform.h"
#  endif
#else
#  include "platform.h"
#endif
#include "model/wq_cache_layout.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <process.h>
#define TEST_GETPID _getpid
#else
#include <unistd.h>
#define TEST_GETPID getpid
#endif

namespace fs = std::filesystem;
using namespace aul::plat;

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

#define CHECK_MSG(expr, msg)                                                     \
    do {                                                                         \
        if (expr) {                                                              \
            ++g_pass;                                                            \
        } else {                                                                 \
            ++g_fail;                                                            \
            std::fprintf(stderr, "FAIL %s:%d: %s (%s)\n", __FILE__, __LINE__,    \
                         #expr, std::string(msg).c_str());                       \
        }                                                                        \
    } while (0)

static fs::path upath(const std::string& s) {
    return fs::path(std::u8string(reinterpret_cast<const char8_t*>(s.data()), s.size()));
}

static std::string tmp_path(const std::string& name) {
    std::string dir = temp_dir();
    if (dir.empty()) dir = ".";
    return dir + "/" + name;
}

static void remove_file(const std::string& path) {
    std::error_code ec;
    fs::remove(upath(path), ec);
}

// Non-periodic page tag: a splitmix64 hash of the absolute file offset. The
// old (i*31+7)&0xff pattern repeated every 256 bytes, so a page-shifted view
// still matched; this hash makes any offset shift fail.
static uint8_t pattern(uint64_t i) {
    uint64_t x = i + 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    x ^= x >> 31;
    return (uint8_t)(x & 0xffu);
}

static bool write_pattern(const std::string& path, uint64_t size) {
    std::string err;
    if (!resize_file(path, size, err)) {
        std::fprintf(stderr, "resize_file(%s, %llu) failed: %s\n", path.c_str(),
                     (unsigned long long)size, err.c_str());
        return false;
    }
    MappedFile m;
    if (!map_file(path, 0, size, 0, true, true, m, err)) {
        std::fprintf(stderr, "map_file(rw %s) failed: %s\n", path.c_str(), err.c_str());
        return false;
    }
    for (uint64_t i = 0; i < size; ++i) m.data[i] = pattern(i);
    if (!flush_file(m, err)) {
        std::fprintf(stderr, "flush_file(%s) failed: %s\n", path.c_str(), err.c_str());
        unmap_file(m);
        return false;
    }
    unmap_file(m);
    return true;
}

static bool verify_range(const uint8_t* p, uint64_t base, uint64_t n) {
    for (uint64_t i = 0; i < n; ++i) {
        if (p[i] != pattern(base + i)) return false;
    }
    return true;
}

static void test_basics() {
    CHECK(page_size() >= 4096);
    CHECK((page_size() & (page_size() - 1)) == 0);
    CHECK(total_ram_bytes() > 0);
    CHECK(process_rss_bytes() > 0);
    CHECK(!exe_path().empty());
    CHECK(exe_path().rfind(exe_dir(), 0) == 0);
    CHECK(!config_dir().empty());
    CHECK(!cache_dir().empty());
    CHECK(!temp_dir().empty());
    sleep_ms(1);
}

static void test_read_write() {
    const std::string path = tmp_path("aulrai-plat-rw-" + std::to_string(TEST_GETPID()) + ".bin");
    const uint64_t size = 64 * 1024;
    CHECK(write_pattern(path, size));

    uint64_t got_size = 0;
    CHECK(file_size(path, got_size));
    CHECK(got_size == size);
    uint64_t mtime = 0;
    CHECK(file_mtime_ns(path, mtime));
    CHECK(mtime > 0);

    // Whole-file read-only map (size=0, writable=false).
    std::string err;
    MappedFile m;
    CHECK(map_file(path, 0, 0, 0, false, false, m, err));
    CHECK(m.size == size);
    CHECK(m.data != nullptr);
    CHECK(verify_range(m.data, 0, size));
    unmap_file(m);

    // Modify through a writable map, flush, then re-read.
    CHECK(map_file(path, 0, size, 0, true, true, m, err));
    for (uint64_t i = 0; i < size; i += 1024) m.data[i] ^= 0x5a;
    CHECK(flush_file(m, err));
    unmap_file(m);

    MappedFile r;
    CHECK(map_file(path, 0, 0, 0, false, false, r, err));
    CHECK(r.size == size);
    for (uint64_t i = 0; i < size; i += 1024) CHECK(r.data[i] == (uint8_t)(pattern(i) ^ 0x5a));
    for (uint64_t i = 1; i < size; i += 1024) CHECK(r.data[i] == pattern(i));
    unmap_file(r);

    // Partial map through offset (the write above flipped every 1024th byte).
    MappedFile p;
    CHECK(map_file(path, 4096, 8192, 0, false, false, p, err));
    CHECK(p.size == 8192);
    {
        bool ok = true;
        for (uint64_t i = 0; i < 8192; ++i) {
            uint64_t abs = 4096 + i;
            uint8_t want = pattern(abs);
            if (abs % 1024 == 0) want ^= 0x5a;
            if (p.data[i] != want) {
                ok = false;
                break;
            }
        }
        CHECK(ok);
    }
    unmap_file(p);

    remove_file(path);
}

static void test_alignment() {
    const std::string path = tmp_path("aulrai-plat-align-" + std::to_string(TEST_GETPID()) + ".bin");
    const uint64_t file_size_bytes = 5ull << 20; // 5 MiB (room for 2 MiB alignment)
    CHECK(write_pattern(path, file_size_bytes));

    const struct {
        uint64_t offset;
        uint64_t size;
        uint64_t align;
    } cases[] = {
        {65536, 256 * 1024, 4096},
        {512 * 1024, 256 * 1024, 65536},
        {1024 * 1024, 128 * 1024, 128 * 1024},
        {2ull * 1024 * 1024, 512 * 1024, 2ull * 1024 * 1024},
    };

    for (const auto& c : cases) {
        std::string err;
        MappedFile m;
        CHECK_MSG(map_file(path, c.offset, c.size, c.align, false, false, m, err), err);
        if (m.data) {
            CHECK(reinterpret_cast<uintptr_t>(m.data) % c.align == 0);
            CHECK(m.size == c.size);
            // data[0] must be file byte `offset`, not a page-shifted view.
            CHECK(m.data[0] == pattern(c.offset));
            CHECK(m.data[0] != pattern(c.offset - 4096));
            CHECK(m.data[0] != pattern(c.offset + 4096));
            CHECK(m.data[c.size - 1] == pattern(c.offset + c.size - 1));
            CHECK(verify_range(m.data, c.offset, c.size));
            // align > 64 KiB must be a real mapping, never a heap copy.
            if (c.align > 65536) CHECK(m.native != -1);
            unmap_file(m);
        }

        // Writable path for every alignment, including 128K/2M.
        MappedFile w;
        CHECK_MSG(map_file(path, c.offset, c.size, c.align, true, true, w, err), err);
        if (w.data) {
            CHECK(reinterpret_cast<uintptr_t>(w.data) % c.align == 0);
            for (uint64_t i = 0; i < c.size; i += 7) {
                w.data[i] = (uint8_t)(pattern(c.offset + i) ^ 0x3c);
            }
            CHECK(flush_file(w, err));
            if (c.align > 65536) CHECK(w.native != -1);
            unmap_file(w);
        }

        MappedFile r;
        CHECK(map_file(path, c.offset, c.size, c.align, false, false, r, err));
        if (r.data) {
            bool ok = true;
            for (uint64_t i = 0; i < c.size; i += 7) {
                if (r.data[i] != (uint8_t)(pattern(c.offset + i) ^ 0x3c)) {
                    ok = false;
                    break;
                }
            }
            for (uint64_t i = 1; i < c.size && ok; i += 7) {
                if (r.data[i] != pattern(c.offset + i)) {
                    ok = false;
                    break;
                }
            }
            CHECK(ok);
            unmap_file(r);
        }
    }

    remove_file(path);
}

// B1 regression: `data` must correspond exactly to the requested offset while
// satisfying the alignment; offsets that are not multiples of align are
// rejected.
static void test_offset_contract() {
    const std::string path =
        tmp_path("aulrai-plat-offset-" + std::to_string(TEST_GETPID()) + ".bin");
    const uint64_t file_size_bytes = 256 * 1024;
    CHECK(write_pattern(path, file_size_bytes));

    const struct {
        uint64_t offset;
        uint64_t size;
        uint64_t align;
    } ok_cases[] = {
        {65536, 65536, 65536},
        {65536, 65536, 4096},
        {131072, 65536, 65536},
        {0, 4096, 4096},
    };
    for (const auto& c : ok_cases) {
        std::string err;
        MappedFile m;
        CHECK_MSG(map_file(path, c.offset, c.size, c.align, false, false, m, err), err);
        if (m.data) {
            CHECK(reinterpret_cast<uintptr_t>(m.data) % c.align == 0);
            CHECK(m.size == c.size);
            CHECK(m.data[0] == pattern(c.offset));
            if (c.offset >= 4096) CHECK(m.data[0] != pattern(c.offset - 4096));
            CHECK(m.data[c.size - 1] == pattern(c.offset + c.size - 1));
            unmap_file(m);
        }
    }

    const struct {
        uint64_t offset;
        uint64_t align;
    } bad_cases[] = {
        {65536 + 4096, 65536}, // not a multiple of 64 KiB
        {65536 - 4096, 65536},
        {65535, 4096},         // not a multiple of 4 KiB
        {4097, 4096},
    };
    for (const auto& c : bad_cases) {
        std::string err;
        MappedFile m;
        bool ok = map_file(path, c.offset, 4096, c.align, false, false, m, err);
        CHECK(!ok);
        CHECK(!err.empty());
        CHECK(m.data == nullptr);
    }

    remove_file(path);
}

static void test_truncate_and_flush() {
    const std::string path = tmp_path("aulrai-plat-trunc-" + std::to_string(TEST_GETPID()) + ".bin");
    std::string err;
    CHECK(resize_file(path, 8192, err));

    MappedFile m;
    CHECK(map_file(path, 0, 8192, 0, true, false, m, err));
    std::memset(m.data, 0x33, 8192);
    CHECK(flush_file(m, err));
    unmap_file(m);

    CHECK(resize_file(path, 3000, err));
    uint64_t sz = 0;
    CHECK(file_size(path, sz));
    CHECK(sz == 3000);

    MappedFile r;
    CHECK(map_file(path, 0, 0, 0, false, false, r, err));
    CHECK(r.size == 3000);
    CHECK(r.data[0] == 0x33);
    CHECK(r.data[2999] == 0x33);
    unmap_file(r);

    // Grow again (holes read as zero) and check the whole-file map follows.
    CHECK(resize_file(path, 500000, err));
    CHECK(file_size(path, sz));
    CHECK(sz == 500000);
    MappedFile g;
    CHECK(map_file(path, 0, 0, 0, false, false, g, err));
    CHECK(g.size == 500000);
    CHECK(g.data[0] == 0x33);
    CHECK(g.data[499999] == 0);
    unmap_file(g);

    remove_file(path);
}

static void test_missing() {
    const std::string path =
        tmp_path("aulrai-plat-missing-" + std::to_string(TEST_GETPID()) + ".bin");
    remove_file(path);

    std::string err = "sentinel";
    MappedFile m;
    bool ok = map_file(path, 0, 64, 0, false, false, m, err);
    CHECK(!ok);
    CHECK(!err.empty());
    CHECK(err != "sentinel");
    CHECK(m.data == nullptr);

    uint64_t v = 12345;
    CHECK(!file_size(path, v));
    CHECK(!file_mtime_ns(path, v));
}

static void test_utf8_path() {
    const std::string name =
        "aulrai-plat-utf8-" + std::to_string(TEST_GETPID()) + "-\xCE\xBB-\xE6\x96\x87.bin";
    const std::string path = tmp_path(name);
    remove_file(path);

    const uint64_t size = 4096;
    CHECK(write_pattern(path, size));

    std::string err;
    MappedFile m;
    CHECK_MSG(map_file(path, 0, size, 4096, false, false, m, err), err);
    CHECK(verify_range(m.data, 0, size));
    CHECK(reinterpret_cast<uintptr_t>(m.data) % 4096 == 0);
    unmap_file(m);

    CHECK(resize_file(path, size + 100, err)); // resize through the same UTF-8 name
    uint64_t got = 0;
    CHECK(file_size(path, got));
    CHECK(got == size + 100);

    remove_file(path);
}

static void test_sparse_4gib() {
#if defined(_WIN32)
    std::printf("SKIP >4GiB sparse test on Windows (SetEndOfFile allocates)\n");
#else
    const std::string path =
        tmp_path("aulrai-plat-sparse-" + std::to_string(TEST_GETPID()) + ".bin");
    remove_file(path);

    const uint64_t five_gib = 5ull << 30;
    std::string err;
    if (!resize_file(path, five_gib, err)) {
        std::printf("SKIP >4GiB sparse test: resize_file failed: %s\n", err.c_str());
        remove_file(path);
        return;
    }
    uint64_t sz = 0;
    CHECK(file_size(path, sz));
    if (sz != five_gib) {
        std::printf("SKIP >4GiB sparse test: filesystem not sparse (size %llu)\n",
                    (unsigned long long)sz);
        remove_file(path);
        return;
    }

    const uint64_t offset = 4ull << 30;
    MappedFile m;
    if (!map_file(path, offset, 4096, 4096, false, false, m, err)) {
        std::printf("SKIP >4GiB sparse test: map beyond 4GiB failed: %s\n", err.c_str());
        remove_file(path);
        return;
    }
    bool all_zero = true;
    for (uint64_t i = 0; i < 4096; ++i) {
        if (m.data[i] != 0) {
            all_zero = false;
            break;
        }
    }
    CHECK(all_zero);
    unmap_file(m);
    remove_file(path);
#endif
}

#if defined(_WIN32)
// Failure-injection coverage for the CreateFileMappingW fallback guard:
// AULTRAI_PLAT_FORCE_MAP_FAIL makes the mapping call fail. align <= 64 KiB may
// heap-copy read-only; align > 64 KiB must fail, never heap-copy.
static void test_windows_heap_guard() {
    const std::string path =
        tmp_path("aulrai-plat-guard-" + std::to_string(TEST_GETPID()) + ".bin");
    CHECK(write_pattern(path, 5ull << 20));

    _putenv_s("AULTRAI_PLAT_FORCE_MAP_FAIL", "1");

    {
        std::string err;
        MappedFile m;
        CHECK_MSG(map_file(path, 65536, 65536, 65536, false, false, m, err), err);
        if (m.data) {
            CHECK(m.native == -1); // documented heap fallback for <= 64 KiB
            CHECK(m.data[0] == pattern(65536));
            unmap_file(m);
        }
    }
    {
        std::string err;
        MappedFile m;
        bool ok = map_file(path, 131072, 65536, 131072, false, false, m, err);
        CHECK(!ok);
        CHECK(!err.empty());
        CHECK(m.data == nullptr);
    }

    _putenv_s("AULTRAI_PLAT_FORCE_MAP_FAIL", "");
    remove_file(path);
}
#endif

// Weight-cache layout: q blob and every import window must be host-import
// aligned; mirrors the Windows branch of Engine::wq_open_cache().
static void test_weight_cache_layout() {
    const uint64_t hdr = 65536, q = (2ull << 30) + 12345, s = (7ull << 20) + 3,
                   wsc = (3ull << 20) + 77;
    const uint64_t aligns[] = {1, 4096, 65536, 2ull << 20};
    for (uint64_t a : aligns) {
        const aul::WqCacheLayout l = aul::wq_cache_layout(q, s, wsc, a, hdr);
        CHECK(l.blob_start == aul::wq_round_up(hdr, a) && l.blob_start % a == 0);
        CHECK(l.q_pad == aul::wq_round_up(q, a) && l.q_pad % a == 0);
        CHECK(l.q_pad >= q && l.q_pad - q < a);
        CHECK(l.side_off == l.blob_start + l.q_pad && l.wsc_off == l.side_off + s);
        CHECK(l.want == l.wsc_off + wsc);
    }
    CHECK(aul::wq_cache_layout(q, s, wsc, 4096, hdr).side_off != hdr + q); // old raw layout
}

int main() {
    std::printf("aulrai platform test\n");
    test_basics();
    test_read_write();
    test_alignment();
    test_offset_contract();
    test_truncate_and_flush();
    test_missing();
    test_utf8_path();
    test_sparse_4gib();
    test_weight_cache_layout();
#if defined(_WIN32)
    test_windows_heap_guard();
#endif

    std::printf("platform test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
