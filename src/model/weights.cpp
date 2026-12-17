// Weight storage: activation arena layout + the mmap-backed quant blob
// (chunk import, host caching, read/write through views).
#define NOMINMAX
#include "model.h"
#include "model/internal.h"
#include "model/ds41_streamer.h"
#include "model/load_error.h"
#include "model/ctx_budget.h"
#include "model/inkling_layout.h"
#include "model/wq_cache_layout.h"
#include "vk/iq3s_grid.h"
#include "vk/iq3xxs_tables.h"
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <set>
#include <string>
#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
#include <cerrno>
#endif

namespace aul {

// Queried in vk_ctx.cpp (LIN-004); declared here to avoid touching vk_ctx.h.
uint64_t host_import_alignment(const VkCtx&);
bool host_import_available(const VkCtx&);

static uint64_t round_up_u64(uint64_t v, uint64_t a) {
    if (a <= 1) return v;
    return (v + a - 1) & ~(a - 1);
}

// Inkling KV/conv slot -> physical layer (design §4): slots 0..n_layers-1 are
// the physical layers; each extra pass owns one slot per core layer, so
// slot 24..35 -> 6..17 (pass 1) and 36..47 -> 6..17 (pass 2).
int inkling_slot_phys(const Engine::Cfg& cfg, int slot) {
    if (slot < cfg.n_layers) return slot;
    const int core = cfg.ink.loop_end - cfg.ink.loop_start;
    return cfg.ink.loop_start + (slot - cfg.n_layers) % core;
}

struct WqCacheHdr {
    char magic[8];      // "AULTRAIB"
    uint32_t version;   // 3
    uint32_t hdr_bytes; // 64 KiB (keeps the blob 64 KiB aligned)
    uint64_t q_bytes, s_bytes, wf_bytes;
    uint64_t key;
    uint32_t chunk_bytes;
    uint32_t ready;     // 1 = repack finished; a partial file is not reused
    uint64_t blob_offset; // 0 = legacy 65536; else multiple of host-import align
    uint64_t side_off;  // file offset of the ws_ scale sidecar (s_bytes)
    uint64_t wsc_off;   // file offset of the wsc_ sidecar (wsc_bytes)
    uint64_t wsc_bytes; // compact expert side-data bytes
};
static uint64_t total_phys_bytes() {
    return plat::total_ram_bytes();
}
bool Engine::wq_open_cache(uint64_t q, uint64_t s, uint64_t wf) {
    // Big-model mode: the packed blob stays in a disk file and is imported as
    // host memory, so only the pages the GPU touches are resident. `stream_weights_`
    // (UI/CLI) or the old AULTRAI_WEIGHT_CACHE=1 env turns it on.
    if (!stream_weights_ && !getenv("AULTRAI_WEIGHT_CACHE")) return false;
    const uint64_t hdr = 65536;
    wq_cache_path_ = model_path_ + ".aultrai";

#ifdef _WIN32
    WIN32_FILE_ATTRIBUTE_DATA fad{};
    if (!GetFileAttributesExA(model_path_.c_str(), GetFileExInfoStandard, &fad)) return false;
    const uint64_t fsize = ((uint64_t)fad.nFileSizeHigh << 32) | fad.nFileSizeLow;
    const uint64_t fmtime =
        ((uint64_t)fad.ftLastWriteTime.dwHighDateTime << 32) | fad.ftLastWriteTime.dwLowDateTime;
#else
    uint64_t fsize = 0, fmtime = 0;
    if (!plat::file_size(model_path_, fsize) || !plat::file_mtime_ns(model_path_, fmtime))
        return false;
#endif
    // invalidate when the GGUF, the arch, the native-4bit choice or the sizes change
    uint64_t key = fsize * 1000003ull ^ fmtime ^ (uint64_t)q ^ ((uint64_t)s << 17);
    for (char c : arch_) key = key * 131ull + (uint8_t)c;
    if (native_q4k_) key ^= 0x9E3779B97F4A7C15ull;
    // Dense IQ2_XXS layout choice (66 B compact fmt 14 vs 80 B fmt 7): keep the
    // cache key tied to the layout decision so an old blob is never reused.
    if (caps_.iq2_c66) key ^= 0x2545F4914F6CDD1Dull;
    // Native dense Q6_K layout (sep_qkv / Muse): invalidate old Q8_0-expanded cache.
    if (caps_.sep_qkv) key ^= 0x517CC1B727220A95ull;

#ifdef _WIN32
    wq_import_align_ = host_import_alignment(vk);
    const uint64_t align = wq_import_align_ > 1 ? wq_import_align_ : 1;
    if (q > UINT64_MAX - (align - 1)) {
        logi("[mem] weight cache: q_bytes overflow -> RAM blob");
        return false;
    }
    const WqCacheLayout layout = wq_cache_layout(q, s, wsc_bytes_, wq_import_align_, hdr);
    const uint64_t blob_start = layout.blob_start;
    const uint64_t q_pad = layout.q_pad;
    if (blob_start > UINT64_MAX - q_pad) {
        logi("[mem] weight cache: cache size overflow -> RAM blob");
        return false;
    }
    const uint64_t side_off = layout.side_off;
    const uint64_t wsc_off = layout.wsc_off;
    const uint64_t want = layout.want;
    wq_side_off_ = side_off;
    wq_wsc_off_ = wsc_off;
    wq_side_bytes_ = s;
    HANDLE h = CreateFileA(wq_cache_path_.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ,
                           nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        logi("[mem] weight cache: cannot open %s (err %lu) -> RAM blob", wq_cache_path_.c_str(),
             GetLastError());
        return false;
    }
    bool valid = false;
    LARGE_INTEGER sz{};
    if (GetFileSizeEx(h, &sz) && (uint64_t)sz.QuadPart >= want) {
        WqCacheHdr hh{};
        DWORD got = 0;
        SetFilePointer(h, 0, nullptr, FILE_BEGIN);
        if (ReadFile(h, &hh, sizeof(hh), &got, nullptr) && got == sizeof(hh) &&
            !memcmp(hh.magic, "AULTRAIB", 8) && hh.version == 3 && hh.ready == 1 &&
            hh.hdr_bytes == (uint32_t)hdr &&
            hh.q_bytes == q && hh.s_bytes == s && hh.wf_bytes == wf && hh.key == key &&
            hh.side_off == side_off && hh.wsc_off == wsc_off &&
            hh.wsc_bytes == wsc_bytes_ && hh.blob_offset == blob_start)
            valid = true;
    }
    if (!valid) {
        LARGE_INTEGER li{};
        li.QuadPart = (LONGLONG)want;
        if (!SetFilePointerEx(h, li, nullptr, FILE_BEGIN) || !SetEndOfFile(h)) {
            logi("[mem] weight cache: cannot size %s to %.1f GB (err %lu, free %.1f GB) -> RAM blob",
                 wq_cache_path_.c_str(), (double)want / 1e9, GetLastError(),
                 (double)((uint64_t)(want - GetFileSize(h, nullptr))) / 1e9);
            CloseHandle(h);
            return false;
        }
        WqCacheHdr hh{};
        memcpy(hh.magic, "AULTRAIB", 8);
        hh.version = 3;
        hh.hdr_bytes = (uint32_t)hdr;
        hh.q_bytes = q;
        hh.s_bytes = s;
        hh.wf_bytes = wf;
        hh.key = key;
        hh.chunk_bytes = (uint32_t)kWqChunkBytes;
        hh.ready = 0; // set by wq_commit_cache() once repack has written every tensor
        hh.blob_offset = blob_start;
        hh.side_off = side_off;
        hh.wsc_off = wsc_off;
        hh.wsc_bytes = wsc_bytes_;
        DWORD wr = 0;
        SetFilePointer(h, 0, nullptr, FILE_BEGIN);
        if (!WriteFile(h, &hh, sizeof(hh), &wr, nullptr)) {
            CloseHandle(h);
            return false;
        }
        logi("[mem] weight cache: creating %s (%.1f GB, one-time write during repack)",
             wq_cache_path_.c_str(), (double)want / 1e9);
    } else {
        logi("[mem] weight cache: reusing %s (%.1f GB, mmap)", wq_cache_path_.c_str(),
             (double)want / 1e9);
    }
    HANDLE m = CreateFileMappingA(h, nullptr, PAGE_READWRITE, (DWORD)(want >> 32),
                                  (DWORD)(want & 0xFFFFFFFFull), nullptr);
    if (!m) {
        CloseHandle(h);
        return false;
    }
    void* view = MapViewOfFile(m, FILE_MAP_READ | FILE_MAP_WRITE, 0, 0, 0);
    CloseHandle(m);
    if (!view) {
        CloseHandle(h);
        return false;
    }
    wq_file_ = (void*)h;
    wq_view_ = view;
    wq_view_size_ = (size_t)want;
    wq_map_ = (uint8_t*)view + blob_start;
    wq_blob_start_ = blob_start;
#else
    // POSIX: hold an exclusive advisory lock for the whole cache lifetime. A
    // second process (bench vs server, two repacks) backs off to a RAM blob
    // instead of corrupting the cache.
    wq_import_align_ = host_import_alignment(vk);
    const uint64_t A = wq_import_align_;
    const uint64_t align = A > 1 ? A : 1;
    if (q > UINT64_MAX - (align - 1)) {
        logi("[mem] weight cache: q_bytes overflow -> RAM blob");
        return false;
    }
    const uint64_t blob_start = (align <= hdr) ? hdr : round_up_u64(hdr, align);
    const uint64_t q_pad = round_up_u64(q, align);
    if (blob_start > UINT64_MAX - q_pad) {
        logi("[mem] weight cache: cache size overflow -> RAM blob");
        return false;
    }
    const uint64_t side_off = blob_start + q_pad;
    const uint64_t wsc_off = side_off + s;
    const uint64_t want = wsc_off + wsc_bytes_;
    wq_side_off_ = side_off;
    wq_wsc_off_ = wsc_off;
    wq_side_bytes_ = s;

    int lock_fd = ::open(wq_cache_path_.c_str(), O_RDWR | O_CREAT, 0644);
    if (lock_fd < 0) {
        logi("[mem] weight cache: cannot open %s (%s) -> RAM blob", wq_cache_path_.c_str(),
             strerror(errno));
        return false;
    }
    if (::flock(lock_fd, LOCK_EX | LOCK_NB) != 0) {
        logi("[mem] weight cache: %s is locked by another writer (%s) -> RAM blob",
             wq_cache_path_.c_str(), strerror(errno));
        ::close(lock_fd);
        return false;
    }

    bool valid = false;
    struct stat st {};
    if (::fstat(lock_fd, &st) == 0 && (uint64_t)st.st_size >= want) {
        WqCacheHdr hh{};
        const ssize_t got = ::pread(lock_fd, &hh, sizeof(hh), 0);
        const uint64_t recorded = hh.blob_offset ? hh.blob_offset : hdr;
        if (got == (ssize_t)sizeof(hh) && !memcmp(hh.magic, "AULTRAIB", 8) &&
            hh.version == 3 && hh.ready == 1 && hh.hdr_bytes == (uint32_t)hdr &&
            hh.q_bytes == q && hh.s_bytes == s && hh.wf_bytes == wf && hh.key == key &&
            hh.chunk_bytes == (uint32_t)kWqChunkBytes && recorded == blob_start &&
            hh.side_off == side_off && hh.wsc_off == wsc_off && hh.wsc_bytes == wsc_bytes_)
            valid = true;
    }
    if (!valid) {
        uint64_t fsize_now = (uint64_t)(st.st_size > 0 ? st.st_size : 0);
        struct statvfs vfs {};
        if (want > fsize_now && ::statvfs(wq_cache_path_.c_str(), &vfs) == 0) {
            const uint64_t avail = (uint64_t)vfs.f_bavail * (uint64_t)vfs.f_frsize;
            if (avail < want - fsize_now) {
                logi("[mem] weight cache: need %.1f GB, only %.1f GB free on %s -> RAM blob",
                     (double)(want - fsize_now) / 1e9, (double)avail / 1e9,
                     wq_cache_path_.c_str());
                ::close(lock_fd);
                return false;
            }
        }
        std::string err;
        if (!plat::resize_file(wq_cache_path_, want, err)) {
            logi("[mem] weight cache: cannot size %s to %.1f GB (%s) -> RAM blob",
                 wq_cache_path_.c_str(), (double)want / 1e9, err.c_str());
            ::close(lock_fd);
            return false;
        }
        WqCacheHdr hh{};
        memcpy(hh.magic, "AULTRAIB", 8);
        hh.version = 3;
        hh.hdr_bytes = (uint32_t)hdr;
        hh.q_bytes = q;
        hh.s_bytes = s;
        hh.wf_bytes = wf;
        hh.key = key;
        hh.chunk_bytes = (uint32_t)kWqChunkBytes;
        hh.ready = 0;
        hh.blob_offset = blob_start;
        hh.side_off = side_off;
        hh.wsc_off = wsc_off;
        hh.wsc_bytes = wsc_bytes_;
        if (::pwrite(lock_fd, &hh, sizeof(hh), 0) != (ssize_t)sizeof(hh) ||
            ::fsync(lock_fd) != 0) {
            logi("[mem] weight cache: cannot write header of %s (%s) -> RAM blob",
                 wq_cache_path_.c_str(), strerror(errno));
            ::close(lock_fd);
            return false;
        }
        logi("[mem] weight cache: creating %s (%.1f GB, blob @ %llu B, align %llu)",
             wq_cache_path_.c_str(), (double)want / 1e9, (unsigned long long)blob_start,
             (unsigned long long)align);
    } else {
        logi("[mem] weight cache: reusing %s (%.1f GB, blob @ %llu B, align %llu)",
             wq_cache_path_.c_str(), (double)want / 1e9, (unsigned long long)blob_start,
             (unsigned long long)align);
    }

    plat::MappedFile mf;
    std::string merr;
    if (!plat::map_file(wq_cache_path_, blob_start, q_pad, align, true, true, mf, merr)) {
        logi("[mem] weight cache: map %s failed (%s) -> RAM blob", wq_cache_path_.c_str(),
             merr.c_str());
        ::close(lock_fd);
        return false;
    }
    wq_map_info_ = mf;
    wq_lock_fd_ = lock_fd;
    wq_view_ = mf.base;
    wq_view_size_ = (size_t)mf.mapped_len;
    wq_map_ = mf.data;
    wq_blob_start_ = blob_start;
#endif
    wq_blob_bytes_ = q;
    wq_file_mode_ = true;
    wq_cache_valid_ = valid; // valid -> repack only re-computes offsets
    if (stream_weights_ && ram_budget_bytes_ == 0) {
        const uint64_t total = total_phys_bytes();
        ram_budget_bytes_ = (weight_cache_gb_ > 0) ? ((uint64_t)weight_cache_gb_ << 30) : (total / 2);
        if (ram_budget_bytes_ < (1ull << 30)) ram_budget_bytes_ = 1ull << 30;
        if (total && ram_budget_bytes_ > total) ram_budget_bytes_ = total;
        logi("[mem] big-model mode: weights %.1f GB on disk, RAM cache %.1f GB (of %.1f GB)",
             (double)q / 1e9, (double)ram_budget_bytes_ / 1e9, (double)total / 1e9);
    }
    return true;
}

// Sidecar arrays (Q6_K/Q8_0 scales in ws_, IQ3 compact expert data in wsc_) are
// written by the repack but live outside the q blob. Persist them in the cache
// file; otherwise a reuse load skips the repack and runs with zeroed scales.
bool Engine::wq_store_sidecars() {
    if (!wq_file_mode_) return true;
    auto wr = [&](uint64_t off, const void* src, uint64_t n) -> bool {
        if (!n) return true;
#ifdef _WIN32
        HANDLE h = (HANDLE)wq_file_;
        if (!h) return false;
        LARGE_INTEGER li{};
        li.QuadPart = (LONGLONG)off;
        if (!SetFilePointerEx(h, li, nullptr, FILE_BEGIN)) return false;
        const uint8_t* p = (const uint8_t*)src;
        while (n) {
            DWORD chunk = (DWORD)std::min<uint64_t>(n, 256ull << 20);
            DWORD done = 0;
            if (!WriteFile(h, p, chunk, &done, nullptr) || done != chunk) return false;
            p += done;
            n -= done;
        }
#else
        const uint8_t* p = (const uint8_t*)src;
        while (n) {
            ssize_t w = ::pwrite(wq_lock_fd_, p, (size_t)n, (off_t)off);
            if (w <= 0) return false;
            p += w;
            n -= (uint64_t)w;
            off += (uint64_t)w;
        }
#endif
        return true;
    };
    return wr(wq_side_off_, ws_.ptr, wq_side_bytes_) &&
           wr(wq_wsc_off_, wsc_.ptr, wsc_bytes_);
}

void Engine::wq_load_sidecars() {
    if (!wq_file_mode_ || !wq_cache_valid_) return;
    auto rd = [&](uint64_t off, void* dst, uint64_t n) {
        if (!n) return;
#ifdef _WIN32
        HANDLE h = (HANDLE)wq_file_;
        if (!h) fail("weight cache: no file handle for sidecars");
        LARGE_INTEGER li{};
        li.QuadPart = (LONGLONG)off;
        if (!SetFilePointerEx(h, li, nullptr, FILE_BEGIN))
            fail("weight cache: seek failed (%s); delete the .aultrai cache",
                 wq_cache_path_.c_str());
        uint8_t* p = (uint8_t*)dst;
        while (n) {
            DWORD chunk = (DWORD)std::min<uint64_t>(n, 256ull << 20);
            DWORD got = 0;
            if (!ReadFile(h, p, chunk, &got, nullptr) || got != chunk)
                fail("weight cache: sidecar read failed (%s); delete the .aultrai cache",
                     wq_cache_path_.c_str());
            p += got;
            n -= got;
        }
#else
        uint8_t* p = (uint8_t*)dst;
        while (n) {
            ssize_t g = ::pread(wq_lock_fd_, p, (size_t)n, (off_t)off);
            if (g <= 0)
                fail("weight cache: sidecar read failed (%s); delete the .aultrai cache",
                     wq_cache_path_.c_str());
            p += g;
            n -= (uint64_t)g;
            off += (uint64_t)g;
        }
#endif
    };
    rd(wq_side_off_, ws_.ptr, wq_side_bytes_);
    rd(wq_wsc_off_, wsc_.ptr, wsc_bytes_);
}

// Rewrite the header with ready=1 only after every tensor has been written, so a
// crash in the middle of a multi-GB repack can never be mistaken for a valid cache.
void Engine::wq_commit_cache() {
    if (!wq_file_mode_ || !wq_view_) return;
#ifdef _WIN32
    if (!wq_file_) return;
    HANDLE h = (HANDLE)wq_file_;
    WqCacheHdr hh{};
    DWORD got = 0;
    SetFilePointer(h, 0, nullptr, FILE_BEGIN);
    if (!ReadFile(h, &hh, sizeof(hh), &got, nullptr) || got != sizeof(hh)) return;
    if (memcmp(hh.magic, "AULTRAIB", 8) != 0) return;
    FlushViewOfFile(wq_view_, 0); // every blob page on disk before the ready flag
    if (!wq_store_sidecars()) {
        logi("[mem] big-model cache: sidecar write failed; NOT setting ready=1");
        return;
    }
    // sidecars durable before ready=1; the view was flushed above, so this is
    // a small flush, not a second pass over the whole multi-GB blob
    if (!FlushFileBuffers(h)) return;
    hh.ready = 1;
    SetFilePointer(h, 0, nullptr, FILE_BEGIN);
    DWORD wr = 0;
    if (WriteFile(h, &hh, sizeof(hh), &wr, nullptr)) {
        FlushFileBuffers(h);
        logi("[mem] big-model cache: committed (%s)", wq_cache_path_.c_str());
    }
#else
    if (wq_lock_fd_ < 0) return;
    std::string err;
    // msync(MS_SYNC)+fsync: every blob page is durable before ready=1.
    if (!plat::flush_file(wq_map_info_, err)) {
        logi("[mem] big-model cache: flush failed (%s); NOT setting ready=1", err.c_str());
        return;
    }
    if (!wq_store_sidecars()) {
        logi("[mem] big-model cache: sidecar write failed; NOT setting ready=1");
        return;
    }
    WqCacheHdr hh{};
    if (::pread(wq_lock_fd_, &hh, sizeof(hh), 0) != (ssize_t)sizeof(hh)) return;
    if (memcmp(hh.magic, "AULTRAIB", 8) != 0) return;
    hh.ready = 1;
    if (::pwrite(wq_lock_fd_, &hh, sizeof(hh), 0) == (ssize_t)sizeof(hh) &&
        ::fsync(wq_lock_fd_) == 0)
        logi("[mem] big-model cache: committed (%s)", wq_cache_path_.c_str());
    else
        logi("[mem] big-model cache: ready=1 write failed (%s)", strerror(errno));
#endif
}

void Engine::trim_memory(int force) {
    if (!ram_budget_bytes_) return;
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc{};
    if (!GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) return;
    const uint64_t ws = (uint64_t)pmc.WorkingSetSize;
    // Do NOT call SetProcessWorkingSetSize here while the weights are imported
    // host memory: evicting those pages from under the GPU produced garbage
    // tokens (observed 2026-11-03). The low memory priority set in
    // start_ram_guard still lets Windows reclaim them under pressure; the real
    // budget needs the future expert-slot cache, not process trimming.
    if (getenv("AULTRAI_TRIM_LOG"))
        logi("[mem] guard: WS %.2f GB (budget %.2f GB) - no trim (host-imported weights)",
             (double)ws / 1e9, (double)ram_budget_bytes_ / 1e9);
#else
    const uint64_t ws = plat::process_rss_bytes();
    if (getenv("AULTRAI_TRIM_LOG"))
        logi("[mem] guard: RSS %.2f GB (budget %.2f GB) - no trim (host-imported weights)",
             (double)ws / 1e9, (double)ram_budget_bytes_ / 1e9);
    (void)force;
#endif
}

#ifdef _WIN32
static DWORD WINAPI trim_proc(LPVOID p) {
    Engine* e = (Engine*)p;
    while (!e->trim_should_stop()) {
        Sleep(1000);
        e->trim_memory(0);
    }
    return 0;
}
#endif

void Engine::start_ram_guard() {
#ifdef _WIN32
    if (!ram_budget_bytes_ || !wq_file_mode_ || trim_thread_) return;
    // Let Windows prefer our mapped weight pages when memory is tight.
    MEMORY_PRIORITY_INFORMATION mpi{};
    mpi.MemoryPriority = MEMORY_PRIORITY_VERY_LOW;
    SetProcessInformation(GetCurrentProcess(), ProcessMemoryPriority, &mpi, sizeof(mpi));
    trim_stop_ = 0;
    trim_thread_ = CreateThread(nullptr, 0, trim_proc, this, 0, nullptr);
    if (!trim_thread_)
        logi("[mem] big-model mode: RAM guard thread could not start (err %lu)", GetLastError());
    else
        logi("[mem] big-model mode: RAM guard armed (%.1f GB), memory priority low",
             (double)ram_budget_bytes_ / 1e9);
    trim_memory(1);
    PROCESS_MEMORY_COUNTERS pmc{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        logi("[mem] guard: process working set %.2f GB (budget %.2f GB)",
             (double)pmc.WorkingSetSize / 1e9, (double)ram_budget_bytes_ / 1e9);
        if ((uint64_t)pmc.WorkingSetSize > ram_budget_bytes_ + (512ull << 20))
            logi("[mem] warning: working set %.1f GB is above the %.1f GB budget - the driver "
                 "appears to pin the imported weights; the budget is only advisory",
                 (double)pmc.WorkingSetSize / 1e9, (double)ram_budget_bytes_ / 1e9);
    }
#else
    if (!ram_budget_bytes_ || !wq_file_mode_ || trim_thread_.joinable()) return;
    trim_stop_.store(false);
    trim_thread_ = std::thread([this] {
        while (!trim_should_stop()) {
            plat::sleep_ms(1000);
            trim_memory(0);
        }
    });
    logi("[mem] big-model mode: RAM guard armed (%.1f GB, RSS %.1f GB)", (double)ram_budget_bytes_ / 1e9,
         (double)plat::process_rss_bytes() / 1e9);
    trim_memory(1);
#endif
}

void Engine::stop_ram_guard() {
#ifdef _WIN32
    if (!trim_thread_) return;
    trim_stop_ = 1;
    WaitForSingleObject((HANDLE)trim_thread_, 3000);
    CloseHandle((HANDLE)trim_thread_);
    trim_thread_ = nullptr;
#else
    trim_stop_.store(true);
    if (trim_thread_.joinable()) trim_thread_.join();
#endif
}

void Engine::wq_close_cache() {
#ifdef _WIN32
    if (wq_view_) {
        FlushViewOfFile(wq_view_, 0);
        UnmapViewOfFile(wq_view_);
        wq_view_ = nullptr;
        wq_map_ = nullptr;
    }
    if (wq_file_) {
        CloseHandle((HANDLE)wq_file_);
        wq_file_ = nullptr;
    }
#else
    if (wq_map_info_.native != -1 || wq_map_info_.base) {
        plat::unmap_file(wq_map_info_);
        wq_map_info_ = plat::MappedFile{};
    }
    if (wq_lock_fd_ >= 0) {
        ::close(wq_lock_fd_); // releases the flock
        wq_lock_fd_ = -1;
    }
    wq_view_ = nullptr;
    wq_map_ = nullptr;
#endif
    wq_file_mode_ = false;
}

// One Vulkan buffer per 2 GiB window of the mapping (maxMemoryAllocationSize).
void Engine::wq_import_chunks() {
    const uint64_t chunk = kWqChunkBytes;
    const uint64_t align = wq_import_align_ > 1 ? wq_import_align_ : 1;
    if (wq_blob_bytes_ > UINT64_MAX - (align - 1)) {
        logi("[mem] weights: blob size overflow with import alignment %llu -> RAM copy",
             (unsigned long long)align);
        wq_file_mode_ = false;
        return;
    }
    const uint64_t import_bytes = round_up_u64(wq_blob_bytes_, align);
    const int nchunks = (int)((import_bytes + chunk - 1) / chunk);
    if (nchunks > kWqChunks) {
        logi("[mem] weights: %d x 2 GiB chunks exceed the %d descriptor slots", nchunks, kWqChunks);
        wq_file_mode_ = false;
        return;
    }
    const bool force_ram = getenv("AULTRAI_NO_HOST_IMPORT") != nullptr;
    try {
        if (force_ram) fail("AULTRAI_NO_HOST_IMPORT=1");
        wq_ = vk.import_host(wq_map_, std::min<uint64_t>(import_bytes, chunk), "wq0");
        for (int c = 1; c < nchunks; c++) {
            const uint64_t off = (uint64_t)c * chunk;
            wqx_[c - 1] = vk.import_host(wq_map_ + off,
                                         std::min<uint64_t>(chunk, import_bytes - off), "wqx");
        }
        logi("[mem] weights: %d host-memory window(s) imported (page-cache backed, align %llu, "
             "%llu MB logical / %llu MB aligned)",
             nchunks, (unsigned long long)align, (unsigned long long)(wq_blob_bytes_ >> 20),
             (unsigned long long)(import_bytes >> 20));
        return;
    } catch (const std::exception& e) {
        logi("[mem] import failed (%s) -> falling back to a RAM copy (devlocal=0, ~25%% slower "
             "decode; delete %s or set AULTRAI_NO_HOST_IMPORT=1 to skip host import)",
             e.what(), wq_cache_path_.c_str());
    }
    wq_release(); // drop any partially imported windows before copying
    wq_file_mode_ = false;
    ram_budget_bytes_ = 0; // fallback copied the blob into RAM; there is nothing to trim
    const int logical_chunks = (int)((wq_blob_bytes_ + chunk - 1) / chunk);
    wq_ = vk.alloc(std::min<uint64_t>(wq_blob_bytes_, chunk), "wq0");
    memcpy(wq_.ptr, wq_map_, (size_t)std::min<uint64_t>(wq_blob_bytes_, chunk));
    for (int c = 1; c < logical_chunks; c++) {
        const uint64_t off = (uint64_t)c * chunk;
        const uint64_t sz = std::min<uint64_t>(chunk, wq_blob_bytes_ - off);
        wqx_[c - 1] = vk.alloc(sz, "wqx");
        memcpy(wqx_[c - 1].ptr, wq_map_ + off, (size_t)sz);
    }
}

uint8_t* Engine::wq_ptr(uint64_t off) {
    if (wq_file_mode_) {
        if (off >= wq_blob_bytes_) fail("weight offset %.2f GiB out of range", off / 1073741824.0);
        return wq_map_ + off;
    }
    int c = (int)(off / kWqChunkBytes);
    if (c >= kWqChunks) fail("weight offset %.2f GiB out of range", off / 1073741824.0);
    uint64_t in = off - (uint64_t)c * kWqChunkBytes;
    return (c == 0 ? (uint8_t*)wq_.ptr : (uint8_t*)wqx_[c - 1].ptr) + in;
}

void Engine::wq_read(void* dst, uint64_t off, size_t n) {
    if (wq_file_mode_) {
        if (off + n > wq_blob_bytes_) fail("weight read %.2f GiB out of range", off / 1073741824.0);
        memcpy(dst, wq_map_ + off, n);
        return;
    }
    uint8_t* d = (uint8_t*)dst;
    while (n) {
        int c = (int)(off / kWqChunkBytes);
        if (c >= kWqChunks) fail("weight read %.2f GiB out of range", off / 1073741824.0);
        uint64_t in = off - (uint64_t)c * kWqChunkBytes;
        uint64_t take = std::min<uint64_t>(n, kWqChunkBytes - in);
        const uint8_t* src = (c == 0 ? (const uint8_t*)wq_.ptr : (const uint8_t*)wqx_[c - 1].ptr) + in;
        memcpy(d, src, (size_t)take);
        d += take;
        off += take;
        n -= (size_t)take;
    }
}

void Engine::wq_write(uint64_t off, const void* src, size_t n) {
    if (wq_file_mode_) {
        if (off + n > wq_blob_bytes_)
            fail("weight write %.2f MB past the cache blob (%.2f MB)", (off + n) / 1048576.0,
                 wq_blob_bytes_ / 1048576.0);
        memcpy(wq_map_ + off, src, n);
        // First run: repack writes the whole blob. Trim every 1 GiB so a model
        // larger than RAM does not push the machine into the pagefile.
        if (ram_budget_bytes_ && off + n - wq_last_trim_ > (1ull << 30)) {
            wq_last_trim_ = off + n;
            trim_memory(0);
        }
        return;
    }
    const uint8_t* s = (const uint8_t*)src;
    while (n) {
        int c = (int)(off / kWqChunkBytes);
        if (c >= kWqChunks) fail("weight write %.2f GiB out of range", off / 1073741824.0);
        uint64_t in = off - (uint64_t)c * kWqChunkBytes;
        uint64_t take = std::min<uint64_t>(n, kWqChunkBytes - in);
        uint8_t* dst = (c == 0) ? (uint8_t*)wq_.ptr : (uint8_t*)wqx_[c - 1].ptr;
        uint64_t cap = (c == 0) ? wq_.size : wqx_[c - 1].size;
        if (in + take > cap)
            fail("weight write past chunk %d: in %.2f MB + take %.2f MB > cap %.2f MB",
                 c, in / 1048576.0, take / 1048576.0, cap / 1048576.0);
        memcpy(dst + in, s, (size_t)take);
        s += take;
        off += take;
        n -= (size_t)take;
    }
}

void Engine::wq_flush() {
    if (wq_file_mode_) {
        // Imported host pages are usually coherent; flush only if the driver
        // selected a non-coherent memory type (coherent flag from HOST_COHERENT).
        vk.flush(wq_);
        for (int c = 0; c < kWqChunks - 1; c++)
            if (wqx_[c].mem) vk.flush(wqx_[c]);
        return;
    }
    vk.flush(wq_);
    for (int c = 0; c < kWqChunks - 1; c++)
        if (wqx_[c].mem) vk.flush(wqx_[c]);
}

void Engine::wq_release() {
    vk.release(wq_);
    for (int c = 0; c < kWqChunks - 1; c++)
        if (wqx_[c].mem) vk.release(wqx_[c]);
}

static void add_ds41_weights_size(const GGUF& gguf, const Engine::Cfg& cfg,
                                  int layers_loaded, uint64_t& q8_bytes,
                                  uint64_t& s_bytes, uint64_t& wf_floats) {
    const uint64_t E = (uint64_t)cfg.n_embd;
    const uint64_t qlr = (uint64_t)cfg.ds41.q_lora_rank;
    const uint64_t hd = (uint64_t)cfg.head_dim;
    const uint64_t nh = (uint64_t)cfg.n_heads;
    const uint64_t nexp = (uint64_t)cfg.n_expert;
    const uint64_t hc = (uint64_t)std::max(1, cfg.hc_count);
    const uint64_t mix_hc = (2ull + hc) * hc;

    auto add_t = [&](const std::string& nm, bool allow_native) {
        const GGUFTensor* t = gguf.find(nm);
        if (!t || t->ne.empty()) return;
        const uint64_t cols = t->ne[0];
        uint64_t rows = 1;
        for (size_t d = 1; d < t->ne.size(); d++) rows *= std::max<uint64_t>(1, t->ne[d]);
        const uint32_t nrb = allow_native ? native_row_bytes(t->type) : 0u;
        if (nrb && (cols % 256u) == 0u) {
            q8_bytes += rows * (cols / 256u) * (uint64_t)nrb;
            if (t->type == 14) s_bytes += rows * (cols / 256u) * 2ull;
        } else {
            q8_bytes += rows * cols;
            s_bytes += rows * (cols / 32u) * 2ull;
        }
    };

    for (int i = 0; i < layers_loaded; i++) {
        const std::string p = "blk." + std::to_string(i) + ".";
        add_t(p + "attn_q_a.weight", true);
        add_t(p + "attn_q_b.weight", true);
        add_t(p + "attn_kv.weight", true);
        add_t(p + "attn_output_a.weight", true);
        add_t(p + "attn_output_b.weight", true);
        add_t(p + "ffn_gate_shexp.weight", true);
        add_t(p + "ffn_up_shexp.weight", true);
        add_t(p + "ffn_down_shexp.weight", true);
        if (gguf.find(p + "engram_kv.weight")) add_t(p + "engram_kv.weight", true);

        wf_floats += E + qlr + hd + E;
        if (gguf.find(p + "attn_sinks.weight")) wf_floats += nh;
        if (gguf.find(p + "ffn_gate_inp.weight")) wf_floats += nexp * E;
        if (gguf.find(p + "exp_probs_b.bias")) wf_floats += nexp;
        if (gguf.find(p + "exp_probs_b_vl.bias")) wf_floats += nexp;
        wf_floats += 2ull * (mix_hc * hc * E + mix_hc + 3ull);
        if (gguf.find(p + "attn_compressor_gate.weight")) wf_floats += E * hd;
        if (gguf.find(p + "attn_compressor_kv.weight")) wf_floats += E * hd;
        if (gguf.find(p + "attn_compressor_norm.weight")) wf_floats += hd;
        if (gguf.find(p + "indexer.proj.weight")) wf_floats += E * (uint64_t)cfg.ds41.index_n_heads;
        if (gguf.find(p + "indexer.attn_q_b.weight")) wf_floats += qlr * (uint64_t)cfg.ds41.index_n_heads * (uint64_t)cfg.ds41.index_head_dim;
        if (gguf.find(p + "indexer.attn_k.weight")) wf_floats += hd * (uint64_t)cfg.ds41.index_head_dim;
        if (gguf.find(p + "indexer.k_norm.weight")) wf_floats += (uint64_t)cfg.ds41.index_head_dim;
        if (gguf.find(p + "engram_gate.weight")) wf_floats += E * hc;
    }
    add_t("output.weight", true);
    wf_floats += E;
}

void Engine::alloc_buffers() {
    const int E = cfg.n_embd, F = cfg.n_ff, HD = cfg.head_dim;
    const bool q35 = caps_.hybrid;
    const int q_rows = cfg.n_heads * HD;
    const int kv_rows = cfg.n_kv_heads * HD;
    // qwen35 attention projects query + gate interleaved in one tensor
    const int qkv_rows = q35 ? (2 * q_rows + 2 * kv_rows) : (q_rows + 2 * kv_rows);
    const int ssm_ch = q35 ? (2 * cfg.ssm_group * cfg.ssm_state + cfg.ssm_dt_rank * cfg.ssm_state) : 0;
    const int ssm_gate = q35 ? cfg.ssm_inner : 0;
    const int M = kPrefillMax; // token rows per batched pass
    int n_ssm = 0, n_attn = 0, n_conv = 0;
    for (int i = 0; i < layers_loaded_; i++) {
        if (kind_[(size_t)i] == LayerKind::SSM) n_ssm++;
        else if (kind_[(size_t)i] == LayerKind::CONV) n_conv++;
        else n_attn++;
    }
    // Inkling owns one KV slot per layer visit (48); every other arch keeps one
    // per attention layer (+ the MTP block when enabled).
    uint64_t kv_slots = caps_.inkling ? (uint64_t)cfg.ink.n_cache_slots
                                     : (uint64_t)(n_attn + (has_mtp_ ? 1 : 0));
    if (caps_.ds41) {
        // one extra slot per kv_source layer: each source layer owns its compressed-KV
        // cache, and every layer reads the most recent source at or before its index
        const size_t nsrc = std::max<size_t>(1, cfg.ds41.kv_source_layers.size());
        ds41_comp_slots_.clear();
        for (size_t k = 0; k < nsrc; k++) ds41_comp_slots_.push_back((uint32_t)(kv_slots + k));
        kv_slots += nsrc;
    }
    if (caps_.inkling) {
        if (cfg.ink.n_cache_slots < cfg.n_layers)
            fail("inkling: n_cache_slots=%d < n_layers=%d", cfg.ink.n_cache_slots,
                 cfg.n_layers);
        for (int s = cfg.n_layers; s < cfg.ink.n_cache_slots; s++) {
            const int phys = inkling_slot_phys(cfg, s);
            if (phys < cfg.ink.loop_start || phys >= cfg.ink.loop_end)
                fail("inkling: slot %d maps to physical layer %d outside the loop core (%d..%d)",
                     s, phys, cfg.ink.loop_start, cfg.ink.loop_end - 1);
        }
    }
    // Gemma4 layers have per-layer KV head widths (8x256 SWA vs 2x512 full).
    // L.kv_slot is encoded so layer*(n_kv_heads*head_dim) equals
    // layer*cfg.g4.max_row_prod; total rows cover all loaded layers.
    uint64_t kv_rows_total = kv_slots * (uint64_t)cfg.n_kv_heads * (uint64_t)HD;
    if (arch_ == "gemma4")
        kv_rows_total = (uint64_t)layers_loaded_ * (uint64_t)cfg.g4.max_row_prod;

    act_off_.X = 0;
    act_off_.XB = act_off_.X + (uint32_t)M * E;
    act_off_.QKV = act_off_.XB + (uint32_t)M * E;
    act_off_.ATTN = act_off_.QKV + (uint32_t)M * qkv_rows;
    act_off_.RES = act_off_.ATTN + (uint32_t)M * q_rows;
    act_off_.GU = act_off_.RES + (uint32_t)M * E;
    act_off_.UP = act_off_.GU + (uint32_t)M * F;
    act_off_.Q = act_off_.UP + (uint32_t)M * F;
    act_off_.GATE = act_off_.Q + (uint32_t)M * q_rows;
    act_off_.SQKV = act_off_.GATE + (uint32_t)M * q_rows;
    act_off_.SGATE = act_off_.SQKV + (uint32_t)M * ssm_ch;
    act_off_.SAB = act_off_.SGATE + (uint32_t)M * ssm_gate;
    act_off_.SCONV = act_off_.SAB + (uint32_t)M * 96;
    act_off_.SOUT = act_off_.SCONV + (uint32_t)M * ssm_ch;
    // LFM2 shortconv: [M][3E] projection output (b|c|x) and the [M][E] conv result
    act_off_.SC_IN = act_off_.SOUT + (uint32_t)M * ssm_gate;
    act_off_.SC_OUT = act_off_.SC_IN;
    act_off_.MOE_LOG = act_off_.SC_IN;
    if (caps_.shortconv) {
        act_off_.SC_OUT = act_off_.SC_IN + (uint32_t)M * 3u * (uint32_t)E;
        act_off_.MOE_LOG = act_off_.SC_OUT + (uint32_t)M * (uint32_t)E;
    }
    const int n_moe = cfg.n_expert_used * cfg.n_ff_exp;
    act_off_.MOE_GU = act_off_.MOE_LOG + (uint32_t)std::max(M * cfg.n_expert, 512);
    act_off_.MOE_UP = act_off_.MOE_GU + (uint32_t)std::max(M * n_moe, 4096);
    act_off_.MOE_SH = act_off_.MOE_UP + (uint32_t)std::max(M * n_moe, 4096);
    act_off_.MOE_SHG = act_off_.MOE_SH + (uint32_t)std::max(M * 32, 32);
    act_off_.MOE_SHU = act_off_.MOE_SHG + (uint32_t)(M * cfg.n_ff_shexp);
    act_off_.MOE_SHD = act_off_.MOE_SHU + (uint32_t)(M * cfg.n_ff_shexp);
    act_off_.MOE_DN = act_off_.MOE_SHD + (uint32_t)(M * E);
    act_off_.MOE_DBG = act_off_.MOE_DN + (uint32_t)(cfg.n_expert_used * E);
    act_off_.MOE_DNP = act_off_.MOE_DBG + 4u * (uint32_t)E + 2u * (uint32_t)n_moe + 64u +
                       (uint32_t)n_moe / 4u + (uint32_t)n_moe / 64u + 64u;
    // grouped down projection writes one partial per (token,slot); a reduce pass
    // sums the k slots into the residual
    const uint32_t dnp_end = act_off_.MOE_DNP +
                             (uint32_t)M * (uint32_t)cfg.n_expert_used * (uint32_t)E;
    if (arch_ == "gemma4") {
        act_off_.G4_RIN = dnp_end;
        act_off_.G4_MLP = dnp_end + (uint32_t)M * (uint32_t)E;
    }
    if (caps_.qwen4) {
        const uint32_t hc = (uint32_t)cfg.hc_count;
        act_off_.HC = dnp_end;
        act_off_.HC_XN = act_off_.HC + (uint32_t)M * (uint32_t)E * hc;
        act_off_.HC_GATE = act_off_.HC_XN + (uint32_t)M * (uint32_t)E * hc;
        act_off_.HC_LOW = act_off_.HC_GATE + (uint32_t)M * (uint32_t)E * hc;
        act_off_.HC_LOWC = act_off_.HC_LOW +
                           (uint32_t)M * (uint32_t)(cfg.hc_low_rank + cfg.hc_count);
        act_off_.HC_INJA = act_off_.HC_LOWC + (uint32_t)M * (uint32_t)cfg.hc_low_rank;
        act_off_.HC_INJF = act_off_.HC_INJA + (uint32_t)M * hc;
        act_off_.PLE_EMB = act_off_.HC_INJF + (uint32_t)M * hc;
        act_off_.PLE_KEY = act_off_.PLE_EMB + (uint32_t)M * (uint32_t)E;
        act_off_.PLE_VAL = act_off_.PLE_KEY + (uint32_t)M * (uint32_t)E * hc;
        act_off_.PLE_GATED = act_off_.PLE_VAL + (uint32_t)M * (uint32_t)E;
        act_off_.PLE_NORM = act_off_.PLE_GATED + (uint32_t)M * (uint32_t)E * hc;
        act_off_.PLE_CONV = act_off_.PLE_NORM + (uint32_t)M * (uint32_t)E * hc;
        act_off_.PLE_HIST = act_off_.PLE_CONV + (uint32_t)M * (uint32_t)E * hc;
        act_off_.LOGITS = act_off_.PLE_HIST +
                          (uint32_t)((cfg.ple_conv - 1) * cfg.ple_ngram) *
                              (uint32_t)E * hc;
    } else if (caps_.ds41) {
        // ds41 mHC: 4 residual streams ([4 * E], E-stride single token) plus the
        // 24-float Sinkhorn scratch. Without this they default to 0 and alias X/XB/QKV.
        const uint32_t hc = (uint32_t)cfg.hc_count;
        act_off_.HC = dnp_end;
        act_off_.HC_LOW = act_off_.HC + (uint32_t)E * hc;
        act_off_.LOGITS = act_off_.HC_LOW + 32u;
    } else {
        act_off_.LOGITS = (arch_ == "gemma4")
                              ? act_off_.G4_MLP + (uint32_t)M * (uint32_t)E
                              : dnp_end;
    }
    act_off_.total = act_off_.LOGITS + (uint32_t)cfg.n_vocab + 512; // + scratch for self-tests
    // LFM2 shortconv state: (l_cache - 1) previous values per channel and conv layer.
    // Inkling reuses the same slot for [n_cache_slots][3][n_sconv_channels].
    const uint32_t sc_state_floats =
        caps_.inkling
            ? (uint32_t)cfg.ink.n_cache_slots * 3u * (uint32_t)cfg.ink.n_sconv_channels
            : (caps_.shortconv
                   ? (uint32_t)n_conv * (uint32_t)E * (uint32_t)std::max(0, cfg.shortconv - 1)
                   : 0u);
    act_off_.SC_STATE = act_off_.total;
    act_off_.total += sc_state_floats;
    if (caps_.inkling) {
        auto push = [&](uint32_t& off, uint64_t elems) {
            off = act_off_.total;
            act_off_.total += (uint32_t)elems;
        };
        push(act_off_.KRAW, (uint64_t)M * kv_rows);
        push(act_off_.VRAW, (uint64_t)M * kv_rows);
        push(act_off_.KCONV, (uint64_t)M * kv_rows);
        push(act_off_.VCONV, (uint64_t)M * kv_rows);
        push(act_off_.REL, (uint64_t)M * cfg.n_heads * cfg.ink.n_rel);
        push(act_off_.SINK, (uint64_t)M * cfg.n_heads);
        push(act_off_.TAU, (uint64_t)M);
        push(act_off_.NIN, 3ull * (uint64_t)M * E);
        push(act_off_.CTRL, 4ull * (uint64_t)M * E);
        push(act_off_.MIX, 3ull * (uint64_t)M * E);
        push(act_off_.MIX_CUR, (uint64_t)M * E);
        push(act_off_.BNK, 5ull * (uint64_t)M * E);
        push(act_off_.MSGB, (uint64_t)M * E);
        push(act_off_.MSGB_OUT, (uint64_t)M * E);
        push(act_off_.MSG, 4ull * (uint64_t)M * E);
        push(act_off_.BIAS, (uint64_t)M * cfg.n_heads * (uint64_t)(cfg.ink.n_rel_extent + 1));
        push(act_off_.SAVE, (uint64_t)M * E);
        push(act_off_.AOUT, (uint64_t)M * E);
        push(act_off_.FOUT, (uint64_t)M * E);
        // loop-control split kernels: [2E] normalized concat + [rank] projection
        push(act_off_.LCTRL, 2ull * (uint64_t)M * E + (uint64_t)cfg.ink.loop_gate_rank);
        if (getenv("AULTRAI_INK_LOOP_DUMP"))
            push(act_off_.LOOP_DBG, 6ull * 16ull * (uint64_t)E + 2ull * (uint64_t)E);
        logi("[act] inkling KRAW %u VRAW %u KCONV %u VCONV %u REL %u SINK %u TAU %u | "
             "NIN %u CTRL %u MIX %u MIX_CUR %u BNK %u MSGB %u MSG %u BIAS %u | "
             "SAVE %u AOUT %u FOUT %u LCTRL %u SC_STATE %u total %u",
             act_off_.KRAW, act_off_.VRAW, act_off_.KCONV, act_off_.VCONV, act_off_.REL,
             act_off_.SINK, act_off_.TAU, act_off_.NIN, act_off_.CTRL, act_off_.MIX,
             act_off_.MIX_CUR, act_off_.BNK, act_off_.MSGB, act_off_.MSG, act_off_.BIAS,
             act_off_.SAVE, act_off_.AOUT, act_off_.FOUT, act_off_.LCTRL, act_off_.SC_STATE,
             act_off_.total);
    }
    if (getenv("AULTRAI_X_TRACE")) { // per-layer residual dump for prefill==decode checks
        // Inkling visits the 12-layer core several times: the trace needs one row
        // per visit (48 + 1), not one per physical layer (24 + 1).
        const uint32_t trace_rows =
            caps_.inkling ? (uint32_t)cfg.ink.n_layer_visits : (uint32_t)cfg.n_layers;
        if (caps_.inkling && cfg.ink.n_layer_visits < cfg.n_layers)
            fail("inkling: n_layer_visits=%d < n_layers=%d", cfg.ink.n_layer_visits,
                 cfg.n_layers);
        act_off_.TRACE = act_off_.total;
        act_off_.total += (trace_rows + 1u) * (uint32_t)E;
        act_off_.total += (uint32_t)cfg.n_expert + 64; // router logits of the last token
        if (getenv("AULTRAI_DBG_HC")) act_off_.total += 128 + (3u * (uint32_t)cfg.n_embd * 4u) + 2u * (uint32_t)cfg.n_embd +
                                                        2u * (uint32_t)cfg.n_expert_used * (uint32_t)cfg.n_ff_exp +
                                                        2u * (uint32_t)cfg.n_embd +
                                                        2u * (uint32_t)cfg.n_expert_used * (uint32_t)cfg.n_ff_exp; // HC dumps + aq + moe
    }
    if (dspark_) {
        // P4.2 capture staging: [kPrefillMax][planes][E] f32 raw planes. Draft-
        // only and transient; the persistent f16 context cache belongs to P4.3.
        // Placed before the [mem]/auto-ctx estimates so the budget counts it.
        const uint32_t planes = (uint32_t)dspark_->planes();
        act_off_.DSPARK_CAP = act_off_.total;
        act_off_.total += (uint32_t)kPrefillMax * planes * (uint32_t)E;
        p_dspark_cap_ = vk.make_pipeline("dspark_capture", 32);
        logi("[mem] dspark capture staging: %.1f MB (%u planes x %d rows x %d floats, f32)",
             (double)kPrefillMax * (double)planes * (double)E * 4.0 / 1048576.0, planes,
             kPrefillMax, E);
    }
    logi("[act] X %u XB %u QKV %u Q %u GATE %u ATTN %u RES %u | SQKV %u SGATE %u SAB %u SCONV %u "
         "SOUT %u | MOE_LOG %u GU %u UP %u total %u",
         act_off_.X, act_off_.XB, act_off_.QKV, act_off_.Q, act_off_.GATE, act_off_.ATTN,
         act_off_.RES, act_off_.SQKV, act_off_.SGATE, act_off_.SAB, act_off_.SCONV, act_off_.SOUT,
         act_off_.MOE_LOG, act_off_.MOE_GU, act_off_.MOE_UP, act_off_.total);
    if (has_mtp_) {
        const bool q4 = caps_.qwen4;
        const uint32_t mtp_in = q4 ? 8u * (uint32_t)E : 2u * (uint32_t)E;
        const uint32_t mtp_h = q4 ? 4u * (uint32_t)E : (uint32_t)E;
        act_off_.MTP_IN = act_off_.total;
        act_off_.MTP_EMB = act_off_.MTP_IN + mtp_in;
        act_off_.MTP_H = act_off_.MTP_EMB + (uint32_t)E;
        act_off_.MTP_X = act_off_.MTP_H + mtp_h;
        act_off_.MTP_HB = act_off_.MTP_X + mtp_h;
        act_off_.MTP_LOGITS = act_off_.MTP_HB + (uint32_t)kPrefillMax * mtp_h;
        act_off_.SPEC_LOGITS = act_off_.MTP_LOGITS + (uint32_t)cfg.n_vocab + 8;
        // one row of target logits per verified token (pending + drafts)
        act_off_.total = act_off_.SPEC_LOGITS + (uint32_t)spec_vm_ * (uint32_t)cfg.n_vocab;
        if (q4) {
            // Batched prompt KV prime: the chunk's token embeddings and the
            // per-stream [enorm(emb) | hnorm(h)] GEMM activations.
            act_off_.MTP_E = act_off_.total;
            act_off_.MTP_INX = act_off_.MTP_E + (uint32_t)kPrefillMax * (uint32_t)E;
            act_off_.total = act_off_.MTP_INX + (uint32_t)kPrefillMax * 2u * (uint32_t)E;
        }
    }

    // weight blob sizes: Q4_K may stay 4-bit (native kernels), everything else is Q8_0
    uint64_t q8_bytes = 0, s_bytes = 0;
    {
    if (!caps_.ds41) {
        auto add_size = [&](const GGUFTensor* tt, uint64_t rows, uint64_t cols, bool force_q8,
                            bool expert, bool compact) {
            if (compact && (tt->type == 18 || tt->type == 21)) {
                const uint64_t nblk = cols / 256;
                q8_bytes += rows * nblk * 96;
                wsc_bytes_ += rows * nblk * (tt->type == 18 ? 8u : 16u);
                return;
            }
            // Dense IQ2_XXS -> compact 66 B/block (fmt 14) for every arch; MoE
            // experts stay on 80 B fmt 7. The Inkling and DeepSeek-V4.1 custom
            // loaders/streamers keep their own 80 B fmt 7 layout and sizing.
            if (tt->type == 16 && !force_q8 && (cols % 256) == 0 && !expert &&
                !caps_.ds41 && !caps_.inkling) {
                // compact IQ2_XXS: 64 B records in wq + 2 B d in ws_ = 66 B/block
                q8_bytes += rows * (cols / 256) * 64;
                s_bytes += rows * (cols / 256) * 2;
                return;
            }
            const bool dense_iq4 = (tt->type == 23) && caps_.qwen4 && !getenv("AULTRAI_NO_DENSE_IQ4XS");
            if (native_q4k_ && !force_q8 && native_row_bytes(tt->type) && (cols % 256) == 0 &&
                (tt->type != 14 || cfg.n_expert || caps_.sep_qkv) &&
                // IQ4_XS GEMM is a 32-token kernel: keep expert tensors native;
                // qwen4exp keeps dense ones native too (decode dominates), others
                // expand them to Q8_0 for the fast multi-token prefill GEMM.
                (tt->type != 23 || expert || dense_iq4)) {
                q8_bytes += rows * (cols / 256) * native_row_bytes(tt->type);
                if (tt->type == 14) s_bytes += rows * (cols / 256) * 2;
                return;
            }
            q8_bytes += rows * cols;
            s_bytes += rows * (cols / 32) * 2;
        };
        auto add = [&](const std::string& name, bool force_q8, uint32_t rows_mul = 1,
                       bool compact = false) {
            const GGUFTensor* tt = gguf.find(name);
            if (!tt) return;
            // 1-D tensors (e.g. ffn_gate_inp_shexp) have ne.size() == 1 -> one row
            add_size(tt, (uint64_t)(tt->ne.size() > 1 ? tt->ne[1] : 1) * rows_mul, tt->ne[0],
                     force_q8, rows_mul > 1, compact);
        };
        // Fused Inkling experts: [cols, 2*gate_ff, experts] -> gate and up halves.
        auto add_gate_up = [&](const std::string& name) {
            const GGUFTensor* tt = gguf.find(name);
            if (!tt) return;
            if (tt->ne.size() != 3 || (tt->ne[1] % 2))
                fail("Tensor %s: expected [cols, 2*gate_ff, experts]", name.c_str());
            const bool force = getenv("AULTRAI_INK_FORCE_Q8_EXPS") != nullptr;
            const uint64_t rows = (tt->ne[1] / 2) * tt->ne[2]; // every expert's gate/up half
            add_size(tt, rows, tt->ne[0], force, true, true); // gate
            add_size(tt, rows, tt->ne[0], force, true, true); // up
        };
        // Q6_K has no GEMM kernel yet, so a Q6_K tensor that the prefill graph runs
        // through a GEMM has to stay Q8_0 (see docs/ADD_QUANT_FORMAT.md)
        auto force_wo_q8 = [&](const std::string& pr) {
            if (caps_.q6k_gemm) return false;
            const GGUFTensor* tt = gguf.find(pr + "attn_output.weight");
            return tt && tt->type == 14;
        };
        // same rule as the loader: any Q6_K tensor fed to a GEMM must be Q8_0
        auto fq8 = [&](const std::string& nm) {
            if (caps_.q6k_gemm) return false;
            const GGUFTensor* tt = gguf.find(nm);
            return tt && tt->type == 14;
        };
        const bool dnq8 = getenv("AULTRAI_DN_Q8") != nullptr;  // keep in sync with rep_layers() (repack.cpp)
        for (int i = 0; i < layers_loaded_; i++) {
            std::string pr = "blk." + std::to_string(i) + ".";
            const bool is_moe_layer = i < (int)moe_.size() ? moe_[(size_t)i] != 0 : cfg.n_expert != 0;
            if (arch_ == "gemma4") {
                // Separate Q/K/V (+ optional V) + dense FFN on every layer.
                add(pr + "attn_q.weight", true);
                add(pr + "attn_k.weight", true);
                if (gguf.find(pr + "attn_v.weight")) add(pr + "attn_v.weight", true);
                add(pr + "attn_output.weight", true);
                add(pr + "ffn_gate.weight", false);
                add(pr + "ffn_up.weight", false);
                add(pr + "ffn_down.weight", false);
                // Fused ffn_gate_up_exps [cols, 2*gate_ff, experts] -> gate and up blobs.
                const GGUFTensor* gu = gguf.find(pr + "ffn_gate_up_exps.weight");
                if (!gu || gu->ne.size() != 3 || (gu->ne[1] % 2))
                    fail("gemma4: %sffn_gate_up_exps.weight expected [cols, 2*ff, experts]", pr.c_str());
                {
                    const uint64_t rows = (gu->ne[1] / 2) * gu->ne[2];
                    add_size(gu, rows, gu->ne[0], false, true, false); // gate
                    add_size(gu, rows, gu->ne[0], false, true, false); // up
                }
                add(pr + "ffn_down_exps.weight", dnq8, (uint32_t)cfg.n_expert, true);
            } else if (caps_.inkling) {
                // Inkling keeps q/k/v/gate/output separate; attn_v and the Q6_K
                // GEMM tensors follow the same Q8_0 rule as the generic MoE path.
                add(pr + "attn_q.weight", fq8(pr + "attn_q.weight"));
                add(pr + "attn_k.weight", fq8(pr + "attn_k.weight"));
                add(pr + "attn_v.weight", true);
                add(pr + "attn_gate.weight", fq8(pr + "attn_gate.weight"));
                add(pr + "attn_output.weight", force_wo_q8(pr));
            } else if (kind_[(size_t)i] == LayerKind::SSM) {
                add(pr + "attn_qkv.weight", fq8(pr + "attn_qkv.weight"));
                add(pr + "attn_gate.weight", fq8(pr + "attn_gate.weight"));
                // alpha/beta are tiny and feed softplus/exp: keep them 8-bit
                if (caps_.ssm_ba) {
                    add(pr + "ssm_ba.weight", true); // qwen3next: combined [beta|alpha]
                } else {
                    add(pr + "ssm_alpha.weight", true);
                    add(pr + "ssm_beta.weight", true);
                }
                add(pr + "ssm_out.weight", fq8(pr + "ssm_out.weight"));
            } else if (kind_[(size_t)i] == LayerKind::CONV) {
                // LFM2 shortconv layer: b|c|x projection + the depthwise conv
                add(pr + "shortconv.in_proj.weight", fq8(pr + "shortconv.in_proj.weight"));
                add(pr + "shortconv.out_proj.weight", fq8(pr + "shortconv.out_proj.weight"));
            } else if (q35) {
                // qwen35: keep every projection in its own format (q/k are Q4_K,
                // attn_v is Q5_K -> dequantized to Q8_0)
                add(pr + "attn_q.weight", fq8(pr + "attn_q.weight"));
                add(pr + "attn_k.weight", fq8(pr + "attn_k.weight"));
                add(pr + "attn_v.weight", fq8(pr + "attn_v.weight"));
                add(pr + "attn_output.weight", force_wo_q8(pr));
            } else if (caps_.sep_qkv) {
                // Dense models whose q/k/v formats differ (Muse: Q4_K q/k,
                // mixed Q4_K/Q6_K v): keep each projection native instead of
                // fusing them into one Q8 blob.
                add(pr + "attn_q.weight", fq8(pr + "attn_q.weight"));
                add(pr + "attn_k.weight", fq8(pr + "attn_k.weight"));
                add(pr + "attn_v.weight", fq8(pr + "attn_v.weight"));
                add(pr + "attn_output.weight", force_wo_q8(pr));
            } else if (cfg.n_expert) {
                // MoE archs (qwen3moe / lfm2moe) keep q/k/v separate. attn_v stays
                // Q8_0 to match repack.cpp (the prefill GEMM rule).
                add(pr + "attn_q.weight", fq8(pr + "attn_q.weight"));
                add(pr + "attn_k.weight", fq8(pr + "attn_k.weight"));
                add(pr + "attn_v.weight", true);
                add(pr + "attn_output.weight", force_wo_q8(pr));
            } else {
                bool all_q4k = native_q4k_;
                for (const char* n : {"attn_q.weight", "attn_k.weight", "attn_v.weight"}) {
                    const GGUFTensor* tt = gguf.find(pr + n);
                    if (!tt || tt->type != 12) all_q4k = false;
                }
                add(pr + "attn_q.weight", !all_q4k);
                add(pr + "attn_k.weight", !all_q4k);
                add(pr + "attn_v.weight", !all_q4k);
                add(pr + "attn_output.weight", false);
            }
            if (caps_.gated_attn)
                add(pr + "attn_gate.weight", fq8(pr + "attn_gate.weight"));
            if (arch_ == "gemma4") {
                // Dense FFN + split gate/up + down experts were sized above.
            } else if (is_moe_layer) {
                if (caps_.inkling) {
                    // Router is F32 in wf_; experts are the fused gate+up split
                    // plus a separate down tensor.
                    add_gate_up(pr + "ffn_gate_up_exps.weight");
                    add(pr + "ffn_down_exps.weight", dnq8, (uint32_t)cfg.n_expert, true);
                } else {
                    // MoE layer: router (small, kept 8-bit) + packed expert tensors
                    if (!caps_.f32_router) add(pr + "ffn_gate_inp.weight", true);
                    add(pr + "ffn_gate_exps.weight", false, (uint32_t)cfg.n_expert, true);
                    add(pr + "ffn_up_exps.weight", false, (uint32_t)cfg.n_expert, true);
                    add(pr + "ffn_down_exps.weight", dnq8, (uint32_t)cfg.n_expert, true);
                    if (cfg.n_expert_shared) {
                        // DeepSeek-style shared expert: one dense FFN + a sigmoid gate
                        add(pr + "ffn_gate_inp_shexp.weight", true);
                        add(pr + "ffn_gate_shexp.weight", fq8(pr + "ffn_gate_shexp.weight"));
                        add(pr + "ffn_up_shexp.weight", fq8(pr + "ffn_up_shexp.weight"));
                        add(pr + "ffn_down_shexp.weight", fq8(pr + "ffn_down_shexp.weight"));
                    }
                }
            } else {
                add(pr + "ffn_gate.weight", false);
                add(pr + "ffn_up.weight", false);
                add(pr + "ffn_down.weight", false);
            }
            if (caps_.qwen4) {
                add(pr + "hc_attn_up.weight", false);
                add(pr + "hc_attn_down_inject.weight", false);
                add(pr + "hc_ffn_up.weight", false);
                add(pr + "hc_ffn_down_inject.weight", false);
                if (i == cfg.ple_layer) {
                    add(pr + "ple_key.weight", false);
                    add(pr + "ple_value.weight", false);
                }
            }
        }
        // The CPU embedding lookup only reads one row per token, so keep token_embd
        // in its ORIGINAL quantized format (any type) when the lm_head is untied:
        // saves the whole int8 expansion (~1.2 GB for IQ2_S here).
        const GGUFTensor* temb = gguf.find("token_embd.weight");
        const bool emb_raw = gguf.find("output.weight") && temb && gguf_type_block_elems(temb->type) &&
                             gguf_type_block_bytes(temb->type) &&
                             (temb->ne[0] % gguf_type_block_elems(temb->type)) == 0;
        if (emb_raw) {
            // token_embd stays in the GGUF mmap (host row lookup), not the blob
        } else {
            add("token_embd.weight", true);
        }
        if (has_mtp_) {
            std::string p = "blk." + std::to_string(cfg.n_layers) + ".";
            if (caps_.qwen4) {
                // qwen4exp MTP: a full HC decoder layer + the nextn HC head.
                add(p + "attn_q.weight", fq8(p + "attn_q.weight"));
                add(p + "attn_k.weight", fq8(p + "attn_k.weight"));
                add(p + "attn_v.weight", true); // repack forces Q8 for MoE archs
                add(p + "attn_output.weight", force_wo_q8(p));
                if (cfg.n_expert) {
                    add(p + "ffn_gate_inp.weight", true);
                    add(p + "ffn_gate_exps.weight", false, (uint32_t)cfg.n_expert, true);
                    add(p + "ffn_up_exps.weight", false, (uint32_t)cfg.n_expert, true);
                    add(p + "ffn_down_exps.weight", dnq8, (uint32_t)cfg.n_expert, true);
                    if (cfg.n_expert_shared) {
                        add(p + "ffn_gate_inp_shexp.weight", true);
                        add(p + "ffn_gate_shexp.weight", fq8(p + "ffn_gate_shexp.weight"));
                        add(p + "ffn_up_shexp.weight", fq8(p + "ffn_up_shexp.weight"));
                        add(p + "ffn_down_shexp.weight", fq8(p + "ffn_down_shexp.weight"));
                    }
                } else {
                    add(p + "ffn_gate.weight", false);
                    add(p + "ffn_up.weight", false);
                    add(p + "ffn_down.weight", false);
                }
                add(p + "hc_attn_up.weight", false);
                add(p + "hc_attn_down_inject.weight", false);
                add(p + "hc_ffn_up.weight", false);
                add(p + "hc_ffn_down_inject.weight", false);
                add(p + "nextn.eh_proj.weight", false);
                add(p + "nextn.hc_head_down.weight", false);
                add(p + "nextn.hc_head_up.weight", false);
            } else {
            add(p + "attn_q.weight", true);
            add(p + "attn_k.weight", true);
            add(p + "attn_v.weight", true);
            add(p + "attn_output.weight", true);
            // The MTP block is a *full* decoder layer: in a MoE model it carries the
            // router + all experts + the shared expert, exactly like a trunk layer.
            if (cfg.n_expert) {
                add(p + "ffn_gate_inp.weight", true);
                add(p + "ffn_gate_exps.weight", false, (uint32_t)cfg.n_expert, true);
                add(p + "ffn_up_exps.weight", false, (uint32_t)cfg.n_expert, true);
                add(p + "ffn_down_exps.weight", dnq8, (uint32_t)cfg.n_expert, true);
                if (cfg.n_expert_shared) {
                    add(p + "ffn_gate_inp_shexp.weight", true);
                    add(p + "ffn_gate_shexp.weight", fq8(p + "ffn_gate_shexp.weight"));
                    add(p + "ffn_up_shexp.weight", fq8(p + "ffn_up_shexp.weight"));
                    add(p + "ffn_down_shexp.weight", fq8(p + "ffn_down_shexp.weight"));
                }
            } else {
                add(p + "ffn_gate.weight", true);
                add(p + "ffn_up.weight", true);
                add(p + "ffn_down.weight", true);
            }
            add(p + "nextn.eh_proj.weight", true);
            }
        }
        add("output.weight", getenv("AULTRAI_HEAD_Q8") != nullptr); // native when we have a kernel (raw copy, no requant)
        if (caps_.qwen4) {
            add("output_hc_up.weight", false);
            add("output_hc_down.weight", false);
        }
    }
    }

    // float side: inv_freq + per-layer norms + SSM parameters + output_norm + test scratch
    uint64_t wf_floats = (uint64_t)(cfg.n_rot / 2);
    if (arch_ == "gemma4") wf_floats += (uint64_t)(cfg.g4.n_rot_swa / 2); // SWA + full RoPE tables
    if (caps_.ds41)
        add_ds41_weights_size(gguf, cfg, layers_loaded_, q8_bytes, s_bytes, wf_floats);
    if (caps_.inkling) {
        for (int i = 0; i < layers_loaded_; i++)
            wf_floats += inkling_layer_wf(gguf, cfg, i).total;
        const uint64_t out_norm_off = wf_floats;
        wf_floats += inkling_global_wf(gguf, cfg);
        test_wf_off_ = (uint32_t)wf_floats;
        wf_floats += 256; // scratch for self-tests (rope tables)
        invfreq_off_ = 0;
        out_norm_ = (uint32_t)out_norm_off;
    } else {
        for (int i = 0; i < layers_loaded_; i++) {
            if (arch_ == "gemma4") {
                const int l_hd = cfg.g4.head_dim[(size_t)i];
                wf_floats += 7ull * (uint64_t)E; // 7 full-width norms
                wf_floats += 2ull * (uint64_t)l_hd; // per-head q/k norms
                wf_floats += (uint64_t)cfg.n_expert * (uint64_t)E; // F32 router table
                wf_floats += (uint64_t)E;          // ffn_gate_inp.scale
                wf_floats += (uint64_t)cfg.n_expert; // ffn_down_exps.scale
                wf_floats += 1ull;                 // layer_output_scale
                continue;
            }
            wf_floats += caps_.qwen4 ? 2ull * (uint64_t)E * (uint64_t)cfg.hc_count
                                     : (caps_.sandwich_norm ? 4ull : 2ull) * (uint64_t)E;
            if (kind_[(size_t)i] == LayerKind::SSM)
                wf_floats += (uint64_t)(cfg.ssm_state + 48 + 48 + cfg.ssm_conv * ssm_ch);
            else if (kind_[(size_t)i] == LayerKind::CONV)
                wf_floats += 3ull * (uint64_t)E; // shortconv.conv
            else {
                wf_floats += (uint64_t)(2 * HD);
                if (caps_.qkv_bias) // fused [q|k|v bias] copied by repack.cpp
                    wf_floats += (uint64_t)(cfg.n_heads + 2 * cfg.n_kv_heads) * (uint64_t)HD;
            }
            if (gguf.find("blk." + std::to_string(i) + ".attn_sinks.weight"))
                wf_floats += (uint64_t)cfg.n_heads;
            if (i < (int)moe_.size() && moe_[(size_t)i]) {
                wf_floats += (uint64_t)cfg.n_expert; // exp_probs_b.bias
                if (caps_.f32_router)
                    wf_floats += (uint64_t)cfg.n_expert * (uint64_t)E; // F32 router table
            }
            if (caps_.qwen4 && i == cfg.ple_layer)
                wf_floats += 3ull * (uint64_t)E * (uint64_t)cfg.hc_count +
                             (uint64_t)cfg.ple_conv * (uint64_t)cfg.hc_count * (uint64_t)E;
        }
        const uint64_t out_norm_off = wf_floats;
        wf_floats += caps_.qwen4 ? (uint64_t)E * (uint64_t)cfg.hc_count : (uint64_t)E;
        if (has_mtp_) wf_floats += caps_.qwen4
                                     ? 17ull * (uint64_t)E + 2ull * (uint64_t)HD // enorm/hnorm/head/hc norms + q/k
                                     : 5ull * (uint64_t)E + 2ull * (uint64_t)HD; // enorm/hnorm/head_norm + attn_norm/ffn_norm + q/k norms
        test_wf_off_ = (uint32_t)wf_floats;
        wf_floats += 256; // scratch for self-tests (rope tables)
        invfreq_off_ = 0;
        out_norm_ = (uint32_t)out_norm_off;
    }

    // Inkling expects every wf table to be consumed; prove it against the tensors.
    if (caps_.inkling && layers_loaded_ == cfg.n_layers) {
        std::set<std::string> want;
        for (const auto& name : inkling_expected_tensors(gguf, cfg, arch_, cfg.n_layers)) {
            if (!gguf.find(name)) fail("inkling: tensor %s is missing", name.c_str());
            want.insert(name);
        }
        for (const auto& t : gguf.tensors)
            if (!want.count(t.name)) fail("inkling: tensor %s is not mapped", t.name.c_str());
        logi("[mem] inkling manifest: %zu/%zu tensors mapped", want.size(),
             gguf.tensors.size());
    }

    // Auto context (cfg.ctx <= 0): size the KV cache to the memory budget so a
    // machine with plenty of RAM gets a usable context instead of a fixed small
    // one. Explicit --ctx always wins. Cap 128k (server/UI limit), the model's
    // trained length, and one Vulkan allocation per K/V buffer.
    uint64_t heap = 0;
    for (uint32_t h = 0; h < vk.memprops.memoryHeapCount; h++)
        if (vk.memprops.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
            heap = std::max(heap, (uint64_t)vk.memprops.memoryHeaps[h].size);
    if (!heap) heap = total_phys_bytes();
    // The engine allocates every buffer HOST_VISIBLE, so the ceiling that
    // actually matters is the largest heap reachable through such a memory type
    // (on this UMA box: the 16226 MB heap, type 3). Kept separate from `heap`
    // above so auto-context sizing is untouched.
    const bool ctx_explicit = cfg.ctx > 0;
    const int ctx_requested = ctx_explicit ? cfg.ctx : 0;
    uint64_t budget_heap = 0;
    for (uint32_t i = 0; i < vk.memprops.memoryTypeCount; i++)
        if (vk.memprops.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
            budget_heap = std::max(
                budget_heap,
                (uint64_t)vk.memprops.memoryHeaps[vk.memprops.memoryTypes[i].heapIndex].size);
    if (cfg.ctx <= 0) {
        const uint64_t kv_per_tok = kv_rows_total * 2 * 2;
        const uint64_t hist = has_mtp_ ? (uint64_t)(spec_vm_ + 1) : 1ull;
        const uint64_t fixed =
            (stream_weights_ ? (1ull << 30) : q8_bytes) + s_bytes + (uint64_t)wf_floats * 4 +
            (uint64_t)act_off_.total * 4 +
            (uint64_t)n_ssm * cfg.ssm_dt_rank * cfg.ssm_state * cfg.ssm_state * 4 * hist +
            (uint64_t)n_ssm * ssm_ch * (cfg.ssm_conv - 1) * 4 * hist + (2ull << 30);
        uint64_t fit = heap > fixed ? (heap - fixed) / kv_per_tok : 0;
        fit = (fit / 1024) * 1024;
        uint64_t cap = 131072;
        const int64_t trained = gguf.get<int64_t>(meta_arch_ + ".context_length", 0);
        if (trained > 0) cap = std::min<uint64_t>(cap, (uint64_t)trained);
        if (vk.max_alloc) cap = std::min<uint64_t>(cap, vk.max_alloc / (kv_per_tok / 2));
        cfg.ctx = (int)std::min<uint64_t>(cap, std::max<uint64_t>(4096, fit));
        logi("[mem] auto ctx: heap %.1f GB - fixed %.1f GB, kv %.0f B/tok -> ctx %d%s",
             heap / 1e9, fixed / 1e9, (double)kv_per_tok, cfg.ctx,
             cfg.ctx < 32768 ? " (low memory: below the 32k comfort minimum)" : "");
    }
    // Even an explicit --ctx / UI slider must respect the per-buffer Vulkan
    // allocation limit. Inkling keeps 48 KV slots (loop visits), so its K/V grows
    // ~6x faster per token than a dense model: a ctx that fits one model exceeds
    // max_alloc on another and aborts the load, which looks like "the previous
    // model was never freed". Clamp instead of dying.
    {
        const uint64_t kv_per_tok = kv_rows_total * 2 * 2;
        if (vk.max_alloc && kv_per_tok) {
            const uint64_t cap = (vk.max_alloc / (kv_per_tok / 2)) & ~1023ull;
            if (cap && (uint64_t)cfg.ctx > cap) {
                logi("[mem] ctx %d needs %.1f GiB per K/V buffer (> max alloc %.1f GiB) -> clamped to %llu",
                     cfg.ctx, (double)cfg.ctx * (kv_per_tok / 2) / 1073741824.0,
                     (double)vk.max_alloc / 1073741824.0, (unsigned long long)cap);
                cfg.ctx = (int)std::max<uint64_t>(1024, cap);
            }
        }
    }
    // DSpark P4.3: reserve the draft's F16 weights, F32 norms and activations.
    // Opt-in only - with --draft absent nothing below is touched (L2/L3).
    dspark::Plan dspark_plan;
    if (dspark_) {
        bool can_attach = true;
        // Auto context sizes the KV from the target's buffers and cannot see the
        // draft yet; require an explicit context for a draft run (the P4.3 gate
        // uses --ctx 4096). Auto-discovered drafts are simply skipped.
        if (cfg.ctx <= 0) {
            if (dspark_auto_) {
                logi("[dspark] auto-attach skipped: auto context does not reserve the draft");
                dspark_.reset();
                can_attach = false;
            } else {
                fail("--draft needs an explicit --ctx (auto sizing does not count the draft yet)");
            }
        }
        if (can_attach && !vk.coopmat && !dspark_->info().is_q4_0) {
            if (dspark_auto_) {
                logi("[dspark] auto-attach skipped: no FP16 cooperative-matrix path");
                dspark_.reset();
                can_attach = false;
            } else {
                fail("--draft requires the FP16 cooperative-matrix GEMM path (coopmat)");
            }
        }
        if (can_attach) {
            const uint32_t wf_base = (uint32_t)wf_floats;
            const uint32_t act_base = act_off_.total;
            dspark_plan = dspark::plan(dspark_->info(), cfg.ctx, E, HD, wf_base, act_base,
                                       dspark::kDsparkWOff / 2u, caps_.rope_norm);
            dspark_l_ = dspark_plan.l;
            wf_floats += dspark_plan.wf_floats;
            act_off_.total += (uint32_t)dspark_plan.act_floats;
            // Fit guard for auto-attachment: target buffers + explicit KV +
            // draft weights must fit the largest device-local heap. The draft
            // act/norms are already in act_off_/wf_floats above; add the weight
            // blob. Explicit --draft keeps the old hard-fail behaviour.
            if (dspark_auto_) {
                const uint64_t kv_per_tok = kv_rows_total * 2 * 2;
                const uint64_t kvb = (uint64_t)cfg.ctx * kv_per_tok;
                const uint64_t hist = has_mtp_ ? (uint64_t)(spec_vm_ + 1) : 1ull;
                const uint64_t fixed =
                    (stream_weights_ ? (1ull << 30) : q8_bytes) + s_bytes +
                    (uint64_t)wf_floats * 4 + (uint64_t)act_off_.total * 4 +
                    (uint64_t)n_ssm * cfg.ssm_dt_rank * cfg.ssm_state * cfg.ssm_state * 4 * hist +
                    (uint64_t)n_ssm * ssm_ch * (cfg.ssm_conv - 1) * 4 * hist + (2ull << 30);
                const uint64_t draft_b = (uint64_t)dspark::kDsparkWOff + dspark_plan.w_f16 * 2;
                if (heap && fixed + kvb + draft_b > heap) {
                    logi("[dspark] auto-attach skipped: draft + KV needs %.2f GB, heap %.2f GB",
                         (double)(fixed + kvb + draft_b) / 1e9, (double)heap / 1e9);
                    dspark_.reset();
                }
            }
            if (dspark_) {
                logi("[mem] draft: weights %s %.1f MB + norms %.1f KB | ctx cache %.1f MB "
                     "(%d rows, window %d of ctx %d) | draft act %.1f MB",
                     dspark_l_.is_q4_0 ? "Q4_0" : "F16",
                     dspark_plan.w_f16 * 2.0 / 1048576.0, dspark_plan.wf_floats * 4.0 / 1024.0,
                     (double)dspark_plan.ctx_cache_floats * 4.0 / 1048576.0, dspark_l_.ctx_rows,
                     dspark_l_.ctx_window, cfg.ctx,
                     (double)(dspark_plan.act_floats - dspark_plan.ctx_cache_floats) * 4.0 /
                         1048576.0);
            }
        }
    }
    // If the packed weights alone exceed the host-visible heap there is no ctx
    // that could fit them in Vulkan allocations; switch to the file-backed mmap
    // cache automatically instead of refusing every --ctx (big-model mode).
    if (ctx_explicit && budget_heap && !stream_weights_) {
        const uint64_t state_bytes =
            (uint64_t)n_ssm * cfg.ssm_dt_rank * cfg.ssm_state * cfg.ssm_state * 4 +
            (uint64_t)n_ssm * ssm_ch * (cfg.ssm_conv - 1) * 4;
        const uint64_t side = s_bytes + (uint64_t)wf_floats * 4 + state_bytes;
        const uint64_t avail = budget_heap > kCtxBudgetMarginBytes
                                   ? budget_heap - kCtxBudgetMarginBytes : 0;
        if (q8_bytes + side > avail) {
            logi("[mem] weights %.1f GB exceed the %.1f GB Vulkan heap; using file-backed "
                 "weight cache (--stream-weights)",
                 (double)(q8_bytes + side) / 1e9, (double)budget_heap / 1e9);
            stream_weights_ = true;
        }
    }
    // MEM-DIET: an explicit --ctx / /api/load ctx is never accepted on faith.
    // The requested ctx (not the max-allocation-clamped one) is checked against
    // the host-visible heap; a ctx that cannot fit fails here with the numbers,
    // instead of a bare vkAllocateMemory -2 after a long load. Nothing has been
    // allocated yet at this point.
    if (ctx_explicit && budget_heap) {
        const uint64_t kv_per_tok = kv_rows_total * 2 * 2;
        const uint64_t hist = has_mtp_ ? (uint64_t)(spec_vm_ + 1) : 1ull;
        CtxBudget b;
        // --stream-weights keeps the packed blob in a file-backed mmap imported
        // as host memory; only a small working window lives in the Vulkan heap.
        b.weights = (stream_weights_ ? (1ull << 30) : q8_bytes) + s_bytes +
                    (uint64_t)wf_floats * 4 +
                    (uint64_t)n_ssm * cfg.ssm_dt_rank * cfg.ssm_state * cfg.ssm_state * 4 * hist +
                    (uint64_t)n_ssm * ssm_ch * (cfg.ssm_conv - 1) * 4 * hist;
        b.kv = kv_per_tok * (uint64_t)ctx_requested;
        b.act = (uint64_t)act_off_.total * 4;
        b.draft = dspark_ ? ((uint64_t)dspark::kDsparkWOff + dspark_plan.w_f16 * 2) : 0;
        b.heap = budget_heap;
        const uint64_t alloc_cap =
            vk.max_alloc ? ((uint64_t)vk.max_alloc / (kv_per_tok / 2)) & ~1023ull : 0;
        const CtxBudgetVerdict v = ctx_budget_check(b, ctx_requested, kv_per_tok, alloc_cap);
        if (!v.ok) {
            logi("[mem] %s", v.message.c_str());
            LoadError e;
            e.code = "budget_too_small";
            e.stage = "alloc:ctx";
            e.needed_bytes = b.needed();
            e.budget_bytes = b.available();
            e.message = v.message;
            throw LoadFailure(std::move(e));
        }
    }
    logi("[mem] weights %.1f MB (q %.1f + s %.1f) | kv %.1f MB | state %.1f MB | act %.2f MB",
         (q8_bytes + s_bytes) / 1048576.0, q8_bytes / 1048576.0, s_bytes / 1048576.0,
         (double)kv_rows_total * cfg.ctx * 2 * 2 / 1048576.0,
         (double)n_ssm * cfg.ssm_dt_rank * cfg.ssm_state * cfg.ssm_state * 4 / 1048576.0,
         act_off_.total * 4.0 / 1048576.0);

    {
        // 1 % + 64 MiB slack: the estimate sums per-tensor sizes, and rounding
        // differences (e.g. IQ1_M expert tensors) used to overflow the last chunk
        // by a few MB, aborting the load of otherwise valid models.
        q8_bytes += (64ull << 20);
        // Auto policy: the user gives one number (how much RAM the engine may
        // use). If the packed weights plus the always-needed buffers fit, load
        // them normally; otherwise keep them on disk and stream. The KV/state/
        // activation arenas are counted, so the budget really is the process total.
        if (auto_memory_) {
            const uint64_t total = total_phys_bytes();
            if (ram_budget_bytes_ == 0) {
                ram_budget_bytes_ = (weight_cache_gb_ > 0) ? ((uint64_t)weight_cache_gb_ << 30)
                                                           : (total / 2);
                if (ram_budget_bytes_ < (1ull << 30)) ram_budget_bytes_ = 1ull << 30;
                if (total && ram_budget_bytes_ > total - (1ull << 30))
                    ram_budget_bytes_ = total - (1ull << 30);
            }
            const uint64_t kv_est = kv_rows_total * cfg.ctx * 2 * 2;
            const uint64_t hist = has_mtp_ ? (uint64_t)(spec_vm_ + 1) : 1ull;
            const uint64_t state_est = (uint64_t)n_ssm * cfg.ssm_dt_rank * cfg.ssm_state *
                                       cfg.ssm_state * 4 * hist;
            const uint64_t conv_est = (uint64_t)n_ssm * ssm_ch * (cfg.ssm_conv - 1) * 4 * hist;
            const uint64_t non_weight = kv_est + (uint64_t)act_off_.total * 4 + s_bytes +
                                        (uint64_t)wf_floats * 4 + state_est + conv_est +
                                        (512ull << 20); // driver/Vulkan margin
            if (q8_bytes + non_weight <= ram_budget_bytes_) {
                stream_weights_ = false;
                logi("[mem] auto: weights %.1f GB + buffers %.1f GB fit the %.1f GB budget -> normal RAM load",
                     (double)q8_bytes / 1e9, (double)non_weight / 1e9,
                     (double)ram_budget_bytes_ / 1e9);
                ram_budget_bytes_ = 0; // nothing to trim, keep the fast path untouched
            } else {
                stream_weights_ = true;
                uint64_t wb = ram_budget_bytes_ > non_weight + (1ull << 30)
                                  ? ram_budget_bytes_ - non_weight
                                  : (1ull << 30);
                weight_cache_gb_ = (int)(wb >> 30);
                if (weight_cache_gb_ < 1) weight_cache_gb_ = 1;
                logi("[mem] auto: weights %.1f GB + buffers %.1f GB exceed the %.1f GB budget -> "
                     "streaming from disk (%.1f GB of weights in RAM)",
                     (double)q8_bytes / 1e9, (double)non_weight / 1e9,
                     (double)ram_budget_bytes_ / 1e9, (double)wb / 1e9);
            }
        }
        const uint64_t chunk = kWqChunkBytes;
        const int nchunks = (int)((q8_bytes + chunk - 1) / chunk);
        if (nchunks > kWqChunks) {
            LoadError e;
            e.code = "weights_too_large";
            e.stage = "alloc:weights";
            e.needed_bytes = q8_bytes;
            e.budget_bytes = (uint64_t)kWqChunks * kWqChunkBytes;
            char msg[256];
            snprintf(msg, sizeof(msg),
                     "weights need %.1f GiB but the engine supports %.0f GiB (Q8_0 blob)",
                     q8_bytes / 1073741824.0, (double)kWqChunks * 2.0);
            e.message = msg;
            throw LoadFailure(std::move(e));
        }
        // A partial residency is not possible with the current host-import
        // backend: the whole q blob is pinned (or copied) as one resident set.
        // Refuse a budget that cannot cover it instead of silently exceeding it.
        if (stream_weights_ && weight_cache_gb_ > 0) {
            const uint64_t kv_bytes =
                kv_rows_total * cfg.ctx * 2 * 2;
            const uint64_t min_resident = q8_bytes + s_bytes + (4ull << 20) + wsc_bytes_ +
                                          (uint64_t)act_off_.total * 4 +
                                          (uint64_t)wf_floats * 4 + kv_bytes + (256ull << 20);
            const uint64_t budget = (uint64_t)weight_cache_gb_ << 30;
            if (budget < min_resident) {
                LoadError e;
                e.code = "budget_too_small";
                e.stage = "alloc:weights";
                e.needed_bytes = min_resident;
                e.budget_bytes = budget;
                char msg[320];
                snprintf(msg, sizeof(msg),
                         "weights budget %d GB is below the minimum resident set %.1f GB "
                         "(blob %.1f + sidecars %.1f + KV %.1f + act %.1f + wf %.1f). "
                         "The current backend cannot stream a partial blob; use a budget >= %.0f GB "
                         "or --weights-ram 100. The expert-slot cache (planned) removes this limit.",
                         weight_cache_gb_, min_resident / 1e9, q8_bytes / 1e9,
                         (s_bytes + (4ull << 20) + wsc_bytes_) / 1e9, kv_bytes / 1e9,
                         act_off_.total * 4.0 / 1e9, wf_floats * 4.0 / 1e9, min_resident / 1e9);
                e.message = msg;
                throw LoadFailure(std::move(e));
            }
        }
        if (wq_open_cache(q8_bytes, s_bytes + (4ull << 20), (uint64_t)wf_floats * 4)) {
            logi("[mem] weight blob: %.2f GiB file-backed (mmap), %d window(s) of %.2f GiB",
                 q8_bytes / 1073741824.0, nchunks, chunk / 1073741824.0);
        } else {
            wq_ = vk.alloc(std::min(q8_bytes, chunk), "wq0");
            for (int c = 1; c < kWqChunks; c++) {
                uint64_t sz = (c < nchunks) ? std::min(chunk, q8_bytes - (uint64_t)c * chunk) : 64;
                char nm[8];
                snprintf(nm, sizeof(nm), "wq%d", c);
                wqx_[c - 1] = vk.alloc(sz, nm);
            }
            logi("[mem] weight blob: %.2f GiB in %d chunk(s) of %.2f GiB", q8_bytes / 1073741824.0,
                 nchunks, chunk / 1073741824.0);
        }
    }
    // the scale array had no slack: a model whose estimate comes out a little
    // short (Ornith's Q6_K lm_head) writes past the buffer and dies with an
    // access violation during load
    s_bytes += (4ull << 20);
    ws_ = vk.alloc(s_bytes, "ws");
    if (wsc_bytes_) logi("[mem] compact expert side data: %.1f MB", wsc_bytes_ / 1048576.0);
    wsc_ = vk.alloc(std::max<uint64_t>(wsc_bytes_, 64), "wsc");
    wq_load_sidecars();
    wf_ = vk.alloc(wf_floats * 4, "wf");
    act_ = vk.alloc((uint64_t)act_off_.total * 4, "act", true);
    if (sc_state_floats) { // shortconv state lives at the tail, past the 64 MiB zeroing
        memset((float*)act_.ptr + act_off_.SC_STATE, 0, (size_t)sc_state_floats * 4);
        vk.flush(act_);
    }
    uint32_t kmax =
        (uint32_t)std::max(std::max(std::max(E, q_rows), F), std::max(ssm_ch, ssm_gate));
    kmax = std::max<uint32_t>(kmax, (uint32_t)(cfg.n_expert_used * cfg.n_ff_exp));
    aq_ = vk.alloc((uint64_t)kPrefillMax * kmax, "aq");
    asc_ = vk.alloc((uint64_t)kPrefillMax * (kmax / 32) * 2, "asc");
    asum_ = vk.alloc((uint64_t)kPrefillMax * (kmax / 16) * 4, "asum");
    af16_ = vk.alloc((uint64_t)kPrefillMax * kmax * 2, "af16");
    if (dspark_)
        dspark_w_ = vk.alloc((uint64_t)dspark::kDsparkWOff + dspark_plan.w_f16 * 2, "dspark_w");
    else
        wscratch_ = vk.alloc(64ull << 20, "wscratch"); // 64 MiB fp16 scratch
    // 0..9 graph; 16..31 single-token MoE routing; 16.. (2*k*M) interleaved
    // per-token routing for the batched (prefill) MoE path; after that the
    // expert-grouped map (start[n_exp+1] + cursors[n_exp] + list[M*k]).
    size_t dyn_u32 = 16u + 2u * (size_t)kPrefillMax * (size_t)std::max(1, cfg.n_expert_used) +
                           2u * (size_t)cfg.n_expert + 2u +
                           (size_t)kPrefillMax * (size_t)std::max(1, cfg.n_expert_used) + 64u;
    const size_t moe_co = dyn_u32;  // compact touched-expert list region
    // + flat tile worklist at co+512 (count) / co+513.. (descriptors). One
    // descriptor per active (expert,16-row tile); sum ceil(cnt/16) is at most
    // n_expert + M*top_k/16, so reserve that + 1 instead of the old fixed 512
    // (top-k > 16 / n_expert > 160 at M=512 wrote past dyn_).
    const size_t moe_flat_cap = (size_t)cfg.n_expert +
                                ((size_t)kPrefillMax * (size_t)std::max(1, cfg.n_expert_used) + 15u) / 16u + 1u;
    static bool moe_flat_logged = false;
    if (!moe_flat_logged && moe_flat_cap > 512u) {
        logi("[moe] flat worklist capacity %zu descriptors (n_exp=%d top_k=%d) - dyn enlarged",
             moe_flat_cap, cfg.n_expert, cfg.n_expert_used);
        moe_flat_logged = true;
    }
    dyn_u32 += 513u + moe_flat_cap;
    // Per-token mRoPE table for vision prompts: three axis positions per token.
    // 65536 image-pad rows is ~113 images in one prompt; the text-only path
    // never writes these slots.
    const size_t imgpos_cap = 65536u;
    imgpos_off_ = (uint32_t)dyn_u32;
    dyn_u32 += 3u * imgpos_cap;
    dyn_ = vk.alloc((uint64_t)dyn_u32 * 4u, "dyn", true);
    memset(dyn_.ptr, 0, dyn_u32 * 4);
    ((uint32_t*)dyn_.ptr)[5] = (uint32_t)moe_co;  // grouped kernels read this
    vk.flush(dyn_);
    iq3_grid_ = vk.alloc(512 * 4, "iq3g");
    memcpy(iq3_grid_.ptr, kIq3sGrid, 512 * 4);
    vk.flush(iq3_grid_);
    iq3xxs_tbl_ = vk.alloc(sizeof(kIq3xxsTbl), "iq3x");
    memcpy(iq3xxs_tbl_.ptr, kIq3xxsTbl, sizeof(kIq3xxsTbl));
    vk.flush(iq3xxs_tbl_);
    if (caps_.ds41) {
        // VRAM expert cache. Default is conservative so the iGPU/host heaps never
        // crowd out the activations; AULTRAI_DS41_GPU_CACHE=<MB> raises it (the
        // streamer only uses as many whole slots as fit).
        uint64_t gpu_slot_budget = 3584ull << 20;
        if (const char* gc = getenv("AULTRAI_DS41_GPU_CACHE")) {
            const uint64_t mb = strtoull(gc, nullptr, 10);
            if (mb >= 512ull) gpu_slot_budget = mb << 20;
        }
        const uint64_t total_ram = total_phys_bytes();
        uint64_t host_lru_budget = total_ram > (24ull << 30) ? (38ull << 30) : (total_ram / 2);
        if (const char* hc = getenv("AULTRAI_DS41_HOST_CACHE")) {
            const uint64_t mb = strtoull(hc, nullptr, 10);
            if (mb >= 512ull) host_lru_budget = mb << 20;
        }
        ds41_slots_ = vk.alloc(gpu_slot_budget, "ds41_exp_slots");
        {
            uint32_t max_ratio = 1u;
            for (int x : cfg.ds41.compress_ratios) max_ratio = std::max(max_ratio, (uint32_t)x);
            const uint64_t state_bytes = (uint64_t)cfg.n_layers * max_ratio * (uint64_t)HD * 2u * 4u;
            ds41_comp_state_ = vk.alloc(state_bytes, "ds41_comp_state");
            logi("[ds41] compressor state %.0f KB (%d layers, max ratio %u), compressed KV slots %u..%u",
                 (double)state_bytes / 1024.0, cfg.n_layers, max_ratio,
                 ds41_comp_slots_.empty() ? 0u : ds41_comp_slots_.front(),
                 ds41_comp_slots_.empty() ? 0u : ds41_comp_slots_.back());
        }
        std::string serr;
        if (!ds41_stream_.init_experts(gguf, layers_loaded_, cfg.n_expert, cfg.n_embd,
                                       cfg.n_ff_exp, &ds41_slots_, host_lru_budget, serr))
            fail("Ds41Streamer::init_experts: %s", serr.c_str());
        if (!cfg.ds41.ple_layers.empty()) {
            if (!ds41_stream_.init_engram(gguf, (int)cfg.ds41.ple_layers.size(),
                                          cfg.ple_n_heads, cfg.ple_head_dim, serr))
                fail("Ds41Streamer::init_engram: %s", serr.c_str());
        }
    }
    uint64_t kv_bytes = kv_rows_total * cfg.ctx * 2;
    kc_ = vk.alloc(std::max<uint64_t>(kv_bytes, 16), "kc");
    vc_ = vk.alloc(std::max<uint64_t>(kv_bytes, 16), "vc");
    if (caps_.inkling)
        logi("[mem] inkling: %d cache slots (%d physical + %d loop visits), KV %.1f MiB "
             "(k+v, %.1f MiB per slot), conv state %.2f MB (%d channels x 3 taps)",
             cfg.ink.n_cache_slots, cfg.n_layers, cfg.ink.n_cache_slots - cfg.n_layers,
             2.0 * (double)kv_bytes / 1048576.0,
             (double)((uint64_t)cfg.n_kv_heads * cfg.ctx * HD * 2) / 1048576.0,
             (double)sc_state_floats * 4.0 / 1e6, cfg.ink.n_sconv_channels);

    // Recurrent state, slot 0 = the running state. On MTP builds the spec verify
    // pass also keeps one copy per verified row (history[k] = state after k rows),
    // so a rejected draft rolls back with one device copy instead of replaying the
    // accepted prefix through the whole graph.
    const uint64_t state_floats = (uint64_t)n_ssm * cfg.ssm_dt_rank * cfg.ssm_state * cfg.ssm_state;
    const uint64_t conv_floats = (uint64_t)n_ssm * ssm_ch * (cfg.ssm_conv - 1);
    const uint64_t hist_slots = has_mtp_ ? (uint64_t)(spec_vm_ + 1) : 1ull;
    ssm_hist_stride_ = (uint32_t)state_floats;
    conv_hist_stride_ = (uint32_t)conv_floats;
    if (state_floats) {
        ssm_state_ = vk.alloc(state_floats * 4ull * hist_slots, "ssmst");
        memset(ssm_state_.ptr, 0, (size_t)ssm_state_.size);
        vk.flush(ssm_state_);
    }
    if (conv_floats) {
        ssm_conv_ = vk.alloc(conv_floats * 4ull * hist_slots, "ssmc");
        memset(ssm_conv_.ptr, 0, (size_t)ssm_conv_.size);
        vk.flush(ssm_conv_);
    }
    if (caps_.qwen4) {
        const uint64_t n = (uint64_t)(cfg.ple_conv - 1) * (uint64_t)cfg.ple_ngram *
                           (uint64_t)cfg.hc_count * (uint64_t)E;
        ple_hist_ = vk.alloc(std::max<uint64_t>(n, 16) * 4ull, "pleh");
        memset(ple_hist_.ptr, 0, (size_t)ple_hist_.size);
        vk.flush(ple_hist_);
    }
}

} // namespace aul
