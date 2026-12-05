// Platform-neutral host layer (design linux-port.md §2.1).
//
// No <windows.h>, no Vulkan types, no exceptions may escape this boundary.
// Every fallible call returns bool and fills `std::string& err`; the two
// string-returning helpers (`exe_path`/`exe_dir`/paths, `http_get`) return an
// empty string on failure.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace aul::plat {

struct MappedFile {
    void*    base   = nullptr;   // pointer passed to munmap/UnmapViewOfFile
    uint8_t* data   = nullptr;   // aligned view (base + offset, aligned)
    uint64_t size   = 0;         // usable bytes from data
    intptr_t native = -1;        // fd on POSIX, HANDLE on Windows
    bool     writable = false;
};

// offset/size are bytes; size=0 with writable=false means "whole file".
// align=0/1 means no alignment requirement. On POSIX the offset should be
// page-aligned; the implementation rounds it down and trims. The data pointer
// is aligned to `align` by over-mapping and trimming. `create` creates the
// file when missing (and extends it when the requested writable range does not
// fit). On failure `out` is reset and `err` is filled.
bool map_file(const std::string& path, uint64_t offset, uint64_t size,
              uint64_t align, bool writable, bool create,
              MappedFile& out, std::string& err);

void unmap_file(MappedFile&);

// msync(MS_SYNC)+fsync on POSIX, FlushViewOfFile+FlushFileBuffers on Windows.
bool flush_file(MappedFile&, std::string& err);

// ftruncate on POSIX, SetEndOfFile on Windows. Creates the file if missing.
bool resize_file(const std::string& path, uint64_t size, std::string& err);

bool file_size(const std::string& path, uint64_t& out);
bool file_mtime_ns(const std::string& path, uint64_t& out);

std::string exe_path();
std::string exe_dir();
std::string config_dir();     // %LOCALAPPDATA%\aultrai | $XDG_CONFIG_HOME/aultrai
std::string cache_dir();      // %LOCALAPPDATA%\aultrai\cache | $XDG_CACHE_HOME/aultrai
std::string temp_dir();

uint64_t total_ram_bytes();
uint64_t process_rss_bytes();
uint32_t page_size();
void     sleep_ms(int ms);
bool     open_url(const std::string& url);

// GET `url`, capped at `max_bytes`. Empty string on failure. The POSIX
// implementation is an intentional stub until LIN-005 adds libcurl.
std::string http_get(const std::string& url, size_t max_bytes);

} // namespace aul::plat
