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
#include <vector>

namespace aul::plat {

struct MappedFile {
    void*    base   = nullptr;   // pointer passed to munmap/UnmapViewOfFile
    uint8_t* data   = nullptr;   // view at the requested file offset, aligned
    uint64_t size   = 0;         // usable bytes from data
    uint64_t mapped_len = 0;     // bytes at base passed to munmap (POSIX)
    intptr_t native = -1;        // fd on POSIX, HANDLE on Windows
    bool     writable = false;
};
// On POSIX with align>1 `base` is the PROT_NONE reservation start and `data`
// is the aligned interior pointer (base != data is expected); `mapped_len`
// covers the whole reservation. Consumers only use `data`/`size`.

// offset/size are bytes; size=0 with writable=false means "whole file".
// align=0/1 means no alignment requirement. For align>1 the file offset must
// be a multiple of align (otherwise map_file fails); the returned `data`
// always points at file byte `offset` while also satisfying that alignment.
// `create` creates the file when missing (and extends it when the requested
// writable range does not fit). On failure `out` is reset and `err` is filled.
bool map_file(const std::string& path, uint64_t offset, uint64_t size,
              uint64_t align, bool writable, bool create,
              MappedFile& out, std::string& err);

void unmap_file(MappedFile&);

struct ReadFile {
    intptr_t native = -1; // OVERLAPPED HANDLE on Windows, fd on POSIX
    uint64_t size   = 0;
};

bool open_read_file(const std::string& path, ReadFile& out, std::string& err);
void close_read_file(ReadFile&);
bool pread_file(const ReadFile& f, uint64_t offset, void* dst, size_t size, std::string& err);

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

// Native file picker on the engine machine. `filter` is a glob such as
// "*.gguf". Windows uses GetOpenFileNameW; POSIX tries zenity then kdialog.
// Returns false with a clear error on cancel/headless/no dialog tool.
bool pick_file(const std::string& title, const std::string& filter,
               std::string& out, std::string& err);

// Windows first-run only: offer a Desktop shortcut (Aultrai Engine.lnk) once,
// storing an "asked" marker in %LOCALAPPDATA%\aultrai. No-op on POSIX and when
// AULTRAI_NO_SHORTCUT_PROMPT=1.
void maybe_offer_desktop_shortcut();

// Process-wide singleton: Windows named mutex `Local\AultraiEngineServer`,
// POSIX flock on config_dir()/server.lock. Acquire before binding/loading;
// hold for the server lifetime (OS releases on crash). Returns false with err
// when another instance holds it.
bool acquire_single_instance_lock(std::string& err);
void release_single_instance_lock();

// GET `url`, capped at `max_bytes`. Empty string on failure. The POSIX
// implementation is an intentional stub until LIN-005 adds libcurl.
std::string http_get(const std::string& url, size_t max_bytes);

// Decode a PNG/JPEG/BMP byte stream to interleaved 8-bit RGB. Windows uses the
// OS imaging component; POSIX has no decoder yet and returns false.
bool decode_image_rgb(const uint8_t* data, size_t size, std::vector<uint8_t>& rgb, int& w,
                      int& h, std::string& err);

} // namespace aul::plat
