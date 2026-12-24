// Windows platform backend — design linux-port.md §2.2.
//
// This is the only translation unit allowed to include <windows.h>, <psapi.h>,
// <shellapi.h> and <winhttp.h>.
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <commdlg.h>
#include <objbase.h>
#include <psapi.h>
#include <shellapi.h>
#include <shlguid.h>
#include <shlobj.h>
#include <shobjidl.h>
#include <winhttp.h>
#include <wincodec.h>
#include <pdh.h>
#include <pdhmsg.h>
#include <dxgi.h>
#include <powrprof.h>

#include "platform.h"

// Minimal WDDM D3DKMT ABI declarations (shared/d3dkmthk.h needs WDK NTSTATUS
// headers that are absent from the plain Windows SDK INCLUDE set).
struct AulD3dkmtOpenAdapterFromLuid {
    LUID AdapterLuid;
    UINT32 hAdapter;
};
struct AulD3dkmtQueryAdapterInfo {
    UINT32 hAdapter;
    UINT32 Type;
    void* pPrivateDriverData;
    UINT PrivateDriverDataSize;
};
struct AulD3dkmtCloseAdapter {
    UINT32 hAdapter;
};
struct AulD3dkmtAdapterPerfData {
    UINT32 PhysicalAdapterIndex;
    ULONGLONG MemoryFrequency;
    ULONGLONG MaxMemoryFrequency;
    ULONGLONG MaxMemoryFrequencyOC;
    ULONGLONG MemoryBandwidth;
    ULONGLONG PCIEBandwidth;
    ULONG FanRPM;
    ULONG Power;
    ULONG Temperature;
    UCHAR PowerStateOverride;
};
constexpr UINT32 AUL_KMTQAITYPE_ADAPTERPERFDATA = 62;
extern "C" __declspec(dllimport) LONG WINAPI
D3DKMTOpenAdapterFromLuid(AulD3dkmtOpenAdapterFromLuid*);
extern "C" __declspec(dllimport) LONG WINAPI
D3DKMTQueryAdapterInfo(const AulD3dkmtQueryAdapterInfo*);
extern "C" __declspec(dllimport) LONG WINAPI
D3DKMTCloseAdapter(const AulD3dkmtCloseAdapter*);

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <malloc.h>
#include <mutex>
#include <string>
#include <thread>

namespace aul::plat {
namespace {

bool is_pow2(uint64_t x) { return x != 0 && (x & (x - 1)) == 0; }

uintptr_t align_up_ptr(uintptr_t p, uintptr_t a) {
    return a <= 1 ? p : (p + a - 1) & ~(a - 1);
}

std::wstring widen(const std::string& s) {
    if (s.empty()) return {};
    int n = ::MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
    if (n <= 0) {
        n = ::MultiByteToWideChar(CP_ACP, 0, s.data(), (int)s.size(), nullptr, 0);
        if (n <= 0) return {};
        std::wstring w((size_t)n, L'\0');
        ::MultiByteToWideChar(CP_ACP, 0, s.data(), (int)s.size(), w.data(), n);
        return w;
    }
    std::wstring w((size_t)n, L'\0');
    ::MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), w.data(), n);
    return w;
}

std::string narrow(const std::wstring& w) {
    if (w.empty()) return {};
    int n = ::WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), nullptr, 0, nullptr, nullptr);
    if (n <= 0) return {};
    std::string s((size_t)n, '\0');
    ::WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), s.data(), n, nullptr, nullptr);
    return s;
}

std::string win_err(DWORD code) {
    wchar_t* buf = nullptr;
    DWORD n = ::FormatMessageW(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM |
                                   FORMAT_MESSAGE_IGNORE_INSERTS,
                               nullptr, code, 0, (LPWSTR)&buf, 0, nullptr);
    std::string msg;
    if (n && buf) {
        std::wstring w(buf, n);
        while (!w.empty() && (w.back() == L'\r' || w.back() == L'\n' || w.back() == L' ')) w.pop_back();
        msg = narrow(w);
    }
    if (buf) ::LocalFree(buf);
    if (msg.empty()) msg = "error " + std::to_string((unsigned long)code);
    return msg;
}

void set_err(std::string& err, const char* what, const std::string& path, DWORD code) {
    err = std::string(what) + " '" + path + "': " + win_err(code);
}

void set_err_code(std::string& err, const char* what, DWORD code) {
    err = std::string(what) + ": " + win_err(code);
}

bool set_file_size(HANDLE h, uint64_t size) {
    LARGE_INTEGER li{};
    li.QuadPart = (LONGLONG)size;
    return ::SetFilePointerEx(h, li, nullptr, FILE_BEGIN) && ::SetEndOfFile(h);
}

uint64_t file_time_to_unix_ns(const FILETIME& ft) {
    uint64_t v = ((uint64_t)ft.dwHighDateTime << 32) | ft.dwLowDateTime;
    const uint64_t epoch = 116444736000000000ull; // 1601-01-01 -> 1970-01-01 in 100ns
    return v > epoch ? (v - epoch) * 100ull : 0ull;
}

uint64_t allocation_granularity() {
    SYSTEM_INFO si{};
    ::GetSystemInfo(&si);
    return si.dwAllocationGranularity ? si.dwAllocationGranularity : 65536ull;
}

// Read-only fallback: copy the range into an aligned heap buffer, close the
// file handle, and mark native=-1 so unmap_file()/flush_file() know. The
// buffer uses _aligned_malloc() so `data` still satisfies the caller's align.
bool heap_read(HANDLE h, const std::string& path, uint64_t offset, uint64_t size,
               uint64_t align, MappedFile& out, std::string& err) {
    uint64_t a = align <= 1 ? 16 : align;
    if (a < 16) a = 16;
    if (size == 0 || size > (uint64_t)SIZE_MAX) {
        err = "map_file: invalid heap fallback size";
        ::CloseHandle(h);
        return false;
    }
    void* data = ::_aligned_malloc((size_t)size, (size_t)a);
    if (!data) {
        err = "_aligned_malloc for file fallback failed";
        ::CloseHandle(h);
        return false;
    }

    LARGE_INTEGER li{};
    li.QuadPart = (LONGLONG)offset;
    if (!::SetFilePointerEx(h, li, nullptr, FILE_BEGIN)) {
        set_err(err, "SetFilePointerEx", path, ::GetLastError());
        ::_aligned_free(data);
        ::CloseHandle(h);
        return false;
    }
    uint8_t* p = (uint8_t*)data;
    uint64_t got = 0;
    while (got < size) {
        DWORD want = (DWORD)((size - got) > (1u << 30) ? (1u << 30) : (size - got));
        DWORD read = 0;
        if (!::ReadFile(h, p + got, want, &read, nullptr) || read == 0) {
            set_err(err, "ReadFile", path, ::GetLastError());
            ::_aligned_free(data);
            ::CloseHandle(h);
            return false;
        }
        got += read;
    }
    ::CloseHandle(h);
    out.base = data;
    out.data = p;
    out.size = size;
    out.mapped_len = 0;
    out.native = -1;
    out.writable = false;
    return true;
}

// Windows refuses MapViewOfFileEx() at an address that is still reserved, but
// accepts it once the reservation is released. Reserve, align, release, then
// map at that candidate; retry with fresh candidates if another allocation
// raced us. This gives exact `align`-aligned bases for align > 64 KiB without
// VirtualAlloc2/MapViewOfFile3 (which need Win10 1803+ SDK wiring).
void* map_view_aligned(HANDLE mapping, DWORD access, uint64_t map_off, uint64_t map_len,
                       uint64_t align, const std::string& path, std::string& err) {
    if (align < 1 || map_len > UINT64_MAX - align) {
        err = "map_file: aligned reservation overflow";
        return nullptr;
    }
    const uint64_t res_len = map_len + align;
    if (res_len > (uint64_t)SIZE_MAX) {
        err = "map_file: aligned reservation too large";
        return nullptr;
    }
    for (int attempt = 0; attempt < 32; ++attempt) {
        void* res = ::VirtualAlloc(nullptr, (SIZE_T)res_len, MEM_RESERVE, PAGE_NOACCESS);
        if (!res) {
            set_err(err, "VirtualAlloc reserve", path, ::GetLastError());
            return nullptr;
        }
        uintptr_t base = align_up_ptr((uintptr_t)res, (uintptr_t)align);
        if (base < (uintptr_t)res || map_len > (uint64_t)(UINTPTR_MAX - base) ||
            base + map_len > (uintptr_t)res + res_len) {
            ::VirtualFree(res, 0, MEM_RELEASE);
            continue;
        }
        ::VirtualFree(res, 0, MEM_RELEASE); // MapViewOfFileEx needs a free base
        void* view = ::MapViewOfFileEx(mapping, access, (DWORD)(map_off >> 32),
                                       (DWORD)(map_off & 0xffffffffull), (SIZE_T)map_len,
                                       (LPVOID)base);
        if (view) return view;
        DWORD e = ::GetLastError();
        if (e != ERROR_INVALID_ADDRESS && e != ERROR_MAPPED_ALIGNMENT) {
            set_err(err, "MapViewOfFileEx", path, e);
            return nullptr;
        }
    }
    set_err(err, "MapViewOfFileEx (no free aligned base after retries)", path,
            ::GetLastError());
    return nullptr;
}

} // namespace

bool map_file(const std::string& path, uint64_t offset, uint64_t size,
              uint64_t align, bool writable, bool create,
              MappedFile& out, std::string& err) {
    out = MappedFile{};
    err.clear();

    if (align > 1 && !is_pow2(align)) {
        err = "map_file: alignment must be 0, 1 or a power of two";
        return false;
    }
    if (align > 1 && (offset % align) != 0) {
        err = "map_file: offset must be a multiple of alignment";
        return false;
    }
    if (offset > UINT64_MAX - size) {
        err = "map_file: offset+size overflow";
        return false;
    }

    DWORD access = GENERIC_READ | (writable ? GENERIC_WRITE : 0);
    DWORD share = FILE_SHARE_READ | (writable ? FILE_SHARE_WRITE : 0);
    DWORD disp = create ? OPEN_ALWAYS : OPEN_EXISTING;
    std::wstring wpath = widen(path);
    HANDLE h = ::CreateFileW(wpath.c_str(), access, share, nullptr, disp,
                             FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        set_err(err, "CreateFileW", path, ::GetLastError());
        return false;
    }

    LARGE_INTEGER fsz{};
    if (!::GetFileSizeEx(h, &fsz)) {
        set_err(err, "GetFileSizeEx", path, ::GetLastError());
        ::CloseHandle(h);
        return false;
    }
    uint64_t fsize = (uint64_t)fsz.QuadPart;

    if (size == 0 && !writable) {
        if (offset > fsize) {
            err = "map_file: offset beyond end of file: '" + path + "'";
            ::CloseHandle(h);
            return false;
        }
        size = fsize - offset;
    }

    if (offset + size > fsize) {
        if (writable && create) {
            if (!set_file_size(h, offset + size)) {
                set_err(err, "SetEndOfFile", path, ::GetLastError());
                ::CloseHandle(h);
                return false;
            }
            fsize = offset + size;
        } else {
            err = "map_file: requested range beyond end of file: '" + path + "'";
            ::CloseHandle(h);
            return false;
        }
    }

    if (size == 0) {
        out.size = 0;
        out.native = (intptr_t)h;
        out.writable = writable;
        return true;
    }

    const uint64_t gran = allocation_granularity();
    const uint64_t map_off = offset - offset % gran;
    const uint64_t delta = offset - map_off;
    const uint64_t a = align <= 1 ? 1 : align;
    if (delta > UINT64_MAX - size) {
        err = "map_file: mapping length overflow";
        ::CloseHandle(h);
        return false;
    }
    const uint64_t map_len = delta + size;
    if (map_off > UINT64_MAX - map_len) {
        err = "map_file: mapping length overflow";
        ::CloseHandle(h);
        return false;
    }
    const uint64_t map_end = map_off + map_len; // == offset + size

    DWORD prot = writable ? PAGE_READWRITE : PAGE_READONLY;
    DWORD view_access = writable ? FILE_MAP_WRITE : FILE_MAP_READ;
    // Documented failure-injection hook for the heap-fallback guard: set
    // AULTRAI_PLAT_FORCE_MAP_FAIL=1 to make CreateFileMappingW fail. Used by
    // test_platform.cpp; no effect when unset/empty/"0".
    bool force_map_fail = false;
    if (const char* f = std::getenv("AULTRAI_PLAT_FORCE_MAP_FAIL")) {
        force_map_fail = f[0] != '\0' && f[0] != '0';
    }
    HANDLE mapping = force_map_fail
                         ? nullptr
                         : ::CreateFileMappingW(h, nullptr, prot, (DWORD)(map_end >> 32),
                                                (DWORD)(map_end & 0xffffffffull), nullptr);
    if (!mapping) {
        DWORD e = ::GetLastError();
        if (!writable && a <= gran) return heap_read(h, path, offset, size, a, out, err);
        // align > 64 KiB (or writable): never downgrade to an unaligned heap
        // copy; report the failure clearly.
        err = "map_file: CreateFileMappingW failed for '" + path + "' (align " +
              std::to_string((unsigned long long)a) + "): " + win_err(e);
        ::CloseHandle(h);
        return false;
    }

    void* view = nullptr;
    if (a > gran) {
        // Exact `align`-aligned view; align > 64 KiB needs MapViewOfFileEx at
        // a free aligned base (see map_view_aligned). Never substitute an
        // unaligned heap copy for this case.
        view = map_view_aligned(mapping, view_access, map_off, map_len, a, path, err);
        ::CloseHandle(mapping);
        if (!view) {
            ::CloseHandle(h);
            if (err.empty()) set_err(err, "MapViewOfFileEx", path, ::GetLastError());
            return false;
        }
    } else {
        view = ::MapViewOfFile(mapping, view_access, (DWORD)(map_off >> 32),
                               (DWORD)(map_off & 0xffffffffull), (SIZE_T)map_len);
        ::CloseHandle(mapping);
        if (!view) {
            if (!writable) return heap_read(h, path, offset, size, a, out, err);
            set_err(err, "MapViewOfFile", path, ::GetLastError());
            ::CloseHandle(h);
            return false;
        }
    }

    uint8_t* data = (uint8_t*)view + delta;
    if (a > 1 && (uintptr_t)data % a != 0) {
        ::UnmapViewOfFile(view);
        ::CloseHandle(h);
        err = "map_file: internal alignment failure";
        return false;
    }

    out.base = view;
    out.data = data;
    out.size = size;
    out.mapped_len = map_len;
    out.native = (intptr_t)h;
    out.writable = writable;
    return true;
}

void unmap_file(MappedFile& m) {
    if (m.native == -1) {
        if (m.base) ::_aligned_free(m.base);
    } else {
        if (m.base) ::UnmapViewOfFile(m.base);
        ::CloseHandle((HANDLE)m.native);
    }
    m = MappedFile{};
}

bool open_read_file(const std::string& path, ReadFile& out, std::string& err) {
    out = ReadFile{};
    err.clear();
    std::wstring wpath = widen(path);
    HANDLE h = ::CreateFileW(wpath.c_str(), GENERIC_READ,
                             FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                             FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
                             nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        set_err(err, "CreateFileW(OVERLAPPED)", path, ::GetLastError());
        return false;
    }
    LARGE_INTEGER fsz{};
    if (!::GetFileSizeEx(h, &fsz)) {
        set_err(err, "GetFileSizeEx", path, ::GetLastError());
        ::CloseHandle(h);
        return false;
    }
    out.native = (intptr_t)h;
    out.size = (uint64_t)fsz.QuadPart;
    return true;
}

void close_read_file(ReadFile& f) {
    if (f.native != -1 && (HANDLE)f.native != INVALID_HANDLE_VALUE)
        ::CloseHandle((HANDLE)f.native);
    f = ReadFile{};
}

bool pread_file(const ReadFile& f, uint64_t offset, void* dst, size_t size, std::string& err) {
    err.clear();
    if (size == 0) return true;
    if (f.native == -1 || (HANDLE)f.native == INVALID_HANDLE_VALUE) {
        err = "pread_file: file handle is not open";
        return false;
    }
    if (offset > f.size || size > f.size - offset) {
        err = "pread_file: read past end of file";
        return false;
    }
    struct TlsEvent {
        HANDLE ev = nullptr;
        TlsEvent() { ev = ::CreateEventW(nullptr, TRUE, FALSE, nullptr); }
        ~TlsEvent() { if (ev) ::CloseHandle(ev); }
    };
    thread_local TlsEvent tls;
    if (!tls.ev) {
        set_err_code(err, "CreateEventW", ::GetLastError());
        return false;
    }
    HANDLE h = (HANDLE)f.native;
    uint8_t* p = static_cast<uint8_t*>(dst);
    uint64_t cur = offset;
    size_t rem = size;
    while (rem > 0) {
        DWORD want = (DWORD)(rem > (1u << 28) ? (1u << 28) : rem);
        ::ResetEvent(tls.ev);
        OVERLAPPED ov{};
        ov.Offset = (DWORD)(cur & 0xFFFFFFFFull);
        ov.OffsetHigh = (DWORD)(cur >> 32);
        ov.hEvent = tls.ev;
        BOOL ok = ::ReadFile(h, p, want, nullptr, &ov);
        if (!ok) {
            DWORD e = ::GetLastError();
            if (e != ERROR_IO_PENDING) {
                set_err_code(err, "ReadFile(OVERLAPPED)", e);
                return false;
            }
        }
        DWORD got = 0;
        if (!::GetOverlappedResult(h, &ov, &got, TRUE)) {
            set_err_code(err, "GetOverlappedResult", ::GetLastError());
            return false;
        }
        if (got == 0) {
            err = "pread_file: unexpected EOF";
            return false;
        }
        p += got;
        cur += got;
        rem -= got;
    }
    return true;
}

bool flush_file(MappedFile& m, std::string& err) {
    err.clear();
    if (m.native == -1) return true; // heap-backed read-only copy
    if (m.base && !::FlushViewOfFile(m.base, 0)) {
        set_err_code(err, "FlushViewOfFile", ::GetLastError());
        return false;
    }
    if (!::FlushFileBuffers((HANDLE)m.native)) {
        set_err_code(err, "FlushFileBuffers", ::GetLastError());
        return false;
    }
    return true;
}

bool resize_file(const std::string& path, uint64_t size, std::string& err) {
    err.clear();
    std::wstring wpath = widen(path);
    HANDLE h = ::CreateFileW(wpath.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                             nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        set_err(err, "CreateFileW", path, ::GetLastError());
        return false;
    }
    if (!set_file_size(h, size)) {
        set_err(err, "SetEndOfFile", path, ::GetLastError());
        ::CloseHandle(h);
        return false;
    }
    ::CloseHandle(h);
    return true;
}

bool file_size(const std::string& path, uint64_t& out) {
    std::wstring wpath = widen(path);
    WIN32_FILE_ATTRIBUTE_DATA fad{};
    if (!::GetFileAttributesExW(wpath.c_str(), GetFileExInfoStandard, &fad)) return false;
    out = ((uint64_t)fad.nFileSizeHigh << 32) | fad.nFileSizeLow;
    return true;
}

bool file_mtime_ns(const std::string& path, uint64_t& out) {
    std::wstring wpath = widen(path);
    WIN32_FILE_ATTRIBUTE_DATA fad{};
    if (!::GetFileAttributesExW(wpath.c_str(), GetFileExInfoStandard, &fad)) return false;
    out = file_time_to_unix_ns(fad.ftLastWriteTime);
    return true;
}

std::string exe_path() {
    std::wstring buf(MAX_PATH, L'\0');
    for (;;) {
        DWORD n = ::GetModuleFileNameW(nullptr, buf.data(), (DWORD)buf.size());
        if (n == 0) return {};
        if (n < buf.size()) {
            buf.resize(n);
            return narrow(buf);
        }
        if (::GetLastError() != ERROR_INSUFFICIENT_BUFFER) return {};
        buf.resize(buf.size() * 2);
    }
}

std::string exe_dir() {
    std::string p = exe_path();
    size_t pos = p.find_last_of("\\/");
    if (pos == std::string::npos) return p.empty() ? std::string() : std::string(".");
    return p.substr(0, pos);
}

std::string config_dir() {
    std::string base;
    std::wstring wbuf(32768, L'\0');
    DWORD n = ::GetEnvironmentVariableW(L"LOCALAPPDATA", wbuf.data(), (DWORD)wbuf.size());
    if (n > 0 && n < wbuf.size()) {
        wbuf.resize(n);
        base = narrow(wbuf);
    }
    if (base.empty()) {
        wbuf.assign(32768, L'\0');
        n = ::GetEnvironmentVariableW(L"APPDATA", wbuf.data(), (DWORD)wbuf.size());
        if (n > 0 && n < wbuf.size()) {
            wbuf.resize(n);
            base = narrow(wbuf);
        }
    }
    if (base.empty()) base = exe_dir();
    if (base.empty()) base = ".";
    return base + "\\aultrai";
}

std::string cache_dir() { return config_dir() + "\\cache"; }

std::string temp_dir() {
    std::wstring buf(MAX_PATH, L'\0');
    for (;;) {
        DWORD n = ::GetTempPathW((DWORD)buf.size(), buf.data());
        if (n == 0) return ".";
        if (n < buf.size()) {
            buf.resize(n);
            break;
        }
        buf.resize(n + 1);
    }
    while (buf.size() > 1 && (buf.back() == L'\\' || buf.back() == L'/')) buf.pop_back();
    return narrow(buf);
}

uint64_t total_ram_bytes() {
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    return ::GlobalMemoryStatusEx(&ms) ? (uint64_t)ms.ullTotalPhys : 0ull;
}

uint64_t process_rss_bytes() {
    PROCESS_MEMORY_COUNTERS pmc{};
    if (::GetProcessMemoryInfo(::GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return (uint64_t)pmc.WorkingSetSize;
    }
    return 0;
}

uint32_t page_size() {
    SYSTEM_INFO si{};
    ::GetSystemInfo(&si);
    return (uint32_t)si.dwPageSize;
}

void sleep_ms(int ms) {
    if (ms <= 0) return;
    std::this_thread::sleep_for(std::chrono::milliseconds(ms));
}

bool open_url(const std::string& url) {
    if (url.empty()) return false;
    std::wstring wurl = widen(url);
    HINSTANCE r = ::ShellExecuteW(nullptr, L"open", wurl.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
    return (INT_PTR)r > 32;
}

bool pick_file(const std::string& title, const std::string& filter,
               std::string& out, std::string& err) {
    out.clear();
    err.clear();
    std::wstring wtitle = widen(title);
    std::wstring wglob = widen(filter.empty() ? "*.gguf" : filter);
    std::wstring wfilter;
    wfilter += L"GGUF (";
    wfilter += wglob;
    wfilter += L")";
    wfilter.push_back(L'\0');
    wfilter += wglob;
    wfilter.push_back(L'\0');
    wfilter += L"All files (*.*)";
    wfilter.push_back(L'\0');
    wfilter += L"*.*";
    wfilter.push_back(L'\0');
    wfilter.push_back(L'\0');

    wchar_t file[32768]{};
    OPENFILENAMEW ofn{};
    ofn.lStructSize = sizeof(ofn);
    // Own the dialog by whatever window the user is looking at (the browser
    // that clicked "Open model"). A dialog with no owner can land behind the
    // browser and only flash in the taskbar; an owned dialog comes up on top
    // of its owner, centred over it.
    HWND owner = ::GetForegroundWindow();
    if (owner) {
        DWORD pid = 0;
        ::GetWindowThreadProcessId(owner, &pid);
        if (pid == ::GetCurrentProcessId()) owner = nullptr; // not our own hidden window
    }
    ofn.hwndOwner = owner;
    ofn.lpstrFilter = wfilter.c_str();
    ofn.lpstrFile = file;
    ofn.nMaxFile = (DWORD)(sizeof(file) / sizeof(file[0]));
    ofn.lpstrTitle = wtitle.empty() ? nullptr : wtitle.c_str();
    ofn.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR | OFN_EXPLORER;
    if (!::GetOpenFileNameW(&ofn)) {
        DWORD e = ::CommDlgExtendedError();
        if (e == 0) {
            err = "file selection cancelled";
        } else {
            err = "file dialog error " + std::to_string((unsigned long)e);
        }
        return false;
    }
    out = narrow(file);
    if (out.empty()) {
        err = "file selection cancelled";
        return false;
    }
    return true;
}

void maybe_offer_desktop_shortcut() {
    // Windows first-run only (called from the no-command/main path in main.cpp).
    if (const char* skip = std::getenv("AULTRAI_NO_SHORTCUT_PROMPT"); skip && *skip) return;

    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path cfg = fs::path(widen(config_dir()));
    fs::create_directories(cfg, ec);
    fs::path marker = cfg / "shortcut_asked";
    if (fs::exists(marker, ec)) return;

    std::wstring desktop;
    if (const char* d = std::getenv("AULTRAI_SHORTCUT_DESKTOP_DIR"); d && *d) {
        desktop = widen(d);
    } else {
        PWSTR p = nullptr;
        if (FAILED(::SHGetKnownFolderPath(FOLDERID_Desktop, 0, nullptr, &p))) return;
        desktop = p;
        ::CoTaskMemFree(p);
    }
    if (desktop.empty()) return;

    std::wstring lnk = desktop;
    if (lnk.back() != L'\\' && lnk.back() != L'/') lnk += L'\\';
    lnk += L"Aultrai Engine.lnk";
    if (fs::exists(fs::path(lnk), ec)) return; // already there - never nag

    bool yes = false;
    if (const char* a = std::getenv("AULTRAI_SHORTCUT_ANSWER"); a && *a) {
        yes = std::strcmp(a, "yes") == 0 || std::strcmp(a, "1") == 0;
    } else {
        int r = ::MessageBoxW(nullptr, L"Create a desktop shortcut for Aultrai Engine?",
                              L"Aultrai Engine",
                              MB_YESNO | MB_ICONQUESTION | MB_SETFOREGROUND);
        yes = (r == IDYES);
    }

    if (yes) {
        HRESULT hr_init = ::CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
        bool did_init = SUCCEEDED(hr_init);
        IShellLinkW* link = nullptr;
        HRESULT hr = ::CoCreateInstance(CLSID_ShellLink, nullptr, CLSCTX_INPROC_SERVER,
                                        IID_IShellLinkW, (void**)&link);
        if (SUCCEEDED(hr) && link) {
            std::wstring exe = widen(exe_path());
            std::wstring dir = widen(exe_dir());
            link->SetPath(exe.c_str());
            link->SetArguments(L"");
            link->SetWorkingDirectory(dir.c_str());
            link->SetIconLocation(exe.c_str(), 0);
            link->SetDescription(L"Aultrai Engine");
            IPersistFile* pf = nullptr;
            if (SUCCEEDED(link->QueryInterface(IID_IPersistFile, (void**)&pf)) && pf) {
                pf->Save(lnk.c_str(), TRUE);
                pf->Release();
            }
            link->Release();
        }
        if (did_init) ::CoUninitialize();
    }

    std::ofstream m(marker, std::ios::binary);
    if (m) m << "1\n"; // asked once; do not nag even if the user said No
}

namespace {
HANDLE g_instance_mutex = nullptr;
}

bool acquire_single_instance_lock(std::string& err) {
    err.clear();
    if (g_instance_mutex) return true;
    HANDLE m = ::CreateMutexW(nullptr, TRUE, L"Local\\AultraiEngineServer");
    if (!m) {
        err = "cannot create the Aultrai instance mutex: " + win_err(::GetLastError());
        return false;
    }
    if (::GetLastError() == ERROR_ALREADY_EXISTS) {
        // The mutex already exists: another process owns the singleton. We did
        // not get ownership (bInitialOwner is ignored for an existing object).
        ::CloseHandle(m);
        err = "another Aultrai Engine server is already running";
        return false;
    }
    g_instance_mutex = m;
    return true;
}

void release_single_instance_lock() {
    if (!g_instance_mutex) return;
    ::ReleaseMutex(g_instance_mutex);
    ::CloseHandle(g_instance_mutex);
    g_instance_mutex = nullptr;
}

std::string http_get(const std::string& raw_url, size_t max_bytes) {
    std::string url = raw_url;
    if (url.rfind("http://", 0) != 0 && url.rfind("https://", 0) != 0) url = "https://" + url;
    std::wstring wurl = widen(url);
    if (wurl.empty()) return {};

    URL_COMPONENTS uc{};
    uc.dwStructSize = sizeof(uc);
    wchar_t host[256]{}, path[4096]{}, extra[4096]{}, scheme[16]{};
    uc.lpszHostName = host;
    uc.dwHostNameLength = 255;
    uc.lpszUrlPath = path;
    uc.dwUrlPathLength = 4095;
    uc.lpszExtraInfo = extra;
    uc.dwExtraInfoLength = 4095;
    uc.lpszScheme = scheme;
    uc.dwSchemeLength = 15;
    if (!::WinHttpCrackUrl(wurl.c_str(), (DWORD)wurl.size(), 0, &uc)) return {};

    std::wstring target = path;
    target += extra;
    bool https = uc.nScheme == INTERNET_SCHEME_HTTPS;

    HINTERNET ses = ::WinHttpOpen(L"aultrai/1.0", WINHTTP_ACCESS_TYPE_DEFAULT_PROXY,
                                  WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
    if (!ses) return {};
    HINTERNET con = ::WinHttpConnect(ses, host, uc.nPort, 0);
    std::string out;
    if (con) {
        DWORD flags = https ? WINHTTP_FLAG_SECURE : 0;
        HINTERNET req = ::WinHttpOpenRequest(con, L"GET", target.c_str(), nullptr,
                                             WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, flags);
        if (req) {
            const wchar_t* hdr =
                L"User-Agent: Mozilla/5.0 (aultrai)\r\nAccept: text/html,text/plain,*/*\r\n";
            ::WinHttpAddRequestHeaders(req, hdr, (DWORD)-1L, WINHTTP_ADDREQ_FLAG_ADD);
            if (::WinHttpSendRequest(req, WINHTTP_NO_ADDITIONAL_HEADERS, 0, WINHTTP_NO_REQUEST_DATA,
                                     0, 0, 0) &&
                ::WinHttpReceiveResponse(req, nullptr)) {
                DWORD avail = 0;
                while (::WinHttpQueryDataAvailable(req, &avail) && avail > 0) {
                    std::string buf(avail, '\0');
                    DWORD read = 0;
                    if (!::WinHttpReadData(req, buf.data(), avail, &read) || read == 0) break;
                    out.append(buf.data(), read);
                    if (out.size() >= max_bytes) break;
                }
            }
            ::WinHttpCloseHandle(req);
        }
        ::WinHttpCloseHandle(con);
    }
    ::WinHttpCloseHandle(ses);
    if (out.size() > max_bytes) out.resize(max_bytes);
    return out;
}

bool decode_image_rgb(const uint8_t* data, size_t size, std::vector<uint8_t>& rgb, int& w,
                      int& h, std::string& err) {
    rgb.clear();
    w = h = 0;
    if (!data || !size || size > 0xFFFFFFFFull) {
        err = "empty or oversized image";
        return false;
    }
    const HRESULT co = ::CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    (void)co;
    IWICImagingFactory* factory = nullptr;
    IWICStream* stream = nullptr;
    IWICBitmapDecoder* decoder = nullptr;
    IWICBitmapFrameDecode* frame = nullptr;
    IWICFormatConverter* conv = nullptr;
    bool ok = false;
    do {
        if (FAILED(::CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
                                      IID_PPV_ARGS(&factory)))) {
            err = "WIC factory unavailable";
            break;
        }
        if (FAILED(factory->CreateStream(&stream)) ||
            FAILED(stream->InitializeFromMemory(const_cast<BYTE*>(data), (DWORD)size))) {
            err = "WIC stream init failed";
            break;
        }
        if (FAILED(factory->CreateDecoderFromStream(stream, nullptr, WICDecodeMetadataCacheOnLoad,
                                                    &decoder))) {
            err = "unsupported image format";
            break;
        }
        if (FAILED(decoder->GetFrame(0, &frame))) {
            err = "image has no frame";
            break;
        }
        if (FAILED(factory->CreateFormatConverter(&conv)) ||
            FAILED(conv->Initialize(frame, GUID_WICPixelFormat24bppRGB, WICBitmapDitherTypeNone,
                                    nullptr, 0.0, WICBitmapPaletteTypeCustom))) {
            err = "image conversion failed";
            break;
        }
        UINT ww = 0, hh = 0;
        if (FAILED(conv->GetSize(&ww, &hh)) || !ww || !hh || (uint64_t)ww * hh > (1ull << 28)) {
            err = "invalid image size";
            break;
        }
        rgb.resize((size_t)ww * hh * 3);
        const UINT stride = ww * 3;
        if (FAILED(conv->CopyPixels(nullptr, stride, (UINT)rgb.size(), rgb.data()))) {
            err = "image pixel copy failed";
            break;
        }
        w = (int)ww;
        h = (int)hh;
        ok = true;
    } while (false);
    if (conv) conv->Release();
    if (frame) frame->Release();
    if (decoder) decoder->Release();
    if (stream) stream->Release();
    if (factory) factory->Release();
    if (!ok) rgb.clear();
    return ok;
}

// ---------------------------------------------------------------------------
// Live host telemetry (HW X-Ray /api/sysinfo). Everything is read from the OS:
// GetSystemTimes + CallNtPowerInformation (CPU), DXGI + PDH GPU Engine /
// GPU Adapter Memory counters (GPU), GlobalMemoryStatusEx +
// GetPhysicallyInstalledSystemMemory (RAM), PDH PhysicalDisk (disk), and
// PDH Energy Meter RAPL (CPU package power). Temperature, GPU clock and
// memory bandwidth have no standard Windows counter, so they stay absent.
// ---------------------------------------------------------------------------
namespace {

std::string lower_ascii(std::string s) {
    for (char& c : s)
        if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    return s;
}

std::string trim_ws(std::string s) {
    size_t a = 0, b = s.size();
    while (a < b && (unsigned char)s[a] <= ' ') ++a;
    while (b > a && (unsigned char)s[b - 1] <= ' ') --b;
    return s.substr(a, b - a);
}

std::string registry_cpu_name() {
    wchar_t buf[512];
    DWORD sz = sizeof(buf);
    if (::RegGetValueW(HKEY_LOCAL_MACHINE,
                       L"HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0",
                       L"ProcessorNameString", RRF_RT_REG_SZ, nullptr, buf, &sz) ==
        ERROR_SUCCESS) {
        buf[511] = 0;
        return trim_ws(narrow(buf));
    }
    return {};
}

int cpu_core_count() {
    DWORD len = 0;
    ::GetLogicalProcessorInformation(nullptr, &len);
    if (!len) return 0;
    std::vector<BYTE> buf(len);
    if (!::GetLogicalProcessorInformation(
            reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION>(buf.data()), &len))
        return 0;
    int cores = 0;
    const size_t n = len / sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION);
    const auto* info = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION*>(buf.data());
    for (size_t i = 0; i < n; ++i)
        if (info[i].Relationship == RelationProcessorCore) ++cores;
    return cores;
}

// PROCESSOR_POWER_INFORMATION for CallNtPowerInformation(ProcessorInformation).
// Newer Windows SDKs no longer ship the typedef in powrprof.h, so define the
// documented ABI-compatible layout locally.
#ifndef _PROCESSOR_POWER_INFORMATION_DEFINED
#define _PROCESSOR_POWER_INFORMATION_DEFINED
struct PROCESSOR_POWER_INFORMATION {
    ULONG Number;
    ULONG MaxMhz;
    ULONG CurrentMhz;
    ULONG MhzLimit;
    ULONG MaxIdleState;
    ULONG CurrentIdleState;
};
#endif

double cpu_freq_mhz_now() {
    static HMODULE powr = ::LoadLibraryW(L"powrprof.dll");
    if (!powr) return -1.0;
    using Fn = LONG(WINAPI*)(POWER_INFORMATION_LEVEL, PVOID, ULONG, PVOID, ULONG);
    static Fn fn = reinterpret_cast<Fn>(::GetProcAddress(powr, "CallNtPowerInformation"));
    if (!fn) return -1.0;
    SYSTEM_INFO si{};
    ::GetSystemInfo(&si);
    DWORD cpus = si.dwNumberOfProcessors ? si.dwNumberOfProcessors : 1;
    std::vector<PROCESSOR_POWER_INFORMATION> ppi(cpus);
    LONG st = fn(ProcessorInformation, nullptr, 0, ppi.data(),
                 (ULONG)(ppi.size() * sizeof(PROCESSOR_POWER_INFORMATION)));
    if (st != 0) return -1.0;
    double sum = 0.0;
    int n = 0;
    for (const auto& e : ppi) {
        if (e.CurrentMhz > 0) { sum += (double)e.CurrentMhz; ++n; }
    }
    return n ? sum / n : -1.0;
}

// Extract a formatted wildcard counter array, sum items whose (lowercased)
// instance name contains `needle` (or all items when needle is empty).
bool pdh_sum_array(PDH_HCOUNTER counter, const std::string& needle, double& sum,
                   bool& any_match) {
    sum = 0.0;
    any_match = false;
    if (!counter) return false;
    DWORD size = 0, count = 0;
    PDH_STATUS st = ::PdhGetFormattedCounterArrayW(counter, PDH_FMT_DOUBLE | PDH_FMT_NOCAP100,
                                                   &size, &count, nullptr);
    if (st != (PDH_STATUS)PDH_MORE_DATA || size == 0) return false;
    std::vector<BYTE> buf(size);
    auto* items = reinterpret_cast<PPDH_FMT_COUNTERVALUE_ITEM_W>(buf.data());
    st = ::PdhGetFormattedCounterArrayW(counter, PDH_FMT_DOUBLE | PDH_FMT_NOCAP100, &size,
                                        &count, items);
    if (st != ERROR_SUCCESS) return false;
    for (DWORD i = 0; i < count; ++i) {
        if (items[i].FmtValue.CStatus != PDH_CSTATUS_VALID_DATA &&
            items[i].FmtValue.CStatus != PDH_CSTATUS_NEW_DATA)
            continue;
        const std::string name =
            lower_ascii(items[i].szName ? narrow(items[i].szName) : std::string());
        if (!needle.empty() && name.find(needle) == std::string::npos) continue;
        const double v = items[i].FmtValue.doubleValue;
        if (std::isfinite(v)) { sum += v; any_match = true; }
    }
    return any_match;
}

struct TelemetryState {
    std::mutex mu;
    double last_at = -1.0;
    SysInfo cached;
    bool have_cache = false;

    // CPU load via GetSystemTimes delta
    bool cpu_init = false;
    uint64_t prev_idle = 0, prev_kern = 0, prev_user = 0;

    // CPU name/cores
    std::string cpu_name;
    int cores = 0, threads = 0;

    // GPU identity via DXGI
    bool gpu_init = false;
    bool gpu_has_luid = false;
    LUID gpu_luid_id{};
    std::string gpu_name;
    std::string gpu_luid; // "luid_0x00000000_0x00012af7"

    // PDH query
    bool pdh_tried = false;
    PDH_HQUERY query = nullptr;
    PDH_HCOUNTER c_gpu_eng = nullptr;
    PDH_HCOUNTER c_gpu_ded = nullptr;
    PDH_HCOUNTER c_gpu_shr = nullptr;
    PDH_HCOUNTER c_energy = nullptr;
    PDH_HCOUNTER c_disk = nullptr;
    PDH_HCOUNTER c_cpu_freq = nullptr;
    PDH_HCOUNTER c_cpu_perf = nullptr;
    bool pdh_first = true;
};

double mono_now_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

void init_gpu(TelemetryState& ts) {
    ts.gpu_init = true;
    IDXGIFactory1* fac = nullptr;
    if (FAILED(::CreateDXGIFactory1(__uuidof(IDXGIFactory1),
                                    reinterpret_cast<void**>(&fac))) ||
        !fac)
        return;
    for (UINT i = 0;; ++i) {
        IDXGIAdapter1* ad = nullptr;
        if (fac->EnumAdapters1(i, &ad) == DXGI_ERROR_NOT_FOUND) break;
        if (!ad) continue;
        DXGI_ADAPTER_DESC1 d{};
        if (SUCCEEDED(ad->GetDesc1(&d)) &&
            !(d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) && d.Description[0]) {
            ts.gpu_name = trim_ws(narrow(d.Description));
            ts.gpu_luid_id = d.AdapterLuid;
            ts.gpu_has_luid = true;
            char buf[64];
            snprintf(buf, sizeof(buf), "luid_0x%08x_0x%08x", (unsigned)d.AdapterLuid.HighPart,
                     (unsigned)d.AdapterLuid.LowPart);
            ts.gpu_luid = lower_ascii(buf);
            ad->Release();
            break;
        }
        ad->Release();
    }
    fac->Release();
}

// GPU die temperature through the WDDM kernel thunk Task Manager uses
// (KMTQAITYPE_ADAPTERPERFDATA). Drivers that do not report it yield 0 -> -1.
double gpu_temp_c_now(const TelemetryState& ts) {
    if (!ts.gpu_has_luid) return -1.0;
    AulD3dkmtOpenAdapterFromLuid open{};
    open.AdapterLuid = ts.gpu_luid_id;
    if (D3DKMTOpenAdapterFromLuid(&open) != 0 || !open.hAdapter) return -1.0;
    AulD3dkmtAdapterPerfData perf{};
    perf.PhysicalAdapterIndex = 0;
    AulD3dkmtQueryAdapterInfo qi{};
    qi.hAdapter = open.hAdapter;
    qi.Type = AUL_KMTQAITYPE_ADAPTERPERFDATA;
    qi.pPrivateDriverData = &perf;
    qi.PrivateDriverDataSize = sizeof(perf);
    const LONG st = D3DKMTQueryAdapterInfo(&qi);
    AulD3dkmtCloseAdapter close{};
    close.hAdapter = open.hAdapter;
    D3DKMTCloseAdapter(&close);
    if (st != 0 || perf.Temperature == 0) return -1.0;
    const double c = (double)perf.Temperature / 10.0;
    return (c > 0.0 && c < 150.0) ? c : -1.0;
}

void init_pdh(TelemetryState& ts) {
    ts.pdh_tried = true;
    if (::PdhOpenQueryW(nullptr, 0, &ts.query) != ERROR_SUCCESS) {
        ts.query = nullptr;
        return;
    }
    auto add = [&](const wchar_t* path, PDH_HCOUNTER& c) {
        if (::PdhAddEnglishCounterW(ts.query, path, 0, &c) != ERROR_SUCCESS) c = nullptr;
    };
    add(L"\\GPU Engine(*)\\Utilization Percentage", ts.c_gpu_eng);
    add(L"\\GPU Adapter Memory(*)\\Dedicated Usage", ts.c_gpu_ded);
    add(L"\\GPU Adapter Memory(*)\\Shared Usage", ts.c_gpu_shr);
    add(L"\\Energy Meter(*)\\Power", ts.c_energy);
    add(L"\\PhysicalDisk(_Total)\\% Disk Time", ts.c_disk);
    add(L"\\Processor Information(_Total)\\Processor Frequency", ts.c_cpu_freq);
    add(L"\\Processor Information(_Total)\\% Processor Performance", ts.c_cpu_perf);
    ::PdhCollectQueryData(ts.query);
    if (ts.c_gpu_eng || ts.c_disk || ts.c_energy || ts.c_cpu_perf) {
        // Rate counters need two samples; one short wait on the very first
        // call gives the inspector a real reading immediately.
        ::Sleep(110);
        ::PdhCollectQueryData(ts.query);
    }
}

} // namespace

bool read_sysinfo(SysInfo& out) {
    static TelemetryState ts;
    std::lock_guard<std::mutex> lk(ts.mu);
    const double now = mono_now_s();
    if (ts.have_cache && now - ts.last_at < 0.45) {
        out = ts.cached;
        return out.valid;
    }

    SysInfo s;
    s.valid = true;

    if (!ts.cpu_init) {
        ts.cpu_init = true;
        ts.cpu_name = registry_cpu_name();
        ts.cores = cpu_core_count();
        SYSTEM_INFO si{};
        ::GetSystemInfo(&si);
        ts.threads = (int)si.dwNumberOfProcessors;
    }
    s.cpu_name = ts.cpu_name;
    s.cpu_cores = ts.cores;
    s.cpu_threads = ts.threads;

    // CPU load: delta of GetSystemTimes (kernel includes idle).
    auto read_times = [](uint64_t& idle, uint64_t& kern, uint64_t& user) {
        FILETIME i{}, k{}, u{};
        if (!::GetSystemTimes(&i, &k, &u)) return false;
        idle = ((uint64_t)i.dwHighDateTime << 32) | i.dwLowDateTime;
        kern = ((uint64_t)k.dwHighDateTime << 32) | k.dwLowDateTime;
        user = ((uint64_t)u.dwHighDateTime << 32) | u.dwLowDateTime;
        return true;
    };
    if (ts.prev_idle == 0 && ts.prev_kern == 0 && ts.prev_user == 0) {
        uint64_t i, k, u;
        if (read_times(i, k, u)) {
            ts.prev_idle = i; ts.prev_kern = k; ts.prev_user = u;
            ::Sleep(90);
        }
    }
    {
        uint64_t idle = 0, kern = 0, user = 0;
        if (read_times(idle, kern, user) && ts.prev_kern != 0) {
            const uint64_t dIdle = idle >= ts.prev_idle ? idle - ts.prev_idle : 0;
            const uint64_t dKern = kern >= ts.prev_kern ? kern - ts.prev_kern : 0;
            const uint64_t dUser = user >= ts.prev_user ? user - ts.prev_user : 0;
            const uint64_t total = dKern + dUser;
            if (total > 0) {
                const uint64_t busy = total > dIdle ? total - dIdle : 0;
                double pct = 100.0 * (double)busy / (double)total;
                s.cpu_load_pct = std::max(0.0, std::min(100.0, pct));
            }
            ts.prev_idle = idle; ts.prev_kern = kern; ts.prev_user = user;
        }
    }

    s.cpu_freq_mhz = cpu_freq_mhz_now();

    // RAM
    {
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        if (::GlobalMemoryStatusEx(&ms)) {
            s.ram_total_bytes = ms.ullTotalPhys;
            s.ram_avail_bytes = ms.ullAvailPhys;
        }
        unsigned long long kb = 0;
        if (::GetPhysicallyInstalledSystemMemory(&kb)) s.ram_installed_bytes = kb * 1024ull;
    }

    if (!ts.gpu_init) init_gpu(ts);
    s.gpu_name = ts.gpu_name;
    s.gpu_temp_c = gpu_temp_c_now(ts);

    if (!ts.pdh_tried) init_pdh(ts);
    if (ts.query) {
        if (!ts.pdh_first) ::PdhCollectQueryData(ts.query);
        const double elapsed = ts.last_at >= 0.0 ? now - ts.last_at : 1.0;
        if (elapsed >= 0.4 || ts.pdh_first) {
            double sum = 0.0;
            bool any = false;
            if (ts.c_gpu_eng && !ts.gpu_luid.empty() &&
                pdh_sum_array(ts.c_gpu_eng, ts.gpu_luid, sum, any)) {
                s.gpu_load_pct = std::max(0.0, std::min(100.0, sum));
            }
            if (!ts.gpu_luid.empty()) {
                double ded = 0.0, shr = 0.0;
                bool any_ded = false, any_shr = false;
                if (ts.c_gpu_ded)
                    pdh_sum_array(ts.c_gpu_ded, ts.gpu_luid, ded, any_ded);
                if (ts.c_gpu_shr)
                    pdh_sum_array(ts.c_gpu_shr, ts.gpu_luid, shr, any_shr);
                if (any_ded || any_shr)
                    s.gpu_mem_used_gb = (ded + shr) / (1024.0 * 1024.0 * 1024.0);
            }
            if (ts.c_cpu_freq && ts.c_cpu_perf) {
                PDH_FMT_COUNTERVALUE fv{}, pv{};
                if (::PdhGetFormattedCounterValue(ts.c_cpu_freq, PDH_FMT_DOUBLE, nullptr,
                                                  &fv) == ERROR_SUCCESS &&
                    ::PdhGetFormattedCounterValue(ts.c_cpu_perf,
                                                  PDH_FMT_DOUBLE | PDH_FMT_NOCAP100, nullptr,
                                                  &pv) == ERROR_SUCCESS &&
                    (fv.CStatus == PDH_CSTATUS_VALID_DATA ||
                     fv.CStatus == PDH_CSTATUS_NEW_DATA) &&
                    (pv.CStatus == PDH_CSTATUS_VALID_DATA ||
                     pv.CStatus == PDH_CSTATUS_NEW_DATA) && std::isfinite(fv.doubleValue) &&
                    std::isfinite(pv.doubleValue) && fv.doubleValue > 100.0 &&
                    pv.doubleValue > 1.0) {
                    const double mhz = fv.doubleValue * pv.doubleValue / 100.0;
                    if (mhz > 100.0 && mhz < 10000.0) s.cpu_freq_mhz = mhz;
                }
            }

            if (ts.c_energy) {
                double e = 0.0;
                bool any_e = false;
                pdh_sum_array(ts.c_energy, "_pkg", e, any_e);
                if (any_e && e > 0.0) {
                    const double watts = e / 1000.0;
                    if (watts > 0.2 && watts < 500.0) s.cpu_power_w = watts;
                }
            }
            if (ts.c_disk) {
                PDH_FMT_COUNTERVALUE val{};
                if (::PdhGetFormattedCounterValue(ts.c_disk, PDH_FMT_DOUBLE | PDH_FMT_NOCAP100,
                                                  nullptr, &val) == ERROR_SUCCESS &&
                    (val.CStatus == PDH_CSTATUS_VALID_DATA ||
                     val.CStatus == PDH_CSTATUS_NEW_DATA) &&
                    std::isfinite(val.doubleValue)) {
                    s.disk_busy_pct = std::max(0.0, std::min(100.0, val.doubleValue));
                }
            }
        }
        ts.pdh_first = false;
    }

    ts.cached = s;
    ts.have_cache = true;
    ts.last_at = now;
    out = s;
    return s.valid;
}

} // namespace aul::plat
#endif // defined(_WIN32)
