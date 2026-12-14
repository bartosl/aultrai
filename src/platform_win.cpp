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

#include "platform.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <malloc.h>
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

} // namespace aul::plat
#endif // defined(_WIN32)
