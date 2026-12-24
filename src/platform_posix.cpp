// POSIX (Linux) platform backend — design linux-port.md §2.2.
//
// Only POSIX headers here; no <windows.h>. Linux/x86-64 is the target, but the
// code sticks to POSIX.1-2008 + /proc where noted.
#if !defined(_WIN32)
#include "platform.h"

#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <string>
#include <thread>
#include <chrono>
#include <vector>

#include <fcntl.h>
#include <signal.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

namespace aul::plat {
namespace {

bool is_pow2(uint64_t x) { return x != 0 && (x & (x - 1)) == 0; }

uintptr_t align_up_ptr(uintptr_t p, uintptr_t a) {
    return a <= 1 ? p : (p + a - 1) & ~(a - 1);
}

void set_err(std::string& err, const char* what, const std::string& path, int e) {
    char buf[1024];
    std::snprintf(buf, sizeof(buf), "%s '%s': %s", what, path.c_str(), std::strerror(e));
    err = buf;
}

void set_errno(std::string& err, const char* what, int e) {
    char buf[512];
    std::snprintf(buf, sizeof(buf), "%s: %s", what, std::strerror(e));
    err = buf;
}

uint64_t os_page_size() {
    long ps = ::sysconf(_SC_PAGESIZE);
    return ps > 0 ? (uint64_t)ps : 4096ull;
}

// Fallback for environments where mmap fails (ENOMEM, odd filesystem, ...).
// Read-only only: copy the requested range into an aligned heap buffer and
// close the fd. native=-1 marks the buffer so unmap_file()/flush_file() know.
bool heap_read(int fd, const std::string& path, uint64_t offset, uint64_t size,
               uint64_t align, MappedFile& out, std::string& err) {
    uint64_t a = align <= 1 ? 1 : align;
    if (size > UINT64_MAX - a || size + a > (uint64_t)SIZE_MAX) {
        err = "map_file: fallback buffer size overflow";
        ::close(fd);
        return false;
    }
    uint64_t cap = size + a; // rounding at most a-1, keep one extra
    void* raw = std::malloc((size_t)cap);
    if (!raw) {
        set_errno(err, "malloc for file fallback", ENOMEM);
        ::close(fd);
        return false;
    }
    uint8_t* data = (uint8_t*)align_up_ptr((uintptr_t)raw, (uintptr_t)a);
    uint64_t got = 0;
    while (got < size) {
        size_t want = (size_t)((size - got) > (1u << 30) ? (1u << 30) : (size - got));
        ssize_t n = ::pread(fd, data + got, want, (off_t)(offset + got));
        if (n < 0) {
            if (errno == EINTR) continue;
            set_err(err, "pread", path, errno);
            std::free(raw);
            ::close(fd);
            return false;
        }
        if (n == 0) {
            err = "pread: unexpected end of file for '" + path + "'";
            std::free(raw);
            ::close(fd);
            return false;
        }
        got += (uint64_t)n;
    }
    ::close(fd);
    out.base = raw;
    out.data = data;
    out.size = size;
    out.mapped_len = 0;
    out.native = -1;
    out.writable = false;
    return true;
}

bool parse_meminfo_total(uint64_t& out) {
    std::ifstream f("/proc/meminfo");
    std::string key, unit;
    uint64_t value = 0;
    if (!f) return false;
    while (f >> key >> value >> unit) {
        if (key == "MemTotal:") {
            out = value * 1024ull; // kB -> bytes
            return true;
        }
        std::string rest;
        std::getline(f, rest); // skip the remainder of the line
    }
    return false;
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

    int flags = O_RDONLY;
    if (writable) {
        flags = O_RDWR | (create ? O_CREAT : 0);
    }
    int fd = ::open(path.c_str(), flags, 0644);
    if (fd < 0) {
        set_err(err, "open", path, errno);
        return false;
    }

    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        set_err(err, "fstat", path, errno);
        ::close(fd);
        return false;
    }
    if (!S_ISREG(st.st_mode)) {
        err = "map_file: not a regular file: '" + path + "'";
        ::close(fd);
        return false;
    }
    uint64_t fsize = (uint64_t)st.st_size;

    if (size == 0 && !writable) {
        if (offset > fsize) {
            err = "map_file: offset beyond end of file: '" + path + "'";
            ::close(fd);
            return false;
        }
        size = fsize - offset;
    }

    if (offset + size > fsize) {
        if (writable && create) {
            if (::ftruncate(fd, (off_t)(offset + size)) != 0) {
                set_err(err, "ftruncate", path, errno);
                ::close(fd);
                return false;
            }
            fsize = offset + size;
        } else {
            err = "map_file: requested range beyond end of file: '" + path + "'";
            ::close(fd);
            return false;
        }
    }

    if (size == 0) {
        out.size = 0;
        out.native = (intptr_t)fd; // unmap_file() closes it
        out.writable = writable;
        return true;
    }

    const uint64_t page = os_page_size();
    const uint64_t map_off = offset & ~(page - 1);
    const uint64_t delta = offset - map_off;
    const uint64_t a = align <= 1 ? 1 : align;
    if (delta > UINT64_MAX - size) {
        err = "map_file: mapping length overflow";
        ::close(fd);
        return false;
    }
    const uint64_t len = delta + size; // [map_off, offset+size)

    int prot = writable ? (PROT_READ | PROT_WRITE) : PROT_READ;
    void* base = nullptr;
    uint8_t* data = nullptr;
    uint64_t mapped_len = 0;

    if (a <= 1) {
        base = ::mmap(nullptr, (size_t)len, prot, MAP_SHARED, fd, (off_t)map_off);
        if (base == MAP_FAILED) {
            if (writable) {
                set_err(err, "mmap", path, errno);
                ::close(fd);
                return false;
            }
            return heap_read(fd, path, offset, size, a, out, err);
        }
        data = (uint8_t*)base + delta;
        mapped_len = len;
    } else {
        // Reserve address space, then MAP_FIXED the file at an address that is
        // aligned to `a`; `data` therefore points exactly at file `offset`.
        if (len > UINT64_MAX - a) {
            err = "map_file: reservation length overflow";
            ::close(fd);
            return false;
        }
        const uint64_t res_len = len + a;
        if ((uintptr_t)res_len != res_len) {
            err = "map_file: reservation length overflow";
            ::close(fd);
            return false;
        }
        void* res = ::mmap(nullptr, (size_t)res_len, PROT_NONE,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (res == MAP_FAILED) {
            if (writable) {
                set_err(err, "mmap reserve", path, errno);
                ::close(fd);
                return false;
            }
            return heap_read(fd, path, offset, size, a, out, err);
        }
        uintptr_t aligned = align_up_ptr((uintptr_t)res, (uintptr_t)a);
        if (aligned < (uintptr_t)res || aligned + len < aligned) {
            ::munmap(res, (size_t)res_len);
            err = "map_file: aligned address overflow";
            ::close(fd);
            return false;
        }
        void* got = ::mmap((void*)aligned, (size_t)len, prot, MAP_SHARED | MAP_FIXED,
                           fd, (off_t)map_off);
        if (got == MAP_FAILED) {
            int e = errno;
            ::munmap(res, (size_t)res_len);
            if (writable) {
                set_err(err, "mmap fixed", path, e);
                ::close(fd);
                return false;
            }
            return heap_read(fd, path, offset, size, a, out, err);
        }
        base = res;
        data = (uint8_t*)aligned + delta;
        mapped_len = res_len;
        if ((uintptr_t)data % a != 0) {
            ::munmap(res, (size_t)res_len);
            err = "map_file: internal alignment failure";
            ::close(fd);
            return false;
        }
    }

    out.base = base;
    out.data = data;
    out.size = size;
    out.mapped_len = mapped_len;
    out.native = (intptr_t)fd;
    out.writable = writable;
    return true;
}

void unmap_file(MappedFile& m) {
    if (m.native == -1) {
        // Heap fallback (read-only).
        if (m.base) std::free(m.base);
    } else if (m.base) {
        uint64_t len = m.mapped_len ? m.mapped_len : m.size;
        ::munmap(m.base, (size_t)len);
    }
    if (m.native != -1) ::close((int)m.native);
    m = MappedFile{};
}

bool open_read_file(const std::string& path, ReadFile& out, std::string& err) {
    out = ReadFile{};
    err.clear();
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        set_err(err, "open", path, errno);
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        set_err(err, "fstat", path, errno ? errno : EINVAL);
        ::close(fd);
        return false;
    }
    out.native = (intptr_t)fd;
    out.size = (uint64_t)st.st_size;
    return true;
}

void close_read_file(ReadFile& f) {
    if (f.native != -1) ::close((int)f.native);
    f = ReadFile{};
}

bool pread_file(const ReadFile& f, uint64_t offset, void* dst, size_t size, std::string& err) {
    err.clear();
    if (size == 0) return true;
    if (f.native == -1) {
        err = "pread_file: fd is not open";
        return false;
    }
    if (offset > f.size || size > f.size - offset) {
        err = "pread_file: read past end of file";
        return false;
    }
    int fd = (int)f.native;
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t got = 0;
    while (got < size) {
        size_t want = (size - got) > (1u << 28) ? (1u << 28) : (size - got);
        ssize_t n = ::pread(fd, p + got, want, (off_t)(offset + got));
        if (n < 0) {
            if (errno == EINTR) continue;
            set_errno(err, "pread", errno);
            return false;
        }
        if (n == 0) {
            err = "pread_file: unexpected EOF";
            return false;
        }
        got += (size_t)n;
    }
    return true;
}

bool flush_file(MappedFile& m, std::string& err) {
    err.clear();
    if (!m.base) return true;
    if (m.native == -1) return true; // heap-backed read-only copy
    uint64_t len = m.mapped_len ? m.mapped_len : m.size;
    if (::msync(m.base, (size_t)len, MS_SYNC) != 0) {
        set_errno(err, "msync", errno);
        return false;
    }
    if (::fsync((int)m.native) != 0) {
        set_errno(err, "fsync", errno);
        return false;
    }
    return true;
}

bool resize_file(const std::string& path, uint64_t size, std::string& err) {
    err.clear();
    int fd = ::open(path.c_str(), O_WRONLY | O_CREAT, 0644);
    if (fd < 0) {
        set_err(err, "open", path, errno);
        return false;
    }
    if (::ftruncate(fd, (off_t)size) != 0) {
        set_err(err, "ftruncate", path, errno);
        ::close(fd);
        return false;
    }
    if (::close(fd) != 0) {
        set_err(err, "close", path, errno);
        return false;
    }
    return true;
}

bool file_size(const std::string& path, uint64_t& out) {
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0) return false;
    out = (uint64_t)st.st_size;
    return true;
}

bool file_mtime_ns(const std::string& path, uint64_t& out) {
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0) return false;
    out = (uint64_t)st.st_mtim.tv_sec * 1000000000ull + (uint64_t)st.st_mtim.tv_nsec;
    return true;
}

std::string exe_path() {
    char buf[PATH_MAX];
    ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0) return {};
    buf[n] = '\0';
    return std::string(buf, (size_t)n);
}

std::string exe_dir() {
    std::string p = exe_path();
    size_t pos = p.find_last_of('/');
    if (pos == std::string::npos) return p.empty() ? std::string() : std::string(".");
    if (pos == 0) return "/";
    return p.substr(0, pos);
}

std::string config_dir() {
    const char* xdg = std::getenv("XDG_CONFIG_HOME");
    std::string base;
    if (xdg && *xdg) {
        base = xdg;
    } else {
        const char* home = std::getenv("HOME");
        base = (home && *home) ? std::string(home) + "/.config" : exe_dir();
    }
    if (base.empty()) base = ".";
    if (base.back() != '/') base += '/';
    return base + "aultrai";
}

std::string cache_dir() {
    const char* xdg = std::getenv("XDG_CACHE_HOME");
    std::string base;
    if (xdg && *xdg) {
        base = xdg;
    } else {
        const char* home = std::getenv("HOME");
        base = (home && *home) ? std::string(home) + "/.cache" : exe_dir();
    }
    if (base.empty()) base = ".";
    if (base.back() != '/') base += '/';
    return base + "aultrai";
}

std::string temp_dir() {
    const char* t = std::getenv("TMPDIR");
    if (t && *t) {
        std::string s = t;
        while (s.size() > 1 && s.back() == '/') s.pop_back();
        return s;
    }
    return "/tmp";
}

uint64_t total_ram_bytes() {
    long pages = ::sysconf(_SC_PHYS_PAGES);
    long page = ::sysconf(_SC_PAGESIZE);
    if (pages > 0 && page > 0) return (uint64_t)pages * (uint64_t)page;
    uint64_t v = 0;
    return parse_meminfo_total(v) ? v : 0;
}

uint64_t process_rss_bytes() {
    std::ifstream f("/proc/self/statm");
    uint64_t total = 0, resident = 0;
    if (f >> total >> resident) return resident * os_page_size();
    return 0;
}

uint32_t page_size() { return (uint32_t)os_page_size(); }

void sleep_ms(int ms) {
    if (ms <= 0) return;
    std::this_thread::sleep_for(std::chrono::milliseconds(ms));
}

bool open_url(const std::string& url) {
    if (url.empty()) return false;

    // Headless (CI, SSH, service): do not try to launch anything.
    const char* display = std::getenv("DISPLAY");
    const char* wayland = std::getenv("WAYLAND_DISPLAY");
    if ((!display || !*display) && (!wayland || !*wayland)) return true;

    std::string browser;
    if (const char* b = std::getenv("BROWSER"); b && *b) {
        browser = b;
        size_t colon = browser.find(':');
        if (colon != std::string::npos) browser.resize(colon);
    }

    pid_t pid = ::fork();
    if (pid < 0) return false;
    if (pid == 0) {
        // Double fork so the browser is reparented and no zombie lingers.
        pid_t grand = ::fork();
        if (grand < 0) ::_exit(1);
        if (grand > 0) ::_exit(0);
        ::setsid();
        if (!browser.empty()) {
            ::execlp(browser.c_str(), browser.c_str(), url.c_str(), (char*)nullptr);
        } else {
            ::execlp("xdg-open", "xdg-open", url.c_str(), (char*)nullptr);
        }
        ::_exit(1);
    }
    int status = 0;
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

// http_get() lives in platform_http.cpp (libcurl); keeping it out of this TU
// keeps the HTTP link dependency separate from the core platform backend.

namespace {
int run_capture(const std::vector<std::string>& args, std::string& out) {
    int fds[2];
    if (::pipe(fds) != 0) return -1;
    pid_t pid = ::fork();
    if (pid < 0) {
        ::close(fds[0]);
        ::close(fds[1]);
        return -1;
    }
    if (pid == 0) {
        ::close(fds[0]);
        ::dup2(fds[1], STDOUT_FILENO);
        int devnull = ::open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            ::dup2(devnull, STDERR_FILENO);
            ::close(devnull);
        }
        ::close(fds[1]);
        std::vector<char*> av;
        av.reserve(args.size() + 1);
        for (const auto& s : args) av.push_back(const_cast<char*>(s.c_str()));
        av.push_back(nullptr);
        ::execvp(av[0], av.data());
        ::_exit(127); // exec failed (tool missing)
    }
    ::close(fds[1]);
    char buf[4096];
    ssize_t n = 0;
    while ((n = ::read(fds[0], buf, sizeof(buf))) > 0) out.append(buf, (size_t)n);
    ::close(fds[0]);
    int st = 0;
    while (::waitpid(pid, &st, 0) < 0 && errno == EINTR) {
    }
    if (!WIFEXITED(st)) return -1;
    return WEXITSTATUS(st);
}

void trim_newlines(std::string& s) {
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.erase(s.begin());
}
} // namespace

bool pick_file(const std::string& title, const std::string& filter,
               std::string& out, std::string& err) {
    out.clear();
    err.clear();
    const char* display = std::getenv("DISPLAY");
    const char* wayland = std::getenv("WAYLAND_DISPLAY");
    if ((!display || !*display) && (!wayland || !*wayland)) {
        err = "no display available for a native file dialog";
        return false;
    }
    const std::string glob = filter.empty() ? "*.gguf" : filter;
    const std::string desc = "GGUF | " + glob;

    std::string captured;
    int rc = run_capture({"zenity", "--file-selection", "--title", title,
                          "--file-filter", desc},
                         captured);
    if (rc == 127) {
        captured.clear();
        rc = run_capture({"kdialog", "--title", title, "--getopenfilename", ".", glob},
                         captured);
    }
    if (rc == 127) {
        err = "no native file dialog available (install zenity or kdialog)";
        return false;
    }
    if (rc != 0) {
        err = "file selection cancelled or the dialog failed";
        return false;
    }
    trim_newlines(captured);
    if (captured.empty()) {
        err = "file selection cancelled";
        return false;
    }
    out = captured;
    return true;
}

void maybe_offer_desktop_shortcut() {
    // Desktop shortcuts are Windows-only (UI-002).
}

namespace {
int g_lock_fd = -1;
}

bool acquire_single_instance_lock(std::string& err) {
    err.clear();
    if (g_lock_fd >= 0) return true;
    std::error_code ec;
    std::filesystem::path dir(config_dir());
    std::filesystem::create_directories(dir, ec);
    std::string path = (dir / "server.lock").string();
    int fd = ::open(path.c_str(), O_RDWR | O_CREAT, 0644);
    if (fd < 0) {
        err = "cannot open server lock " + path + ": " + std::strerror(errno);
        return false;
    }
    if (::flock(fd, LOCK_EX | LOCK_NB) != 0) {
        err = "another Aultrai Engine server is already running";
        ::close(fd);
        return false;
    }
    g_lock_fd = fd;
    return true;
}

void release_single_instance_lock() {
    if (g_lock_fd < 0) return;
    ::flock(g_lock_fd, LOCK_UN);
    ::close(g_lock_fd);
    g_lock_fd = -1;
}

bool decode_image_rgb(const uint8_t*, size_t, std::vector<uint8_t>& rgb, int& w, int& h,
                      std::string& err) {
    rgb.clear();
    w = h = 0;
    err = "image decoding is not implemented on this platform";
    return false;
}

bool read_sysinfo(SysInfo& out) {
    out = SysInfo{};
    out.valid = false;
    return false;
}

} // namespace aul::plat
#endif // !defined(_WIN32)
