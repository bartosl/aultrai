// POSIX (Linux) platform backend — design linux-port.md §2.2.
//
// Only POSIX headers here; no <windows.h>. Linux/x86-64 is the target, but the
// code sticks to POSIX.1-2008 + /proc where noted.
#include "platform.h"

#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <chrono>
#include <unordered_map>

#include <fcntl.h>
#include <signal.h>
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

// POSIX munmap needs the original mapped length, but MappedFile deliberately
// only carries `size` (the usable bytes from the aligned pointer). Keep the
// over-mapped length in a side table keyed by the mmap base address.
struct MapRegistry {
    std::mutex mu;
    std::unordered_map<void*, uint64_t> len;

    void add(void* base, uint64_t n) {
        std::lock_guard<std::mutex> lk(mu);
        len[base] = n;
    }
    uint64_t peek(void* base) {
        std::lock_guard<std::mutex> lk(mu);
        auto it = len.find(base);
        return it == len.end() ? 0 : it->second;
    }
    uint64_t take(void* base) {
        std::lock_guard<std::mutex> lk(mu);
        auto it = len.find(base);
        if (it == len.end()) return 0;
        uint64_t n = it->second;
        len.erase(it);
        return n;
    }
};

MapRegistry& registry() {
    static MapRegistry r;
    return r;
}

// Fallback for environments where mmap fails (ENOMEM, odd filesystem, ...).
// Read-only only: copy the requested range into an aligned heap buffer and
// close the fd. native=-1 marks the buffer so unmap_file()/flush_file() know.
bool heap_read(int fd, const std::string& path, uint64_t offset, uint64_t size,
               uint64_t align, MappedFile& out, std::string& err) {
    uint64_t a = align <= 1 ? 1 : align;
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
    const uint64_t pad = a > 1 ? a : 0;
    if (delta > UINT64_MAX - size || delta + size > UINT64_MAX - pad) {
        err = "map_file: mapping length overflow";
        ::close(fd);
        return false;
    }
    const uint64_t map_len = delta + size + pad;

    int prot = writable ? (PROT_READ | PROT_WRITE) : PROT_READ;
    void* base = ::mmap(nullptr, (size_t)map_len, prot, MAP_SHARED, fd, (off_t)map_off);
    if (base == MAP_FAILED) {
        if (writable) {
            set_err(err, "mmap", path, errno);
            ::close(fd);
            return false;
        }
        return heap_read(fd, path, offset, size, a, out, err);
    }

    uint8_t* data = (uint8_t*)align_up_ptr((uintptr_t)base + (uintptr_t)delta, (uintptr_t)a);
    uint64_t data_off = (uint64_t)((uintptr_t)data - (uintptr_t)base);
    if (data_off > map_len || size > map_len - data_off) {
        err = "map_file: internal alignment overflow";
        ::munmap(base, (size_t)map_len);
        ::close(fd);
        return false;
    }

    // mmap is allowed to extend past EOF, but touching those pages faults. If
    // the aligned view needs bytes past the file, either grow the file (when
    // the caller owns creation) or fall back to a heap copy (read-only).
    if (map_off + data_off + size > fsize) {
        if (writable) {
            if (!create) {
                err = "map_file: file too small for aligned writable mapping: '" + path + "'";
                ::munmap(base, (size_t)map_len);
                ::close(fd);
                return false;
            }
            if (::ftruncate(fd, (off_t)(map_off + data_off + size)) != 0) {
                set_err(err, "ftruncate", path, errno);
                ::munmap(base, (size_t)map_len);
                ::close(fd);
                return false;
            }
        } else {
            ::munmap(base, (size_t)map_len);
            return heap_read(fd, path, offset, size, a, out, err);
        }
    }

    registry().add(base, map_len);
    out.base = base;
    out.data = data;
    out.size = size;
    out.native = (intptr_t)fd;
    out.writable = writable;
    return true;
}

void unmap_file(MappedFile& m) {
    if (m.native == -1) {
        // Heap fallback (read-only).
        if (m.base) std::free(m.base);
    } else if (m.base) {
        uint64_t len = registry().take(m.base);
        if (len == 0) len = m.size;
        ::munmap(m.base, (size_t)len);
    }
    if (m.native != -1) ::close((int)m.native);
    m = MappedFile{};
}

bool flush_file(MappedFile& m, std::string& err) {
    err.clear();
    if (!m.base) return true;
    if (m.native == -1) return true; // heap-backed read-only copy
    uint64_t len = registry().peek(m.base);
    if (len == 0) len = m.size;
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

std::string http_get(const std::string& url, size_t /*max_bytes*/) {
    // Intentional stub until LIN-005 replaces this with libcurl.
    static std::once_flag once;
    std::call_once(once, [] {
        std::fprintf(stderr,
                     "aul::plat::http_get: POSIX backend is not implemented yet "
                     "(LIN-005 will add libcurl)\n");
    });
    (void)url;
    return {};
}

} // namespace aul::plat
