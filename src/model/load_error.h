// Structured, recoverable model-load failures (PORT-3).
//
// Allocation paths throw LoadFailure instead of calling fail(), so the server
// can report what happened (stage + needed/budget bytes) and stay alive for a
// retry. fail() remains for programming errors (bad shader, missing feature).
#pragma once
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>

namespace aul {

struct LoadError {
    std::string code;      // stable machine code, e.g. "out_of_device_memory"
    std::string message;   // human-readable reason
    uint64_t needed_bytes = 0;
    uint64_t budget_bytes = 0;
    std::string stage;     // where it failed, e.g. "alloc", "import", "init"

    bool empty() const { return code.empty() && message.empty(); }
};

class LoadFailure : public std::runtime_error {
public:
    explicit LoadFailure(LoadError e)
        : std::runtime_error(e.message), err_(std::move(e)) {}
    const LoadError& error() const noexcept { return err_; }

private:
    LoadError err_;
};

// Minimal JSON string escaping; keeps this header free of server/json.h so the
// unit test can exercise the wire shape without the HTTP stack.
inline std::string load_error_escape(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 2);
    for (unsigned char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (c < 0x20) {
                    char b[8];
                    snprintf(b, sizeof(b), "\\u%04x", c);
                    o += b;
                } else {
                    o += (char)c;
                }
        }
    }
    return o;
}

// The diagnosis fields shared by /api/load status and /api/info. Key order is
// stable: error, stage, needed_bytes, budget_bytes, then code.
inline std::string load_error_fields(const LoadError& e) {
    char nums[128];
    snprintf(nums, sizeof(nums), "\"needed_bytes\":%llu,\"budget_bytes\":%llu",
             (unsigned long long)e.needed_bytes, (unsigned long long)e.budget_bytes);
    return "\"error\":\"" + load_error_escape(e.message) + "\",\"stage\":\"" +
           load_error_escape(e.stage) + "\"," + nums + ",\"code\":\"" +
           load_error_escape(e.code) + "\"";
}

inline std::string load_error_json(const LoadError& e) {
    return "{" + load_error_fields(e) + "}";
}

} // namespace aul
