// GGUF v3 reader with memory mapping (no copies of tensor data).
#pragma once
#include "common.h"
#include <unordered_map>
#include <string>
#include <vector>
#include <type_traits>

namespace aul {

enum GGUFType : uint32_t {
    GGUF_U8 = 0, GGUF_I8 = 1, GGUF_U16 = 2, GGUF_I16 = 3, GGUF_U32 = 4, GGUF_I32 = 5,
    GGUF_F32 = 6, GGUF_BOOL = 7, GGUF_STRING = 8, GGUF_ARRAY = 9, GGUF_U64 = 10,
    GGUF_I64 = 11, GGUF_F64 = 12
};

struct GGUFValue {
    uint32_t type = GGUF_U32;
    int64_t i = 0;
    double f = 0.0;
    std::string s;
    std::vector<GGUFValue> arr;

    int64_t as_i() const { return (type == GGUF_F32 || type == GGUF_F64) ? (int64_t)f : i; }
    double as_f() const { return (type == GGUF_F32 || type == GGUF_F64) ? f : (double)i; }
    const std::string& as_s() const { return s; }
    const std::vector<GGUFValue>& as_a() const { return arr; }
};

struct GGUFTensor {
    std::string name;
    std::vector<uint64_t> ne;   // dims, ne[0] = fastest
    uint32_t type = 0;
    uint64_t offset = 0;        // relative to data section
    uint64_t nbytes = 0;
    uint64_t n_elements = 0;
};

// ggml tensor type helpers
size_t ggml_type_block_elems(uint32_t type);
size_t ggml_type_block_bytes(uint32_t type);
const char* ggml_type_name(uint32_t type);

class GGUF {
public:
    ~GGUF();
    void open(const std::string& path, bool quiet = false, bool allow_split = false);

    template <typename T>
    T get(const std::string& key, T def) const {
        auto it = kv.find(key);
        if (it == kv.end()) return def;
        const GGUFValue& v = it->second;
        if constexpr (std::is_same_v<T, std::string>) return v.s;
        else if constexpr (std::is_floating_point_v<T>) return (T)v.as_f();
        else return (T)v.as_i();
    }

    bool has(const std::string& key) const { return kv.find(key) != kv.end(); }
    const GGUFValue* find_kv(const std::string& key) const;

    const GGUFTensor* find(const std::string& name) const;
    // Register a row-range view of an existing tensor under another name. Used
    // for checkpoints that fuse tensors the engine keeps separate (qwen4exp).
    const GGUFTensor* add_row_alias(const std::string& src, const std::string& alias,
                                    uint64_t row_start, uint64_t rows);
    const uint8_t* tensor_data(const GGUFTensor& t) const { return data_ + t.offset; }
    // Unmap the file data (metadata stays usable). Call after repack_weights():
    // a 27B GGUF otherwise keeps ~17.5 GB of the address space/page cache alive.
    void release_data();

    std::string path;
    uint32_t version = 0;
    uint64_t alignment = 32;
    std::unordered_map<std::string, GGUFValue> kv;
    std::vector<GGUFTensor> tensors;
    uint64_t file_size = 0;
    uint64_t data_offset = 0;

private:
    const uint8_t* data_ = nullptr;
    void* map_ = nullptr;
    void* file_ = nullptr;
    void* file_contents_ = nullptr; // if not mapped
    std::unordered_map<std::string, size_t> index_;
    void close();
};

} // namespace aul
