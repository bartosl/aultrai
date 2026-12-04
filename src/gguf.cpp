#include "gguf.h"
#include <windows.h>
#include <functional>

namespace aul {

size_t ggml_type_block_elems(uint32_t type) {
    switch (type) {
        case 0: return 1;    // F32
        case 1: return 1;    // F16
        case 2: case 3:      // Q4_0, Q4_1
        case 6: case 7:      // Q5_0, Q5_1
        case 8: case 9:      // Q8_0, Q8_1
            return 32;
        case 10: case 11: case 12: case 13: case 14: case 15:
            return 256;      // Q2_K .. Q8_K
        case 20: return 32;  // IQ4_NL
        case 42: return 64;  // Q2_0
        case 16: case 17: case 18: case 19: case 21: case 22: case 23: case 29:
            return 256;      // IQ1/IQ2/IQ3/IQ4_XS families
        case 24: case 25: case 26: case 27: case 28:
            return 1;        // I8/I16/I32/I64/F64 are elementwise
        case 30: return 1;   // BF16
        default: return 0;
    }
}

size_t ggml_type_block_bytes(uint32_t type) {
    switch (type) {
        case 0: return 4;    // F32
        case 1: return 2;    // F16
        case 2: return 18;   // Q4_0
        case 3: return 20;   // Q4_1
        case 6: return 22;   // Q5_0
        case 7: return 24;   // Q5_1
        case 8: return 34;   // Q8_0
        case 9: return 36;   // Q8_1
        case 10: return 84;  // Q2_K
        case 11: return 110; // Q3_K
        case 12: return 144; // Q4_K
        case 13: return 176; // Q5_K
        case 14: return 210; // Q6_K
        case 15: return 292; // Q8_K
        case 16: return 66;  // IQ2_XXS
        case 17: return 74;  // IQ2_XS
        case 18: return 98;  // IQ3_XXS
        case 19: return 50;  // IQ1_S
        case 20: return 18;  // IQ4_NL
        case 42: return 18;  // Q2_0
        case 21: return 110; // IQ3_S
        case 22: return 82;  // IQ2_S
        case 23: return 136; // IQ4_XS
        case 29: return 56;  // IQ1_M
        case 30: return 2;   // BF16
        default: return 0;
    }
}

const char* ggml_type_name(uint32_t type) {
    switch (type) {
        case 0: return "F32";
        case 1: return "F16";
        case 2: return "Q4_0";
        case 3: return "Q4_1";
        case 6: return "Q5_0";
        case 7: return "Q5_1";
        case 8: return "Q8_0";
        case 9: return "Q8_1";
        case 10: return "Q2_K";
        case 11: return "Q3_K";
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 14: return "Q6_K";
        case 15: return "Q8_K";
        case 16: return "IQ2_XXS";
        case 17: return "IQ2_XS";
        case 18: return "IQ3_XXS";
        case 19: return "IQ1_S";
        case 20: return "IQ4_NL";
        case 21: return "IQ3_S";
        case 22: return "IQ2_S";
        case 23: return "IQ4_XS";
        case 29: return "IQ1_M";
        case 30: return "BF16";
        case 39: return "MXFP4";
        case 40: return "NVFP4";
        case 41: return "Q1_0";
        case 42: return "Q2_0";
        case 43: return "F8_E4M3";
        default: return "UNKNOWN";
    }
}

const GGUFValue* GGUF::find_kv(const std::string& key) const {
    auto it = kv.find(key);
    return it == kv.end() ? nullptr : &it->second;
}

const GGUFTensor* GGUF::find(const std::string& name) const {
    auto it = index_.find(name);
    if (it == index_.end()) return nullptr;
    return &tensors[it->second];
}

const GGUFTensor* GGUF::add_row_alias(const std::string& src, const std::string& alias,
                                      uint64_t row_start, uint64_t rows) {
    if (find(alias)) return find(alias);
    const GGUFTensor* s = find(src);
    if (!s || s->ne.size() < 2) return nullptr;
    const size_t be = ggml_type_block_elems(s->type);
    const size_t bb = ggml_type_block_bytes(s->type);
    if (!be || !bb || (s->ne[0] % be) || row_start + rows > s->ne[1]) return nullptr;
    const uint64_t row_bytes = (s->ne[0] / be) * bb;
    GGUFTensor t = *s;
    t.name = alias;
    t.offset = s->offset + row_start * row_bytes;
    t.ne[1] = rows;
    t.n_elements = s->ne[0] * rows;
    t.nbytes = rows * row_bytes;
    tensors.push_back(std::move(t));
    index_[alias] = tensors.size() - 1;
    return &tensors.back();
}

GGUF::~GGUF() { close(); }

void GGUF::close() {
    if (map_) { UnmapViewOfFile(map_); map_ = nullptr; }
    if (file_contents_) { free(file_contents_); file_contents_ = nullptr; }
    if (file_ != nullptr && file_ != INVALID_HANDLE_VALUE) { CloseHandle(file_); file_ = nullptr; }
    data_ = nullptr;
}

void GGUF::release_data() {
    if (map_) { UnmapViewOfFile(map_); map_ = nullptr; }
    if (file_contents_) { free(file_contents_); file_contents_ = nullptr; }
    if (file_ != nullptr && file_ != INVALID_HANDLE_VALUE) { CloseHandle(file_); file_ = nullptr; }
    data_ = nullptr;
}

namespace {
struct Reader {
    const uint8_t* p;
    size_t size;
    size_t off = 0;

    void need(size_t n) {
        if (off + n > size) fail("GGUF: truncated file (need %zu at %zu, size %zu)", n, off, size);
    }
    template <typename T>
    T rd() {
        need(sizeof(T));
        T v;
        memcpy(&v, p + off, sizeof(T));
        off += sizeof(T);
        return v;
    }
    std::string rd_str() {
        uint64_t n = rd<uint64_t>();
        need(n);
        std::string s((const char*)(p + off), (size_t)n);
        off += (size_t)n;
        return s;
    }
};
} // namespace

void GGUF::open(const std::string& path_in, bool quiet) {
    this->path = path_in;
    // widen path (UTF-8 -> UTF-16)
    int wlen = MultiByteToWideChar(CP_UTF8, 0, path_in.c_str(), -1, nullptr, 0);
    std::wstring wpath((size_t)wlen, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, path_in.c_str(), -1, wpath.data(), wlen);

    HANDLE h = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        if (quiet) throw std::runtime_error("cannot open model file");
        fail("Cannot open model file: %s", path_in.c_str());
    }
    LARGE_INTEGER fsz;
    GetFileSizeEx(h, &fsz);
    file_size = (uint64_t)fsz.QuadPart;
    file_ = h;

    HANDLE m = CreateFileMappingW(h, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (m) {
        void* view = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
        CloseHandle(m);
        if (view) map_ = view;
    }
    if (!map_) {
        // fallback: read whole file
        file_contents_ = malloc((size_t)file_size);
        if (!file_contents_) fail("Out of memory reading model");
        DWORD got = 0;
        ReadFile(h, file_contents_, (DWORD)file_size, &got, nullptr);
        map_ = nullptr;
    }
    data_ = map_ ? (const uint8_t*)map_ : (const uint8_t*)file_contents_;

    Reader r{data_, (size_t)file_size};
    uint32_t magic = r.rd<uint32_t>();
    if (magic != 0x46554747) fail("Not a GGUF file (magic 0x%08X)", magic);
    version = r.rd<uint32_t>();
    if (version < 2 || version > 3) fail("Unsupported GGUF version %u", version);
    uint64_t n_tensors = r.rd<uint64_t>();
    uint64_t n_kv = r.rd<uint64_t>();

    for (uint64_t i = 0; i < n_kv; i++) {
        std::string key = r.rd_str();
        uint32_t type = r.rd<uint32_t>();
        GGUFValue v;
        std::function<void(GGUFValue&, uint32_t)> read_val;
        read_val = [&](GGUFValue& out, uint32_t t) {
            out.type = t;
            switch (t) {
                case GGUF_U8: out.i = r.rd<uint8_t>(); break;
                case GGUF_I8: out.i = r.rd<int8_t>(); break;
                case GGUF_U16: out.i = r.rd<uint16_t>(); break;
                case GGUF_I16: out.i = r.rd<int16_t>(); break;
                case GGUF_U32: out.i = r.rd<uint32_t>(); break;
                case GGUF_I32: out.i = r.rd<int32_t>(); break;
                case GGUF_U64: out.i = (int64_t)r.rd<uint64_t>(); break;
                case GGUF_I64: out.i = r.rd<int64_t>(); break;
                case GGUF_F32: out.f = r.rd<float>(); break;
                case GGUF_F64: out.f = r.rd<double>(); break;
                case GGUF_BOOL: out.i = r.rd<uint8_t>() != 0; break;
                case GGUF_STRING: out.s = r.rd_str(); break;
                case GGUF_ARRAY: {
                    uint32_t et = r.rd<uint32_t>();
                    uint64_t n = r.rd<uint64_t>();
                    if (n > (1ull << 32)) fail("GGUF: absurd array length %llu", (unsigned long long)n);
                    out.arr.resize((size_t)n);
                    for (uint64_t k = 0; k < n; k++) read_val(out.arr[(size_t)k], et);
                    break;
                }
                default: fail("GGUF: unknown value type %u for key %s", t, key.c_str());
            }
        };
        read_val(v, type);
        kv[key] = std::move(v);
    }

    alignment = (uint64_t)get<int64_t>("general.alignment", 32);
    // llama.cpp writes split models as -00001-of-0000N.gguf; this engine reads a
    // single file, so fail early with an actionable message instead of loading
    // the first shard and producing garbage.
    const int64_t split_count = get<int64_t>("split.count", 1);
    if (split_count > 1)
        fail("GGUF: split model (%lld parts) is not supported - merge the shards first",
             (long long)split_count);

    tensors.reserve((size_t)n_tensors);
    for (uint64_t i = 0; i < n_tensors; i++) {
        GGUFTensor t;
        t.name = r.rd_str();
        uint32_t nd = r.rd<uint32_t>();
        if (nd == 0 || nd > 8) fail("GGUF: bad rank %u for %s", nd, t.name.c_str());
        t.ne.resize(nd);
        for (uint32_t d = 0; d < nd; d++) t.ne[d] = r.rd<uint64_t>();
        t.type = r.rd<uint32_t>();
        t.offset = r.rd<uint64_t>();
        uint64_t elems = 1;
        for (auto v : t.ne) elems *= v;
        t.n_elements = elems;
        size_t be = ggml_type_block_elems(t.type);
        size_t bb = ggml_type_block_bytes(t.type);
        if (be == 0) {
            char msg[512];
            snprintf(msg, sizeof msg, "GGUF: unsupported tensor type %u (%s) in %s", t.type,
                     ggml_type_name(t.type), t.name.c_str());
            if (quiet) throw std::runtime_error(msg);
            fail("%s", msg);
        }
        t.nbytes = (elems / be) * bb;
        index_[t.name] = tensors.size();
        tensors.push_back(std::move(t));
    }

    // align data section
    uint64_t off = r.off;
    data_offset = (off + alignment - 1) / alignment * alignment;
    if (data_offset > file_size) fail("GGUF: data offset beyond file");
    // data_ points to the file start; tensor offsets are relative to data section
    // store base adjusted pointer by adding data_offset to every tensor offset
    for (auto& t : tensors) t.offset += data_offset;
}

} // namespace aul
