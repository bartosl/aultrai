#include "gguf.h"
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>

namespace aul {
namespace fs = std::filesystem;

size_t gguf_type_block_elems(uint32_t type) {
    switch (type) {
        case 0: case 1: return 1;
        case 2: case 3: case 6: case 7: case 8: case 9: return 32;
        case 10: case 11: case 12: case 13: case 14: case 15: return 256;
        case 20: return 32;
        case 42: return 64;
        case 16: case 17: case 18: case 19: case 21: case 22: case 23: case 29: return 256;
        case 24: case 25: case 26: case 27: case 28: case 30: return 1;
        default: return 0;
    }
}

size_t gguf_type_block_bytes(uint32_t type) {
    switch (type) {
        case 0: return 4;   case 1: return 2;   case 2: return 18;  case 3: return 20;
        case 6: return 22;  case 7: return 24;  case 8: return 34;  case 9: return 36;
        case 10: return 84; case 11: return 110; case 12: return 144; case 13: return 176;
        case 14: return 210; case 15: return 292; case 16: return 66; case 17: return 74;
        case 18: return 98; case 19: return 50; case 20: return 18; case 42: return 18;
        case 21: return 110; case 22: return 82; case 23: return 136; case 29: return 56;
        case 30: return 2;
        default: return 0;
    }
}

const char* gguf_type_name(uint32_t type) {
    switch (type) {
        case 0: return "F32";     case 1: return "F16";     case 2: return "Q4_0";
        case 3: return "Q4_1";    case 6: return "Q5_0";    case 7: return "Q5_1";
        case 8: return "Q8_0";    case 9: return "Q8_1";    case 10: return "Q2_K";
        case 11: return "Q3_K";   case 12: return "Q4_K";   case 13: return "Q5_K";
        case 14: return "Q6_K";   case 15: return "Q8_K";   case 16: return "IQ2_XXS";
        case 17: return "IQ2_XS"; case 18: return "IQ3_XXS"; case 19: return "IQ1_S";
        case 20: return "IQ4_NL"; case 21: return "IQ3_S";  case 22: return "IQ2_S";
        case 23: return "IQ4_XS"; case 29: return "IQ1_M";  case 30: return "BF16";
        case 39: return "MXFP4";  case 40: return "NVFP4";  case 41: return "Q1_0";
        case 42: return "Q2_0";   case 43: return "F8_E4M3";
        default: return "UNKNOWN";
    }
}

const GGUFValue* GGUF::find_kv(const std::string& key) const {
    auto it = kv.find(key);
    return it == kv.end() ? nullptr : &it->second;
}

const GGUFTensor* GGUF::find(const std::string& name) const {
    auto it = index_.find(name);
    return it == index_.end() ? nullptr : &tensors[it->second];
}

const GGUFTensor* GGUF::add_row_alias(const std::string& src, const std::string& alias,
                                      uint64_t row_start, uint64_t rows) {
    if (find(alias)) return find(alias);
    const GGUFTensor* s = find(src);
    if (!s || s->ne.size() < 2) return nullptr;
    const size_t be = gguf_type_block_elems(s->type);
    const size_t bb = gguf_type_block_bytes(s->type);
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

const uint8_t* GGUF::tensor_data(const GGUFTensor& t) const {
    if (t.shard < shards.size() && shards[t.shard].mapped.data)
        return shards[t.shard].mapped.data + t.offset;
    fail("GGUF::tensor_data(%s): shard %u ('%s') is in disk-streaming mode; use GGUF::read_tensor()",
         t.name.c_str(), t.shard, t.shard < shards.size() ? shards[t.shard].path.c_str() : "?");
}

bool GGUF::try_read_tensor(const GGUFTensor& t, uint64_t byte_off, void* dst, size_t nbytes,
                           std::string& err) const {
    err.clear();
    if (nbytes == 0) return true;
    if (t.shard >= shards.size()) {
        err = "tensor shard index out of range";
        return false;
    }
    if (byte_off > t.nbytes || nbytes > t.nbytes - byte_off) {
        err = "tensor read range out of bounds";
        return false;
    }
    const GGUFShard& sh = shards[t.shard];
    if (sh.mapped.data) {
        memcpy(dst, sh.mapped.data + t.offset + byte_off, nbytes);
        return true;
    }
    return plat::pread_file(sh.rfile, t.offset + byte_off, dst, nbytes, err);
}

void GGUF::read_tensor(const GGUFTensor& t, uint64_t byte_off, void* dst, size_t nbytes) const {
    std::string err;
    if (!try_read_tensor(t, byte_off, dst, nbytes, err))
        fail("GGUF::read_tensor(%s + %llu, %zu B): %s",
             t.name.c_str(), (unsigned long long)byte_off, nbytes, err.c_str());
}

GGUF::~GGUF() { close(); }

void GGUF::release_data() {
    for (auto& sh : shards) {
        if (sh.mapped.base || sh.mapped.native != -1) plat::unmap_file(sh.mapped);
        if (!streaming) plat::close_read_file(sh.rfile);
    }
    data_ = nullptr;
}

void GGUF::close() {
    for (auto& sh : shards) {
        if (sh.mapped.base || sh.mapped.native != -1) plat::unmap_file(sh.mapped);
        plat::close_read_file(sh.rfile);
    }
    shards.clear();
    data_ = nullptr;
}

namespace {

struct StreamReader {
    const plat::ReadFile& rf;
    const std::string& path;
    bool quiet = false;
    uint64_t off = 0;
    uint64_t buf_base = 0;
    std::vector<uint8_t> buf;
    static constexpr size_t kChunk = 1u << 20;

    [[noreturn]] void die(const std::string& msg) {
        if (quiet) throw std::runtime_error(msg);
        fail("%s", msg.c_str());
    }
    void read_bytes(void* dst, size_t n) {
        if (off > rf.size || n > rf.size - off)
            die("GGUF: truncated header in " + path);
        uint8_t* out = static_cast<uint8_t*>(dst);
        while (n > 0) {
            if (buf.empty() || off < buf_base || off >= buf_base + buf.size()) {
                buf_base = off;
                size_t want = (size_t)std::min<uint64_t>(kChunk, rf.size - buf_base);
                buf.resize(want);
                std::string err;
                if (!plat::pread_file(rf, buf_base, buf.data(), want, err))
                    die("GGUF: pread failed on " + path + ": " + err);
            }
            size_t in_b = (size_t)(off - buf_base);
            size_t take = std::min(n, buf.size() - in_b);
            memcpy(out, buf.data() + in_b, take);
            out += take;
            off += take;
            n -= take;
        }
    }
    template <typename T>
    T rd() { T v; read_bytes(&v, sizeof(T)); return v; }
    std::string rd_str() {
        uint64_t n = rd<uint64_t>();
        if (n > (1ull << 28) || off > rf.size || n > rf.size - off)
            die("GGUF: invalid string length in " + path);
        std::string s((size_t)n, '\0');
        if (n) read_bytes(s.data(), (size_t)n);
        return s;
    }
};

// Matches "...-00001-of-00006.gguf" -> prefix, part (1), count (6).
bool parse_split_suffix(const std::string& p, std::string& prefix, int& part, int& count) {
    if (p.size() < 20) return false;
    const size_t n = p.size();
    std::string tail = p.substr(n - 5);
    for (char& c : tail) c = (char)std::tolower((unsigned char)c);
    if (tail != ".gguf") return false;
    // "-DDDDD-of-DDDDD.gguf" is 20 chars
    const std::string seg = p.substr(n - 20, 15); // "-00001-of-00006"
    if (seg[0] != '-' || seg.substr(6, 4) != "-of-") return false;
    for (int i : {1, 2, 3, 4, 5, 10, 11, 12, 13, 14})
        if (!std::isdigit((unsigned char)seg[(size_t)i])) return false;
    part = std::atoi(seg.substr(1, 5).c_str());
    count = std::atoi(seg.substr(10, 5).c_str());
    prefix = p.substr(0, n - 20);
    return part >= 1 && count >= 2 && part <= count;
}

std::string find_engram_sibling(const std::string& shard1_path) {
    std::error_code ec;
    fs::path p1 = fs::path(shard1_path);
    fs::path d0 = p1.parent_path();
    if (d0.empty()) d0 = ".";
    std::vector<fs::path> dirs = {d0};
    if (d0.has_parent_path() && d0.parent_path() != d0) dirs.push_back(d0.parent_path());
    for (const auto& d : dirs) {
        if (!fs::is_directory(d, ec)) continue;
        std::vector<fs::path> cands;
        for (const auto& de : fs::directory_iterator(d, ec)) {
            if (!de.is_regular_file(ec)) continue;
            std::string fn = de.path().filename().string();
            std::string low = fn;
            for (char& c : low) c = (char)std::tolower((unsigned char)c);
            if (low.size() > 5 && low.substr(low.size() - 5) == ".gguf" &&
                low.find("engram") != std::string::npos) {
                cands.push_back(de.path());
            }
        }
        std::sort(cands.begin(), cands.end());
        if (!cands.empty()) return cands[0].string();
    }
    return {};
}

void parse_one_shard(const std::string& spath, uint32_t shard_idx, bool merge_kv, bool quiet,
                     uint32_t& out_ver, uint64_t& out_align,
                     std::unordered_map<std::string, GGUFValue>& kv,
                     std::vector<GGUFTensor>& tensors,
                     std::unordered_map<std::string, size_t>& index,
                     GGUFShard& sh) {
    sh.path = spath;
    std::string err;
    if (!plat::open_read_file(spath, sh.rfile, err)) {
        if (quiet) throw std::runtime_error("cannot open " + spath + ": " + err);
        fail("Cannot open GGUF file: %s (%s)", spath.c_str(), err.c_str());
    }
    sh.file_size = sh.rfile.size;
    if (sh.file_size == 0) {
        if (quiet) throw std::runtime_error("empty GGUF file: " + spath);
        fail("GGUF: empty file: %s", spath.c_str());
    }
    StreamReader r{sh.rfile, spath, quiet};
    uint32_t magic = r.rd<uint32_t>();
    if (magic != 0x46554747u) r.die("Not a GGUF file: " + spath);
    uint32_t ver = r.rd<uint32_t>();
    if (ver < 2 || ver > 3) r.die("Unsupported GGUF version in " + spath);
    if (shard_idx == 0) out_ver = ver;
    uint64_t n_tensors = r.rd<uint64_t>();
    uint64_t n_kv = r.rd<uint64_t>();

    uint64_t local_align = 32;
    for (uint64_t i = 0; i < n_kv; i++) {
        std::string key = r.rd_str();
        uint32_t type = r.rd<uint32_t>();
        GGUFValue v;
        std::function<void(GGUFValue&, uint32_t)> read_val = [&](GGUFValue& out, uint32_t t) {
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
                    if (n > (1ull << 30)) r.die("GGUF: absurd array length in " + key);
                    out.arr.resize((size_t)n);
                    for (uint64_t k = 0; k < n; k++) read_val(out.arr[(size_t)k], et);
                    break;
                }
                default: r.die("GGUF: unknown KV value type in " + key);
            }
        };
        read_val(v, type);
        if (key == "general.alignment") local_align = (uint64_t)v.as_i();
        if (merge_kv && (shard_idx == 0 || !kv.count(key))) kv[key] = std::move(v);
    }
    if (shard_idx == 0) out_align = local_align;
    if (local_align == 0) local_align = 32;

    const size_t first_t = tensors.size();
    tensors.reserve(first_t + (size_t)n_tensors);
    for (uint64_t i = 0; i < n_tensors; i++) {
        GGUFTensor t;
        t.name = r.rd_str();
        uint32_t nd = r.rd<uint32_t>();
        if (nd == 0 || nd > 8) r.die("GGUF: bad tensor rank for " + t.name);
        t.ne.resize(nd);
        for (uint32_t d = 0; d < nd; d++) t.ne[d] = r.rd<uint64_t>();
        t.type = r.rd<uint32_t>();
        t.shard = shard_idx;
        t.offset = r.rd<uint64_t>();
        uint64_t elems = 1;
        for (auto v : t.ne) elems *= v;
        t.n_elements = elems;
        size_t be = gguf_type_block_elems(t.type);
        size_t bb = gguf_type_block_bytes(t.type);
        if (be == 0) {
            char msg[512];
            snprintf(msg, sizeof msg, "GGUF: unsupported tensor type %u (%s) in %s",
                     t.type, gguf_type_name(t.type), t.name.c_str());
            r.die(msg);
        }
        t.nbytes = (elems / be) * bb;
        index[t.name] = tensors.size();
        tensors.push_back(std::move(t));
    }

    sh.data_offset = (r.off + local_align - 1) / local_align * local_align;
    if (sh.data_offset > sh.file_size) r.die("GGUF: data offset beyond EOF in " + spath);
    for (size_t ti = first_t; ti < tensors.size(); ti++)
        tensors[ti].offset += sh.data_offset;
}

} // namespace

void GGUF::open(const std::string& path_in, bool quiet, bool allow_split, bool header_only) {
    this->path = path_in;
    close();
    kv.clear();
    tensors.clear();
    index_.clear();
    version = 0;
    alignment = 32;
    file_size = 0;
    data_offset = 0;
    streaming = false;
    missing_ple_shard = false;

    GGUFShard sh0;
    parse_one_shard(path_in, 0, true, quiet, version, alignment, kv, tensors, index_, sh0);
    data_offset = sh0.data_offset;
    file_size = sh0.file_size;
    shards.push_back(std::move(sh0));

    const int64_t split_count = get<int64_t>("split.count", 1);
    const int64_t split_no = get<int64_t>("split.no", 0);
    std::string prefix;
    int name_part = 0, name_count = 0;
    const bool has_split_name = parse_split_suffix(path_in, prefix, name_part, name_count);

    if (split_count > 1) {
        const bool is_primary = (split_no == 0) && (!has_split_name || name_part == 1);
        if (!is_primary) {
            if (!allow_split)
                fail("GGUF: '%s' is split shard %lld/%lld - pass the 00001 shard instead",
                     path_in.c_str(), (long long)(split_no + 1), (long long)split_count);
        } else if (has_split_name && name_count == (int)split_count) {
            std::error_code ec;
            for (int p = 2; p <= (int)split_count; p++) {
                char suf[32];
                snprintf(suf, sizeof(suf), "-%05d-of-%05d.gguf", p, (int)split_count);
                std::string cand = prefix + suf;
                if (!fs::exists(cand, ec)) {
                    if (p == (int)split_count) {
                        std::string eng = allow_split ? std::string() : find_engram_sibling(path_in);
                        if (!eng.empty() && fs::exists(eng, ec)) {
                            cand = eng;
                            if (!quiet)
                                logi("[gguf] auto-attached Engram shard %d/%d: %s",
                                     p, (int)split_count, cand.c_str());
                        } else {
                            missing_ple_shard = true;
                            if (!allow_split && !header_only && !quiet)
                                fail("GGUF: split shard %d/%d missing (%s) - place the Engram GGUF "
                                     "next to the shards or pass it with --ple",
                                     p, (int)split_count, cand.c_str());
                            continue;
                        }
                    } else {
                        std::string msg = "missing split shard " + std::to_string(p) + "/" +
                                          std::to_string((int)split_count) + " (" + cand + ")";
                        if (quiet) throw std::runtime_error(msg);
                        fail("GGUF: %s", msg.c_str());
                    }
                }
                GGUFShard sh;
                parse_one_shard(cand, (uint32_t)shards.size(), false, quiet, version, alignment,
                                kv, tensors, index_, sh);
                file_size += sh.file_size;
                shards.push_back(std::move(sh));
            }
            if (!quiet && shards.size() > 1)
                logi("[gguf] assembled %zu/%lld split shards (%.2f GiB, %zu tensors)",
                     shards.size(), (long long)split_count,
                     (double)file_size / (1024.0 * 1024.0 * 1024.0), tensors.size());
        } else if (!allow_split) {
            fail("GGUF: split model (%lld parts) cannot resolve sibling filenames from '%s'",
                 (long long)split_count, path_in.c_str());
        }
    }

    const bool force_no_mmap = getenv("AULTRAI_GGUF_NO_MMAP") != nullptr;
    const uint64_t kMaxAutoMmap = 24ull << 30; // 24 GiB: single-file models keep mmap
    if (header_only || force_no_mmap || shards.size() > 1 || file_size > kMaxAutoMmap) {
        streaming = true;
        data_ = nullptr;
    } else {
        std::string err;
        if (!plat::map_file(shards[0].path, 0, 0, 0, false, false, shards[0].mapped, err)) {
            if (quiet) throw std::runtime_error("cannot map model file: " + err);
            fail("Cannot map model file: %s (%s)", shards[0].path.c_str(), err.c_str());
        }
        data_ = shards[0].mapped.data;
    }
}

} // namespace aul
