// --mmproj-info: open a projector GGUF without a tokenizer and dump its
// metadata and tensor table. Used to verify an mmproj sidecar against the
// format analysis before it is wired into the loader.
#include "mmproj_info.h"
#include "common.h"
#include "gguf.h"
#include <algorithm>
#include <cstdio>

namespace aul {

namespace {
std::string value_text(const GGUFValue& v) {
    switch (v.type) {
        case GGUF_STRING: return "\"" + v.s + "\"";
        case GGUF_BOOL: return v.i ? "true" : "false";
        case GGUF_F32:
        case GGUF_F64: {
            char b[64];
            snprintf(b, sizeof b, "%.7g", v.f);
            return b;
        }
        case GGUF_ARRAY: return "[" + std::to_string(v.arr.size()) + "]";
        default: return std::to_string(v.i);
    }
}
} // namespace

int mmproj_info(const std::string& path) {
    GGUF g;
    g.open(path, false, true);
    const std::string arch = g.get<std::string>("general.architecture", "?");
    const std::string type = g.get<std::string>("general.type", "?");
    printf("file        : %s\n", path.c_str());
    printf("version     : %u\n", g.version);
    printf("arch        : %s\n", arch.c_str());
    printf("type        : %s\n", type.c_str());
    printf("kvs         : %zu\n", g.kv.size());
    printf("tensors     : %zu\n", g.tensors.size());
    // Stable order for diffing against the analysis dump.
    std::vector<const GGUFValue*> kvs;
    std::vector<std::string> keys;
    keys.reserve(g.kv.size());
    for (const auto& kv : g.kv) keys.push_back(kv.first);
    std::sort(keys.begin(), keys.end());
    for (const auto& k : keys) {
        const GGUFValue& v = g.kv.at(k);
        if (v.type == GGUF_ARRAY) {
            printf("KV %-52s %-4s [%zu]", k.c_str(), "arr", v.arr.size());
            if (!v.arr.empty())
                printf(" first=%s last=%s", value_text(v.arr.front()).c_str(),
                       value_text(v.arr.back()).c_str());
            printf("\n");
        } else {
            printf("KV %-52s %-4s %s\n", k.c_str(), "val", value_text(v).c_str());
        }
    }
    for (const auto& t : g.tensors) {
        printf("T %-46s %-6s [", t.name.c_str(), gguf_type_name(t.type));
        for (size_t k = 0; k < t.ne.size(); k++)
            printf("%s%llu", k ? "," : "", (unsigned long long)t.ne[k]);
        printf("] off=%llu\n", (unsigned long long)(t.offset - g.data_offset));
    }
    return 0;
}

} // namespace aul
