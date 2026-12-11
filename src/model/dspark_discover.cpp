// DSpark draft auto-discovery (model-load step).
//
// When the user does not pass --draft, look next to the target model for a
// compatible DSpark draft and attach it. This is a convenience only: the file
// must pass the same validation as an explicit --draft (DSpark metadata,
// planes, capture layers) and must match the target's shapes, otherwise it is
// ignored. AULTRAI_NO_AUTO_DRAFT disables the search.
#include "model/dspark.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <string>
#include <vector>

namespace aul {
namespace dspark {
namespace {

std::string lower(std::string s) {
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

bool ends_with(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool compatible(const DraftInfo& info, const DiscoverTarget& t) {
    if (info.arch != "dflash") return false;
    if (info.layers <= 0 || (int)info.target_layers.size() != info.layers) return false;
    if (info.hidden != t.hidden || info.heads != t.heads || info.kv_heads != t.kv_heads ||
        info.head_dim != t.head_dim || info.ffn != t.ffn || info.vocab != t.vocab)
        return false;
    for (int id : info.target_layers)
        if (id < 0 || id >= t.layers) return false;
    return true;
}

} // namespace

std::string discover(const std::string& model_path, const DiscoverTarget& target) {
    // The draft is only defined for this target family.
    if (target.arch != "minicpm5_moe") return {};
    const std::filesystem::path mp(model_path);
    const std::filesystem::path dir = mp.parent_path().empty() ? "." : mp.parent_path();
    const std::string stem = mp.stem().string();

    std::vector<std::string> candidates;
    candidates.push_back((dir / (stem + "-draft.gguf")).string());

    // The glob patterns are ordered: *dspark*draft*, then *dspark* (the
    // official MiniCPM5-15B-A2.5B-DSpark.gguf), then *.draft.gguf. The match is
    // case-insensitive, so *DSpark* is covered.
    std::vector<std::string> g_dspark, g_dspark_any, g_dot;
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator(dir, ec)) {
        if (ec) break;
        if (!e.is_regular_file(ec)) continue;
        const std::string name = e.path().filename().string();
        const std::string low = lower(name);
        if (!ends_with(low, ".gguf")) continue;
        if (low.find("dspark") != std::string::npos) {
            if (low.find("draft") != std::string::npos)
                g_dspark.push_back(e.path().string());
            else
                g_dspark_any.push_back(e.path().string());
        } else if (ends_with(low, ".draft.gguf")) {
            g_dot.push_back(e.path().string());
        }
    }
    std::sort(g_dspark.begin(), g_dspark.end());
    std::sort(g_dspark_any.begin(), g_dspark_any.end());
    std::sort(g_dot.begin(), g_dot.end());
    candidates.insert(candidates.end(), g_dspark.begin(), g_dspark.end());
    candidates.insert(candidates.end(), g_dspark_any.begin(), g_dspark_any.end());
    candidates.insert(candidates.end(), g_dot.begin(), g_dot.end());

    std::string seen;
    for (const auto& path : candidates) {
        if (path == seen) continue;
        seen = path;
        std::error_code fec;
        if (!std::filesystem::is_regular_file(path, fec) || fec) continue;
        DraftInfo info;
        std::string err;
        if (!load_draft(path, info, err)) continue;
        if (!compatible(info, target)) continue;
        return path;
    }
    return {};
}

} // namespace dspark
} // namespace aul
