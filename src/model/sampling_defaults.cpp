#include "model/sampling_defaults.h"

#include <unordered_set>

namespace aul {

SamplingDefaults sampling_defaults_for(const std::string& arch, bool thinking) {
    SamplingDefaults d;
    // Vendor table (OpenBMB MiniCPM5-15B-A2.5B model card).
    if (arch == "minicpm5_moe") {
        if (thinking) {
            d.temp = 1.0f;
            d.top_p = 0.95f;
            d.top_k = 0; // no top-k cut
            d.presence_penalty = 0.0f;
            d.frequency_penalty = 0.0f;
            d.repetition_penalty = 1.05f;
        } else {
            d.temp = 0.7f;
            d.top_p = 0.80f;
            d.top_k = 20;
            d.presence_penalty = 1.5f;
            d.frequency_penalty = 0.0f;
            d.repetition_penalty = 1.0f;
        }
    }
    return d; // everything else: legacy 0.7 / 0.9 / 40, neutral penalties
}

void apply_sampling_penalties(float* lg, int n_vocab, const PenaltyCounts& counts,
                              float presence, float frequency,
                              const std::vector<int32_t>& recent, float repetition) {
    // Neutral must be an exact no-op: do not even iterate the context map.
    if (presence == 0.0f && frequency == 0.0f && repetition <= 1.0f) return;

    if (presence != 0.0f || frequency != 0.0f) {
        for (const auto& kv : counts) {
            const int32_t id = kv.first;
            if (id < 0 || id >= n_vocab || kv.second <= 0) continue;
            // presence once per distinct id; frequency per occurrence.
            lg[id] -= presence + frequency * (float)kv.second;
        }
    }

    if (repetition <= 1.0f || recent.empty()) return;
    // Repetition is defined over distinct ids in the window (llama.cpp's
    // windowed form), so a repeated token is penalised once, not per copy.
    std::unordered_set<int32_t> seen;
    seen.reserve(recent.size() * 2);
    for (int32_t id : recent) {
        if (id < 0 || id >= n_vocab) continue;
        if (!seen.insert(id).second) continue;
        lg[id] = lg[id] > 0.0f ? lg[id] / repetition : lg[id] * repetition;
    }
}

} // namespace aul
