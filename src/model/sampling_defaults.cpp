#include "model/sampling_defaults.h"

#include <unordered_set>

namespace aul {

SamplingDefaults sampling_defaults_for(const std::string& arch, bool thinking) {
    SamplingDefaults d;
    // Vendor table (OpenBMB MiniCPM5 family: 15B `minicpm5_moe` and 2B gated `llama`).
    if (arch == "minicpm5_moe" || arch == "llama") {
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
    } else if (arch == "qwen4exp" || arch == "qwen3next") {
        // Qwen4-35B-A3B / Qwen3.8-Flash-Next cards (two independent sources, the
        // GGUF general.sampling.* agrees).
        if (thinking) {
            d.temp = 1.0f;
            d.top_p = 0.95f;
            d.top_k = 20;
            if (arch == "qwen4exp") {
                // Qwen4 reasoning recommendation: presence 1.5 (min 1.2),
                // frequency 0.0, repeat/repetition 1.05.
                d.presence_penalty = kQwen4ReasoningPresencePenalty;
                d.frequency_penalty = kQwen4ReasoningFrequencyPenalty;
                d.repetition_penalty = kQwen4ReasoningRepetitionPenalty;
            }
        } else {
            d.temp = 0.7f;
            d.top_p = 0.80f;
            d.top_k = 20;
            d.presence_penalty = 1.5f;
        }
    } else if (arch == "qwen3" || arch == "qwen3moe") {
        // Qwen3 family: 0.6/0.95/20 thinking, 0.7/0.8/20 non-thinking; the card
        // warns "DO NOT use greedy decoding".
        if (thinking) {
            d.temp = 0.6f;
            d.top_p = 0.95f;
            d.top_k = 20;
        } else {
            d.temp = 0.7f;
            d.top_p = 0.80f;
            d.top_k = 20;
        }
    } else if (arch == "qwen35") {
        // Qwen3.5 card: general tasks. The "reasoning" non-thinking row conflicts
        // inside the same card, so only the two clean general rows are used.
        d.top_p = thinking ? 0.95f : 0.80f;
        d.temp = thinking ? 1.0f : 0.7f;
        d.top_k = 20;
        d.presence_penalty = 1.5f;
    } else if (arch == "lfm2moe" || arch == "lfm2") {
        // LiquidAI LFM2.5 (8B-A1B and the dense 1.2B share the card): 0.1 /
        // top_k 50 / repetition 1.05. top_p is not published, so the legacy 0.9
        // stays.
        d.temp = 0.1f;
        d.top_k = 50;
        d.repetition_penalty = 1.05f;
    } else if (arch == "inkling2_loop") {
        // Inkling-2-Mini publishes no sampling except the config's temperature.
        d.temp = 1.0f;
    } else if (arch == "flint") {
        // RecursiveSI flint-v1.1 recommended generation settings.
        d.temp = 1.0f;
        d.top_p = 0.95f;
        d.top_k = 20;
    } else if (arch == "minicpm5_dense" || arch == "minicpm5_2b") {
        // MiniCPM5-2B dense: the GGUF ships one sampling config
        // (general.sampling.temp=1.0 / top_p=0.95, no top_k), so thinking and
        // non-thinking share it; penalties stay neutral (none published).
        d.temp = 1.0f;
        d.top_p = 0.95f;
        d.top_k = 0;
    } else if (arch == "llama_dense") {
        // DeepSeek-R1-Distill-Llama-8B: the GGUF ships no general.sampling.*
        // keys at all. Use DeepSeek's published R1-distill generation settings
        // (temperature 0.6 / top_p 0.95, no top-k cut); penalties neutral. The
        // model always reasons in <think>, so both modes share the row.
        d.temp = 0.6f;
        d.top_p = 0.95f;
        d.top_k = 0;
    } else if (arch == "gemma4") {
        // Gemma 4 GGUF general.sampling: temp 1.0 / top_p 0.95 / top_k 64.
        d.temp = 1.0f;
        d.top_p = 0.95f;
        d.top_k = 64;
    } else if (arch == "granite") {
        // IBM Granite 4.x balanced config: temperature 1.0 / top_p 0.95. The
        // GGUF's general.sampling.* keys (same value here) are overlaid by the
        // server; no top-k or penalties are published, so leave them neutral.
        d.temp = 1.0f;
        d.top_p = 0.95f;
        d.top_k = 0;
    } else if (arch == "hy_v3") {
        // Tencent Hy-MT3-30B-A3B card: one row for thinking and non-thinking
        // (temp 0.7 / top_p 1.0 / no top-k cut, neutral penalties).
        d.temp = 0.7f;
        d.top_p = 1.0f;
        d.top_k = 0;
        d.presence_penalty = 0.0f;
        d.frequency_penalty = 0.0f;
        d.repetition_penalty = 1.0f;
    }
    // qwen35moe deliberately keeps the legacy row: two vendors ship the same arch
    // key with different recommendations (Ornith 0.6 vs upstream 1.0), so an
    // unconditional default would be wrong for one of them.
    if (arch == "deepseek41") {
        d.temp = thinking ? 1.0f : 0.7f;
        d.top_p = 0.95f;
        d.top_k = 0;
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
