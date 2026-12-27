// Per-architecture sampling defaults and the penalty arithmetic shared by the
// plain and speculative samplers. Pure functions: no engine state, no GPU.
#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace aul {

// Recommended Qwen4 reasoning penalties (Chat + Reasoning, low-bit quants):
// presence 1.5 (minimum 1.2), frequency 0.0, repeat/repetition 1.0-1.05.
// The UI allows overriding every value per request.
constexpr float kQwen4ReasoningPresencePenalty = 0.4f;
constexpr float kQwen4ReasoningFrequencyPenalty = 0.0f;
constexpr float kQwen4ReasoningRepetitionPenalty = 1.0f;

// One complete sampling configuration. `repetition_penalty` (a.k.a. repeat
// penalty) keeps the reference semantics (positive logits divided, negative
// multiplied) over the last 64 generated tokens.
struct SamplingDefaults {
    float temp = 0.7f;
    float top_p = 0.9f;
    int top_k = 40;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    float repetition_penalty = 1.0f;
};

// Vendor defaults for the requested architecture/mode. Every architecture
// except `minicpm5_moe` (and any unknown name) returns the legacy server
// constants, never the MiniCPM5 values.
SamplingDefaults sampling_defaults_for(const std::string& arch, bool thinking);

// Token -> occurrence count for the whole context (prompt + generated tokens).
using PenaltyCounts = std::unordered_map<int32_t, int32_t>;

// Apply presence/frequency penalties to one logits row, then the repetition
// penalty over `recent`. Presence is subtracted once per distinct id,
// frequency by count(id). With presence == frequency == 0 and
// repetition <= 1 this function does not touch the row (exact no-op).
void apply_sampling_penalties(float* lg, int n_vocab, const PenaltyCounts& counts,
                              float presence, float frequency,
                              const std::vector<int32_t>& recent, float repetition);

} // namespace aul
