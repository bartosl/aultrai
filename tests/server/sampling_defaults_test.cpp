// Unit tests for the per-architecture sampling defaults and the penalty math.
// No engine, no GPU: included by server_chat_test.cpp --unit-only.
#include "model/sampling_defaults.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace aul;

static bool near(float a, float b) { return std::fabs(a - b) < 1e-6f; }

void run_sampling_defaults_tests(int& g_pass, int& g_fail) {
    auto check = [&](bool ok, const std::string& name) {
        if (ok) {
            g_pass++;
            printf("[ OK ] %s\n", name.c_str());
            return;
        }
        g_fail++;
        printf("[FAIL] %s\n", name.c_str());
    };

    // ---- vendor table ------------------------------------------------------
    {
        const SamplingDefaults t = sampling_defaults_for("minicpm5_moe", true);
        check(near(t.temp, 1.0f) && near(t.top_p, 0.95f) && t.top_k == 0 &&
                  near(t.presence_penalty, 0.0f) && near(t.frequency_penalty, 0.0f) &&
                  near(t.repetition_penalty, 1.05f),
              "defaults: minicpm5_moe thinking (1.0/0.95/0/0/0/1.05)");
        const SamplingDefaults n = sampling_defaults_for("minicpm5_moe", false);
        check(near(n.temp, 0.7f) && near(n.top_p, 0.80f) && n.top_k == 20 &&
                  near(n.presence_penalty, 1.5f) && near(n.frequency_penalty, 0.0f) &&
                  near(n.repetition_penalty, 1.0f),
              "defaults: minicpm5_moe non-thinking (0.7/0.80/20/1.5/0/1.0)");
    }

    // ---- vendor rows for the other supported architectures -----------------
    auto row = [&](const char* arch, bool thinking, float temp, float top_p, int top_k,
                   float presence, float repetition, const std::string& name) {
        const SamplingDefaults d = sampling_defaults_for(arch, thinking);
        check(near(d.temp, temp) && near(d.top_p, top_p) && d.top_k == top_k &&
                  near(d.presence_penalty, presence) && near(d.frequency_penalty, 0.0f) &&
                  near(d.repetition_penalty, repetition),
              name);
    };
    row("qwen4exp", true, 1.0f, 0.95f, 20, aul::kQwen4ReasoningPresencePenalty,
        aul::kQwen4ReasoningRepetitionPenalty, "defaults: qwen4exp thinking");
    row("qwen4exp", false, 0.7f, 0.80f, 20, 1.5f, 1.0f, "defaults: qwen4exp non-thinking");
    row("qwen3next", true, 1.0f, 0.95f, 20, 0.0f, 1.0f, "defaults: qwen3next thinking");
    row("qwen3next", false, 0.7f, 0.80f, 20, 1.5f, 1.0f, "defaults: qwen3next non-thinking");
    row("qwen3", true, 0.6f, 0.95f, 20, 0.0f, 1.0f, "defaults: qwen3 thinking");
    row("qwen3", false, 0.7f, 0.80f, 20, 0.0f, 1.0f, "defaults: qwen3 non-thinking");
    row("qwen3moe", true, 0.6f, 0.95f, 20, 0.0f, 1.0f, "defaults: qwen3moe thinking");
    row("qwen35", true, 1.0f, 0.95f, 20, 1.5f, 1.0f, "defaults: qwen35 thinking");
    row("qwen35", false, 0.7f, 0.80f, 20, 1.5f, 1.0f, "defaults: qwen35 non-thinking");
    row("lfm2moe", true, 0.1f, 0.9f, 50, 0.0f, 1.05f, "defaults: lfm2moe (top_p stays legacy)");
    row("lfm2", true, 0.1f, 0.9f, 50, 0.0f, 1.05f, "defaults: lfm2 (shares the LFM2.5 row)");
    row("inkling2_loop", true, 1.0f, 0.9f, 40, 0.0f, 1.0f, "defaults: inkling2_loop temp only");
    row("flint", true, 1.0f, 0.95f, 20, 0.0f, 1.0f, "defaults: flint");
    // Granite: 1.0/0.95 balanced, no top-k cut, neutral penalties (thinking and
    // non-thinking share the one published config).
    row("granite", true, 1.0f, 0.95f, 0, 0.0f, 1.0f, "defaults: granite thinking");
    row("granite", false, 1.0f, 0.95f, 0, 0.0f, 1.0f, "defaults: granite non-thinking");
    // MiniCPM5-2B dense (`llama` GGUF + minicpm5 pre): one GGUF sampling
    // config (1.0 / 0.95, no top-k) for both modes.
    row("minicpm5_dense", true, 1.0f, 0.95f, 0, 0.0f, 1.0f, "defaults: minicpm5_dense thinking");
    row("minicpm5_dense", false, 1.0f, 0.95f, 0, 0.0f, 1.0f, "defaults: minicpm5_dense non-thinking");
    // DeepSeek-R1-Distill-Llama (`llama` GGUF + llama-bpe pre): the GGUF ships
    // no general.sampling.*, so the published R1-distill 0.6/0.95 (no top-k)
    // applies to both modes.
    row("llama_dense", true, 0.6f, 0.95f, 0, 0.0f, 1.0f, "defaults: llama_dense thinking");
    row("llama_dense", false, 0.6f, 0.95f, 0, 0.0f, 1.0f, "defaults: llama_dense non-thinking");
    // Hy-MT3-30B-A3B (`hy_v3`): the card publishes one row (0.7 / 1.0 / no
    // top-k, neutral penalties) shared by thinking and non-thinking.
    row("hy_v3", true, 0.7f, 1.0f, 0, 0.0f, 1.0f, "defaults: hy_v3 thinking (0.7/1.0/0)");
    row("hy_v3", false, 0.7f, 1.0f, 0, 0.0f, 1.0f, "defaults: hy_v3 non-thinking (0.7/1.0/0)");

    // ---- every other / unknown arch keeps the legacy constants -------------
    for (const char* arch : {"qwen35moe", "", "not_a_real_arch"}) {
        const SamplingDefaults a = sampling_defaults_for(arch, true);
        const SamplingDefaults b = sampling_defaults_for(arch, false);
        const bool legacy = near(a.temp, 0.7f) && near(a.top_p, 0.9f) && a.top_k == 40 &&
                            near(a.presence_penalty, 0.0f) && near(a.frequency_penalty, 0.0f) &&
                            near(a.repetition_penalty, 1.0f);
        check(legacy && near(b.temp, 0.7f) && near(b.top_p, 0.9f) && b.top_k == 40 &&
                  near(b.presence_penalty, 0.0f) && near(b.frequency_penalty, 0.0f) &&
                  near(b.repetition_penalty, 1.0f),
              std::string("defaults: legacy fallback for '") + arch + "'");
    }

    // ---- penalty arithmetic on a hand-built 8-token row --------------------
    {
        //        id:  0     1     2    3    4    5    6    7
        std::vector<float> lg = {-2.0f, -1.0f, 4.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
        PenaltyCounts counts{{1, 3}, {5, 1}};
        // id 1 appears 3x, id 5 once. id 2/3 repeat in the window: the
        // repetition penalty must apply once per distinct id (spec semantics).
        std::vector<int32_t> recent{2, 2, 3};
        apply_sampling_penalties(lg.data(), (int)lg.size(), counts, 0.5f, 0.2f, recent, 2.0f);
        check(near(lg[1], -2.1f), "penalties: presence + frequency*count on id 1 (-2.1)");
        check(near(lg[5], 2.3f), "penalties: presence + frequency*count on id 5 (2.3)");
        check(near(lg[2], 2.0f), "penalties: repetition positive logit divided once (2.0)");
        check(near(lg[3], 0.5f), "penalties: repetition positive logit divided once (0.5)");
        check(near(lg[0], -2.0f) && near(lg[4], 2.0f) && near(lg[6], 4.0f) && near(lg[7], 5.0f),
              "penalties: untouched ids unchanged");
    }
    {
        // Negative logit under repetition: multiplied, not divided.
        std::vector<float> lg = {-4.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        std::vector<int32_t> recent{0};
        apply_sampling_penalties(lg.data(), (int)lg.size(), {}, 0.0f, 0.0f, recent, 2.0f);
        check(near(lg[0], -8.0f), "penalties: repetition negative logit multiplied (-8.0)");
    }

    // ---- neutral penalties are an exact no-op ------------------------------
    {
        std::vector<float> before = {-2.0f, -1.0f, 4.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
        std::vector<float> after = before;
        PenaltyCounts counts{{1, 3}, {5, 1}};
        std::vector<int32_t> recent{2, 2, 3};
        apply_sampling_penalties(after.data(), (int)after.size(), counts, 0.0f, 0.0f, recent, 1.0f);
        check(after == before, "penalties: neutral (0/0/1.0) leaves the row bit-identical");

        int best_before = 0, best_after = 0;
        for (int i = 1; i < (int)before.size(); i++)
            if (before[i] > before[best_before]) best_before = i;
        for (int i = 1; i < (int)after.size(); i++)
            if (after[i] > after[best_after]) best_after = i;
        check(best_before == best_after, "penalties: neutral greedy argmax unchanged");
    }
}
