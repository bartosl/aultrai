# Small-model verification (2-4B and below)

Verification pass on **2026-12-16** with `aultrai.exe v2.1.0 (build 454,
2026-12-16 10:50:14)` on the reference host (Radeon 780M, 64 GB DDR5, Windows 11,
Vulkan). The goal was to cover the smallest available GGUF of every supported
family, plus a 2-4B variant where one exists, using small quantizations.

Nothing was changed in the engine during this initial pass: failures and
oddities below are recorded as known issues to investigate later. Files live in
`llm/tiny/` (about 25 GiB total for the downloaded models).

The checks are now mirrored as isolated per-model cases in
[`tests/model_coverage/`](../tests/model_coverage/) - see
[MODEL-COVERAGE.md](MODEL-COVERAGE.md). Follow-up fixes are recorded under
[Fixes after the verification pass](#fixes-after-the-verification-pass).

## Test protocol

For each model (unless noted):

1. `aultrai.exe --model <gguf> --info`
2. `aultrai.exe --model <gguf> --chat "Hello"` (tokenizer + chat template, no GPU)
3. `aultrai.exe --model <gguf> --ctx 2048 --test-prefill "The capital of France is"`
   (batched prefill vs token-by-token decode logits; needs both lines `OK`)
4. `aultrai.exe --model <gguf> --ctx 2048 --gen-raw "The capital of France is" -n 24 --temp 0 --top-k 1`
5. `aultrai.exe --model <gguf> --ctx 2048 --gen "Reply with one word: hello" -n 16 --temp 0 --top-k 1`

## Results (newest to oldest)

| Model | GGUF arch | Quant | File size | Info/Chat | Prefill parity | Gen / chat gen | Verdict |
|---|---|---|---:|---|---|---|---|
| Qwen3.5-4B | `qwen35` | Q4_K_M | 2.55 GiB | OK | 2/2 OK (0 diff) | `--no-think` chat: `Paris` | **PASS** (see note 1) |
| Qwen3.5-0.8B | `qwen35` | Q4_K_M | 0.50 GiB | OK | 2/2 OK (0 diff) | `--no-think` chat: `Paris` | **PASS** (see note 1) |
| MiniCPM5-2B | `llama` + `minicpm5` pre | Q4_K_M | 1.45 GiB | OK | 2/2 OK (0 diff) | chat: `<think></think> hello` | **PASS** |
| LFM2.5-8B-A1B | `lfm2moe` | Q4_K_M | 4.80 GiB | OK | 2/2 OK (top1) | raw ` the city of Paris...`; chat coherent | **PASS** (see note 2) |
| LFM2.5-1.2B-Instruct | `lfm2` | Q4_K_M | 0.68 GiB | OK | 2/2 OK (0 diff) | raw ` the city of Paris...`; chat `Paris` | **PASS** (see note 3) |
| Granite 4.0 micro (3B) | `granite` | Q4_K_M | 1.96 GiB | OK | 2/2 OK (top1) | raw ` Paris.`; chat `The capital of France is Paris.` | **PASS** (see note 4) |
| Granite 4.0 1B | `granite` | Q4_K_M | 0.95 GiB | OK | 2/2 OK (top1) | raw matches llama.cpp; chat `The capital of France is Paris.` | **PASS** (see note 4) |
| Qwen3-4B | `qwen3` | Q4_K_M | 2.33 GiB | OK | 2/2 OK (0 diff) | `Paris. The capital of Germany is Berlin...` | **PASS** |
| Qwen3-0.6B | `qwen3` | Q4_K_M | 0.37 GiB | OK | 2/2 OK (0 diff) | `Paris. The capital of France is also...` | **PASS** |
| DeepSeek-R1-Distill-Llama-8B | `llama` + `llama-bpe` pre | Q2_K | 2.96 GiB | OK | 2/2 OK (0 diff) | R1-style reasoning, `Paris` | **PASS** |
| DeepSeek-R1-Distill-Qwen-1.5B | `qwen2` + `deepseek-r1-qwen` pre | Q2_K | 0.70 GiB | OK | 2/2 OK (0 diff) | chat template OK; Q2_K text noisy | **PASS** (see note 5) |
| Llama-3.2-3B-Instruct | `llama` + `llama-bpe` pre | Q4_K_M | 1.88 GiB | OK | 2/2 OK (0 diff) | chat: `Paris` | **PASS** |
| Llama-3.2-1B-Instruct | `llama` + `llama-bpe` pre | Q4_K_M | 0.75 GiB | OK | 2/2 OK (0 diff) | coherent, rambles | **PASS** (small-model quality) |
| Qwen2.5-3B-Instruct | `qwen2` | Q4_K_M | 1.96 GiB | OK | 2/2 OK (0 diff) | `Paris. The capital of Spain is Madrid...` | **PASS** |
| Qwen2.5-0.5B-Instruct | `qwen2` | Q8_0 | 0.49 GiB | OK | 2/2 OK (0 diff) | `Paris. It is the largest city...`; chat `Hello! How can I assist...` | **PASS** |
| Qwen2.5-0.5B-Instruct | `qwen2` | Q4_K_M (official) | 0.49 GiB | OK | 2/2 OK (0 diff) | `Paris. It is the largest city...` (after Q5_0 fix) | **PASS** (see note 5) |
| Qwen2.5-0.5B-Instruct | `qwen2` | IQ4_XS (bartowski) | 0.45 GiB | OK | 2/2 OK (0 diff) | `Paris. It is the largest city...` (after Q5_1 fix) | **PASS** (see note 5) |
| Qwen4-35B-A3B GSQ-RCO + Engram | `qwen4exp` | IQ3_XXS | 14.47 GiB | OK | 2/2 OK (top1 match; max\|d\|=1.457e+00) | `Paris. The capital of Germany is Berlin...` | **PASS** (already on disk) |

Qwen4-35B-A3B was run from the copy already on disk with
`llm\Qwen4-35B-A3B-engram-IQ4_NL.gguf` (`--ple`, `--ctx 2048`,
`--gen-raw "The capital of France is" -n 16 --temp 0 --top-k 1`): model ready in
65.1 s, GPU mem 16306 MB, decode **21.21 t/s** (47.15 ms/tok), MTP 10 rounds
with **60.0 %** drafts accepted (1.60 tokens/spec pass), output correct.
`--test-prefill "The capital of France is" --ctx 2048` passed both checks
(top1 11751/11751 and 6511/6511; max|d| 1.457e+00 and 9.947e-01; prefill
138.98 ms / 36.0 t/s vs token-by-token 307.94 ms / 16.2 t/s, 2.22x).
Note: the Qwen4 split is one main weights file (`...-00001-of-00002.gguf`,
14.47 GiB) plus the Engram/PLE shard (`Qwen4-35B-A3B-engram-IQ4_NL.gguf`,
10.73 GiB, passed with `--ple`) and the `mmproj`; the second component is the
Engram shard, there is no separate `-00002` weights file to download.

## Known issues and notes

1. **Qwen3.5-4B raw completion drift (model behavior, not an engine bug).**
   `--gen-raw` on a short prompt starts right (` Paris.`) then drifts into
   unrelated multiple-choice text within 24 greedy tokens. Verified against
   llama.cpp b13385 (CPU, greedy) on the same GGUF: identical output, so this
   is out-of-distribution model behavior on a bare/raw prompt for this
   chat/thinking model. Chat mode works: `--no-think --gen "What is the
   capital of France? Answer in one word."` returns `Paris`, and default chat
   produces coherent thinking. Qwen3.5-0.8B is repetitive on the raw prompt
   (expected for a small model) and answers `Paris` in chat.
2. **`lfm2moe` raw generation (FIXED).** LFM2.5-8B-A1B Q4_K_M loads and runs.
   Two bugs were fixed. The wide-row Q4_K down arm (`moe_gemm_q4k_m8wd(f)`) was
   dispatched for the 1792-wide down projection although the kernel only stages
   full 512-value passes and returns without writing anything at K=1792, so the
   reduce summed stale partials; it is now gated on `nfe % 512 == 0` and the
   verified coopmat arm runs. Raw LFM2 prompts also start with BOS now, like the
   reference tokenizer (this GGUF omits `add_bos_token`; the chat template emits
   BOS itself). `--test-prefill "The capital of France is"` reports 2/2 top-1 OK
   (`last prompt tok` max|d|=1.049e+00 mean|d|=1.495e-01 top1 3980/3980;
   `after probe tok` max|d|=1.764e-01 mean|d|=2.518e-02 top1 5205/5205). Raw
   greedy now continues ` the city of Paris. city of Paris is the capital of
   France...` (llama.cpp class). Chat produces coherent English with the GGUF's
   own ChatML template (the built-in "CRITICAL INSTRUCTIONS" system injection can
   be turned off with `AULTRAI_LFM_NO_SYSINSTR`).
3. **Dense `lfm2` is supported.** LFM2.5-1.2B-Instruct Q4_K_M loads through a new
   `lfm2` arch row: the same shortconv + full-attention stack as `lfm2moe` with a
   dense SwiGLU FFN in every layer (no experts, no dense lead). `--info` reports
   `arch: lfm2`, `--chat` renders the GGUF template, `--test-prefill "The capital
   of France is"` is bit-identical (max|d|=0, top1 779/779 and 27483/27483 OK),
   and raw greedy continues ` the city of Paris. It is the most populous city in
   the country and`. Chat generation answers `Paris`.
4. **`granite` scales and chat template (FIXED).** The arch applied
   `embedding_scale` but only parsed `residual_scale` and `logit_scale`; both
   are now applied (residual scale on the attention/FFN sublayer output before
   the residual add, logits multiplied by `1/logit_scale`) in the prefill and
   decode graphs. The chat prompt also used ChatML while Granite 4.0 uses
   `<|start_of_role|>role<|end_of_role|>...<|end_of_text|>`; it now mirrors the
   GGUF template, including the default system turn. Granite 4.0 1B raw greedy
   matches llama.cpp (` Paris. The capital of France is Paris...`) and both the
   micro (3B) and 1B models answer `The capital of France is Paris.` in chat.
5. **Qwen2.5-0.5B needs Q8_0, not K-quants (FIXED in build 456).** Q4_K_M
   (official Qwen and bartowski), official Q2_K and bartowski IQ4_XS all failed
   at load with `FATAL: cannot dequantize Q5_0 weights` (IQ4_XS has `Q5_1`).
   Because the 0.5B attention rows are 896 wide (not K-quant compatible), the
   quantizers fall back to Q5_0/Q5_1 on many tensors, and those types were not
   in the engine's CPU dequant list. The Q8_0 file is pure Q8_0/F32 and passed
   cleanly; Qwen2.5-3B Q4_K_M has no Q5_0 and passes. See the fix notes below.
6. **DeepSeek-R1-Distill-Qwen-1.5B Q2_K** passes technically (2/2 parity OK,
   chat template and `<think>` detected) but the 2-bit quant degrades text
   quality (`100000000. The capital of India is 7000000`); this is model/quant
   quality, not a load failure. Use a larger quant for useful output.

## Fixes after the verification pass

- **Q5_0 / Q5_1 CPU dequantization** (`src/model/quant.cpp`, build 456): added
  the two missing block decoders to `dequant_blocks` (Q5_0 = type 6, 22 B /
  32 values, `(q - 16) * d`; Q5_1 = type 7, 24 B / 32 values, `q * d + m`).
  The repack path already dequantizes non-native types to Q8_0, so no GPU
  kernel or shared layout changed; all other type branches are untouched.
  Covered by hand-built reference blocks in `tests/quant/quant_test.cpp` and
  by the `qwen2.5-0.5b-q4_k_m` / `qwen2.5-0.5b-iq4_xs` per-model cases.
  Official Qwen2.5-0.5B-Instruct Q4_K_M (Q5_0) and bartowski IQ4_XS (Q5_1)
  now load and pass `--info`, `--chat`, prefill parity 2/2 and greedy
  generation (`Paris. It is the largest city in Europe...`).
- **Granite residual/logit scales + chat template** (`src/model/graph_pre.cpp`,
  `src/model/graph_seq.cpp`, `src/tokenizer.cpp`): `residual_scale` is applied
  to each sublayer output before the residual add and the head logits are
  divided by `logit_scale` (Granite stores it as a divisor); the chat prompt now
  uses Granite's `<|start_of_role|>` format instead of ChatML. Both Granite 4.0
  micro and 1B now generate coherently (chat: `The capital of France is Paris.`).
- **LFM2.5-8B-A1B MoE gate/up fallback** (`src/model/graph_pre_moe.cpp`): for
  short-conv models the Q4_K m8/cm gate/up arm is bypassed in favour of the
  grouped-exact kernel; `--test-prefill` is now 2/2 top-1 OK.
- **LFM2.5-8B-A1B Q4_K down arm** (`src/model/graph_pre_moe.cpp`): the wide-row
  `moe_gemm_q4k_m8wd(f)` down kernel stages full 512-value passes and writes
  nothing when K is not a 512 multiple (down K=1792), but the arm was selected on
  `nfe % 16 == 0`; the stale partials left in `MOE_DNP` were then reduced into
  the residual. The dispatch is now gated on `nfe % 512 == 0`. Found by replaying
  each layer in an independent numpy reference from the engine's own layer
  input: every Q4_K-down layer diverged, every Q6_K-down layer matched exactly.
- **Dense `lfm2` arch row** (`src/model/config.cpp`): `lfm2` is the LFM2.5
  shortconv + attention stack with the dense FFN; the `lfm2moe` row is unchanged.
- **Raw LFM2 prompts start with BOS** (`src/tokenizer.cpp`,
  `Tokenizer::raw_prompt_ids`): the reference tokenizer prepends BOS for this
  family even when the GGUF omits `add_bos_token` (LFM2.5-8B-A1B does). Chat is
  untouched (its template already emits BOS) and files that set the key keep
  their existing behaviour. Pinned by `tests/chat/lfm2_tokenizer_test.cpp`
  (`AULTRAI_TEST_LFM2`).

## Families with no 2-4B variant on Hugging Face (2026-12-16)

No files were downloaded for these in this pass; kept to avoid eating disk.

| Family | Arch | Smallest variant available | Tested here |
|---|---|---|---:|
| Inkling-2 Mini | `inkling2_loop` | UD-IQ1_S, 7.76 GB | no |
| Flint v1.1 | `flint` | IQ2_XXS 12.03 GB (ggml-org Q4_K_M 23.4 GB) | no |
| Qwen3-MoE | `qwen3moe` | Qwen3-30B-A3B class, no 2-4B dense variant | no |
| Qwen3.5-MoE | `qwen35moe` | 35B-A3B class, no 2-4B dense variant | no |
| Qwen3-Next | `qwen3next` | 80B-A3B class, no 2-4B dense variant | no |
| MiniCPM5-15B-A2.5B | `minicpm5_moe` | already on disk (`llm/mini`, Q4_K_M 9.1 GiB) | earlier passes |
| Muse Glimmer 30B | `muse-glimmer` | already on disk (`llm/muse-glimmer`, IQ2_XXS) | earlier passes |
| DeepSeek-V4.1-Flash | `deepseek41` | existing disk copy, intentionally not touched | earlier passes |

## Sources

| Model | Hugging Face repo | File |
|---|---|---|
| Qwen3.5-4B | `unsloth/Qwen3.5-4B-GGUF` | `Qwen3.5-4B-Q4_K_M.gguf` |
| Qwen3.5-0.8B | `unsloth/Qwen3.5-0.8B-GGUF` | `Qwen3.5-0.8B-Q4_K_M.gguf` |
| MiniCPM5-2B | `openbmb/MiniCPM5-2B-GGUF` | `MiniCPM5-2B-Q4_K_M.gguf` |
| LFM2.5-8B-A1B | `LiquidAI/LFM2.5-8B-A1B-GGUF` | `LFM2.5-8B-A1B-Q4_K_M.gguf` |
| LFM2.5-1.2B-Instruct | `LiquidAI/LFM2.5-1.2B-Instruct-GGUF` | `LFM2.5-1.2B-Instruct-Q4_K_M.gguf` |
| Granite 4.0 micro | `ibm-granite/granite-4.0-micro-GGUF` | `granite-4.0-micro-Q4_K_M.gguf` |
| Granite 4.0 1B | `ibm-granite/granite-4.0-1b-GGUF` | `granite-4.0-1b-Q4_K_M.gguf` |
| Qwen3-4B | `Qwen/Qwen3-4B-GGUF` | `Qwen3-4B-Q4_K_M.gguf` |
| Qwen3-0.6B | `unsloth/Qwen3-0.6B-GGUF` | `Qwen3-0.6B-Q4_K_M.gguf` |
| R1-Distill-Llama-8B | `bartowski/DeepSeek-R1-Distill-Llama-8B-GGUF` | `DeepSeek-R1-Distill-Llama-8B-Q2_K.gguf` |
| R1-Distill-Qwen-1.5B | `bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF` | `DeepSeek-R1-Distill-Qwen-1.5B-Q2_K.gguf` |
| Llama-3.2-3B-Instruct | `bartowski/Llama-3.2-3B-Instruct-GGUF` | `Llama-3.2-3B-Instruct-Q4_K_M.gguf` |
| Llama-3.2-1B-Instruct | `bartowski/Llama-3.2-1B-Instruct-GGUF` | `Llama-3.2-1B-Instruct-Q4_K_M.gguf` |
| Qwen2.5-3B-Instruct | `Qwen/Qwen2.5-3B-Instruct-GGUF` | `qwen2.5-3b-instruct-q4_k_m.gguf` |
| Qwen2.5-0.5B-Instruct | `bartowski/Qwen2.5-0.5B-Instruct-GGUF` | `Qwen2.5-0.5B-Instruct-Q8_0.gguf` |
| Qwen2.5-0.5B-Instruct | `Qwen/Qwen2.5-0.5B-Instruct-GGUF` | `qwen2.5-0.5b-instruct-q4_k_m.gguf` |
| Qwen2.5-0.5B-Instruct | `bartowski/Qwen2.5-0.5B-Instruct-GGUF` | `Qwen2.5-0.5B-Instruct-IQ4_XS.gguf` |
| Qwen4-35B-A3B + Engram | `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` + `unsloth/Qwen4-35B-A3B-GGUF` | existing disk copy |
