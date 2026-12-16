# Benchmarks

All numbers are **decode** on one machine, measured in the same session against
the same model file. Reporting rule: a number always carries model, GPU, context,
build and date. Prefill is reported only where it was the point of the run.

**Machine:** AMD Radeon 780M, 12 CU, integrated, 64 GB DDR5 (16 GB shared to the
GPU), Windows 11, Vulkan 1.4.359, stock clocks, quiet machine, weight cache off,
temp 0, warm. Long runs (40-200 tokens), not 64-token sprints.

## 2026-12-16 - 2.1.0 retest (Muse Glimmer 30B, MiniCPM5, Qwen4)

Same Radeon 780M machine, warm, temp 0, build 2.1.0 with the gated-attention
decode fix (`84edab5`).

### Muse Glimmer 30B, IQ2_XXS + DFlash Q4_0

`Muse-Glimmer-30B-IQ2_XXS.gguf` (8.4 GB) + `dflash-Muse-Glimmer-30B-Q4_0.gguf`
(1.34 GiB):

| Test | Result |
|---|---|
| prefill pp512 | **~127-129 t/s** |
| decode, exact raw 2048 + DFlash auto (k=4, M=5 verify) | **18.04 t/s** (55.4 ms/tok; accept 89.3 %) |

### MiniCPM5-15B-A2.5B, Q4_K_M

`minicpm5-15b-a2.5b-q4_k_m.gguf` (9.1 GB):

| Test | Result |
|---|---|
| `--test-prefill`, 6 / 82 prompt tokens | top-1 **8181/8181** and **5645/5645** OK |
| `--bench` (427-token prompt, DSpark auto) | prefill **504-508 t/s**, decode **28.2 t/s** (35.5 ms/tok; DSpark accept 42.9 %, 2.20 emitted/step) |
| `--gen "What is 2+2?..."` | correct (`4`) |

### Qwen4-35B-A3B, IQ3_XXS + engram IQ4_NL

`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` +
`Qwen4-35B-A3B-engram-IQ4_NL.gguf`:

| Test | Result |
|---|---|
| `--test-prefill`, 5 prompt tokens | top-1 **11751/11751** OK |
| `--bench --runs 2` (426-token prompt) | prefill **170.1-170.9 t/s**, decode **26.27-26.32 t/s** (38.0 ms/tok) |
| `--gen "What is 2+2?..."` | correct (`4`), decode 24.70 t/s |

## 2026-12-11 - Qwen4-35B-A3B, IQ3_XXS, build `ed98170`

`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` + `Qwen4-35B-A3B-engram-IQ4_NL.gguf`

| Test | Result |
|---|---|
| 666-token prompt, ctx 4096, `-n 40`, `--no-mtp` | **45.04 ms/token = 22.20 t/s** |
| same, earlier run in the same session | 44.61 ms = 22.42 t/s |
| 6394-token code prompt, ctx 8192, `-n 80`, plain | 47.46 ms = 21.07 t/s |
| same prompt, **MTP on** | **41.44 ms = 24.13 t/s** |
| MTP acceptance on that prompt | 77.8 %, 1.78 tokens per pass, 45 rounds |
| output: plain vs the pre-merge build | identical text on both prompts |

```bat
aultrai.exe --gen-raw prompt666.txt -n 40 --no-think --temp 0 --ctx 4096 ^
  --no-mtp --model Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf ^
  --ple Qwen4-35B-A3B-engram-IQ4_NL.gguf

aultrai.exe --gen-raw code_prompt.txt -n 80 --no-think --temp 0 --ctx 8192 ^
  --model Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf ^
  --ple Qwen4-35B-A3B-engram-IQ4_NL.gguf
```

Context is cheap for this model: decode is flat from 4k to 16k. The cost of a
token is the weight stream (2.43 GB), not the KV cache, until the context gets
large enough for the KV reads to matter.

## 2026-12-11 - MiniCPM5-15B-A2.5B, Q4_K_M, build `7d7ee46`

| Test | Result |
|---|---|
| decode, ctx 8192, pp 2048, plain | **28.91 ms/token = 34.6 t/s** |
| decode with the DSpark draft | **17.77 ms/token = 56.3 t/s** (+56 %) |
| draft acceptance | 86.9 %, 4.33 emitted tokens per round |
| prefill pp512 | **636 t/s** |

```bat
aultrai.exe --bench -n 64 --pp 2048 --runs 3 --ctx 8192 ^
  --model MiniCPM5-15B-A2.5B-Q4_K_M-official.gguf

aultrai.exe --gen "Write a complete Python BinarySearchTree class..." -n 300 ^
  --no-think --temp 0 --ctx 8192 --model MiniCPM5-15B-A2.5B-Q4_K_M-official.gguf ^
  --draft minicpm5-dspark-draft.gguf
```

## Other models (same box, earlier builds)

| Model | Quant | Decode | Notes |
|---|---|---:|---|
| 35B-A3B hybrid (20.2 GB) | Q4_K_M | 27-29.5 t/s | MoE, 64-token runs |
| Inkling-2 Mini, 128 experts | IQ3_S | 12.3-13.8 t/s | prefill is the weak spot |
| Qwen3-0.6B | Q8_0 | 66 t/s | dense, small |
| Qwen4-35B-A3B (IQ2_S + Q8 table) | 2.75 bpw | 19.1-19.8 t/s | older, 16k, 64-token runs |

## How to measure your own

```bat
:: padded decode benchmark, 3 runs
aultrai.exe --bench --pp 2048 -n 64 --runs 3 --ctx 8192 --model model.gguf

:: prefill only
aultrai.exe --bench-prefill --pp 512 --runs 3 --ctx 4096 --model model.gguf

:: isolated single tensor (GB/s)
aultrai.exe --bench-gemv blk.0.attn_qkv.weight -n 64 --model model.gguf

:: memory hierarchy probe (carveout vs shared heap)
aultrai.exe --bw-bench --model model.gguf
```

Use the same prompt, context and build when comparing. A run-to-run spread of
1-3 % on this class of hardware is normal; anything below that is not a result.
