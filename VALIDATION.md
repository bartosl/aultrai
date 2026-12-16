# Validated configuration (AMD Radeon 780M, December 2026)

This is the exact setup the Qwen4 numbers were last measured on. Use the same
engine commit, model files and commands when comparing; the numbers move a few
percent between sessions, so only runs interleaved on the same machine are
directly comparable.

## Release 2.0.1 verification (2026-12-16)

Radeon 780M reference box below, build 2.0.1 with the gated-attention decode fix
(`84edab5`):

| Model | Check | Result |
|---|---|---|
| Muse Glimmer 30B, IQ2_XXS + DFlash Q4_0 | `--test-prefill "The capital of France is"` | top-1 **13796/13796** OK; after probe **15/15** OK |
| MiniCPM5-15B-A2.5B, Q4_K_M | `--test-prefill`, 6 / 82 tokens | top-1 **8181/8181** and **5645/5645** OK; `--gen` returns `4` |
| Qwen4-35B-A3B, IQ3_XXS + engram IQ4_NL | `--test-prefill`, 5 tokens | top-1 **11751/11751** OK; `--gen` returns `4` |

Tokenizer fixtures `minicpm5` and `muse` both PASS (6 cases each). The full
2.0.1 benchmark pass is in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Engine

| | |
|---|---|
| Commit | `81aea6c` + `4bacf27` (grouped prefill, chunked attention, UI `--ple`, MTP) |
| Build | 149 (2026-12-06) |
| Runtime | Windows 11 x64, Vulkan 1.4.359, AMD Adrenalin (Windows driver 32.0.32029.2010) |
| GPU | **integrated** Radeon 780M, 12 CU, UMA (deliberately weak hardware; no discrete GPU) |
| CPU / RAM | Ryzen 9 7940HS / 64 GB DDR5-5600 (16 GB reserved for the iGPU) |

## Model files

Main (required):
- Repo: <https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF>
- File: `Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf` (13.4 GB / 12.5 GiB,
  2.75 bpw GSQ-RCO; 11.88 GB of tensors on the GPU, token embedding in host RAM)
- Base model: <https://huggingface.co/Qwen/Qwen4-35B-A3B> (Apache-2.0)

N-gram / PLE table (one of the two):

| Option | File | Size | Notes |
|---|---|---:|---|
| Official (fidelity) | `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` from the ISTA repo | 21.8 GB (20.3 GiB) | Q8_0 of the checkpoint table; recommended for quality |
| Daily / fast | `Qwen4-35B-A3B-engram-IQ4_NL.gguf` from <https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF> | 11.5 GB (10.7 GiB) | same base-model table at lower precision; fits page cache easily |

Both tables are lookup tables, not matrix products: one row is read per token.
The extension does not matter; pass the file path to `--ple`.

Optional higher-quality main: `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
(15.5 GB, 99.6% of the base task average; needs the same `--ple` table).

### 2026-12-11 measurement (IQ3_XXS + engram, commit `15db886`)

Same Radeon 780M box, Windows 11, stock clocks, quiet machine, weight cache off,
temp 0, warm. Output quality at temp 0 was checked against the previous build on
the test prompt and showed no change.

| Test | Result |
|---|---:|
| 666-token prompt, ctx 4096, `-n 200`, `--no-mtp` | **44.25 / 44.88 ms/token = 22.60 / 22.28 t/s** |
| 6394-token code prompt, ctx 8192, `-n 80`, `--no-mtp` | 21.60 t/s |
| same code prompt, MTP on | **23.98 t/s (41.69 ms/token)**, 77.8 % draft acceptance |

```bat
aultrai.exe --gen-raw prompt.txt -n 200 --no-think --temp 0 --ctx 4096 ^
  --model Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf ^
  --ple Qwen4-35B-A3B-engram-IQ4_NL.gguf --no-mtp

aultrai.exe --gen-raw code_prompt.txt -n 80 --no-think --temp 0 --ctx 8192 ^
  --model Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf ^
  --ple Qwen4-35B-A3B-engram-IQ4_NL.gguf
```


## Commands

```bat
:: server (daily config)
aultrai.exe --serve --model Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf ^
  --ple Qwen4-35B-A3B-engram-IQ4_NL.gguf --ctx 16384

:: no-thinking decode, the number in PERFORMANCE.md
aultrai.exe --gen "The capital of France is" -n 64 --no-think --temp 0 --top-k 1 ^
  --model Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf ^
  --ple Qwen4-35B-A3B-engram-IQ4_NL.gguf --ctx 16384 --profile

:: prefill (warm, 3 runs)
aultrai.exe --bench-prefill --pp 512 --runs 3 ^
  --model Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf ^
  --ple Qwen4-35B-A3B-engram-IQ4_NL.gguf --ctx 4096

:: MTP speculative decoding (on by default; --no-mtp compares the plain path)
aultrai.exe --mtp --mtp-n 1 --gen-raw "The capital of France is" -n 64 ^
  --temp 0 --top-k 1 ^
  --model Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf ^
  --ple Qwen4-35B-A3B-engram-IQ4_NL.gguf --ctx 16384

:: same load with speculation disabled
aultrai.exe --no-mtp --gen-raw "The capital of France is" -n 64 --temp 0 --top-k 1 ^
  --model Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf ^
  --ple Qwen4-35B-A3B-engram-IQ4_NL.gguf --ctx 16384
```

`AU_MTP_STATS=1` prints drafts accepted / tokens per pass; `AU_GEN_IDS=1` prints
the greedy token ids so two runs can be diffed (MTP and non-MTP must be equal).

## Measured (780M, 16k context, greedy, no-thinking)

| Configuration | ngram table | decode | pp512 @4k | pp512 @16k | `embed` CPU |
|---|---|---:|---:|---:|---:|
| Official ISTA pairing | ISTA Q8_0, 21.8 GB | 17.45 t/s (57.3 ms/tok) | 117–126 t/s (pre-grouped) | 121–122 t/s (pre-grouped) | 5.66 ms/tok |
| Daily / fast | unsloth IQ4_NL, 11.5 GB | **19.1-19.8 t/s** (51-52 ms/tok) | **164-167 t/s** | **162-171 t/s** | 0.02 ms/tok |

All decode/prefill numbers are on the **integrated Radeon 780M (12 CU, UMA)** —
deliberately weak hardware, not a discrete GPU. The official Q8 prefill was not
re-measured after the grouped-prefill merge; decode is unaffected by the ngram
choice beyond the page-cache effect.

- Fresh process, official Q8, first run: 16.85 t/s; warm repeat: 17.45 t/s.
- The IQ4_NL table is faster because its pages stay in the OS cache; the Q8
  table costs ~5.7 ms/token in page faults on this 64 GB machine.
- Output (both tables): `The capital of France is **Paris**. It serves as the
  country's primary political, cultural, and economic center...`
- GPU memory: 13.9 GB at 16k, 14.9 GB at 64k (64k fits, not speed-tested).

MTP (on by default for qwen4exp; `--no-mtp` disables; same model files, host-RAM PLE table):

| Mode | Greedy acceptance | Tokens per pass | Decode @16k | vs non-MTP |
|---|---:|---:|---:|---:|
| `--mtp-n 1` (default) | 82.9-88.2% | 1.83-1.88 | 17.2-27.0 t/s | 1.24-1.35x |
| `--mtp-n 2` | 67.9-69.5% | 2.36-2.39 | 16.4-23.4 t/s | 1.19-1.27x |

The spread is machine load: the ratio holds, the absolute rate does not. Greedy
output is token-for-token identical to the non-MTP path over 96 tokens at both
depths (compare `AU_GEN_IDS=1` runs).

## What is validated and what is not

Validated:
- coherent text on short and long prompts (a 5497-token decode test passes after
  the chunked-attention fix);
- batched prefill is token-for-token equal to the sequential path;
- grouped expert prefill (IQ2_XS/IQ2_S/IQ1_S/IQ1_M and IQ3_S compact) plus the
  MTP prompt-prime fix gives 164-167 t/s pp512 @4k and 162-171 @16k with MTP on
  (medians 166.0/167.3, build 169), while decode stays on the batched M=1 path
  (19.1-19.8 t/s no-MTP);
- the 4k LDS limit in decode attention is gone (KV is streamed in 4096-key
  chunks with an online softmax);
- MTP draft/verify (qwen4exp) is token-for-token equal to the non-MTP greedy
  path, is on by default where a nextn block exists, and is faster on this
  machine when the PLE table is in RAM.

Not yet:
- **Qwen Sparse Attention indexer is not implemented**: above ~2k tokens the
  engine runs dense attention. That is correct up to the trained sparse budget
  but is an approximation beyond it; long-context quality is not validated.
- MTP is tuned for qwen4exp; files without a nextn block log one line and decode
  normally, so there is no draft cost elsewhere.
- Other AMD GPUs (discrete cards, Strix Point/Halo) need the device-local memory
  work tracked in the private backlog.
