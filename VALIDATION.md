# Validated configuration (AMD Radeon 780M, December 2026)

This is the exact setup the Qwen4 numbers were last measured on. It is meant to
be reproducible: same engine commit, same model files, same commands.

## Engine

| | |
|---|---|
| Commit | `e0baeab` (grouped prefill + M=1 decode fix) |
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
```

## Measured (780M, 16k context, greedy, no-thinking)

| Configuration | ngram table | decode | pp512 @4k | pp512 @16k | `embed` CPU |
|---|---|---:|---:|---:|---:|
| Official ISTA pairing | ISTA Q8_0, 21.8 GB | 17.45 t/s (57.3 ms/tok) | 117–126 t/s (pre-grouped) | 121–122 t/s (pre-grouped) | 5.66 ms/tok |
| Daily / fast | unsloth IQ4_NL, 11.5 GB | **19.1–19.8 t/s** (51–52 ms/tok) | **152–165 t/s** | **153–163 t/s** | 0.02 ms/tok |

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

## What is validated and what is not

Validated:
- coherent text on short and long prompts (a 5497-token decode test passes after
  the chunked-attention fix);
- batched prefill is token-for-token equal to the sequential path;
- grouped expert prefill (IQ2_XS/IQ2_S/IQ1_S/IQ1_M and IQ3_S compact) gives
  152-165 t/s pp512 @4k, 153-163 @16k, while decode stays on the batched M=1
  path (19.1-19.8 t/s);
- the 4k LDS limit in decode attention is gone (KV is streamed in 4096-key
  chunks with an online softmax).

Not yet:
- **Qwen Sparse Attention indexer is not implemented**: above ~2k tokens the
  engine runs dense attention. That is correct up to the trained sparse budget
  but is an approximation beyond it; long-context quality is not validated.
- MTP speculative decoding is not enabled (layer 40 is loaded only with `--mtp`,
  not implemented for qwen4exp yet).
- Other AMD GPUs (discrete cards, Strix Point/Halo) need the device-local memory
  work tracked in the private backlog.
