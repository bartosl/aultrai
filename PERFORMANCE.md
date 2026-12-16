# Performance

Numbers from the reference machine. They are here to make regressions visible,
not to prove anything against other runtimes.

| | |
|---|---|
| CPU | AMD Ryzen 9 7940HS (8C/16T, Zen 4, AVX-512 + VNNI) |
| GPU | AMD Radeon 780M (RDNA3, UMA, 12 CU) |
| RAM | 64 GB DDR5-5600 (16 GB reserved for the iGPU) |
| OS | Windows 11 |
| Vulkan | 1.4.359, AMD driver 26.10.1 |
| Model | 35B-A3B hybrid, Q4_K_M (~20.2 GB) |

| Test | Result |
|---|---:|
| decode, short context | 27–29.5 t/s |
| decode, 2k context | 21.2 t/s |
| prefill pp512 | 182–188 t/s |
| prefill 2k prompt | 135 t/s |
| cold start (20.2 GB) | 24.2 s |
| short chat prompt (pp14) prefill | 300 t/s |

Dense 0.6B model (`Qwen3-0.6B-Q8_0`):

| Test | Result |
|---|---:|
| prefill pp512 | 1549 t/s |
| prefill pp2048 | 711 t/s |
| decode | 66 t/s |

Qwen4-35B-A3B (`qwen4exp`, ISTA-DASLab GSQ-RCO IQ2_S at 2.75 bpw, 12.6 GB of
weights, 16k context). The ngram/PLE table is a lookup table passed with
`--ple`; both options were measured:

| Test | IQ4_NL (daily) | ISTA Q8 (official) |
|---|---:|---:|
| decode, 16k, no-thinking | **19.1-19.8 t/s** | 17.45 t/s |
| prefill pp512 @4k | **164-167 t/s** | not re-measured |
| prefill pp512 @16k | **162-171 t/s** | not re-measured |
| `embed` CPU | 0.02 ms/token | 5.66 ms/token |
| load, warm weights cache | ~12 s | ~49 s (PLE table copied to RAM) |
| GPU memory, 16k / 64k | 13.9 / 14.9 GB | same |

Qwen4 prefill is measured with **MTP on** (default) on build 169 after the MTP
prompt-prime fix: 3 runs, median 166.0 t/s @4k and 167.3 t/s @16k. The decode
row is the no-MTP baseline; with MTP it is 24.6-27 t/s.

Measured on the **integrated Radeon 780M (12 CU, UMA, 64 GB DDR5)** - deliberately
weak hardware, no discrete GPU. `AULTRAI_PLE_MMAP=1` keeps the PLE table mmap'd
instead of copying it to RAM (faster load, slower per-token lookups).

Full files and commands: [VALIDATION.md](VALIDATION.md). The IQ4_NL table
(11.5 GB) stays in the page cache; the official 21.8 GB Q8 table costs
~5.7 ms/token in page faults on this 64 GB machine, at higher ngram fidelity.

The earlier Qwen4-Exp 4B figures (17.4 t/s decode / 21.4 t/s prefill) were
measured before the HC/PLE scale-offset fix and the batched prefill path; they
were not re-measured on the current build. Batched prefill is now the default for
the IQ1/IQ2 expert formats and is token-for-token equal to the sequential path.

### MTP speculative decoding (on by default for Qwen4-35B-A3B)

The model ships a nextn/MTP block. `--mtp --mtp-n N` drafts N tokens with it and
verifies them in one batched trunk pass; the target's own sampler decides every
row, so greedy output is token-for-token identical to the non-MTP path (checked
over 96 tokens at N=1 and N=2). Speculation is **on by default**; files without a
nextn block log one line and decode normally, and `--no-mtp` forces the plain
path. Depth 1 is the recommended setting. It requires the host-RAM PLE table (the
default; with `AULTRAI_PLE_MMAP=1` the per-token page faults cancel the gain).

| Mode | Greedy acceptance | Tokens per pass | Decode @16k |
|---|---:|---:|---:|
| `--no-mtp` | - | 1.00 | 19.1-19.8 t/s |
| `--mtp-n 1` (default) | 83-88% | 1.83-1.88 | ~1.3-1.4x (26-27 t/s on a quiet machine) |
| `--mtp-n 2` | 68-70% | 2.36-2.39 | ~1.2-1.27x (23.4 t/s) |

One trunk pass reads the active expert weights once, so the win grows with how
memory-bound the machine is: on a busy desktop the absolute rates drop
(13.5-17 t/s observed) while the MTP/base ratio holds. The draft costs ~20-25 ms
per round, and at N=2 the extra verify row eats most of the second draft.

Long-context caveat: contexts above ~2k tokens are served with dense attention.
The model's sparse indexer path is not implemented yet, so quality above that
range is not validated; 64k fits in memory but is not a speed-tested setting.

Muse Glimmer 30B (`muse-glimmer`, IQ2_XXS + DFlash Q4_0 draft, 8.4 GB + 1.34 GiB,
compact 7961 MB + 161 MB cache) on the same Radeon 780M:

| Test | Result |
|---|---:|
| prefill pp512 | **~127-129 t/s** |
| decode, exact raw 2048 + DFlash auto (k=4, M=5 verify) | **18.04 t/s** (55.4 ms/tok; accept 89.3 %) |

DFlash uses long k=4 (M=5 verify) rounds automatically; `AULTRAI_DSPARK_K`
selects another draft depth and `AULTRAI_DSPARK=0` disables speculation.

Inkling-2-Mini (`Inkling-2-Mini-GSQ-RCO-IQ3_S`, 24 layers, 128 experts top-8,
3-pass loop, 48 KV/conv slots):

| Test | Result |
|---|---:|
| decode, 16k ctx | 12.3 t/s (82 ms/token) |
| prefill pp512 | 11.5 t/s |
| load with repack | 45-92 s |

## Disk-streaming mode

When the packed weights do not fit the RAM budget, the engine keeps them on
disk and imports mapped pages into Vulkan. Expect a slower first pass and
slower tokens on cache misses; decode speed then depends on the storage and
the page-cache hit rate. This mode exists so the model runs at all.

## Reproduce

```bat
aultrai.exe --bench-prefill --pp 512 --runs 3 --model <model.gguf>
aultrai.exe --test-prefill "some text" --model <model.gguf>
```

`--profile` prints the per-layer and per-dispatch times used while tuning.
