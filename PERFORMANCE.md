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
weights plus a separate IQ4_NL ngram table mmap'd from disk, 16k context):

| Test | Result |
|---|---:|
| decode, 16k ctx | ~19.5 t/s (51.4 ms/token, warm 64-token run) |
| decode, fresh process (first chat) | ~16.5 t/s until the host-embedding paging fix lands |
| prefill pp512 @4k | ~118 t/s (single warm run) |
| load, warm weights cache | ~12 s |
| GPU memory, 16k | 13.9 GB |
| GPU memory, 64k | 14.9 GB |

The earlier Qwen4-Exp 4B figures (17.4 t/s decode / 21.4 t/s prefill) were
measured before the HC/PLE scale-offset fix and the batched prefill path; they
were not re-measured on the current build. Batched prefill is now the default for
the IQ1/IQ2 expert formats and is token-for-token equal to the sequential path.

Long-context caveat: contexts above ~2k tokens are served with dense attention.
The model's sparse indexer path is not implemented yet, so quality above that
range is not validated; 64k fits in memory but is not a speed-tested setting.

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
