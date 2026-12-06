# Performance

Numbers from the reference machine. They are here to make regressions visible,
not to prove anything against other runtimes.

| | |
|---|---|
| CPU | AMD Ryzen 9 7940HS (8C/16T, Zen 4, AVX-512 + VNNI) |
| GPU | AMD Radeon 780M (RDNA3, UMA, 12 CU) |
| RAM | 48 GB DDR5-5600 |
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

Qwen4-Exp 4B (`Qwen3.5-4B-UD-Q4_K_XL`, mixed Q2_K/Q3_K/Q4_K/Q6_K, 256
experts top-8, 41 layers):

| Test | Result |
|---|---:|
| decode, short chat, 16k ctx | 17.4 t/s (57.4 ms/token) |
| prefill pp512 | 21.4 t/s |
| prefill pp512, `AULTRAI_MOE_BATCH_Q2K=1` | 118 t/s (experimental, see below) |
| load, warm page cache | 5.4-6.0 s |
| GPU memory | 14.3 GB |

The batched-prefill switch for Q2_K is opt-in: it runs the expert-grouped Q2_K
kernels and is ~5.5x faster, but on `qwen4exp` the batched graph's PLE/HC state
still drifts from the decode path (logits differ noticeably from the
decode-equivalent sequential prefill), so the default stays with the sequential
path until that parity is fixed.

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
