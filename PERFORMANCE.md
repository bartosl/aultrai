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
