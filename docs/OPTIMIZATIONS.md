# Performance notes

This page records where time goes and which techniques are already in the
engine. Treat it as a map, not a promise.

## Measured hotspots

On the reference machine (Ryzen 9 7940HS, Radeon 780M, 48 GB DDR5):

| Path | Observation |
|---|---|
| Dense prefill | attention dominates; with attention disabled the rest of the graph runs several times faster |
| Hybrid/MoE prefill | routed FFN (expert GEMV/GEMM) dominates, followed by the SSM branch |
| Decode | bandwidth-bound on the unified memory; KV reads grow with context |
| Cold start | repack + quantization of weights is the largest part, not shader compilation |
| Disk streaming | first pass and cache misses dominate; steady state depends on page-cache hit rate |

## Techniques in use

- **Weight chunking.** Weights live in 2 GiB buffers (`kWqChunks = 16`), indexed
  by a uvec4 offset with `chunk = off >> 27`. This works around the 2 GB
  `maxMemoryAllocationSize` limit.
- **Native quantized GEMM/GEMV.** Q4_K/Q5_K/Q6_K and IQ formats have dedicated
  kernels instead of dequantizing to F16 first.
- **Per-format expert kernels.** Q4_K, Q5_K and Q6_K experts use their own
  batched MoE GEMV/GEMM shaders, so mixed-precision checkpoints stay native.
- **Cooperative matrices.** F16 GEMM uses `VK_KHR_cooperative_matrix` where the
  device reports it.
- **DP4A.** Integer dot product for int8 activations on devices that accelerate
  it.
- **Fused attention.** The prefill attention kernel (`attn_prefill2.comp`) uses
  online softmax with no shared-memory scores buffer; it is the default path
  for supported head dims/groups.
- **Fused SSM blocks.** Scan/normalization/convolution are separate small
  kernels where fusion did not pay off; the scan is tiled by head groups.
- **Per-layer GPU/CPU split.** Layers that fit run on Vulkan; the rest use
  AVX-512 VNNI CPU kernels.
- **Disk-streamed weights.** See [BIG_MODELS.md](BIG_MODELS.md).

## How to measure

```bat
aultrai.exe --bench-prefill --pp 512 --runs 3 --model model.gguf
aultrai.exe --profile --model model.gguf --gen "hello"
```

`--profile` prints per-dispatch times for one layer; use it before changing a
kernel. For correctness, always pair a benchmark with:

```bat
aultrai.exe --test-prefill "some text" --model model.gguf
```

## Rules for optimization work

1. Measure first; keep the command and the model in the PR description.
2. One change per commit; report before/after in tokens/s or ms/layer.
3. Never trade correctness for speed silently — `--test-prefill` must stay at
   zero divergence (or the documented floating-point tolerance).
4. Prefer removing work (fewer passes, fewer bytes) over micro-tuning a shader.
5. Keep the CPU fallback working; not every machine has the same Vulkan
   features.
