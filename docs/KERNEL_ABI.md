# Kernel ABI (C++ to GLSL)

This is the contract for anyone writing or calling a compute kernel. Everything
below is verified against `src/vk/vk_ctx.cpp`, `src/model.cpp` and
`src/vk/kernels/*.comp`, not against generic Vulkan documentation.

## 1. One descriptor set, 32 bindings

The engine has a single descriptor set (`vk.ds`), bound once at load time
(`bind_all`). Shaders use fixed `layout(binding = N)`.

| binding | buffer | type | contents |
|---:|---|---|---|
| 0 | `wq_` | `uvec4[]` | weights, chunk 0 (first 2 GiB) |
| 1 | `ws_` | `float16_t[]` | weight scales (Q8_0: 1 per 32, Q6_K: 1 per 256) |
| 2 | `wf_` | `float[]` | f32 parameters: rmsnorm, q/k norm, invfreq, SSM, MTP |
| 3 | `act_` | `float[]` | activations (the whole arena) |
| 4 | `aq_` | `uvec4[]` | quantized activation (int8, 16 values per uvec4) |
| 5 | `asc_` | `float16_t[]` | activation scales (1 per 32 values) |
| 6 | `dyn_` | `uint[]` | runtime parameters (see below) |
| 7 | `kc_` | `uint[]` | KV cache, K |
| 8 | `vc_` | `uint[]` | KV cache, V |
| 9..23 | `wqx_[0..14]` | `uvec4[]` | weights, chunks 1..15 (2 GiB each) |
| 24 | `asum_` | `int[]` | block sums of activations (Q4_K path) |
| 25 | `ssm_state_` | `uint[]` | recurrent state (hybrid models) |
| 26 | `ssm_conv_` | `uint[]` | convolution state (hybrid models) |
| 27 | `iq3_grid_` | `uint[]` | IQ3_S grid table |
| 28 | `iq3xxs_tbl_` | `uint[]` | IQ3_XXS table |
| 29..31 | `dyn_` | - | unused padding to keep the layout stable |

**Weight chunking:** `kWqChunks = 16`, `kWqChunkBytes = 1 << 31` (2 GiB,
because `maxMemoryAllocationSize` can be 2 GB). A shader address is a `uint off`
in **uvec4 units**; the chunk is `off >> 27`. This is why many kernels contain a
15-way `if` chain inside `wq_load`.

## 2. Push constants: 8 uints, several layouts

Every kernel receives 32 bytes of push constants and reads them as
`pc.u[0..7]`. The meaning of the fields depends on the kernel family:

| layout | kernels | example |
|---|---:|---|
| `wq_off, out_off, cols, rows, ostride, _a` | 21 | `gemm_q4k`, `gemm_*_n2` |
| `wq_off, out_off, cols, rows, accumulate, _a` | 12 | `gemv_q4k`, `gemv_iq2s` |
| `wq_off, ws_off, cols, out_off, rows, accumulate, nslot, stride` | 4 | `gemv_q6k_moe`, `gemv_q8_moe` |
| `wq_off, _ws, cols, out_off, rows, accumulate, nslot, stride` | 2 | `gemv_q4k_moe` |
| `wq_off, ws_off, aq_off, asc_off, cols, out_off, rows, accumulate` | 1 | `gemv_q8_0` |
| `wq_off, out_off, cols, rows, accumulate, ws_off, _b` | 1 | `gemv_q6k` |
| `wq_off, ws_off, out_off, aq_off, asc_off, cols, rows, ostride` | 2 | `gemm_q8_0` |

This is the most error-prone part of the ABI. A swapped field compiles fine and
produces garbage tokens. When adding a kernel, copy the layout from an existing
kernel of the same family and assert the host-side packing in a unit test.

### Field meanings

| field | unit | meaning |
|---|---|---|
| `wq_off` | uvec4 | offset of the first weight block (before chunking) |
| `ws_off` | f16 | offset into `ws_` when scales live outside the block |
| `aq_off` | uvec4 | offset of the quantized activation (int8) |
| `asc_off` | f16 | offset of activation scales |
| `cols` | values | K (matrix width); multiple of 256 for native formats |
| `rows` | values | N (output rows); sometimes `rows * n_expert` |
| `out_off` | float | output offset in `act_` |
| `ostride` | float | output row stride (batch) |
| `accumulate` | bitmask | see flags below |
| `nslot`, `stride` | count / uvec4 | MoE active experts and expert stride |

## 3. Grid and workgroup assumptions

| item | value |
|---|---|
| subgroup size | 64 (RDNA), detected at startup |
| workgroup | 256 = 4 waves |
| GEMV grid | `(rows + 3) / 4` (one wave per output row) |
| GEMM grid | `(rows + 7) / 8` (8 rows per workgroup, M in `dyn[4]`) |
| MoE batch grid | `(M, (rows + 3) / 4)`, x = token, y = row |
| `cols` for GEMV | multiple of 1024 (Q8_0) / 2048 (Q4_K) |

Always bounds-check `cols`: a kernel without a guard can read the next expert's
data when `cols` is smaller than the tile.

## 4. Quantized formats

`fmt` selects the pipeline and describes the block layout. The source of truth
is three functions in `src/model/quant.cpp`:

```
native_row_bytes(type)   // bytes per 256 values after repack
native_fmt_of(type)      // GGML type -> fmt id
fmt_row_uvec(fmt)        // uvec4 per block (offsets in tests)
```

| type | name | fmt | block before | block after | scales |
|---|---|---:|---:|---:|---|
| 12 | Q4_K | 1 | 144 | 144 | in block |
| 13 | Q5_K | 2 | 176 | 176 | in block |
| 14 | Q6_K | 4 | 210 | 208 | outside (f16 in `ws_`) |
| 8 | Q8_0 | 8 | 34 | 32 | outside |
| 16..23 | IQ2/IQ3/IQ4 | varies | - | padded to 16 B | varies |

## 5. Rules for new kernels

1. Copy the push-constant layout from the closest existing kernel.
2. Bounds-check every index derived from `cols`/`rows`.
3. Use the `wq_load` helper for chunked weight access; never assume chunk 0.
4. Add the shader to `src/vk/kernels/`; `build.bat` embeds all `*.comp`.
5. Add a case to `tests/vk` (GEMM/attention/SSM/elementwise).
6. Verify with `aultrai.exe --selftest --model <file>` and
   `--test-prefill` (batched prefill must match token-by-token output).
