# Adding a model architecture

The goal is to support a new model family without changing the engine. Today
that means touching a handful of places; the long-term design is one file per
architecture.

## Declare the architecture

Architectures are described by one row in `src/model/config.cpp`:

```cpp
static const ArchDesc kArchs[] = {
    {"qwen3",     false, false, false},
    {"qwen35",    true,  false, false},
    {"qwen3moe",  false, true,  false},
    {"qwen3next", true,  true,  true},
    // ...
};
```

From this row the engine derives capabilities:

| capability | enables |
|---|---|
| hybrid (`true`) | SSM metadata, `split_qg`, `attn_gate`, SSM kernels, `post_attention_norm`, partial RoPE |
| MoE (`true`) | `expert_*` metadata, router, packed expert tensors |
| shared expert (`true`) | `ffn_*_shexp`, sigmoid gate |

If the architecture string is unknown, loading fails with a clear list of
supported names.

## Touch points

| # | Where | What |
|---:|---|---|
| 1 | `load_config()` | accept `arch_`, read metadata with defaults |
| 2 | `load_config()` | layer kinds (attention vs SSM), `n_layers` (MTP) |
| 3 | `src/model.h` | new `Cfg`/`Layer` fields, formats, dims |
| 4 | `alloc_buffers()` | new activation regions and sizes |
| 5 | `repack_weights()` | tensor names, formats, special cases |
| 6 | `create_pipelines()` | kernels the architecture needs |
| 7 | `build_graph()` | decode graph (attention + FFN) |
| 8 | `build_prefill_graph()` | batched prefill graph (same logic again) |
| 9 | `prefill()` / `run_token()` | hooks (MTP, recurrent state) |
| 10 | `src/tokenizer.cpp` | chat template |
| 11 | `selftest_full_tensor()` | tensor mapping for verification |
| 12 | `src/main.cpp` | optional CLI switch |

The biggest risk is **#7 vs #8**: two independent implementations of the same
graph. A missing op in one path shows up as a prefill/decode mismatch. Keep them
in sync, and make `--test-prefill` part of every change.

## Practical recipe

1. Copy the closest existing architecture (dense or MoE/hybrid).
2. Add the `kArchs` row and read the metadata in `load_config()`.
3. Map tensor names in `repack_weights()`; run `--info` to confirm the mapping
   before allocating weights.
4. Implement decode and prefill graphs with shared helpers where possible.
5. Add the chat template.
6. Verify:
   ```bat
   aultrai.exe --info --model new.gguf
   aultrai.exe --selftest --model new.gguf
   aultrai.exe --test-prefill "hello" --model new.gguf
   ```
7. Benchmark before/after and add a note to the PR.

## Long-term refactor

The target shape is a `ModelArch` interface with `name()`, `caps()`,
`load()`, `build_layer()` and `chat_template()`. Until then, keep new code in
the existing graph functions and avoid adding another architecture-specific
`if` branch to shared code.
