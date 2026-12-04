# Testing

There is no model in this repository, so every model-level test takes a GGUF
file explicitly.

## 1. Model inspection

```bat
aultrai.exe --info --model model.gguf
```

Prints the parsed architecture, layer kinds, head dimensions, RoPE settings and
quantization before any weights are allocated. Run this first when adding a
model.

## 2. Kernel self-test

```bat
aultrai.exe --selftest --model model.gguf
```

Checks host and GPU kernels against CPU references on real tensors:

- native GEMV/GEMM for the model's quantization,
- embedding lookup and LM head,
- RoPE (full and partial),
- RMSNorm and elementwise paths,
- architecture-specific paths (MoE routing, SSM) when present.

Output is `OK` / `MISMATCH` per check. A mismatch is a real failure; do not
ignore it because a model still produces plausible text.

## 3. Prefill parity

```bat
aultrai.exe --test-prefill "some text" --model model.gguf
```

Runs the batched prefill path and the token-by-token path on the same prompt and
compares the logits. The expected result is `max |d| = 0` (or within floating
point noise for kernels that intentionally reassociate). This catches the most
common class of bugs: an operation present in decode but missing in prefill.

## 4. Vulkan harness

```bat
tests\vk\build_vk.bat
build\vk\vk_main.exe
```

The harness creates its own small Vulkan context and exercises GEMM, attention,
SSM and elementwise kernels in isolation. Use it when writing a shader instead
of loading a 20 GB model for every iteration.

## 5. API smoke test

```bash
curl http://127.0.0.1:8080/v1/models
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "content-type: application/json" \
  -d '{"model":"aultrai","messages":[{"role":"user","content":"hello"}],
       "max_tokens":16}'
```

Also check streaming (`"stream": true`) and that `usage` is present.

## Checklist before a PR

- [ ] `build.bat` prints `OK`
- [ ] `--selftest` passes on at least one model
- [ ] `--test-prefill` reports no divergence
- [ ] `tests/vk` passes for touched kernels
- [ ] before/after numbers for any performance change
- [ ] no models, binaries or local paths committed
