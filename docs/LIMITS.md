# Limits and known gaps

Honest list of what is not there yet. It is smaller than it used to be, but it
is not empty.

## Performance

| Area | State | Detail |
|---|---|---|
| Decode | at the memory limit | 41.4-45.0 ms/token on Qwen4 where the floor is 34.78 ms |
| MoE decode | 45.7 GB/s vs 73.2 GB/s probe | the shader is ALU/latency-bound; layout work is done |
| Prefill | **~2x behind** | the largest structural gap; compute-bound, current focus |
| Long context | memory-bound | KV + SSM state grow linearly; 16k is measured, more fits as VRAM allows |
| Dense models | memory limit | an 8B dense at 10.5 t/s is 57 GB/s, which is the hardware |

## Features

- **AMD Vulkan only.** NVIDIA and Intel are not a target; a ROCm/HIP backend for
  Instinct is planned. macOS/Metal is planned but conditional on hardware for
  validation.
- **GGUF only.** No safetensors, no ONNX, no PyTorch checkpoints.
- **No built-in model downloader.** The engine is a runtime; you bring the file.
- **MTP needs a `nextn` block** in the model file. Files without it decode
  normally and log one line.
- **Qwen4 needs its PLE table.** A file that carries
  `per_layer_token_embd.weight` loads on its own; the split GGUFs keep it in the
  separate engram file and fail to load without `--ple`.
- **Premade chat templates** cover the supported families; an unknown template
  falls back to plain role formatting rather than failing.
- **Tool calling** is implemented for the OpenAI shape; a model that does not
  emit the format will not produce calls.

## Known rough edges

- Granite prefill runs well below the compute ceiling - the
  dense path for that architecture has not been tuned yet.
- The first start after a model change re-packs the file (one-time, ~1 minute
  per 15 GB); there is no incremental repack.
- Context beyond 32k is untested on the integrated GPU; the memory budget is the
  limit, not the graph.
- Prefill memory peaks scale with the chunk size; on a 16 GB shared heap a very
  long prompt can force a smaller chunk (logged).

## What this engine is not

- Not a wrapper around another runtime: there is no llama.cpp, ggml, ROCm or
  CUDA underneath. The kernels are this repository's.
- Not a training or fine-tuning tool.
- Not a multi-GPU distributed runtime.

If something on this page blocks you, write to **info@forcecode.sk** with the
model, the command and what you expected - that is how the list above shrinks.
