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
  normally and log one line. DSpark/DFlash drafts are optional and auto-discovered
  next to the model; a missing or incompatible draft only skips speculation.
- **Qwen4 needs its PLE table.** A file that carries
  `per_layer_token_embd.weight` loads on its own; the split GGUFs keep it in the
  separate engram file and fail to load without `--ple`.
- **Premade chat templates** cover the supported families; an unknown template
  falls back to plain role formatting rather than failing.
- **Architecture coverage is sample-based.** Dense `llama` files load only with
  a known tokenizer pre (`llama-bpe` / `llama3` / `llama-v3`, `minicpm5`), and
  sliding-window llama files (Mistral-style) are refused: the dense llama graph
  has no SWA path. `qwen2moe`, `llama4`, `deepseek2`, `deepseek4` and `glm4moe`
  are not supported - no sample file is on disk for them. DeepSeek-V4.1-Flash
  (`deepseek41`) is supported separately and validated with the IQ2_XXS file on
  disk. Details and reasons: [MODELS.md](MODELS.md).
- **The newer dense rows are verified on a few files, not a matrix.** `llama`
  and `qwen2` support was built against the sample GGUFs on disk; other model
  sizes, quantization mixes and long contexts are unverified.
- **Tool calling depends on the model.** The engine parses and executes the
  formats it knows (XML and bare/fenced JSON calls), but some small models and
  distills are weak at producing a valid call at all, and the R1 distills are
  not tool-trained. Thinking can also hurt tool calling on some models: the
  reasoning block can consume the answer budget or derail the call format, so
  turn thinking off for tool-heavy turns when that happens.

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

- Not a wrapper around another runtime: there is no third-party inference
  library underneath. The kernels are this repository's.
- Not a training or fine-tuning tool.
- Not a multi-GPU distributed runtime.

If something on this page blocks you, write to **info@forcecode.sk** with the
model, the command and what you expected - that is how the list above shrinks.
