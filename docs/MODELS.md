# Supported models

The engine reads **GGUF** files and runs the forward pass with its own kernels.
Quantization is per tensor, so a single model can mix Q4_K, IQ4_XS, Q6_K and
IQ2/IQ3 experts - that is the normal case for the larger files.

## Architectures

| Architecture key | Models | Notable features |
|---|---|---|
| `qwen4exp` | Qwen4-35B-A3B | hyper-connections (4 streams), PLE / n-gram table (`--ple`), MTP block, split-K + split-M attention |
| `qwen3` | Qwen3 dense | GQA, RoPE, QK norm |
| `qwen3moe` | Qwen3-MoE | routed experts + shared expert |
| `qwen3next` | Qwen3-Next | hybrid SSM + full attention, shared expert |
| `qwen35`, `qwen35moe` | Qwen3.5 | gated delta-net SSM, partial RoPE, sliding attention |
| `minicpm5_moe` | MiniCPM5-15B-A2.5B | 1 dense lead layer + 27 MoE layers, F32 router, DSpark draft file |
| `inkling2_loop` | Inkling-2 Mini | 24 layers in 4 blocks with a loop core, 128 experts top-8 |
| `lfm2moe` | LFM2 | short-convolution layers next to attention |
| `flint` | Flint family | gated attention, learned sinks, relative bias, NoPE layers |
| `granite` | Granite | explicit attention scale, embedding/residual/logit scales, no QK norm |

An unsupported architecture fails at load with the list of what is supported;
it never falls back silently.

## Quantization formats

| Group | Types |
|---|---|
| K-quants | Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0 |
| I-quants | IQ1_M, IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL |

What is stored in the engine's cache is not always what is in the GGUF: dense
tensors that have no fast GEMV path are expanded to Q8_0 at repack time, and
IQ3 expert tensors are stored as compact 96-byte records with a side stream.
For Qwen4 the dense IQ4_XS stays native because decode dominates. The choice is
per tensor and is logged.

## Per-model extras

| Flag / file | Applies to | What it does |
|---|---|---|
| `--ple <gguf>` | Qwen4 | n-gram / PLE lookup table; one row is read per token. A file that carries `per_layer_token_embd.weight` needs nothing; the split Qwen4 GGUFs keep it in the separate engram file and fail to load without `--ple` |
| MTP (automatic) | files with a `nextn` block (Qwen4) | speculative decoding, on by default; `--no-mtp` disables, `--mtp-n 1` is the recommended depth |
| `--draft <gguf>` | MiniCPM5 | DSpark draft model, ~0.8 GB; measured 56 t/s vs 34.6 plain |
| `--ctx N` | all | context length; memory grows linearly (KV + SSM state) |
| `--stream-weights` | any model larger than VRAM | keep the weight blob on disk and read it through the GPU |

## Model files

No model is included. Bring your own GGUF. A split GGUF is fine: pass the first
shard as `--model` and an external table (Qwen4 PLE) as `--ple`; the loaders
follow the shard list in the header.

Sizes used in the measurements on [BENCHMARKS.md](BENCHMARKS.md):

| Model | File | Size |
|---|---|---:|
| Qwen4-35B-A3B | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` | 15.5 GB |
| Qwen4 n-gram table | `Qwen4-35B-A3B-engram-IQ4_NL.gguf` | 11.5 GB |
| MiniCPM5-15B-A2.5B | `minicpm5-15b-a2.5b-q4_k_m.gguf` | 9.1 GB |
