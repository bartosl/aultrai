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
| `muse-glimmer` | Muse Glimmer 30B | 52 dense layers, 32 Q / 2 KV, SWA 2048 + global NoPE / NORM RoPE, QK-norm, gated attention, sandwich norms, logit scale + softcap 20, DFlash draft |
| `gemma4` | Gemma 4 26B-A4B | 30 layers, 25 SWA (8 KV, hd 256, theta 1e4, window 1024) + 5 full (2 KV, hd 512, theta 1e6, proportional RoPE), QK-norm + weightless V norm, shared dense GELU MLP + 128-expert top-8 GELU MoE per layer, F32 router with expert scales, layer output scales, logit softcap 30, SPM-style `gemma4` BPE |
| `inkling2_loop` | Inkling-2 Mini | 24 layers in 4 blocks with a loop core, 128 experts top-8 |
| `lfm2`, `lfm2moe` | LFM2 / LFM2.5 | short-convolution layers next to attention; `lfm2moe` adds sigmoid-routed experts (`lfm2` is the same stack with a dense FFN everywhere) |
| `flint` | Flint family | gated attention, learned sinks, relative bias, NoPE layers |
| `granite` | Granite | explicit attention scale, embedding/residual/logit scales, no QK norm |
| `llama` | Llama 3.x-style dense, DeepSeek-R1 distills on Llama, MiniCPM5 2B dense | plain dense transformer, all dimensions KV-driven; loads only with a known tokenizer pre (`llama-bpe` / `llama3` / `llama-v3` or `minicpm5`) |
| `qwen2` | Qwen2 / Qwen2.5 dense, R1 distills on Qwen2 | GQA, RoPE, learned Q/K/V biases added by the `bias_add` kernel, no QK norm; the R1 distill chat template is detected from the file's own template |
| `deepseek41` | DeepSeek-V4.1-Flash (GSQ-RCO, IQ2/IQ4) | multi-head latent attention (q_lora 1280, o_lora 8x1024), CSA2 sliding window + compressed KV shared by `kv_source` layers, hyper-connections (4 streams, Sinkhorn), 192-expert MoE streamed from disk, Engram n-gram table in a separate shard, untied head; text only |
| `hy_v3` | Hy-MT3-30B-A3B | 48 full-attention GQA layers (32 Q / 4 KV heads, head dim 128, per-head QK RMSNorm, NeoX RoPE theta 11,158,840), block 0 dense + 47 MoE layers: 128 experts top-8 with a sigmoid router and selection bias (F32 router, weights renormalised then x 2.826) plus one ungated shared expert; IQ2_S / Q4_K / IQ3_S experts. `Hy-MT3-30B-A3B-IQ2.gguf` runs at ctx 2048-4096 from the file-backed weight cache |

A `llama` file is mapped to an internal dense row by its tokenizer:
`minicpm5` goes to the MiniCPM5 dense row, the llama3 BPE family to the generic
llama dense row. The file's own architecture prefix is still used for every
metadata read (`llama.block_count`, `qwen2.attention.head_count`, ...), so the
dimensions come from the GGUF and not from the row name.

An unsupported architecture fails at load with the list of what is supported;
it never falls back silently.

## What does not load

| Architecture | Why |
|---|---|
| `llama` with sliding-window attention (Mistral-style) | there is no sliding-window path in the dense llama graph; the loader and the model card both say so |
| `llama` with an unknown tokenizer pre | support is gated on a known dense tokenizer; a legacy sentencepiece or unknown pre stays unsupported until a sample file shows up |
| `qwen2moe` | no sample file on disk, so no row and no claim |
| `llama4` | no sample file on disk |
| `deepseek2` | no sample file on disk |
| `deepseek4` | no sample file on disk |
| `glm4moe` | no sample file on disk |

These are architecture-level answers, not a promise about a specific file: a
file that carries tensors the graph cannot run is refused with a message
naming the tensor, even when its architecture key is supported.

## Small-model verification (2026-12-16)

The smallest available GGUF of each family (and 2-4B variants where they exist)
was downloaded and smoke-tested; the full table, failures and known issues are
in [SMALL-MODELS.md](SMALL-MODELS.md). Summary: Qwen3.5, Qwen3, Qwen2.5
(including the Q5_0/Q5_1 quants), Llama 3.2, MiniCPM5-2B, the R1 distills,
Granite 4.0 (micro and 1B), Qwen4-35B-A3B and both LFM2.5 sizes (dense 1.2B and
8B-A1B MoE) pass. The LFM2.5-8B-A1B MoE raw path was fixed by guarding the
wide-row Q4_K down arm to the 512-multiple K it actually supports (it silently
wrote nothing at K=1792) and by starting raw LFM2 prompts with BOS.

## Load-time checks

The model picker and the loader share one gate
(`engine_supports_arch(arch, pre)`), so a card can never say "supported" while
the loader refuses the file. Behind the architecture gate:

- `head_dim` must be 128 or 256. When a file omits `attention.key_length` it is
  derived from the first block's `attn_q` rows.
- `qwen2` needs all three of `attn_q.bias`, `attn_k.bias`, `attn_v.bias` on
  every layer (a missing one would silently change every logit). MoE tensors,
  a sliding window, an MTP block, q/k norm tensors and gated attention are
  refused on this row.
- Dense `llama` files with MoE or gated-attention tensors are refused instead
  of silently ignoring them.
- The required tensor set (`attn_*`, `ffn_*`, `output.weight`, ...) is checked
  by the picker too, so most refusals appear on the model card before a load
  is attempted.

## Quantization formats

| Group | Types |
|---|---|
| K-quants | Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0 |
| I-quants | IQ1_M, IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL |

What is stored in the engine's cache is not always what is in the GGUF: dense
tensors that have no fast GEMV path are expanded to Q8_0 at repack time, and
IQ3 expert tensors are stored as compact 96-byte records with a side stream.
For Qwen4 the dense IQ4_XS stays native because decode dominates. Muse Glimmer
keeps its dense Q6_K layout native and packs IQ2_XXS at a compact 66 B per
block (7961 MB + 161 MB cache for the 30B IQ2_XXS file). The choice is per
tensor and is logged.

**Recommended for large MoE models:** for the best size-to-performance ratio we
recommend quantizations from [ISTA-DASLab](https://huggingface.co/ISTA-DASLab)
(GSQ-RCO). They are tested and keep high accuracy even at extremely low bit
depths - which is exactly what matters when the weights stream from disk.

## Per-model extras

| Flag / file | Applies to | What it does |
|---|---|---|
| `--ple <gguf>` | Qwen4 | n-gram / PLE lookup table; one row is read per token. A file that carries `per_layer_token_embd.weight` needs nothing; the split Qwen4 GGUFs keep it in the separate engram file and fail to load without `--ple` |
| MTP (automatic) | files with a `nextn` block (Qwen4) | speculative decoding, on by default; `--no-mtp` disables, `--mtp-n 1` is the recommended depth |
| `--draft <gguf>` | MiniCPM5, Muse Glimmer | optional draft: MiniCPM5 DSpark (~0.8 GB) or Muse DFlash Q4_0 (1.34 GiB, auto k=4 / M=5 verify); a compatible draft next to the model is auto-discovered, `AULTRAI_DSPARK=0` disables speculation |
| `--ctx N` | all | context length; memory grows linearly (KV + SSM state) |
| `--stream-weights` | any model larger than VRAM | keep the weight blob on disk and read it through the GPU; required for the 17.3 GiB Gemma 4 Q4_K_M pack on the 16 GB iGPU test box |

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
| MiniCPM5 DSpark draft | `minicpm5-dspark-draft.gguf` | 0.8 GB |
| Muse Glimmer 30B | `Muse-Glimmer-30B-IQ2_XXS.gguf` | 8.4 GB |
| Muse DFlash draft | `dflash-Muse-Glimmer-30B-Q4_0.gguf` | 1.34 GiB |

GGUF sources (pick any quantization you like):

- Muse Glimmer 30B + DFlash + mmproj: <https://huggingface.co/bartowski/Muse-Glimmer-30B-GGUF>
- MiniCPM5-15B-A2.5B: <https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF> and DSpark: <https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF>
- Qwen4-35B-A3B GSQ-RCO: <https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF> and engram/mmproj: <https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF>
- DeepSeek-V4.1-Flash: <https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF> and <https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF>
