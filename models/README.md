# Models

Models are not included in this repository. Use any GGUF v3 file supported by
the engine (see the architecture list in the main README) and pass it with
`--model`.

```bat
aultrai.exe --info --model C:\models\Qwen3-8B-Q4_K_M.gguf
aultrai.exe --serve --port 8080 --model C:\models\Qwen3-8B-Q4_K_M.gguf
```

Tested families:

| Family | GGUF `general.architecture` | Notes |
|---|---|---|
| Qwen3 dense | `qwen3` | full attention, GQA |
| Qwen3 MoE | `qwen3moe` | routed experts |
| Qwen3-Next | `qwen3next` | hybrid SSM + attention, shared expert |
| Qwen3.5 | `qwen35` | SSM layers; partial support (see docs) |
| Qwen3.5 MoE | `qwen35moe` | hybrid, separate alpha/beta |
| Qwen3.8-Flash-Next / Qwen4-35B-A3B (Qwen4-class) | `qwen4exp` | hybrid GDN + attention, hyper-connections, PLE n-gram embeddings, 256-expert MoE; MTP/1M context not claimed |
| LFM2.5 | `lfm2moe` | shortconv + attention, sigmoid router |
| Flint / Ornith-like | `flint` | dense + MoE, 256 experts |
| Inkling 2 Mini | `inkling2_loop` | 24 layers (20 SWA + 4 full), 128 experts top-8, 3-pass loop (6..18 ×3), 48 KV/conv slots. M1 is validated against a q8 reference; exact f16/f32 parity is Planned (M2 INK-061) |

Quantization: Q8_0, Q4_K, Q5_K, Q6_K, IQ1/IQ2/IQ3 variants (native kernels), F16.

**Qwen4-35B-A3B (`qwen4exp`) - official GSQ-RCO GGUF:**
[ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)
(split GGUFs; IQ2_S ~12.5 GB, IQ3_XXS ~14.5 GB). The n-gram/PLE shard is
separate: pass it with `--ple` (or pick it in the Load dialog). Choose a quant
that fits your AMD VRAM/RAM; MTP is on by default and 1M context is not claimed.

If a model fails to load, run `--info` first; it prints architecture, layers,
head dims and quantization before allocating weights.
