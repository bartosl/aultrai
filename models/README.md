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
| LFM2.5 | `lfm2moe` | shortconv + attention, sigmoid router |
| Flint / Ornith-like | `flint` | dense + MoE, 256 experts |

Quantization: Q8_0, Q4_K, Q6_K, IQ1/IQ2 variants (native kernels), F16.
Q5_K files are currently experimental and not validated — prefer Q4_K or Q6_K.
If a model fails to load, run `--info` first; it prints architecture, layers,
head dims and quantization before allocating weights.
