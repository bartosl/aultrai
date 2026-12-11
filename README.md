<p align="center">
  <img src="banner.svg" alt="Aultrai Engine" width="860">
</p>

<p align="center">
  <img alt="platform" src="https://img.shields.io/badge/platform-cross--platform-0078D4?style=flat-square">
  <img alt="vulkan" src="https://img.shields.io/badge/Vulkan-1.4%2B-AC162C?style=flat-square">
  <img alt="c++" src="https://img.shields.io/badge/C%2B%2B-20-00599C?style=flat-square">
  <img alt="license" src="https://img.shields.io/badge/license-MIT-2ea44f?style=flat-square">
</p>

<p align="center"><sub>Built by <a href="https://forcecode.sk"><b>FORCECODE</b></a> - forcecode.sk</sub></p>

# Aultrai Engine

**One native executable that runs LLMs on your own GPU and is tuned to the
hardware's memory-bandwidth ceiling.** No Python, no framework, no inference
library underneath: the graph, the kernels, the quantization formats and the
memory layout are all part of this engine.

It is built for the case where the model is bigger than the VRAM: weights can
stay on disk and stream through the GPU, layers can be split between GPU and
CPU, and a 35B model runs on an **integrated Radeon 780M**.

<p align="center">
  <img src="docs/webui.png" alt="Web UI" width="820">
</p>

## Download

| File | What it is |
|---|---|
| **[`aultrai.exe`](https://github.com/bartosl/aultrai/raw/release/aultrai.exe)** | the whole engine - shaders and web UI are embedded |
| [`vulkan-1-fallback.dll`](https://github.com/bartosl/aultrai/raw/release/vulkan-1-fallback.dll) | optional loader for a machine with no Vulkan loader; rename to `vulkan-1.dll` only in that case (unmodified Khronos loader, Apache-2.0) |
| `SHA256SUMS.txt`, `VERSION.txt` | checksum and build identity |

The binary is rebuilt **once a night** (03:00 UTC) and force-pushed to the
[`release` branch](https://github.com/bartosl/aultrai/tree/release); the same
files are attached to the rolling [Releases](https://github.com/bartosl/aultrai/releases)
entry. `aultrai.exe --version` prints version, build number and build time.

```bat
aultrai.exe --serve --model C:\models\your-model.gguf
:: UI: http://127.0.0.1:8080/    API: http://127.0.0.1:8080/v1
```

**One file, double-click, and the UI opens** - chat, model settings, server
status and an OpenAI-compatible API. No install step, no runtime folder, no
DLLs beyond the Vulkan driver you already have.

<p align="center">
  <img src="docs/ui-game.png" alt="Building a game through the UI" width="820"><br>
  <sub>A small 3D browser game written and iterated entirely through the built-in UI.</sub>
</p>

## Decode numbers

One **AMD Radeon 780M** (12 CU, integrated, 64 GB DDR5 shared, Windows 11,
Vulkan 1.4.359), stock clocks, warm, no other GPU work. Long runs, not 64-token
sprints. Exact commands on [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

| Model | Size | Decode | Notes |
|---|---:|---:|---|
| Qwen4-35B-A3B, IQ3_XXS | 15.5 GB | **24.13 t/s** | spec decoding (MTP), 77.8 % acceptance |
| Qwen4-35B-A3B, plain | 15.5 GB | **22.20 t/s** | 666-token prompt, ctx 4096, temp 0 |
| MiniCPM5-15B-A2.5B, Q4_K_M | 9.1 GB | **34.6 t/s** | 56.3 t/s with the optional draft |
| TwIL-8B, Q4_K_M (dense) | 5.0 GB | **10.5 t/s** | 4k context, at the bandwidth limit |
| Qwen3-0.6B, Q8_0 | 0.6 GB | 66 t/s | |

## Why it is fast: the hardware limit is the design target

Decode of a 35B-A3B model reads **2,434.8 MB of weights per generated token**
(measured profile, 40 layers + head). The measured streaming ceiling of this
iGPU is **70.17 GB/s** (16 B/lane, fully linear). That puts a hard floor of
**34.78 ms/token** - and the engine is at **41.4-45.0 ms**, i.e. within ~20 % of
physics, not 2-3x away.

```mermaid
flowchart LR
  A["GGUF weights\n(disk / RAM)"] --> B["Repack\nSoA + compact expert records"]
  B --> C["Weight blob\n13-16 GB, page-cache backed"]
  C --> D["Vulkan compute graph\n749-1194 dispatches per token"]
  D --> E["Token"]
  D -.->|"every token reads\n2.4 GB"| C
  style A fill:#0f172a,stroke:#38bdf8,color:#e2e8f0
  style B fill:#0f172a,stroke:#38bdf8,color:#e2e8f0
  style C fill:#0f172a,stroke:#38bdf8,color:#e2e8f0
  style D fill:#0f172a,stroke:#38bdf8,color:#e2e8f0
  style E fill:#0f172a,stroke:#22c55e,color:#e2e8f0
```

| Budget item | Bytes per token | Limit |
|---|---:|---|
| MoE experts (top-8 of 256 x 40 layers) | 450.4 MB | 45.7 GB/s measured |
| Dense projections (qkv, ssm, wo) | 781.0 MB | 53-69 GB/s |
| Output head (Q6_K) | 413.2 MB | 68 GB/s |
| Attention KV + SSM state | 217.6 MB | - |
| **Total** | **2,434.8 MB** | **70.17 GB/s measured peak** |

That is why the work in this repository is not "port another runtime": it is
kernel by kernel, byte by byte, closing the distance to the memory controller.
The full analysis is in [docs/HARDWARE.md](docs/HARDWARE.md).

## What it runs

| Family | Architectures | Status |
|---|---|---|
| Qwen4 / Qwen3.8-Flash-Next | `qwen4exp` | native, MTP, PLE/ngram, IQ2/IQ3/IQ4 |
| Qwen3 / Qwen3-MoE / Qwen3-Next | `qwen3`, `qwen3moe`, `qwen3next` | native |
| Qwen3.5 (hybrid SSM) | `qwen35`, `qwen35moe` | native, full + sliding attention |
| MiniCPM5 | `minicpm5_moe` | native, DSpark draft |
| Inkling-2 Mini | `inkling2_loop` | native, 128 experts |
| LFM2 / Flint / Granite | `lfm2moe`, `flint`, `granite` | native |
| **Quantization** | Q4_K, Q5_K, Q6_K, Q8_0, Q2_K-Q3_K, IQ1_M/S, IQ2_XXS/XS/S, IQ3_XXS/S, IQ4_XS/NL | mixed formats per tensor are fine |

GGUF only. No model files are bundled - the engine is a runtime, not a
downloader. Details: [docs/MODELS.md](docs/MODELS.md).

## Documentation

| Page | What is in it |
|---|---|
| [docs/INSTALL.md](docs/INSTALL.md) | download, verify, first run, build from source |
| [docs/MODELS.md](docs/MODELS.md) | supported architectures, formats, what each needs |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | every measured number with command, ctx, build, date |
| [docs/HARDWARE.md](docs/HARDWARE.md) | the bandwidth model and where the remaining time goes |
| [docs/UI.md](docs/UI.md) | web UI, HTTP API, screenshots |
| [docs/LIMITS.md](docs/LIMITS.md) | what is not supported, and the known gaps |
| [VALIDATION.md](VALIDATION.md) | model files, setup, reference runs |
| [PERFORMANCE.md](PERFORMANCE.md) | older benchmark methodology |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | how the engine is put together |
| [TESTING.md](TESTING.md) | test tiers and how to run them |

## Project status

**Version 1.0.0.** Active, aggressive development. Kernels, quantization paths and the graph
are changed and re-measured continuously; numbers in the tables always carry the
build and date they were taken on. Prefill is the weakest area today (~2x behind
the best reference on long prompts) and is the current focus; decode is already
at the memory-bandwidth limit. The roadmap and the known gaps are in
[docs/LIMITS.md](docs/LIMITS.md).

**Scope:** AMD GPUs - Windows 10/11 x64 and Linux (Ubuntu 24.04+, Vulkan 1.4 /
Mesa RADV) with an integrated or discrete Radeon. NVIDIA and Intel are not a
target. A ROCm/HIP backend for AMD Instinct is planned.

## Feedback

Built something with it, or want something added or changed? Write to
**info@forcecode.sk** - screenshots of what you made with it are very welcome,
and so are bug reports with the model, GPU and command that produced them.

## License

MIT - see [LICENSE](LICENSE). Third-party components and their licenses:
[THIRD_PARTY.md](THIRD_PARTY.md). Models you download are covered by their own
licenses.
