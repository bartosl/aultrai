<p align="center">
  <img src="banner.webp" alt="AULTRAI - Hardware Native Language" width="860">
</p>

<p align="center">
  <img alt="platform" src="https://img.shields.io/badge/platform-cross--platform-0078D4?style=flat-square">
  <img alt="vulkan" src="https://img.shields.io/badge/Vulkan-1.4%2B-AC162C?style=flat-square">
  <img alt="c++" src="https://img.shields.io/badge/C%2B%2B-20-00599C?style=flat-square">
  <img alt="license" src="https://img.shields.io/badge/license-MIT-2ea44f?style=flat-square">
</p>

<p align="center"><sub>Built by <a href="https://forcecode.sk"><b>FORCECODE</b></a> - forcecode.sk</sub></p>

# Aultrai Engine

<p align="center">
  <a href="https://github.com/bartosl/aultrai/releases/download/v2.1.9/aultrai.exe">
    <img alt="Download Aultrai Engine 2.1.9 for Windows x64" src="https://img.shields.io/badge/%E2%AC%87%EF%B8%8F_DOWNLOAD_AULTRAI_2.1.9-Windows_x64-2ea44f?style=for-the-badge&logo=windows&logoColor=white" height="44">
  </a>
  <a href="https://github.com/bartosl/aultrai/releases">
    <img alt="All releases" src="https://img.shields.io/badge/RELEASES-ALL_BUILDS-0078D4?style=for-the-badge&logo=github&logoColor=white" height="44">
  </a>
</p>

<p align="center"><b>One file, double-click, and the UI opens.</b><br>
Download <code>aultrai.exe</code> - chat, model settings, server status and an OpenAI-compatible API.<br>
No install step, no Python, no runtime folder, no DLLs beyond the Vulkan driver you already have.</p>

## Download
 
| File | What it is |
|---|---|
| **[&#11015; `aultrai.exe` - stable 2.2.0 (Windows x64)](https://github.com/bartosl/aultrai/releases/download/v2.2.0/aultrai.exe)** | the whole engine - shaders and web UI are embedded |
| [`vulkan-1-fallback.dll`](https://github.com/bartosl/aultrai/releases/download/v2.2.0/vulkan-1-fallback.dll) | optional loader for a machine with no Vulkan loader; rename to `vulkan-1.dll` only in that case (unmodified Khronos loader, Apache-2.0) |
| [`SHA256SUMS.txt`](https://github.com/bartosl/aultrai/releases/download/v2.2.0/SHA256SUMS.txt), [`VERSION.txt`](https://github.com/bartosl/aultrai/releases/download/v2.2.0/VERSION.txt) | checksum and build identity |

**Latest stable release:** [v2.2.0 on GitHub](https://github.com/bartosl/aultrai/releases/tag/v2.2.0)  
**Nightly build:** [`release` branch](https://github.com/bartosl/aultrai/tree/release) / [nightly release](https://github.com/bartosl/aultrai/releases/tag/nightly) (rebuilt once a night at 03:00 UTC)

```bat
aultrai.exe --serve --model C:\models\your-model.gguf
:: UI: http://127.0.0.1:8080/    API: http://127.0.0.1:8080/v1
```

`aultrai.exe --version` prints version, build number and build time.

**One native executable that runs LLMs on your own GPU and is tuned to the
hardware's memory-bandwidth ceiling.** No Python, no framework, no inference
library underneath: the graph, the kernels, the quantization formats and the
memory layout are all part of this engine.

| | |
|---|---|
| **What it is** | one native C++20 / Vulkan executable - model graph, kernels, quantization codecs and memory layout in a single binary |
| **What happens** | you point it at a GGUF: it repacks the weights once, imports them into the GPU, and serves the UI and an OpenAI-compatible API from the same process |
| **What it is for** | running a 35B-class LLM on an integrated Radeon, or any supported GGUF on an AMD GPU, without Python, CUDA or a framework stack |

It is built for the case where the model is bigger than the VRAM: weights can
stay on disk and stream through the GPU, layers can be split between GPU and
CPU, and a 35B model runs on an **integrated Radeon 780M**. The same path has
been verified with a **182.7 GB** (170 GiB) DeepSeek-V4.1-Flash GGUF on a 64 GB machine:
the 5 GB of resident weights stay in memory and the 192 experts stream from the
SSD through a 3.5 GiB GPU cache and a 38 GiB host LRU - see
[DeepSeek-V4.1-Flash on an iGPU](#deepseek-v41-flash-on-an-igpu).

> [!WARNING]
> **AMD Software 26.12.1 / display driver 32.0.32031.5009 (Radeon 780M) can crash
> the GPU driver.** On this driver longer runs fail with
> `VK_ERROR_DEVICE_LOST`; `dwm.exe` may crash during the driver install and leave
> the desktop corrupted. If you have this update, roll back **both** the display
> driver and **AMD-Vulkan User Mode Driver** to **32.0.32029.2010** and disable
> automatic updates in AMD Install Manager. Exact versions, reproduction and the
> workaround are in the **Known issue** section below.

<p align="center">
  <img src="docs/xray-ui-agent-folder.png" alt="Aultrai web UI with the HW X-Ray inspector" width="820"><br>
  <sub>The web UI: chat with tool calling, the HW X-Ray silicon inspector, and the workspace sandbox.</sub>
</p>

<p align="center">
  <img src="docs/xray-view.png" alt="HW X-Ray view" width="820"><br>
  <sub>HW X-Ray: the silicon inspector in close-up - package layers, dies and the memory bus.</sub>
</p>

### Launchers

Small `.bat` (Windows, double-click) and `.sh` (Linux, after `./build_linux.sh`)
wrappers; every path/port can be overridden through an environment variable.

| Model | Launcher | Notes |
|---|---|---|
| DeepSeek-V4.1-Flash (182.7 GB) | `start_deepseek41_flash.bat` / `.sh` | `DS41_MODEL`, `DS41_EXE`, `DS41_CTX`, `DS41_PORT` |
| Qwen4-35B-A3B (GSQ-RCO) | `start_qwen4_35b.bat` / `.sh` | `QWEN4_MODEL`, `QWEN4_PLE`, `QWEN4_EXE`, `QWEN4_CTX`, `QWEN4_PORT` |
| MiniCPM5-15B-A2.5B + DSpark | `start_minicpm5_15b.bat` / `.sh` | `MINI_MODEL`, `MINI_DRAFT`, `MINI_EXE`, `MINI_CTX`, `MINI_PORT` |
| Muse Glimmer 30B + DFlash | `start_muse_glimmer_30b.bat` / `.sh` | `MUSE_MODEL`, `MUSE_DRAFT`, `MUSE_EXE`, `MUSE_CTX`, `MUSE_PORT` |

If a launcher cannot find a GGUF model or sidecar, it prints the Hugging Face
repository page where you can pick the quantization you want and the missing
file name/location. Keep each model in its own folder with its sidecars: the engine
auto-discovers `mmproj-*.gguf`, DSpark drafts and split-model sidecars **next to the
model file** (DeepSeek's Engram shard auto-attaches there; Qwen4's Engram shard is
passed with `--ple`, the launcher does that), so moving a model alone loses them.
The defaults expect Qwen4 and MiniCPM5 sidecars in `llm/` / `llm/mini/`, Muse in
`llm/muse-glimmer/` and DeepSeek in `llm/deepseekV4.1-flash/`.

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
| Muse Glimmer 30B, IQ2_XXS + DFlash Q4_0 | 8.4 GB + 1.34 GiB | **18.04 t/s** | exact raw 2048 + DFlash auto (55.4 ms/tok; accept 89.3 %) |
| Gemma 4 26B-A4B, UD-Q4_K_M | 15.8 GB | **16.9 t/s** | 64-token sample, prefill ~64 t/s; file-backed weight cache (17.3 GiB pack > 16 GB heap) |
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
| MiniCPM5-15B-A2.5B | `minicpm5_moe` | native, DSpark draft |
| **Muse Glimmer 30B** | `muse-glimmer` | native, 52 dense layers, SWA + NORM RoPE, QK-norm, gated attention, Onyx/ATEM template, **DFlash draft** |
| **Gemma 4 26B-A4B** | `gemma4` | native, 25 SWA + 5 full-attention layers, 128-expert top-8 GELU MoE + shared MLP, QK-norm, softcap 30, auto file-backed cache |
| Inkling-2 Mini | `inkling2_loop` | native, 128 experts |
| LFM2 / Flint / Granite | `lfm2moe`, `flint`, `granite` | native |
| Llama 3.x dense, MiniCPM5 2B, R1 distills | `llama` | supported, dense - tokenizer-gated |
| Qwen2 / Qwen2.5 dense, R1 distills | `qwen2` | supported - QKV biases, no QK norm |
| DeepSeek-V4.1-Flash | `deepseek41` | native - MLA, CSA2 compressed KV, mHC, Engram; text only |
| **Hy-MT3-30B-A3B** | `hy_v3` | native, 48 full-attention GQA layers, dense lead + 47 MoE layers with shared expert, IQ2_S/Q4_K/IQ3_S experts |
| **Quantization** | Q4_K, Q5_K, Q6_K, Q8_0, Q2_K-Q3_K, IQ1_M/S, IQ2_XXS/XS/S, IQ3_XXS/S, IQ4_XS/NL | mixed formats per tensor are fine |

`llama` files load only with a known dense tokenizer (`llama3` BPE family or
`minicpm5`); Mistral-style sliding-window files are refused. `qwen2moe` and the
very large MoE families (`llama4`, `deepseek2`, `deepseek4`, `glm4moe`) are not
supported yet. GGUF only; no model files are bundled - the engine is a runtime,
not a downloader. The full table and every exclusion:
[docs/MODELS.md](docs/MODELS.md).

### Muse Glimmer 30B - fast prefill and DFlash decode up to 18 t/s

Muse Glimmer 30B (`muse-glimmer`, 52 dense layers, 32 Q / 2 KV heads, head dim
128, 3:1 SWA 2048 / global NoPE + NORM RoPE, sandwich norms, QK-norm, gated
attention, logit scale + softcap 20) runs natively from the
`Muse-Glimmer-30B-IQ2_XXS.gguf` file. The first load repacks it into a
compact **7961 MB + 161 MB** cache (native dense Q6_K, compact 66 B IQ2_XXS);
decode reads ~8.4 GB/token.

Measured on **Radeon 780M** (UM790 Pro, 64 GB DDR5, Windows 11, Vulkan,
2026-12-16), greedy temp 0, clean runs:

| Prefill (pp 512, IQ2_XXS) | Aultrai |
|---|---:|
| pp 512 | **~127-129 t/s** |

| Decode (IQ2_XXS + DFlash Q4_0) | Aultrai |
|---|---:|
| exact raw 2048 + DFlash auto | **18.04 t/s** (55.4 ms/tok; accept 89.3 %) |

DFlash draft (`dflash-Muse-Glimmer-30B-Q4_0.gguf`, 1.34 GiB, 5 Q4_0 layers,
target layers `[2,14,26,38,50]`, block 16, mask 201818) is loaded with
`--draft`; the shared Q5_K head is evaluated for M=5 rows with the row-pair
kernel. Agreement on the 8-prompt diagnostic (k=4): **mean 0.654** (pos1 0.784
-> pos4 0.529), prefix accept 2.37/4 (59.2 %), draft block **36.1 ms/round**.
DFlash defaults to long k=4 (M=5) rounds; `AULTRAI_DSPARK_TIME=1` prints the
round breakdown (on pp2048: trunk 174.5 ms + head 16.5 ms, block ~40 ms,
ctx ~2.5 ms), `AULTRAI_DSPARK_K` selects k, and `AULTRAI_DSPARK=0` disables
speculation.

```bat
:: chat / server (Onyx/ATEM template + reasoning_content streaming)
aultrai.exe --model llm\muse-glimmer\Muse-Glimmer-30B-IQ2_XXS.gguf --serve --port 8080

:: DFlash speculative decode (auto k=4; optimal M=5 verify)
aultrai.exe --model llm\muse-glimmer\Muse-Glimmer-30B-IQ2_XXS.gguf ^
  --draft llm\muse-glimmer\dflash-Muse-Glimmer-30B-Q4_0.gguf --ctx 4096 ^
  --bench --pp 133 -n 64

:: parity + agreement diagnostics
aultrai.exe --model llm\muse-glimmer\Muse-Glimmer-30B-IQ2_XXS.gguf --test-prefill "The capital of France is"
set AULTRAI_DSPARK_AGREE=1
```

Chat template and streaming `reasoning_content` / `content` are native (Step 3).

### Gemma 4 26B-A4B

Gemma 4 26B-A4B (`gemma4`, 30 layers, hidden 2816, 25 SWA hd 256 + 5 full
attention hd 512 with proportional RoPE, QK-norm + weightless V norm, shared
GELU MLP + 128-expert top-8 GELU MoE per layer, F32 router with per-expert
scales, logit softcap 30) runs natively from the
`gemma-4-26B-A4B-it-UD-Q4_K_M.gguf` file. This GGUF has no `nextn`/MTP block, so
MTP is off; the tokenizer/chat template (`gemma4`, `<|turn>`, thinking channel)
is native and `--no-think` answers directly.

The repacked blob is ~17.3 GiB (q 17700.7 MB + s 595.8 MB), which exceeds the
16 GB Vulkan heap on the Radeon 780M, so the engine automatically switches to a
file-backed weight cache (first load repacks once into a ~19.3 GB `.aultrai`
file next to the GGUF, cached loads ~6-7 s) - no `--stream-weights` flag needed.
Measured on the Radeon 780M with the old 32.0.32029.2010 driver, ctx 2048:
prefill ~36-66 t/s (36.1 t/s coverage run, ~64 t/s on a 22-token prompt),
decode ~15.6-16.9 t/s (~59-68 ms/tok), gpu mem 19155 MB. The 25 SWA layers use
batched fa2/split-K attention; full hd=512 layers use the legacy attention path.

```bat
:: chat (direct answer, no thinking preamble)
aultrai.exe --model llm\gemma4-26b-a4b\gemma-4-26B-A4B-it-UD-Q4_K_M.gguf ^
  --ctx 2048 --gen "What is the capital of France? Answer briefly." --no-think

:: parity probes (M=1 vs batched prefill)
aultrai.exe --model llm\gemma4-26b-a4b\gemma-4-26B-A4B-it-UD-Q4_K_M.gguf ^
  --ctx 2048 --test-prefill "The capital of France is"
```

### DeepSeek-V4.1-Flash on an iGPU

The 182.7 GB (170 GiB) `ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder` GGUF
(6 shards + the Engram shard) runs on a Radeon 780M with 64 GB RAM: the resident
5.0 GB is repacked once into a cache next to the model (about 5 GB more on disk,
so the model folder measures ~194 GB), the 192 experts are streamed from the SSD
through a 3.5 GiB GPU cache and a 38 GiB host LRU.

```bat
aultrai.exe --model "llm/deepseekV4.1-flash/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00001-of-00006.gguf" --ctx 32768 --serve --port 8080
```

Or use the launchers that ship with the tree: `start_deepseek41_flash.bat` on
Windows and `start_deepseek41_flash.sh` on Linux (both accept `DS41_MODEL`,
`DS41_EXE`, `DS41_CTX`, `DS41_PORT`). Build for Linux with `./build_linux.sh`.

The Engram shard auto-attaches as split part 6/6 - do not pass it with `--ple`.
Vision is not supported for this architecture, so `--mmproj` is refused.

Other `deepseek41` GGUFs use the same path: the full-size non-Coder quant
`ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF` (384 experts, IQ2_XXS:
5 shards + the Engram shard, ~249 GB) and the 7-shard `-1214` quants (no
MTP/DSpark draft support yet; a `*-DSpark.gguf` next to the model is skipped
automatically). The 384-expert router is supported up to 512 experts.

**On other AMD machines.** The engine picks the model path by file, not by GPU,
so any AMD GPU with a working Vulkan driver runs this - what changes is RAM and
disk. The resident set is ~10 GB (weights 5.0 GB + activations + the expert slot
buffer); the rest is cache:

| RAM | What to expect |
|---|---|
| 64 GB | what the numbers below were measured on: 38 GiB host expert cache, mostly served from RAM |
| 32 GB | runs, host cache shrinks to half the RAM, more SSD traffic, slower decode |
| 16 GB | only with a tiny `--ctx` (2048-4096) and expect SSD-bound speed; `--weights-ram`/`AULTRAI_DS41_HOST_CACHE` help tune it |

A fast NVMe is what makes this usable: every expert that is not in RAM is read
from disk. Measured on AMD Radeon 780M (iGPU, uma), 64 GB RAM, ctx 4096,
build 430, 2026-12-14, after the parallel expert-fetch fix:

| Stage | Measured |
|---|---|
| Load | 3.75 s with a warm weight cache; ~19 s cold (one-time 5.3 GB cache write) |
| Prefill | 0.9 tok/s (short prompt) |
| Decode | 0.90 tok/s (~1.1 s/token) |
| Memory | 5.0 GB resident + 3.5 GiB GPU expert cache + 38 GiB host LRU; 182.7 GB streamed from disk |

The six experts a layer needs are read from the SSD in parallel (previously
sequential), which is where most of the gain comes from - the run is SSD-bound,
so growing the GPU expert cache (`AULTRAI_DS41_GPU_CACHE=<MB>`, up to ~4000 MB
on this machine) did not move the numbers.

Sanity runs (greedy, IQ2_XXS is a very lossy 2-bit quant): `The capital of France is`
-> ` Paris. Paris...` - the layer-0/1/2 pipeline and the MoE were checked against the
reference implementation and agree to quantization noise, but answer quality at this
quant is limited (some factual questions come out wrong). Decode is one to two orders
of magnitude below the smaller models - this is a "it fits and answers" configuration,
not a speed one.


**Recommended for large MoE models:** for the best size-to-performance ratio we
recommend quantizations from [ISTA-DASLab](https://huggingface.co/ISTA-DASLab)
(GSQ-RCO). They are tested and keep high accuracy even at extremely low bit
depths - which is exactly what matters when the weights stream from disk.

## The UI

The same executable serves the UI and the API - chat, model handling, tools and
the HW X-Ray inspector:

- **Chat** - streaming answers, markdown, code blocks with Copy / Download /
  Preview, stop and retry, and a collapsible reasoning panel you can drag wider
  (up to half the window).
- **Tool calling** - the model can fetch URLs, search the web, read the time,
  take an opt-in screenshot and read/write files in a per-conversation
  workspace; XML and bare or fenced JSON call formats are executed.
- **Workspace sandbox** - a right-hand file tree with tabs and HTML preview over
  `chats/<date-time>/workspace/` next to the executable; the model's file tools
  write into the same folder and each conversation keeps its `chat.json` beside it.
- **MCP** - configure, test, discover and call MCP servers beside the model.
- **HW X-Ray** - a 3D inspector of the CPU/GPU package with live decode and
  prefill rates from the engine's `/metrics`, opened with the `HW` button.

<p align="center">
  <img src="docs/webui.png" alt="Web UI" width="820"><br>
  <sub>The chat view: streaming answers, reasoning panel and the workspace pane.</sub>
</p>

Some small models and distills are weak at producing a valid tool call (the R1
distills are not tool-trained), and thinking can hurt tool calling on some
models - the honest list is in [docs/LIMITS.md](docs/LIMITS.md).

## Documentation

| Page | What is in it |
|---|---|
| [docs/INSTALL.md](docs/INSTALL.md) | download, verify, first run, build from source |
| [docs/MODELS.md](docs/MODELS.md) | supported architectures, formats, what each needs |
| [docs/SMALL-MODELS.md](docs/SMALL-MODELS.md) | small (2-4B and below) model verification matrix and known issues |
| [docs/MODEL-COVERAGE.md](docs/MODEL-COVERAGE.md) | per-model isolated smoke cases, known-issue verdicts and perf baselines |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | every measured number with command, ctx, build, date |
| [docs/HARDWARE.md](docs/HARDWARE.md) | the bandwidth model and where the remaining time goes |
| [docs/UI.md](docs/UI.md) | web UI tour (chat, think panel, workspace, HW X-Ray), HTTP API, screenshots |
| [docs/MANUAL.md](docs/MANUAL.md) | the complete user manual of the UI |
| [docs/LIMITS.md](docs/LIMITS.md) | what is not supported, and the known gaps |
| [VALIDATION.md](VALIDATION.md) | model files, setup, reference runs |
| [PERFORMANCE.md](PERFORMANCE.md) | older benchmark methodology |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | how the engine is put together |
| [TESTING.md](TESTING.md) | test tiers and how to run them |

## Project status

**Version 2.1.9.** Active, aggressive development. Kernels, quantization paths and the graph
are changed and re-measured continuously; numbers in the tables always carry the
build and date they were taken on. Muse Glimmer 30B (IQ2_XXS + DFlash Q4_0) reaches
**18.04 t/s** decode on exact raw 2048 + DFlash auto (55.4 ms/tok, accept 89.3 %)
and **~127-129 t/s** prefill at pp512 with fused V3 cooperative-matrix GEMMs;
the roadmap and the known gaps are in [docs/LIMITS.md](docs/LIMITS.md).

**Scope:** AMD GPUs - Windows 10/11 x64 and Linux (Ubuntu 24.04+, Vulkan 1.4 /
Mesa RADV) with an integrated or discrete Radeon. NVIDIA and Intel are not a
target. A ROCm/HIP backend for AMD Instinct is planned.

## Design Philosophy: Hardware Native Language (HNL)

Aultrai is built around **Hardware Native Language (HNL)** — a concept introduced by Ľuboš Bartoš defining the execution path and memory layout revealed only when empirical measurements on a specific chip dictate how data should move and compute. Current Aultrai releases ship a broad baseline tuned for most AMD devices, not the hardware ceiling. Reaching the true ceiling of any specific APU/GPU requires eliminating memory fragmentation, non-contiguous access bursts, and the hidden overhead of memory controllers and internal interconnects directly on the target silicon.

## Known issue: AMD Software 26.12.1 / driver 32.0.32031.5009 on Radeon 780M

Installing AMD Software 26.12.1 (display driver **32.0.32031.5009**, 13 Dec 2026)
breaks sustained Vulkan compute on the Radeon 780M iGPU. The package also updates
the separate **AMD-Vulkan User Mode Driver** (`amdvlk`). Rolling back only the
display driver in Device Manager is not enough - the new Vulkan driver remains
active.

Symptoms: `dwm.exe` crashes in `amdxx64.dll` while the display device restarts
(the desktop stays half-rendered/corrupted); afterwards longer Aultrai runs fail
with `FATAL: vkQueueSubmit(queue, 1, &si, fence) -> VkResult -4`
(`VK_ERROR_DEVICE_LOST`), sometimes with a ~1 s screen freeze. Short generations
may still work. The failure is independent of the app build (a clean `v2.1.0`
reproduces it).

| Stack | Display driver | AMD-Vulkan User Mode Driver | Result |
|---|---|---|---|
| **working** | 32.0.32029.2010 (18 Nov 2026) | 32.0.32029.2010 (`oem115.inf`, Vulkan api 1.4.359, driverVersion 2.0.416) | Muse Glimmer 30B exact raw 2048 + DFlash: **17.30 t/s**, 89.3 % accept |
| **failing** | 32.0.32031.5009 (13 Dec 2026) | 32.0.32031.5009 (`oem66.inf`, Vulkan api 1.4.367, driverVersion 2.0.424) | `VK_ERROR_DEVICE_LOST`; desktop freeze at crash |

Reproduction (Muse Glimmer 30B IQ2_XXS + DFlash Q4_0, `--ctx 8192`):

```powershell
.\aultrai.exe --model Muse-Glimmer-30B-IQ2_XXS.gguf --ctx 8192 `
  --gen-raw (Get-Content prompt2048.txt -Raw) -n 64 --temp 0

# which Vulkan driver is active:
C:\VulkanSDK\1.4.363.0\Bin\vulkaninfoSDK.exe --summary |
  Select-String 'apiVersion|driverVersion|driverInfo'
```

Working stack: no `FATAL`, prefill ~115 t/s, decode ~17.3 t/s, drafts accepted
89.3 %. Failing stack: `[model] ready ...` then
`FATAL: vkQueueSubmit ... VkResult -4`. MiniCPM5-15B with DSpark reproduces the
same failure.

**Workaround** (roll back both components in Device Manager, then reboot):

1. Display adapters -> AMD Radeon 780M Graphics -> Roll Back Driver (to
   `32.0.32029.2010`).
2. Software components -> AMD-Vulkan User Mode Driver -> Update driver ->
   Browse my computer -> Let me pick from a list -> **32.0.32029.2010
   (18 Nov 2026)**; if it is not listed, use Have Disk on
   `...\amdvlk.inf_amd64_1d6da6c2496b97d2\amdvlk.inf`.
3. Disable automatic updates in AMD Install Manager so the 26.12.1 package is not
   silently reinstalled.

**Status:** reproduced 2026-12-17 and reported to AMD; the previous driver
**32.0.32029.2010** works without problems (rolled back on the test machine).
The fix is being worked on against the latest driver **32.0.32031.5009** - the
rollback is a temporary workaround, not a permanent solution. The official AMD
26.12.1 release notes do not list this 780M/iGPU/Vulkan issue (only game-specific
known issues).

## Feedback

Built something with it, or want something added or changed? Write to
**info@forcecode.sk** - screenshots of what you made with it are very welcome,
and so are bug reports with the model, GPU and command that produced them.

## License

MIT - see [LICENSE](LICENSE). Third-party components and their licenses:
[THIRD_PARTY.md](THIRD_PARTY.md) - the HW X-Ray inspector vendors Three.js (MIT).
Models you download are covered by their own licenses.
