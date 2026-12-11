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

A **Vulkan compute LLM runtime** built for the case where the model does not fit
in RAM: weights can stay **on disk and stream through the GPU**, layers can be
split between GPU and CPU, and the whole runtime is **one native executable**
with no Python, no framework and no external inference library.

**Scope:** **AMD GPUs** on Windows 10/11 x64 and Linux (Ubuntu/Xubuntu 24.04+,
Vulkan 1.4 with Mesa RADV) are the current implementation target. **macOS via a
Metal backend is planned, conditional on available Mac hardware for
validation**; it is not part of the current work and has no ETA. **NVIDIA and
Intel are not a target.** The runtime and its kernels are tuned for AMD
hardware; a ROCm/HIP backend for AMD Instinct / Ryzen AI is next on the roadmap.

**New:** native Inkling 2 Mini (`inkling2_loop`), Qwen3.8-Flash-Next and
Qwen4-35B-A3B (`qwen4exp`) support. Native Q2_K weights (dense + MoE) now run
on the GPU, the default context is 16k (adjustable in the UI), and the web UI
answers directly unless thinking is enabled in settings.

## Download

Windows x64, one executable. The Vulkan loader is normally installed by your
graphics driver and that one is preferred; the loader is a thin dispatch layer,
so an older copy is not slower - the driver does the work. The release ships a
fallback under a different name so it never shadows the driver's.

| File | What it is |
|---|---|
| [`aultrai.exe`](https://github.com/bartosl/aultrai/raw/release/aultrai.exe) | the engine, shaders and web UI embedded |
| [`vulkan-1-fallback.dll`](https://github.com/bartosl/aultrai/raw/release/vulkan-1-fallback.dll) | optional fallback loader (unmodified Khronos loader, Apache-2.0), for a machine with no loader; rename to `vulkan-1.dll` only then. Official source: [LunarG Vulkan runtime](https://vulkan.lunarg.com/sdk/home) / [KhronosGroup/Vulkan-Loader](https://github.com/KhronosGroup/Vulkan-Loader) |
| `SHA256SUMS.txt` | checksum |
| `VERSION.txt` | version, build number and build time |

Everything is rebuilt **once a night** (03:00 UTC) and force-pushed to the
[`release` branch](https://github.com/bartosl/aultrai/tree/release); the same
files are attached to the rolling [Releases](https://github.com/bartosl/aultrai/releases)
entry. You still need an AMD Vulkan driver - the driver, not the loader, does
the work. `aultrai.exe --version` prints the version, build number and build
time, so you always know what you are running.

**Milestone:** Qwen4-35B-A3B (35B total, 3B active per token) runs at
**19-20 t/s decode** and **~27 t/s with lossless MTP** on the **integrated
Radeon 780M (12 CU, shared DDR5)** - a laptop-class iGPU, no discrete GPU.
Prefill is **164-171 t/s pp512 with MTP on** (152-165 before the MTP prompt-prime
fix). All numbers and the exact files are in [VALIDATION.md](VALIDATION.md).

**Current numbers (December 2026), one AMD Radeon 780M (12 CU, 64 GB DDR5,
16 GB reserved for the iGPU, Windows 11, Vulkan 1.4):**

| Model | Quantization | Decode | Prefill pp512 |
|---|---|---:|---:|
| 35B-A3B hybrid (20.2 GB) | Q4_K_M | 27-29.5 t/s | 182-188 t/s |
| Qwen4-35B-A3B (`qwen4exp`, 12.6 GB) | GSQ-RCO IQ2_S 2.75 bpw | ~19.1-19.8 t/s | ~164-171 t/s |
| MiniCPM5-15B-A2.5B (9.1 GB) | Q4_K_M | **34.6 t/s** (56-57 with draft) | **636 t/s** |
| Inkling-2-Mini, 128 experts top-8 | IQ3_S | 12.3-13.8 t/s | 11.5 t/s |
| Qwen3-0.6B dense | Q8_0 | 66 t/s | 1549 t/s |

Qwen4 numbers: IQ2_S + the IQ4_NL ngram table (daily config); decode at 16k,
warm, 64-token run, no-MTP; pp512 at 4k with MTP on (default). The official ISTA
Q8 table gives ~17.5 t/s (higher ngram fidelity, more page-cache misses).
Measured on the **integrated Radeon 780M (12 CU, UMA, 64 GB DDR5)** -
deliberately weak hardware, not a discrete GPU. Exact files, commands and both
options: [VALIDATION.md](VALIDATION.md). Qwen4-Exp 4B is supported but not
listed: it was not re-measured on the current build.

**Daily driver, IQ3_XXS (measured 2026-12-08, build 195, Minisforum UM790 Pro,
Radeon 780M, **Windows 11**, stock clocks, quiet machine):** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`
(3.06 bpw, 14.5 GB) + the IQ4_NL ngram table, MTP on, 64-token runs, three runs
each; best of the three:

| Test | Best |
|---|---:|
| decode, ctx 4096 | **26.35 t/s** |
| decode, ctx 16384 | **26.61 t/s** |
| pp2048, ctx 4096 | **157.7 t/s** |

The same setup re-measured after an hour of continuous benchmarking drops to
25.2 t/s, so read 26.3-26.6 as a quiet-machine figure. MTP draft acceptance on
this file is 90 % (45/50 drafts, 1.90 tokens per pass).

**2026-12-11 rebuild (commits `7dbdaf1`, `cdb9d02`, `15db886`), same file and box,
weight cache off, temp 0, warm.** Longer runs than the table above (64-token runs
overstate decode), with the exact commands at the end of this block:

| Test | Result |
|---|---:|
| 666-token prompt, ctx 4096, `-n 200`, no MTP | **44.25 / 44.88 ms/token = 22.60 / 22.28 t/s** |
| 666-token prompt, output quality | unchanged on the test prompt (checked against the previous build) |
| 6394-token code prompt, ctx 8192, `-n 80`, plain | 21.60 t/s |
| 6394-token code prompt, ctx 8192, `-n 80`, **MTP** | **23.98 t/s (41.69 ms/token)** |
| MTP draft acceptance on that prompt | 77.8 %, 1.78 tokens per pass |
| reference runtime, same prompt | MTP 23.8-24.0 t/s |

That MTP number matches the reference runtime's MTP on the same prompt and is
+11 % over our plain path. What produced the jump (output quality unchanged):
split-K attention extended to the M=1..4 verify pass (that pass 145 -> 55 ms),
fused Q8 quantization inside the HC norm/act/mix and ssm_norm kernels (272 fewer
dispatches per token), and a fused MTP draft graph (draft step 13.4 -> 8.6 ms).

```bat
aultrai.exe --gen-raw prompt.txt -n 200 --no-think --temp 0 --ctx 4096 ^
  --model Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf ^
  --ple Qwen4-35B-A3B-engram-IQ4_NL.gguf --no-mtp

aultrai.exe --gen-raw code_prompt.txt -n 80 --no-think --temp 0 --ctx 8192 ^
  --model Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf ^
  --ple Qwen4-35B-A3B-engram-IQ4_NL.gguf
```

**Second daily driver, MiniCPM5-15B-A2.5B (measured 2026-12-11, commit `7d7ee46`,
same Radeon 780M box, Windows 11, stock clocks, quiet machine, weight cache off):**
`MiniCPM5-15B-A2.5B-Q4_K_M` (9.1 GB, 15B total / 2.5B active per token). Plain
path, three runs each:

| Test | Result |
|---|---:|
| decode, ctx 8192, pp 2048 | **28.91 ms/token = 34.6 t/s** (28.91 / 28.57 ms) |
| prefill pp512 | **636 t/s** (602 / 640 / 636) |
| prefill pp2048 | **542 t/s** |

With the optional 0.8 GB DSpark draft (`--draft`, 4 verified drafts per round,
auto controller), 300-token code prompt, ctx 8192, temp 0:

| Test | Result |
|---|---:|
| decode, draft on | **17.77 ms/token = 56.3 t/s** (+56 % over plain) |
| draft acceptance | 86.9 %, 4.33 emitted tokens per round |
| short code prompt | 17.4 ms/token = 57.6 t/s, 88.9 % |

The greedy text matched the plain path on the tested prompts (temp 0). The
controller measures real acceptance, so it drops back to plain decode for a
cooldown when a stretch does not draft well instead of staying wrong. Commands:

```bat
aultrai.exe --bench -n 64 --pp 2048 --runs 3 --ctx 8192 ^
  --model MiniCPM5-15B-A2.5B-Q4_K_M-official.gguf

aultrai.exe --gen "Write a complete Python BinarySearchTree class..." -n 300 ^
  --no-think --temp 0 --ctx 8192 ^
  --model MiniCPM5-15B-A2.5B-Q4_K_M-official.gguf ^
  --draft minicpm5-dspark-draft.gguf
```

Prefill is flat with prompt length and decode is flat with context at these
sizes. The file ships no nextn block, so MTP does not apply; the draft is a
separate 0.8 GB DSpark file. Context is memory-bound: 16k is measured, higher
contexts fit as VRAM allows.

**MTP (lossless speculative decoding):** **~27 t/s** on the integrated 780M in
quiet runs (1.35x the 19-20 t/s baseline; 83-88% draft acceptance at depth 1).
A 2026-12-07 build-195 check measured **26.30 t/s at ctx 4096** and **25.73 t/s
at ctx 16384** on the IQ2_S file below; earlier sessions reached 27.
Those are 64-token runs, which overstate decode. On longer runs (2026-12-11,
commit `15db886`) the same class of hardware measures **22.60 t/s plain** on a
666-token prompt and **23.98 t/s with MTP** on a 6394-token code prompt - the same
as the reference runtime's MTP on that prompt - with 77.8 % draft acceptance.
**On by default when the file has a nextn/MTP block** (Qwen4-35B-A3B); `--no-mtp`
disables it, and files without the block log one line and decode normally.
`--mtp-n 1` is the recommended depth. It needs the host-RAM PLE table (the
default); with `AULTRAI_PLE_MMAP=1` the page faults eat the gain.
Details and the lossless check: [VALIDATION.md](VALIDATION.md).

### Reproducible Qwen4 setup

The Qwen4 row is measured on exactly this setup (full detail:
[VALIDATION.md](VALIDATION.md)):

| Item | Value |
|---|---|
| Main model | `Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf` (2.75 bpw, 13.4 GB) from [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) |
| N-gram table (`--ple`) | official `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` (21.8 GB, higher fidelity) **or** [unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) `Qwen4-35B-A3B-engram-IQ4_NL.gguf` (11.5 GB, stays in page cache, faster) |
| Base model | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0) |
| Engine | commit `4934dcf` (MTP prompt prime; build 169; grouped prefill + M=1 decode fix); Windows 11, Vulkan 1.4.359, **integrated** 780M |
| Decode | 19.1-19.8 t/s no-MTP / 24.6-27 t/s MTP (IQ4_NL) at 16k, no-thinking; official Q8 ~17.5 t/s |
| Prefill / memory | pp512 **164-167 t/s @4k (median 166.0), 162-171 @16k (median 167.3) with MTP on** (3 runs, 2026-12-07); build 149 was 152-165/153-163; 13.9 GB @16k, 14.9 GB @64k |

Latest 3-run check on the same files (build 195, 2026-12-07, Radeon 780M):

| Test | Result |
|---|---:|
| decode, 64 tokens, ctx 4096, MTP | **26.30 t/s** (26.28-26.33) |
| decode, 64 tokens, ctx 16384, MTP | **25.73 t/s** (24.87-25.86) |
| pp512 @ ctx 4096 | **159.9 t/s** |
| pp1024 @ ctx 4096 | **165.1 t/s** |
| pp2048 @ ctx 4096 | **166.9 t/s** |

The 27 t/s MTP figure above is from earlier sessions; this build measured 26.30
at 4k. Prefill is flat with prompt length above 512 tokens.

```bat
aultrai.exe --serve --model Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf ^
  --ple Qwen4-35B-A3B-engram-IQ4_NL.gguf --ctx 16384
```

Both n-gram tables are lookup tables read one row per token, not matrix
products; the Q8 table is more faithful but costs ~5.7 ms/token in page faults
on a 64 GB machine, which is why the IQ4_NL table is faster in practice.

Full methodology and more runs: [PERFORMANCE.md](PERFORMANCE.md).

> **No model files are included.** Bring your own GGUF (see
> [models/README.md](models/README.md)). The engine is a runtime, not a model
> downloader.

---

## Contents

- [Why this exists](#why-this-exists)
- [Quick start](#quick-start)
- [Build](#build)
- [Run](#run)
- [CLI](#cli)
- [HTTP API](#http-api)
- [Big models: weights on disk](#big-models-weights-on-disk)
- [Supported models](#supported-models)
- [Tests](#tests)
- [Troubleshooting](#troubleshooting)
- [Project layout](#project-layout)
- [Architecture](#architecture)
- [Roadmap](#roadmap)
- [License](#license)

---

## Why this exists

Most local LLM runtimes assume the model fits comfortably in VRAM or RAM.
This one is designed around the opposite case:

- **Weights on disk.** The model is packed into a native `.aultrai` blob next
  to the GGUF, memory-mapped, and imported into Vulkan with
  `VK_EXT_external_memory_host`. The GPU reads OS page cache directly — no
  copy into VRAM. A RAM budget (`--cache-gb`) keeps the working set in check.
- **It decides automatically.** `--auto-memory` checks whether weights + KV +
  state fit the budget; if they do, it takes the fast in-memory path, otherwise
  it streams from disk.
- **Partial loading.** `--layers N` loads only the first N layers.
- **Per-layer GPU/CPU split.** Vulkan compute for the layers that fit,
  AVX-512 VNNI CPU kernels for the rest.
- **Native quantized kernels.** Q8_0, Q2_K, Q4_K, Q5_K, Q6_K and IQ1/IQ2/IQ3
  variants have dedicated GEMV/GEMM shaders (including the MoE expert paths and
  expert-grouped prefill); F16 cooperative matrices and DP4A are used where
  available.
- **One process.** OpenAI-compatible API, SSE streaming, `/metrics` and an
  embedded web chat UI ship in the same binary.

The engine is **experimental**: model coverage and performance are still being
improved. Absolute measurements are in [PERFORMANCE.md](PERFORMANCE.md).

---

## Quick start

```bat
:: 1) build (needs Visual Studio Build Tools + Vulkan SDK, see below)
build.bat

:: 2) look at a model before loading it
aultrai.exe --info --model C:\models\Qwen3-8B-Q4_K_M.gguf

:: 3) serve it: web UI at http://127.0.0.1:8080/ , API at /v1
aultrai.exe --serve --port 8080 --model C:\models\Qwen3-8B-Q4_K_M.gguf
```

That is the whole setup. There is no configuration file, no service to install,
and no Python at runtime.

### Web UI

<p align="center">
  <img src="docs/webui.png" alt="Aultrai web UI — local Qwen4 chat with syntax-highlighted code and live metrics" width="900">
</p>

The engine serves its own UI at `/` — no separate web server. The interface is
available in **English and Slovak** (flag switch in the header), stores
conversations locally in the browser, and collapses to a slim icon rail
(new chat, search, API copy, server status, settings).

<p align="center">
  <img src="docs/webui-models.png" alt="Aultrai model manager — split GGUF, n-gram/PLE shard, context, MTP and editor connection" width="900">
</p>

The model manager loads split GGUFs with their `--ple` n-gram shard, sets the
context and weights-in-RAM budget, toggles MTP speculative decoding, and shows
the ready-to-copy OpenAI-compatible endpoint for editors.

---

## Build

### Requirements

| Requirement | Notes |
|---|---|
| Windows 10/11 x64 | Supported: `build.bat` with Visual Studio 2022 Build Tools. |
| Linux / Xubuntu 24.04+ | Supported: CMake presets `linux-gcc` / `linux-release`, Vulkan 1.4 (Mesa RADV, AMD). |
| Visual Studio 2022 Build Tools | Windows build: C++ workload, `cl.exe`, Windows SDK |
| CMake 3.25+ / Ninja / GCC 13+ | Linux build (Clang also supported via the `linux-clang` preset). |
| Vulkan SDK 1.4+ | `glslc`, `vulkan-1.lib` / `libvulkan.so`, headers. Set `VULKAN_SDK`. |
| Python 3.10+ | Build time only: shader embedding + web UI bundling |

### Build

```bat
build.bat
```

What it does:

1. compiles every `src\vk\kernels\*.comp` with `glslc` to SPIR-V,
2. embeds the SPIR-V into `build\shaders_spv.h`,
3. bundles `web\` into `src\server\webui_html.h`,
4. compiles the C++20 sources and links `aultrai.exe`.

If the Vulkan SDK is not found automatically:

```bat
set VULKAN_SDK=C:\VulkanSDK\1.3.296.0
build.bat
```

The Vulkan test harness builds separately:

```bat
tests\vk\build_vk.bat
```

### Linux / Xubuntu

Requirements: CMake >= 3.25, Ninja, GCC 13+ (Clang via `linux-clang`), Vulkan
headers and libcurl headers (`libvulkan-dev`, `libcurl4-openssl-dev`), Python 3.

```sh
cmake --preset linux-release
cmake --build --preset linux-release
./build/linux-release/aultrai --serve --port 8080 --model /models/model.gguf
```

The `linux-release` preset builds with `-O3 -flto` and the curl HTTP backend.
For the portable `dist/` tarball and `.deb`, run `scripts/package_linux.sh`.

---

## Run

### Server + web UI

```bat
aultrai.exe --serve --port 8080 --model C:\models\Qwen3-8B-Q4_K_M.gguf
```

- Web UI: `http://127.0.0.1:8080/`
- OpenAI base URL: `http://127.0.0.1:8080/v1`
- Metrics: `http://127.0.0.1:8080/metrics`

Only one engine instance runs at a time (Windows `Local\AultraiEngineServer`
mutex, POSIX `server.lock`). A second launch opens the existing UI and exits.
The chosen host/port/URL is stored in `server.json` in the platform config
directory; when the requested port is busy the server takes the nearest free
port in 8080..8100. With no arguments and a display, the UI opens immediately
with a model chooser (`--defer-load` does the same for an explicit
`--serve`); chat is gated until the model finishes loading.

### One-shot commands

```bat
aultrai.exe --info --model model.gguf
aultrai.exe --list-models
aultrai.exe --bench-prefill --pp 512 --runs 3 --model model.gguf
aultrai.exe --test-prefill "hello world" --model model.gguf
aultrai.exe --selftest --model model.gguf
```

---

## CLI

| Flag | Meaning |
|---|---|
| `--model PATH` | GGUF model to load |
| `--serve` | start the HTTP server + web UI |
| `--defer-load` / `--no-auto-load` | serve with no model; load it later from the UI picker or `/api/load` |
| `--port N` | server port (default 8080; nearest free up to 8100) |
| `--host ADDR` | bind address (default `127.0.0.1`) |
| `--ctx N` | context length |
| `--layers N` | load only the first N layers |
| `--auto-memory` | choose in-memory vs disk streaming automatically |
| `--cache-gb N` | RAM budget for the weight cache (`0` = half of RAM); enforced fail-closed |
| `--weights-ram P` | % of the weights kept in RAM; the rest streams from disk (`0`-`100`, default `100`) |
| `--stream-weights` | force disk streaming (`--weights-on-disk` alias) |
| `--ram-budget N` | hard RAM budget in GB |
| `--mtp` / `--no-mtp` | MTP speculative decoding is on by default for files with a nextn block; `--no-mtp` disables |
| `--profile` | per-dispatch timings |
| `--selftest` | kernel checks against CPU references |
| `--bench-prefill` | prefill throughput |
| `--test-prefill TEXT` | batched prefill vs token-by-token parity |

Run `aultrai.exe --help` for the full list.

---

## HTTP API

OpenAI-compatible chat completions:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "content-type: application/json" \
  -d '{
    "model": "aultrai",
    "messages": [{"role": "user", "content": "Ahoj, ako sa mas?"}],
    "temperature": 0.7
  }'
```

Streaming uses the same endpoint with `"stream": true` (SSE).

| Method | Path | Purpose |
|---|---|---|
| POST | `/v1/chat/completions` | chat (JSON and SSE) |
| GET | `/v1/models` | model list |
| GET | `/metrics` | counters and timings |
| GET | `/` | embedded web UI |

---

## Big models: weights on disk

When a model does not fit the RAM budget, the engine keeps the packed weights in
a file and streams pages on demand.

```bat
aultrai.exe --serve --auto-memory --cache-gb 24 --ctx 32768 --model big.gguf
```

How it works:

1. First start writes `<model>.gguf.aultrai` (packed weights, roughly model
   size). Later starts reuse it; a partial write is never treated as valid.
2. The file is memory-mapped (`CreateFileMapping` / `MapViewOfFile` on Windows,
   `mmap` on Linux) and imported into Vulkan in 2 GiB windows via
   `VK_EXT_external_memory_host` (Mesa RADV supports host-imported memory), so
   weight pages reach the GPU without a copy into VRAM.
3. The OS keeps only the touched pages resident (Windows working set / Linux
   page cache). The engine sets memory priority to low and trims its working
   set when the budget is exceeded. Evicted pages are read back from disk on
   the next use.

Trade-off: the first pass and every cache miss are slower, but the model runs.
The packed cache is reused on later starts; deleting it forces a rebuild.

The RAM budget is **enforced fail-closed**: if it cannot cover the resident set
(weights + scales + KV cache + activations), the load is refused with the
minimum size instead of silently exceeding the budget. A partial split ("keep
X% of the weights in RAM") needs the planned expert-slot cache; until then a
budget only makes sense for models that are larger than RAM. `--weights-ram P`
is the same budget expressed as a percentage of the GGUF file (P=100 keeps the
historical in-RAM load).

---

## Supported models

| Family | GGUF architecture | Notes |
|---|---|---|
| Qwen3 dense | `qwen3` | GQA, full attention |
| Qwen3 MoE | `qwen3moe` | routed experts |
| Qwen3-Next | `qwen3next` | hybrid SSM + attention |
| Qwen3.5 | `qwen35` | SSM layers, partial support |
| Qwen3.5 MoE | `qwen35moe` | hybrid, separate alpha/beta |
| Qwen3.8-Flash-Next / Qwen4-35B-A3B (Qwen4-class) | `qwen4exp` | hybrid GDN + attention, hyper-connections, PLE n-gram embeddings, 256-expert MoE; MTP validated (`--no-mtp` opts out), 1M context not claimed |
| LFM2.5 | `lfm2moe` | shortconv + attention |
| MiniCPM5-15B-A2.5B | `minicpm5_moe` | 1 dense + 27 MoE layers, 160 experts top-16, shared FFN, gated attention |
| Flint-style | `flint` | dense + 256-expert MoE |
| Inkling 2 Mini | `inkling2_loop` | 24 layers (20 SWA + 4 full), 128 experts top-8, 3-pass loop (6..18 ×3), 48 KV/conv slots. M1 is validated against a q8 reference; exact f16/f32 parity is Planned (M2 INK-061) |

Quantization: Q8_0, Q2_K/Q3_K/Q4_K/Q5_K/Q6_K, IQ1/IQ2/IQ3 variants, F16.

**Qwen4-35B-A3B GGUF** (official GSQ-RCO quants):
[ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) -
architecture `qwen4exp`; split GGUFs (IQ2_S ~12.5 GB, IQ3_XXS ~14.5 GB). Pick
the model file and pass the n-gram/PLE shard with `--ple`. Choose a quant that
fits your AMD VRAM/RAM. MTP speculative decoding is validated for this model (on
by default, `--no-mtp` disables); 1M context is not claimed.

Run `aultrai.exe --info --model file.gguf` to see what the engine read before
any weights are allocated. More in [models/README.md](models/README.md).

---

## Tests

All model-level tests need a real GGUF file (no model is bundled):

```bat
aultrai.exe --selftest --model model.gguf
aultrai.exe --test-prefill "hello world" --model model.gguf
tests\vk\build_vk.bat && build\vk\vk_main.exe
```

The Vk harness runs GEMM/attention/SSM/elementwise cases with its own tiny
Vulkan context.

Full inventory, exact commands, per-layer meters and the known gaps:
[TESTING.md](TESTING.md).

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `glslc not found` | Set `VULKAN_SDK` to a Vulkan SDK 1.4+ install and rebuild |
| `Cannot open model file` | Pass `--model` with a path to an existing `.gguf` |
| `Missing tensor ...` | Architecture not supported yet; check `--info` output |
| Out of memory | Use `--auto-memory --cache-gb N` (disk streaming) or `--layers N` |
| Slow first token on big model | Expected in streaming mode: page cache is cold |
| `VkResult -4` / driver reset | Reduce budget/context; avoid forcing atypical driver paths |

---

## Project layout

```
src/            engine core: GGUF, tokenizer, sampler, model graph, CLI
src/vk/         Vulkan context, buffers, 182 compute shaders (.comp)
src/server/     HTTP server, OpenAI routes, web UI bundle
tests/vk/       Vulkan test harness
web/            web chat UI sources
tools/          build helpers (SPIR-V embed, web UI bundle)
docs/           web UI screenshot (README)
```

## Architecture

The runtime is one executable: HTTP/SSE front end, model engine, and Vulkan
compute backend. Model files stay on disk as GGUF plus the packed `.aultrai`
weight blob; the PLE/n-gram table is separate.

```mermaid
flowchart TD
  C["Browser UI /<br/>OpenAI-compatible editors"] --> HTTP["HTTP server<br/>25/25 checks ✅"]
  HTTP --> TPL["chat template +<br/>tool parsing<br/>47/47 checks ✅"]
  TPL --> ENG["engine: prefill, decode, MTP<br/>7/25 run · 18 not run"]
  ENG --> Q["quant / codecs<br/>8/8 checks ✅"]
  Q --> VK["Vulkan backend<br/>132/132 cases ✅"]
  VK --> SH["182 shaders / kernels<br/>132/132 indirect"]
  SH --> F["GGUF + .aultrai + PLE<br/>no direct suite (n/a)"]
  ENG --> F
  HTTP --> WEB["embedded web UI<br/>no direct suite (n/a)"]

  classDef pass fill:#d4edda,stroke:#2e7d32,color:#1b5e20
  classDef partial fill:#fff3cd,stroke:#b7791f,color:#744210
  classDef indirect fill:#e3f2fd,stroke:#1565c0,color:#0d47a1
  classDef none fill:#e2e8f0,stroke:#718096,color:#2d3748
  class HTTP,TPL,Q,VK pass
  class ENG partial
  class SH indirect
  class C,WEB,F none
```

Layer status snapshot: **333/351 automated checks pass**, 2026-12-07 07:16
Europe/Bratislava, code commit `43bcb90`. Reference assets are not part of that
total: 237 numeric `.f32` reference tensors, 21 JSON fixtures/manifests, 14 tiny
GGUF fixtures, 704 Inkling loader manifest entries and 182 compute shaders.
The engine row is yellow because 18 runtime probes were not run in this snapshot
and prefill parity is not exact; the shader row is blue/indirect because the 132
VK cases cover the dispatched subset, not every bench/debug shader individually;
the web UI, GGUF/blob and PLE paths have no direct suite in this checkout. See [Architecture → Layer status](docs/ARCHITECTURE.md#layer-status)
for the full table, [Reference assets](TESTING.md#reference-assets) for the asset
list and [TESTING.md](TESTING.md) for the commands and gaps.

More detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (request lifecycle,
memory model, kernel dispatch, test pipeline).

## Roadmap

**Shipped:** native Inkling 2 Mini (`inkling2_loop`) support (M1, q8-validated).
Exact f16/f32 parity remains planned as INK-061 (M2). Linux / Xubuntu 24.04+
x86-64 is a supported build target (CMake, Vulkan 1.4 + Mesa RADV, `.deb` and
portable tarball).

1. **ROCm/HIP backend** (AMD Instinct and Ryzen AI).
2. Cooperative-matrix flash-attention prefill; faster cold start.
3. More architectures and quantization formats.
4. Device-local memory for discrete AMD GPUs and larger APUs (Strix Point /
   Strix Halo), so weights and KV stay in VRAM instead of the host heap.
5. **macOS / Metal**: a Metal backend variant is planned, conditional on
   available Mac hardware for validation; no ETA.


## Disclaimer

Use at your own risk. The authors and [FORCECODE](https://forcecode.sk) accept
**no liability** for hardware damage, data loss, power/thermal effects, model
outputs, or any illegal or harmful use of the engine by third parties. You are
solely responsible for how you use the software and any model you load.
See [DISCLAIMER.md](DISCLAIMER.md).

## License

MIT - see [LICENSE](LICENSE). Third-party components:
[THIRD_PARTY.md](THIRD_PARTY.md). Model files keep their own licenses.

Built by [FORCECODE](https://forcecode.sk) - forcecode.sk.
