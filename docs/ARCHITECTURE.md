# Architecture

Aultrai Engine is a single native C++20 executable that runs GGUF language
models on an AMD GPU through Vulkan compute. The current backend is **Vulkan
1.4 on AMD Radeon hardware** (Windows with the AMD driver, Linux with Mesa
RADV). There is no Python, no inference framework and no separate model server
at runtime.

This page describes the code in this checkout and the tests that cover each
layer.

## Layer status

The meters are a snapshot from the reference AMD machine. Green means the
executed suite passed; yellow means indirect coverage or a known partial gate;
grey means there is no direct automated suite in this checkout. The TOTAL row
counts automated checks only; reference assets are listed separately.

| Layer | Responsibility | Automated suite(s) | Automated checks | Meter | Notes |
|---|---|---|---:|---|---|
| **Platform / GGUF I/O** | `src/platform_*.cpp`, `src/gguf.cpp` | `aultrai_platform_test`, `aultrai_gguf` | 114/114 checks | 🟩🟩🟩🟩🟩 100% | 87 platform + 27 GGUF source check sites; 283 + 15 executed checks passed |
| **CLI / HTTP server** | `src/main.cpp`, `src/cli_cmds.cpp`, `src/server/` | `tests\test_info.ps1`, `aultrai_server_chat` | 25/25 checks | 🟩🟩🟩🟩🟩 100% | 14 server chat/SSE sites + 11 `--info` script assertions |
| **Engine / model runtime** | `src/model/` decode, prefill, MTP, sampler, weights | `loader_check`, `test_stream_policy`, `--selftest`, `--test-prefill` | 7/25 checks | 🟨🟨🟨🟨🟨 28% | 7 stream-policy sites pass; 18 runtime probes (17 selftest + 1 prefill) are not fully green; 704/704 manifest entries (assets) pass separately; prefill rel 0.0717 |
| **Quant / codecs** | `src/model/quant.cpp`, repack/blob | `aultrai_quant` | 8/8 checks | 🟩🟩🟩🟩🟩 100% | 8 codec check sites; 15/15 Inkling quant types audited |
| **Vulkan backend** | `src/vk/vk_ctx.cpp`, buffers, host import, dispatcher | `vk_main.exe` kernel suite | 132/132 cases | 🟩🟩🟩🟩🟩 100% | 50 registered + 82 legacy cases; 224 reported rows, 0 failures |
| **Shaders / kernels** | `src/vk/kernels/*.comp` -> SPIR-V | `vk_main.exe` (indirect; no per-shader suite) | 132/132 indirect | ℹ️ indirect | 182 shaders are assets; the 132/132 VK cases cover the dispatched subset, not bench/debug shaders individually; not double-counted in the total |
| **Tokenizer / chat template** | `src/tokenizer.cpp`, `src/server/chat_msg.cpp`, tools | `aultrai_chat`, `tests\test_tokenizer.ps1` | 47/47 checks | 🟩🟩🟩🟩🟩 100% | 20 chat-render sites + 20 tokenizer prompts + 6 script chat assertions + 1 no-BOS check |
| **Web UI** | `web/`, bundled `webui_html.h` | no direct suite | n/a | ℹ️ n/a | Served-path smoke exists only in the Linux hardware script, not in this checkout |
| **TOTAL** | all architecture layers | VK cases + C++ check sites + script assertions + runtime probes | **333/351 automated checks** | 🟨🟨🟨🟨🟨 95% | checks only; reference assets are listed separately below |

Last updated: 2026-12-07 07:16 Europe/Bratislava, code commit 43bcb90

### Reference assets

These are test inputs, not test cases; they are not summed into the automated-check total.

| Asset | Count | Used for |
|---|---:|---|
| Numeric `.f32` fixtures | 237 | 7.16 MiB: 126 Inkling loop + 87 pass0 + 24 layer0 tensors compared by parity probes |
| JSON fixtures/manifests | 21 | Case lists, reference manifests and timing baselines read by the test runners |
| Tiny GGUF fixtures | 14 | Malformed and positive loader fixtures; no tensor data (703,440 bytes total) |
| Inkling loader manifest entries | 704 | Expected tensor names/shapes compared 1:1 by `loader_check` |
| GLSL compute shaders | 182 | `.comp` sources compiled to SPIR-V; production dispatch plus tuning/debug shaders |

Source scan: 132 VK cases (50 registered + 82 legacy), 237 `.f32` fixtures (7.16 MiB), 21 JSON files, 14 tiny GGUF fixtures, 182 `.comp` shaders, 17 `--selftest` probe sites.
Method: one automated check is one VK case, one C++ `CHECK`/`check`/`ok` source site, one script assertion, or one runtime probe. Reference assets are not summed into the total.
C++ source check sites (loops expand at runtime): platform 87, gguf 27, chat 20, server 14, quant 8, stream 7, loader 0.

**Automation.** This table is a manual snapshot. `tools/test_inventory.py`
regenerates it from the source tree plus `tests/inventory_results.json`; the
same script is intended to run in the build/release pipeline later. No CI change
is part of this snapshot. The exact commands and per-suite results are in
[TESTING.md](../TESTING.md).

## System overview

```mermaid
flowchart TD
  subgraph Clients["Clients"]
    UI["Browser UI<br/>embedded web/"]
    ED["OpenAI-compatible<br/>editors / curl"]
  end
  subgraph Server["HTTP server"]
    HTTP["routes /v1 + /api<br/>25/25 checks ✅"]
    SSE["SSE writer<br/>oai_chunk"]
    TPL["chat template +<br/>tool parsing"]
  end
  subgraph Engine["Engine / model runtime"]
    GEN["generate<br/>7/25 checks ⚠"]
    PRE["prefill ≤512 tokens"]
    DEC["decode + MTP<br/>spec_round"]
    SAMP["sampler"]
  end
  subgraph Quant["Quant / codecs"]
    Q["GGUF types, repack<br/>8/8 checks ✅"]
  end
  subgraph VK["Vulkan backend"]
    VC["VkCtx<br/>132/132 cases ✅"]
  end
  subgraph SH["Shaders / kernels"]
    K["182 .comp → SPIR-V<br/>0/0 direct ⚠"]
  end
  subgraph Files["Model files"]
    GG["GGUF<br/>no direct suite ⬜"]
    BL[".aultrai blob<br/>no direct suite ⬜"]
    PLE["PLE / n-gram<br/>no direct suite ⬜"]
  end

  UI --> HTTP
  ED --> HTTP
  HTTP --> TPL
  HTTP --> SSE
  SSE --> UI
  TPL --> GEN
  GEN --> PRE
  GEN --> DEC
  DEC --> SAMP
  GEN --> Q
  Q --> VC
  VC --> K
  K --> BL
  GEN --> GG
  DEC --> PLE

  classDef pass fill:#d4edda,stroke:#2e7d32,color:#1b5e20
  classDef partial fill:#fff3cd,stroke:#b7791f,color:#744210
  classDef none fill:#e2e8f0,stroke:#718096,color:#2d3748
  class HTTP,SSE,TPL,Q,VC pass
  class GEN,PRE,DEC,SAMP,K partial
  class UI,ED,GG,BL,PLE none
```

## Source map

| Path | Responsibility |
|---|---|
| `src/main.cpp`, `src/cli_cmds.cpp` | CLI parsing, one-shot commands, `--serve` bootstrap |
| `src/gguf.{h,cpp}` | GGUF reader, metadata, tensor table, mmap-backed data |
| `src/tokenizer.{h,cpp}` | BPE tokenizer, chat templates, tool-call rendering |
| `src/model/` | engine: config, weights/repack, graphs, prefill/decode, MTP, sampler, self-tests |
| `src/vk/` | `VkCtx`, buffers, host import, descriptor set, pipeline cache |
| `src/vk/kernels/*.comp` | 182 GLSL compute shaders (production, tuning and debug) |
| `src/server/` | HTTP routes, OpenAI JSON/SSE, tool parsing, embedded web UI |
| `src/platform_*.cpp` | Windows / POSIX file mapping, memory info, process control |
| `web/` | web chat UI sources, bundled into `src/server/webui_html.h` |
| `tests/` | Vulkan kernel harness, C++ suites, numeric fixtures, PowerShell/Linux runners |

`src/model/` is split by responsibility rather than by model: `runtime.cpp`
(embed/decode/prefill), `graph_pre.cpp` / `graph_pre_moe.cpp` (layer graphs),
`graph_seq.cpp`, `graph_inkling*.cpp`, `mtp.cpp`, `sampling.cpp`, `weights.cpp`,
`repack*.cpp`, `selftest*.cpp`. There is no interpreter and no per-model source
file; architecture differences are expressed as capability flags and graph
emitters.

## Architecture resolution and metadata

`Engine::load_config` (`src/model/config.cpp`) resolves a GGUF architecture
into an internal row in two steps:

- **`meta_arch_`** keeps the file's own `general.architecture` string. Every
  metadata read is prefixed with it (`llama.block_count`,
  `qwen2.attention.head_count`, `qwen2.rope.freq_base`, ...), so dimensions,
  RoPE settings and epsilon always come from the file - never from constants
  tied to an internal row name.
- **`arch_`** is the internal row that carries the capability flags and drives
  the graph. Most files keep their GGUF name. Dense `llama` files are mapped by
  tokenizer: `minicpm5` goes to the MiniCPM5 dense row, the llama3 BPE family
  (`llama-bpe`, `llama3`, `llama-v3`) to the generic llama dense row. `qwen2`
  has its own row.

One predicate, `engine_supports_arch(name)` / `engine_supports_arch(name,
pre)`, is the gate for the loader, `--info`, the model picker
(`src/server/models.cpp`) and auto-fit, so a card cannot claim support that
the loader would refuse (or the other way round).

The dense rows are plain RoPE transformers with no q/k RMSNorm; `qwen2` adds
learned Q/K/V biases. Per-architecture checks refuse instead of silently
dropping what the graph cannot run: sliding-window attention on a dense llama
file, MoE or gated-attention tensors on a dense row, q/k norm tensors or an MTP
block on `qwen2`, and a `qwen2` layer missing any of its three biases.
`qwen2moe` has no row and stays unsupported.

## Process and concurrency

- One process owns one `Engine` and one `VkCtx` (one Vulkan device and one
  compute queue). A second launch detects the running instance through a named
  mutex on Windows or `server.lock` on POSIX and opens the existing UI.
- The HTTP server is vendored `cpp-httplib` with a 16-thread task pool.
  `App::eng` is a `std::timed_mutex` that serializes generation and model
  reloads. There is no continuous batching: a second generation request waits,
  and an SSE response holds the engine for the duration of the stream.
- Model loading runs on a background thread (`App::start_load`) so the HTTP
  request returns immediately and the UI can poll `/api/info` and
  `/api/load/status`.
- GPU work is recorded into command buffers and submitted to the single queue.
  `VkCtx` owns a reusable command buffer, one descriptor set with a fixed
  32-binding layout, and a pipeline cache loaded/saved on disk.
- `/api/stop` sets a global stop flag that every generation loop polls; it is
  not process termination.

## Request lifecycle

```mermaid
sequenceDiagram
  autonumber
  participant C as Client
  participant R as route_v1_chat
  participant T as Tokenizer
  participant E as Engine
  participant M as MTP spec_round
  participant V as Vulkan
  participant S as SSE

  C->>R: POST /v1/chat/completions
  R->>T: chat_prompt(messages, tools)
  T-->>R: token ids
  R->>E: generate(ids, max_tokens, sampler args)
  E->>V: prefill chunks (≤512 tokens)
  V-->>E: KV + logits
  E->>E: sample first token
  loop until EOS / max_tokens / stop
    alt nextn block present
      E->>M: mtp_draft(n)
      M->>V: verify [pending, draft 0..n-1]
      V-->>M: n+1 logits rows
      M-->>E: accepted prefix
      E->>E: restore rejected KV / state rows
    else plain decode
      E->>V: run_token (M=1)
      V-->>E: logits
      E->>E: sample / penalties
    end
    E->>S: delta text or tool delta
    S-->>C: SSE data
  end
  E-->>R: GenOut (text, usage, timings)
  R-->>C: finish_reason + usage / tool_calls
```

For `POST /v1/chat/completions` (`src/server/routes_v1.cpp`):

1. **Parse and authorize.** `route_v1_chat` rejects invalid JSON and returns
   `503` while the model is loading or absent. The engine mutex is try-locked
   briefly to copy tokenizer flags without waiting for a multi-GB load.
2. **Render the prompt.** Messages and tool definitions are converted with
   `parse_chat_messages`, then `Tokenizer::chat_prompt` produces the exact
   model-specific template (Qwen, LFM, Inkling, ...). Tool schemas are rendered
   by `src/server/tools.cpp`.
3. **Tokenize and check context.** `Tokenizer::encode` returns token ids;
   `ctx_check` rejects a prompt that already fills the context and clamps
   `max_tokens` to the room left in the KV cache.
4. **Generate.** `gen_run` calls `Engine::generate`, which resets state,
   prefills the prompt, and enters either the MTP speculative loop or the plain
   decode loop.
5. **Decode.** `Engine::prefill` writes the prompt KV in chunks of at most
   `kPrefillMax = 512` tokens. Decode uses `Engine::run_token` (M=1 graph). With
   a nextn/MTP block, `Engine::spec_round` drafts up to `kMaxDraft = 4` tokens,
   verifies them in one batched trunk pass, and lets the target sampler decide
   every row. Rejected rows restore KV/state history.
6. **Sample and stream.** `Engine::sample` applies temperature, top-k, top-p,
   presence/frequency and repetition penalties (the penalties also run on every
   MTP verify row). `gen_run` splits reasoning text, tool calls and visible
   text, then writes SSE events through `oai_chunk.cpp`. A stop string can hold
   back trailing bytes until it is certain. The server fills omitted sampling
   fields from `src/server/sampling_defaults.cpp`: MiniCPM5 (`minicpm5_moe`) gets
   the vendor values for its thinking/non-thinking mode, every other
   architecture keeps the legacy 0.7 / 0.9 / 40 neutral defaults.
7. **Finish.** The response reports `finish_reason`, `usage`, timings, and
   `tool_calls` when the parser found a complete call. `note_gen_stats` updates
   the counters exposed by `/metrics`.

The non-streaming path returns one JSON body. The streaming path uses the same
route with `"stream": true`; both share `gen_run` and the same sampler.

## Tool-call parsing in the stream

Tool calls arrive in the model's own format, so `src/server/tools.cpp` is a
family of parsers behind `parse_tool_call`: `<tool_call>` XML
(`<function=name><parameter=k>`), MiniCPM5
`<function name=...><param name=...>`, LFM, Inkling, and a JSON object
(`{"name":..., "arguments":{...}}`). Chat templates are rendered per
architecture in `src/tokenizer.cpp` / `src/server/chat_msg.cpp`; the
DeepSeek-R1 distill templates are selected from the file's own
`tokenizer.chat_template`, not from its name.

Streaming cannot wait for the whole answer. `src/server/gen.cpp` keeps a
buffer, finds the earliest call start, and emits the text before it:

- `scan_json_tool_call(buf, final)` is the bare-JSON half. It finds the
  earliest plausible `{` (a following quote after whitespace) or a `json` code
  fence, whichever comes first, and returns `pending` while the object is
  still open so a call split across tokens is not leaked as text.
- A complete object is accepted only through a strict gate: a non-empty call
  name plus one of `arguments` / `parameters` / `args` / `input`. Ordinary
  JSON in prose - `{"name":"Alice","age":3}` - therefore stays text.
- An accepted call becomes a `tool_calls` delta in the SSE stream; the tool
  result is appended to the conversation for the next round. A call that never
  completes is flushed as text at the end instead of being dropped.

The UI side (`web/app.js`, `web/ws_sandbox.js`):

- **Path mapping.** Before a `ws_*` call goes out, `web/ws_sandbox.js` maps the
  model's path into `chats/<conversation id>/`: backslashes become `/`, a drive
  letter and leading slashes are stripped, `.` and `..` segments are dropped
  (never popped), and repeated `chats/<id>/` or `workspace/` prefixes are
  collapsed. The server still validates the final relative path.
- **File-request detection.** A creation verb plus a file/app artifact marks
  the turn as a file request; the text is diacritic-folded first so Slovak
  requests ("napíš", "vytvor", "hru") match like English ones.
- **Prose retry and salvage.** If a file request comes back as prose, the UI
  retries once with a direct `ws_write` instruction. If it still does, fenced
  code blocks are extracted and written into the workspace as real files
  (filename from the fence info, a `file:`/`path:` comment, nearby text, or the
  language default), and the answer says what was saved. A plain question
  never triggers this.

A summary of what models do badly here is in [LIMITS.md](LIMITS.md).

## Prefill and speculative decode

- **Prefill** is chunked, not one giant dispatch. The default is 512 tokens per
  chunk (`Engine::kPrefillMax`), which bounds activation memory and keeps the
  grouped expert path efficient. The grouped exact expert GEMM
  (`moe_gemm_*_mg16`, LDS-staged activation block) is on by default for the
  mixed-format expert layers; `AULTRAI_NO_MOE_GROUPED` restores the per-token
  batched GEMV. Hybrid and Qwen4-class models can fall back to
  the sequential path when the batched graph would drift from decode; the
  environment switches `AULTRAI_NO_BATCHED_PREFILL` and `AULTRAI_MOE_NO_BATCH`
  exist for A/B diagnosis, not as normal user options.
- **Plain decode** runs the same graph with one row, one weight read per layer.
  On a memory-bound integrated GPU this is the bandwidth-limited path.
- **MTP** is enabled by default when the GGUF contains a nextn/MTP block. The
  draft head proposes N tokens; the trunk verifies `[pending, draft 0..N-1]` in
  one pass and the target sampler decides each row. Greedy output is therefore
  token-for-token identical to the non-MTP path. `--no-mtp` forces plain decode.
  If acceptance stays below break-even, `generate` disables speculation for the
  rest of the request.
- The batch is capped by `cfg.ctx`; the verify graph refuses to run past the KV
  cache and falls back to plain decode instead of corrupting state.

## Memory model

```mermaid
flowchart TD
  subgraph Host["Host RAM (process + OS page cache)"]
    GG["GGUF mmap<br/>metadata + tokenizer"]
    BL[".aultrai weight blob<br/>mmap, ~model size"]
    PC["OS page cache<br/>resident weight pages"]
    PLE["PLE / n-gram table<br/>host copy or mmap"]
    CPU["CPU fallback layers<br/>AVX-512 VNNI"]
  end
  subgraph UMA["UMA / GPU-visible memory"]
    W["imported weight windows<br/>VK_EXT_external_memory_host<br/>2 GiB chunks"]
    KV["KV cache kc_ / vc_<br/>F16, layers × kv_heads × ctx"]
    ACT["activation arena act_<br/>fixed offsets, reused per token"]
    DYN["dyn_ / scratch /<br/>pipeline cache"]
  end
  subgraph Disc["Discrete AMD (not current target)"]
    DEV["device-local allocations<br/>VkCtx::alloc"]
  end

  GG --> PC
  BL --> PC
  PC --> W
  W --> KV
  KV --> ACT
  ACT --> DYN
  W --> CPU
  PLE --> ACT
  W -. future placement .-> DEV

  classDef pass fill:#d4edda,stroke:#2e7d32,color:#1b5e20
  classDef none fill:#e2e8f0,stroke:#718096,color:#2d3748
  class PC,W,KV,ACT pass
  class GG,BL,PLE,CPU,DYN,DEV none
```

- **Weights.** On first load the engine packs quantized weights into
  `<model>.gguf.aultrai` next to the GGUF, then mmaps the blob and imports host
  pages into Vulkan with `VK_EXT_external_memory_host`. Import windows are
  2 GiB (`kWqChunkBytes`). On an integrated GPU those pages are the same
  physical RAM the CPU sees; there is no copy into a separate VRAM pool. The
  OS page cache decides which pages stay resident.
- **Budget.** `--cache-gb` / `--ram-budget` / `--weights-ram` size the resident
  set. The budget is enforced fail-closed: weights + scales + KV + activations
  must fit, otherwise the load is refused with the minimum size. A trim thread
  lowers the working set when a budget is active.
- **KV cache.** Two F16 buffers (`kc_`, `vc_`) sized
  `kv_slots * n_kv_heads * ctx * head_dim * 2` bytes. `kv_slots` accounts for
  physical layers and, for looped models, loop passes. `kv_store` /
  `kv_store_batch` write rows; `attn_decode` and `attn_prefill*` read them.
- **Activations.** One fixed `act_` arena with named offsets (`X`, `XB`, `Q`,
  `K`, `V`, `ATT`, `ML`, `UP`, `OUT`, `LOGITS`, `PLE_EMB`, `PLE_HIST`, ...).
  Reusing offsets avoids per-token allocation. The arena is allocated with the
  `cpu_read` hint where the host samples logits every token.
- **PLE / n-gram table.** Qwen4-class models read one lookup row per token
  (`Engine::ple_row`). By default the table is copied into host RAM (up to
  16 GiB); `AULTRAI_PLE_MMAP=1` keeps it mmap'd and trades load time for page
  faults. It is not a matrix product.
- **CPU fallback.** `--layers N`, a RAM budget, or a partially loaded model can
  leave later layers on the CPU. Those use AVX-512/VNNI kernels; the GPU graph
  and CPU path share the same quantized block formats.
- **Device-local memory.** `VkCtx::alloc` can select device-local memory, but the
  current target is UMA. Discrete-GPU weight/KV placement is not implemented.

## Kernels and dispatch

```mermaid
flowchart LR
  subgraph Q["Quant formats (GGUF type ids)"]
    Q8["Q8_0 / F16"]
    QK["Q2_K .. Q6_K"]
    IQ["IQ1 / IQ2 / IQ3"]
  end
  subgraph Matrix["Matrix kernels"]
    GEMV["GEMV<br/>M=1 decode"]
    GEMM["GEMM<br/>batched prefill"]
    MOE["MoE<br/>route / sort / grouped"]
    CM["F16 cooperative matrix<br/>optional"]
  end
  subgraph Seq["Sequence kernels"]
    ATT["attention<br/>attn_decode / attn_prefill"]
    SSM["GDN / SSM<br/>ssm_scan / ssm_conv"]
    LOOP["Inkling loop<br/>loop_* / shortconv"]
  end
  subgraph Elem["Elementwise / control"]
    RMS["rmsnorm / rope / swiglu"]
    AUX["kv_store / argmax / quantize"]
    PL["PLE lookup"]
  end

  Q8 --> GEMV
  QK --> GEMV
  IQ --> GEMV
  GEMV --> GEMM
  QK --> CM
  GEMM --> MOE
  GEMV --> MOE
  GEMM --> ATT
  SSM --> ATT
  RMS --> ATT
  AUX --> ATT
  PL --> RMS

  classDef pass fill:#d4edda,stroke:#2e7d32,color:#1b5e20
  classDef partial fill:#fff3cd,stroke:#b7791f,color:#744210
  class Q8,QK,IQ,GEMV,GEMM,MOE,ATT,SSM,RMS,AUX pass
  class CM,LOOP,PL partial
```

`src/vk/kernels` contains 182 `.comp` files. They include production kernels,
benchmark shaders and debug helpers; the production dispatch is selected in
`src/model/pipes.cpp`:

| Family | Examples | Used for |
|---|---|---|
| GEMV | `gemv_q8_0`, `gemv_q4k`, `gemv_q6k`, `gemv_iq2*`, `gemv_iq3*` | M=1 decode |
| GEMM | `gemm_q4k`, `gemm_q6k`, `gemm_iq2*`, `gemm_*_n2` | batched prefill |
| MoE | `gemv_*_moe`, `gemv_{q4k,q6k}_moe_b2`, `moe_gemm_*`, `moe_route`, `moe_sort_b`, `moe_reduce` | routed experts (the two-experts-per-warp `_b2` GEMV is the default; `AULTRAI_NO_MOE_GEMV2` restores `_b`) |
| Attention | `attn_decode`, `attn_prefill`, `attn_prefill2`, `attn_prefill3`, `attn_gate` | KV attention |
| GDN / SSM | `ssm_scan*`, `ssm_conv`, `ssm_norm`, `ssm_prep` | hybrid state-space layers |
| Elementwise | `rmsnorm`, `rope`, `swiglu`, `add`, `mix`, `bias_add`, `copy*` | layer plumbing |
| Quant/control | `quantize_q8_0`, `kv_store*`, `argmax` | activation quant, cache, sampling |
| Cooperative matrix | `gemm_f16_cm*`, `gemm_q6k_cm`, `moe_gemm_q4k_cm*` | optional F16 HGEMM path |

On GQA-16 / `head_dim` 128 prefill, attention defaults to `attn_prefill3`
(the tiled K/V pass shared by all 16 heads of a KV group); set
`AULTRAI_NO_ATTN16` to restore the older `attn_prefill`/`attn_prefill2` path.

The dispatcher maps GGUF type ids to pipelines in `Engine::gemv_pipe`,
`Engine::gemm_pipe`, `Engine::moe_pipe_decode`, `Engine::moe_pipe_batch` and
`Engine::moe_pipe_grouped`. F16 cooperative matrices and DP4A are optional
device capabilities, detected in `VkCtx::init`; when absent the engine keeps
the integer/float kernels. Native IQ formats decode blocks inside the shader;
formats without a native path are requantized to Q8_0 at load time.

`qwen2` adds learned Q/K/V biases after the QKV projection. At repack the three
vectors are fused into one `[q|k|v]` bias in QKV row order
(`src/model/repack.cpp`), and `bias_add.comp` is dispatched once per token in
decode (`graph_seq.cpp`) and once per prefill row tile (`graph_pre.cpp`), on
the `qkv_bias` step.

## HTTP surface

| Method | Path | Purpose |
|---|---|---|
| POST | `/v1/chat/completions` | OpenAI chat, JSON or SSE |
| POST | `/v1/completions` | OpenAI text completion |
| GET | `/v1/models`, `/api/v1/models` | model list |
| GET | `/metrics` | counters, timings, context state |
| GET | `/health` | liveness and version |
| GET | `/` and static assets | embedded web UI |
| GET | `/api/models` | model directory scan |
| POST | `/api/load`, `/api/stop`, `/api/resume` | model lifecycle |
| GET | `/api/load/status`, `/api/info` | load progress and engine info |
| POST/GET | `/api/chat`, `/api/fetch`, `/api/search` | UI chat and optional web tools |
| POST | `/api/pick-model`, `/api/pick-ple` | native file pickers |
| GET/POST | `/api/extension/version`, `/api/extension/update` | editor extension helper |

The server binds `127.0.0.1` by default, stores the chosen host/port in
`server.json`, and walks to the nearest free port in 8080..8100 if the requested
port is busy.

## Build and packaging

Windows (`build.bat`):

1. `glslc --target-env=vulkan1.3 -O` every `src\vk\kernels\*.comp` to SPIR-V.
2. `tools\embed_spv.py` embeds the SPIR-V into `build\shaders_spv.h`.
3. `tools\build_webui.py` bundles `web\` into `src\server\webui_html.h`.
4. MSVC compiles C++20 with `/O2 /Ob3 /Oi /Ot /LTCG`, static CRT, and links one
   `aultrai.exe`.

Linux uses CMake presets (`linux-release`, `linux-gcc`, `linux-clang`), the
same shader/UI generation, and either libcurl or WinHTTP for outbound HTTP.
`scripts/package_linux.sh` and `scripts/package_windows.ps1` produce the
portable archives. The public CI builds and packages only; it does not run AMD
RADV hardware tests.

## Test pipeline

```mermaid
flowchart TD
  B["build.bat / CMake<br/>182 shaders → SPIR-V"] --> P["ctest -L portable<br/>platform · gguf · quant"]
  B --> W["windows.yml<br/>build + upload only"]
  P --> G["ctest -L gpu<br/>vk_main 132/132 ✅"]
  G --> R["numeric fixtures<br/>237 .f32 · 21 JSON"]
  R --> S["model-gated C++<br/>chat 20 sites · server 14 sites<br/>loader 704 assets"]
  S --> T["script checks<br/>tokenizer 47 · info 11"]
  T --> F["manual perf gates<br/>run_vk 12% · micro 15%"]
  W -. no tests .-> P

  classDef pass fill:#d4edda,stroke:#2e7d32,color:#1b5e20
  classDef partial fill:#fff3cd,stroke:#b7791f,color:#744210
  classDef none fill:#e2e8f0,stroke:#718096,color:#2d3748
  class B,P,G,S,T pass
  class R partial
  class W,F none
```

The public CI builds on Windows and runs the portable/gpu CTest labels on
Linux with lavapipe; it does not run AMD RADV hardware tests or the perf gates.
See [TESTING.md](../TESTING.md) for the exact commands and skip rules.

## Limits and open gaps

These are current implementation limits:

- **One request at a time.** Generation is serialized. There is no paged KV
  manager and no continuous batching.
- **Dense attention above the sparse budget.** The Qwen sparse-attention
  indexer is not implemented; above roughly 2k tokens the engine runs dense
  attention. Long-context quality beyond the trained sparse budget is not
  validated, and 1M context is not claimed.
- **MTP is model-specific.** Speculation is active only for files with a nextn
  block and is tuned on Qwen4-35B-A3B. Other files log one line and decode
  normally.
- **Inkling parity.** The loader/loop/tokenizer path is validated against
  pinned fixtures, but exact f16/f32 parity is not complete. Inkling also runs
  the M=1 graph for prefill (no batched prefill graph).
- **UMA first.** Host-imported weights are the supported path. Device-local
  weight/KV placement for discrete AMD cards, ROCm/HIP, and macOS/MoltenVK are
  not implemented in this checkout.
- **Qwen3.5 is partial.** The README's support table is authoritative for which
  architectures load.
- **Dense llama/qwen2 coverage is sample-based.** The rows are tokenizer-gated
  and verified on the sample GGUFs on disk; sliding-window llama files are not
  supported and `qwen2moe` has no row.

The test inventory, exact commands and coverage gaps are in
[TESTING.md](../TESTING.md). Measured configurations are in
[VALIDATION.md](../VALIDATION.md) and [PERFORMANCE.md](../PERFORMANCE.md).
