# Testing

This is the test inventory for this checkout. It reports what exists, how it is
run, and what it does not cover. There is no bundled model: every model-level
test needs a GGUF path supplied by the caller.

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
| **Shaders / kernels** | `src/vk/kernels/*.comp` -> SPIR-V | `vk_main.exe` (indirect; no per-shader suite) | 0/0 | 🟨🟨🟨🟨🟨 indirect | 182 shaders are assets; 132/132 VK cases cover the dispatched subset, not bench/debug shaders individually |
| **Tokenizer / chat template** | `src/tokenizer.cpp`, `src/server/chat_msg.cpp`, tools | `aultrai_chat`, `tests\test_tokenizer.ps1` | 47/47 checks | 🟩🟩🟩🟩🟩 100% | 20 chat-render sites + 20 tokenizer prompts + 6 script chat assertions + 1 no-BOS check |
| **Web UI** | `web/`, bundled `webui_html.h` | no direct suite | 0/0 | ⬜⬜⬜⬜⬜ n/a | Served-path smoke exists only in the Linux hardware script, not in this checkout |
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

**Automation.** This is a manual snapshot. `tools/test_inventory.py` scans the
checkout, reads the recorded run results from `tests/inventory_results.json`,
and prints the tables above. The same script is intended to run in the
build/release pipeline later; no CI change is part of this snapshot.

The meter is based on the executed checks, not on architectural completeness.
The engine row is yellow because the load/decode checks pass while the selftest
probes were not run and exact prefill parity is not demonstrated. The shader row
is yellow because the 132 kernel cases exercise the dispatched production
subset, not every benchmark or debug shader separately. The web UI has no direct
suite.

## Snapshot

| Item | Count | How it was counted |
|---|---:|---|
| Vulkan kernel cases registered in `vk_main.exe` | **132** | 82 legacy family entries + 50 `VK_REGISTER_CASE` |
| Vulkan reported correctness rows | **224** | `vk.summary.cases`; several cases report more than one row |
| Vulkan timing baseline entries | **53** | properties in `tests/vk/baseline.json` |
| Numeric reference tensors (`.f32`) | **237** | `Get-ChildItem tests -Recurse -Filter *.f32` |
| Numeric reference size | **7.16 MiB** | sum of the 237 files |
| Test JSON fixtures/manifests | **21** | `tests/**/*.json`, excluding `tests/inventory_results.json` |
| Tiny GGUF fixtures | **14** | `tests/reference/inkling/bad/*.gguf`, 703,440 bytes total |
| C++ test targets in `tests/CMakeLists.txt` | **9** | 8 suites + `aultrai_vk_tests`; `aultrai_micro` is Windows-only and not CTest-registered |
| CTest entries with a model configured | **9** | `build_artifacts`, `platform`, `gguf`, `quant`, `chat`, `stream_policy`, `server_chat`, `loader_check`, `vk` |
| CTest entries with no model | **5** | `build_artifacts`, `platform`, `gguf`, `quant`, `vk` |
| PowerShell test scripts | **17** | `tests/**/*.ps1` |
| Shell test scripts | **6** | `tests/**/*.sh` |
| Batch build/run scripts | **5** | `tests/**/*.bat` |
| Python fixture/compare helpers under `tests` | **9** | `tests/**/*.py` |
| GLSL compute shaders compiled by the build | **182** | `src/vk/kernels/*.comp` (production + tuning/debug) |

The project does **not** claim "thousands of unit tests". The VK suite is 132
case registrations; many cases exercise several shapes or formats internally.

## Counting method

The table is generated with:

```bat
python tools\test_inventory.py --commit 43bcb90
```

The script derives the source counts with these scans:

```powershell
# VK self-registered cases
(Get-ChildItem tests/vk/vk_cases_*.cpp |
  Select-String -Pattern 'VK_REGISTER_CASE' -AllMatches |
  ForEach-Object { $_.Matches.Count } | Measure-Object -Sum).Sum   # 50

# legacy vectors in vk_cases_elem/gemm/attn/ssm.cpp
#   entries of the form {"name", c_fn}                            # 82

# fixtures and shaders
(Get-ChildItem tests -Recurse -Filter *.f32).Count                 # 237
(Get-ChildItem tests -Recurse -Filter *.json).Count                # 21 (+1 results file)
(Get-ChildItem src/vk/kernels -Filter *.comp).Count                # 182
```

C++ source check call sites (`CHECK(`, `check(`, `ok(`; loops expand at
runtime): `test_platform` 87, `test_gguf` 27, `chat_render_test` 20,
`server_chat_test` 14, `quant_test` 8, `test_stream_policy` 7,
`loader_check` 0 (it uses direct failure counters).

One **automated check** is one VK case, one C++ `CHECK`/`check`/`ok` source
site, one script assertion, or one runtime probe. The TOTAL row sums only those
checks. Reference assets — `.f32` fixtures, JSON files, GGUF fixtures, loader
manifest entries and shaders — are listed separately and never added to the
check total. The units are not equal in depth: a VK case may contain several
`h.cmp` assertions, and a C++ site may run inside a loop. A suite that passed is
counted as all of its sites passing; a model-gated probe that was not run is not
counted as passing. Checks run by different suites are counted per suite, so the
same fixture can be exercised from more than one entry point.

The recorded run results live in `tests/inventory_results.json`. Each entry
includes the command that produced it and the printed totals. The source scan
cross-checks the big counts (VK cases, fixtures, shaders); if a source count and
a recorded total disagree, the table must be regenerated rather than edited by
hand.

## 1. Vulkan kernel suite

Build and run:

```bat
build.bat
tests\vk\build_vk.bat
build\vk\vk_main.exe
```

`vk_main.exe` runs the four legacy families first, then every self-registered
case. It prints one JSONL row per report and a final
`{"m":"vk.summary","cases":N,"fails":M}`. Exit code 1 means at least one case
failed its CPU reference. In this snapshot: **132 cases, 224 rows, 0 fails**.

| Family | Cases | Location |
|---|---:|---|
| `cases_elem` | 33 | `tests/vk/vk_cases_elem.cpp` |
| `cases_gemm` | 33 | `tests/vk/vk_cases_gemm.cpp` |
| `cases_attn` | 13 | `tests/vk/vk_cases_attn.cpp` |
| `cases_ssm` | 3 | `tests/vk/vk_cases_ssm.cpp` |
| self-registered Inkling/smoke cases | 50 | `tests/vk/vk_cases_inkling_*.cpp`, `vk_cases_smoke.cpp` |
| **total** | **132** | |

Registry breakdown (50):

| File | Cases |
|---|---:|
| `vk_cases_inkling_attn.cpp` | 6 |
| `vk_cases_inkling_clip.cpp` | 9 |
| `vk_cases_inkling_f32.cpp` | 7 |
| `vk_cases_inkling_loop.cpp` | 4 |
| `vk_cases_inkling_mix.cpp` | 3 |
| `vk_cases_inkling_moe_formats.cpp` | 4 |
| `vk_cases_inkling_moe.cpp` | 3 |
| `vk_cases_inkling_shortconv.cpp` | 4 |
| `vk_cases_inkling_situ.cpp` | 4 |
| `vk_cases_inkling_softcap.cpp` | 5 |
| `vk_cases_smoke.cpp` | 1 |

What the suite covers:

- GEMV/GEMM for Q8_0, Q4_K, Q5_K, Q6_K, Q3_K, Q2_K and native IQ formats,
  including expert-grouped MoE prefill and per-expert decode shapes.
- Attention decode/prefill, long-context decode shapes, KV store, attention
  gate, sliding-window and head-dim variants.
- SSM scan/conv/norm/state, Inkling loop stages, shortconv, SiTU, softcap,
  clipping, hyper-connection and PLE kernels.
- Elementwise and control kernels: RMSNorm, RoPE, SwiGLU, add/mix, copy,
  argmax, routing, quantization, exact-byte cases.

Each case uses the production `VkCtx`, embedded SPIR-V, the 32-binding
descriptor set and production barriers, with synthetic buffers. It is a kernel
and plumbing test, not a model-quality test. The run in this snapshot was on an
AMD Radeon 780M (RDNA3, UMA, 12 CU).

Regression gate:

```powershell
pwsh tests\run_vk.ps1            # correctness + timing comparison
pwsh tests\run_vk.ps1 -Only gemv_q4k
pwsh tests\run_vk.ps1 -Update    # rewrites baseline after review
```

`run_vk.ps1` fails on a correctness row, a missing baseline kernel, a nonzero
exit, or a kernel more than **12% slower** than `tests/vk/baseline.json`. Only
53 of the 132 cases have timing rows; all 132 still gate correctness through the
process exit code.

## 2. Numeric reference fixtures

| Group | `.f32` files | Notes |
|---|---:|---|
| `tests/reference/inkling/loops/P{1,2,3}/loop` | 126 | 42 per prompt: loop stages at layers 6/11/17, passes 1-2 |
| `tests/reference/inkling/pass0/P{1,2,3}` | 87 | 29 per prompt: per-layer outputs, logits, norms |
| `tests/reference/inkling/pass0/P1/layer0` | 24 | layer-0 internals (Q/K/V, MoE gate/up/down, bank, ...) |
| **total** | **237** | 7.16 MiB |

These are little-endian `float32` dumps. The matching manifests
(`fixtures.manifest.json`, `loops/manifest.json`, `pass0/manifest.json`) pin
file sizes and SHA-256 hashes, plus the model hash. The fixtures are audited
without a GPU or an external binary:

```powershell
pwsh tests\inkling_reference.ps1 -Check
pwsh tests\inkling_pass0_reference.ps1 -Check
pwsh tests\inkling_loops_reference.ps1 -Check
pwsh tests\inkling_parity.ps1 -Check
```

`inkling_parity.ps1 -Check` verifies the fixture manifest, hashes and pinned
commit. Its live tokenizer/chat/engine stages need a model and, for the
external-reference stages, a pinned external binary that is not in this
repository. The 21 JSON files include 3 logits files, 3 loop-greedy files,
3 dump descriptors, 4 manifests/case lists, 2 timing baselines and the
remaining prompt/tokenizer/chat fixtures.

## 3. C++ suites

`tests/CMakeLists.txt` builds these targets:

| Target / CTest name | Source | Needs | What it asserts | Snapshot result |
|---|---|---|---|---|
| `aultrai_platform_test` / `platform` | `tests/platform/test_platform.cpp` | none | Page size, RAM/RSS, exe/config/cache paths, file write/read, mmap alignment and offset contract, resize/flush, missing files, UTF-8 paths, >4 GiB sparse map, Windows force-map-fail guard | **283/283 executed (87 source sites)** |
| `aultrai_gguf` / `gguf` | `tests/gguf/test_gguf.cpp` | none (optional model argv) | Synthetic GGUF v2/v3 headers, KV parsing, alignment, tensor table, >4 GiB offsets, truncation and fd cleanup; optional real-model dump | **15/15 executed (27 source sites)** |
| `aultrai_quant` / `quant` | `tests/quant/quant_test.cpp` | optional model | IQ4_NL known blocks against an independent reference, Q2_0 regression, type-coverage audit of an Inkling GGUF; exits 2 when the model is absent | **8/8 checks, 15/15 types** |
| `aultrai_chat` / `chat` | `tests/chat/chat_render_test.cpp` | model | Inkling `chat_prompt` byte-for-byte vs C1-C6 fixtures, effort bounds, tool ids, message parts, unknown roles | **33/33 executed (20 source sites)** |
| `aultrai_server_chat` / `server_chat` | `tests/server/server_chat_test.cpp` | model | Request JSON -> `ChatMsg`/`ChatTool` -> prompt, Inkling parser fields, Qwen/LFM flattening, OpenAI SSE chunk wire shape, per-arch sampling defaults + penalty math | **19/19 executed (14 source sites)** |
| `aultrai_stream_policy` / `stream_policy` | `tests/test_stream_policy.cpp` | model | Deterministic Inkling control-token policy: reasoning vs text vs tool markers, no leaked control tokens | **14/14 markers (7 source sites)** |
| `aultrai_loader_check` / `loader_check` | `tests/inkling/loader_check.cpp` | model | Inkling tensor manifest covers every GGUF tensor 1:1, gate/up split, cache-slot mapping, `wf_` float budget | **704/704 entries (asset, 0 check sites)** |
| `aultrai_micro` (no CTest) | `tests/micro/micro.cpp` | Windows | CPU microbench for JSON, tools, UTF-8, quant and trace paths; not a correctness pass/fail suite | not run in this snapshot |
| `aultrai_vk_tests` / `vk` | `tests/vk/vk_main.cpp` + cases | Vulkan | 132 kernel cases as described above | **132/132 cases** |

Build with CTest wiring (Linux example; use a Visual Studio generator on
Windows if Ninja is not installed):

```sh
cmake --preset linux-release -DAULTRAI_BUILD_TESTS=ON
cmake --build --preset linux-release
ctest --test-dir build/linux-release -L portable --output-on-failure
```

To register the model-gated suites, configure the model path:

```sh
cmake --preset linux-release -DAULTRAI_BUILD_TESTS=ON \
  -DAULTRAI_TEST_MODEL=/models/model.gguf
ctest --test-dir build/linux-release -L model --output-on-failure
```

The `windows-msvc` preset is the CMake equivalent of `build.bat`; `build.bat`
itself is the supported Windows build. The model-gated tests return `2`
(skip) when the model is unavailable, which CTest records as skipped via
`SKIP_RETURN_CODE`.

The per-suite `.bat` files under `tests/chat`, `tests/server` and `tests/quant`
omit `src/platform_win.cpp` and fail to link in this checkout. The CMake targets
include it. For the snapshot above, the suites were built directly with MSVC
and the same source lists plus `src/platform_win.cpp`.

## 4. PowerShell and shell runners

Windows runners (PowerShell 7):

| Command | What it runs |
|---|---|
| `pwsh tests\quant\run_quant.ps1 -Model <gguf>` | `quant_test.exe` |
| `pwsh tests\chat\run_chat.ps1 -Model <gguf>` | `chat_render_test.exe` with `tests/reference/inkling/chat-cases.json` |
| `pwsh tests\server\run_server.ps1 -Model <gguf>` | `server_chat_test.exe` |
| `build\server\server_chat_test.exe --unit-only` | MiniCPM5 tool system block, `<param>`/CDATA parsing, assistant history render, per-arch sampling defaults, presence/frequency/repetition math (no model needed) |
| `pwsh tests\test_stream_policy.ps1 -Model <gguf>` | builds and runs `test_stream_policy.exe` |
| `pwsh tests\run_inkling_loader.ps1 -Model <gguf>` | builds and runs `loader_check.exe` |
| `pwsh tests\test_tokenizer.ps1 -Model <gguf> -Inkling -Exe .\aultrai.exe` | 20 tokenizer prompts + 6 chat cases + no-BOS check; exit 2 on missing model/fixtures |
| `ctest -R minicpm5_tokenizer` (configure with `-DAULTRAI_TEST_MINICPM5=<MiniCPM5 gguf>`) | 6 strings against pinned reference ids, including the BOS that `add_bos_token` prepends |
| `pwsh tests\test_info.ps1 -Model <inkling> -OtherModel <other>` | `--info` fields (arch, layers, heads, experts, SWA, loop, vocab, shortconv, no-rope) |
| `pwsh tests\inkling_errors.ps1` | 15 negative/positive loader cases (E-0..E-13), 14 tiny GGUF mocks, exact exit code + message |
| `pwsh tests\cli_inkling_pass0.ps1` | CLI determinism, `--gen`, `--prefill-logits` vs pass-0 fixture, exact `--test-prefill`; `-Full` adds layers/bench |
| `pwsh tests\inkling\pass0_probe.ps1` | Pass-0 probe against pass-0 reference tensors |
| `pwsh tests\run_vk.ps1` | VK correctness + 12% timing gate |
| `pwsh tests\run_micro.ps1` | CPU microbench, trace-off/trace-on, 15% regression budget vs `tests/micro/baseline.json` |

`test_tokenizer.ps1` reports `PASS`, `WARN` or `SKIP`; `WARN` means a fixture
source is preliminary, not green parity. `-Update` is deliberately refused for
the pinned Inkling fixtures. It expects the chat renderer at
`build\chat\chat_render_test.exe`.

Linux runners:

| Command | What it runs |
|---|---|
| `bash tests/run_all.sh` | `ctest -L portable`, then `-L gpu` if registered; `--full` adds model tests |
| `bash tests/linux/self_test.sh` | Synthetic parser/regression tests, no GPU/model |
| `bash tests/linux/smoke.sh` | Refuses software Vulkan; builds/configures; `--help`, `--list-models`, `--info`, `--tokenize`, `ctest -L gpu`, live `/health`, `/v1/models`, `/` |
| `bash tests/linux/device_matrix.sh` | Per-RADV-ICD GPU/driver/subgroup/host-import report, `--test-prefill`, optional GPU ctest |
| `bash tests/linux/run_vk.sh <binary>` | GPU ctest wrapper; refuses software rasterizers |

## 5. Runtime gates in the binary

These need a supported GGUF:

```bat
aultrai.exe --selftest --model model.gguf
aultrai.exe --test-prefill "hello world" --model model.gguf
aultrai.exe --bench-prefill --pp 512 --runs 3 --model model.gguf
set AU_GEN_IDS=1
aultrai.exe --gen-raw "The capital of France is" -n 64 --temp 0 --top-k 1 --model model.gguf
```

| Gate | What it proves | Limits |
|---|---|---|
| `--selftest` | Embedding, lm_head and tensor/layer paths on GPU vs CPU dequant reference; `AULTRAI_VERIFY_TENSOR=<name[,name]>` targets specific tensors | 17 probe sites exist; not run for this snapshot |
| `--test-prefill "text"` | Batched prefill output vs token-by-token decode | Qwen4 Q3_K_M: exit 0, top-1 match, but logits differ (`max|d|=1.169`, rel `7.17e-2`); exact parity is not demonstrated. MiniCPM5 Q4_K_M: top-1 match on a 50-token prompt (`max|d|=1.435`, rel `7.98e-2`). Inkling hit a weight-chunk error with the tested binary |
| `--bench-prefill --pp N --runs N` | Warm prefill throughput | Reports numbers; it is not a pass/fail gate |
| `AU_GEN_IDS=1` | Prints greedy token ids so MTP and non-MTP runs can be diffed | The diff is manual; no runner asserts it |
| `AU_MTP_STATS=1` | Draft acceptance and tokens per pass | Diagnostic only |
| `--profile` | Per-layer/per-dispatch timings | Diagnostic only |

The MTP lossless claim is checked exactly this way: two greedy runs with and
without MTP must print the same ids. There is no automated MTP parity test in
this checkout.

## 6. What CI actually does

| Workflow | Steps | Tests run |
|---|---|---|
| `.github/workflows/windows.yml` | Install Vulkan SDK, `build.bat`, upload `aultrai.exe` | **None** |
| `.github/workflows/linux.yml` | Install Vulkan SDK, configure `linux-release` with tests, build, `ctest -L portable`, `ctest -L gpu` on lavapipe, package tarball, sha256 check | Portable suites; GPU step usually **SKIPs** on lavapipe because the kernels assume hardware subgroup sizes |

Important consequences:

- **No AMD RADV GPU runs in public CI.** RADV correctness is a separate
  hardware gate (`tests/linux/smoke.sh`, `device_matrix.sh`); those scripts
  refuse WSL, llvmpipe and lavapipe and exit 2 rather than pass.
- **No performance test runs in CI.** `run_vk.ps1` and `run_micro.ps1` are
  local/manual comparisons against committed baselines.
- **Windows CI does not run the C++ tests or the VK harness.** It only proves
  the binary builds with the pinned Vulkan SDK.

## 7. Coverage gaps

1. **Live `/v1/chat/completions` end to end.** `server_chat` exercises request
   parsing, prompt rendering and SSE chunk formatting offline. The Linux smoke
   test checks `/health`, `/v1/models` and `/`, but not a real chat completion
   or SSE stream. `/v1/completions` has no dedicated test.
2. **AMD hardware in CI.** RADV results must come from a real machine; software
   Vulkan is skipped by design. Windows results are not reproduced on Linux CI
   or vice versa.
3. **MTP equivalence.** It is a manual `AU_GEN_IDS=1` diff, not a test runner.
   There is no automated check that MTP and plain greedy output match for every
   supported MTP model.
4. **Exact prefill parity.** The Qwen4 gate exits 0 with a top-1 match, not
   `max|d| == 0`. The Inkling prefill gate did not complete with the tested
   binary. This is why the engine row is yellow.
5. **Long context.** The Qwen sparse-attention indexer is not implemented, so
   attention above roughly 2k tokens is dense by design. Long-context quality is
   not validated; 64k fits in memory but is not speed-tested.
6. **Inkling exactness.** Loader, tokenizer, chat and loop-stage fixtures are
   pinned, but exact f16/f32 parity is incomplete. Inkling prefill uses the M=1
   graph, so there is no batched-prefill path to test.
7. **Concurrency and lifecycle.** There are no tests for two simultaneous
   generations, `/api/load` during an active stream, `/api/stop` races, or
   repeated load/unload memory leaks.
8. **Every quant path.** Kernel cases cover the main native formats and shapes;
   they do not exhaust every GGUF type on every architecture.
9. **Perf baselines are machine-specific.** The 53 VK timing rows and 20 micro
   rows are only meaningful on the same machine and a quiet GPU.
10. **Web UI.** No direct automated suite; the browser UI is only served and
    smoke-checked on Linux.
11. **Stale batch runners.** `tests/chat/build_chat.bat`,
    `tests/server/build_server.bat` and `tests/quant/build_quant.bat` do not link
    `src/platform_win.cpp` and fail in this checkout. CMake targets are correct.
12. **Model files.** No GGUF is bundled. Many scripts default to
    `C:\RSI\llm\...`; pass `-Model` explicitly.

## 8. Missing scripts referenced by older docs

`tests/run_all.ps1` and `tests/README.md` reference files that are **not in this
checkout**:

| Referenced | Status |
|---|---|
| `tools/gate.ps1` | absent |
| `tools/check_sizes.py` | absent |
| `tools/check_kernel_coverage.py` | absent |
| `tools/regression_probes.py` | absent |
| `tools/t071_tail.py` | absent |
| `tests/perf.txt` | absent |

`tests/run_all.ps1` therefore fails at its first step and does not run the
suite. `tests/run_all.sh` explicitly documents the same gap and wires only
CTest, so it is the runnable top-level Linux entry point. The runnable Windows
entry points are the individual runners listed in section 4. `tests/golden/`
contains four text baselines (`8b.txt`, `iq3.txt`, `moe.txt`, `small.txt`) but
no runner in this checkout consumes them.

## 9. Suggested local sequence

On a Windows AMD machine with a model:

```bat
build.bat
tests\vk\build_vk.bat
build\vk\vk_main.exe

aultrai.exe --selftest --model C:\models\model.gguf
aultrai.exe --test-prefill "hello world" --model C:\models\model.gguf
aultrai.exe --bench-prefill --pp 512 --runs 3 --model C:\models\model.gguf

pwsh tests\inkling_parity.ps1 -Check
pwsh tests\test_tokenizer.ps1 -Model C:\models\model.gguf -Inkling -Exe .\aultrai.exe
```

Then the C++ suite via CMake/CTest (section 3), and `tests\run_vk.ps1` for the
timing gate. On Linux, `bash tests/run_all.sh` followed by
`bash tests/linux/smoke.sh` on real RADV hardware.

For measured configurations and exact model files, see
[VALIDATION.md](VALIDATION.md) and [PERFORMANCE.md](PERFORMANCE.md).
