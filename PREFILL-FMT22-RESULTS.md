# PREFILL FMT22 - f16 coopmat expert-DOWN for compact IQ3_S (fmt 22)

Branch `prefill/fmt22` (base `d991b2f`; fmt 20 template `1a41e9a`). Measured
2026-12-07 on the IQ3_XXS file. **Result: negative - not enabled.**

| commit | content |
|---|---|
| this commit | `moe_gemm_iq3s_cmz.comp` + opt-in emitter branch (`AULTRAI_MOE_CM_IQ3S=1`) + numeric test + this note |

**Decision:** the new kernel is **2.5x slower per layer** than the existing
grouped int8 `g22 down` it would replace (17.7 ms vs 7.1 ms), and pp512 drops
**~11 %** with it ON. It stays **opt-in** (`AULTRAI_MOE_CM_IQ3S=1`); the default
path is unchanged. No PERFORMANCE/VALIDATION update.

Machine: Radeon 780M (12 CU RDNA3, UMA), 50 GB visible RAM, Windows 11,
Vulkan 1.4.359. Models (absolute paths, never copied):

- `C:\aultrai-engine\llm\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
- `C:\aultrai-engine\llm\Qwen4-35B-A3B-engram-IQ4_NL.gguf_file` (`--ple`)

All GPU runs were serialized with `C:\Users\barto\AppData\Local\Temp\aultrai-gpu.lock`
(exclusive create + retry up to 60 min, deleted on exit). One run waited 90 s for
the lock; another agent's `cl.exe` / `glslc` builds were running during two of the
timed arms (noted below), so absolute numbers are noisier than the ON/OFF gap.

## What was added

- `src/vk/kernels/moe_gemm_iq3s_cmz.comp` (246 lines): clone of the fmt 20
  coopmat down kernel; only the dequant block changed - binding 27 `grid[512]`,
  unsigned grid bytes, 9-bit indices (qh bit 8), 4 side u32 per (row, block),
  scale `d*(1+2*code)`. Shape/LDS unchanged: 16 entries x 64 rows, BK=128,
  25.9 KB shared.
- `src/model.h`: `p_moe_iq3s_cmz_`.
- `src/model/pipes.cpp`: `make_pipeline_optional("moe_gemm_iq3s_cmz", 32)`.
- `src/model/graph_pre_moe.cpp`: `cm_iq3s_dn` gate (`M >= 64`, `L.fmt_de == 22`,
  `nfe == 512`, `E % 64 == 0`, `AULTRAI_MOE_CM_IQ3S` set) and the branch before
  `grouped_dn`. Decode (M=1), MTP verify (M=2..5) and `cmd_pre_small_` (M=32)
  stay on int8. Existing `AULTRAI_MOE_CM_NO_DN` / `AULTRAI_NO_MOE_CM` still
  force it off.
- `tests/test_prefill_fmt22_cm.ps1`: numeric differential (see 3).

## 1. Micro A/B - per-layer bucket

`--profile` cannot be used with MTP on in this tree: the MTP-prime command
buffer resets the shared query pool and `dump_profile(ran_cb)` then waits
forever on queries that the prime pass overwrote (pre-existing, also on the
base). The kernel A/B therefore used `--no-mtp`; the down kernel is identical.

```powershell
$env:AULTRAI_PROF_MIN="0.02"
# OFF (default)
.\aultrai.exe --bench-prefill --pp 512 --runs 1 --ctx 4096 --profile --no-mtp --ple $PLE --model $M
# ON
$env:AULTRAI_MOE_CM_IQ3S="1"   # same command
```

The profiler records at most 4095 timestamp pairs, so the dump covers layers
**0..18 only** (19 of 40), not the full 30 fmt22-down layers. 13 of those 19
layers have fmt22 down in both arms.

| label | samples | per-layer ms (median / mean) |
|---|---|---|
| `pre moe g22 down` (OFF) | 13 | **7.06 / 7.15** |
| `pre moe iq3s cm down` (ON) | 13 | **17.75 / 17.80** |

Raw samples (ms): OFF 7.06, 7.02, 6.98, 6.90, 6.87, 6.66, 6.85, 7.69, 7.14,
7.58, 7.48, 7.20, 7.52. ON 22.42, 16.48, 17.05, 16.41, 17.03, 17.80, 17.75,
17.86, 17.11, 18.04, 17.72, 17.83, 17.88.

**2.5x slower per layer.** For calibration, the *unchanged* fmt 20 coopmat path
in the same two runs (layers 8 and 10) measured 19.56/20.12 ms OFF vs
16.10/16.70 ms ON - i.e. run-level noise is up to ~20 %, but the 2.5x gap is far
outside it. Extrapolating 30 layers x +10.6 ms = +318 ms/chunk matches the
whole-model delta below.

## 2. Whole-model pp512 (supporting)

MTP on (default), pp512, ctx 4096, `--runs 3`, four interleaved arms:

```powershell
.\aultrai.exe --bench-prefill --pp 512 --runs 3 --ctx 4096 --ple $PLE --model $M
$env:AULTRAI_MOE_CM_IQ3S="1"   # ON arms
```

| arm | runs (t/s) | wall ms | median |
|---|---|---:|---:|
| OFF-1 | 160.3 / 162.0 / 160.7 | 3193 / 3160 / 3187 | **3187 ms (160.7)** |
| ON-1 | 137.3 / 143.4 / 143.0 | 3730 / 3571 / 3580 | **3580 ms (143.0)** |
| OFF-2 | 157.0 / 160.3 / 161.5 | 3261 / 3195 / 3171 | **3195 ms (160.3)** |
| ON-2 | 143.1 / 148.2 / 144.3 | 3578 / 3456 / 3549 | **3549 ms (144.3)** |

ON is **+11.7 % wall time** (-10.5 % t/s) and the two ON blocks agree. Annoyingly
this is the same shape as the fmt20 result's framing: coopmat helps only where
the baseline was a per-token GEMV, not where the baseline is already grouped
int8 (`g22`). The f16 coopmat ceiling here is ~2.25 TMAC/s vs 94.5 TMAC/s for
dp4a (`src/model.h`), and fmt22 reads 4 side words/block instead of 2.

`cl.exe` was building another worktree during OFF-1 and `glslc` during OFF-2;
the ON arms ran without a build. That biases *against* OFF if anything, yet the
ON/OFF gap is consistent with the measured bucket delta.

## 3. Correctness (automated test)

`tests/test_prefill_fmt22_cm.ps1` runs one 160-token batched chunk twice
(`--prefill-logits --logits-bin`, `--profile --no-mtp`), asserts both labels
fire (`g22 down` OFF, `iq3s cm down` ON), the top-1 id is unchanged, and
`rel <= 10 %`:

```powershell
pwsh tests\test_prefill_fmt22_cm.ps1
# [ OK ] prompt 160 tokens (M>=64 branch exercised)
# [ OK ] OFF dispatched "pre moe g22 down"
# [ OK ] ON dispatched "pre moe iq3s cm down"
# logits: top1 ref=561 on=561; max|d|=0.982 mean|d|=0.158 rel=4.67 %
# FMT22-TEST: PASS
```

The 4.67 % rel is f16 weight rounding in the down projection, the same order as
the fmt 20 path (`rel_max 4.0 %` on a 200-token differential). It is not
bit-identical by design; that is why the host gate is `M >= 64`.

Decode ids are untouched (the gate keeps M=1/MTP verify int8):
`AU_GEN_IDS=1 --bench -n 64 --runs 3 --ctx 16384`, MTP default, 3/3 runs per
arm, byte-identical ON and OFF -
`5119B3D799A33FD1B73F59301C697B57764154A4B49966EC7B594873EFFFC843`
(decode 24.9-25.0 t/s both arms). The `--bench` prompt prefills < 64 tokens, so
this check asserts decode/verify parity only.

## 4. Caveats

- Profile coverage is a 19-layer sample (4095-query cap), not all 40.
- Profile + MTP-on hangs (pre-existing): the MTP-prime graph resets the query
  pool after the trunk prefill and `dump_profile` waits on overwritten queries.
  Use `--no-mtp` with `--profile`, or `AULTRAI_MTP_NO_PREFILL=1`.
- No ctx 16384 pp512 table: ctx 4096 already shows a decisive loss, so the
  protocol's stop condition was hit. Numbers are this 780M only.
- The shader is kept as the fmt22 down reference (it is the only f16 coopmat
  decode of the 9-bit/qh layout) and is reachable only via the opt-in env.

## 5. Next lever (do not build another coopmat down)

The fmt22 down bucket is already 7.1 ms/layer on `g22`; a second coopmat path
does not pay (same conclusion as 1a on fmt 9). The remaining fmt22 lever is the
`g22` kernel itself (NTOK/LDS staging, per-entry side loads), and `g22 gate/up`
(~8-9 ms each) remains the larger bucket.
