# PREFILL 1A + IQ3_XXS DOWN — measured results

Branch `prefill/coopmat` (base `d27cca9`). Measurements: 2026-12-07, one machine, one
binary per A/B, serialized with `C:\Users\barto\AppData\Local\Temp\aultrai-gpu.lock`
(exclusive create + retry, deleted on exit). No other benchmark ran.

| commit | content |
|---|---|
| `1dad927` | experiment 1a: f16 coopmat IQ2_S expert down |
| `1a41e9a` | f16 coopmat IQ3_XXS compact expert down (fmt 20) |
| `4b57ebf` | 1a/IQ3 measurements (this file, first version) |
| HEAD | batched MTP prompt KV prime (removes the 20-25 % pp512 tax), 1a OFF by default |

**Defaults after the last commit:** experiment 1a (IQ2_S expert down on f16 coopmat) is
**opt-in** (`AULTRAI_MOE_CM_IQ2S=1`); the IQ3_XXS (fmt 20) coopmat down stays **on**.
MTP prompt priming is now one batched pass per chunk instead of one M=1 MTP layer per
prompt token — see §2.


Machine: Radeon 780M (12 CU RDNA3, UMA), 64 GB DDR5, Windows 11, Vulkan 1.4.359.
Models (absolute paths, never copied):
- `C:\aultrai-engine\llm\Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf`
- `C:\aultrai-engine\llm\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
- `C:\aultrai-engine\llm\Qwen4-35B-A3B-engram-IQ4_NL.gguf_file` (passed with `--ple`)

Both trees were built with `cmd /c build.bat`; the only difference is the binary.

## Commands

```powershell
$M  = "C:\aultrai-engine\llm\Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf"
$M3 = "C:\aultrai-engine\llm\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
$PLE= "C:\aultrai-engine\llm\Qwen4-35B-A3B-engram-IQ4_NL.gguf_file"

# 1a ON (branch default) and OFF (same binary)
.\aultrai.exe --bench-prefill --pp 512  --runs 3 --ctx 4096  --ple $PLE --model $M
.\aultrai.exe --bench-prefill --pp 512  --runs 3 --ctx 16384 --ple $PLE --model $M
.\aultrai.exe --bench-prefill --pp 1024 --runs 3 --ctx 4096  --ple $PLE --model $M
.\aultrai.exe --bench-prefill --pp 2048 --runs 2 --ctx 4096  --ple $PLE --model $M
$env:AULTRAI_MOE_NO_CM_IQ2S="1"   # repeat the same four commands, then Remove-Item Env:...

# drift check only (does not use the 1a path)
.\aultrai.exe --bench-prefill --pp 512 --runs 3 --ctx 4096 --no-mtp --ple $PLE --model $M

# decode parity
$env:AU_GEN_IDS="1"
.\aultrai.exe --bench -n 64 --runs 3 --ple $PLE --model $M
.\aultrai.exe --bench -n 64 --runs 3 --ple $PLE --model $M3   # with/without AULTRAI_MOE_NO_CM_IQ3XXS

# MTP prefill tax (§2): default = batched prime; AULTRAI_MTP_PREFILL_OLD=1 = the
# old per-token mtp_ingest(); AULTRAI_MTP_NO_PREFILL=1 = no priming (diagnostic)
.\aultrai.exe --bench-prefill --pp 512 --runs 3 --ctx 16384 --ple $PLE --model $M
$env:AULTRAI_MTP_PREFILL_OLD="1"   # A/B only
$env:AULTRAI_MTP_NO_PREFILL="1"    # ceiling: prime cost
# 1a is opt-in now: AULTRAI_MOE_CM_IQ2S=1 enables it (AULTRAI_MOE_NO_CM_IQ2S=1
# still forces it off, also on the old binary).


# IQ3_XXS A/B
.\aultrai.exe --bench-prefill --pp 512 --runs 3 --ctx 4096 --ple $PLE --model $M3
$env:AULTRAI_MOE_NO_CM_IQ3XXS="1"  # same command
```

Peak memory is the process `PeakWorkingSet64` sampled every 25 ms; wall ms is the
`prefill ... ms` line printed per run. `t/s` is from the same line.

## 1. Experiment 1a on IQ2_S (historical: measured while 1a was the default)

The 1a table below was measured with MTP on (the branch default) and 1a as the branch
default. **1a is opt-in now** (`AULTRAI_MOE_CM_IQ2S=1`; `AULTRAI_MOE_NO_CM_IQ2S=1`
still forces the int8 path). See §2 for the MTP tax that dominated these numbers.

| pp | ctx | 1a | runs (t/s) | wall ms (same runs) | median t/s | peak WS |
|---:|---:|---|---|---|---:|---:|
| 512 | 4096 | ON | 126.9 / 123.0 / 127.5 | 4034 / 4163 / 4017 | **126.9** | 35.96 GB |
| 512 | 4096 | OFF | 125.1 / 130.8 / 125.0 | 4094 / 3915 / 4095 | **125.1** | 35.97 GB |
| 512 | 16384 | ON | 128.1 / 125.7 / 123.6 | 3996 / 4074 / 4144 | **125.7** | 36.14 GB |
| 512 | 16384 | OFF | 121.9 / 127.8 / 123.4 | 4201 / 4005 / 4148 | **123.4** | 36.16 GB |
| 1024 | 4096 | ON | 118.9 / 118.6 / 118.9 | 8616 / 8637 / 8611 | **118.9** | 35.94 GB |
| 1024 | 4096 | OFF | 121.7 / 118.5 / 120.0 | 8417 / 8644 / 8537 | **120.0** | 35.97 GB |
| 2048 | 4096 | ON | 113.8 / 112.3 (2 runs) | 17997 / 18229 | **113.1** | 35.96 GB |
| 2048 | 4096 | OFF | 112.3 / 112.6 (2 runs) | 18242 / 18188 | **112.5** | 35.97 GB |

At the default MTP setting the ON/OFF difference is inside run-to-run noise
(+1.4 % at 4k, +1.9 % at 16k, -0.9 % at pp1024). It is not a 1a win.

### 1a with `--no-mtp` (removes the MTP-ingest tax, same binary)

| pp | ctx | 1a | runs (t/s) | wall ms (same runs) | median t/s |
|---:|---:|---|---|---|---:|
| 512 | 4096 | ON | 159.9 / 160.2 / 159.5 | 3202 / 3196 / 3211 | **159.9** |
| 512 | 4096 | OFF | 164.6 / 159.6 / 170.2 | 3111 / 3208 / 3008 | **164.6** |

The OFF spread is 10.6 t/s (noisy); the profile below is the reliable evidence.

### Why 1a does not help

`--profile` on the IQ2_S file shows the new kernel firing, but it is slower per layer:

| down path | label | captured layers | kernel ms/layer |
|---|---|---:|---:|
| int8 wide-row (fmt 7/8) | `pre moe wd down` | 9 | **3.78–4.59** |
| 1a f16 coopmat (fmt 9) | `pre moe iq2s cm down` | 3 | **10.70–10.78** |

The profiler query pool is capped at 4095 timestamps and truncates the record;
the tensor census still says 9 IQ2_S down layers in this file.

The 1a kernel is ~2.5x slower than the existing int8 wide-row down it replaces.
Even matching the int8 wide-row time on those 9/40 layers would save only ~1.4 %
of pp512, not the +35–45 % the plan hoped for. **1a is therefore opt-in since
2026-12-07** (`AULTRAI_MOE_CM_IQ2S=1`); the code and the IQ3_XXS path are kept.
Re-check with the MTP tax gone (pp512 @4k, 3 runs): 1a OFF (default)
163.9 / 161.8 / 172.3 t/s, 1a ON 157.5 / 163.0 / 161.4 — still no win.


## 2. MTP prefill tax — root cause and fix

README reference, build 149 (`e0baeab`), same files and ngram shard:
**pp512 152–165 t/s @4k, 153–163 t/s @16k**.

After MTP became the default, the branch measured 125–127 t/s with MTP on and
159.9 with `--no-mtp` on the same binary, i.e. the deficit was neither 1a nor the
prefill kernels. Root cause: `Engine::prefill()` ran `mtp_ingest()` once per chunk
*inside* the timed region (`src/model/runtime.cpp`), and for a prefill chunk
`mtp_ingest()` walked the chunk token by token and ran the **full M=1 MTP decoder
layer per prompt token**: eh_proj -> HC mixers -> attention -> wo -> HC combine ->
router -> 8 experts + shared expert -> head. It also did a host `vk.flush(act_)`
of the whole 298 MB activation arena, a 131 KB CPU memcpy of the HC rows and a
submit/wait round trip *per token*. A 512-token chunk therefore streamed the
460 MB MTP block 512 times and paid 512 GPU round trips for data that is thrown
away: only the MTP block's own K/V cache and the pending h are needed for the
drafts that follow the prompt.

What the ingest must leave behind is only (a) the MTP block's K/V at the prompt
positions and (b) the pending h (trunk h of the last prompt row). K/V come from
`eh_proj([enorm(emb_i) | hnorm(h_i)]) -> HC mixers -> q/k/v -> rope`, which does
**not** depend on any earlier token, so a whole chunk can be primed in one
batched pass. The new graph (`build_prefill_graph(..., mrows=-3)`, built by
`Engine::build_mtp_prime_graph()`, new kernel `mtp_prep.comp`) does exactly that
and skips attention output, wo, HC combine, FFN/MoE and the head. Cost: one
batched pass per chunk over the MTP block's dense weights (~1-3 ms/512 tokens).
`AULTRAI_MTP_PREFILL_OLD=1` restores the per-token ingest for A/B.

Measurements on the IQ2_S file, `--ple`, pp512, 3 runs per block, same binary
unless stated. `4b57ebf` = branch before the fix; `HEAD` = batched prime, 1a off.

| binary | MTP | ctx | runs (t/s) | median | wall ms (same runs) |
|---|---|---|---:|---:|---|
| `4b57ebf` | on | 4096 | 120.7 / 121.5 / 122.4 | **121.5** | 4241 / 4215 / 4184 |
| `HEAD` | on | 4096 | 162.6 / 171.3 / 171.6 | **171.3** | 3148 / 2988 / 2983 |
| `HEAD` (repeat) | on | 4096 | 163.9 / 161.8 / 172.3 | **163.9** | 3123 / 3164 / 2971 |
| `4b57ebf` | on | 16384 | 123.5 / 126.9 / 129.5 | **126.9** | 4147 / 4036 / 3955 |
| `HEAD` | on | 16384 | 158.6 / 170.9 / 160.8 | **160.8** | 3228 / 2995 / 3183 |
| `HEAD` (repeat) | on | 16384 | 167.9 / 160.2 / 162.3 | **162.3** | 3049 / 3195 / 3155 |
| `4b57ebf` | off | 4096 | 163.3 / 159.7 / 160.6 | 160.6 | 3134 / 3206 / 3187 |
| `HEAD` | off | 4096 | 162.3 / 164.2 / 164.4 | 164.2 | 3154 / 3119 / 3115 |
| `4b57ebf` | off | 16384 | 172.4 / 164.3 / 175.5 | 172.4 | 2969 / 3116 / 2917 |
| `HEAD` | off | 16384 | 167.7 / 170.1 / 173.6 | 170.1 | 3052 / 3009 / 2949 |

Control: `HEAD` with `AULTRAI_MTP_NO_PREFILL=1` (prime skipped entirely, drafts
unusable) at ctx 16384: 165.0 / 169.0 / 165.7 (median 165.7). So the batched prime
costs ~2 % of the 16k run (inside the ±5 t/s run-to-run spread), not 25-30 %.

With MTP on the branch is back in (at 4k slightly above) the README range; the
`--no-mtp` numbers are unchanged, so the fix only removes the tax. Peak working
set grew by the 12 MB prime scratch: act 298.11 -> 310.11 MB (weights 12 758.4 MB
unchanged). The MTP block still adds its 460 MB of weights when it is loaded.

### Decode is not affected

`AU_GEN_IDS=1 --bench -n 64 --runs 3` (ctx 16384, `--ple`), MTP default:

| binary | 64-token id line | decode t/s |
|---|---|---|
| `4b57ebf` | baseline | 24.06 |
| `HEAD` | byte-identical to `4b57ebf` (3/3 runs) | 24.60 / 24.64 / 24.65 |

`--no-mtp`: ids byte-identical before/after, decode 20.45 / 20.39 / 20.36 vs
20.38 / 20.23 / 20.12 t/s — the `--no-mtp` path is untouched.

Acceptance (`--gen "Write a short paragraph about the sea." -n 64`, 18-token
prompt): **36 rounds, 80.6 % accepted, 1.81 tokens/spec pass** — identical for
`4b57ebf` and `HEAD`. With a 971-token prompt (two prefill chunks, 18 rounds):
83.3 % / 1.83 both for `HEAD` **with the prime and with
`AULTRAI_MTP_PREFILL_OLD=1`**, and the same generated ids, so the prime reproduces
the old ingest's draft state. A quick `--mtp-test` is *not* a check of this: it
feeds tokens through `ingest()` (M=1) and never calls `prefill()`.

## 2b. Drift vs the README reference (history)

Before the fix, fresh branch binaries measured 125-127 t/s against the README's
152-165 because of the ingest tax above; the `--no-mtp` control (159.9) and build
149 (`e0baeab`, 156.9 / 160.2 / 166.6) showed the prefill kernels themselves were
fine. That gap is closed; the numbers stay here so the old 1a tables (all measured
with MTP on) are not misread as kernel regressions.


## 3. Decode parity (1a)

`AU_GEN_IDS=1 --bench -n 64 --runs 3`, ctx 16384, same files. The 64-token id
line is byte-identical in all three runs of all binaries:

| binary / setting | SHA-256 of the `genids:` line |
|---|---|
| `d27cca9` base | `82B37FB6BBBE125827F71E5F29007523357AD129D0EA73105EEBE64E26693CFE` |
| branch, 1a ON | `82B37FB6BBBE125827F71E5F29007523357AD129D0EA73105EEBE64E26693CFE` |
| branch, 1a OFF | `82B37FB6BBBE125827F71E5F29007523357AD129D0EA73105EEBE64E26693CFE` |

Decode rate was 24.00–24.03 t/s in all runs (MTP-default path; not comparable to
the README's older 19.1–19.8 no-MTP/no-thinking number). The check here is byte
identity, not the absolute rate.

## 4. IQ3_XXS compact expert down (fmt 20) — implemented

New kernel `src/vk/kernels/moe_gemm_iq3xxs_cmz.comp`, same workgroup shape as
`moe_gemm_iq2s_cmz` (16 entries x 64 rows, BK=128, f16 shared tiles). Compact
IQ3_XXS is 96 B per 256 values: 8 records of `[qs 8][signs 4]`, with 2 side u32
in `wsc_` per (row, block): 4-bit scale code + f16 d. The dequant is
`d*(0.25+0.5*code)` times a 256-entry grid value, sign-flipped per 8 values.
Host gate: `coopmat && M >= 64 && L.fmt_de == 20 && nfe == 512 && E % 64 == 0`,
escape hatch `AULTRAI_MOE_NO_CM_IQ3XXS=1`. fmt 20 has no grouped gate/up kernel,
so the branch builds the sort map itself (same as `wide22_dn`). Decode M=1 and
MTP verify M=2..5 stay on int8 dp4a.

Model census of this "IQ3_XXS" file's `ffn_down_exps` (40 layers):
**IQ3_S 30, IQ2_S 4, IQ3_XXS 4, IQ2_XS 1, IQ2_XXS 1, Q4_K 1**. Only 4/40 down
layers are fmt 20, so the ceiling for this change is small.

### Timing (pp512, ctx 4096, default flags, `--ple`)

| binary / setting | runs (t/s) | wall ms (same runs) | median t/s | peak WS |
|---|---|---:|---:|---:|
| `d27cca9` base | 119.0 / 115.3 / 116.5 | 4302 / 4440 / 4393 | **116.5** | 38.95 GB |
| branch, IQ3 path ON | 117.6 / 122.7 / 121.1 and 117.6 / 122.5 / 121.8 | 4354 / 4173 / 4227 and 4354 / 4181 / 4204 | **121.4** | 39.0–39.3 GB |
| branch, IQ3 path OFF | 114.6 / 116.3 / 116.0 and 117.6 / 116.5 / 116.1 | 4469 / 4401 / 4413 and 4352 / 4395 / 4409 | **116.4** | 38.9–39.0 GB |

ON vs OFF: **+4.3 %** (121.4 vs 116.4). ON vs base: **+4.2 %**. The gain is
consistent across two independent 3-run blocks.

Re-check after the MTP tax fix and the 1a default flip (same file, pp512 @4k,
`HEAD` binary, 3 runs): IQ3 path ON 153.6 / 162.8 / 163.7 (median **162.8**),
OFF 155.5 / 150.4 / 151.3 (median **151.3**) → **+7.6 %**. The ON/OFF delta is
bigger now only because the 25 % ingest tax no longer dilutes both sides; the
absolute numbers are not comparable to the table above (those were measured with
the MTP ingest in the timed path).


Per-layer profile: baseline fmt 20 down goes through `moe_gemv_b` per token and
costs **56.8 ms/layer** (captured layers); the new path costs **16.7–16.8 ms/layer**,
about 3.4x faster. The wall-clock gain is only ~4 % because just 4/40 layers use it.

### Numerics / validation

- `--test-prefill "The quick brown fox jumps over the lazy dog."` uses a 10-token
  prompt, i.e. M=10 < 64, so it **does not exercise either new M>=64 path**. Base
  and modified both print `rel=9.94e-02` / `5.60e-02`, `top1 OK`; that is a
  pre-existing batched-vs-sequential difference, not a check of this kernel.
- Long-prompt differential: `--prefill-logits` with 200 tokens (one M=200 chunk),
  ON vs OFF, full 248 320-float logits vector:
  top1 same (561), `max|d| = 0.835`, `mean|d| = 0.116`, `rms = 0.148`,
  `max|ref| = 20.88`, `rel_max = 4.0 %`. This is f16 rounding, not bit-identical
  by design. It is a deliberate trade: M>=64 only, decode ids untouched.
- Decode ids: same SHA-256 as base/ON/OFF:
  `5119B3D799A33FD1B73F59301C697B57764154A4B49966EC7B594873EFFFC843`.

## 5. Caveats

- The 1a table was measured on the 1a-only binary (`1dad927`), before the IQ3
  kernel landed. The final branch also routes the 2 fmt20 down layers in the
  IQ2_S file through the IQ3 kernel, so a rerun of the final binary will differ
  slightly from this 1a table. §1 itself was measured with MTP on *and* with the
  20-25 % MTP ingest tax in the timed path; only the ON/OFF deltas transfer.
- Peak WS includes mapped weights + PLE table; it is not GPU-only memory.
- The profile pool truncates at 4095 timestamps, so "captured layers" in the
  per-layer rows are a sample, not the full 40.
- All numbers are from this 780M. Do not extrapolate to discrete GPUs.
- The batched MTP prime is draft-only numerics: it changes the MTP block's K/V
  cache by float rounding (different kernels) and therefore the *drafts*, not the
  accepted output. It is implemented for `qwen4exp` only; other architectures keep
  the per-token `mtp_ingest()` (unchanged).
- Known, pre-existing: with MTP on, long prompts (971 tokens) can diverge from the
  `--no-mtp` ids at token ~20. That is not caused by the prime - it reproduces on
  `4b57ebf` with `AULTRAI_MOE_NO_CM_IQ2S=1` (the old ingest, 1a off) - and it is
  not caused by 1a either (1a ON was the only combination tested here that stayed
  identical). Treat MTP-vs-no-MTP id equality as verified for the `--bench` chat
  prompt, not as a general invariant.

## 6. What remains for 1b / 1c

- **1a needs a kernel fix, not a gate flip:** 10.7 ms/layer vs 3.8–4.6 ms for the
  int8 wide-row down. Bigger entry tile / fewer weight re-reads per workgroup is
  the obvious next step (plan experiment 2).
- **1b (gate/up) is still the big bucket.** On the IQ3_XXS file, `g22 gate/up`
  (fmt 22, 30 layers) costs ~8–9 ms each, `g7u/g8u/g9u` ~8–9 ms each. fmt 20
  gate/up still falls to per-token `moe_gemv_b`; there is no grouped fmt 20 path.
- **IQ3_S compact down** (fmt 22, 30/40 layers in the IQ3_XXS file) is already on
  `g22 down` at ~6.5 ms/layer; a coopmat variant would need the 4-u32 side layout
  and would be the larger IQ3 lever than fmt 20.
- **1c (dense GDN IQ4_XS/Q5_K)** is untouched.
- **MTP ingest in prefill** is fixed for `qwen4exp` (§2). The non-qwen4 MTP path
  still runs `mtp_ingest()` per prompt token; port the batched prime there if a
  nextn model without hyper-connections becomes a target.
- Long-prompt (`>=64` token) gates should be used for `--test-prefill`; the
  current 10-token smoke prompt cannot see these kernels.
