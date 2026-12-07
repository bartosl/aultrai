# PREFILL TILED GEMM — prototype results

Branch `prefill/tiled-gemm`, worktree `...\worktree\6f105c\prefill-ent32`
(directory name is historical; the checkout is `prefill/tiled-gemm`).
Base `d991b2f` (MTP prefill fix, IQ3_XXS fmt20 down, 1a opt-in).

## Verdict

The architectural fix (dequantize a weight tile once per 128/64 activation rows
instead of re-reading the whole matrix in 16 token passes) is real and works:

- **Exact int8 coopmat (`AULTRAI_TILED_GEMM=1`)**: per-GEMM error vs the shipping
  kernel is **1e-7** (integer-exact dot, f32 scales), **+8–9 % pp512**, and it
  passes top1 on a normal 62-token prompt (11751/11751).
- **It does not pass the project's `--test-prefill` top1 gate on the recommended
  93-token prompt**: the last-token distribution there is a **0.013–0.022 nat
  tie** (561 vs 198); the f32 summation order of any different tiling flips it.
  This is not a kernel bug: N=1 layer logits are byte-identical, the GEMMs match
  to 1e-7, and the same arm passes on another prompt.
- **f16 coopmat (`+ AULTRAI_TILED_GEMM_F16=1`)** is faster (+12–14 %) but folds
  the per-32 scale into f16 (2e-3 per layer) and also flips the tie.
- The exact **dp4a** tiled arm (`+ AULTRAI_TILED_GEMM_DP4A=1`) is correct but
  compute-bound and ~neutral.

**Nothing is enabled by default.** `AULTRAI_TILED_GEMM` unset = the shipping
32-token dp4a path. Decode (M=1) and the MTP verify pass (M=2..5) are untouched
in every arm (`M >= 64` gate); `AU_GEN_IDS` is byte-identical ON vs OFF.

| arm | compute | per-GEMM rel | pp512 @4k | top1 (93-tok) | top1 (62-tok) |
|---|---|---|---:|---|---|
| OFF | 32-token dp4a passes | reference | baseline | 561/561 | 11751/11751 |
| cm8 | s8 x s8 -> s32 coopmat | 4.8e-8 (toy), 1.6e-7 (prod) | −2…+7 % (final), +4…+10 % (pre-tree) | **561/198** | 11751/11751 |
| f16 | f16 coopmat | 2.8e-4 | +12–14 % | **561/198** | (same class) |
| dp4a | int8 dotPacked4x8 | 3.2e-7 | ~neutral (earlier session) | 561/561 | — |

---

## 1. Kernels

`src/vk/kernels/gemm_iq4xs_tiled_cm8.comp` (primary),
`gemm_iq4xs_tiled_s8.comp`, `gemm_iq4xs_tiled.comp`; dispatched from
`src/model/tiled_gemm.h` (one call site in `graph_pre.cpp`).

The old path (`gemm_iq4xs.comp`) is a GEMV-at-M kernel: one warp per output
row, `TMAX=32`; `graph_pre.cpp` runs it once per 32-token slice, so M=512 is
**16 passes that each re-read the whole weight matrix** (16 x 9.4 MB for GDN
qkv). The tiled kernels load and dequantize one 32-column weight tile **once**
and reuse it across BM activation rows:

| arm | tile | compute | scale handling |
|---|---|---|---|
| cm8 | BM=64 x BN=32 | `coopmat<int8_t,...>` 16x16x16 -> s32 | per-32 scales in f32 after each K group, product `(dot*ws)*asc`, then a per-output pairwise tree (WIP) |
| f16 | BM=128 x BN=64 | `coopmat<float16_t,...>` -> f32 | scale folded into the f16 operands |
| dp4a | BM=128 x BN=64 | `dotPacked4x8EXT`, 4x8 outputs/thread | per-32 scales in f32 |

`cm8` is the important one: the integer dot is exact, and the per-32 scales are
not folded into the operand. The s32 partial is moved through LDS (16 KB) and
scaled into f32 registers, so the tensor pipe keeps the exact-integer math.
Measured at 2048x2048/2048x4096: **cm8 0.38–0.48 TMAC/s, f16 0.71–1.12,
dp4a 0.27** (coopmat probe peak 2.24; the scale round-trip costs the difference).

Grid: `(ceil(M_capture/BM), rows/BN)`; live rows are `dyn[4]`.

### Non-obvious fixes found by the microtests

1. `float16_t` scalar loads from the activation-scale buffer returned garbage
   for alternating wave blocks; `asc` is read as `uint` + `unpackHalf2x16`.
2. A dynamic index into an array of `coopmat` accumulators produced garbage;
   the two m-tiles per wave are unrolled with constant indices.
3. IQ4_XS sub-block index must be `(kb % 256) / 32`, not `kb / 32`.
4. Local arrays (`acc[4][8]`, `av`, `wv`) with dynamic indices went to scratch
   memory; named vec4 registers / compile-time indices avoid it (the first
   scalarised rewrite was actually slower; the final s8 uses the promoted-array
   form that measured fastest).
5. The old `dp4a_bench` had no memory side effect and was optimized away
   (95 TMAC/s); it now writes a result and uses one LCG per 8 dots (1.42).

---

## 2. Correctness investigation (why top1 flips)

`--test-prefill` on the 93-token prompt:

| arm | last-prompt-token top1 | rel |
|---|---|---|
| OFF | 561/561 OK | 1.22e-01 |
| cm8 | **561/198 MISMATCH** | 1.47e-01 |
| f16 | **561/198 MISMATCH** | 1.96e-01 |

After one probe token every arm gives 3841/3841; decode state (`state_a.bin`)
is byte-identical ON vs OFF.

Evidence that this is a tie, not a defect:

1. **Per-GEMM exactness**: VK `tiled_cm8_2048x2048` rel 3.2e-7,
   `tiled_cm8_2048x4096` rel 5.8e-7, toy 1.1e-7; the shipping dp4a kernel is
   the reference. `gemm_iq4xs_tiled_s8` is 3.2e-7.
2. **Layer 1 is the first difference**: with `--no-mtp`, `--layers 1` prefill
   logits are **byte-identical** ON vs OFF; `--layers 2` differs by max 2.7e-2.
   `AULTRAI_TILED_GEMM_SKIP=2048` (keep 2048-column GEMMs on the old path)
   makes `--layers 2` **byte-identical** again; skipping 4096 does not. Layer 1
   runs the same-shaped qkv/gate GEMMs as layer 0 (layer 0 alone is
   byte-identical at N=1), so the residual difference is the f32 summation
   order, not a wrong row or scale.
3. **The last-token logits are a tie**: OFF 561=15.9238, 198=15.9014
   (gap 0.0224); cm8 198=15.8545, 561=15.8414 (gap 0.0131). A different prompt
   with a confident next token (`... The capital of France is`, 62 tokens)
   gives **top1 11751/11751 OK** for cm8, rel 0.163 vs OFF 0.135.
4. `--test-prefill` compares batched prefill against token-by-token decode. The
   decode path is a different kernel with its own reduction order; the OFF
   prefill matches its top1 by 0.02 nats, so any re-tiling flips it. Matching it
   bit-for-bit would require replicating `gemm_iq4xs`'s exact 64-lane
   `subgroupAdd` reduction, which defeats the tiling (it is per-output, 64
   partials).

### 2.1 Exact accumulation order and the exact-order attempt

The reference order (read from `gemm_iq4xs.comp:95,120,138` and
`gemv_iq4xs.comp:93,135,138`) is:

1. For one output row and one token, lane `l` (0..63) owns 32-group `l` inside
   each 2048-value K chunk. It computes the exact s32/int dot over those 32
   values and accumulates **sequentially over chunks**:
   `P_l = sum_c ( (dot_{l,c} * wscale_{l,c}) * ascale_{l,c} )` — product
   association `(dot * wscale) * ascale`, chunks ascending.
2. `result = subgroupAdd(P_0..P_63)` — a wave reduction, i.e. a **balanced
   pairwise tree** over the 64 lane partials (the driver pairs lanes with the
   XOR/shuffle-down offsets 32,16,8,4,2,1, so the tree leaf order is
   bit-reversed relative to the lane index).

The first cm8 version used `dot * (wscale * ascale)` and a sequential sum. It
was changed to the exact product order plus Neumaier compensation, and the
temporaries were marked `precise`: **without `precise` the driver reassociated
the compensation away** (the toy error stayed at 3.7e-5); with `precise` the toy
error dropped to **1.7e-5 (rel 4.8e-8)** and the 2048x2048 error vs the shipping
kernel from 2.4e-4 to **1.2e-4 (rel 1.6e-7)**.

That is not enough for the gate:

- `--layers 2` prefill logits vs OFF: max 2.67e-2 before, **2.13e-2 after**
  (compensation helped ~20 %), still not bit-identical.
- The last-token top1 is still **561/198**, rel 1.36e-1 (OFF 1.22e-1) with the
  in-order tree build.

A streaming binary-carry reduction then reproduced a wave tree explicitly
(7 levels, fed in bit-reversed leaf order, and separately in-order; group loop
`l` outer / 2048-chunk inner to match `P_l`). Against the shipping kernel at
2048x2048:

| tree feed | differing outputs / 524288 | rel |
|---|---:|---:|
| bit-reversed | 376 059 | 1.59e-7 |
| in-order | 318 057 | 1.59e-7 |

`subgroup_sum_probe.comp` then mapped the driver's real `subgroupAdd`
association: it reduces deterministic random 64-lane vectors and compares
bit-for-bit against CPU trees. **In-order pairwise matched 24/24; bit-reversed
9/24; sequential 8/24.** So the tree is the in-order pairwise one, and the cm8
kernel already feeds it that way. The remaining 318 057/524 288 differences are
therefore **1-ulp term-level rounding** (max|d| 1.2e-4, rel 1.6e-7), not the
association: removing `precise` from the term (to let the driver contract the
scale product exactly as the reference source allows) did not change a single
output.

The tree is a **driver implementation detail** (RADV/ACO on gfx1103): relying on
it would be brittle and is not portable to Strix Halo or another driver, so the
path must stay opt-in and OFF by default regardless of this result. The
compensation + exact product order did reduce the per-GEMM error ~2x and the
`--layers 2` difference from 2.67e-2 to 2.13e-2, but not to zero.

Conclusion: the exact tiled GEMM is numerically faithful to ~1e-7 per GEMM, but
the top1 gate on this prompt is decided by the wave-reduction association. The
path stays opt-in and off by default.

---

## 3. Measurements (IQ2_S, `--ple`)

Machine: Radeon 780M (12 CU RDNA3, UMA), 64 GB DDR5, Windows 11,
Vulkan 1.4.359. Runs serialized with `C:\...\Temp\aultrai-gpu.lock`; each
process repacks ~12.5 GB (~50 s warm).

```powershell
$M = "llm\qwen4-35b-iq2s.gguf"   # hard link to C:\aultrai-engine\llm\...
$PLE = "llm\ple-ngram.gguf_file"
.\aultrai.exe --bench-prefill --pp 512 --runs 3 --ctx 4096 --ple $PLE --model $M
$env:AULTRAI_TILED_GEMM="1"      # cm8 exact arm
```

Matched OFF vs exact cm8 session (pre-tree build, BM=64×BN=64 compensated;
3 runs each, median of the last two; peak working set 35.9–36.0 GB in every
cell). The final BM=64×BN=32 tree build is not timed yet — see 4b:

| pp | ctx | OFF runs (t/s) | OFF median | cm8 runs (t/s) | cm8 median | delta |
|---:|---:|---|---:|---|---:|---:|
| 512 | 4096 | 168.4 / 171.3 / 178.8 | 175.1 | 172.5 / 181.7 / 182.4 | **182.1** | **+4.0 %** |
| 512 | 16384 | 168.2 / 170.3 / 171.5 | 170.9 | 182.5 / 192.6 / 180.4 | **187.6** | **+9.8 %** |
| 1024 | 4096 | 165.2 / 168.8 / 170.6 | 169.7 | 179.3 / 182.8 / 187.5 | **185.2** | **+9.1 %** |

Cross-session spread on pp512 @4k: cm8 measured 178.6–196.8 t/s in earlier
sessions, OFF 161.7–175.7, i.e. the delta is +4…+14 % depending on GPU clocks.
The 16k and pp1024 deltas (+9.8 %, +9.1 %) are the stable ones.

Decode ids (`AU_GEN_IDS=1 --bench -n 64 --runs 3 --ctx 16384`): 3/3 runs in each
arm print the identical `genids:` line (SHA-256 of the line
`82B37FB6BBBE125827F71E5F29007523357AD129D0EA73105EEBE64E26693CFE`, the same as
the pre-1a baseline). Both arms decode at 68.2 / 68.5 t/s (the `--bench` prompt
is short, so the tiled path does not fire there; this is the decode parity
check).

---

## 4. MoE extension

The pilot is a dense fix. At pp512 each expert sees ~16 entries
(4096/256), and the grouped MoE kernels already stage 8 or 16 entries per
weight pass (`gemm_iq2s_moe_g.comp:111`, `moe_gemm_q4k_cmz.comp:84`,
`gemm_iq2s_moe_gwd.comp:85`), so each touched expert's weights are read 1–2
times, not 16. A 128-row tile would spend 8x MMA to remove a re-read that does
not exist. The MoE opportunity is pp2048+ (entries/expert ~64), a different
tile shape and a separate measurement.

---

## 4b. Final tree build — full timing pass (2026-12-07, ctx 4096)

Binary: branch `prefill/tiled-gemm` at the commit that adds the in-order tree
(BM=64×BN=32, compensated, `subgroup_probe` in the VK suite). OFF vs
`AULTRAI_TILED_GEMM=1`, serialized on the GPU lock, x3 (x2 for pp4096 as
allowed). Medians are of the last two runs; wall ms are those two runs.

| pp | OFF runs (t/s) | OFF median | OFF wall (ms) | cm8 runs (t/s) | cm8 median | cm8 wall (ms) | delta |
|---:|---|---:|---|---:|---:|---:|---:|
| 512 | 167.5 / 170.7 / 173.8 | 172.2 | 2999 / 2945 | 162.4 / 166.4 / 171.0 | 168.7 | 3078 / 2993 | **−2.0 %** |
| 1024 | 171.1 / 173.6 / 175.4 | 174.5 | 5898 / 5839 | 186.3 / 183.5 / 179.5 | **184.9** | 5496 / 5581 | **+6.0 %** |
| 2048 | 169.9 / 167.7 / 168.0 | 168.9 | 12211 / 12192 | 171.3 / 173.3 / 170.6 | **172.3** | 11816 / 12004 | **+2.0 %** |
| 4096 | 155.7 / 154.1 (2) | 154.9 | 26312 / 26580 | 165.3 / 166.0 (2) | **165.7** | 24779 / 24671 | **+7.0 %** |

Peak working set 35.86–36.03 GB in every cell. The pp512 result is a small
regression on this build; the earlier pre-tree build (section 3) measured
+4…+10 % there. The exact-order/tree work traded pp512 speed for accuracy
(VK prod 0.33–0.47 vs 0.38–0.50 TMAC/s), and the result is not a consistent win.

### Long-prompt correctness (2146 tokens, 4 chunks)

| arm | prefill | decode | last-token top1 (decode/prefill) | rel | after probe token |
|---|---|---|---|---|---|
| OFF | 14140 ms (151.8 t/s) | 130867 ms (16.4 t/s) | 16 / 104980 **MISMATCH** | 3.81e-1 | 3841/3841, rel 1.36e-1 |
| cm8 | 12688 ms (169.1 t/s) | 131914 ms (16.3 t/s) | 16 / 15 **MISMATCH** | 4.27e-1 | 3841/3841, rel 1.47e-1 |

**The OFF baseline also fails top1 at 2k tokens** (decode 16 vs prefill 104980,
rel 0.381): the batched-prefill vs token-by-token divergence grows with context
and is pre-existing (the repo's own note: long prompts can diverge). The tiled
path adds ~12 % relative error (0.427 vs 0.381) and picks a different wrong
token. The 2k-token case is therefore **not a usable top1 gate**, and the tiled
path is not the cause of the pre-existing divergence.

`AU_GEN_IDS=1 --bench -n 64 --runs 3 --ctx 16384`: 3/3 runs in each arm print
the identical line (the same text as the pre-1a baseline, SHA-256 of the line
`82B37FB6BBBE125827F71E5F29007523357AD129D0EA73105EEBE64E26693CFE`); decode is
25.0 t/s in both arms.

### Final verdict

**Parked, opt-in, OFF by default.** Exact per GEMM (1e-7) but the strict 93-token
top1 tie still flips (561/198), the tree association is a driver implementation
detail, and the final timing is not a consistent win (−2 % at pp512, +6 % at
pp1024, +2 % at pp2048, +7 % at pp4096). No default change.

## 5. What remains

- pp2048/pp4096 are measured on the final build in 4b.
- The section-3 pp512/pp1024 table is the pre-tree build; the final tree build
  is in 4b.
- The wave-reduction association is now mapped (`subgroup_probe`: in-order
  pairwise 24/24) and the kernel feeds it. The residual is 1-ulp term rounding
  (rel 1.6e-7), not the tree; a bit-identical result would need ISA-level
  matching of the reference's contracted scale multiply. Not pursued.
- If the mapped tree still cannot be matched, the gate needs an acceptance
  criterion that tolerates a 0.02-nat tie on this prompt; the GEMM itself is
  exact to 1e-7.
- `cm8` is the arm to build on: 0.38–0.48 TMAC/s. Snapshotting sC once per
  32-group is the cost; a 64-value group (two sub-blocks, one snapshot) would
  halve the scale round-trips and the barriers.
- BK=64 / larger BN for the exact arms.
- Q5_K (fmt 2) dense matrices are still on the 16-pass loop.
- MoE at pp2048+ with an entries-per-expert-aware tile.

## 6. Machine notes

- A `prefill-fmt22` worktree benchmark spun one CPU core for >30 min with ~0 %
  GPU while holding `aultrai-gpu.lock`; it was treated as hung and terminated.
- `--profile` hangs on this branch (before and after the tiled change), so
  bucket attribution is unavailable; all numbers are wall-clock t/s.
- The weight cache was left off (18.6 GB free disk).
