# Inkling pass-0 reference (INK-058)

Deterministic **pass 0** activations from the pinned llama.cpp commit, used by
INK-030 to localize the first-token divergence and by INK-053 for parity.
Unlike the tokenizer/chat/logprob fixtures in `..`, this reference exposes the
**residual stream inside the model**, not just the final sampled token.

| Item | Value |
|---|---|
| llama.cpp commit | `017c3a785bf2118947b3593f5f7696d4225f0306` |
| Model | `C:\RSI\llm\Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` |
| Model SHA256 | see `manifest.json` |
| Loop count | metadata says **3**; forced to **1** at load (`LLAMA_INKLING_FORCE_PASSES=1`) |
| Softcap | `30.0` (`inkling2_loop.final_logit_softcapping`) |
| Prompts | `P1`–`P3` (same text/ids as `../prompts.json` / `../tokenizer-prompts.json`) |
| Generator | `../../inkling_pass0_reference.ps1` |
| Patch | `llama-inkling-pass0.patch` + `tools/pass0_dump.cpp` |

## Why pass 0

The model has `loop.count = 3` over layers `[6, 18)`. INK-030 diverges at
step 0 (`"otropic"` vs `" Paris"`), before any looped pass can matter. Running
with a single pass removes the cross-pass controller/bank from the graph, so a
difference in the dumped tensors is attributable to the first pass only. The
weights are never changed; only the runtime loop count is overridden.

## Recipe (exact)

```powershell
# 1. pinned checkout (already built on this machine)
$LlamaDir = "$env:TEMP\inkling-llama-017c3a785bf2"   # checked out at 017c3a7
git -C $LlamaDir rev-parse HEAD                        # must match llama-commit.txt

# 2. apply the env hooks + copy the dump tool, then build (incremental, ~1 min)
pwsh tests\inkling_pass0_reference.ps1 -Generate -LlamaDir $LlamaDir

# 3. verify, and optionally prove determinism (second full run)
pwsh tests\inkling_pass0_reference.ps1 -Check
pwsh tests\inkling_pass0_reference.ps1 -Generate -Twice -LlamaDir $LlamaDir
```

`-Generate` is idempotent: it applies `llama-inkling-pass0.patch` only if it is
not already applied, copies `tools/pass0_dump.cpp` + `tools/CMakeLists.txt`
into `<llama>/examples/pass0-dump/`, reconfigures with `LLAMA_BUILD_EXAMPLES=ON`
and builds the `llama-pass0-dump` target. The raw command it runs per prompt is:

```text
LLAMA_INKLING_FORCE_PASSES=1 [LLAMA_INKLING_STOP_AFTER=N] \
  llama-pass0-dump.exe -m <model> -p <text> -o <tmp>
```

Three runs per prompt: full (all 24 visits, logits), `STOP_AFTER=1`, and
`STOP_AFTER=2`.

## The patch

`llama-inkling-pass0.patch` (against the pinned commit) changes only
`src/models/inkling2-loop.cpp`:

1. `LLAMA_INKLING_FORCE_PASSES=<n>` overrides `n_passes` after the metadata is
   read and relaxes the "fixed loop needs ≥ 2 passes" check to ≥ 1.
2. `LLAMA_INKLING_STOP_AFTER=<n>` builds only the first `n` layer visits and
   then runs `build_output()` (output mix + `output_norm` + head). This is the
   reference for `--cmp-acts --layers n`.

No tensor, quantization or metadata byte is modified.

## Files

| Path | Description |
|---|---|
| `manifest.json` | commit, model SHA/size, prompt ids, per-file size + SHA256, block layout |
| `P{1,2,3}/dump.json` | token ids, `n_tokens`, `n_embd`, `n_layer`, `n_vocab`, softcap |
| `P*/ref_x_l1.f32` | output mix + `output_norm` after **only layer 0** (`STOP_AFTER=1`) |
| `P*/ref_x_l2.f32` | output mix + `output_norm` after **only layers 0–1** (`STOP_AFTER=2`) |
| `P*/ref_layer_NN.f32` | residual stream **input to layer NN**, last prompt token (full run) |
| `P*/ref_out_norm.f32` | output mix + `output_norm` of the full pass 0, last token |
| `P*/ref_logits_pre.f32` | first-step logits **before** the final softcap (inverse of post) |
| `P*/ref_logits_post.f32` | first-step logits after `30*tanh(x/30)`, `n_vocab = 200058` |
| `tools/pass0_dump.cpp` | the dump tool (not upstream) |
| `tools/CMakeLists.txt` | example target definition |

All `.f32` files are little-endian `float32`, **token-major** where a matrix is
dumped (only the last-token row is committed). "Block starts" are
`ref_layer_00/06/12/18.f32` (`attn_res.block_size = 6`); these are the states
the depth-wise `mix()` receives as its residual bank.

## Consuming it (INK-030)

`tests/inkling/pass0_probe.ps1` (dev-1) already expects a directory containing
`ref_x_l1.f32`, `ref_x_l2.f32`, `ref_logits_pre.f32`. Point it at `P1`:

```powershell
pwsh tests\inkling\pass0_probe.ps1 -ReferenceDir tests\reference\inkling\pass0\P1
```

`pass0_compare.py` inverts the engine's post-softcap logits and compares
`ours_x_l1/l2` and `ours_logits` against these files, printing `max_abs` and
`bad` per tensor. The reference `P1` pass-0 argmax is `ĠParis` (logit ≈ 37.85),
so the engine's `"otropic"` is a genuine pass-0 bug, not a loop issue.

## Determinism and re-baseline

* UTF-8 (no BOM), LF, two-space JSON, no timestamps; `-Twice` must report
  `byte-identical`.
* `-Check` recomputes the model SHA256 and every fixture hash.
* Changing the commit, model, quantization, prompts or softcap is a reviewed
  re-baseline: record why in INK-058, then run `-Generate`. Never hand-edit a
  `.f32` file to make a comparison pass.
* The llama.cpp build tree is disposable and lives outside the repository; only
  the patch, tool, script and fixtures are committed.
