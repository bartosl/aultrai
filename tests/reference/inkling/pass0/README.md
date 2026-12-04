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

`llama-inkling-pass0.patch` (against the pinned commit) changes:

* `src/models/inkling2-loop.cpp`: `LLAMA_INKLING_FORCE_PASSES=<n>` overrides
  `n_passes` after the metadata is read and relaxes the "fixed loop needs ≥ 2
  passes" check to ≥ 1; `LLAMA_INKLING_STOP_AFTER=<n>` builds only the first `n`
  layer visits and then runs `build_output()`.
* `src/models/inkling2.cpp`: extra `cb()` calls for layer-0 substages
  (`l_inp`, `attn_in_q`, `attn_out_pre_conv`, `ffn_norm`,
  `ffn_out_pre_conv`, `bank`).
* `src/llama-graph.{h,cpp}`: when `LLAMA_INKLING_DUMP_DIR` is set, `cb()` creates
  a real **copy** (`ggml_dup`, marked graph output) of each wanted stage. These
  snapshots are written after compute from distinct buffers, so later buffer
  reuse cannot alias a stage.
* `src/llama-context.{h,cpp}`: writes the snapshots (last-token f32) plus
  `index.txt` after a synchronize.
* `examples/CMakeLists.txt`: adds the disposable `pass0-dump` example.

No tensor, quantization or metadata byte is modified.

## Files

| Path | Description |
|---|---|
| `manifest.json` | commit, model SHA/size, prompt ids, per-file size + SHA256, block layout |
| `P{1,2,3}/dump.json` | token ids, `n_tokens`, `n_embd`, `n_layer`, `n_vocab`, softcap |
| `P*/ref_x_l1.f32` | output mix + `output_norm` after **only layer 0** (`STOP_AFTER=1`) |
| `P*/ref_x_l2.f32` | output mix + `output_norm` after **only layers 0–1** (`STOP_AFTER=2`) |
| `P*/ref_layer_NN.f32` | true residual **input to layer NN** (`l_inp-NN` copy), last prompt token (full run) |
| `P*/ref_out_norm.f32` | output mix + `output_norm` of the full pass 0, last token |
| `P*/ref_logits_pre.f32` | first-step logits **before** the final softcap (inverse of post) |
| `P*/ref_logits_post.f32` | first-step logits after `30*tanh(x/30)`, `n_vocab = 200058` |
| `P1/layer0/*.f32` | layer-0 substages, last prompt token (INK-059; see below) |
| `P1/layer0/index.txt` | stage name, `nd`, shape `[n0,n1,n2]`, tokens, float count |
| `compare_layer0.py` | sibling comparator for the layer-0 substages |
| `layer0_aliases.json` | the only stage groups allowed to be byte-identical |
| `test_layer0_aliases.py` | standalone aliasing test (also enforced by `-Check`) |
| `tools/pass0_dump.cpp` | the dump tool (not upstream) |
| `tools/CMakeLists.txt` | example target definition |

All `.f32` files are little-endian `float32`, **token-major** where a matrix is
dumped (only the last-token row is committed). "Block starts" are
`ref_layer_00/06/12/18.f32` (`attn_res.block_size = 6`); these are the states
the depth-wise `mix()` receives as its residual bank.

## Layer-0 substages (INK-059)

`P1/layer0/` captures the inside of `blk.0` from the same pinned full pass-0
run (`LLAMA_INKLING_DUMP_DIR`). Each stage is a **true copy** made in the graph
(`ggml_dup`, marked output) and written after a synchronize; this fixes the
INK-059 v1 alias bug where stage pointers were read after buffer reuse. Each
`.f32` is the **last prompt token** slice, layout `[n0,n1,n2]` from
`index.txt`, f32. The stage name keeps the layer index (`-0`).

| Stage (`<name>-0.f32`) | What it is |
|---|---|
| `l_inp` | embedding/layer input (`inpSA`) = bank 0 before attention |
| `attn_in_q` | attention input after the RMSNorm. `blk.0` is SWA and has no `attn_res_query`, so the Q/K/V inputs are the same tensor; K/V labels are not dumped (they would be false aliases). |
| `Qcur` / `Kcur` / `Vcur` | Q/K/V after the projections, dynamic conv, clip/QK-clip and V RMSNorm (`[head_dim, heads]`, `[head_dim, kv_heads]`) |
| `Rcur` | relative-position projection before the bias matmul (`[n_relative, heads]`) |
| `attn_out_pre_conv` | attention output × sigmoid gate, **before** `attn_post_conv` |
| `attn_out` | post-attention, after `attn_post_conv` (pre-FFN) |
| `bank` | `inpSA` pushed into the depth-mix bank (equals `l_inp-0`) |
| `ffn_inp` | residual stream entering the FFN branch (`blk.0` is a block start, so this equals `attn_out`) |
| `ffn_norm` | FFN input after the depth mix + `ffn_norm` RMSNorm |
| `ffn_moe_logits` / `ffn_moe_probs` / `ffn_moe_probs_biased` | router logits / sigmoid / +`exp_probs_b` |
| `ffn_moe_weights` / `_norm` / `_scaled` | selected-expert weights (top-8), normalized, ×`expert_weights_scale=8` |
| `ffn_moe_gate` / `ffn_moe_up` | selected-expert gate/up projections (`[n_ff_exp, 8]`) |
| `ffn_moe_situ` | SITU(gate, up) (`[n_ff_exp, 8]`) |
| `ffn_moe_down` | selected-expert down projection (`[n_embd, 8]`) |
| `ffn_out_pre_conv` | MoE output **before** `ffn_post_conv` |
| `ffn_out` | after `ffn_post_conv` (what the layer adds to the residual) |
| `l_out` | true layer output after the post-FFN residual add (= `l_inp-1` = `ref_layer_01.f32`) |

The `ffn_moe_*` tensors are per selected expert (dim 1 = `n_expert_used = 8`),
not summed. This isolates router vs expert vs SITU vs down errors.

### Expected-equal groups (aliasing test)

`layer0_aliases.json` declares the only stages that are byte-identical **by
construction**:

| Group | Why |
|---|---|
| `l_inp-0`, `bank-0` | bank 0 is the pre-attention input |
| `attn_out-0`, `ffn_inp-0` | `blk.0` is a block start: no residual add before the FFN |

Everything else must differ. `-Check` groups the manifest hashes and fails if
any other pair is identical (or if a declared group differs). Standalone test:

```powershell
python tests\reference\inkling\pass0\test_layer0_aliases.py `
    tests\reference\inkling\pass0\P1\layer0
```

The v1 bug had `attn_out = ffn_inp = l_out`; the test explicitly rejects
`l_out-0 == attn_out-0`.

### Comparator

`compare_layer0.py` consumes the reference and an engine dump directory with
the same file names:

```powershell
python tests\reference\inkling\pass0\compare_layer0.py `
    tests\reference\inkling\pass0\P1\layer0 <engine-layer0-dir> [--tol=2e-3]
```

It prints `name n max_abs rel bad -> PASS/FAIL`, `LAYER0: PASS|DIVERGE`, and
exits nonzero on any mismatch or missing stage. `--list` prints the stage
shapes without comparing. To integrate with INK-030, dump the same last-token
slices (the stage names above) and call this script; the INK-058 contract
(`ref_x_l1/l2`, `ref_logits_pre`) is unchanged.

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
