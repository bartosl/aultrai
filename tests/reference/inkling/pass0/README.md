# Inkling pass-0 reference (INK-058)

Deterministic **pass 0** activations from the external reference toolchain,
used by INK-030 to localize the first-token divergence and by INK-053 for
parity. Unlike the tokenizer/chat/logprob fixtures in `..`, this reference
exposes the **residual stream inside the model**, not just the final sampled
token.

| Item | Value |
|---|---|
| Model | `C:\RSI\llm\Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` |
| Model SHA256 | see `manifest.json` |
| Loop count | metadata says **3**; forced to **1** at load by the private toolchain |
| Softcap | `30.0` (`inkling2_loop.final_logit_softcapping`) |
| Prompts | `P1`-`P3` (same text/ids as `../prompts.json` / `../tokenizer-prompts.json`) |
| Generator | `../../inkling_pass0_reference.ps1` |
| Tool | private pass-0 dump front-end (`AULTRAI_REF_PASS0_DUMP`, not shipped) |

## Why pass 0

The model has `loop.count = 3` over layers `[6, 18)`. INK-030 diverges at
step 0 (`"otropic"` vs `" Paris"`), before any looped pass can matter. Running
with a single pass removes the cross-pass controller/bank from the graph, so a
difference in the dumped tensors is attributable to the first pass only. The
weights are never changed; only the runtime loop count is overridden.

## Recipe (exact)

The external reference toolchain and its patch are private. Point the checker
at them with `AULTRAI_REF_DIR` (default `.agents/reference/inkling`); a public
checkout without them still passes `-Check`.

```powershell
# 1. private reference tree, already patched/built outside the repository
$RefDir = $env:AULTRAI_REF_DIR   # default: .agents/reference/inkling

# 2. apply the private env hooks + copy our dump tool, then build
pwsh tests\inkling_pass0_reference.ps1 -Generate -RefDir $RefDir

# 3. verify, and optionally prove determinism (second full run)
pwsh tests\inkling_pass0_reference.ps1 -Check
pwsh tests\inkling_pass0_reference.ps1 -Generate -Twice -RefDir $RefDir
```

`-Generate` is idempotent: it applies the private patch only if it is not
already applied, copies the private dump front-end from `$RefDir/pass0_tools`
into the external tree's examples directory, reconfigures with examples enabled
and builds the pass-0 dump target. The raw command it runs per prompt is:

```text
<reference env prefix>_FORCE_PASSES=1 [<prefix>_STOP_AFTER=N] \
  <pass0-dump> -m <model> -p <text> -o <tmp>
```

Three runs per prompt: full (all 24 visits, logits), `STOP_AFTER=1`, and
`STOP_AFTER=2`.

## The private patch

The patch (kept in the private reference directory) changes:

* the loop model: a force-passes override and a stop-after hook that builds
  only the first `n` layer visits before `build_output()`;
* the base model: extra `cb()` calls for layer-0 substages
  (`l_inp`, `attn_in_q`, `attn_out_pre_conv`, `ffn_norm`,
  `ffn_out_pre_conv`, `bank`);
* the graph layer: when the dump directory is set, `cb()` creates a real
  **copy** (marked graph output) of each wanted stage. These snapshots are
  written after compute from distinct buffers, so later buffer reuse cannot
  alias a stage;
* the context layer: writes the snapshots (last-token f32) plus `index.txt`
  after a synchronize;
* the examples CMake file: adds the disposable pass-0 dump example.

No tensor, quantization or metadata byte is modified.

## Files

| Path | Description |
|---|---|
| `manifest.json` | model SHA/size, prompt ids, per-file size + SHA256, block layout |
| `P{1,2,3}/dump.json` | token ids, `n_tokens`, `n_embd`, `n_layer`, `n_vocab`, softcap |
| `P*/ref_x_l1.f32` | output mix + `output_norm` after **only layer 0** (`STOP_AFTER=1`) |
| `P*/ref_x_l2.f32` | output mix + `output_norm` after **only layers 0-1** (`STOP_AFTER=2`) |
| `P*/ref_layer_NN.f32` | true residual **input to layer NN** (`l_inp-NN` copy), last prompt token (full run) |
| `P*/ref_out_norm.f32` | output mix + `output_norm` of the full pass 0, last token |
| `P*/ref_logits_pre.f32` | first-step logits **before** the final softcap (inverse of post) |
| `P*/ref_logits_post.f32` | first-step logits after `30*tanh(x/30)`, `n_vocab = 200058` |
| `P1/layer0/*.f32` | layer-0 substages, last prompt token (INK-059; see below) |
| `P1/layer0/index.txt` | stage name, `nd`, shape `[n0,n1,n2]`, tokens, float count |
| `compare_layer0.py` | sibling comparator for the layer-0 substages |
| `layer0_aliases.json` | the only stage groups allowed to be byte-identical |
| `test_layer0_aliases.py` | standalone aliasing test (also enforced by `-Check`) |
| `$RefDir/pass0_tools/pass0_dump.cpp` | private dump front-end (not shipped) |
| `$RefDir/pass0_tools/CMakeLists.txt` | private example target definition |

All `.f32` files are little-endian `float32`, **token-major** where a matrix is
dumped (only the last-token row is committed). "Block starts" are
`ref_layer_00/06/12/18.f32` (`attn_res.block_size = 6`); these are the states
the depth-wise `mix()` receives as its residual bank.

## Layer-0 substages (INK-059)

`P1/layer0/` captures the inside of `blk.0` from the same private full pass-0
run (via the dump directory hook). Each stage is a **true copy** made in the
graph and written after a synchronize; this fixes the INK-059 v1 alias bug
where stage pointers were read after buffer reuse. Each `.f32` is the **last
prompt token** slice, layout `[n0,n1,n2]` from `index.txt`, f32. The stage name
keeps the layer index (`-0`).

| Stage (`<name>-0.f32`) | What it is |
|---|---|
| `l_inp` | embedding/layer input (`inpSA`) = bank 0 before attention |
| `attn_in_q` | attention input after the RMSNorm. `blk.0` is SWA and has no `attn_res_query`, so the Q/K/V inputs are the same tensor; K/V labels are not dumped (they would be false aliases). |
| `Qcur` / `Kcur` / `Vcur` | Q/K/V after the projections, dynamic conv, clip/QK-clip and V RMSNorm (`[head_dim, heads]`, `[head_dim, kv_heads]`) |
| `Rcur` | relative-position projection before the bias matmul (`[n_relative, heads]`) |
| `attn_out_pre_conv` | attention output x sigmoid gate, **before** `attn_post_conv` |
| `attn_out` | post-attention, after `attn_post_conv` (pre-FFN) |
| `bank` | `inpSA` pushed into the depth-mix bank (equals `l_inp-0`) |
| `ffn_inp` | residual stream entering the FFN branch (`blk.0` is a block start, so this equals `attn_out`) |
| `ffn_norm` | FFN input after the depth mix + `ffn_norm` RMSNorm |
| `ffn_moe_logits` / `ffn_moe_probs` / `ffn_moe_probs_biased` | router logits / sigmoid / +`exp_probs_b` |
| `ffn_moe_weights` / `_norm` / `_scaled` | selected-expert weights (top-8), normalized, x`expert_weights_scale=8` |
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
`bad` per tensor. The reference `P1` pass-0 argmax is `GParis` (logit ~ 37.85),
so the engine's `"otropic"` is a genuine pass-0 bug, not a loop issue.

## Determinism and re-baseline

* UTF-8 (no BOM), LF, two-space JSON, no timestamps; `-Twice` must report
  `byte-identical`.
* `-Check` recomputes the model SHA256 and every fixture hash.
* Changing the model, quantization, prompts or softcap is a reviewed
  re-baseline: record why in INK-058, then run `-Generate`. Never hand-edit a
  `.f32` file to make a comparison pass.
* The external reference build tree is disposable and lives outside the
  repository; only our tool, script and fixtures are committed. The private
  patch stays in `AULTRAI_REF_DIR`.
