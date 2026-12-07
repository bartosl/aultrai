# Inkling loop pass-1/2 reference (INK-060)

Full **3-pass** external reference for the looped core (layers 6/11/17) plus
per-step greedy ids/probabilities. Consumed by INK-031 (loop parity) and
INK-053 (release gate). The model runs with its real `loop.count = 3`; the
pass-0 force hook is **not** set.

| Item | Value |
|---|---|
| Model | `C:\RSI\llm\Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` |
| Model SHA256 | see `manifest.json` |
| Passes | 1 and 2 (pass 0 is the INK-058/059 reference) |
| Target layers | 6, 11, 17 (`loop.start=6`, `loop.end=18`, block size 6) |
| Prompts | P1-P3 (same ids as `../tokenizer-prompts.json`) |
| Generator | `../../inkling_loops_reference.ps1` |
| Tool | private pass-0 dump front-end (`AULTRAI_REF_PASS0_DUMP`) plus the private reference patch |

## Recipe (exact)

The external reference toolchain is private and optional. Point the generator
at it with `AULTRAI_REF_DIR` (default `.agents/reference/inkling`); a public
checkout without it still passes `-Check`.

```powershell
# private reference tree, already patched/built by the pass-0 recipe
$RefDir = $env:AULTRAI_REF_DIR   # default: .agents/reference/inkling

pwsh tests\inkling_loops_reference.ps1 -Generate -Twice -RefDir $RefDir
pwsh tests\inkling_loops_reference.ps1 -Check
```

The generator runs the pass-0 dump tool **without** the force-passes hook
(full 3 passes) and with the dump directory set. The true-copy snapshot
mechanism snapshots each stage at compute time, so pass-1/2 stages cannot alias
later passes. Per-step greedy data is projected from the authoritative
reference fixtures (`../greedy-prompts.json`, `../logits/P*.json`), which used
`temperature=0`, `top_k=1`, `top_p=1`, `seed=0`, `n_probs=10`, `n_predict=16`.

## Loop stages

`P*/loop/<stage>.f32`, last prompt token, f32. `index.txt` has
`<name> <nd> <n0> <n1> <n2> <n_tokens> <n_floats>`; the token dimension is the
last tensor dim.

| Stage | What it is |
|---|---|
| `loop_p<pass>_l<layer>_msg_query` | `mix(bank, bank_out, msg_query)` output; shape `[4, n_embd]` = the four controller messages (Q/K/V/FFN) |
| `loop_p<pass>_l<layer>_bank_out` | previous pass output fed to the bank |
| `loop_p<pass>_l<layer>_bank_in_<k>` | k-th prior-pass block state in the bank (RMS-normed by `mix` internally) |
| `loop_p<pass>_l<layer>_ctrl_Q_out` | loop controller output for the Q input |
| `..._ctrl_K_out` / `..._ctrl_V_out` | K / V controller outputs |
| `..._ctrl_FFN_out` | FFN controller output |

`pass` is 1 or 2, `layer` is 6/11/17, so 42 stages per prompt
(2 x 3 x 7; `bank_in` count follows the model's block layout).
Within one pass the bank is **pass-global by construction**: `bank_out` and
`bank_in_0` are byte-identical across layers 6/11/17. `msg_query` and the
controller outputs differ per layer. The loop run also emits the pass-0
`l_inp-*` snapshots (used to rebuild `ref_layer_NN`), which this fixture
ignores.

## Per-step greedy (`P*/greedy.json`)

```json
{
  "schema_version": 1,
  "kind": "inkling-loop-greedy-steps",
  "model": { "file": "...", "size_bytes": 0, "sha256": "<sha>" },
  "source": "external-reference/completion (...)",
  "id": "P1",
  "prompt": "The capital of France is",
  "prompt_ids": [371, 151451, 149879, 151194, 149884],
  "settings": { "n_predict": 16, "temperature": 0.0, "top_k": 1,
                "top_p": 1.0, "seed": 0, "n_probs": 10 },
  "tokens": [152717, 13, "..."],
  "steps": [
    { "index": 0, "chosen": 152717,
      "top": [ { "id": 152717, "logprob": -1.216..., "prob": 0.296... }, "... 10 total" ] }
  ]
}
```

Invariants (enforced by `-Check`): exactly 16 ids and 16 steps; each `top` has
exactly 10 entries; `steps[i].chosen == tokens[i]`; `prob = exp(logprob)`.

INK-031/053 gate: exact 16/16 ids for P1-P3, and per step compare the chosen
logprob and top-10 overlap (>= 8/10) against `steps[i].top`.

## Determinism / re-baseline

* `-Twice` must print `second run byte-identical`; `-Check` recomputes the model
  SHA256 and every fixture hash.
* P1-P3 are fixed inputs. Changing the model, prompts or sampler settings is a
  reviewed re-baseline; never hand-edit a `.f32` or `greedy.json`.
* The pass-0 90 + layer0 115 fixtures are unchanged by this item; the private
  patch only adds loop dump hooks (inactive when the dump directory is unset).
