# Inkling-2 end-to-end parity (INK-053)

`tests/inkling_parity.ps1` is the single entry point for T3 parity. It reads the
pinned llama.cpp fixtures in `tests/reference/inkling/` (INK-050/058/059) and
never writes to them.

```powershell
# Offline fixture integrity. Runtime stages SKIP -> exit 2.
pwsh tests\inkling_parity.ps1 -Check

# Full M1 gate once INK-030/031 are merged (no SKIP allowed).
pwsh tests\inkling_parity.ps1 -Engine <post-INK-031 exe>

# Pre-INK-030 gate (pass 0 only).
pwsh tests\inkling_parity.ps1 -Engine <exe> -SkipGreedy -Pass0

# One stage, deterministic JSON.
pwsh tests\inkling_parity.ps1 -Engine <exe> -Only greedy -Json
```

Exit codes: **0** PASS, **1** FAIL, **2** SKIP. SKIP is printed explicitly and
is never counted as PASS. A missing engine/model or an unsupported required
engine command (`--logits-ids`, `--logits-raw`, `--test-prefill`) yields SKIP,
not a green result. A numeric divergence is FAIL, not SKIP.

## M1 contracts (INK-031 q8)

The approved M1 gate is precision-limited: it does **not** require generated
16/16 tokens. It requires the model to assign the reference choice the right
probability under teacher forcing, and requires the argmax to agree on most
steps.

| Stage | Gate | Source |
|---|---|---|
| `fixtures` | manifest sizes + SHA256, counts, pinned commit, model SHA | `fixtures.manifest.json`, `pass0/manifest.json` |
| `tokenizer` | **20/20**, U-T1 `In`+`kling`, `bos=-1` | INK-013 runner (`tests/test_tokenizer.ps1`) |
| `chat` | **6/6** exact render C1-C6 | INK-013 runner |
| `greedy` | **teacher-forced q8**: each step `abs(dlogprob(ref chosen)) <= 0.6` and ref chosen in engine top-10; **argmax agreement >= 14/16** per prompt | `greedy-prompts.json` + `logits/P{1,2,3}.json` |
| `greedy.generated` | **diagnostic only** (text/token match, normally 13/16, 16/16, 1/16) | `--gen-raw` |
| `logits` | step 0: argmax exact, top-10 >= 8/10, `max abs(dlogprob) <= 1.0` | `logits/P{1,2,3}.json` step 0 |
| `logits.pass0` (`-Pass0`) | forced 1 pass: top1 exact, top-10 >= 9/10, `max abs(dlogit) <= 1.0` | `pass0/P*/ref_logits_pre.f32` |
| `prefill` | `max abs(d) <= 1e-5` and top1 OK on both reports | `--test-prefill` output |

Teacher-forced decoding uses the engine's `--logits-ids`,
`--logits-prompt <n>` and `--logits-dir <dir>` hook. For each prompt it feeds
`prompt_ids + reference_tokens[0..15]` and reads `step_00.f32`..`step_15.f32`.
At step `k` the reference chosen id is `tokens[k]`, its reference logprob is
`logits/P*.json steps[k].chosen.logprob`, and the engine logprob is the
log-softmax of that id in `step_k.f32`. No resync/tail gate is applied.

`generated` 16/16 remains visible but never changes the greedy stage result.
Strict generated 16/16 moves to **INK-061/M2**.

The logits comparison follows `tests/inkling/pass0_compare.py` conventions:
post-softcap engine logits are inverted through `cap = 30` before comparison,
non-finite values count as failures. End-to-end top-10/Δlogprob use the
reference log-softmax values directly.

`-SkipGreedy` marks greedy as optional (not required for the verdict), which is
the only intentional SKIP that can still exit 0. Any other required SKIP exits 2.

## How INK-030 is gated

INK-030 implements **pass 0 only** (no loop repetition). Gate it with:

```powershell
pwsh tests\inkling_parity.ps1 -Engine <exe> -SkipGreedy -Pass0
```

Required: `fixtures`, tokenizer 20/20, chat 6/6, end-to-end logits step 0,
**forced pass-0 logits** and prefill. Greedy is intentionally optional because
16-token output includes loop passes.

`-Pass0` fetches first-step logits with `AULTRAI_INK_PASSES=1` **for the pass-0
fetch only**; the end-to-end `logits` stage still runs the normal 3-pass graph.
Comparing 3-pass logits to the 1-pass INK-058 reference is invalid. Gate:
top1 exact, top-10 overlap >= 9/10, `max abs(dlogit) <= 1.0`.

The companion `tests/inkling/pass0_probe.ps1` + `pass0_compare.py` (owned by
INK-030) must also pass: `x_l1`, `x_l2`, `bank0`, `logits_pre` within
`2e-3 / 2e-3 / 2e-3 / 0.5`, argmax exact. That covers substage localization;
this harness covers the engine-facing first-step logits and prefill.

## How INK-031 is gated

INK-031 completes the loop passes. Gate it with the full run:

```powershell
pwsh tests\inkling_parity.ps1 -Engine <post-INK-031 exe>
```

Required: tokenizer 20/20, chat 6/6, **teacher-forced greedy q8 on P1-P3**
(per-step contract + argmax >= 14/16), end-to-end logits step 0, and prefill
`<= 1e-5`. No SKIP is allowed; the item must not merge unless the result is
PASS with exit 0. Generated greedy text is reported but does not gate M1.

Verified on the post-INK-031 `w8-loops` binary: greedy PASS (argmax 14/16,
16/16, 15/16; max step Δ 0.383, 0.198, 0.557; generated diagnostic 13/16,
16/16, 1/16), logits PASS (step-0 Δ 0.470, 0.359, 0.262), pass0 PASS (max
Δ 0.769, 0.878, 0.707; top10 10/10), tokenizer/chat/prefill PASS.

## Report format

`-Json` writes exactly one JSON object to stdout (progress goes to stderr);
`-Report <path>` writes the same object as UTF-8/LF. There are no timestamps or
durations, so two runs on the same binary produce byte-identical output.
Key fields:

```json
{
  "schema_version": 1,
  "kind": "aultrai-inkling-parity",
  "mode": "check|run",
  "inputs": { "engine": null, "model": "...", "reference_dir": "...",
              "skip_greedy": false, "pass0": false, "only": [] },
  "provenance": { "engine_commit": "...", "engine_sha256": "...",
                  "llama_commit": "017c3a7...", "model_sha256": "...",
                  "model_sha256_source": "computed|fixture" },
  "gates": {
    "tokenizer_prompts": 20, "chat_cases": 6, "greedy_tokens": 16,
    "greedy_teacher_forced_steps": 16,
    "teacher_forced_max_abs_dlogprob": 0.6,
    "teacher_forced_argmax_min": 14,
    "generated_greedy_is_diagnostic": true,
    "logits_steps": 1, "top_k": 10, "top_overlap_min": 8,
    "end2end_max_abs_dlogprob": 1.0,
    "pass0_max_abs_logit": 1.0, "pass0_top_overlap_min": 9,
    "prefill_max_abs": 0.00001
  },
  "stages": { "fixtures": {...}, "tokenizer": {...}, "chat": {...},
              "greedy": {...}, "logits": {...}, "prefill": {...} },
  "result": "PASS|FAIL|SKIP",
  "exit_code": 0
}
```

Each greedy case contains `gate: "teacher-forced-q8"`, `steps` (16 records with
`chosen`, `argmax_ours`, `argmax_match`, `chosen_in_top10`, `ref_logprob`,
`our_logprob`, `dlogprob`, `result`), `argmax_agreement`,
`max_abs_dlogprob_chosen`, `generated` (diagnostic `tokens_matched`,
`tokens_total`, `text_match`) and `first_mismatch`. Logits cases report
`top10_overlap`, `max_abs_dlogprob`; pass-0 cases report `max_abs_logit` and
`top10_overlap`.

## Fixture integrity note

`fixtures.manifest.json` currently records a size/hash for `llama-version.txt`
that does not match the committed file (pre-existing INK-050 drift; the
reference harness `tests/inkling_reference.ps1 -Check` reports the same). The
parity harness treats `llama-version.txt` and `llama-binary.sha256` as
provenance only: a mismatch is printed as `[warn]` and does not fail the gate.
All data fixtures consumed by a gate (tokenizer, chat, greedy, logits, pass0)
are hard failures on any hash/size mismatch. Fixing the manifest is a reviewed
INK-050 re-baseline, not a parity-harness change.

## Limitations / follow-ups

* Teacher-forced greedy requires `--logits-ids` / `--logits-dir`. An older
  binary without that hook reports greedy SKIP (exit 2), never PASS.
* End-to-end `logits` is gated at **step 0** per prompt. Teacher-forced greedy
  covers all 16 steps' chosen logprobs; extending `logits` to full per-step
  distributions can reuse the same step files when needed.
* `pass0_compare.py` expects post-softcap logits. If the binary emits raw
  pre-softcap logits the inversion clamps at `|z| = 0.999999` and the pass-0
  case fails with a large `max_abs`; that is a real output-contract failure,
  not a harness error.
* Never update a fixture to make a run green. Re-baseline with
  `tests/inkling_reference.ps1 -Generate` / `tests/inkling_pass0_reference.ps1
  -Generate`, record the reason and get architect approval.
