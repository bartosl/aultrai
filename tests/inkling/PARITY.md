# Inkling-2 end-to-end parity (INK-053)

`tests/inkling_parity.ps1` is the single entry point for T3 parity. It reads the
pinned llama.cpp fixtures in `tests/reference/inkling/` (INK-050/058/059) and
never writes to them.

```powershell
# Offline fixture integrity. Runtime stages SKIP -> exit 2.
pwsh tests\inkling_parity.ps1 -Check

# Full M1 gate once INK-030/031 are merged (no SKIP allowed).
pwsh tests\inkling_parity.ps1 -Engine C:\aultrai-engine\aultrai.exe

# Pre-INK-030 gate (pass 0 only).
pwsh tests\inkling_parity.ps1 -Engine <exe> -SkipGreedy -Pass0

# One stage, deterministic JSON.
pwsh tests\inkling_parity.ps1 -Engine <exe> -Only logits -Json
```

Exit codes: **0** PASS, **1** FAIL, **2** SKIP. SKIP is printed explicitly and
is never counted as PASS. A missing engine/model or an unsupported
`--gen-raw`/`--logits-raw`/`--test-prefill` yields SKIP, not a green result.

## Stages and gates

| Stage | Gate | Source |
|---|---|---|
| `fixtures` | manifest sizes + SHA256, counts, pinned commit, model SHA | `fixtures.manifest.json`, `pass0/manifest.json` |
| `tokenizer` | **20/20**, U-T1 `In`+`kling`, `bos=-1` | INK-013 runner (`tests/test_tokenizer.ps1`) |
| `chat` | **6/6** exact render C1-C6 | INK-013 runner |
| `greedy` | **16/16** tokens for P1-P3 at `--temp 0` | `greedy-prompts.json` |
| `logits` | argmax exact, top-10 >= 8/10, `max abs(dlogprob) < 0.5` | `logits/P{1,2,3}.json` step 0 |
| `logits.pass0` (`-Pass0`) | full first-step vector: `max abs(dlogit) < 0.5`, argmax exact | `pass0/P*/ref_logits_pre.f32` |
| `prefill` | `max abs(d) <= 1e-5` and top1 OK on both reports | `--test-prefill` output |

The logits comparison follows `tests/inkling/pass0_compare.py` conventions:
post-softcap engine logits are inverted through `cap = 30` before comparison,
non-finite values count as failures, and the absolute tolerance is `0.5`.
End-to-end top-10/Δlogprob use the reference log-softmax values directly.

`-SkipGreedy` marks greedy as optional (not required for the verdict), which is
the only intentional SKIP that can still exit 0. Any other required SKIP exits 2.

## How INK-030 is gated

INK-030 implements **pass 0 only** (no loop repetition). Gate it with:

```powershell
pwsh tests\inkling_parity.ps1 -Engine <exe> -SkipGreedy -Pass0
```

Required: `fixtures`, tokenizer 20/20, chat 6/6, end-to-end logits step 0,
**pass-0 full-vector logits** (`max abs(dlogit) < 0.5`, argmax exact) and
prefill. Greedy is intentionally optional because 16-token output includes loop
passes.

The companion `tests/inkling/pass0_probe.ps1` + `pass0_compare.py` (owned by
INK-030) must also pass: `x_l1`, `x_l2`, `bank0` and `logits_pre` within
`2e-3/2e-3/2e-3/0.5`, argmax exact. That covers substage localization; this
harness covers the engine-facing first-step logits and prefill.

## How INK-031 is gated

INK-031 completes the loop passes. Gate it with the full run:

```powershell
pwsh tests\inkling_parity.ps1 -Engine <exe>
```

Required: tokenizer 20/20, chat 6/6, **greedy 16/16 on P1-P3**, end-to-end
logits top-10/argmax/Δlogprob, and prefill `<= 1e-5`. No SKIP is allowed; the
item must not merge unless the result is PASS with exit 0.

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
  "gates": { "tokenizer_prompts": 20, "chat_cases": 6, "greedy_tokens": 16,
             "logits_steps": 1, "top_k": 10, "top_overlap_min": 8,
             "max_abs_dlogprob": 0.5, "pass0_max_abs": 0.5,
             "prefill_max_abs": 0.00001 },
  "stages": { "fixtures": {...}, "tokenizer": {...}, "chat": {...},
              "greedy": {...}, "logits": {...}, "prefill": {...} },
  "result": "PASS|FAIL|SKIP",
  "exit_code": 0
}
```

Every failing case has `first_mismatch` with the token index (or text index),
reference value and observed value. Greedy additionally reports
`tokens_matched/16`; logits report `top10_overlap` and `max_abs_dlogprob`.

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

* Logits are gated at **step 0** per prompt. The engine has no per-step
  generation-logits output yet; steps 1-15 are covered by greedy 16/16. When
  the engine exposes generation logits, extend the `logits` stage to all steps
  without changing the gate constants.
* `pass0_compare.py` expects post-softcap logits. If the binary emits raw
  pre-softcap logits the inversion clamps at `|z| = 0.999999` and the pass-0
  case fails with a large `max_abs`; that is a real output-contract failure,
  not a harness error.
* Never update a fixture to make a run green. Re-baseline with
  `tests/inkling_reference.ps1 -Generate` / `tests/inkling_pass0_reference.ps1
  -Generate`, record the reason and get architect approval.
