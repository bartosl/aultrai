# Inkling reference fixtures

Reproducible reference fixtures for Inkling-2 parity (`INK-050`, consumed by
`INK-053`). The public tree contains only the fixture JSON and the integrity
checker; the external reference toolchain that produced them is private and
optional.

| Item | Value |
|---|---|
| Tokenizer | `tokenizer.ggml.pre = inkling2`, GPT4O pre-tokenizer, `ignore_merges = true` |
| Model | `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` (outside the repo) |
| Model SHA256 | `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb` |
| Model size | `11,425,259,648` bytes (10.64 GiB) |
| Fixture schema | [`schema.md`](schema.md) |
| Generator | `../../inkling_reference.ps1` + `tools/gguf_fixtures.py` |

No external binary, checkout or provenance file is committed. Fixtures marked
`source: external-reference` were captured from the private toolchain; fixtures
marked `source: gguf-metadata` are an independent reconstruction from the GGUF
metadata. Both are usable by the public tests.

## Quick start

```powershell
# Integrity check (no private files required)
pwsh tests\inkling_reference.ps1 -Check

# Independent tokenizer/chat baseline from GGUF metadata (no private toolchain).
# Refuses to overwrite a source=external-reference baseline; add -Force to
# downgrade.
pwsh tests\inkling_reference.ps1 -GenerateMetadata -Force `
  -Model C:\RSI\llm\Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf

# Regenerate authoritative fixtures with an external reference server.
# Set AULTRAI_REF_SERVER to the server executable, or pass -RefServer.
pwsh tests\inkling_reference.ps1 -Generate -RefServer <server.exe>
```

`-Generate` starts the external reference server on `127.0.0.1:8231` (CPU,
`--n-gpu-layers 0`, ctx 4096), waits for `/health`, then captures:

| Endpoint | Fixture |
|---|---|
| `POST /tokenize` (20 prompts, `add_special=false`) | `tokenizer-prompts.json` |
| `POST /apply-template` (C1-C6) | `chat-cases.json` |
| `POST /completion` (P1-P3, 16 tokens, top-10) | `greedy-prompts.json`, `logits/P*.json` |

Raw responses are kept under `%TEMP%\inkling-ref-raw-<pid>\` for diagnosis.
`-Generate` skips cleanly (exit 2) when the server or model is unavailable.

## Reference directory

The reference scripts look for private artifacts in `AULTRAI_REF_DIR`, default
`.agents/reference/inkling` (gitignored). The directory is optional: a public
checkout without it still passes `-Check`. CI must not require it.

## Exit codes and SKIP policy

| Code | Meaning |
|---|---|
| `0` | PASS (fixture integrity; all requested reference pieces present) |
| `1` | FAIL (hash mismatch, malformed fixture, generation mismatch) |
| `2` | SKIP (external reference or model unavailable, or fixtures not generated yet) |

`SKIP` is printed on its own `[SKIP]`/`SKIP:` line and **is never counted as
PASS**. `-Check` may report `INTEGRITY PASS` while listing SKIPs when the
external baseline has not been generated; the final line says explicitly that
the reference baseline is incomplete. Parity tests (INK-053) must propagate the
SKIP, not silently pass.

## Files

| Path | Committed | Description |
|---|---|---|
| `prompts.json` | yes | Input: P1-P20 (P1-P7 from the analyst matrix, P8-P20 extended) |
| `tokenizer-prompts.json` | yes | Expected token ids and vocab pieces per prompt |
| `chat-cases.json` | yes | Input cases C1-C6 plus rendered chat prompt |
| `greedy-prompts.json` | yes | Greedy 16-token continuation for P1-P3 |
| `logits/P*.json` | yes | Top-10 logprobs for each of the 16 steps, P1-P3 |
| `fixtures.manifest.json` | yes | Model hash, file hashes, counts, SKIPs |
| `tools/gguf_fixtures.py` | yes | GGUF reader, tokenizer reconstruction, chat render, assembler |
| `pass0/` | yes | Deterministic pass-0 activations and manifest |
| `loops/` | yes | Loop pass-1/2 activations and per-step greedy fixtures |
| `.gitignore` | yes | Ignores local binaries and work directories |

## Provenance of the fixtures

The checked-in `tokenizer-prompts.json` and `chat-cases.json` carry:

```json
"source": "external-reference"
```

They were captured from the private external toolchain. The generator can also
produce an independent metadata baseline without that toolchain; that mode
emits `"source": "gguf-metadata"` and works as follows:

* tokenizer: the exact pinned `inkling2` -> GPT4O pre-tokenizer regex, byte-level
  BPE merges and `ignore_merges` shortcut, all read from the GGUF metadata;
  every prompt is round-trip checked (`decode(encode(text)) == text`);
* chat: the GGUF `tokenizer.chat_template` rendered with Jinja2 after stripping
  the optional generation-masking markers.

This metadata baseline matches the external reference output 20/20 for
tokenizer ids and 6/6 for chat renders (see above), so it is a useful pre-build
check. It is still **not** a substitute for an external parity baseline:
INK-053 must treat `source != "external-reference"` as `WARN`/`SKIP` for gate
purposes.

## Verified baseline

The checked-in fixtures were generated on 2026-12-04 from a clean CPU build of
the private reference toolchain:

* `/tokenize` produced exactly the same 20 prompt id vectors as the independent
  metadata reconstruction above (20/20);
* `/apply-template` produced exactly the same C1-C6 renders as the GGUF
  template renderer (6/6);
* generation was run twice and every fixture hash was identical;
* greedy P1-P3 each produced 16 tokens; logits have 16 steps x top-10 each.

## Determinism and re-baseline

* JSON is UTF-8 without BOM, LF newlines, two-space indent, no timestamps.
* Generation runs twice with byte-identical output on the same model/build.
  Check with:
  ```powershell
  pwsh tests\inkling_reference.ps1 -Generate -RefServer <server.exe>
  git diff --exit-code tests/reference/inkling
  pwsh tests\inkling_reference.ps1 -Generate -RefServer <server.exe>
  git diff --exit-code tests/reference/inkling
  ```
* `fixtures.manifest.json` stores SHA256 of every fixture. `-Check` recomputes
  them and the model SHA256.
* Changing the model, quantization or sampler settings is a reviewed
  re-baseline: explain why in the item/PR, get architect approval, then run
  `-Generate`. Never hand-edit a fixture to make a test pass.

## Why the tokenizer is trusted

The reconstruction is not a guess. `tools/gguf_fixtures.py` implements the
tokenizer semantics defined by the GGUF metadata:

1. GGUF `tokenizer.ggml.tokens` / `merges` / `pre = inkling2` (verified);
2. the GPT4O pre-tokenizer alternative order and adapted regex;
3. GPT-2 byte encoding;
4. rank-ordered BPE with the `ignore_merges` whole-word shortcut.

P1-P20 all pass the byte round-trip and are cross-checked by `-Generate`
against `/tokenize`. P1 (`The capital of France is`) yields the natural
`["The", " capital", " of", " France", " is"]`.

### Known discrepancy with the analyst matrix (needs architect review)

Analyst test matrix U-T1 expects `Inkling` to stay a single token and to *not*
split into `In` + `kling`. The GGUF vocabulary at this revision has no
`Inkling` / `GInkling` entry, and the `inkling2` (GPT4O) BPE produces
`["In", "kling"]` (P9) and `["Hello", ",", "GIn", "kling", "!"]` (P8). The
fixture records the reference output, not the expected matrix value; do not
hand-edit it. The architect/tester must either re-baseline U-T1 or confirm the
model/tokenizer configuration before INK-053 gates on this prompt.

## Troubleshooting

* `SKIP: external reference server not found` - set `AULTRAI_REF_SERVER` or pass
  `-RefServer`.
* Model hash differs - you are using a different file/quantization; record the
  intentional re-baseline, do not edit the hash.
* `jinja2` missing during `-GenerateMetadata` - tokenizer fixtures are still
  written; chat renders stay `null` and `-Check` prints `[SKIP]`. Install
  `pip install jinja2` or use `-Generate` with the external server.
* `-GenerateMetadata` refuses to run on a `source=external-reference` baseline.
  That is deliberate: downgrading an authoritative baseline needs `-Force` and
  a review.
