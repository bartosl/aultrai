# Inkling llama.cpp reference harness

Reproducible reference fixtures for Inkling-2 parity (`INK-050`, consumed by
`INK-053`). The reference is a **pinned llama.cpp commit**, never "master".

| Item | Value |
|---|---|
| llama.cpp commit | `017c3a785bf2118947b3593f5f7696d4225f0306` (`llama-commit.txt`) |
| Tokenizer | `tokenizer.ggml.pre = inkling2`, GPT4O pre-tokenizer, `ignore_merges = true` |
| Model | `C:\RSI\llm\Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` (outside the repo) |
| Model SHA256 | `8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb` |
| Model size | `11,425,259,648` bytes (10.64 GiB) |
| Fixture schema | [`schema.md`](schema.md) |
| Generator | `../../inkling_reference.ps1` + `tools/gguf_fixtures.py` |

The llama.cpp binary is **not committed**. Only the pinned commit, the binary
SHA256, the generator and the fixtures are versioned.

## Quick start

```powershell
# Integrity check (no llama.cpp required)
pwsh tests\inkling_reference.ps1 -Check

# Independent tokenizer/chat baseline from GGUF metadata (no llama.cpp).
# Refuses to overwrite a source=llama.cpp baseline; add -Force to downgrade.
pwsh tests\inkling_reference.ps1 -GenerateMetadata -Force `
  -Model C:\RSI\llm\Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf

# Build the pinned reference into a temp worktree (CPU only, no CUDA/Vulkan)
pwsh tests\inkling_reference.ps1 -Build

# Generate the authoritative fixtures with the pinned llama-server
pwsh tests\inkling_reference.ps1 -Generate `
  -LlamaDir "$env:TEMP\inkling-llama-017c3a785bf2\build\bin\Release"
```

`-Generate` starts `llama-server` on `127.0.0.1:8231` (CPU, `--n-gpu-layers 0`,
ctx 4096), waits for `/health`, then captures:

| Endpoint | Fixture |
|---|---|
| `POST /tokenize` (20 prompts, `add_special=false`) | `tokenizer-prompts.json` |
| `POST /apply-template` (C1-C6) | `chat-cases.json` |
| `POST /completion` (P1-P3, 16 tokens, top-10) | `greedy-prompts.json`, `logits/P*.json` |

Raw responses are kept under `%TEMP%\inkling-ref-raw-<pid>\` for diagnosis.

## Exit codes and SKIP policy

| Code | Meaning |
|---|---|
| `0` | PASS (fixture integrity; all requested reference pieces present) |
| `1` | FAIL (bad commit, hash mismatch, malformed fixture, generation mismatch) |
| `2` | SKIP (llama.cpp or model unavailable, or fixtures not generated yet) |

`SKIP` is printed on its own `[SKIP]`/`SKIP:` line and **is never counted as
PASS**. `-Check` may report `INTEGRITY PASS` while listing SKIPs when the
llama.cpp baseline has not been generated; the final line says explicitly that
the reference baseline is incomplete. Parity tests (INK-053) must propagate the
SKIP, not silently pass.

## Files

| Path | Committed | Description |
|---|---|---|
| `llama-commit.txt` | yes | Exact pinned commit (40-char SHA) |
| `llama-version.txt` | after `-Generate` | Raw `llama-server --version` output |
| `llama-binary.sha256` | after `-Generate` | SHA256 of `llama-server.exe` (and `llama-cli.exe` if present) |
| `prompts.json` | yes | Input: P1-P20 (P1-P7 from the analyst matrix, P8-P20 extended) |
| `tokenizer-prompts.json` | yes | Expected token ids and vocab pieces per prompt |
| `chat-cases.json` | yes | Input cases C1-C6 plus rendered chat prompt |
| `greedy-prompts.json` | after `-Generate` | Greedy 16-token continuation for P1-P3 |
| `logits/P*.json` | after `-Generate` | Top-10 logprobs for each of the 16 steps, P1-P3 |
| `fixtures.manifest.json` | yes | Commit, model hash, file hashes, counts, SKIPs |
| `tools/gguf_fixtures.py` | yes | GGUF reader, tokenizer reconstruction, chat render, assembler |
| `.gitignore` | yes | Ignores local `bin/`, `.llama/`, `.work/` |

## Provenance of the fixtures

The checked-in `tokenizer-prompts.json` and `chat-cases.json` carry:

```json
"source": "llama.cpp"
```

They were captured from the pinned `llama-server` build. The generator can also
produce an independent metadata baseline without llama.cpp; that mode emits
`"source": "gguf-metadata"` and works as follows:

* tokenizer: the exact pinned `inkling2` -> GPT4O pre-tokenizer regex, byte-level
  BPE merges and `ignore_merges` shortcut, all read from the GGUF metadata;
  every prompt is round-trip checked (`decode(encode(text)) == text`);
* chat: the GGUF `tokenizer.chat_template` rendered with Jinja2 after stripping
  llama.cpp's `{% generation %}` masking markers.

This metadata baseline matches the real llama.cpp output 20/20 for tokenizer ids
and 6/6 for chat renders (see above), so it is a useful pre-build check. It is
still **not** a substitute for a llama.cpp parity baseline: INK-053 must treat
`source != "llama.cpp"` as `WARN`/`SKIP` for gate purposes.

## Verified baseline

The checked-in llama.cpp fixtures were generated on 2026-12-04 from a clean
CPU build of commit `017c3a7` (`llama-server --version` reports
`version: 1.1.1-dev (build 1, commit 017c3a7)`):

* `/tokenize` produced exactly the same 20 prompt id vectors as the independent
  metadata reconstruction above (20/20);
* `/apply-template` produced exactly the same C1-C6 renders as the GGUF
  template renderer (6/6);
* `-Generate` was run twice and every fixture hash was identical;
* greedy P1-P3 each produced 16 tokens; logits have 16 steps x top-10 each.

## Determinism and re-baseline

* JSON is UTF-8 without BOM, LF newlines, two-space indent, no timestamps.
* Generation runs twice with byte-identical output on the same model/build.
  Check with:
  ```powershell
  pwsh tests\inkling_reference.ps1 -Generate -LlamaDir <dir>
  git diff --exit-code tests/reference/inkling
  pwsh tests\inkling_reference.ps1 -Generate -LlamaDir <dir>
  git diff --exit-code tests/reference/inkling
  ```
* `fixtures.manifest.json` stores SHA256 of every fixture. `-Check` recomputes
  them and the model SHA256.
* Changing the commit, model, quantization or sampler settings is a reviewed
  re-baseline: explain why in the item/PR, get architect approval, then run
  `-Generate`. Never hand-edit a fixture to make a test pass.

## Why the tokenizer is trusted

The reconstruction is not a guess. `tools/gguf_fixtures.py` implements the same
pieces llama.cpp uses at the pinned commit:

1. GGUF `tokenizer.ggml.tokens` / `merges` / `pre = inkling2` (verified);
2. the GPT4O pre-tokenizer alternative order and the adapted regex from
   `src/llama-vocab.cpp`;
3. GPT-2 byte encoding from `src/unicode.cpp`;
4. rank-ordered BPE with the `ignore_merges` whole-word shortcut.

P1-P20 all pass the byte round-trip and are cross-checked by `-Generate`
against `/tokenize`. P1 (`The capital of France is`) yields the natural
`["The", " capital", " of", " France", " is"]`.

### Known discrepancy with the analyst matrix (needs architect review)

Analyst test matrix U-T1 expects `Inkling` to stay a single token and to *not*
split into `In` + `kling`. The GGUF vocabulary at this revision has no
`Inkling` / `ĠInkling` entry, and the pinned `inkling2` (GPT4O) BPE produces
`["In", "kling"]` (P9) and `["Hello", ",", "ĠIn", "kling", "!"]` (P8). The
fixture records the reference output, not the expected matrix value; do not
hand-edit it. The architect/tester must either re-baseline U-T1 or confirm the
model/tokenizer configuration before INK-053 gates on this prompt.

## Troubleshooting

* `SKIP: llama-server.exe not found` — run `-Build`, or pass `-LlamaDir`.
* `git fetch --depth 1 origin <sha>` fails — the script falls back to fetching
  `master` and checking out the commit; if the commit is unreachable, that is a
  hard failure, not a skip.
* Model hash differs — you are using a different file/quantization; record the
  intentional re-baseline, do not edit the hash.
* `jinja2` missing during `-GenerateMetadata` — tokenizer fixtures are still
  written; chat renders stay `null` and `-Check` prints `[SKIP]`. Install
  `pip install jinja2` or use `-Generate` with llama.cpp.
* `-GenerateMetadata` refuses to run on a `source=llama.cpp` baseline. That is
  deliberate: downgrading an authoritative baseline needs `-Force` and a review.
