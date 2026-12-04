# Inkling reference fixture schema (v1)

All files are UTF-8 (no BOM), LF newlines, JSON with two-space indent. Arrays
keep the order defined below. There are no timestamps; repeated generation must
be byte-identical.

`schema_version` is `1` in every generated document. Consumers must reject an
unknown `schema_version`.

Common blocks:

```json
"llama_commit": "017c3a785bf2118947b3593f5f7696d4225f0306",
"model": {
  "file": "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf",
  "path": "C:\\RSI\\llm\\Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf",
  "size_bytes": 11425259648,
  "sha256": "<64 lowercase hex>"
},
"source": "llama.cpp"
```

`source` values:

| Value | Meaning | Gate use |
|---|---|---|
| `llama.cpp` | Captured from the pinned `llama-server` endpoints | Authoritative |
| `llama.cpp/llama-server /tokenize` | Same, per-file annotation | Authoritative |
| `llama.cpp/llama-server /apply-template` | Same, per-file annotation | Authoritative |
| `llama.cpp/llama-server /completion` | Same, per-file annotation | Authoritative |
| `gguf-metadata` | Independent reconstruction from GGUF tokenizer metadata | Preliminary only: `WARN`/`SKIP` for parity gates |
| `gguf-chat-template` | Rendered from the GGUF template with Jinja2 | Preliminary only |
| `unavailable` | Chat rendering skipped (no jinja2) | `SKIP` |

---

## `prompts.json` (input, committed)

```json
{
  "schema_version": 1,
  "kind": "inkling-tokenizer-prompts",
  "note": "string",
  "prompts": [
    { "id": "P1", "text": "The capital of France is", "purpose": "string" }
  ]
}
```

* `id` is `P1`..`P20`; `text` is the exact prompt (no implicit BOS/EOS).
* P1-P7 are fixed by the analyst test matrix. Editing this file is a reviewed
  input change and requires a tokenizer fixture re-baseline.

## `tokenizer-prompts.json`

```json
{
  "schema_version": 1,
  "kind": "inkling-tokenizer-reference",
  "llama_commit": "<sha>",
  "model": { "...": "..." },
  "source": "llama.cpp",
  "pre_tokenizer": "inkling2",
  "add_bos": false,
  "add_special": false,
  "ignore_merges": true,
  "note": "string",
  "prompts": [
    {
      "id": "P1",
      "text": "The capital of France is",
      "purpose": "English, short factual prompt",
      "count": 5,
      "ids": [371, 151451, 149879, 151194, 149884],
      "tokens": ["The", "Ġcapital", "Ġof", "ĠFrance", "Ġis"]
    }
  ]
}
```

Invariants:

* exactly 20 entries, `P1`..`P20`, in order;
* `count == ids.length == tokens.length` and `count > 0`;
* `ids` are vocab ids; `tokens` are the raw GGUF vocab strings (byte-level
  encoding, e.g. `Ġ` for a leading space). Compare `ids`, not `tokens`.
* No BOS/EOS is added (`add_bos=false`, `add_special=false`).

INK-053 compares the engine's `--tokenize` ids against `ids` (20/20 gate).

## `chat-cases.json`

```json
{
  "schema_version": 1,
  "kind": "inkling-chat-reference",
  "llama_commit": "<sha>",
  "model": { "...": "..." },
  "source": "llama.cpp/llama-server /apply-template",
  "reasoning_effort_default": 0.9,
  "note": "string",
  "cases": [
    {
      "id": "C1",
      "messages": [ { "role": "user", "content": "Hello" } ],
      "render": "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>Hello<|end_message|>"
    }
  ]
}
```

* exactly C1-C6, in order;
* optional `tools` array is present only on C4 and is passed to the template;
* C5 appends a final user message and C6 a `tool` result. `llama-server` treats
  a trailing assistant message as a continuation and strips the turn-ending
  markers; the follow-up makes the reference a complete assistant turn render.
* `render` is the exact prompt string returned by `/apply-template` (or the
  GGUF template renderer), including every control token. `null` means not
  generated yet and must produce `SKIP`.
* `reasoning_effort_default = 0.9` is the template default; cases do not set a
  per-case effort.

INK-053 compares the engine's chat render byte-for-byte with `render`.

## `greedy-prompts.json`

```json
{
  "schema_version": 1,
  "kind": "inkling-greedy-reference",
  "llama_commit": "<sha>",
  "model": { "...": "..." },
  "source": "llama.cpp/llama-server /completion",
  "settings": {
    "n_predict": 16,
    "temperature": 0.0,
    "top_k": 1,
    "top_p": 1.0,
    "seed": 0,
    "n_probs": 10
  },
  "note": "string",
  "results": [
    {
      "id": "P1",
      "prompt": "The capital of France is",
      "prompt_ids": [371, 151451, 149879, 151194, 149884],
      "tokens": [149884, 149879, 371, 151194, 149879, 151451, 149884, 371, 149884, 149879, 151194, 371, 151451, 149884, 149879, 371],
      "text": " is of The France of capital is The is of France The capital is of The"
    }
  ]
}
```

* `results` has exactly P1-P3, in order;
* each `tokens` has exactly 16 entries; generation fails rather than writing a
  short vector if the model stops early;
* `prompt_ids` equals the `tokenizer-prompts.json` ids for the same id;
* `text` is the concatenation of the raw token strings, for diagnostics only.

INK-053 compares the engine's 16 greedy token ids at `temp=0` (`16/16` gate)
and reports the first differing index plus the top-2 margin.

## `logits/P*.json`

One file per prompt, `P1.json`, `P2.json`, `P3.json`.

```json
{
  "schema_version": 1,
  "kind": "inkling-logits-reference",
  "llama_commit": "<sha>",
  "model": { "...": "..." },
  "source": "llama.cpp/llama-server /completion",
  "id": "P1",
  "prompt": "The capital of France is",
  "settings": { "...": "same as greedy" },
  "steps": [
    {
      "index": 0,
      "chosen": { "id": 149884, "token": "Ġis", "logprob": -0.123 },
      "top": [
        { "id": 149884, "token": "Ġis", "logprob": -0.123 },
        { "id": 371, "token": "The", "logprob": -2.5 }
      ]
    }
  ]
}
```

* 16 steps per file, same order as the greedy continuation;
* `top` has exactly 10 entries (rank 0 first), `settings.n_probs = 10`;
* `chosen` is the greedy token for that step and must equal the greedy fixture;
* logprobs are natural log probabilities (llama.cpp convention).

INK-053 gates: argmax exact, top-10 overlap >= 8/10, `max abs(dlogprob) < 0.5`;
the metrics and diagnostics are in the analyst test matrix section 5.1/5.3.

## `fixtures.manifest.json`

```json
{
  "schema_version": 1,
  "kind": "inkling-reference-manifest",
  "llama_commit": "<sha>",
  "mode": "llama.cpp",
  "model": { "...": "..." },
  "files": [
    {
      "path": "tokenizer-prompts.json",
      "size_bytes": 12345,
      "sha256": "<64 lowercase hex>"
    }
  ],
  "counts": {
    "tokenizer_prompts": 20,
    "chat_cases": 6,
    "greedy_prompts": 3,
    "logits_prompts": 3
  },
  "skipped": []
}
```

* `mode` is `llama.cpp`, `metadata` or `manual`;
* `files` lists only existing fixture files, in stable order, and never
  includes the manifest itself;
* `skipped` contains human-readable reasons for skipped artifacts;
* `-Check` recomputes every listed hash and the model SHA256.

## `llama-version.txt` and `llama-binary.sha256`

`llama-version.txt` is the raw, trimmed output of `llama-server --version`.
`llama-binary.sha256` uses standard `sha256sum` format, one line per binary:

```
<64 lowercase hex>  llama-server.exe
<64 lowercase hex>  llama-cli.exe
```

The binary itself lives outside the repository (`.llama/`, a build worktree or
`-LlamaDir`). A binary hash change with the same fixture hashes is a warning;
a fixture hash change with the same commit/model is a review failure unless it
is a documented re-baseline.

## SKIP contract for INK-053

Before using any fixture, INK-053 must:

1. verify `llama_commit` equals `tests/reference/inkling/llama-commit.txt`;
2. verify the fixture `model.sha256` equals the model under test;
3. check `source`:
   * `llama.cpp*` -> parity gate allowed;
   * `gguf-metadata` / `gguf-chat-template` -> usable for tokenizer/chat
     diagnostics, but the gate prints `WARN` and the step cannot be reported
     as PASS;
4. if a required file or `render` is missing, print `SKIP: <reason>` with
   exit code `2` (or the suite's skip marker), never PASS.

The only path to a green parity gate is `pwsh tests\inkling_reference.ps1
-Generate` against the pinned commit and model, followed by a byte-identical
second run (`git diff --exit-code tests/reference/inkling`).
