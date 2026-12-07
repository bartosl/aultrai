# Inkling reference fixture schema (v1)

All files are UTF-8 (no BOM), LF newlines, JSON with two-space indent. Arrays
keep the order defined below. There are no timestamps; repeated generation must
be byte-identical.

`schema_version` is `1` in every generated document. Consumers must reject an
unknown `schema_version`.

Common blocks:

```json
"model": {
  "file": "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf",
  "path": "C:\\RSI\\llm\\Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf",
  "size_bytes": 11425259648,
  "sha256": "<64 lowercase hex>"
},
"source": "external-reference"
```

`source` values:

| Value | Meaning | Gate use |
|---|---|---|
| `external-reference` | Captured from the private reference toolchain's `/tokenize` | Authoritative |
| `external-reference/tokenize` | Same, per-file annotation | Authoritative |
| `external-reference/apply-template` | Captured from `/apply-template` | Authoritative |
| `external-reference/completion` | Captured from `/completion` | Authoritative |
| `gguf-metadata` | Independent reconstruction from GGUF tokenizer metadata | Preliminary only: `WARN`/`SKIP` for parity gates |
| `gguf-chat-template` | Rendered from the GGUF template with Jinja2 | Preliminary only |
| `unavailable` | Chat rendering skipped (no jinja2) | `SKIP` |

The reference toolchain is private and optional. Its directory is configured
with `AULTRAI_REF_DIR` (default `.agents/reference/inkling`). A public checkout
without it can validate every committed fixture and must skip, not fail,
generation modes.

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
  "model": { "...": "..." },
  "source": "external-reference",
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
      "tokens": ["The", "Gcapital", "Gof", "GFrance", "Gis"]
    }
  ]
}
```

Invariants:

* exactly 20 entries, `P1`..`P20`, in order;
* `count == ids.length == tokens.length` and `count > 0`;
* `ids` are vocab ids; `tokens` are the raw GGUF vocab strings (byte-level
  encoding, e.g. `G` for a leading space). Compare `ids`, not `tokens`.
* No BOS/EOS is added (`add_bos=false`, `add_special=false`).

INK-053 compares the engine's `--tokenize` ids against `ids` (20/20 gate).

## `chat-cases.json`

```json
{
  "schema_version": 1,
  "kind": "inkling-chat-reference",
  "model": { "...": "..." },
  "source": "external-reference/apply-template",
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
* C5 appends a final user message and C6 a `tool` result. The reference server
  treats a trailing assistant message as a continuation and strips the
  turn-ending markers; the follow-up makes the reference a complete assistant
  turn render.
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
  "model": { "...": "..." },
  "source": "external-reference/completion",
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
  "model": { "...": "..." },
  "source": "external-reference/completion",
  "id": "P1",
  "prompt": "The capital of France is",
  "settings": { "...": "same as greedy" },
  "steps": [
    {
      "index": 0,
      "chosen": { "id": 149884, "token": "Gis", "logprob": -0.123 },
      "top": [
        { "id": 149884, "token": "Gis", "logprob": -0.123 },
        { "id": 371, "token": "The", "logprob": -2.5 }
      ]
    }
  ]
}
```

* 16 steps per file, same order as the greedy continuation;
* `top` has exactly 10 entries (rank 0 first), `settings.n_probs = 10`;
* `chosen` is the greedy token for that step and must equal the greedy fixture;
* logprobs are natural log probabilities.

INK-053 gates: argmax exact, top-10 overlap >= 8/10, `max abs(dlogprob) < 0.5`;
the metrics and diagnostics are in the analyst test matrix section 5.1/5.3.

## `fixtures.manifest.json`

```json
{
  "schema_version": 1,
  "kind": "inkling-reference-manifest",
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

* `files` lists only existing fixture files, in stable order, and never
  includes the manifest itself;
* `skipped` contains human-readable reasons for skipped artifacts;
* `-Check` recomputes every listed hash and the model SHA256.

## SKIP contract for INK-053

Before using any fixture, INK-053 must:

1. verify the fixture `model.sha256` equals the model under test;
2. check `source`:
   * `external-reference*` -> parity gate allowed;
   * `gguf-metadata` / `gguf-chat-template` -> usable for tokenizer/chat
     diagnostics, but the gate prints `WARN` and the step cannot be reported
     as PASS;
3. if a required file or `render` is missing, print `SKIP: <reason>` with
   exit code `2` (or the suite's skip marker), never PASS.

The only path to a green parity gate is `pwsh tests\inkling_reference.ps1
-Generate` with the private reference server and model, followed by a
byte-identical second run (`git diff --exit-code tests/reference/inkling`).
