# Per-model coverage

Every model and quantization gets its **own self-contained case file** under
`tests/model_coverage/cases/<family>/<model>/<quant>.json`, for example:

```
tests/model_coverage/cases/
  qwen2.5/qwen2.5-0.5b/q8_0.json
  qwen2.5/qwen2.5-0.5b/q4_k_m.json
  qwen2.5/qwen2.5-0.5b/iq4_xs.json
  qwen2.5/qwen2.5-3b/q4_k_m.json
  qwen3/qwen3-4b/q4_k_m.json
  qwen3.5/qwen3.5-4b/q4_k_m.json
  qwen4/qwen4-35b-a3b/iq3_xxs.json
  hy_v3/hy-mt3-30b-a3b/iq2.json
  granite/granite-4.0-micro/q4_k_m.json
  ...
```

The runner (`tests/model_coverage/run_models.py`) reads each file
independently and runs the smoke protocol on the GGUF named in that file.

Quantizations are tracked **per model and per family**: Qwen2.5 cases live
under `qwen2.5/` and never mix with Qwen3 (`qwen3/`), Qwen3.5 (`qwen3.5/`) or
Qwen4 (`qwen4/`). A quantizer/format supported or broken for one model is
recorded as that model's case only; supporting all quantizations is a matter of
adding files inside the right family/model folder, not extending a shared list.

Why per model/family instead of one shared test matrix:

- **Isolation** - adding, changing or removing a model or quant touches only its
  own JSON file. A new architecture, quant or tokenizer cannot break the checks
  for existing models or families.
- **No family mixing** - `--family qwen2.5` runs only Qwen2.5 quant cases;
  Qwen3/3.5 results can never mask a Qwen2.5 regression.
- **Duplicates are fine** - two cases can point at the same GGUF with different
  args (e.g. `--ple`, `--no-think`, `--draft`), quantizations or expectations.
  The id is `<family>/<model>/<quant>`, not the model path.
- **Known issues stay visible** - `verdict: "known_issue"` reports `XFAIL`
  while the bug exists and flips to `XPASS` once a fix makes every check pass;
  it never hides a regression as a silent skip.
- **Refusals are covered** - a model that must be rejected cleanly uses
  `verdict: "refusal"` and an `expect_error` substring.
- **Missing files are safe** - a case whose GGUF is not on disk reports `SKIP`
  (or `FAIL` when `optional: false`).
- **Performance baselines** - the same run captures load time, GPU memory,
  prefill and decode t/s per model, so an optimization can be measured model
  by model without guessing which families it helped.

The runner only reads model files; it never modifies or deletes a GGUF or its
`.aultrai` repack cache.

## Usage

```bat
:: list all cases (id, family, quant, verdict, model path)
python tests\model_coverage\run_models.py --list

:: run all cases
python tests\model_coverage\run_models.py

:: only one family - Qwen2.5 quants never mix with Qwen3
python tests\model_coverage\run_models.py --family qwen2.5
python tests\model_coverage\run_models.py --family qwen2.5,qwen3.5

:: one model or one quant case (prefix, id, shorthand or glob)
python tests\model_coverage\run_models.py --only qwen2.5/qwen2.5-0.5b
python tests\model_coverage\run_models.py --only qwen2.5-0.5b-q8_0
python tests\model_coverage\run_models.py --only "qwen3.5/*/q4_k_m"

:: perf: repeat gen_raw 5x and print median/min decode t/s per model
python tests\model_coverage\run_models.py --only qwen3.5/qwen3.5-4b --repeat 5 --perf --json perf.json
```

Each run ends with a **By family** breakdown so e.g. `qwen2.5` and `qwen3`
have separate pass/fail/skip counts.

What a case executes (unless disabled in `checks`):

1. `--info` - `arch` matches `checks.info.arch` when given.
2. `--chat "Hello"` - tokenizer + chat template exit 0.
3. `--ctx 2048 --test-prefill "The capital of France is"` - batched prefill vs
   token-by-token logits, expects `OK=2`, `MISMATCH=0`.
4. `--ctx 2048 --gen-raw "The capital of France is" -n 24 --temp 0 --top-k 1`
   - greedy completion, optional `contains` / `regex` assertion.
5. Optional `--gen ... -n 16 --temp 0 --top-k 1` chat generation.

Each step's parsed metrics (`load_ms`, `gpu_mem_mb`, `prefill_tps`,
`decode_tps`, `decode_ms_per_tok`, ...) are stored on the step; the prefill and
gen_raw values are rolled up into the result's `perf` object in `--json`
output.

## Adding a model or a quant

Create `tests/model_coverage/cases/<family>/<model>/<quant>.json` - no other
file needs to change. To cover another quantization of an existing model, add
another `<quant>.json` in that model's folder:

```json
{
  "id": "qwen2.5/qwen2.5-0.5b/q4_k_m",
  "family": "qwen2.5",
  "model_name": "Qwen2.5-0.5B-Instruct",
  "arch": "qwen2",
  "quant": "Q4_K_M",
  "verdict": "pass",
  "model": "llm/tiny/qwen2.5-0.5b-q4km/qwen2.5-0.5b-instruct-q4_k_m.gguf",
  "checks": {
    "info": { "arch": "qwen2" },
    "chat": true,
    "prefill": { "prompt": "The capital of France is", "ok": 2, "mismatch": 0 },
    "gen_raw": { "prompt": "The capital of France is", "n": 24, "contains": "Paris" },
    "gen_chat": {
      "prompt": "What is the capital of France? Answer briefly.",
      "n": 24,
      "args": ["--no-think"],
      "contains": "Paris"
    }
  }
}
```

Case fields:

| Field | Meaning |
|---|---|
| `id` | case id `<family>/<model>/<quant>` (defaults to the relative path) |
| `family` | model family: `qwen2.5`, `qwen3`, `qwen3.5`, `qwen4`, `granite`, ... |
| `model_name` | model label for reports |
| `arch` | GGUF architecture (informational; `checks.info.arch` is asserted) |
| `quant` | quantization label (`Q8_0`, `Q4_K_M`, `IQ4_XS`, ...) |
| `verdict` | `pass`, `known_issue` or `refusal` |
| `model` | GGUF path, relative to the repo root or absolute |
| `optional` | `false` -> missing file is `FAIL`; default `true` -> `SKIP` |
| `model_args` | extra engine args for every invocation of this case (e.g. `["--ple", "..."]`) |
| `ctx` | context size (default 2048) |
| `checks.info.arch` | expected `arch` from `--info` |
| `checks.chat` | `true` to run `--chat "Hello"` |
| `checks.prefill` | `prompt`, required `ok` count, allowed `mismatch` count |
| `checks.gen_raw` | `prompt`, `n`, optional `contains` / `regex`, optional `args` |
| `checks.gen_chat` | same fields for chat generation |
| `expect_error` | substring required for `verdict: "refusal"` |
| `issue` | short note shown for `known_issue` cases |

The current small-model results and known issues behind the cases are in
[SMALL-MODELS.md](SMALL-MODELS.md).
