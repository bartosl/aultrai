# Release / new-model checklist

Two automatic gates decide whether a build may go out:

| command | what it proves | time |
|---|---|---|
| `pwsh tools/test_api.ps1` | OpenAI API contract (stream + non-stream, UTF-8, stop, finish_reason) on the smallest model in `models\` | ~1 min |
| `cmd tools\test_tool_parse.bat` | tool-call parser: every tool-call syntax/variant the models emit produces real arguments (no silent `{}`) | ~10 s |
| `pwsh tools/gate.ps1` | kernels vs GGUF per row, decode == prefill, golden logits, perf | ~10 min |
| `pwsh tools/release.ps1` | **everything above + structure + differential vs llama.cpp + coherence** | ~25 min |

`tools/release.ps1` is the only thing that tags a release. It refuses to tag when a
single stage fails.

## Stages

1. **build** — `build.bat` must print `OK`.
2. **gate** — `tools/gate.ps1` (per-tensor verifier, `--test-prefill` = 0, golden
   logits, perf within ±10 %).
3. **structure** — for every model: `AULTRAI_CHECK_GRAPH=1`. Asserts that
   * every tensor that was loaded is actually used by the graph, and
   * it is projected with **at least** the row count the GGUF tensor has.
   This is what catches a wrong graph branch: e.g. a `q|gate` tensor (8192 rows)
   projected with 4096 rows is silently "plausible" but wrong.
4. **differential** — `tools/check_model.ps1`: llama-server produces top-10
   logprobs for 3 fixed prompts; aultrai produces the same with `--logits-bin`;
   the check requires the same argmax, >= 8/10 shared top-10 tokens and
   `max |dlogprob| < 0.5`. This is the model-agnostic correctness test — it fails
   for a wrong branch, wrong RoPE, wrong head, wrong repack, missing tensor, ...
   without anybody having to look at numbers by hand.
5. **coherence** — 24 greedy tokens must not contain U+FFFD and must not loop
   (same 8-char chunk 6 times).
6. **api** — `tools/test_api.ps1`. Starts a server on the smallest GGUF in
   `models\` (override with `-Model`) and asserts: `/health`, `/v1/models`,
   CORS preflight, chat non-stream shape + `usage`, `max_tokens` ⇒
   `finish_reason=length`, determinism at `temperature=0`, `stop` string,
   multipart `content`, 400 on bad JSON, SSE order (**no content after
   `finish_reason`**, exactly one finish chunk, `data: [DONE]`), stream ==
   non-stream at `temperature=0`, strict UTF-8 of the raw byte stream,
   `/v1/completions` (stream + non-stream), and **tool calling**:
   `tool_calls` shape + JSON arguments, streaming `tool_calls` delta with no
   `<tool_call>` leakage into content, assistant-`tool_calls`/`role:"tool"`
   history round-trip, `tool_choice=none`. Add `-BaseUrl
   http://127.0.0.1:8080/v1` to test a server that is already running (e.g. the
   80B model) and `-StrictTools` to require an actual call instead of
   tolerating a model that answers without one.

Tool calling depends on the model family's syntax, which is taken from its chat
template: Qwen3-Coder-Next/Qwen3.5 use `<tool_call><function=x><parameter=y>`,
Qwen3 dense uses `<tool_call>{"name":..,"arguments":{..}}`, LFM2.5 uses
`<|tool_call_start|>[name(arg=value, ...)]<|tool_call_end|>` (Python-style call
list, single-quoted strings, JSON for objects/arrays). `<tool_call>` is a
**USER_DEFINED** token, so the stream must be decoded with `decode_stream()`
(control tokens dropped, user-defined kept) — `decode(skip_special=true)`
silently deletes the wrapper. LFM2.5's markers are CONTROL tokens, so
`decode_stream()` deliberately keeps those two. Verify prompt rendering against
the real template with `python tools/render_prompt.py <model.gguf> <request.json>`
and compare the token count with the server's `usage.prompt_tokens`.

## LFM2.5 micro-tests (`--selftest`)

`aultrai --selftest --model <lfm2moe.gguf>` runs the generic embed/head checks
and then three model-specific checks, each against a CPU reference:

| line | what it proves |
|---|---|
| `shortconv M=12 K=3 \| rel ... OK` | the depthwise causal conv kernel matches the CPU reference (weights, gate, state layout) |
| `shortconv chunk continuity \| max\|d\| 0.000e+00 OK` | one M-row call is bit-identical to M single-row calls, i.e. the state carries across decode/prefill boundaries |
| `route softmax (qwen semantics) ... OK` | the router refactor did not change the existing softmax + renormalise behaviour |
| `route sigmoid + bias (lfm2moe) ... OK` | sigmoid gating, expert-selection bias, top-k and normalisation pick the same experts and weights as the CPU |
| `iq4xs moe e=.. row=.. \| gpu ... ref ... OK` | the native IQ4_XS MoE GEMV (144 B blocks, per-slot routing) matches a CPU dequant of the repacked expert rows |
| `gemv/gemm/tok2 L0 ... OK` | Q6_K / native GEMVs, the batched GEMM and the two-token path agree bit-for-bit |

On an IQ4_XS model the Q6_K-only lines are absent; on a Q6_K model the IQ4_XS
line prints `skipped`. Both quants are expected to pass every line that runs.

End-to-end tool check (server on a free port, not the one llama.cpp uses):

```powershell
aultrai --serve --port 8097 --ctx 4096 --model models\LFM2.5-...gguf
# POST /v1/chat/completions with one write_file tool, stream and non-stream:
#   non-stream -> finish_reason=tool_calls, arguments == {"path":..,"content":..}
#   stream     -> a tool_calls delta with no <|tool_call_start|> leakage
# then send assistant tool_calls + role:"tool" history -> finish_reason=stop
```

## Adding a new architecture / quant format

1. `docs/ADD_ARCH.md` (one table row in `kArchs[]`) or `docs/ADD_QUANT_FORMAT.md`.
2. Add the model to both `$models` lists (`tools/gate.ps1`, `tools/release.ps1`).
3. Run `pwsh tools/release.ps1 -Models <name>` until it is green; only then add it
   to the default list.

If the differential stage fails, localise it with the numeric references:* `bench/bs4/ref_layer0.py` — one SSM layer, single token (dump the tensors with
  `aultrai --dump-tensor "blk.0...."`, then compare stage by stage).
* `bench/bs4/ref_layer0_seq.py` — same with the recurrent state and conv history
  over several tokens.
* `bench/bs4/ref_attn3.py` — one full-attention layer from an `x_after_N.f32`
  residual (`AULTRAI_DUMP_X=<file>` with `--layers N+1`).
* `bench/bs4/ref_moe0.py` — router + shared expert of one layer.
* `bench/bs4/ref_q6k.py` — dequant reference for a native block format.

Dump the engine's stages with `--cmp-acts "<prompt>" --layers N` (the dump shows
the **last** layer that ran) and compare against those scripts.
