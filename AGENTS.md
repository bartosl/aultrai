# Agent and contributor rules

Mandatory for every agent and human change. If a task seems to require breaking
one of these rules, stop and ask first.

## 1. Small files, one responsibility

- New or substantially changed hand-written source files: **max 500 lines**.
- One module = one responsibility. Do not grow a monolith with a new feature:
  add a module/header and wire it from the existing code.
- Files already above 500 lines are grandfathered. Do not refactor them as a
  drive-by. Split only when the change itself requires it, in separate
  behavior-preserving commits.
- Generated data tables may exceed the limit only with `// DATA-TABLE` on line 1.
- The older internal 600-line note is superseded for new work by this 500-line
  rule.

## 2. Tests are part of the change

Every new kernel, module, endpoint, quant format, or user-visible behavior needs
at least one automated test in the same change. Pick the lowest tier that
actually proves it:

| Change | Minimum test |
|---|---|
| Vulkan kernel / quant path | a case in `tests/vk/` plus a CPU/numeric reference |
| CPU codec, parser, tokenizer | C++ test (`tests/quant`, `tests/gguf`, `tests/platform`, `tests/chat`, ...) |
| Server / API / tool call | scripted API/tool test with stream + UTF-8 checks |
| Model graph / architecture | `--selftest`, `--test-prefill`, `AU_GEN_IDS`, or a golden/reference fixture |
| Performance work | A/B with the same model, prompt, ctx and build; baseline re-measured |

State the exact command and result in the commit/PR. "It builds" is not test
coverage. Existing tests must stay green; never weaken, skip or delete a test to
make a change pass. Golden/reference updates need a measured reason.

## 3. Preserve behavior

- No unrelated refactors, renames, formatting churn or "while I'm here" edits.
- Experiments go behind `AULTRAI_*` env flags, default **off**, with an A/B
  benchmark and a documented way to restore the old path.
- No silent fallbacks: log the fallback and provide an opt-out.
- Decode and MTP correctness gates stay intact (byte-identical ids where the
  change is not supposed to alter numerics).

## 4. Measurement honesty

- No performance claim without model, GPU, command, context length, build and
  date.
- Never compare across different prompts, quants or builds. When the baseline
  changes, re-measure it.
- Private comparison data, `.agents/` material and internal roadmaps stay out of
  the repository.

## 5. Scope

- The current compute backend is **AMD Vulkan (RADV)**. Do not add NVIDIA/Intel
  paths or advertise backends that are not tested.
- Original code only. External runtimes may be used as benchmarks, but no code is
  copied or linked.

## 6. Definition of done

- `build.bat` succeeds.
- Relevant tests were run and pass; the command and result are recorded.
- New files respect the 500-line limit and single responsibility.
- Docs are updated when behavior, public numbers or test coverage change
  (`README.md`, `docs/ARCHITECTURE.md`, `TESTING.md`).

See also: `CONTRIBUTING.md` and `tests/README.md`.
