# VK microtest harness contract

`tests/vk` runs compute kernels through the real `VkCtx` plumbing with small
synthetic buffers. Output is JSONL consumed by `tests/run_vk.ps1`.

## Adding a kernel case (no central list)

1. Create `tests/vk/vk_cases_<area>_<kernel>.cpp` (the prefix matters:
   `vk_cases_*.cpp`).
2. Include `"vk_harness.h"`, write a `bool fn(H& h)` case, and register it:

```cpp
#include "vk_harness.h"

namespace aul {
namespace {

bool c_inkling_situ(H& h) {
    // fill h.act / h.wq / ... with synthetic data, dispatch through h.pipe(),
    // compare against a CPU reference (h.cmp / h.cmp_f / h.cmp_exact),
    // then print exactly one row:
    h.report("inkling_situ", ok, ns, bytes_moved);
    return ok;
}

}  // namespace

VK_REGISTER_CASE("inkling_situ", c_inkling_situ);

}  // namespace aul
```

3. Build: `cmd /c tests\vk\build_vk.bat`. The batch file globs every
   `tests/vk/vk_cases_*.cpp`; no edit to `build_vk.bat` or `vk_main.cpp` is
   needed.
4. Run: `build\vk\vk_main.exe inkling_situ` (substring filter).

`VK_REGISTER_CASE` creates a static registrar; the registry is a function-local
static, so registration order across translation units is not defined and must
not matter. `vk_main.cpp` runs the four legacy families (`cases_elem`,
`cases_gemm`, `cases_attn`, `cases_ssm`) first, then every registered case.

## Rules

* **Exactly one `report()` per case.** `ok=0` increments the suite failure
  count and makes `vk_main.exe` exit 1.
* **No global mutable state between cases.** `H::run_all` wipes the mirror
  buffers and resets the deterministic RNG before each case.
* **Deterministic reference.** Use `h.rndf()` / `h.rndpos()` (seeded per case)
  for synthetic inputs; CPU references must use the kernel's association order.
* **No production edits.** Kernel items add only their `vk_cases_*.cpp` (and a
  shader, if the item owns one). Do not edit `vk_main.cpp` or `build_vk.bat`.
* **Clean setup.** `build_vk.bat` requires `build\shaders_spv.h` from
  `build.bat`; it does not build the engine or the GPU shaders.

## Push constants (48 B rule)

`PC` is 12 x `uint32_t` = **48 bytes** and the production pipeline layout
reserves 48 B. `H::dispatch` and `H::bench` always push `sizeof(PC)` (48 B);
never add a local 32-B copy in a case. Shaders may declare only a prefix of the
block (e.g. the first 8 fields); the tail is ignored by those kernels.

Attention kernels use `PC.u[8]` as the learned-sink offset:
`0xFFFFFFFF` disables the virtual sink key. Legacy attention cases set this
explicitly; forgetting it makes the shader add a zero-value key and corrupts
the softmax.

## Filters, iterations, failure semantics

* `build\vk\vk_main.exe <substr>` runs cases whose name contains `<substr>`.
* `AULTRAI_VK_ITERS=<n>` overrides the timed-dispatch iteration count
  (default 20); correctness checks are unchanged.
* `pwsh tests\run_vk.ps1` diffs against `tests\vk\baseline.json`: a correctness
  `ok=0`, a nonzero `vk_main.exe` exit, a missing baseline kernel, or >12 %
  slowdown fails the run.
* New cases need no baseline entry to gate correctness: the process exit code
  covers every registered case, including ones absent from `baseline.json`.
  Add their timing row with `pwsh tests\run_vk.ps1 -Update` only after review.

## Smoke case

`vk_cases_smoke.cpp` registers `smoke_registration`, which verifies that its own
entry is present in `registered_cases()`. It proves the glob + self-registration
path end to end; keep it as a cheap regression guard for the harness.
