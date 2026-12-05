# Aultrai AMD RADV hardware report (LIN-009) — template

Copy this file to `$AULTRAI_REPORT_DIR/<date>-radv-<gpu>.md` and fill it from
the generated `device_matrix.sh` output. Do not edit results by hand.

- **Date (UTC):**
- **Tester:**
- **Host / machine:**
- **Distro:** Ubuntu / Xubuntu 24.04 or 26.04
- **Kernel:**
- **GPU:** (e.g. Radeon 780M / RDNA3)
- **Driver:** Mesa RADV version
- **Vulkan loader:**
- **ICD file:**
- **Model / quantization:** (path, size, GGUF)
- **Model cached before run:** yes/no

## Requested invariants

| Property | Value |
|---|---|
| `subgroupSize` | |
| `minImportedHostPointerAlignment` | |
| `HOST_CACHED` memory types | |
| `HOST_COHERENT` memory types | |
| `maxMemoryAllocationSize` | |
| cooperative matrix (`VK_KHR_cooperative_matrix`) | |
| `--test-prefill` rel | must be `0.0` (all rows, no MISMATCH) |
| `ctest -L gpu` | PASS/FAIL/skipped |
| `/health`, `/v1/models`, `/` | PASS/FAIL |

## Results

Paste the Markdown table from `device_matrix.sh` here.

## Notes / anomalies

- Host-import used or RAM fallback?
- Any Mesa/Vulkan validation warnings?
- Thermal/clock state (if performance was measured):
- Exact commands run:

## Verdict

- [ ] PASS on real AMD RADV hardware
- [ ] SKIP/INCOMPLETE (reason)
- [ ] FAIL (failure + log excerpt)

> WSL/llvmpipe, NVIDIA and Intel ANV are not valid evidence for this gate.
