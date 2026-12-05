# Aultrai Linux smoke + AMD RADV device matrix (LIN-009)

These scripts are the **hardware gate** for the Xubuntu port. They are written
for a real **AMD GPU with Mesa RADV**. WSL, llvmpipe/lavapipe, NVIDIA and Intel
ANV are **not evidence** for this gate and exit `2` (SKIP), never `PASS`.

## One command on your Xubuntu AMD machine

```sh
cd /path/to/aultrai-engine
AULTRAI_TEST_MODEL=/path/to/model.gguf bash tests/linux/smoke.sh
AULTRAI_TEST_MODEL=/path/to/model.gguf bash tests/linux/device_matrix.sh
```

A 20 GB GGUF is the intended model for streaming/host-import checks; any
supported GGUF works for the basic smoke. Models are not bundled.

### Prerequisites (Xubuntu 24.04 / 26.04)

```sh
sudo apt update
sudo apt install build-essential cmake ninja-build pkg-config \
  libcurl4-openssl-dev libvulkan-dev vulkan-tools mesa-vulkan-drivers \
  glslc python3 curl
```

`smoke.sh` configures `linux-release` with the full runtime and tests, builds it,
then runs the checks. If the build is already done (or you have a package
binary), skip it:

```sh
bash tests/linux/smoke.sh --binary /opt/aultrai/aultrai --model /models/model.gguf
bash tests/linux/device_matrix.sh --binary /opt/aultrai/aultrai --model /models/model.gguf
```

## What `smoke.sh` checks

1. Refuses software Vulkan / non-RADV devices (exit `2`).
2. Records distro, kernel, GPU, `driverName`, Mesa, `libvulkan1`,
   `lspci` and `vulkaninfo --summary`.
3. `aultrai --help`, `--list-models`.
4. With a model: `--info`, `--tokenize "Hello, world"`.
5. `ctest -L gpu` (i.e. `aultrai_vk_tests`/`vk_main`) when the build has it.
6. Starts `aultrai --serve --host 127.0.0.1 --no-open` on a free port and
   checks `/health`, `/v1/models`, `/` (embedded web UI), then stops it.
7. Fails on a real RADV error/fatal log; **does not** pass if the model/server
   checks were skipped.

Exit codes:

| Code | Meaning |
|---|---|
| `0` | PASS (RADV, model + server + vk checks ran) |
| `1` | FAIL (real check failed) |
| `2` | SKIP/INCOMPLETE (llvmpipe, no RADV, no model, or vk unavailable) |

## What `device_matrix.sh` records

For every discovered RADV ICD (`/usr/share/vulkan/icd.d/*radeon*` or `*radv*`,
or `--icd FILE`):

- `vulkaninfo` GPU/driver/driverInfo/API version.
- `subgroupSize` values.
- `minImportedHostPointerAlignment` (`VK_EXT_external_memory_host`).
- `HOST_CACHED` / `HOST_COHERENT` memory-type counts.
- `maxMemoryAllocationSize`.
- `--test-prefill` (the gate is **rel = 0.0**, not "close").
- `ctest -L gpu` (`vk_main`) unless `--no-vk`.
- Model smoke (`--info` + `--test-prefill`).

Writes timestamped files to `$AULTRAI_REPORT_DIR` (default
`$HOME/aultrai-reports`):

```
<UTC>-radv-matrix-<host>.md
<UTC>-radv-matrix-<host>.json
<UTC>-smoke.log
```

`--icd FILE` pins a specific ICD JSON (also via `VK_ICD_FILENAMES`). A machine
with multiple AMD GPUs/drivers should run the matrix once per GPU/ICD and send
each report; the script never claims a GPU it did not execute on.

## Sending the report

Attach the generated `.md`, `.json`, `vulkaninfo --summary` (already embedded)
and the smoke log to the tester report for LIN-009. Include:
`vulkaninfo --summary`, `glxinfo -B` (if installed), kernel, Mesa version,
whether the model was already host-import cached, and the exact commands.

## Known limitations

- **AMD RADV only.** No NVIDIA, no Intel ANV, no Windows driver comparison here.
- **WSL/llvmpipe is not valid evidence.** It is useful only for script syntax
  and SKIP behaviour.
- Real RADV performance/matrix results are device/driver specific; do not
  compare across GPUs or driver versions.
- `--test-prefill` must be exactly `rel=0.0`; any non-zero value fails the row.
- If `host import` is unavailable, the engine falls back to a RAM copy (logged);
  that is a supported fallback but must be noted in the report.

## Script self-checks

```sh
bash -n tests/linux/smoke.sh
bash -n tests/linux/device_matrix.sh
```

There is also a filled-report skeleton in `tests/linux/REPORT_TEMPLATE.md`.
