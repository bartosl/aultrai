# Install and first run

## Download

| File | Purpose |
|---|---|
| [`aultrai.exe`](https://github.com/bartosl/aultrai/releases/download/v2.1.9/aultrai.exe) | the engine; shaders and the web UI are embedded |
| [`vulkan-1-fallback.dll`](https://github.com/bartosl/aultrai/releases/download/v2.1.9/vulkan-1-fallback.dll) | only for a machine with no Vulkan loader; rename to `vulkan-1.dll` |
| `SHA256SUMS.txt` | checksums |
| `VERSION.txt` | version, build number, build time |

The nightly build (03:00 UTC) is force-pushed to the
[`release` branch](https://github.com/bartosl/aultrai/tree/release) and attached
to [Releases](https://github.com/bartosl/aultrai/releases).

```bat
certutil -hashfile aultrai.exe SHA256
aultrai.exe --version
```

`--version` prints the version, build number and build time; compare it with
`VERSION.txt` to confirm the binary is the one you downloaded.

## Current release (2.1.9)

The current stable build is **2.1.9** - use the Windows executable above or
build Linux with `./build_linux.sh`. The earlier 2.0.0-alpha preview on branch
[`v2`](https://github.com/bartosl/aultrai/tree/v2) is superseded: Workspace, MCP,
the server-profile UI, Muse Glimmer 30B + DFlash, the gated-attention decode
fix, the 2.1.1 theme switcher in the top bar and embedded UI icons are in the
stable release.

## First run

```bat
aultrai.exe --serve --model C:\models\model.gguf --ctx 8192
```

Open <http://127.0.0.1:8080/>. The OpenAI-compatible API is at
`http://127.0.0.1:8080/v1`.

The first start **repacks the GGUF into the engine's own layout** (SoA blocks,
compact expert records) and caches it next to the model as
`<model>.gguf.aultrai`. That one-time step takes roughly a minute for a 15 GB
file; later starts map the cache.

## Requirements

- AMD GPU (integrated Radeon or discrete), Vulkan 1.4 driver.
- Windows 10/11 x64 or Linux with Mesa RADV (Ubuntu 24.04+ tested).
- RAM: the model must fit in RAM + VRAM combined. A model larger than VRAM can
  stream from disk with `--stream-weights`.
- No Python, no CUDA, no ROCm, no extra runtime.

## Build from source

Windows (MSVC 2022 + Vulkan SDK with `glslc` on `PATH`):

```bat
build.bat
```

Linux:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
```

The build embeds every shader and the web UI into the executable, so the result
stays a single file.

## Tests

```bat
aultrai.exe --selftest                       :: numeric kernels vs CPU reference
aultrai.exe --test-prefill --pp 512          :: prefill graph
powershell -File tests\run_all.ps1           :: full local tier
```

See [TESTING.md](../TESTING.md) for the tiers and what each one covers.
