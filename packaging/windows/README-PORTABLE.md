# Aultrai Engine - Windows portable (single exe)

`aultrai.exe` is one self-contained binary: the static MSVC runtime (`/MT`),
SPIR-V shaders and the web UI are inside it. There is **no installer, no DLL
folder, and no VC++ redistributable requirement**. A model GGUF is separate.

## 1. Run it

Put `aultrai.exe` anywhere writable and run it:

```bat
aultrai.exe --help
aultrai.exe --info --model C:\models\your-model.gguf
aultrai.exe --serve --model C:\models\your-model.gguf
```

With no arguments it starts the server and opens the UI (default
`http://127.0.0.1:8080/`). The optional docs zip contains `aultrai.exe` plus
`README.md`, `LICENSE`, `docs\`, `models\README.md` and release notes; the exe
does not need those files.

## 2. Requirements

- Windows 10/11 x64.
- A Vulkan 1.3+ loader and AMD/NVIDIA/Intel driver. **`vulkan-1.dll` is a
  system requirement installed by the GPU driver**; it is not bundled.
- A modern browser for the web UI.
- No Microsoft Visual C++ 2015-2022 redistributable is needed (static `/MT`).

## 3. Add a model (not included)

Models are not bundled and are never uploaded. Download a supported GGUF (see
`README-ENGINE.md` and `models\README.md`) and either put it in a `models\`
folder next to the exe or pass its full path:

```bat
aultrai.exe --list-models
aultrai.exe --info --model C:\models\your-model.gguf
```

`--info` prints architecture, layer count, head dims and quant type without
allocating the weights; use it first if a model fails to load.

## 4. Serve

```bat
aultrai.exe --serve --model C:\models\your-model.gguf
```

- Web UI: `http://127.0.0.1:8080/`
- OpenAI-compatible API: `http://127.0.0.1:8080/v1`
- Health: `http://127.0.0.1:8080/health`
- Metrics: `http://127.0.0.1:8080/metrics`

## 5. Localhost bind and safety

The server binds `127.0.0.1:8080` by default and has no authentication. Only
use `--host 0.0.0.0` on a network you trust; anyone who can reach the port can
use the API and the UI tools.

## 6. No telemetry

The engine sends no telemetry and does not phone home. The only outbound
requests are the explicit `/api/fetch` and `/api/search` tools from the web UI,
made when you invoke them, plus your browser loading the local URL.

## 7. Package contents

- `aultrai.exe` - engine + static CRT + embedded SPIR-V shaders + embedded web UI.
- `README.md` - this quick start.
- `models\README.md` - model placement notes; no weights ship here.
- `docs\` - architecture, kernel ABI, testing and support docs.
- `LICENSE`, `PERFORMANCE.md`, `THIRD_PARTY.md`, `DISCLAIMER.md`.
- `RELEASE_NOTES.md`, `VERSION.txt`, `STATIC_RUNTIME.txt`.

There is no `web\` folder: the UI is embedded in the exe.

## Troubleshooting

- **"Vulkan not found" / device init fails:** install/update the GPU driver;
  the engine needs Vulkan 1.3+.
- **Missing `msvcp140.dll` / `vcruntime140.dll`:** should not happen; this build
  is `/MT`. If it does, report the exact build (do not install a redist as a
  workaround).
- **Port already in use:** pass `--port 8081` (or another free port).
- **Model fails to load:** check `--info` and that the GGUF is supported.

## Verify the download

Both the single exe and the optional zip have SHA-256 checksums:

```powershell
Get-FileHash .\aultrai.exe -Algorithm SHA256
Get-Content .\aultrai.exe.sha256

Get-FileHash .\aultrai-windows-x86_64.zip -Algorithm SHA256
Get-Content .\aultrai-windows-x86_64.zip.sha256
```

The hashes must match.
