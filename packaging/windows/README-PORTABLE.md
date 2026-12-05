# Aultrai Engine — Windows portable

This package is a portable Windows x86_64 build. Extract the folder, then run
`aultrai.exe` from it. There is no installer, no service and no config file.

## 1. Extract

Extract the zip anywhere writable (for example `C:\aultrai`). Keep the folder
intact: `aultrai.exe` looks for `web\` and `models\` next to itself.

## 2. Check the requirements

- Windows 10/11 x64.
- A Vulkan 1.4-capable GPU and driver. `vulkan-1.dll` is installed by the GPU
  driver, not by this package.
- Microsoft Visual C++ 2015-2022 x64 runtime. If `VC_RUNTIME.txt` lists bundled
  DLLs they are already next to the exe; otherwise install the official x64
  redistributable.
- A modern browser for the web UI.

## 3. Add a model (not included)

Models are not bundled. Download a supported GGUF (see `README-ENGINE.md` and
`models\README.md`) and either:

- copy it into the `models\` folder next to `aultrai.exe`, or
- pass its full path with `--model`.

```bat
aultrai.exe --list-models
aultrai.exe --info --model C:\models\your-model.gguf
```

`--info` prints architecture, layer count, head dims and quant type without
allocating the weights; use it first if a model fails to load.

## 4. Run

```bat
:: web UI + HTTP API, localhost only (default 127.0.0.1:8080)
aultrai.exe --serve --model C:\models\your-model.gguf

:: without arguments it also starts the server and opens the UI
aultrai.exe
```

Then open <http://127.0.0.1:8080/>.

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

## 7. Files in this package

- `aultrai.exe` — engine, embedded shaders, embedded fallback web UI.
- `web\` — editable web UI served next to the exe.
- `models\README.md` — model placement notes; no weights ship here.
- `docs\` — architecture, kernel ABI, testing and support docs.
- `README-ENGINE.md` — full project README (build, CLI, API).
- `banner.svg` — header graphic referenced by `README-ENGINE.md`.
- `LICENSE`, `PERFORMANCE.md`, `THIRD_PARTY.md`, `DISCLAIMER.md`.
- `RELEASE_NOTES.md`, `VERSION.txt`, `VC_RUNTIME.txt`.

## Troubleshooting

- **"Vulkan not found" / device init fails:** update the GPU driver; the engine
  needs Vulkan 1.4.
- **Missing `msvcp140.dll` / `vcruntime140.dll`:** install the Microsoft Visual
  C++ 2015-2022 x64 redistributable (or use a package that bundles it).
- **UI not found:** keep `web\` next to `aultrai.exe`; the embedded fallback is
  used only if the folder is missing.
- **Port already in use:** pass `--port 8081` (or another free port).

## Verify the download

```powershell
Get-FileHash .\aultrai-windows-x86_64.zip -Algorithm SHA256
Get-Content .\aultrai-windows-x86_64.zip.sha256
```

The hashes must match.
