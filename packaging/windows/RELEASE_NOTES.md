# Aultrai Engine @VERSION@ — Windows x86_64 portable

Released: @DATE@

This is the portable Windows x86_64 build. Extract the whole
`aultrai-windows-x86_64` folder somewhere writable and run `aultrai.exe`; there
is no installer, no service and no configuration file.

## Requirements

- Windows 10/11 x64.
- A Vulkan 1.4-capable GPU/driver (`vulkan-1.dll` comes with the driver).
- Microsoft Visual C++ 2015-2022 x64 runtime. See `VC_RUNTIME.txt`: the package
  may already include the needed DLLs next to `aultrai.exe`.
- A modern browser for the web UI.

## Quick start

```bat
:: inspect a model (no weights uploaded anywhere)
aultrai.exe --info --model C:\models\your-model.gguf

:: serve the web UI on localhost only (default)
aultrai.exe --serve --model C:\models\your-model.gguf

:: open http://127.0.0.1:8080/ in a browser
```

Models are **not** included. Put GGUF files anywhere (for example in the
`models\` folder next to the exe) and pass the path with `--model`. See
`models\README.md` and `README-ENGINE.md`.

The server binds `127.0.0.1:8080` by default and has no authentication. Only use
`--host 0.0.0.0` on a trusted network. The engine sends no telemetry; the UI's
`/api/fetch` and `/api/search` tools make outbound requests only when you use
them.

## Verify the download

```powershell
Get-FileHash .\aultrai-windows-x86_64.zip -Algorithm SHA256
Get-Content .\aultrai-windows-x86_64.zip.sha256
```

The hashes must match.

## Known limits

- Experimental engine: model coverage and performance are still moving.
  See `PERFORMANCE.md` and `DISCLAIMER.md`.
- No installer, updater or service integration yet.
- No model files are bundled, by design.
