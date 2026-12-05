# Aultrai Engine @VERSION@ - Windows x86_64 (single exe)

Released: @DATE@

`aultrai.exe` is a single self-contained binary built with the **static MSVC
runtime (`/MT`)**. It embeds the SPIR-V shaders and the web UI. There is no
installer, no DLL folder and no VC++ redistributable requirement.

## Requirements

- Windows 10/11 x64.
- A Vulkan 1.3+ loader/driver (`vulkan-1.dll` comes with the GPU driver; it is
  **not** bundled).
- A modern browser for the web UI.

## Quick start

```bat
:: inspect a model (weights are never uploaded)
aultrai.exe --info --model C:\models\your-model.gguf

:: serve the web UI on localhost only (default)
aultrai.exe --serve --model C:\models\your-model.gguf

:: open http://127.0.0.1:8080/ in a browser
```

Models are **not** included. Put GGUF files anywhere (for example in a
`models\` folder next to the exe) and pass the path with `--model`. See
`models\README.md` and `README-ENGINE.md`.

The server binds `127.0.0.1:8080` by default and has no authentication. Only use
`--host 0.0.0.0` on a trusted network. The engine sends no telemetry; the UI's
`/api/fetch` and `/api/search` tools make outbound requests only when you use
them.

## Verify the download

```powershell
Get-FileHash .\aultrai.exe -Algorithm SHA256
Get-Content .\aultrai.exe.sha256
```

The optional docs zip has its own `.sha256`; both hashes must match.

## Known limits

- Experimental engine: model coverage and performance are still moving.
  See `PERFORMANCE.md` and `DISCLAIMER.md`.
- No installer, updater or service integration yet.
- No model files are bundled, by design.
- Vulkan support is driver/vendor dependent; the Linux port currently targets
  Mesa RADV (AMD), while this Windows package is generic Vulkan.
