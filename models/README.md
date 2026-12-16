# Models

Model weights are not included in this repository or in release packages.
Bring your own GGUF v3 file and pass it with `--model`, or put it in this
`models/` folder and pick it from the UI / `--list-models`.

```bat
aultrai.exe --info --model C:\models\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
aultrai.exe --serve --port 8080 --model C:\models\Muse-Glimmer-30B-IQ2_XXS.gguf
```

Supported architectures, quantization formats and per-model sidecars (`--ple`
Engram shards, `--draft` DSpark/DFlash drafts, `--mmproj` vision projectors) are
documented in [docs/MODELS.md](../docs/MODELS.md). Launchers for DeepSeek,
Qwen4, MiniCPM5 and Muse Glimmer live in the repository root; when a required
GGUF is missing they print the matching Hugging Face repository page so you can
choose a quantization.

No model, cache, weight or telemetry file is ever bundled into a release
tarball or `.deb`/`.zip` package.
