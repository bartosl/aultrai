# Aultrai @VERSION@ — Linux release notes (template)

Status: **preview**. Do not call this release-ready until the LIN-009
Xubuntu/RADV hardware matrix passes.

## Artifacts

- `aultrai-linux-x86_64.tar.gz` (+ `.sha256`) — portable tree, no models.
- `aultrai_@VERSION@-1_amd64.deb` (+ `.sha256`) — installs under `/opt/aultrai`.

Verify:

```sh
sha256sum -c aultrai-linux-x86_64.tar.gz.sha256
```

## Install

Portable:

```sh
tar xzf aultrai-linux-x86_64.tar.gz
./aultrai-linux-x86_64/aultrai --help
```

Debian/Ubuntu:

```sh
sudo apt install ./aultrai_@VERSION@-1_amd64.deb
aultrai --help
```

## Requirements

- Ubuntu/Xubuntu 24.04 or 26.04, x86-64.
- Vulkan 1.4 loader (`libvulkan1`) and Mesa RADV (AMD).
- `libcurl4` (or the 24.04+ `libcurl4t64` package).
- Models are not bundled; supply your own GGUF.

## Safety / privacy

- The server binds `127.0.0.1` by default. Do not use `--host 0.0.0.0` on an
  untrusted network.
- No telemetry is included or enabled.

## Known limitations

- WSL/llvmpipe is not representative; real RADV performance is validated in
  LIN-009.
- NVIDIA and Intel ANV are not supported in this release.
