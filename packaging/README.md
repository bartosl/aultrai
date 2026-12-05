# Packaging Aultrai for Linux

PKG-001 produces two artifacts for **Ubuntu/Xubuntu 24.04 and 26.04 x86-64**:

| Artifact | Contents |
|---|---|
| `dist/aultrai-linux-x86_64.tar.gz` | `aultrai`, docs, README, LICENSE, release notes; no models |
| `dist/aultrai_<version>-1_amd64.deb` | `/opt/aultrai`, `/usr/bin/aultrai` wrapper, desktop entry, docs |

Both get a `.sha256` next to them. The version is read from
`project(aultrai VERSION x.y.z)` in `CMakeLists.txt`; do not hardcode it in
packaging files.

## Build

Requirements: CMake ≥ 3.25, Ninja, GCC 13+, Vulkan headers (`libvulkan-dev`),
libcurl headers (`libcurl4-openssl-dev`), Python 3, `dpkg-deb`.

```sh
# full release build + both artifacts
scripts/package_linux.sh

# package an existing binary (no rebuild)
scripts/package_linux.sh --binary build/linux-release/aultrai

# tarball only / deb only
scripts/package_linux.sh --no-deb
scripts/package_linux.sh --no-tar
```

The script configures `linux-release` with `-DAULTRAI_BUILD_RUNTIME=ON
-DAULTRAI_BUILD_TESTS=OFF`, builds `aultrai`, runs `aultrai --help` as a smoke
check, then stages `dist/`.

Outputs:

```
dist/aultrai-linux-x86_64.tar.gz
dist/aultrai-linux-x86_64.tar.gz.sha256
dist/aultrai_<version>-1_amd64.deb
dist/aultrai_<version>-1_amd64.deb.sha256
```

## Install

Portable:

```sh
tar xzf aultrai-linux-x86_64.tar.gz
./aultrai-linux-x86_64/aultrai --help
```

Debian/Ubuntu:

```sh
sudo apt install ./aultrai_<version>-1_amd64.deb
aultrai --help
aultrai --model /path/to/model.gguf --serve
```

The `.deb` installs:

```
/opt/aultrai/aultrai
/opt/aultrai/docs/...
/usr/bin/aultrai                    # exec wrapper
/usr/share/applications/aultrai.desktop
/usr/share/icons/hicolor/scalable/apps/aultrai.svg
/usr/share/doc/aultrai/{copyright,README.Debian,changelog.Debian.gz}
```

Runtime dependencies: `libvulkan1`, `libcurl4` (or `libcurl4t64`). `mesa-vulkan-drivers`
is recommended. Models are **not** packaged.

## Uninstall

```sh
sudo apt remove aultrai      # remove package
sudo apt purge aultrai       # package + any conffiles (none today)
```

User data in `$XDG_CONFIG_HOME/aultrai` and `$XDG_CACHE_HOME/aultrai` is left
alone; delete it manually if desired.

## Verify a package

```sh
dpkg-deb -I dist/aultrai_<version>-1_amd64.deb
dpkg-deb -c dist/aultrai_<version>-1_amd64.deb
sha256sum -c dist/aultrai-linux-x86_64.tar.gz.sha256
```

## Security and privacy

- The server binds **127.0.0.1** by default (`--host` default). Do not expose
  `--host 0.0.0.0` on an untrusted network; put a firewall/reverse proxy in
  front if you need remote access.
- The package adds **no telemetry**. The engine only performs network I/O for
  features you explicitly invoke (for example tools that fetch HTTP URLs).
- Models and caches are not included and are never uploaded.

## Known limitations

- x86-64 only. Mesa RADV (AMD) is the supported Vulkan driver.
- NVIDIA and Intel ANV are out of scope for this release (AMD-only decision).
- WSL uses llvmpipe; it is useful for packaging/smoke tests, not for
  performance or real host-import validation.
- This is a **preview**: do not call it release-ready before the LIN-009
  Xubuntu/RADV hardware matrix passes.
- The `.deb` depends on the distro libcurl package name (`libcurl4` or the
  t64-renamed `libcurl4t64`); both are accepted.

## CI hook (optional)

A release job can reuse the same script after the Linux build:

```yaml
- run: scripts/package_linux.sh --binary build/linux-release/aultrai
- uses: actions/upload-artifact@v4
  with:
    name: aultrai-linux-x86_64
    path: |
      dist/aultrai-linux-x86_64.tar.gz*
      dist/aultrai_*.deb*
```

The official Linux workflow is owned by LIN-008; this snippet is intentionally
not wired yet.
