# Packaging Aultrai

This directory holds the packaging inputs for the supported targets:

- **Linux / Ubuntu / Xubuntu 24.04 and 26.04 x86-64** — portable `.tar.gz` + `.deb`
  (AMD RADV + Vulkan 1.4).
- **Windows 10/11 x64** — portable `.zip` (installer deferred).

The version is read from `project(aultrai VERSION x.y.z)` in `CMakeLists.txt`;
do not hardcode it in packaging files.

---

## Linux / Ubuntu / Xubuntu

PKG-001 produces two artifacts for **Ubuntu/Xubuntu 24.04 and 26.04 x86-64**:

| Artifact | Contents |
|---|---|
| `dist/aultrai-linux-x86_64.tar.gz` | `aultrai`, docs, README, LICENSE, release notes; no models |
| `dist/aultrai_<version>-1_amd64.deb` | `/opt/aultrai`, `/usr/bin/aultrai` wrapper, desktop entry, docs |

Both get a `.sha256` next to them.

### Build

Requirements: CMake >= 3.25, Ninja, GCC 13+, Vulkan headers (`libvulkan-dev`),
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

### Install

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

Runtime dependencies: `libvulkan1`, `libcurl4` (or `libcurl4t64`).
`mesa-vulkan-drivers` is recommended. Models are **not** packaged.

### Uninstall

```sh
sudo apt remove aultrai      # remove package
sudo apt purge aultrai       # package + any conffiles (none today)
```

User data in `$XDG_CONFIG_HOME/aultrai` and `$XDG_CACHE_HOME/aultrai` is left
alone; delete it manually if desired.

### Verify a package

```sh
dpkg-deb -I dist/aultrai_<version>-1_amd64.deb
dpkg-deb -c dist/aultrai_<version>-1_amd64.deb
sha256sum -c dist/aultrai-linux-x86_64.tar.gz.sha256
```

### Known limitations (Linux)

- x86-64 only. Mesa RADV (AMD) is the supported Vulkan driver.
- NVIDIA and Intel ANV are out of scope for this release (AMD-only decision).
- WSL uses llvmpipe; it is useful for packaging/smoke tests, not for
  performance or real host-import validation.
- This is a **preview**: do not call it release-ready before the LIN-009
  Xubuntu/RADV hardware matrix passes.
- The `.deb` depends on the distro libcurl package name (`libcurl4` or the
  t64-renamed `libcurl4t64`); both are accepted.

### CI hook (optional)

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

---

## Windows portable package

This directory holds the Windows x86_64 portable packaging inputs. There is no
installer yet: the deliverable is a self-contained `.zip`.

### Layout of the zip

```
aultrai-windows-x86_64/
  aultrai.exe              engine + embedded shaders + fallback web UI
  README.md                portable quick start (this package)
  README-ENGINE.md         full project README (build, CLI, API, models)
  banner.svg               header used by README-ENGINE.md
  RELEASE_NOTES.md         version, contents, checksum, known limits
  VERSION.txt              version from CMakeLists.txt (single source)
  LICENSE
  PERFORMANCE.md
  THIRD_PARTY.md
  DISCLAIMER.md
  docs/                    architecture / ABI / testing docs
  models/README.md         placeholder only - no model files ship
  web/                     editable web UI served next to the exe
  msvcp140.dll etc.        VC++ runtime, when bundled by the script
  VC_RUNTIME.txt           which runtime DLLs were bundled (or a warning)
```

No `.gguf`, `.aultrai` or other model/weight files are copied; the script fails
the build if one appears in the staging tree.

### Build the package

From the repository root:

```powershell
# legacy build.bat (default), then stage + zip + sha256
powershell -ExecutionPolicy Bypass -File scripts/package_windows.ps1

# or the CMake preset path
powershell -ExecutionPolicy Bypass -File scripts/package_windows.ps1 -BuildMethod cmake

# reuse an existing aultrai.exe (no rebuild)
powershell -ExecutionPolicy Bypass -File scripts/package_windows.ps1 -SkipBuild
```

Outputs:

- `dist/aultrai-windows-x86_64.zip`
- `dist/aultrai-windows-x86_64.zip.sha256` (`<hex>  <zip name>`)

Useful switches: `-SkipBuild`, `-NoVCRuntime`, `-BuildMethod cmake`,
`-Configuration Release`, `-OutputDir dist`, `-Smoke` (runs `--help` and
`--list-models` from the staged copy).

### Runtime requirements

- Windows 10/11 x64.
- A Vulkan 1.4-capable GPU and driver (`vulkan-1.dll` is installed by the
  driver, not bundled). The engine has no CPU-only inference fallback today.
- The Microsoft Visual C++ 2015-2022 x64 runtime. The script bundles the
  redistributable DLLs when it can locate them in the Visual Studio install;
  `VC_RUNTIME.txt` records what was included. On systems without the DLLs,
  install the official x64 redistributable.
- A modern browser for the web UI.

### Safety defaults

The server binds `127.0.0.1:8080` by default and has no authentication. Only
use `--host 0.0.0.0` on a trusted network. The engine sends no telemetry; the
only outbound requests are the explicit `/api/fetch` and `/api/search` tools
invoked from the UI, plus browsing to the local URL.

### Verifying a download

```powershell
Get-FileHash .\aultrai-windows-x86_64.zip -Algorithm SHA256
Get-Content .\aultrai-windows-x86_64.zip.sha256
```

The hash must match the first field of the `.sha256` file.
