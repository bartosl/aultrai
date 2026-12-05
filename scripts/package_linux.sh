#!/usr/bin/env bash
# PKG-001: build the Ubuntu/Xubuntu portable tarball and .deb.
#
# Usage:
#   scripts/package_linux.sh                 # build linux-release, then package
#   scripts/package_linux.sh --binary PATH   # package an existing executable
#   scripts/package_linux.sh --skip-build --binary build/linux-release/aultrai
#
# Outputs (dist/):
#   aultrai-linux-x86_64.tar.gz (+ .sha256)
#   aultrai_<version>-1_amd64.deb (+ .sha256)
#
# Version comes from the single source: `project(aultrai VERSION x.y.z)` in
# CMakeLists.txt. Models are never packaged. No telemetry is added.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

DIST="$ROOT/dist"
BINARY=""
SKIP_BUILD=0
MAKE_TAR=1
MAKE_DEB=1
PRESET="linux-release"

die() { printf 'package_linux: error: %s\n' "$*" >&2; exit 1; }
log() { printf '[package] %s\n' "$*"; }

usage() {
    sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --binary) BINARY="${2:-}"; [[ -n "$BINARY" ]] || die "--binary needs a path"; shift 2 ;;
        --skip-build) SKIP_BUILD=1; shift ;;
        --out) DIST="${2:-}"; [[ -n "$DIST" ]] || die "--out needs a directory"; shift 2 ;;
        --no-tar) MAKE_TAR=0; shift ;;
        --no-deb) MAKE_DEB=0; shift ;;
        --preset) PRESET="${2:-}"; [[ -n "$PRESET" ]] || die "--preset needs a name"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown argument: $1 (try --help)" ;;
    esac
done

for tool in cmake tar gzip sha256sum; do
    command -v "$tool" >/dev/null 2>&1 || die "missing tool: $tool"
done
if [[ $MAKE_DEB -eq 1 ]]; then
    command -v dpkg-deb >/dev/null 2>&1 || die "missing tool: dpkg-deb (apt install dpkg-dev)"
fi

VERSION="$(awk '/^project\(aultrai VERSION /{print $3; exit}' CMakeLists.txt)"
[[ "$VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+([-.][0-9A-Za-z.-]+)?$ ]] ||
    die "cannot parse project version from CMakeLists.txt (got '$VERSION')"
DEB_VERSION="${VERSION}-1"
ARCH="amd64"
TARGET="x86_64"

log "version $VERSION (deb $DEB_VERSION), target $TARGET"

if [[ -z "$BINARY" ]]; then
    [[ $SKIP_BUILD -eq 0 ]] || die "--skip-build requires --binary"
    log "configuring $PRESET with the full runtime"
    cmake --preset "$PRESET" \
        -DAULTRAI_BUILD_RUNTIME=ON \
        -DAULTRAI_BUILD_TESTS=OFF \
        -DAULTRAI_ENABLE_VULKAN=ON
    log "building aultrai"
    cmake --build --preset "$PRESET" --target aultrai
    BINARY="$ROOT/build/$PRESET/aultrai"
    [[ -x "$BINARY" ]] || die "build finished but $BINARY is missing"
fi
[[ -f "$BINARY" ]] || die "binary not found: $BINARY"
BINARY="$(cd "$(dirname "$BINARY")" && pwd)/$(basename "$BINARY")"

# A quick smoke check catches a broken/mis-linked binary before packaging.
if ! "$BINARY" --help >/dev/null 2>&1; then
    die "$BINARY --help failed; refusing to package"
fi

rm -rf "$DIST"
mkdir -p "$DIST"
WORK="$(mktemp -d "${TMPDIR:-/tmp}/aultrai-pkg.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT
STAGE="$WORK/aultrai-linux-$TARGET"
mkdir -p "$STAGE/docs" "$STAGE/models"

install -m 0755 "$BINARY" "$STAGE/aultrai"
install -m 0644 README.md LICENSE PERFORMANCE.md THIRD_PARTY.md DISCLAIMER.md "$STAGE/"
install -m 0644 banner.svg "$STAGE/"
cp -a docs/. "$STAGE/docs/"
install -m 0644 models/README.md "$STAGE/models/README.md"
install -m 0644 packaging/README.md "$STAGE/PACKAGING.md"

# NTFS/WSL exposes 0777; normalize before tar/deb so docs are not world-writable.
chmod -R u+rwX,go+rX,go-w "$STAGE"
find "$STAGE/docs" -type f -exec chmod 0644 {} +
find "$STAGE/docs" -type d -exec chmod 0755 {} +
chmod 0755 "$STAGE/aultrai" "$STAGE"

# Release notes template with the version substituted.
sed "s/@VERSION@/$VERSION/g" packaging/RELEASE_NOTES.md > "$STAGE/RELEASE_NOTES.md"

# Never ship model weights or caches.
if find "$STAGE" \( -name '*.gguf' -o -name '*.jns' -o -name '*.aultrai' \) -print -quit | grep -q .; then
    die "model/cache file leaked into the staging tree"
fi

SOURCE_DATE="${SOURCE_DATE_EPOCH:-$(date +%s)}"

if [[ $MAKE_TAR -eq 1 ]]; then
    TARBALL="$DIST/aultrai-linux-$TARGET.tar.gz"
    log "creating $(basename "$TARBALL")"
    tar --sort=name --mtime="@$SOURCE_DATE" --owner=0 --group=0 --numeric-owner \
        -C "$WORK" -cf - "aultrai-linux-$TARGET" | gzip -9n > "$WORK/pkg.tar.gz"
    cp "$WORK/pkg.tar.gz" "$TARBALL"
    ( cd "$DIST" && sha256sum "$(basename "$TARBALL")" > "$(basename "$TARBALL").sha256" )
fi

if [[ $MAKE_DEB -eq 1 ]]; then
    DEB_ROOT="$WORK/deb/aultrai_${DEB_VERSION}_${ARCH}"
    mkdir -p "$DEB_ROOT/DEBIAN" \
             "$DEB_ROOT/opt/aultrai/docs" \
             "$DEB_ROOT/usr/bin" \
             "$DEB_ROOT/usr/share/applications" \
             "$DEB_ROOT/usr/share/icons/hicolor/scalable/apps" \
             "$DEB_ROOT/usr/share/doc/aultrai"

    install -m 0755 "$BINARY" "$DEB_ROOT/opt/aultrai/aultrai"
    install -m 0644 README.md LICENSE PERFORMANCE.md THIRD_PARTY.md DISCLAIMER.md "$DEB_ROOT/opt/aultrai/"
    cp -a docs/. "$DEB_ROOT/opt/aultrai/docs/"
    chmod -R u+rwX,go+rX,go-w "$DEB_ROOT/opt/aultrai"
    find "$DEB_ROOT/opt/aultrai/docs" -type f -exec chmod 0644 {} +
    find "$DEB_ROOT/opt/aultrai/docs" -type d -exec chmod 0755 {} +
    chmod 0755 "$DEB_ROOT/opt/aultrai/aultrai"
    install -m 0644 packaging/deb/README.Debian "$DEB_ROOT/usr/share/doc/aultrai/README.Debian"
    install -m 0644 LICENSE "$DEB_ROOT/usr/share/doc/aultrai/copyright"
    install -m 0644 packaging/deb/aultrai.desktop "$DEB_ROOT/usr/share/applications/aultrai.desktop"
    install -m 0644 packaging/deb/aultrai.svg "$DEB_ROOT/usr/share/icons/hicolor/scalable/apps/aultrai.svg"

    cat > "$DEB_ROOT/usr/bin/aultrai" <<'WRAPPER'
#!/bin/sh
# PKG-001 wrapper: keep the runtime and its docs under /opt/aultrai.
set -eu
exec /opt/aultrai/aultrai "$@"
WRAPPER
    chmod 0755 "$DEB_ROOT/usr/bin/aultrai"

    DATE_RFC="$(date -R -d "@$SOURCE_DATE" 2>/dev/null || date -R)"
    sed -e "s/@VERSION@/$DEB_VERSION/g" -e "s/@DATE@/$DATE_RFC/g" \
        packaging/deb/changelog.in | gzip -9n > "$DEB_ROOT/usr/share/doc/aultrai/changelog.Debian.gz"

    INSTALLED_KB="$(du -sk "$DEB_ROOT" | awk '{print $1}')"
    sed -e "s/@VERSION@/$DEB_VERSION/g" -e "s/@ARCH@/$ARCH/g" \
        -e "s/@INSTALLED_KB@/$INSTALLED_KB/g" packaging/deb/control.in \
        > "$DEB_ROOT/DEBIAN/control"
    chmod 0644 "$DEB_ROOT/DEBIAN/control"
    install -m 0755 packaging/deb/postinst "$DEB_ROOT/DEBIAN/postinst"
    install -m 0755 packaging/deb/postrm "$DEB_ROOT/DEBIAN/postrm"

    DEB="$DIST/aultrai_${DEB_VERSION}_${ARCH}.deb"
    log "creating $(basename "$DEB")"
    dpkg-deb --root-owner-group -Zxz --build "$DEB_ROOT" "$DEB" >/dev/null
    ( cd "$DIST" && sha256sum "$(basename "$DEB")" > "$(basename "$DEB").sha256" )
fi

log "done"
for f in "$DIST"/*.tar.gz "$DIST"/*.deb "$DIST"/*.sha256; do
    [[ -e "$f" ]] && printf '  %s\n' "$f"
done
cat <<'NOTE'

NOTE: the engine binds 127.0.0.1 by default. Do NOT pass --host 0.0.0.0 on an
untrusted network; put a reverse proxy/firewall in front if remote access is
required. No telemetry is enabled or added by this package.
NOTE
