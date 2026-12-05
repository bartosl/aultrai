#!/usr/bin/env bash
# LIN-008: install the pinned LunarG Vulkan SDK (Linux tarball) for CI.
#
# Environment:
#   VULKAN_SDK_VERSION  SDK version (default 1.4.363.1)
#   VULKAN_SDK          install root (default $RUNNER_TEMP/VULKAN_SDK)
#   GITHUB_ENV/GITHUB_PATH  exported to later workflow steps when present
#
# Reuses an existing install (actions/cache restores $RUNNER_TEMP/VULKAN_SDK)
# and asserts headers + glslc + vulkaninfo before returning.
set -euo pipefail

VERSION="${VULKAN_SDK_VERSION:-1.4.363.1}"
SDK_ROOT="${VULKAN_SDK:-${RUNNER_TEMP:-/tmp}/VULKAN_SDK}"
URL="https://sdk.lunarg.com/sdk/download/${VERSION}/linux/vulkan_sdk.tar.xz?Human=true"

log() { printf '[vulkan-sdk] %s\n' "$*"; }
die() { printf '[vulkan-sdk] error: %s\n' "$*" >&2; exit 1; }

export_sdk_env() {
    local new_ld="$SDK_ROOT/lib"
    if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then new_ld="$new_ld:$LD_LIBRARY_PATH"; fi
    export VULKAN_SDK="$SDK_ROOT"
    export PATH="$SDK_ROOT/bin:$PATH"
    export LD_LIBRARY_PATH="$new_ld"
    if [[ -n "${GITHUB_ENV:-}" ]]; then
        {
            echo "VULKAN_SDK=$SDK_ROOT"
            echo "LD_LIBRARY_PATH=$new_ld"
        } >> "$GITHUB_ENV"
    fi
    if [[ -n "${GITHUB_PATH:-}" ]]; then
        echo "$SDK_ROOT/bin" >> "$GITHUB_PATH"
    fi
}

have_sdk() {
    [[ -x "$SDK_ROOT/bin/glslc" && -f "$SDK_ROOT/include/vulkan/vulkan.h" ]]
}

if have_sdk; then
    log "reusing cached SDK at $SDK_ROOT"
else
    command -v curl >/dev/null 2>&1 || die "curl is required"
    command -v tar  >/dev/null 2>&1 || die "tar is required"

    tmp="$(mktemp -d "${RUNNER_TEMP:-/tmp}/vulkan-sdk.XXXXXX")"
    trap 'rm -rf "$tmp"' EXIT

    log "downloading Vulkan SDK $VERSION"
    curl -fL --retry 5 --retry-delay 2 --connect-timeout 20 \
        -o "$tmp/vulkan_sdk.tar.xz" "$URL"

    log "extracting"
    mkdir -p "$tmp/unpack"
    tar -xf "$tmp/vulkan_sdk.tar.xz" -C "$tmp/unpack"

    # The tarball layout has changed between SDK releases; locate bin/glslc.
    glslc_path="$(find "$tmp/unpack" -type f -path '*/bin/glslc' -print -quit)"
    [[ -n "$glslc_path" ]] || die "bin/glslc not found in the SDK tarball"
    src_root="$(cd "$(dirname "$glslc_path")/.." && pwd)"
    [[ -f "$src_root/include/vulkan/vulkan.h" ]] ||
        die "include/vulkan/vulkan.h not found in the SDK tarball"

    mkdir -p "$SDK_ROOT"
    cp -a "$src_root/." "$SDK_ROOT/"
    rm -rf "$tmp"
    trap - EXIT
fi

export_sdk_env

[[ -x "$SDK_ROOT/bin/glslc" ]] || die "glslc missing after install"
[[ -f "$SDK_ROOT/include/vulkan/vulkan.h" ]] || die "Vulkan headers missing after install"

log "glslc: $("$SDK_ROOT/bin/glslc" --version)"
log "VULKAN_SDK=$VULKAN_SDK"

# Prefer lavapipe for the assertion when the runner has no hardware ICD.
# The filename differs between Ubuntu releases (lvp_icd.x86_64.json on 24.04,
# lvp_icd.json on newer images).
for candidate in \
    /usr/share/vulkan/icd.d/lvp_icd.x86_64.json \
    /usr/share/vulkan/icd.d/lvp_icd.json; do
    if [[ -f "$candidate" ]]; then
        export VK_ICD_FILENAMES="$candidate"
        export VK_DRIVER_FILES="$candidate"
        break
    fi
done

command -v vulkaninfo >/dev/null 2>&1 || die "vulkaninfo not found (install vulkan-tools)"
vulkaninfo --summary > "$SDK_ROOT/vulkaninfo-summary.txt" 2>&1 ||
    die "vulkaninfo --summary failed; see $SDK_ROOT/vulkaninfo-summary.txt"
grep -q "deviceName" "$SDK_ROOT/vulkaninfo-summary.txt" ||
    die "vulkaninfo --summary reported no Vulkan device"
sed -n '1,40p' "$SDK_ROOT/vulkaninfo-summary.txt"

log "OK"
