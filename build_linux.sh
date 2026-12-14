#!/usr/bin/env sh
# Build Aultrai Engine on Linux (GCC, release).
# Needs: cmake >= 3.25, ninja (or make), a C++20 compiler, the Vulkan SDK
# (glslc + headers). Ubuntu: scripts/ci/install_vulkan_sdk.sh installs the SDK.
set -eu
cd "$(dirname "$0")"

if ! command -v cmake >/dev/null 2>&1; then
    echo "cmake not found - install cmake >= 3.25" >&2
    exit 1
fi

cmake --preset linux-release
cmake --build --preset linux-release -j "$(nproc 2>/dev/null || echo 4)"

echo
echo "built: build/linux-release/aultrai"
echo "run:   ./build/linux-release/aultrai --serve --model /path/to/model.gguf"
