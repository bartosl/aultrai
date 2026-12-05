#!/usr/bin/env bash
# GPU gate wrapper (LIN-007).
#
# Runs the Vulkan microtests only on hardware devices. Software rasterizers
# (llvmpipe/swiftshader) lack the subgroup/host-import behaviour the kernels
# assume, so exit 2 (CTest SKIP) instead of reporting false kernel failures.
# Set AULTRAI_VK_ALLOW_SOFTWARE=1 to force a run for diagnostics.
#
# Usage: tests/linux/run_vk.sh <aultrai_vk_tests binary>
set -u

bin=${1:-}
if [[ -z "$bin" || ! -x "$bin" ]]; then
    echo "SKIP: Vulkan test binary not found: ${bin:-<none>}" >&2
    exit 2
fi

# Setup-only probe: the runner accepts a case-name filter; a bogus name runs
# vk.init() and prints the selected device without executing kernels.
probe=$("$bin" "__aulrai_device_probe__" 2>&1)
prc=$?
printf '%s\n' "$probe"
if [[ $prc -eq 2 ]]; then
    echo "SKIP: Vulkan setup failed (unsupported loader/device)" >&2
    exit 2
fi
if [[ $prc -ne 0 ]]; then
    echo "FAIL: Vulkan probe exited $prc" >&2
    exit 1
fi

if [[ ${AULTRAI_VK_ALLOW_SOFTWARE:-0} != 1 ]] &&
   printf '%s' "$probe" | grep -qiE 'llvmpipe|swiftshader|softpipe'; then
    echo "SKIP: software Vulkan device (llvmpipe/swiftshader); set AULTRAI_VK_ALLOW_SOFTWARE=1 to force" >&2
    exit 2
fi

tmo=${AULTRAI_VK_TIMEOUT:-600}
timeout "$tmo" "$bin"
rc=$?
if [[ $rc -eq 124 ]]; then
    echo "FAIL: Vulkan tests exceeded ${tmo}s" >&2
    exit 1
fi
exit "$rc"
