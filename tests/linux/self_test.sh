#!/usr/bin/env bash
# Synthetic parser/regression tests for LIN-009 (no GPU, no model).
#   bash tests/linux/self_test.sh
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib.sh
. "$DIR/lib.sh"

fail=0
check() {
    local what="$1" got="$2" want="$3"
    if [[ "$got" == "$want" ]]; then
        printf '[ OK ] %s\n' "$what"
    else
        printf '[FAIL] %s: got=%q want=%q\n' "$what" "$got" "$want"
        fail=$((fail + 1))
    fi
}

SAMPLE=$'GPU0:\n\tapiVersion         = 1.4.354\n\tdeviceName         = AMD Radeon 780M (RADV GFX1103)\n\tdriverID           = DRIVER_ID_MESA_RADV\n\tdriverName         = radv\n\tdriverInfo         = Mesa 24.3.0\n'
check "aligned deviceName" "$(vulkan_field "$SAMPLE" deviceName)" "AMD Radeon 780M (RADV GFX1103)"
check "aligned driverName" "$(vulkan_field "$SAMPLE" driverName)" "radv"
check "aligned driverID" "$(vulkan_field "$SAMPLE" driverID)" "DRIVER_ID_MESA_RADV"
check "aligned apiVersion" "$(vulkan_field "$SAMPLE" apiVersion)" "1.4.354"
check "RADV summary detected" "$(vulkan_has_radv "$SAMPLE" && echo yes || echo no)" "yes"
check "RADV is not software" "$(vulkan_is_software "$SAMPLE" && echo yes || echo no)" "no"

SOFT=$'GPU0:\n\tdeviceName = llvmpipe (LLVM 22.1.2, 256 bits)\n\tdriverName = llvmpipe\n'
check "llvmpipe detected as software" "$(vulkan_is_software "$SOFT" && echo yes || echo no)" "yes"
check "llvmpipe not RADV" "$(vulkan_has_radv "$SOFT" && echo yes || echo no)" "no"

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

printf 'step 1 rel=0.00e+00 top1 1/1 OK\nstep 2 rel=0.00e+00 top1 1/1 OK\n' >"$TMP/pass.log"
prefill_gate "$TMP/pass.log" && check "all-zero rel passes" "yes" "yes" || check "all-zero rel passes" "no" "yes"

printf 'step 1 rel=1.00e+00 top1 0/1 MISMATCH\nstep 2 rel=0.00e+00 top1 1/1 OK\n' >"$TMP/first_bad.log"
if prefill_gate "$TMP/first_bad.log"; then rc=0; else rc=$?; fi
check "first-line MISMATCH fails (later zero must not hide it)" "$rc" "1"

printf 'step 1 rel=0.00e+00 OK\nstep 2 rel=2.50e-01 OK\n' >"$TMP/nonzero.log"
if prefill_gate "$TMP/nonzero.log"; then rc=0; else rc=$?; fi
check "any non-zero rel fails" "$rc" "1"

printf 'no prefill rows here\n' >"$TMP/none.log"
if prefill_gate "$TMP/none.log"; then rc=0; else rc=$?; fi
check "missing rel is SKIP/not pass" "$rc" "2"

if [[ $fail -ne 0 ]]; then
    printf '\nSELF-TEST FAIL: %d failure(s)\n' "$fail"
    exit 1
fi
printf '\nSELF-TEST PASS\n'
