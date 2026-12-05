#!/usr/bin/env bash
# LIN-009: Xubuntu AMD RADV device matrix.
#
#   AULTRAI_TEST_MODEL=/models/model.gguf bash tests/linux/device_matrix.sh
#   bash tests/linux/device_matrix.sh --binary ./aultrai --model /models/model.gguf
#
# For every discovered RADV ICD it records GPU/driver/Mesa/kernel,
# vulkaninfo, subgroup sizes, host-import alignment, HOST_CACHED memory types,
# maxMemoryAllocationSize, --test-prefill (must be 0.0), and (optionally)
# ctest -L gpu. A Markdown + JSON report is written to $AULTRAI_REPORT_DIR
# (default $HOME/aultrai-reports).
#
# Exit: 0 = every tested RADV row PASSed; 1 = FAIL; 2 = SKIP/INCOMPLETE.
# lavapipe/llvmpipe is never reported as a PASS.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$SCRIPT_DIR/lib.sh"
cd "$ROOT"

BIN=""
MODEL="${AULTRAI_TEST_MODEL:-}"
SKIP_BUILD=0
RUN_VK=1
BUILD_DIR="${AULTRAI_BUILD_DIR:-$ROOT/build/linux-release}"
REPORT_DIR="${AULTRAI_REPORT_DIR:-$HOME/aultrai-reports}"
ICD_OVERRIDE="${VK_ICD_FILENAMES:-${VK_DRIVER_FILES:-}}"

die() { printf 'MATRIX FAIL: %s\n' "$*" >&2; exit 1; }
log() { printf '[matrix] %s\n' "$*"; }

usage() {
    sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --binary) BIN="${2:-}"; [[ -n "$BIN" ]] || die "--binary needs a path"; shift 2 ;;
        --model) MODEL="${2:-}"; [[ -n "$MODEL" ]] || die "--model needs a path"; shift 2 ;;
        --build-dir) BUILD_DIR="${2:-}"; [[ -n "$BUILD_DIR" ]] || die "--build-dir needs a path"; shift 2 ;;
        --icd) ICD_OVERRIDE="${2:-}"; [[ -n "$ICD_OVERRIDE" ]] || die "--icd needs a file"; shift 2 ;;
        --skip-build) SKIP_BUILD=1; shift ;;
        --no-vk) RUN_VK=0; shift ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown argument: $1 (try --help)" ;;
    esac
done

mkdir -p "$REPORT_DIR"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
HOSTTAG="$(hostname -s 2>/dev/null | tr -c 'A-Za-z0-9_.-' '_' || echo host)"
MD="$REPORT_DIR/${STAMP}-radv-matrix-${HOSTTAG}.md"
JSON="$REPORT_DIR/${STAMP}-radv-matrix-${HOSTTAG}.json"

need() {
    command -v "$1" >/dev/null 2>&1 || die "missing '$1' (apt install $2)"
}
need vulkaninfo vulkan-tools
need python3 python3

log "markdown: $MD"
log "json    : $JSON"

# ---------------------------------------------------------------------------
# Environment + RADV ICD discovery. No RADV -> SKIP (2), never PASS.
# ---------------------------------------------------------------------------
DISTRO="$( . /etc/os-release 2>/dev/null && printf '%s' "${PRETTY_NAME:-unknown}" )"
KERNEL="$(uname -r)"
MESA_VER="$(dpkg-query -W -f='${Version}' mesa-vulkan-drivers 2>/dev/null || echo unknown)"
VK_VER="$(dpkg-query -W -f='${Version}' libvulkan1 2>/dev/null || echo unknown)"

declare -a ICDS=()
if [[ -n "$ICD_OVERRIDE" ]]; then
    ICDS=("$ICD_OVERRIDE")
else
    while IFS= read -r f; do ICDS+=("$f"); done < <(
        find /usr/share/vulkan/icd.d /etc/vulkan/icd.d -maxdepth 1 -type f \
            \( -name '*radeon*' -o -name '*radv*' -o -name '*amd*icd*' \) 2>/dev/null | sort -u
    )
fi

DEFAULT_SUMMARY="$(vulkaninfo --summary 2>&1 || true)"
if [[ ${#ICDS[@]} -eq 0 ]]; then
    if printf '%s\n' "$DEFAULT_SUMMARY" | grep -Eiq 'radv'; then
        ICDS=("default")
    else
        {
            printf '# RADV device matrix — SKIP\n\n'
            printf -- '- timestamp: %s\n- host: %s\n- distro: %s\n- kernel: %s\n' \
                "$STAMP" "$HOSTTAG" "$DISTRO" "$KERNEL"
            printf -- '- result: **SKIP** (no AMD RADV ICD/device found)\n\n'
            printf 'lavapipe/llvmpipe is not valid evidence for the AMD RADV gate.\n'
            printf 'Raw vulkaninfo --summary:\n\n```\n%s\n```\n' "$DEFAULT_SUMMARY"
        } >"$MD"
        printf '{"timestamp":"%s","host":"%s","status":"SKIP","reason":"no AMD RADV ICD/device","devices":[]}\n' \
            "$STAMP" "$HOSTTAG" >"$JSON"
        printf 'MATRIX SKIP: no AMD RADV device (llvmpipe/lavapipe is not evidence)\n'
        printf 'Report: %s\n' "$MD"
        exit 2
    fi
fi

# Preflight: do not build or run anything unless at least one ICD really
# exposes RADV. A stale radeon_icd.json on a WSL box must still SKIP.
RADV_ANY=0
for icd in "${ICDS[@]}"; do
    if [[ "$icd" == "default" ]]; then
        _sum="$DEFAULT_SUMMARY"
    else
        _sum="$(env "VK_ICD_FILENAMES=$icd" "VK_DRIVER_FILES=$icd" vulkaninfo --summary 2>&1 || true)"
    fi
    if printf '%s\n' "$_sum" | grep -Eiq 'radv'; then RADV_ANY=1; fi
done

if [[ $RADV_ANY -eq 0 ]]; then
    {
        printf '# RADV device matrix — SKIP\n\n'
        printf -- '- timestamp: %s\n- host: %s\n- distro: %s\n- kernel: %s\n' \
            "$STAMP" "$HOSTTAG" "$DISTRO" "$KERNEL"
        printf -- '- result: **SKIP** (no ICD actually exposes AMD RADV)\n\n'
        printf 'Discovered ICD files: `%s`\n\n' "${ICDS[*]}"
        printf 'lavapipe/llvmpipe is not valid evidence for the AMD RADV gate.\n'
        printf 'Raw default vulkaninfo --summary:\n\n```\n%s\n```\n' "$DEFAULT_SUMMARY"
    } >"$MD"
    printf '{"timestamp":"%s","host":"%s","status":"SKIP","reason":"no RADV device behind discovered ICDs","devices":[]}\n' \
        "$STAMP" "$HOSTTAG" >"$JSON"
    printf 'MATRIX SKIP: discovered ICDs expose no AMD RADV device (llvmpipe is not evidence)\n'
    printf 'Report: %s\n' "$MD"
    exit 2
fi

# ---------------------------------------------------------------------------
# Build / binary (only after we know a RADV device exists).
# ---------------------------------------------------------------------------
if [[ -z "$BIN" ]]; then
    [[ $SKIP_BUILD -eq 0 ]] || die "--skip-build requires --binary"
    need cmake cmake
    need ninja ninja-build
    log "configuring linux-release (runtime ON, tests ON for vk)"
    cmake --preset linux-release \
        -DAULTRAI_BUILD_RUNTIME=ON \
        -DAULTRAI_BUILD_TESTS=ON \
        -DAULTRAI_ENABLE_VULKAN=ON \
        -DAULTRAI_HTTP_BACKEND=curl
    log "building"
    cmake --build --preset linux-release
    BIN="$BUILD_DIR/aultrai"
fi
[[ -x "$BIN" ]] || die "binary not executable: $BIN"

TMP="$(mktemp -d "${TMPDIR:-/tmp}/aultrai-matrix.XXXXXX")"
cleanup() { rm -rf "$TMP"; }
trap cleanup EXIT

TOTAL=0
PASSED=0
FAILED=0
SKIPPED=0

json_escape() {
    printf '%s' "$1" | sed -e 's/\\/\\\\/g' -e 's/"/\\"/g' -e ':a' -e 'N' -e '$!ba' -e 's/\n/\\n/g'
}

# Write the document header once; rows append to JSON via a comma-managed file.
cat >"$MD" <<EOF
# Aultrai AMD RADV device matrix

- **timestamp (UTC):** $STAMP
- **host:** $HOSTTAG
- **distro:** $DISTRO
- **kernel:** $KERNEL
- **mesa-vulkan-drivers:** $MESA_VER
- **libvulkan1:** $VK_VER
- **scope:** AMD RADV only. lavapipe/llvmpipe, NVIDIA and Intel ANV are \`SKIP\`.

| # | ICD/device | driver | subgroup | host import align | HOST_CACHED types | max alloc | coopmat | prefill rel | vk | status |
|---|---|---|---|---|---|---|---|---|---|---|
EOF
printf '{\n  "timestamp": "%s",\n  "host": "%s",\n  "distro": "%s",\n  "kernel": "%s",\n  "mesa": "%s",\n  "libvulkan": "%s",\n  "devices": [\n' \
    "$STAMP" "$(json_escape "$HOSTTAG")" "$(json_escape "$DISTRO")" \
    "$KERNEL" "$(json_escape "$MESA_VER")" "$(json_escape "$VK_VER")" >"$JSON"
FIRST_JSON=1

for icd in "${ICDS[@]}"; do
    TOTAL=$((TOTAL + 1))
    if [[ "$icd" == "default" ]]; then
        icd_label="default"
        icd_env=()
    else
        icd_label="$(basename "$icd")"
        icd_env=(env "VK_ICD_FILENAMES=$icd" "VK_DRIVER_FILES=$icd")
    fi
    SUMMARY="$("${icd_env[@]}" vulkaninfo --summary 2>&1 || true)"

    if printf '%s\n' "$SUMMARY" | grep -Eiq 'llvmpipe|lavapipe|swiftshader'; then
        log "$icd_label: SKIP (software Vulkan)"
        printf '| %d | %s | software | - | - | - | - | - | - | - | SKIP |\n' "$TOTAL" "$icd_label" >>"$MD"
        SKIPPED=$((SKIPPED + 1))
        continue
    fi
    if ! printf '%s\n' "$SUMMARY" | grep -Eiq 'radv'; then
        log "$icd_label: SKIP (not AMD RADV)"
        printf '| %d | %s | not RADV | - | - | - | - | - | - | - | SKIP |\n' "$TOTAL" "$icd_label" >>"$MD"
        SKIPPED=$((SKIPPED + 1))
        continue
    fi

    GPU="$(vulkan_field "$SUMMARY" deviceName)"
    DRV="$(vulkan_field "$SUMMARY" driverName)"
    [[ -n "$DRV" ]] || DRV="$(vulkan_field "$SUMMARY" driverID)"
    DRVINFO="$(vulkan_field "$SUMMARY" driverInfo)"
    VKAPI="$(vulkan_field "$SUMMARY" apiVersion)"

    # Full properties are needed for subgroup/import/cached/alloc values.
    "${icd_env[@]}" vulkaninfo >"$TMP/vulkaninfo-$TOTAL.txt" 2>&1 || true
    VI="$TMP/vulkaninfo-$TOTAL.txt"

    SUBGROUPS="$(grep -oE 'subgroupSize[[:space:]]*=[[:space:]]*[0-9]+' "$VI" 2>/dev/null |
        sed -E 's/.*=[[:space:]]*//' | sort -n -u | paste -sd, - || true)"
    [[ -n "$SUBGROUPS" ]] || SUBGROUPS="?"
    ALIGN="$(grep -m1 -oE 'minImportedHostPointerAlignment[[:space:]]*=[[:space:]]*[0-9]+' "$VI" 2>/dev/null |
        sed -E 's/.*=[[:space:]]*//' || true)"
    [[ -n "$ALIGN" ]] || ALIGN="?"
    MAXALLOC="$(grep -m1 -oE 'maxMemoryAllocationSize[[:space:]]*=[[:space:]]*[0-9]+' "$VI" 2>/dev/null |
        sed -E 's/.*=[[:space:]]*//' || true)"
    [[ -n "$MAXALLOC" ]] || MAXALLOC="?"
    HOST_CACHED="$(grep -c 'HOST_CACHED' "$VI" 2>/dev/null || true)"
    [[ -n "$HOST_CACHED" ]] || HOST_CACHED=0
    HOST_COHERENT="$(grep -c 'HOST_COHERENT' "$VI" 2>/dev/null || true)"
    EXT_HOST="no"
    grep -q 'VK_EXT_external_memory_host' "$VI" 2>/dev/null && EXT_HOST="yes"
    COOPMAT="no"
    grep -q 'VK_KHR_cooperative_matrix' "$VI" 2>/dev/null && COOPMAT="yes"

    STATUS="PASS"
    NOTES=""
    PREFILL_REL=""
    VK_STATUS="skipped"

    if [[ -z "$MODEL" ]]; then
        STATUS="SKIP"
        NOTES="no AULTRAI_TEST_MODEL"
    elif [[ ! -f "$MODEL" ]]; then
        STATUS="FAIL"
        NOTES="model not found: $MODEL"
    else
        if ! "${icd_env[@]}" "$BIN" --model "$MODEL" --info >"$TMP/info-$TOTAL.log" 2>&1; then
            STATUS="FAIL"
            NOTES="--info failed"
        fi

        # The acceptance gate: batched prefill must match token-by-token exactly.
        if [[ "$STATUS" == "PASS" ]]; then
            if ! "${icd_env[@]}" "$BIN" --model "$MODEL" \
                    --test-prefill "The quick brown fox jumps over the lazy dog." \
                    >"$TMP/prefill-$TOTAL.log" 2>&1; then
                STATUS="FAIL"
                NOTES="--test-prefill failed"
            else
                PREFILL_REL="$(prefill_rel_values "$TMP/prefill-$TOTAL.log")"
                if prefill_gate "$TMP/prefill-$TOTAL.log"; then
                    :
                else
                    _rc=$?
                    STATUS="FAIL"
                    if [[ $_rc -eq 2 ]]; then
                        NOTES="--test-prefill produced no rel= value"
                    else
                        NOTES="--test-prefill rel=${PREFILL_REL:-?} (all rows must be 0.0, no MISMATCH)"
                    fi
                fi
            fi
        fi

        if [[ $RUN_VK -eq 1 && "$STATUS" == "PASS" ]] &&
           ctest --test-dir "$BUILD_DIR" -N -L gpu 2>/dev/null | grep -q 'Test #'; then
            if "${icd_env[@]}" ctest --test-dir "$BUILD_DIR" -L gpu --output-on-failure \
                    >"$TMP/vk-$TOTAL.log" 2>&1; then
                VK_STATUS="PASS"
            else
                VK_STATUS="FAIL"
                STATUS="FAIL"
                NOTES="${NOTES:+$NOTES; }ctest -L gpu failed"
            fi
        fi
    fi

    if [[ "$STATUS" == "PASS" ]]; then PASSED=$((PASSED + 1)); else
        if [[ "$STATUS" == "FAIL" ]]; then FAILED=$((FAILED + 1)); else SKIPPED=$((SKIPPED + 1)); fi
    fi

    log "$icd_label: $GPU | driver=$DRV | subgroup=$SUBGROUPS align=$ALIGN cached=$HOST_CACHED max=$MAXALLOC coopmat=$COOPMAT rel=${PREFILL_REL:-n/a} -> $STATUS"
    printf '| %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | **%s** |\n' \
        "$TOTAL" "$icd_label" "${DRV:-?}" "$SUBGROUPS" "$ALIGN" "$HOST_CACHED" \
        "$MAXALLOC" "$COOPMAT" "${PREFILL_REL:-n/a}" "$VK_STATUS" "$STATUS" >>"$MD"

    if [[ $FIRST_JSON -eq 0 ]]; then printf ',\n' >>"$JSON"; fi
    FIRST_JSON=0
    printf '    {"icd":"%s","gpu":"%s","driver":"%s","driver_info":"%s","api":"%s","subgroup_sizes":"%s","min_import_align":"%s","max_alloc":"%s","host_cached_types":%s,"host_coherent_types":%s,"external_memory_host":"%s","coopmat":"%s","prefill_rel":"%s","vk":"%s","status":"%s","notes":"%s"}' \
        "$(json_escape "$icd_label")" "$(json_escape "$GPU")" "$(json_escape "$DRV")" \
        "$(json_escape "$DRVINFO")" "$(json_escape "$VKAPI")" "$SUBGROUPS" "$ALIGN" \
        "$MAXALLOC" "$HOST_CACHED" "$HOST_COHERENT" "$EXT_HOST" "$COOPMAT" "$PREFILL_REL" \
        "$VK_STATUS" "$STATUS" "$(json_escape "$NOTES")" >>"$JSON"
done

printf '\n  ],\n  "summary": {"total": %d, "passed": %d, "failed": %d, "skipped": %d}\n}\n' \
    "$TOTAL" "$PASSED" "$FAILED" "$SKIPPED" >>"$JSON"

{
    printf '\n## Summary\n\n'
    printf -- '- total: %d\n- PASS: %d\n- FAIL: %d\n- SKIP/INCOMPLETE: %d\n' \
        "$TOTAL" "$PASSED" "$FAILED" "$SKIPPED"
    printf '\n> A PASS requires a real AMD RADV device, a model and `--test-prefill rel=0.0`.\n'
    printf '> WSL/llvmpipe, NVIDIA and Intel ANV are not evidence for this gate.\n'
    printf '\nRaw JSON: `%s`\n' "$(basename "$JSON")"
} >>"$MD"

printf '\nMATRIX: total=%d pass=%d fail=%d skip=%d\n' "$TOTAL" "$PASSED" "$FAILED" "$SKIPPED"
printf 'Report: %s\n' "$MD"

if [[ $FAILED -gt 0 ]]; then exit 1; fi
if [[ $PASSED -eq 0 || $SKIPPED -gt 0 ]]; then exit 2; fi
