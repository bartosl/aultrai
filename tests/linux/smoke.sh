#!/usr/bin/env bash
# LIN-009: Xubuntu AMD RADV smoke test.
#
#   AULTRAI_TEST_MODEL=/models/model.gguf bash tests/linux/smoke.sh
#   bash tests/linux/smoke.sh --binary ./aultrai --model /models/model.gguf
#
# Exit codes: 0 = PASS, 1 = FAIL, 2 = SKIP/INCOMPLETE (never a PASS).
# WSL/llvmpipe/software Vulkan is explicitly rejected: it is not evidence for
# the AMD RADV gate. Reports are written to $AULTRAI_REPORT_DIR
# (default $HOME/aultrai-reports).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$SCRIPT_DIR/lib.sh"
cd "$ROOT"

BIN=""
MODEL="${AULTRAI_TEST_MODEL:-}"
SKIP_BUILD=0
RUN_VK=1
VK_RAN=0
SERVE_TIMEOUT="${SMOKE_SERVE_TIMEOUT:-900}"
BUILD_DIR="${AULTRAI_BUILD_DIR:-$ROOT/build/linux-release}"
REPORT_DIR="${AULTRAI_REPORT_DIR:-$HOME/aultrai-reports}"

die() { printf 'SMOKE FAIL: %s\n' "$*" >&2; exit 1; }
skip() { printf 'SMOKE SKIP: %s\n' "$*"; exit 2; }
log() { printf '[smoke] %s\n' "$*"; }

usage() {
    sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --binary) BIN="${2:-}"; [[ -n "$BIN" ]] || die "--binary needs a path"; shift 2 ;;
        --model) MODEL="${2:-}"; [[ -n "$MODEL" ]] || die "--model needs a path"; shift 2 ;;
        --build-dir) BUILD_DIR="${2:-}"; [[ -n "$BUILD_DIR" ]] || die "--build-dir needs a path"; shift 2 ;;
        --skip-build) SKIP_BUILD=1; shift ;;
        --no-vk) RUN_VK=0; shift ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown argument: $1 (try --help)" ;;
    esac
done

mkdir -p "$REPORT_DIR"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOG="$REPORT_DIR/${STAMP}-smoke.log"
# Keep a transcript while still streaming to the terminal.
exec > >(tee -a "$LOG") 2>&1

log "report log: $LOG"

need() {
    command -v "$1" >/dev/null 2>&1 || die "missing '$1' (apt install $2)"
}
need vulkaninfo vulkan-tools
need curl curl
need python3 python3

# ---------------------------------------------------------------------------
# Device gate: AMD RADV only. Never turn llvmpipe into a PASS.
# ---------------------------------------------------------------------------
VULKAN_SUMMARY="$(vulkaninfo --summary 2>&1)" || {
    printf '%s\n' "$VULKAN_SUMMARY"
    die "vulkaninfo --summary failed; install vulkan-tools and a Vulkan driver"
}

# Stock Xubuntu installs mesa-vulkan-drivers (RADV) and lavapipe together, and
# the loader may enumerate lavapipe first. Automatically pin the AMD ICD so the
# documented one-liner runs RADV; never pass on a software device.
if vulkan_is_software "$VULKAN_SUMMARY"; then
    if ! vulkan_has_radv "$VULKAN_SUMMARY"; then
        printf '%s\n' "$VULKAN_SUMMARY"
        skip "software Vulkan (llvmpipe/lavapipe) detected; this gate requires AMD RADV hardware"
    fi
    if [[ -z "${VK_ICD_FILENAMES:-}${VK_DRIVER_FILES:-}" ]]; then
        RADV_ICD="$(pick_radv_icd)" ||
            skip "llvmpipe and RADV are both installed but no RADV ICD file was found; set VK_ICD_FILENAMES"
        export VK_ICD_FILENAMES="$RADV_ICD"
        export VK_DRIVER_FILES="$RADV_ICD"
        log "pinned AMD RADV ICD: $RADV_ICD (lavapipe also installed)"
        VULKAN_SUMMARY="$(vulkaninfo --summary 2>&1 || true)"
        if vulkan_is_software "$VULKAN_SUMMARY" || ! vulkan_has_radv "$VULKAN_SUMMARY"; then
            printf '%s\n' "$VULKAN_SUMMARY"
            skip "pinned ICD '$RADV_ICD' did not expose an AMD RADV device"
        fi
    fi
fi
if ! vulkan_has_radv "$VULKAN_SUMMARY"; then
    printf '%s\n' "$VULKAN_SUMMARY"
    skip "no AMD RADV device reported (AMD RADV-only scope; ANV/NVIDIA are out of scope)"
fi
printf '%s\n' "$VULKAN_SUMMARY"

GPU_NAME="$(vulkan_field "$VULKAN_SUMMARY" deviceName)"
DRIVER_NAME="$(vulkan_field "$VULKAN_SUMMARY" driverName)"
[[ -n "$DRIVER_NAME" ]] || DRIVER_NAME="$(vulkan_field "$VULKAN_SUMMARY" driverID)"
[[ -n "$GPU_NAME" ]] || GPU_NAME="AMD RADV (name unavailable)"

COOPMAT="no"
vulkan_has_coopmat "$VULKAN_SUMMARY" && COOPMAT="yes"

log "environment"
printf '  distro   : %s\n' "$( . /etc/os-release 2>/dev/null && printf '%s' "${PRETTY_NAME:-unknown}" )"
printf '  kernel   : %s\n' "$(uname -r)"
printf '  gpu      : %s\n' "${GPU_NAME:-unknown}"
printf '  driver   : %s\n' "${DRIVER_NAME:-unknown}"
printf '  coopmat  : %s\n' "$COOPMAT"
if [[ -n "${VK_ICD_FILENAMES:-}" ]]; then
    printf '  icd      : %s\n' "$VK_ICD_FILENAMES"
fi
if command -v dpkg-query >/dev/null 2>&1; then
    printf '  mesa     : %s\n' "$(dpkg-query -W -f='${Version}' mesa-vulkan-drivers 2>/dev/null || echo unknown)"
    printf '  vulkan   : %s\n' "$(dpkg-query -W -f='${Version}' libvulkan1 2>/dev/null || echo unknown)"
fi
if command -v lspci >/dev/null 2>&1; then
    lspci -nn 2>/dev/null | grep -Ei 'vga|3d|display' || true
fi

# ---------------------------------------------------------------------------
# Build / binary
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

TMP="$(mktemp -d "${TMPDIR:-/tmp}/aultrai-smoke.XXXXXX")"
SERVER_PID=""
cleanup() {
    if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
    rm -rf "$TMP"
}
trap cleanup EXIT

step() {
    local name="$1"; shift
    log "run: $name"
    if "$@" >"$TMP/$name.log" 2>&1; then
        :
    else
        local rc=$?
        sed -n '1,40p' "$TMP/$name.log" || true
        die "$name failed (exit $rc)"
    fi
    sed -n '1,8p' "$TMP/$name.log" || true
}

step help "$BIN" --help
step list_models "$BIN" --list-models

if [[ -z "$MODEL" ]]; then
    log "no model: set AULTRAI_TEST_MODEL=/path/model.gguf (or --model PATH)"
elif [[ ! -f "$MODEL" ]]; then
    die "model not found: $MODEL"
else
    step info "$BIN" --model "$MODEL" --info
    step tokenize "$BIN" --model "$MODEL" --tokenize "Hello, world"
fi

# ---------------------------------------------------------------------------
# Vulkan kernel tests
# ---------------------------------------------------------------------------
if [[ $RUN_VK -eq 1 ]]; then
    if command -v ctest >/dev/null 2>&1 &&
       ctest --test-dir "$BUILD_DIR" -N -L gpu 2>/dev/null | grep -q 'Test #'; then
        log "ctest -L gpu"
        if ! ctest --test-dir "$BUILD_DIR" -L gpu --output-on-failure; then
            die "ctest -L gpu failed on RADV"
        fi
        VK_RAN=1
    else
        log "WARNING: no GPU ctest configured at $BUILD_DIR; a PASS requires vk_main"
    fi
else
    log "WARNING: --no-vk requested; this run cannot PASS"
fi

# ---------------------------------------------------------------------------
# Server smoke
# ---------------------------------------------------------------------------
if [[ -z "$MODEL" ]]; then
    printf '\nSMOKE INCOMPLETE: CLI/vk checks ran, but model/server checks were skipped.\n'
    printf 'Set AULTRAI_TEST_MODEL to a real GGUF for a PASS.\n'
    exit 2
fi

PORT="$(python3 - <<'PY'
import socket
s = socket.socket()
s.bind(("127.0.0.1", 0))
print(s.getsockname()[1])
s.close()
PY
)"

log "starting server on 127.0.0.1:$PORT (timeout ${SERVE_TIMEOUT}s)"
"$BIN" --serve --model "$MODEL" --host 127.0.0.1 --port "$PORT" --no-open \
    >"$TMP/serve.log" 2>&1 &
SERVER_PID=$!

ready=0
for _ in $(seq 1 "$SERVE_TIMEOUT"); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then break; fi
    if curl --fail --silent --show-error --max-time 2 \
        "http://127.0.0.1:$PORT/health" -o "$TMP/health.json" 2>/dev/null; then
        ready=1
        break
    fi
    sleep 1
done
if [[ $ready -ne 1 ]]; then
    tail -40 "$TMP/serve.log" || true
    die "server did not become healthy (see $TMP/serve.log)"
fi

log "server /health"
cat "$TMP/health.json"; echo
curl --fail --silent --show-error --max-time 10 \
    "http://127.0.0.1:$PORT/v1/models" -o "$TMP/models.json"
log "server /v1/models"
head -c 300 "$TMP/models.json"; echo
curl --fail --silent --show-error --max-time 10 \
    "http://127.0.0.1:$PORT/" -o "$TMP/index.html"
log "server / = $(wc -c < "$TMP/index.html") bytes"
grep -E '^\s*\[vk\]|host import|host-memory|GPU0' "$TMP/serve.log" | tail -20 || true

if grep -Eiq 'GPU0:.*(llvmpipe|lavapipe|swiftshader)' "$TMP/serve.log"; then
    die "engine selected software Vulkan despite the RADV gate"
fi
if grep -Eiq 'FATAL:|ERROR:' "$TMP/serve.log"; then
    die "engine logged a fatal error"
fi
if grep -Eiq 'coopmat[[:space:]]*=[[:space:]]*1' "$TMP/serve.log"; then
    COOPMAT="yes(runtime)"
elif grep -Eiq 'coopmat[[:space:]]*=[[:space:]]*0' "$TMP/serve.log"; then
    COOPMAT="no(runtime)"
fi

echo
if [[ $VK_RAN -ne 1 ]]; then
    printf 'SMOKE INCOMPLETE: ctest -L gpu (vk_main) did not run; a PASS requires it.\n'
    printf 'Build with -DAULTRAI_BUILD_TESTS=ON or use --build-dir; see tests/linux/README.md.\n'
    exit 2
fi
printf 'SMOKE PASS: %s (%s), coopmat=%s\n' "${GPU_NAME:-RADV}" "${DRIVER_NAME:-radv}" "$COOPMAT"
printf 'Log: %s\n' "$LOG"
