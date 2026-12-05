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
cd "$ROOT"

BIN=""
MODEL="${AULTRAI_TEST_MODEL:-}"
SKIP_BUILD=0
RUN_VK=1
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
printf '%s\n' "$VULKAN_SUMMARY"

if printf '%s\n' "$VULKAN_SUMMARY" | grep -Eiq 'llvmpipe|lavapipe|swiftshader|software rasterizer'; then
    if ! printf '%s\n' "$VULKAN_SUMMARY" | grep -Eiq 'radv'; then
        skip "software Vulkan (llvmpipe/lavapipe) detected; this gate requires AMD RADV hardware"
    fi
    if [[ -z "${VK_ICD_FILENAMES:-}${VK_DRIVER_FILES:-}" ]]; then
        skip "llvmpipe is also present; pin a RADV ICD with VK_ICD_FILENAMES=<radeon_icd.x86_64.json>"
    fi
fi
if ! printf '%s\n' "$VULKAN_SUMMARY" | grep -Eiq 'radv'; then
    skip "no AMD RADV device reported (AMD RADV-only scope; ANV/NVIDIA are out of scope)"
fi

GPU_LINE="$(printf '%s\n' "$VULKAN_SUMMARY" | grep -m1 -E 'deviceName[[:space:]]*=' || true)"
DRIVER_LINE="$(printf '%s\n' "$VULKAN_SUMMARY" | grep -m1 -E 'driverName[[:space:]]=' || true)"
GPU_NAME="$(printf '%s\n' "$GPU_LINE" | sed -E 's/.*=[[:space:]]*//')"
DRIVER_NAME="$(printf '%s\n' "$DRIVER_LINE" | sed -E 's/.*=[[:space:]]*//')"

log "environment"
printf '  distro   : %s\n' "$( . /etc/os-release 2>/dev/null && printf '%s' "${PRETTY_NAME:-unknown}" )"
printf '  kernel   : %s\n' "$(uname -r)"
printf '  gpu      : %s\n' "${GPU_NAME:-unknown}"
printf '  driver   : %s\n' "${DRIVER_NAME:-unknown}"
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
    else
        log "no GPU ctest configured at $BUILD_DIR (skipping vk_main)"
    fi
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

echo
printf 'SMOKE PASS: %s (%s)\n' "${GPU_NAME:-RADV}" "${DRIVER_NAME:-radv}"
printf 'Log: %s\n' "$LOG"
