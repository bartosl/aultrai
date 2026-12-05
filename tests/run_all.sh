#!/usr/bin/env bash
# Linux test runner (LIN-007) - high-level mirror of tests/run_all.ps1.
#
# T0: portable C++ tests (ctest -L portable)
# T1: GPU tests (ctest -L gpu); unsupported setups SKIP via return code 2
# T2: model-gated tests (--full; needs AULTRAI_TEST_MODEL + a build configured
#     with -DAULTRAI_TEST_MODEL=...)
#
# The PowerShell runner starts with check_sizes.py / check_kernel_coverage.py /
# regression_probes.py; those files are absent from this checkout, so they are
# intentionally not wired here (design §5.2). Use the tests that exist.
#
# Exit codes: 0 = green, 1 = failure, 2 = SKIP (build/model missing).
set -u

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
BUILD_DIR=${AULTRAI_BUILD_DIR:-"$ROOT/build/linux-gcc"}
FULL=0

usage() {
    cat <<EOF
usage: tests/run_all.sh [--full]

  --full   also run model-gated tests; requires AULTRAI_TEST_MODEL and a build
           configured with -DAULTRAI_TEST_MODEL=<path>.

Env: AULTRAI_BUILD_DIR (default: build/linux-gcc)
EOF
}

for arg in "$@"; do
    case "$arg" in
        --full|-Full) FULL=1 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown argument: $arg" >&2; usage >&2; exit 2 ;;
    esac
done

if ! command -v ctest >/dev/null 2>&1; then
    echo "SKIP: ctest not found; install cmake and configure the build first" >&2
    exit 2
fi
if [[ ! -d "$BUILD_DIR" ]]; then
    echo "SKIP: build directory not found: $BUILD_DIR" >&2
    echo "      cmake --preset linux-gcc -DAULTRAI_BUILD_RUNTIME=ON" >&2
    echo "      cmake --build --preset linux-gcc" >&2
    exit 2
fi

fail=0
run_label() {
    local label=$1
    shift
    echo "== ctest -L $label =="
    if ctest --test-dir "$BUILD_DIR" -L "$label" --output-on-failure "$@"; then
        return 0
    fi
    fail=1
    return 1
}

has_tests() {
    ctest --test-dir "$BUILD_DIR" -N -L "$1" 2>/dev/null | grep -q 'Test #[0-9]'
}

echo "== T0: portable tests =="
run_label portable

echo "== T1: GPU tests (unsupported cases SKIP) =="
if has_tests gpu; then
    run_label gpu
else
    echo "SKIP: no GPU tests registered (Vulkan disabled)"
fi

if [[ "$FULL" -eq 1 ]]; then
    echo "== T2: model tests =="
    model=${AULTRAI_TEST_MODEL:-}
    if [[ -z "$model" ]]; then
        echo "SKIP: AULTRAI_TEST_MODEL is not set" >&2
        exit 2
    fi
    if [[ ! -f "$model" ]]; then
        echo "SKIP: model not found: $model" >&2
        exit 2
    fi
    if ! has_tests model; then
        echo "SKIP: build was not configured with AULTRAI_TEST_MODEL" >&2
        echo "      reconfigure: cmake --preset linux-gcc -DAULTRAI_TEST_MODEL=\"$model\"" >&2
        exit 2
    fi
    run_label model

    exe="$BUILD_DIR/aultrai"
    if [[ -x "$exe" ]]; then
        echo "== T2: aultrai --info =="
        if ! "$exe" --info --model "$model"; then
            fail=1
        fi
    else
        echo "SKIP: runtime binary not built: $exe"
    fi
fi

if [[ "$fail" -ne 0 ]]; then
    echo "SUITE: FAIL"
    exit 1
fi
echo "SUITE: ALL GREEN"
exit 0
