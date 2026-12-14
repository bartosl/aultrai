#!/usr/bin/env sh
# Qwen4-35B-A3B (ISTA-DASLab GSQ-RCO) + Engram/PLE shard.
# The mmproj-*.gguf is auto-discovered NEXT TO THE MODEL, so keep the model,
# the engram shard and mmproj-*.gguf in the same folder.
# Override via environment: QWEN4_MODEL, QWEN4_PLE, QWEN4_EXE, QWEN4_CTX, QWEN4_PORT
set -eu
cd "$(dirname "$0")"

MODEL="${QWEN4_MODEL:-llm/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf}"
PLE="${QWEN4_PLE:-llm/Qwen4-35B-A3B-engram-IQ4_NL.gguf}"
EXE="${QWEN4_EXE:-./build/linux-release/aultrai}"
CTX="${QWEN4_CTX:-64000}"
PORT="${QWEN4_PORT:-8080}"

if [ ! -x "$EXE" ]; then
    echo "engine not found or not executable: $EXE (build with ./build_linux.sh)" >&2
    exit 1
fi
if [ ! -f "$MODEL" ]; then
    echo "model not found: $MODEL" >&2
    exit 1
fi
if [ ! -f "$PLE" ]; then
    echo "engram shard not found: $PLE" >&2
    exit 1
fi

echo "model: $MODEL"
echo "ple:   $PLE"
echo "ctx:   $CTX   ui/api: http://127.0.0.1:$PORT/"
exec "$EXE" --model "$MODEL" --ple "$PLE" --ctx "$CTX" --temp 0.3 --serve --port "$PORT" "$@"
