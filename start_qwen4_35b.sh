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
    echo "[Qwen4-35B-A3B] model GGUF not found: $MODEL" >&2
    echo "Download a Qwen4-35B-A3B GGUF - pick the quantization you want:" >&2
    echo "  https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF" >&2
    echo "  https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF" >&2
    echo "Download ALL split parts -00001-of-00002 and -00002-of-00002 into the same folder." >&2
    echo "Save the first shard as llm/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf or set QWEN4_MODEL=/path/to/model-00001-of-00002.gguf" >&2
    exit 1
fi
if [ ! -f "$PLE" ]; then
    echo "[Qwen4-35B-A3B] Engram/PLE shard not found: $PLE" >&2
    echo "Download Qwen4-35B-A3B-engram-IQ4_NL.gguf_file from:" >&2
    echo "  https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/engram" >&2
    echo "Save it as llm/Qwen4-35B-A3B-engram-IQ4_NL.gguf or set QWEN4_PLE=/path/to/engram.gguf" >&2
    exit 1
fi

echo "model: $MODEL"
echo "ple:   $PLE"
echo "ctx:   $CTX   ui/api: http://127.0.0.1:$PORT/"
exec "$EXE" --model "$MODEL" --ple "$PLE" --ctx "$CTX" --temp 0.3 --serve --port "$PORT" "$@"
