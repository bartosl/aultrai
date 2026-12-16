#!/usr/bin/env sh
# Launch DeepSeek-V4.1-Flash (182.7 GB GGUF, 6 shards + the Engram shard).
# The resident weights stay in RAM; the 192 experts stream from the SSD.
#
# Override anything through the environment, e.g.:
#   DS41_CTX=4096 DS41_PORT=8080 ./start_deepseek41_flash.sh --no-open
set -eu
cd "$(dirname "$0")"

MODEL="${DS41_MODEL:-llm/deepseekV4.1-flash/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00001-of-00006.gguf}"
EXE="${DS41_EXE:-./build/linux-release/aultrai}"
CTX="${DS41_CTX:-32768}"
PORT="${DS41_PORT:-8080}"

if [ ! -x "$EXE" ]; then
    echo "engine not found or not executable: $EXE" >&2
    echo "build it first with ./build_linux.sh" >&2
    exit 1
fi
if [ ! -f "$MODEL" ]; then
    echo "[DeepSeek-V4.1-Flash] model GGUF not found: $MODEL" >&2
    echo "Download a DeepSeek-V4.1-Flash-1017 GGUF - pick the quantization you want:" >&2
    echo "  https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF" >&2
    echo "  https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF" >&2
    echo "Download ALL split shards and the Engram shard into the same folder - the Engram part auto-attaches." >&2
    echo "Save the first shard as llm/deepseekV4.1-flash/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00001-of-00006.gguf or set DS41_MODEL=/path/to/model-00001-of-00006.gguf" >&2
    exit 1
fi

echo "model: $MODEL"
echo "ctx:   $CTX   ui/api: http://127.0.0.1:$PORT/"
exec "$EXE" --model "$MODEL" --ctx "$CTX" --serve --port "$PORT" "$@"
