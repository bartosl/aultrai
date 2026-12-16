#!/usr/bin/env sh
# Muse Glimmer 30B + DFlash draft (llm/muse-glimmer/).
# The draft file is auto-discovered NEXT TO THE MODEL when --draft is omitted;
# keep the draft in the same folder as the model.
# Override via environment: MUSE_MODEL, MUSE_DRAFT, MUSE_EXE, MUSE_CTX, MUSE_PORT
set -eu
cd "$(dirname "$0")"

MODEL="${MUSE_MODEL:-llm/muse-glimmer/Muse-Glimmer-30B-IQ2_XXS.gguf}"
DRAFT="${MUSE_DRAFT:-llm/muse-glimmer/dflash-Muse-Glimmer-30B-Q4_0.gguf}"
EXE="${MUSE_EXE:-./build/linux-release/aultrai}"
CTX="${MUSE_CTX:-16384}"
PORT="${MUSE_PORT:-8080}"

if [ ! -x "$EXE" ]; then
    echo "engine not found or not executable: $EXE (build with ./build_linux.sh)" >&2
    exit 1
fi
if [ ! -f "$MODEL" ]; then
    echo "[Muse Glimmer 30B] model GGUF not found: $MODEL" >&2
    echo "Download a Muse Glimmer 30B GGUF - pick the quantization you want:" >&2
    echo "  https://huggingface.co/bartowski/Muse-Glimmer-30B-GGUF" >&2
    echo "Save it as llm/muse-glimmer/Muse-Glimmer-30B-IQ2_XXS.gguf or set MUSE_MODEL=/path/to/model.gguf" >&2
    exit 1
fi
if [ ! -f "$DRAFT" ]; then
    echo "[Muse Glimmer 30B] DFlash draft not found: $DRAFT" >&2
    echo "Optional DFlash draft - download dflash-Muse-Glimmer-30B-Q4_0.gguf from:" >&2
    echo "  https://huggingface.co/bartowski/Muse-Glimmer-30B-GGUF" >&2
    echo "Save it as llm/muse-glimmer/dflash-Muse-Glimmer-30B-Q4_0.gguf or set MUSE_DRAFT=/path/to/draft.gguf" >&2
    echo "Launching without DFlash speculation." >&2
    echo "model: $MODEL"
    echo "ctx:   $CTX   ui/api: http://127.0.0.1:$PORT/"
    exec "$EXE" --model "$MODEL" --ctx "$CTX" --serve --port "$PORT" "$@"
fi

echo "model: $MODEL"
echo "draft: $DRAFT"
echo "ctx:   $CTX   ui/api: http://127.0.0.1:$PORT/"
exec "$EXE" --model "$MODEL" --draft "$DRAFT" --ctx "$CTX" --serve --port "$PORT" "$@"
