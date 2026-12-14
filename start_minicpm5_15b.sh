#!/usr/bin/env sh
# MiniCPM5-15B-A2.5B + DSpark draft (llm/mini/).
# The draft file is auto-discovered NEXT TO THE MODEL when --draft is omitted;
# keep the draft in the same folder as the model.
# Override via environment: MINI_MODEL, MINI_DRAFT, MINI_EXE, MINI_CTX, MINI_PORT
set -eu
cd "$(dirname "$0")"

MODEL="${MINI_MODEL:-llm/mini/minicpm5-15b-a2.5b-q4_k_m.gguf}"
DRAFT="${MINI_DRAFT:-llm/mini/minicpm5-dspark-draft.gguf}"
EXE="${MINI_EXE:-./build/linux-release/aultrai}"
CTX="${MINI_CTX:-16384}"
PORT="${MINI_PORT:-8080}"

if [ ! -x "$EXE" ]; then
    echo "engine not found or not executable: $EXE (build with ./build_linux.sh)" >&2
    exit 1
fi
if [ ! -f "$MODEL" ]; then
    echo "model not found: $MODEL" >&2
    exit 1
fi
if [ ! -f "$DRAFT" ]; then
    echo "draft not found: $DRAFT" >&2
    exit 1
fi

echo "model: $MODEL"
echo "draft: $DRAFT"
echo "ctx:   $CTX   ui/api: http://127.0.0.1:$PORT/"
exec "$EXE" --model "$MODEL" --draft "$DRAFT" --ctx "$CTX" --serve --port "$PORT" "$@"
