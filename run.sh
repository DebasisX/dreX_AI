#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KAI_BUILD_DIR="${KAI_BUILD_DIR:-$ROOT_DIR/build}"

if [ $# -lt 1 ]; then
    echo "Usage: ./run.sh <model-name-or-path> [extra kai_cli args...]"
    echo "Examples:"
    echo "  KAI_DTYPE=q8_0 KAI_PACK_B=1 ./run.sh qwen2.5-0.5b --prompt 'Hello' --max-tokens 32"
    echo "  KAI_DTYPE=bf16 KAI_BATCH_SIZE=4 ./run.sh qwen2-dense-fp32 --max-tokens 16"
    exit 1
fi

MODEL_ARG="$1"
shift

export KAI_DTYPE="${KAI_DTYPE:-auto}"
export KAI_PACK_B="${KAI_PACK_B:-0}"
export KAI_NO_SLEEP="${KAI_NO_SLEEP:-1}"
export KAI_BATCH_SIZE="${KAI_BATCH_SIZE:-1}"
export KAI_ISA="${KAI_ISA:-auto}"

echo "============================================================================"
echo "[KAI v3 Run] Phase 1/4: Hardware Profiling & Compile-Time Config Init"
echo "  KAI_DTYPE=$KAI_DTYPE | KAI_PACK_B=$KAI_PACK_B | KAI_BATCH_SIZE=$KAI_BATCH_SIZE | KAI_NO_SLEEP=$KAI_NO_SLEEP | KAI_ISA=$KAI_ISA"
echo "============================================================================"

export KAI_REPROFILE=1
[ "${KAI_FULL_PROBE:-0}" = "1" ] || export KAI_QUICK_PROBE=1
"$ROOT_DIR/build.sh" probe

echo "[KAI v3 Run] Phase 2/4: Compiling specialized shared lib & kai_cli binary..."
export KAI_REPROFILE=0
"$ROOT_DIR/build.sh" all

MODEL_PATH="$MODEL_ARG"
case "$MODEL_ARG" in
    qwen2.5-0.5b) MODEL_PATH="$ROOT_DIR/Qwen2.5-0.5B-Instruct" ;;
    qwen-image-2.1) MODEL_PATH="$ROOT_DIR/Qwen-Image-2.1" ;;
esac

if [ ! -e "$MODEL_PATH" ]; then
    PY_EXE="python3"
    [ -x "$ROOT_DIR/env/bin/python" ] && PY_EXE="$ROOT_DIR/env/bin/python"
    SYNTH_ROOT="$KAI_BUILD_DIR/synth_models"
    if [ ! -e "$SYNTH_ROOT/$MODEL_ARG" ]; then
        echo "[KAI v3 Run] Generating synthetic checkpoint for '$MODEL_ARG'..."
        "$PY_EXE" "$ROOT_DIR/scripts/synth_models.py" --model "$MODEL_ARG" --out-dir "$SYNTH_ROOT"
    fi
    MODEL_PATH="$SYNTH_ROOT/$MODEL_ARG"
fi

echo "[KAI v3 Run] Phase 3/4 & 4/4: Executing $MODEL_PATH..."
export LD_LIBRARY_PATH="$KAI_BUILD_DIR:${LD_LIBRARY_PATH:-}"
exec "$KAI_BUILD_DIR/kai_cli" --model "$MODEL_PATH" --profile "$ROOT_DIR/kai_hw_profile.json" "$@"
