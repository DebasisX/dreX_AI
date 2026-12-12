#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DREX_BUILD_DIR="${DREX_BUILD_DIR:-$ROOT_DIR/build}"

if [ $# -lt 1 ]; then
    echo "Usage: ./run.sh <model-name-or-path> [extra drex_cli args...]"
    echo "Examples:"
    echo "  DREX_DTYPE=q8_0 DREX_PACK_B=1 ./run.sh qwen2.5-0.5b --prompt 'Hello' --max-tokens 32"
    echo "  DREX_DTYPE=bf16 DREX_BATCH_SIZE=4 ./run.sh qwen2-dense-fp32 --max-tokens 16"
    exit 1
fi

MODEL_ARG="$1"
shift

export DREX_DTYPE="${DREX_DTYPE:-auto}"
export DREX_PACK_B="${DREX_PACK_B:-0}"
export DREX_NO_SLEEP="${DREX_NO_SLEEP:-1}"
export DREX_BATCH_SIZE="${DREX_BATCH_SIZE:-1}"
export DREX_ISA="${DREX_ISA:-auto}"

echo "============================================================================"
echo "[DREX v3 Run] Phase 1/4: Hardware Profiling & Compile-Time Config Init"
echo "  DREX_DTYPE=$DREX_DTYPE | DREX_PACK_B=$DREX_PACK_B | DREX_BATCH_SIZE=$DREX_BATCH_SIZE | DREX_NO_SLEEP=$DREX_NO_SLEEP | DREX_ISA=$DREX_ISA"
echo "============================================================================"

export DREX_REPROFILE=1
[ "${DREX_FULL_PROBE:-0}" = "1" ] || export DREX_QUICK_PROBE=1
"$ROOT_DIR/build.sh" probe

echo "[DREX v3 Run] Phase 2/4: Compiling specialized shared lib & drex_cli binary..."
export DREX_REPROFILE=0
"$ROOT_DIR/build.sh" all

MODEL_PATH="$MODEL_ARG"
case "$MODEL_ARG" in
    qwen2.5-0.5b) MODEL_PATH="$ROOT_DIR/Qwen2.5-0.5B-Instruct" ;;
    qwen-image-2.1) MODEL_PATH="$ROOT_DIR/Qwen-Image-2.1" ;;
esac

if [ ! -e "$MODEL_PATH" ]; then
    PY_EXE="python3"
    [ -x "$ROOT_DIR/env/bin/python" ] && PY_EXE="$ROOT_DIR/env/bin/python"
    SYNTH_ROOT="$DREX_BUILD_DIR/synth_models"
    if [ ! -e "$SYNTH_ROOT/$MODEL_ARG" ]; then
        echo "[DREX v3 Run] Generating synthetic checkpoint for '$MODEL_ARG'..."
        "$PY_EXE" "$ROOT_DIR/scripts/synth_models.py" --model "$MODEL_ARG" --out-dir "$SYNTH_ROOT"
    fi
    MODEL_PATH="$SYNTH_ROOT/$MODEL_ARG"
fi

echo "[DREX v3 Run] Phase 3/4 & 4/4: Executing $MODEL_PATH..."
export LD_LIBRARY_PATH="$DREX_BUILD_DIR:${LD_LIBRARY_PATH:-}"
exec "$DREX_BUILD_DIR/drex_cli" --model "$MODEL_PATH" --profile "$ROOT_DIR/drex_hw_profile.json" "$@"
