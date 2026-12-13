#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DREX_BUILD_DIR="${DREX_BUILD_DIR:-$ROOT_DIR/build}"
DREX_LIB_DIR="$ROOT_DIR/lib"
SHARED_EXT="so"
[ "$(uname -s)" = "Darwin" ] && SHARED_EXT="dylib"
DREX_SHARED_LIB="$DREX_LIB_DIR/libdrex_lib.$SHARED_EXT"

if [ ! -f "$DREX_SHARED_LIB" ] || [ "${DREX_REBUILD:-0}" = "1" ]; then
    echo "[DREX Bench] Building $DREX_SHARED_LIB..."
    "$ROOT_DIR/build_lib.sh"
fi

PY_EXE="python3"
[ -x "$ROOT_DIR/env/bin/python" ] && PY_EXE="$ROOT_DIR/env/bin/python"

ARGS=()
if [ "$#" -eq 0 ]; then
    ARGS=(--model all)
elif [[ "${1:-}" != -* ]]; then
    ARGS=(--model "$1")
    shift
    ARGS+=("$@")
else
    ARGS=("$@")
fi

export LD_LIBRARY_PATH="$DREX_LIB_DIR:$DREX_BUILD_DIR:${LD_LIBRARY_PATH:-}"
export DYLD_LIBRARY_PATH="$DREX_LIB_DIR:$DREX_BUILD_DIR:${DYLD_LIBRARY_PATH:-}"
exec "$PY_EXE" "$ROOT_DIR/scripts/bench_models.py" \
    "${ARGS[@]}" --lib "$DREX_SHARED_LIB" --profile "$ROOT_DIR/drex_hw_profile.json"
