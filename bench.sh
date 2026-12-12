#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DREX_BUILD_DIR="${DREX_BUILD_DIR:-$ROOT_DIR/build}"

if [ ! -f "$DREX_BUILD_DIR/libdrex_v3.so" ] || [ "${DREX_REBUILD:-0}" = "1" ]; then
    echo "[DREX v3 Bench] Building libdrex_v3.so..."
    "$ROOT_DIR/build.sh" shared
fi

PY_EXE="python3"
[ -x "$ROOT_DIR/env/bin/python" ] && PY_EXE="$ROOT_DIR/env/bin/python"

TARGET="${1:-all}"
export LD_LIBRARY_PATH="$DREX_BUILD_DIR:${LD_LIBRARY_PATH:-}"
exec "$PY_EXE" "$ROOT_DIR/scripts/bench_models.py" \
    --model "$TARGET" --lib "$DREX_BUILD_DIR/libdrex_v3.so" --profile "$ROOT_DIR/drex_hw_profile.json"
