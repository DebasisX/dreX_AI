#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KAI_BUILD_DIR="${KAI_BUILD_DIR:-$ROOT_DIR/build}"

if [ ! -f "$KAI_BUILD_DIR/libkai_v3.so" ] || [ "${KAI_REBUILD:-0}" = "1" ]; then
    echo "[KAI v3 Bench] Building libkai_v3.so..."
    "$ROOT_DIR/build.sh" shared
fi

PY_EXE="python3"
[ -x "$ROOT_DIR/env/bin/python" ] && PY_EXE="$ROOT_DIR/env/bin/python"

TARGET="${1:-all}"
export LD_LIBRARY_PATH="$KAI_BUILD_DIR:${LD_LIBRARY_PATH:-}"
exec "$PY_EXE" "$ROOT_DIR/scripts/bench_models.py" \
    --model "$TARGET" --lib "$KAI_BUILD_DIR/libkai_v3.so" --profile "$ROOT_DIR/kai_hw_profile.json"
