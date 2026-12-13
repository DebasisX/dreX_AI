#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DREX_BUILD_DIR="${DREX_BUILD_DIR:-$ROOT_DIR/build}"
JOBS="${DREX_JOBS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)}"
ACTION="${1:-all}"

if [ "$ACTION" = "probe" ]; then
    exec "$ROOT_DIR/profile.sh"
fi
if [ "$ACTION" = "shared" ]; then
    exec "$ROOT_DIR/build_lib.sh"
fi

"$ROOT_DIR/build_lib.sh"
cmake --build "$DREX_BUILD_DIR" -j"$JOBS"
