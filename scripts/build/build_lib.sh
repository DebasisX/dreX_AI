#!/usr/bin/env bash
# Build the optimized shared library (lib/libdrex_lib.*) and drex_cli. Profiles the machine first when
# there is no profile or generated header yet (DREX_REPROFILE=1 forces a new profile).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"
cd "$ROOT_DIR"

if [ "${DREX_REPROFILE:-0}" = "1" ]; then
    rm -f "$GEN_HDR"
fi
if [ ! -f "$DREX_PROFILE" ] || [ ! -f "$GEN_HDR" ]; then
    "$ROOT_DIR/scripts/build/profile.sh"
fi
drex_cmake_args "DREX BuildLib"

echo "[DREX BuildLib] Building optimized shared library & CLI (ISA=$DREX_ISA)..."
cmake -S "$ROOT_DIR" -B "$DREX_BUILD_DIR" "${CMAKE_ARGS[@]}"
cmake --build "$DREX_BUILD_DIR" -j"$JOBS" --target drex_lib drex_cli

echo ""
echo "[DREX BuildLib] Ready!"
echo "  Shared Library : $DREX_SHARED_LIB_PATH"
echo "  CLI Binary     : $DREX_BUILD_DIR/drex_cli"
echo "  Python SDK     : from python.drex import DrexRuntime, SamplingParams"
