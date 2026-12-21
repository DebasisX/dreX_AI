#!/usr/bin/env bash
# Stage 1 of the pipeline: build drex_probe, profile this machine, and re-configure CMake so the
# build compiles against the measured profile (Auto-ISA + generated compile-time headers).
#   scripts/build/profile.sh [drex_probe options, e.g. --quick]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"
cd "$ROOT_DIR"
drex_cmake_args "DREX Profile"

echo "[DREX Profile] Configuring CMake and building hardware probe..."
cmake -S "$ROOT_DIR" -B "$DREX_BUILD_DIR" "${CMAKE_ARGS[@]}"
cmake --build "$DREX_BUILD_DIR" -j"$JOBS" --target drex_probe

echo "[DREX Profile] Running exhaustive CPU/GPU/NPU + per-dtype roofline probe..."
"$DREX_BUILD_DIR/drex_probe" "$@" --output "$DREX_PROFILE" --emit-header "$GEN_HDR"

echo "[DREX Profile] Re-configuring CMake with Auto-ISA + generated compile-time headers..."
cmake -S "$ROOT_DIR" -B "$DREX_BUILD_DIR" "${CMAKE_ARGS[@]}"

echo ""
echo "[DREX Profile] Complete!"
echo "  Profile JSON : $DREX_PROFILE"
echo "  Config Header: $GEN_HDR"
echo "  Next steps   :"
echo "    scripts/build/build_lib.sh              (optimized lib/libdrex_lib + CLI)"
echo "    scripts/run/chat.sh                     (interactive chat)"
