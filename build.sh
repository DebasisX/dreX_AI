#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DREX_BUILD_DIR="${DREX_BUILD_DIR:-$ROOT_DIR/build}"
DREX_ISA="${DREX_ISA:-auto}"
ACTION="${1:-all}"
JOBS="${DREX_JOBS:-$(nproc 2>/dev/null || echo 4)}"

# Prefer Intel oneAPI icpx if available, else clang++, else g++
CMAKE_COMPILER_ARGS=()
if [ -z "${CXX:-}" ]; then
    if command -v icpx >/dev/null 2>&1; then
        CMAKE_COMPILER_ARGS+=(-DCMAKE_CXX_COMPILER=icpx)
    elif command -v clang++ >/dev/null 2>&1; then
        CMAKE_COMPILER_ARGS+=(-DCMAKE_CXX_COMPILER=clang++)
    elif command -v g++ >/dev/null 2>&1; then
        CMAKE_COMPILER_ARGS+=(-DCMAKE_CXX_COMPILER=g++)
    fi
fi

echo "[DREX v3 Build] Build dir: $DREX_BUILD_DIR | Target: $ACTION | ISA: $DREX_ISA"
cmake -S "$ROOT_DIR" -B "$DREX_BUILD_DIR" -DCMAKE_BUILD_TYPE=Release \
    -DDREX_BUILD_SHARED=ON -DDREX_ISA="$DREX_ISA" "${CMAKE_COMPILER_ARGS[@]}"

if [ "$ACTION" = "probe" ]; then
    cmake --build "$DREX_BUILD_DIR" -j"$JOBS" --target drex_probe
    "$DREX_BUILD_DIR/drex_probe" --output "$ROOT_DIR/drex_hw_profile.json" \
        --emit-header "$DREX_BUILD_DIR/generated/drex_compiled_config.hpp"
    exit 0
fi

GEN_HDR="$DREX_BUILD_DIR/generated/drex_compiled_config.hpp"
if [ "${DREX_REPROFILE:-0}" = "1" ]; then
    rm -f "$GEN_HDR"
fi
if [ ! -f "$GEN_HDR" ]; then
    echo "[DREX v4 Build] Profiling CPU/GPU/NPU & emitting compile-time config..."
    cmake --build "$DREX_BUILD_DIR" -j"$JOBS" --target drex_probe
    PROBE_FLAGS=()
    [ "${DREX_QUICK_PROBE:-0}" = "1" ] && PROBE_FLAGS+=(--quick)
    "$DREX_BUILD_DIR/drex_probe" "${PROBE_FLAGS[@]}" --output "$ROOT_DIR/drex_hw_profile.json" --emit-header "$GEN_HDR"
    # Re-configure CMake so auto-ISA picks up the exact fastest `best_isa` from drex_hw_profile.json!
    cmake -S "$ROOT_DIR" -B "$DREX_BUILD_DIR" -DCMAKE_BUILD_TYPE=Release \
        -DDREX_BUILD_SHARED=ON -DDREX_ISA="$DREX_ISA" "${CMAKE_COMPILER_ARGS[@]}"
fi

DREX_LIB_DIR="$ROOT_DIR/lib"
SHARED_EXT="so"
[ "$(uname -s)" = "Darwin" ] && SHARED_EXT="dylib"

if [ "$ACTION" = "shared" ]; then
    cmake --build "$DREX_BUILD_DIR" -j"$JOBS" --target drex_v3_shared
    echo "[DREX v3 Build] Shared library ready: $DREX_LIB_DIR/libdrex_v3.$SHARED_EXT"
    exit 0
fi

cmake --build "$DREX_BUILD_DIR" -j"$JOBS"
echo "[DREX v3 Build] Complete! Binaries in $DREX_BUILD_DIR and shared library in $DREX_LIB_DIR/libdrex_v3.$SHARED_EXT"
