#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"
DREX_BUILD_DIR="${DREX_BUILD_DIR:-$ROOT_DIR/build}"
DREX_LIB_DIR="$ROOT_DIR/lib"
DREX_ISA="${DREX_ISA:-auto}"
JOBS="${DREX_JOBS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)}"

GEN_HDR="$DREX_BUILD_DIR/generated/drex_compiled_config.hpp"
if [ "${DREX_REPROFILE:-0}" = "1" ]; then
    rm -f "$GEN_HDR"
fi
if [ ! -f "$ROOT_DIR/drex_hw_profile.json" ] || [ ! -f "$GEN_HDR" ]; then
    "$ROOT_DIR/profile.sh"
fi

CMAKE_ARGS=(-DCMAKE_BUILD_TYPE=Release -DDREX_BUILD_SHARED=ON "-DDREX_ISA=$DREX_ISA")
if command -v ninja >/dev/null 2>&1; then
    CMAKE_ARGS+=(-G Ninja)
    if [ -f "$DREX_BUILD_DIR/CMakeCache.txt" ] && ! grep -q "CMAKE_GENERATOR:INTERNAL=Ninja" "$DREX_BUILD_DIR/CMakeCache.txt"; then
        echo "[DREX BuildLib] Switching CMake generator to Ninja; cleaning stale cache..."
        rm -rf "$DREX_BUILD_DIR/CMakeCache.txt" "$DREX_BUILD_DIR/CMakeFiles"
    fi
fi

if [ -z "${CXX:-}" ]; then
    if command -v icpx >/dev/null 2>&1; then
        CMAKE_ARGS+=(-DCMAKE_CXX_COMPILER=icpx)
    elif command -v clang++ >/dev/null 2>&1; then
        CMAKE_ARGS+=(-DCMAKE_CXX_COMPILER=clang++)
    elif command -v g++ >/dev/null 2>&1; then
        CMAKE_ARGS+=(-DCMAKE_CXX_COMPILER=g++)
    fi
fi

echo "[DREX BuildLib] Building optimized shared library & CLI (ISA=$DREX_ISA)..."
cmake -S "$ROOT_DIR" -B "$DREX_BUILD_DIR" "${CMAKE_ARGS[@]}"
cmake --build "$DREX_BUILD_DIR" -j"$JOBS" --target drex_lib drex_cli

SHARED_EXT="so"
[ "$(uname -s)" = "Darwin" ] && SHARED_EXT="dylib"
echo ""
echo "[DREX BuildLib] Ready!"
echo "  Shared Library : $DREX_LIB_DIR/libdrex_lib.$SHARED_EXT"
echo "  CLI Binary     : $DREX_BUILD_DIR/drex_cli"
echo "  Python SDK     : from python.drex import DrexRuntime, SamplingParams"
