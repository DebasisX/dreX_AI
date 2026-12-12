#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KAI_BUILD_DIR="${KAI_BUILD_DIR:-$ROOT_DIR/build}"
KAI_ISA="${KAI_ISA:-auto}"
ACTION="${1:-all}"
JOBS="${KAI_JOBS:-$(nproc 2>/dev/null || echo 4)}"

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

echo "[KAI v3 Build] Build dir: $KAI_BUILD_DIR | Target: $ACTION | ISA: $KAI_ISA"
cmake -S "$ROOT_DIR" -B "$KAI_BUILD_DIR" -DCMAKE_BUILD_TYPE=Release \
    -DKAI_BUILD_SHARED=ON -DKAI_ISA="$KAI_ISA" "${CMAKE_COMPILER_ARGS[@]}"

if [ "$ACTION" = "probe" ]; then
    cmake --build "$KAI_BUILD_DIR" -j"$JOBS" --target kai_probe
    "$KAI_BUILD_DIR/kai_probe" --output "$ROOT_DIR/kai_hw_profile.json" \
        --emit-header "$KAI_BUILD_DIR/generated/kai_compiled_config.hpp"
    exit 0
fi

GEN_HDR="$KAI_BUILD_DIR/generated/kai_compiled_config.hpp"
if [ "${KAI_REPROFILE:-0}" = "1" ]; then
    rm -f "$GEN_HDR"
fi
if [ ! -f "$GEN_HDR" ]; then
    echo "[KAI v3 Build] Profiling CPU & emitting compile-time microkernel config..."
    cmake --build "$KAI_BUILD_DIR" -j"$JOBS" --target kai_probe
    PROBE_FLAGS=()
    [ "${KAI_QUICK_PROBE:-0}" = "1" ] && PROBE_FLAGS+=(--quick)
    "$KAI_BUILD_DIR/kai_probe" "${PROBE_FLAGS[@]}" --output "$ROOT_DIR/kai_hw_profile.json" --emit-header "$GEN_HDR"
fi

if [ "$ACTION" = "shared" ]; then
    cmake --build "$KAI_BUILD_DIR" -j"$JOBS" --target kai_v3_shared
    echo "[KAI v3 Build] Shared library ready: $KAI_BUILD_DIR/libkai_v3.so"
    exit 0
fi

cmake --build "$KAI_BUILD_DIR" -j"$JOBS"
echo "[KAI v3 Build] Complete! Binaries & libkai_v3.so are in $KAI_BUILD_DIR"
