#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"
DREX_BUILD_DIR="${DREX_BUILD_DIR:-$ROOT_DIR/build}"
DREX_ISA="${DREX_ISA:-auto}"
JOBS="${DREX_JOBS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)}"

CMAKE_ARGS=(-DCMAKE_BUILD_TYPE=Release -DDREX_BUILD_SHARED=ON "-DDREX_ISA=$DREX_ISA")
if command -v ninja >/dev/null 2>&1; then
    CMAKE_ARGS+=(-G Ninja)
    if [ -f "$DREX_BUILD_DIR/CMakeCache.txt" ] && ! grep -q "CMAKE_GENERATOR:INTERNAL=Ninja" "$DREX_BUILD_DIR/CMakeCache.txt"; then
        echo "[DREX Profile] Switching CMake generator to Ninja; cleaning stale cache..."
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

echo "[DREX Profile] Configuring CMake and building hardware probe..."
cmake -S "$ROOT_DIR" -B "$DREX_BUILD_DIR" "${CMAKE_ARGS[@]}"
cmake --build "$DREX_BUILD_DIR" -j"$JOBS" --target drex_probe

GEN_HDR="$DREX_BUILD_DIR/generated/drex_compiled_config.hpp"
echo "[DREX Profile] Running exhaustive CPU/GPU/NPU + per-dtype roofline probe..."
"$DREX_BUILD_DIR/drex_probe" "$@" --output "$ROOT_DIR/drex_hw_profile.json" --emit-header "$GEN_HDR"

echo "[DREX Profile] Re-configuring CMake with Auto-ISA + generated compile-time headers..."
cmake -S "$ROOT_DIR" -B "$DREX_BUILD_DIR" "${CMAKE_ARGS[@]}"

echo ""
echo "[DREX Profile] Complete!"
echo "  Profile JSON : $ROOT_DIR/drex_hw_profile.json"
echo "  Config Header: $GEN_HDR"
echo "  Next steps   :"
echo "    ./build_lib.sh                          (compile optimized lib/libdrex_lib + CLI)"
echo "    ./bench.sh models/your-model.gguf       (benchmark with --dtype / --hw-*)"
