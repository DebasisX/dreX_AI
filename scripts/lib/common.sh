#!/usr/bin/env bash
# Shared settings for scripts/*/*.sh. Source it, do not run it:
#   source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"
#
# Environment overrides (all optional):
#   DREX_BUILD_DIR   CMake build directory           (default: <repo>/build)
#   DREX_ISA         CPU ISA, or auto from the profile (default: auto)
#   DREX_JOBS        parallel build jobs             (default: CPU count)
#   DREX_PROFILE     hardware profile JSON           (default: <repo>/drex_hw_profile.json)
#   CXX              C++ compiler (default: icpx, then clang++, then g++)

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DREX_BUILD_DIR="${DREX_BUILD_DIR:-$ROOT_DIR/build}"
DREX_LIB_DIR="$ROOT_DIR/lib"
DREX_ISA="${DREX_ISA:-auto}"
DREX_PROFILE="${DREX_PROFILE:-$ROOT_DIR/drex_hw_profile.json}"
JOBS="${DREX_JOBS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)}"
GEN_HDR="$DREX_BUILD_DIR/generated/drex_compiled_config.hpp"

SHARED_EXT="so"
[ "$(uname -s)" = "Darwin" ] && SHARED_EXT="dylib"
DREX_SHARED_LIB_PATH="$DREX_LIB_DIR/libdrex_lib.$SHARED_EXT"

PY_EXE="python3"
for venv in "$ROOT_DIR/env/bin/python" "$ROOT_DIR/.venv/bin/python"; do
    if [ -x "$venv" ]; then PY_EXE="$venv"; break; fi
done

# drex_cmake_args <tag>: fills CMAKE_ARGS with the Release configuration shared by every build script.
# Picks Ninja when installed (dropping a cache made by another generator) and a C++23 compiler when CXX is unset.
drex_cmake_args() {
    local tag="$1"
    CMAKE_ARGS=(-DCMAKE_BUILD_TYPE=Release -DDREX_BUILD_SHARED=ON "-DDREX_ISA=$DREX_ISA" "-DDREX_HW_PROFILE_FILE=$DREX_PROFILE")
    if command -v ninja >/dev/null 2>&1; then
        CMAKE_ARGS+=(-G Ninja)
        if [ -f "$DREX_BUILD_DIR/CMakeCache.txt" ] && ! grep -q "CMAKE_GENERATOR:INTERNAL=Ninja" "$DREX_BUILD_DIR/CMakeCache.txt"; then
            echo "[$tag] Switching CMake generator to Ninja; cleaning stale cache..."
            rm -rf "$DREX_BUILD_DIR/CMakeCache.txt" "$DREX_BUILD_DIR/CMakeFiles"
        fi
    fi
    if [ -z "${CXX:-}" ]; then
        local c
        for c in icpx clang++ g++; do
            if command -v "$c" >/dev/null 2>&1; then CMAKE_ARGS+=("-DCMAKE_CXX_COMPILER=$c"); break; fi
        done
    fi
}

# drex_ensure_lib: builds the shared library when it is missing or DREX_REBUILD=1.
drex_ensure_lib() {
    if [ ! -f "$DREX_SHARED_LIB_PATH" ] || [ "${DREX_REBUILD:-0}" = "1" ]; then
        "$ROOT_DIR/scripts/build/build_lib.sh"
    fi
    export LD_LIBRARY_PATH="$DREX_LIB_DIR:$DREX_BUILD_DIR:${LD_LIBRARY_PATH:-}"
    export DYLD_LIBRARY_PATH="$DREX_LIB_DIR:$DREX_BUILD_DIR:${DYLD_LIBRARY_PATH:-}"
    export DREX_SHARED_LIB="$DREX_SHARED_LIB_PATH"
}
