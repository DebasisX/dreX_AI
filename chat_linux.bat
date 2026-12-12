#!/usr/bin/env bash
# ============================================================================
# dreX_AI (DREX v4.0) — Linux / Raspberry Pi / macOS One-Click Chat & Bench Launcher
# Works identically via:  ./chat_linux.sh   OR   bash chat_linux.bat
#
# Usage:
#   ./chat_linux.bat                         -> Interactive Chat + /bench + /peak + /tune + /models
#   ./chat_linux.bat --bench                 -> One-shot pre-warmed TTFT + ITL benchmark
#   ./chat_linux.bat --model path/model.gguf -> Launch with a specific model
#   ./chat_linux.bat --tune                  -> Re-run hardware profiler (CPU+GPU+NPU) first
#   ./chat_linux.bat --rebuild               -> Force CMake Release rebuild
# ============================================================================
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

BUILD_DIR="${DREX_BUILD_DIR:-$ROOT_DIR/build}"
PROFILE="$ROOT_DIR/drex_hw_profile.json"
JOBS="${DREX_JOBS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)}"

MODE="chat"
FORCE_BUILD=0
FORCE_TUNE=0
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --bench)   MODE="bench"; shift ;;
        --rebuild) FORCE_BUILD=1; shift ;;
        --tune)    FORCE_TUNE=1; shift ;;
        *)         EXTRA_ARGS+=("$1"); shift ;;
    esac
done

PROBE_BIN="$BUILD_DIR/drex_probe"
CLI_BIN="$BUILD_DIR/drex_cli"

if [[ ! -x "$CLI_BIN" || ! -x "$PROBE_BIN" ]]; then
    FORCE_BUILD=1
fi

if [[ "$FORCE_BUILD" -eq 1 ]]; then
    echo "[dreX_AI] Configuring and building DREX v4.0 CLI & Profiler (Release, Auto-ISA)..."
    CMAKE_COMPILER_ARGS=()
    if [[ -z "${CXX:-}" ]]; then
        if command -v icpx >/dev/null 2>&1; then
            CMAKE_COMPILER_ARGS+=(-DCMAKE_CXX_COMPILER=icpx)
        elif command -v clang++ >/dev/null 2>&1; then
            CMAKE_COMPILER_ARGS+=(-DCMAKE_CXX_COMPILER=clang++)
        elif command -v g++ >/dev/null 2>&1; then
            CMAKE_COMPILER_ARGS+=(-DCMAKE_CXX_COMPILER=g++)
        fi
    fi
    cmake -S "$ROOT_DIR" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release \
        -DDREX_ISA="${DREX_ISA:-auto}" "${CMAKE_COMPILER_ARGS[@]}"
    cmake --build "$BUILD_DIR" -j"$JOBS" --target drex_probe drex_cli
fi

if [[ ! -f "$PROFILE" ]]; then
    FORCE_TUNE=1
fi

if [[ "$FORCE_TUNE" -eq 1 ]]; then
    echo "[dreX_AI] Profiling CPU + GPU + NPU hardware (drex_probe)..."
    mkdir -p "$BUILD_DIR/generated"
    "$PROBE_BIN" --output "$PROFILE" --emit-header "$BUILD_DIR/generated/drex_compiled_config.hpp" || true
    echo "[dreX_AI] Re-building CLI with Auto-ISA + compiled hardware profile..."
    cmake -S "$ROOT_DIR" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release -DDREX_ISA="${DREX_ISA:-auto}" >/dev/null
    cmake --build "$BUILD_DIR" -j"$JOBS" --target drex_cli
fi

echo ""
exec "$CLI_BIN" --mode "$MODE" --profile "$PROFILE" "${EXTRA_ARGS[@]}"
