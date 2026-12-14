#!/usr/bin/env bash
# ============================================================================
# dreX_AI (DREX v4.0) — Linux / Raspberry Pi / macOS Chat & Bench Launcher
#
# Usage:
#   ./chat_linux.sh                         -> Interactive Chat + /bench + /peak + /tune + /models + /hw
#   ./chat_linux.sh --bench                 -> One-shot pre-warmed TTFT + ITL benchmark
#   ./chat_linux.sh --model path/model.gguf -> Launch with a specific model
#   ./chat_linux.sh --hw-gpu --dtype q8_0   -> Select hardware mask & precision
#   ./chat_linux.sh --tune                  -> Re-run exhaustive hardware profiler first
#   ./chat_linux.sh --rebuild               -> Force CMake Release rebuild
# ============================================================================
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

BUILD_DIR="${DREX_BUILD_DIR:-$ROOT_DIR/build}"
PROFILE="$ROOT_DIR/drex_hw_profile.json"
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

CLI_BIN="$BUILD_DIR/drex_cli"

if [[ "$FORCE_TUNE" -eq 1 || ! -f "$PROFILE" ]]; then
    "$ROOT_DIR/profile.sh"
    FORCE_BUILD=1
fi

if [[ "$FORCE_BUILD" -eq 1 || ! -x "$CLI_BIN" ]]; then
    "$ROOT_DIR/build_lib.sh"
fi

echo ""
exec "$CLI_BIN" --mode "$MODE" --profile "$PROFILE" "${EXTRA_ARGS[@]}"
