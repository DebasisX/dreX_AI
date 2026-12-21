#!/usr/bin/env bash
# Interactive chat with drex_cli (Linux, macOS, Raspberry Pi). Profiles and builds on first use.
#   scripts/run/chat.sh                          interactive chat (+ /bench /peak /tune /models /hw)
#   scripts/run/chat.sh --bench                  one-shot pre-warmed TTFT + ITL benchmark
#   scripts/run/chat.sh --model path/model.gguf  a specific model
#   scripts/run/chat.sh --hw-gpu --dtype q8_0    hardware mask and precision
#   scripts/run/chat.sh --tune                   re-profile the machine first
#   scripts/run/chat.sh --rebuild                force a Release rebuild
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"
cd "$ROOT_DIR"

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

CLI_BIN="$DREX_BUILD_DIR/drex_cli"
if [[ "$FORCE_TUNE" -eq 1 || ! -f "$DREX_PROFILE" ]]; then
    "$ROOT_DIR/scripts/build/profile.sh"
    FORCE_BUILD=1
fi
if [[ "$FORCE_BUILD" -eq 1 || ! -x "$CLI_BIN" ]]; then
    "$ROOT_DIR/scripts/build/build_lib.sh"
fi

echo ""
exec "$CLI_BIN" --mode "$MODE" --profile "$DREX_PROFILE" "${EXTRA_ARGS[@]}"
