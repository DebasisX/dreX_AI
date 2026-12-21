#!/usr/bin/env bash
# OpenAI-compatible HTTP server (drex_serve). Builds it on first use.
#   scripts/run/serve.sh --model path/model.gguf [--host 0.0.0.0] [--port 8000]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"
cd "$ROOT_DIR"

SERVE_BIN="$DREX_BUILD_DIR/drex_serve"
if [ ! -x "$SERVE_BIN" ] || [ "${DREX_REBUILD:-0}" = "1" ]; then
    "$ROOT_DIR/scripts/build/build_lib.sh"
    cmake --build "$DREX_BUILD_DIR" -j"$JOBS" --target drex_serve
fi
exec "$SERVE_BIN" --profile "$DREX_PROFILE" "$@"
