#!/usr/bin/env bash
# Build everything: shared library + CLI (profiling first when needed), then every remaining target
# (drex_probe, drex_serve, test binaries).
#   scripts/build/build.sh [all|probe|shared]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"

case "${1:-all}" in
    probe)  exec "$ROOT_DIR/scripts/build/profile.sh" ;;
    shared) exec "$ROOT_DIR/scripts/build/build_lib.sh" ;;
esac

"$ROOT_DIR/scripts/build/build_lib.sh"
cmake --build "$DREX_BUILD_DIR" -j"$JOBS"
