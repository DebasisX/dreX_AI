#!/usr/bin/env bash
# Run the tests.
#   scripts/run/test.sh                 build everything, then ctest (all labels; GPU/NPU suites skip without hardware)
#   scripts/run/test.sh -L planner      ctest options pass through (labels: core, models, hardware, device, python, <stage>)
#   scripts/run/test.sh --full [opts]   python/tests/run_all.py: fixtures + every device profile + tests/results/REPORT.md
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"
cd "$ROOT_DIR"

if [ "${1:-}" = "--full" ]; then
    shift
    exec "$PY_EXE" python/tests/run_all.py "$@"
fi
"$ROOT_DIR/scripts/build/build.sh"
exec ctest --test-dir "$DREX_BUILD_DIR" --output-on-failure "$@"
