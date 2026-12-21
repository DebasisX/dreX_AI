#!/usr/bin/env bash
# Benchmarks through the shared library (builds it on first use; DREX_REBUILD=1 forces a rebuild).
#   scripts/run/bench.sh [python -m python.benchmarks run options]
#       e.g. --model models/m.gguf --engines drex,llamacpp --input-sizes 128,512 --output-sizes 128 --batch-sizes 1,4
#   scripts/run/bench.sh --smoke [model|all] [smoke options]
#       quick per-model check over synthetic families, dtypes and batch sizes (python/benchmarks/smoke.py)
# Reports go to benchmarks/reports/<date>_<host>_<model>/ (see python/benchmarks/README.md).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"
cd "$ROOT_DIR"
drex_ensure_lib

if [ "${1:-}" = "--smoke" ]; then
    shift
    ARGS=(--model all)
    if [ "$#" -gt 0 ] && [[ "$1" != -* ]]; then ARGS=(--model "$1"); shift; fi
    exec "$PY_EXE" -m python.benchmarks.smoke "${ARGS[@]}" "$@" --lib "$DREX_SHARED_LIB_PATH" --profile "$DREX_PROFILE"
fi
exec "$PY_EXE" -m python.benchmarks run --lib "$DREX_SHARED_LIB_PATH" --profile "$DREX_PROFILE" "$@"
