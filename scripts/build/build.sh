#!/usr/bin/env bash
# Build everything: shared library + CLI (profiling first when needed), then every remaining target
# (drex_probe, drex_serve, test binaries).
#   scripts/build/build.sh [all|probe|shared|portable]
# portable: one folder (build-portable/dist) for every x86-64 CPU with AVX2; needs no profile. DREX_LEVELS="avx512_vnni;avx2" builds fewer levels.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh"

case "${1:-all}" in
    probe)  exec "$ROOT_DIR/scripts/build/profile.sh" ;;
    shared) exec "$ROOT_DIR/scripts/build/build_lib.sh" ;;
    portable)
        DREX_BUILD_DIR="${DREX_PORTABLE_DIR:-$ROOT_DIR/build-portable}"
        drex_cmake_args "DREX Portable"
        cmake -S "$ROOT_DIR" -B "$DREX_BUILD_DIR" "${CMAKE_ARGS[@]}" -DDREX_PORTABLE=ON ${DREX_LEVELS:+"-DDREX_LEVELS=$DREX_LEVELS"}
        cmake --build "$DREX_BUILD_DIR" -j"$JOBS"
        echo "[DREX Portable] Ready: copy the whole folder $DREX_BUILD_DIR/dist"
        exit 0 ;;
esac

"$ROOT_DIR/scripts/build/build_lib.sh"
cmake --build "$DREX_BUILD_DIR" -j"$JOBS"
