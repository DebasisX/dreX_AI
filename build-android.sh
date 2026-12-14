#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NDK_HOME="${ANDROID_NDK_HOME:-${ANDROID_NDK_ROOT:-}}"
if [ -z "$NDK_HOME" ]; then
    echo "Error: set ANDROID_NDK_HOME (or ANDROID_NDK_ROOT) to your Android NDK directory."
    exit 1
fi

ABI="${ANDROID_ABI:-arm64-v8a}"
API_LEVEL="${ANDROID_PLATFORM:-android-29}"
# Recommended ISAs: neon, neon_dotprod (Snapdragon 855+), neon_i8mm (8 Gen 1+), sve, sve2 (8 Gen 2+/Dimensity 9200+)
DREX_ISA="${DREX_ISA:-neon_dotprod}"
BUILD_DIR="${DREX_BUILD_DIR:-$ROOT_DIR/build-android-$DREX_ISA}"
JOBS="${DREX_JOBS:-$(nproc 2>/dev/null || echo 4)}"
TARGET="${1:-all}"

echo "[DREX v3 Android] NDK: $NDK_HOME | ABI: $ABI | API: $API_LEVEL | ISA: $DREX_ISA | Out: $BUILD_DIR"

cmake -S "$ROOT_DIR" -B "$BUILD_DIR" \
    -DCMAKE_TOOLCHAIN_FILE="$NDK_HOME/build/cmake/android.toolchain.cmake" \
    -DANDROID_ABI="$ABI" \
    -DANDROID_PLATFORM="$API_LEVEL" \
    -DCMAKE_BUILD_TYPE=Release \
    -DDREX_BUILD_SHARED=ON \
    -DDREX_NATIVE_ARCH=OFF \
    -DDREX_LIB_DIR="$BUILD_DIR/lib" \
    -DDREX_ISA="$DREX_ISA"

if [ "$TARGET" = "shared" ]; then
    cmake --build "$BUILD_DIR" -j"$JOBS" --target drex_lib
else
    cmake --build "$BUILD_DIR" -j"$JOBS"
fi

echo "[DREX v4 Android] Done! Push binaries and $BUILD_DIR/lib/libdrex_lib.so to /data/local/tmp/drex via adb."
