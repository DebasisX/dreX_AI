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
KAI_ISA="${KAI_ISA:-neon_dotprod}"
BUILD_DIR="${KAI_BUILD_DIR:-$ROOT_DIR/build-android-$KAI_ISA}"
JOBS="${KAI_JOBS:-$(nproc 2>/dev/null || echo 4)}"
TARGET="${1:-all}"

echo "[KAI v3 Android] NDK: $NDK_HOME | ABI: $ABI | API: $API_LEVEL | ISA: $KAI_ISA | Out: $BUILD_DIR"

cmake -S "$ROOT_DIR" -B "$BUILD_DIR" \
    -DCMAKE_TOOLCHAIN_FILE="$NDK_HOME/build/cmake/android.toolchain.cmake" \
    -DANDROID_ABI="$ABI" \
    -DANDROID_PLATFORM="$API_LEVEL" \
    -DCMAKE_BUILD_TYPE=Release \
    -DKAI_BUILD_SHARED=ON \
    -DKAI_NATIVE_ARCH=OFF \
    -DKAI_ISA="$KAI_ISA"

if [ "$TARGET" = "shared" ]; then
    cmake --build "$BUILD_DIR" -j"$JOBS" --target kai_v3_shared
else
    cmake --build "$BUILD_DIR" -j"$JOBS"
fi

echo "[KAI v3 Android] Done! Push binaries/libkai_v3.so to /data/local/tmp/kai_v3 via adb."
