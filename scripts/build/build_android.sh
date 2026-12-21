#!/usr/bin/env bash
# Cross-compile for Android with the NDK, or build the release APK with Gradle.
#   scripts/build/build_android.sh [all|shared|apk]
# Needs ANDROID_NDK_HOME (or ANDROID_NDK_ROOT); `apk` also stages Qualcomm QNN libraries when QNN_SDK_ROOT is set.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TARGET="${1:-all}"

if [ "$TARGET" = "apk" ]; then
    if [ -n "${QNN_SDK_ROOT:-}" ] && [ ! -f "$ROOT_DIR/android/app/src/main/jniLibs/arm64-v8a/libQnnHtp.so" ]; then
        mkdir -p "$ROOT_DIR/android/app/src/main/jniLibs/arm64-v8a"
        for f in libQnnHtp.so libQnnSystem.so libQnnHtpPrepare.so libQnnHtpV79Stub.so libQnnHtpV75Stub.so libQnnHtpV73Stub.so; do
            [ -f "$QNN_SDK_ROOT/lib/aarch64-android/$f" ] && cp -f "$QNN_SDK_ROOT/lib/aarch64-android/$f" "$ROOT_DIR/android/app/src/main/jniLibs/arm64-v8a/"
        done
        for pair in v79:libQnnHtpV79Skel.so v75:libQnnHtpV75Skel.so v73:libQnnHtpV73Skel.so; do
            arch="${pair%%:*}"; skel="${pair#*:}"
            [ -f "$QNN_SDK_ROOT/lib/hexagon-$arch/unsigned/$skel" ] && cp -f "$QNN_SDK_ROOT/lib/hexagon-$arch/unsigned/$skel" "$ROOT_DIR/android/app/src/main/jniLibs/arm64-v8a/$skel"
        done
    fi
    echo "[DREX Android] Building release APK via Gradle wrapper..."
    "$ROOT_DIR/android/gradlew" -p "$ROOT_DIR/android" assembleRelease --no-daemon
    cp -f "$ROOT_DIR/android/app/build/outputs/apk/release/app-release.apk" "$ROOT_DIR/dreX_AI.apk"
    echo "[DREX Android] APK ready: $ROOT_DIR/dreX_AI.apk"
    exit 0
fi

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

CMAKE_GEN=()
if command -v ninja >/dev/null 2>&1; then
    CMAKE_GEN=(-G Ninja)
fi

echo "[DREX Android] NDK: $NDK_HOME | ABI: $ABI | API: $API_LEVEL | ISA: $DREX_ISA | Out: $BUILD_DIR"

cmake -S "$ROOT_DIR" -B "$BUILD_DIR" "${CMAKE_GEN[@]}" \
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

echo "[DREX Android] Done! Outputs in $BUILD_DIR"
