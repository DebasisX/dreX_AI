# Cross-compile DREX for AArch64 Linux (Android-class / Raspberry Pi / ARM server CPUs) with the GNU toolchain
# (apt install g++-aarch64-linux-gnu qemu-user). Binaries run under `qemu-aarch64 -L /usr/aarch64-linux-gnu`.
# For the Android app itself use scripts/build/build_android.sh (NDK); this toolchain is for the native test binaries.
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)
set(CMAKE_C_COMPILER aarch64-linux-gnu-gcc)
set(CMAKE_CXX_COMPILER aarch64-linux-gnu-g++)
set(CMAKE_FIND_ROOT_PATH /usr/aarch64-linux-gnu)
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_CROSSCOMPILING_EMULATOR "qemu-aarch64;-L;/usr/aarch64-linux-gnu")
