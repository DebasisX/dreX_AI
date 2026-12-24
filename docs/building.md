# Building

The scripts in `scripts/build/` cover the usual cases ([getting-started.md](getting-started.md)). This page
explains what they do, the CMake options underneath, and the per-platform details.

## How a build is specialised to the machine

1. **Profile** (`scripts/build/profile`): configure CMake, build `drex_probe`, run it. It writes
   `drex_hw_profile.json` (or the file in `DREX_PROFILE`) and `build/generated/drex_compiled_config.hpp` +
   `drex_compiled_accel_config.hpp`.
2. **Configure again**: with `DREX_ISA=auto` (the default), [`cmake/DrexIsa.cmake`](../cmake/DrexIsa.cmake)
   reads `best_isa` from the profile named by `DREX_HW_PROFILE_FILE` and picks the `-m`/`-march` flags. It
   does this only when both the profile and the generated header exist, and never when cross-compiling.
   Otherwise it falls back to `-march=native` (or `armv8-a` on ARM without a profile).
3. **Build**: `drex/profiler/compiled_config.hpp` includes the generated header, so tile sizes, unroll
   factors and thresholds are compile-time constants.

The details (what the probe measures, the schema, the generated constants) are in
[drex/profiler](../drex/profiler/README.md). A binary built this way is tuned for one machine; rebuild after
profiling a different one. The Android app reads the JSON profile at run time instead.

## CMake options

| Option | Default | Meaning |
|---|---|---|
| `DREX_ISA` | `auto` | ISA for the compiler flags: `auto`, `amx`, `avx512_bf16`, `avx512_vnni`, `avx512`, `avx2_vnni`, `avx2`, `amd`, `neon`, `neon_dotprod`, `neon_i8mm`, `sve`, `sve2` |
| `DREX_HW_PROFILE_FILE` | `<repo>/drex_hw_profile.json` | profile read by Auto-ISA (the scripts pass `DREX_PROFILE`) |
| `DREX_BUILD_SHARED` | `ON` | `lib/drex_lib.dll` / `lib/libdrex_lib.so` / `lib/libdrex_lib.dylib` with the C ABI |
| `DREX_BUILD_TOOLS` | `ON` | `drex_probe`, `drex_cli`, `drex_serve` |
| `DREX_BUILD_TESTS` | `ON` | the stage suites in `tests/` and the Python SDK test |
| `DREX_NATIVE_ARCH` | `ON` | `-march=native` / `/QxHost` when no specific ISA applies |
| `DREX_CPU_LEVEL` | empty | compile everything for exactly this level (`amx`, `avx512_bf16`, `avx512_vnni`, `avx512`, `avx2_vnni`, `avx2`), whatever machine compiles; overrides `DREX_ISA` |
| `DREX_PORTABLE` | `OFF` | one folder for every x86-64 CPU (below) |
| `DREX_LEVELS` | all | the levels an all-CPU build contains |
| `DREX_ENABLE_OPENMP` | `OFF` | optional OpenMP fallback |

C++23 is required (C++26 with Intel `icpx`). GCC 13+, Clang 19+ (with libstdc++ 13, Clang 18 lacks
`std::expected`), MSVC 2022 and Intel oneAPI `icx`/`icpx` are tested. The build type defaults to Release.

Optional SDKs are picked up when present: HailoRT headers
(`DREX_HAS_HAILORT`), the Qualcomm QAIRT SDK for Android (`DREX_QNN_SDK_ROOT`, see [android.md](android.md)).
Every GPU/NPU runtime (CUDA, ROCm, OpenCL, Vulkan, DirectML, OpenVINO, QNN) is otherwise loaded at run time
with `dlopen`/`LoadLibrary`, so no SDK is needed to build them.

## One folder for every CPU

An ordinary build is for the machine that compiles it. To copy drex to other machines:

```bash
scripts/build/build.sh portable        # Windows: scripts\build\build.bat portable
```

Every CI run on GitHub keeps this folder for Windows as the download `drex-windows-x64` for 14 days (sign-in needed).

`build-portable/dist` then holds small starters (`drex_cli`, `drex_serve`, ...), `drex_lib` for C and Python, and one engine per CPU level.
A starter loads the best engine its CPU runs. Copy the whole folder; it needs no C++ runtime and no other files. On Linux the target
needs a glibc at least as new as the one it was built with, so build on the oldest system you want to support. Six engines take about 70 MB and
compile six times as long as one; `DREX_LEVELS="avx512_vnni;avx2_vnni;avx2"` picks fewer. Even `DREX_LEVELS=avx2` alone (12 MB) is close:
the kernels for prompts and packed weights are chosen at run time in every engine, and on a Xeon with AMX it reached 94-106% of the native
build with Q8_0, Q4_K_M and F16 weights. cl.exe builds two levels (`avx512`, `avx2`).

`DREX_CPU_LEVEL=avx2` in the environment asks for a lower level, to compare or to look for a problem. The speed is that of an ordinary
build; what an ordinary build has in addition are the results of `drex_probe`, which `drex_probe --output drex_hw_profile.json` in the
folder you start from adds here too.

## Outputs

| Output | Where |
|---|---|
| shared library | `lib/` (one canonical location; CUDA's NVRTC/cuBLAS and OpenVINO are staged next to it by setup) |
| `drex_probe`, `drex_cli`, `drex_serve` | the build directory (`build/` unless `DREX_BUILD_DIR` is set) |
| test binaries | `build/tests/<stage>/drex_test_<stage>` |
| generated headers | `build/generated/` |

Source files are listed once, in [`cmake/DrexSources.cmake`](../cmake/DrexSources.cmake), for both the
desktop build and the Android app. Compiler flags live in [`cmake/DrexIsa.cmake`](../cmake/DrexIsa.cmake):
`-O3 -ffast-math -fno-finite-math-only` everywhere, and `-ffinite-math-only` for `drex/models/decoder.cpp`
only (the planner, cache parser and tests keep their finite checks).

## Manual build

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --target drex_probe
build/drex_probe --output drex_hw_profile.json --emit-header build/generated/drex_compiled_config.hpp
cmake -S . -B build -DDREX_HW_PROFILE_FILE=$PWD/drex_hw_profile.json     # Auto-ISA now reads the profile
cmake --build build
```

Pin an ISA instead of profiling: `cmake -S . -B build -DDREX_ISA=avx512_bf16`, or with the scripts
`DREX_ISA=avx512_bf16 scripts/build/build.sh`.

## Windows

```bat
scripts\build\profile.bat
scripts\build\build_lib.bat
scripts\build\build.bat all
```

The scripts call `scripts\setup\windows\win_env.bat`, which finds MSVC, oneAPI, CMake, Ninja and the SDKs.
They stop with exit code 1 when a step fails. `LNK1104: cannot open file 'libircmt.lib'` means the oneAPI
library paths were not loaded: build through the scripts. With MinGW, DirectML compiles to a stub.
DirectML, OpenCL, Vulkan and CUDA are discovered at run time with no extra install.

## macOS (Apple Silicon)

```bash
scripts/build/profile.sh && scripts/build/build_lib.sh
```

CMake compiles `drex/kernels/gpu/metal/metal_backend.mm` and links Metal and Foundation. The probe reports
`neon_i8mm` and the Metal UMA GPU; the build uses `-march=armv8.6-a+dotprod+i8mm+bf16`.

## Linux (x86_64 and ARM64)

```bash
sudo apt install -y build-essential cmake ninja-build libvulkan1 mesa-vulkan-drivers ocl-icd-libopencl1
scripts/build/profile.sh && scripts/build/build_lib.sh
DREX_ISA=amx scripts/build/build.sh         # pin an ISA (amx, avx512_bf16, sve2, ...)
```

Cross-compile for AArch64 (the CI does this):

```bash
cmake -S . -B build-arm64 -DCMAKE_TOOLCHAIN_FILE=tests/devices/toolchain-aarch64-linux-gnu.cmake -DDREX_ISA=neon_dotprod
cmake --build build-arm64
```

## Raspberry Pi 4 / 5 and Hailo

```bash
sudo apt install -y git cmake g++ mesa-vulkan-drivers libvulkan1
scripts/build/profile.sh && scripts/build/build_lib.sh
```

The probe selects `neon_dotprod` on a Pi 5 (Cortex-A76, `-march=armv8.2-a+dotprod+fp16`) and `neon` on a
Pi 4 (Cortex-A72). The Mesa `v3dv` Vulkan driver is discovered and profiled.

For a Hailo-8 / 8L / 10H AI HAT+:

1. `sudo apt install -y hailo-all && sudo reboot`; check `/dev/hailo0` (`hailortcli fw-control identify`).
2. Rebuild with a new profile: `DREX_REPROFILE=1 scripts/build/build_lib.sh`. CMake logs
   `[DREX Hailo NPU] Found HailoRT SDK`.
3. Compile `.hef` tiles on a host with the Hailo Dataflow Compiler:
   `python3 scripts/tools/hailo_export_linear_hef.py --weights shard.npy --out-dir hailo_hefs --hw-arch hailo8l`.
4. Run with `DREX_HAILO_HEF_DIR=/path/to/hailo_hefs`. Layers without a tile run on the CPU and GPU.

## Android

`scripts/build/build_android.sh all|shared|apk` (or `.bat`): `all`/`shared` cross-compile with the NDK
(ABI `arm64-v8a`, API 29, default ISA `neon_dotprod`, build directory `build-android-<isa>`); `apk` builds
the app with the bundled Gradle wrapper and copies `dreX_AI.apk` to the repository root. Details and the
QNN HTP setup: [android.md](android.md).

Which ISA for a phone:

| `DREX_ISA` | Use for |
|---|---|
| `neon_dotprod` | broadest: ARMv8.2+ phones |
| `neon_i8mm` | ARMv8.6+ (Snapdragon 8 Gen 1+ / 8 Elite, Dimensity 9000+, Tensor G2+); used by the app |
| `sve2` | ARMv9 chips that implement SVE2. Snapdragon 8 Elite does **not**: `SIGILL` |
