# scripts: machine setup, build, run, code generation

Every workflow has a `.sh` (Linux, macOS, Raspberry Pi, WSL) and a `.bat` (Windows) version with the same
arguments. Run them from anywhere; they find the repository root themselves.

```
setup/    machine_setup          install toolchains/SDKs, profile, build everything, run ctest
            windows/             win_env.bat (find MSVC/oneAPI/CMake/Ninja/SDKs), persist_win_env.ps1, install_qnn_libs.bat
build/    profile                stage 1: build drex_probe, profile this machine, re-configure CMake with the profile
          build_lib              shared library (lib/libdrex_lib.*) + drex_cli; profiles first when needed
          build                  everything (library, CLI, probe, server, tests)        [all|probe|shared]
          build_android          NDK cross build or Gradle APK                         [all|shared|apk]
run/      chat                   interactive chat (drex_cli)                           [--bench --tune --rebuild ...]
          serve                  OpenAI-compatible HTTP server (drex_serve)            --model m.gguf [--port 8000]
          bench                  benchmark harness -> benchmarks/reports/              [python.benchmarks options | --smoke]
          test                   build + ctest                                         [ctest options | --full]
codegen/  compile_vulkan_shaders.py   GLSL -> SPIR-V -> drex/kernels/gpu/vulkan/vulkan_spirv.hpp
          gen_iq_grids.py             IQ quantization grids -> drex/kernels/cpu/iq_grids_ext.hpp
          gen_unicode_tables.py       Unicode category tables -> drex/loader/tokenizer/unicode_tables.hpp
tools/    check_repo.py          repository checks run in CI (READMEs, links, stale paths, stage layering, guide)
          layering.json          allowed include dependencies between drex/ stages
          build_guide.py         regenerates docs/guide.md from docs/ and the folder READMEs
          hailo_export_linear_hef.py  compile Hailo .hef tiles for the Hailo-8 backend
lib/      common.sh / common.bat shared settings sourced by every script
```

## Typical first run

```bash
scripts/setup/machine_setup.sh          # or: scripts/setup/machine_setup.bat
scripts/run/chat.sh --model models/qwen2.5-0.5b-instruct-q4_0.gguf
```

Or step by step: `scripts/build/profile.sh` → `scripts/build/build_lib.sh` → `scripts/run/chat.sh`.

## Settings (environment variables)

| Variable | Default | Used by |
|---|---|---|
| `DREX_BUILD_DIR` | `<repo>/build` (`build-android-<isa>` for Android) | all build/run scripts |
| `DREX_PROFILE` | `<repo>/drex_hw_profile.json` | profile, build_lib (Auto-ISA), chat, serve, bench |
| `DREX_ISA` | `auto` (from the profile); `neon_dotprod` for Android | build scripts |
| `DREX_JOBS` | CPU count | shell build scripts |
| `DREX_REPROFILE=1` | | build_lib: profile again before building |
| `DREX_REBUILD=1` | | bench, serve: rebuild first |
| `CXX` | icpx, then clang++, then g++ | shell build scripts (clang needs version 19 or newer with libstdc++ for `std::expected`) |
| `ANDROID_NDK_HOME`, `ANDROID_ABI`, `ANDROID_PLATFORM`, `QNN_SDK_ROOT` | | build_android |

The engine's own runtime variables (`DREX_TUNE`, `DREX_DTYPE`, `DREX_KV_DTYPE`, ...) are listed in
[docs/reference/environment.md](../docs/reference/environment.md).

## How the scripts fit the pipeline

`profile` runs the **profiler** stage ahead of compilation: `drex_probe` measures the machine and writes
`drex_hw_profile.json` and `build/generated/drex_compiled_config.hpp`. CMake then picks the ISA from the
profile (`cmake/DrexIsa.cmake`) and compiles the planner, models and kernels against the generated constants.
That is why `build_lib` profiles first on a new machine. `chat`, `serve` and `bench` run the **execution**
stage through `drex_cli`, `drex_serve` and the shared library.

## Adding a script

Put it in the folder for its workflow, source `lib/common.sh` (or call `lib\common.bat`) for the paths,
and write both versions when it is a user workflow. List it in this README. CI runs `bash -n` on every
`.sh` file and `scripts/tools/check_repo.py`.
