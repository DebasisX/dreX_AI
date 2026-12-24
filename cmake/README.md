# cmake: build modules

| File | What it does |
|---|---|
| `DrexIsa.cmake` | compiler flags for the selected ISA. With `DREX_ISA=auto` it reads `best_isa` from the profile (`DREX_HW_PROFILE_FILE`) once the generated header exists; otherwise native flags. Also the optimisation flags (`-O3 -ffast-math -fno-finite-math-only`, `-ffinite-math-only` for `drex/models/decoder.cpp`) |
| `DrexLevels.cmake` | `drex_level_flags(<level> <out>)`: compiler flags of the CPU levels (`amx` ... `avx2`), independent of the machine that compiles. Used by all-CPU builds and by `-DDREX_CPU_LEVEL=<level>` |
| `DrexPortable.cmake` | `-DDREX_PORTABLE=ON`: one folder for every x86-64 CPU, see [`drex/starter`](../drex/starter/README.md) |
| `DrexSources.cmake` | `drex_engine_sources(<out> <root>)`: the engine's `.cpp` list with per-platform backends. Used by the top-level `CMakeLists.txt` and by `android/app/src/main/cpp/CMakeLists.txt`, so both build the same files |

The version comes from `drex/version.hpp` (read by the top-level `CMakeLists.txt`). Build options:
[docs/building.md](../docs/building.md).
