# cmake: build modules

| File | What it does |
|---|---|
| `DrexIsa.cmake` | compiler flags for the selected ISA. With `DREX_ISA=auto` it reads `best_isa` from the profile (`DREX_HW_PROFILE_FILE`) once the generated header exists; otherwise native flags. Also the optimisation flags (`-O3 -ffast-math -fno-finite-math-only`, `-ffinite-math-only` for `drex/models/decoder.cpp`) |
| `DrexSources.cmake` | `drex_engine_sources(<out> <root>)`: the engine's `.cpp` list with per-platform backends. Used by the top-level `CMakeLists.txt` and by `android/app/src/main/cpp/CMakeLists.txt`, so both build the same files |

The version comes from `drex/version.hpp` (read by the top-level `CMakeLists.txt`). Build options:
[docs/building.md](../docs/building.md).
