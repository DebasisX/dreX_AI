# scripts/lib: shared script settings

`common.sh` is sourced by every shell script, and `common.bat` is called by every Windows script. They
compute the repository root, the build directory (`DREX_BUILD_DIR`), the shared-library path, the profile path
(`DREX_PROFILE`), the job count and the Python interpreter. `common.sh` also provides `drex_cmake_args`
(generator, compiler choice icpx → clang++ → g++, profile file for Auto-ISA) and `drex_ensure_lib`.
Settings table: [scripts/README.md](../README.md#settings-environment-variables).
