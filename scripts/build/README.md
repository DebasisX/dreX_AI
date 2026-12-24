# scripts/build: profile and compile

Part of [scripts/](../README.md). Every script has a `.sh` and a `.bat` version with the same arguments and
reads the shared settings from [`../lib/`](../lib/README.md).

| Script | What it does |
|---|---|
| `profile` | configure CMake, build `drex_probe`, profile the machine (`--quick`, default, `--exhaustive`; other flags go to `drex_probe`), write `drex_hw_profile.json` (`DREX_PROFILE`) and `build/generated/*.hpp`, then configure CMake again so Auto-ISA reads the profile |
| `build_lib` | the shared library in `lib/` and `drex_cli`; runs `profile` first when there is no profile or generated header (or `DREX_REPROFILE=1`) |
| `build` | `all` (default): `build_lib`, then every other target (`drex_probe`, `drex_serve`, tests); `probe`; `shared`; `portable`: one folder, `build-portable/dist`, that runs at full speed on every x86-64 CPU with AVX2 (no profile needed; `DREX_LEVELS` picks fewer CPU levels) |
| `build_android` | `all` / `shared`: NDK cross build of the native library (`ANDROID_NDK_HOME`, `ANDROID_ABI`, `ANDROID_PLATFORM`, `DREX_ISA`, default `neon_dotprod`); `apk`: Gradle build of the app, APK copied to `dreX_AI.apk` |

**Pipeline:** `profile` runs the profiler stage before compilation; the build then compiles every other stage
against its output. See [docs/building.md](../../docs/building.md).
