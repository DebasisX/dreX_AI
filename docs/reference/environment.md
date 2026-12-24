# Environment variables

Every variable the engine reads, with the code that reads it. Variables used only by the scripts
(`DREX_BUILD_DIR`, `DREX_PROFILE`, `DREX_REPROFILE`, `DREX_REBUILD`, `DREX_JOBS`, `CXX`, ...) are listed in
[scripts/README.md](../../scripts/README.md#settings-environment-variables).

## Runtime behaviour

| Variable | Default | Meaning | Read in |
|---|---|---|---|
| `DREX_TUNE` | `auto` | execution strategy mode when the caller gives none: `auto`, `quick`, `deep`, `offline`, `verify`, `off` | `execution/runtime.cpp` |
| `DREX_CACHE_DIR` | per-user cache folder | where per-model strategies are stored | `tuner/strategy_store.cpp` |
| `DREX_EXPECTED_DECODE_STEPS` | `64` | typical decode steps per request: the decode length strategies are measured with, and part of the stored strategy's key | `execution/runtime.cpp` |
| `DREX_PREPARE` | `on` | `on`: choose weight layouts, pack, read the file and run one hidden request while the model loads; `off`: load faster, and let the first request do what it needs | `execution/runtime.cpp` |
| `DREX_SPECULATE` | `on` | `off`: `generate` never checks guessed tokens (they change the speed, not the output) | `execution/runtime.cpp` |
| `DREX_CPU_LEVEL` | best | all-CPU builds only: start this engine (`amx`, `avx512_bf16`, `avx512_vnni`, `avx512`, `avx2_vnni`, `avx2`) | `starter/module.hpp` |
| `DREX_DTYPE` | from the profile | runtime weight format (`bf16`, `bf16_vnni2`, `f32`, `q8_0`, `q8_vnni4`, `q4_0`, ...) | `profiler/hw_profile.cpp` |
| `DREX_KV_DTYPE` | `bf16` | KV cache precision when the caller asks for BF16: `int8` (`q8`, `q8_0`), `fp8` (`fp8_e4m3`, `e4m3`), `q4_0` (`q4`, `int4`) | `execution/runtime.cpp` |
| `DREX_BATCH_SIZE` | from the profile | batch capacity | `profiler/hw_profile.cpp` |
| `DREX_QUIET_STALE_PROFILE` | unset | set to anything to silence the one-time "profile is stale" warning | `execution/runtime.cpp` |

## Threads and memory

| Variable | Default | Meaning |
|---|---|---|
| `DREX_THREADS` | from the profile (physical cores) | worker count for GEMM and GEMV; also caps user threads |
| `DREX_NO_SLEEP` | from the profile (`1` on desktops) | `1`: workers spin between tokens and park after 200 ms idle; `0`: park much sooner (always `0` on Android) |
| `DREX_PE_RATIO` | measured | E-core speed relative to a P-core (0.05–2.0) for P/E-weighted partitioning |
| `DREX_STEAL_SUBCHUNKS` | measured | work-stealing granularity (1–16) |
| `DREX_GEMV_GRAIN` | measured | rows per GEMV task (1–1024) |
| `DREX_NUMA` | auto | NUMA-aware allocation and local-first stealing (`1`/`0`); also used by `mmap_file.hpp` |

These are read by `HardwareProfile::apply_env_overrides()` in `drex/profiler/hw_profile.cpp`, so they
override the profile for every run. Booleans accept `1`, `true`, `yes`, `on`.

## Kernel parameters (override the probe)

| Variable | Range | Meaning |
|---|---|---|
| `DREX_ISA` | ISA name or `auto` | run-time ISA level (the compiled ISA is set at build time by CMake's `DREX_ISA`) |
| `DREX_PACK_B` | bool | NR-interleaved weight packing at load |
| `DREX_PACK_VNNI` | bool | VNNI-2/4 panel packing when packing |
| `DREX_MR`, `DREX_NR` | 1–8 | GEMM microkernel tile |
| `DREX_GEMV_NR` | 1–16 (1–8 per dtype) | rows per GEMV pass; also pins every per-dtype policy |
| `DREX_UNROLL` | 1–4 | K unroll |
| `DREX_PREFETCH_DIST` | bytes | prefetch distance; also pins every per-dtype GEMV policy |
| `DREX_PREFETCH_HINT` | `t0`, `nta`, other = none | prefetch hint for per-dtype GEMV policies |
| `DREX_MC`, `DREX_NC`, `DREX_KC` | elements | cache blocking tiles |
| `DREX_TILE_BC`, `DREX_PREFILL_TILE_BC` | 8–64 | Flash-GQA key block for decode / prefill |
| `DREX_SPLIT_KV_MIN` | ≥ 64 | context length from which split-KV decode is used |
| `DREX_PREFILL_CHUNK` | ≥ 16 | CPU prefill attention chunk |

Use these to experiment; the probe's measured values are normally better. Kernel variants are tested
against references for every selectable value ([tests/kernels/cpu](../../tests/kernels/cpu/)).

## Accelerators

| Variable | Default | Meaning |
|---|---|---|
| `DREX_CUDA_TUNE_LOG` | unset | log the CUDA per-shape kernel choices (GEMV, split-KV, cuBLAS/cuBLASLt algorithms, FlashAttention tiles) |
| `DREX_OPENCL_ALLOW_CPU` | unset | `1` admits CPU OpenCL devices (e.g. PoCL in CI) |
| `DREX_QNN_ACT` | `fp16` | Hexagon HTP activation precision: `fp16`, `u16`, `fp32` |
| `DREX_NPU_CACHE_DIR` | `<temp>/drex_npu_cache` | compiled QNN contexts (`.qnnbin`) and the OpenVINO model cache |
| `DREX_HAILO_HEF_DIR` | `./hailo_hefs` | compiled Hailo `.hef` tiles (`linear_<N>x<K>.hef`) |
| `CUDA_PATH`, `HIP_PATH`, `ROCM_PATH`, `OPENVINO_DIR` | | where the backends look for their runtimes besides `lib/` and the system paths |
| `ADSP_LIBRARY_PATH` | set by the Android app | where Qualcomm FastRPC finds the HTP skeleton libraries |

## Tests and Python

| Variable | Meaning |
|---|---|
| `DREX_SHARED_LIB` | shared library the Python SDK loads |
| `DREX_TEST_FIXTURES` | fixture folder for the C++ suites (default `tests/fixtures/`) |
| `DREX_E2E_*` | model-runner settings per device profile (`DREX_E2E_DTYPES`, `DREX_E2E_KV`, `DREX_E2E_FORMATS`, `DREX_E2E_MAX_BATCH`, `DREX_E2E_PACK_B`), set by `python/tests/run_all.py` from `tests/devices/profiles.json` |
