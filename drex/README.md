# drex/: the engine

All engine code: headers and sources live together, one folder per pipeline stage. Include paths start at the
repository root: `#include "drex/<stage>/<file>.hpp"`.

```
                    ┌────────────── build time ──────────────┐   ┌──────────── load time ────────────┐   ┌───── per token ─────┐
 machine ──► profiler ──► drex_hw_profile.json + compiled headers ──► tuner ──► planner ──► models ──► kernels/{cpu,gpu,npu} ──► execution
              (probe)       (CMake picks ISA, constexpr tiles)        (per-model    (placement,   (decoder,    (SIMD/AMX/NEON, CUDA,      (runtime, batching,
                                                                       strategy)     roofline)     layers)      ROCm, Vulkan, NPUs)        paged KV, C ABI)
```

| Stage | Folder | Role |
|---|---|---|
| common | [`common/`](common/README.md) | foundation: `bf16`, `Result<T>`, aligned/NUMA memory, thread pool, JSON, mmap |
| profiler | [`profiler/`](profiler/README.md) | measure the machine once: `HardwareProfile`, roofline ceilings, compiled config |
| tuner | [`tuner/`](tuner/README.md) | probe sweeps (autotuner) and the per-model execution strategy search |
| planner | [`planner/`](planner/README.md) | per-op plans (threads, tiles), CPU/GPU/NPU split, online calibration |
| loader | [`loader/`](loader/README.md) | GGUF and safetensors (zero-copy mmap), tokenizers, images |
| models | [`models/`](models/README.md) | model config, the universal decoder, Qwen-Image, building-block layers |
| kernels | [`kernels/`](kernels/README.md) | compute: [`cpu/`](kernels/cpu/README.md), [`gpu/`](kernels/gpu/README.md) (CUDA, ROCm, OpenCL, Vulkan, Metal), [`npu/`](kernels/npu/README.md) (QNN HTP, DirectML, OpenVINO, Hailo) |
| hal | [`hal/`](hal/README.md) | device interface the GPU/NPU kernels implement: backends, buffers, resident engines |
| execution | [`execution/`](execution/README.md) | `DrexRuntime`, dispatcher, continuous batching, paged KV cache, C ABI |

`version.hpp` holds the release version (CMake reads it; `drex_version()` returns it).

## Dependency rules

The stages form the pipeline above; most dependencies point from a stage to earlier ones (`common` is used by
all). The include graph is checked in CI: `scripts/tools/check_repo.py` fails when a file adds an include edge
between two stages that [`scripts/tools/layering.json`](../scripts/tools/layering.json) does not list. Today's
graph and the edges that are still to be removed are in [docs/architecture.md](../docs/architecture.md).

## Where to add things

| To add | Start in | Guide |
|---|---|---|
| a model architecture | `models/model_config.hpp`, `models/decoder.cpp` | [docs/extending/add-model.md](../docs/extending/add-model.md) |
| a CPU kernel or ISA | `kernels/cpu/` | [docs/extending/add-cpu-kernel.md](../docs/extending/add-cpu-kernel.md) |
| a GPU or NPU backend | `kernels/gpu/<api>/` or `kernels/npu/<api>/`, `hal/backend.hpp` | [docs/extending/add-gpu-npu-backend.md](../docs/extending/add-gpu-npu-backend.md) |
| a weight format | `common/weight_format.hpp`, `kernels/cpu/quant_weights.hpp`, `loader/gguf.hpp` | [docs/extending/add-weight-format.md](../docs/extending/add-weight-format.md) |
| a C ABI function | `execution/c_api.h`, `execution/runtime.cpp` | [docs/extending/add-c-api.md](../docs/extending/add-c-api.md) |

A new source file (`.cpp`) goes into [`cmake/DrexSources.cmake`](../cmake/DrexSources.cmake), which the desktop
build and the Android app share.
