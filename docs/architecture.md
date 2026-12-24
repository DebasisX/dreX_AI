# Architecture

DREX is a C++23 inference engine whose decisions come from measurements: it profiles the machine before
it is compiled, it searches an execution strategy per model when the model is first loaded, and it splits
work across CPU, GPU and NPU from measured rooflines. This page shows how the pieces fit together. Each
stage folder's README documents its files, dependencies and extension points.

## The pipeline

```
 machine ─► profiler ─► drex_hw_profile.json ─► CMake (ISA flags, constexpr tiles) ─► binary
                         + generated headers
 model file ─► loader ─► models (config, decoder, layers) ─► tuner (per-model strategy, stored) ─► planner
                                                                                                    │
 tokens ◄─ execution (runtime, batching, paged KV, C ABI) ◄─ kernels/{cpu,gpu,npu} via hal ◄────────┘
```

| # | Stage | Folder | When it runs | Produces |
|---|---|---|---|---|
| 1 | profiler | [drex/profiler](../drex/profiler/README.md) | once per machine (`scripts/build/profile`), before compiling | `drex_hw_profile.json` (schema v7), `drex_compiled_config.hpp`, `drex_compiled_accel_config.hpp` |
| 2 | tuner | [drex/tuner](../drex/tuner/README.md) | probe sweeps inside `drex_probe`; strategy search at first model load | per-dtype kernel policies; a stored per-model strategy (placement, kernels, LM head) |
| 3 | planner | [drex/planner](../drex/planner/README.md) | at load and per step | per-op plans (threads, tiles), CPU/GPU/NPU row splits, re-balancing from measured times |
| 4 | models | [drex/models](../drex/models/README.md) | at load: build layers; per token: run them | the forward pass of every supported architecture |
| 5 | kernels | [drex/kernels](../drex/kernels/README.md) | per op | CPU SIMD/AMX/NEON/SVE kernels; CUDA, ROCm, OpenCL, Vulkan, Metal, QNN HTP, DirectML, OpenVINO, Hailo backends |
| 6 | execution | [drex/execution](../drex/execution/README.md) | per request | `DrexRuntime`, the multi-device dispatcher, continuous batching, paged KV cache, the C ABI |

Supporting folders: [drex/common](../drex/common/README.md) (types, errors, memory, thread pool),
[drex/loader](../drex/loader/README.md) (GGUF/safetensors mmap, tokenizers, images) and
[drex/hal](../drex/hal/README.md) (the device interface every GPU/NPU backend implements).

## Repository layout

```
drex/          the engine, one folder per stage (above)            -> drex/README.md
tools/         drex_probe, drex_cli, drex_serve                      -> tools/README.md
tests/         C++ suites mirroring drex/                            -> tests/README.md
python/        drex/ (SDK), models/ (validation, conversion), tests/, benchmarks/ (harness + LaTeX/PDF)
scripts/       setup/, build/, run/, codegen/, tools/ (repo checks), lib/ (shared settings)
benchmarks/    profiles/ (archived machine profiles), reports/ (one folder per campaign)
cmake/         DrexIsa.cmake (Auto-ISA flags), DrexSources.cmake (source list shared with Android)
android/       Jetpack Compose app + JNI bridge                     -> docs/android.md
docs/          this documentation                                    -> docs/README.md
```

## Life of a request

**Build time.** `drex_probe` measures compute, bandwidth, latency and contention for the CPU and every
accelerator it can open, sweeps kernel parameters per weight format and writes the profile.
`cmake/DrexIsa.cmake` reads `best_isa` from it and picks the compiler flags; the generated headers turn tile
sizes and thresholds into `constexpr` values. Details: [drex/profiler](../drex/profiler/README.md).

**Load time.** `DrexRuntime` ([drex/execution](../drex/execution/README.md)) loads the profile (or probes
live), builds the `RuntimePlanner` and the `ThreadPool`, and discovers backends through `BackendRegistry`.
The loader memory-maps the GGUF or safetensors file; `ModelConfig` maps the architecture; the decoder wraps
each tensor in a `QuantLinearWeight`, converting and packing it for the target dtype. The
`HeterogeneousPlanner` places layers (`GpuResidentFull`, `NpuResidentFull`, `TieredGpuNpuCpu`, CPU-only).
Then the `StrategyManager` loads this model's stored strategy, or measures candidates within the startup
budget (`--tune`).

**Per token.** `prefill` runs the prompt as one GEMM pass per layer; `decode_next` runs one GEMV pass per
token and reads the KV cache. `prefill_batch`/`decode_batch` run B sequences with M = B so each weight read is
reused B times; `drex_serve` adds continuous batching over the paged KV cache. Resident GPU/NPU engines keep
the whole forward pass on the device. The `OnlineCalibrator` compares predicted and measured times and
re-balances CPU/GPU/NPU splits within a few steps.

The full walk-through with every class and method is in [drex/execution](../drex/execution/README.md)
(startup and generation) and [drex/models](../drex/models/README.md) (inside one layer, speculative decoding,
batching).

## Stage dependencies

The include graph between stages is checked in CI by `scripts/tools/check_repo.py`. A new edge between
two stages fails the check until it is added, with a reason, to
[scripts/tools/layering.json](../scripts/tools/layering.json). Today's edges (`python3
scripts/tools/check_repo.py --list-edges` prints them with counts):

| From | Includes |
|---|---|
| common | profiler |
| profiler | common, hal |
| tuner | common, profiler, planner, kernels/cpu, models, hal, execution |
| planner | common, profiler, kernels/cpu, hal |
| loader | common |
| models | common, profiler, tuner, planner, loader, kernels/cpu, hal, execution |
| kernels/cpu | common, profiler, planner, loader |
| kernels/gpu | hal |
| kernels/npu | hal, kernels/cpu, models, planner, execution |
| hal | common, kernels/cpu, models |
| execution | common, profiler, tuner, planner, loader, models, kernels/cpu, hal |

Most edges point from a stage to earlier ones. These point the other way and are the next clean-up
(each needs a small code change, so v5.0 left them as they were):

| Edge | Why it exists | Planned fix |
|---|---|---|
| common → profiler | the thread pool and mmap helpers read the hardware profile and compiled config | pass the few fields they need in a small options struct |
| kernels/cpu → planner | `gemm.hpp`, `kernels.hpp` and `quant_weights.hpp` take `RuntimePlanner` op plans | move the `OpPlan` types to a small header the kernels own |
| models → execution | the attention layer and `IModel` use `PagedKVCache`; `qwen_image.hpp` uses the runtime | move `paged_kv_cache.hpp` to `models/layers` |
| kernels/npu → execution | the QNN and OpenVINO backends use the NPU compile cache | move `npu_cache.hpp` next to the NPU backends |
| hal → models | `IResidentTransformer` takes the KV-cache layout types | move the KV dtype definitions to `common` |

## Design decisions

| Decision | Reason | Trade-off |
|---|---|---|
| **No matrix class**; only `aligned_vector` and `mdspan` views | no hidden copies; raw pointers go straight into SIMD code; easy to alias mmap memory | shapes and strides are managed by hand |
| **Zero-copy mmap weights** | loading a 1 GB model is near-instant; the OS shares pages; low RAM | first touch triggers page faults (`prefetch_mmap` helps) |
| **BF16 activations** | half the memory traffic of F32 with F32-like range; hardware BF16 dot products on newer CPUs | slight precision loss vs F32 |
| **Quantized weights stay quantized**; int8 dot products with on-the-fly activation quantization | decode is memory-bound: fewer bytes means more tokens/s | accuracy loss; many kernels per format |
| **Compile-time profile-guided config** | tile sizes and unroll factors become `constexpr`: no branches in hot loops | rebuild after re-profiling; the binary is machine-specific (the Android app reads the JSON profile at run time instead) |
| **Per-model strategy, measured and stored** | which device and kernels win depends on the model, its dtype and the prompt length; measuring beats guessing | up to 10 s at the first load (stored afterwards); `--tune off` skips it |
| **Header-only kernel templates** | the compiler specialises per (MR, NR, unroll, ISA) and inlines | long compile times; big headers |
| **Spinning thread pool** (`no_sleep`) | one token is about 150 small parallel regions; OS wake-ups cost more than the work | full CPU use between tokens; workers park after 200 ms idle, sooner with `DREX_NO_SLEEP=0`. Long waits yield the core to other programs |
| **Work stealing weighted by P/E core speed** | hybrid CPUs otherwise leave fast cores idle | a slightly more complex scheduler |
| **Accelerator runtimes loaded with `dlopen`/`LoadLibrary`** | one binary runs on machines with or without each GPU/NPU stack; no SDK needed to build | every backend checks availability at run time |
| **`IModel` interface + `ModelRegistry`** | add architectures without touching the runtime | factory registration boilerplate |
| **Flat C ABI** | Python ctypes, JNI, Rust and others can call it; stable across compilers | manual ownership conventions |
| **`Result<T>` (`std::expected`), no exceptions in hot code** | predictable performance | verbose error plumbing |

## Further reading

* Heterogeneous placement, resident engines, paged attention and continuous batching:
  [heterogeneous-execution.md](heterogeneous-execution.md)
* Weight packing and memory layouts per device: [memory-layouts.md](memory-layouts.md)
* Concepts from zero (tokens, attention, KV cache, roofline): [theory.md](theory.md)
* Everything supported, per device and dtype: [reference/models-formats-hardware.md](reference/models-formats-hardware.md)
