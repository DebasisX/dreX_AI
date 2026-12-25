# drex/hal: device interface

**Pipeline role:** the contract between the CPU-side engine and every GPU/NPU backend. The planner and runtime
talk only to these interfaces; the implementations live in `drex/kernels/gpu/` and `drex/kernels/npu/`.

| File | Contents |
|---|---|
| `backend.hpp` | `IComputeBackend`: capabilities, `profile_device`, offloaded GEMM/GEMV/attention, `apply_tuned_profile`, `BackendRegistry` |
| `backend_registry.cpp` | registration and discovery of every compiled backend (`discover_all`), preferred backend per device class |
| `device.hpp` | `DeviceClass`, `AcceleratorCaps`, device masks (`--hw-cpu/gpu/npu/all`) |
| `buffer.hpp` | `DeviceBuffer`: device memory and UMA zero-copy |
| `resident_engine.hpp` | `IResidentTransformer`: the whole forward pass on one device (KV cache, norms, RoPE, attention, argmax) |
| `kernel_search.hpp` | `KernelSearch`: per-model kernel choices that backends keep across placement changes |
| `f16_sums.hpp` | which matrices of a model provably stay in the range of F16, so that GPUs may sum their products in it |

**Depends on:** common, kernels/cpu (host reference ops), models (resident engines take the model config).
**Used by:** profiler (accelerator probing), planner, tuner, execution, every GPU/NPU backend.

**Extend:** a new backend implements `IComputeBackend` (and `IResidentTransformer` for full residency) in
`drex/kernels/<gpu|npu>/<api>/` and registers in `backend_registry.cpp`; see
[docs/extending/add-gpu-npu-backend.md](../../docs/extending/add-gpu-npu-backend.md). A missing runtime must
leave `is_available() == false`, never throw. **Tests:** [`tests/hal/`](../../tests/hal/).

Placement math and resident execution: [docs/heterogeneous-execution.md](../../docs/heterogeneous-execution.md).
Buffers, packing per device and caches: [docs/memory-layouts.md](../../docs/memory-layouts.md).
