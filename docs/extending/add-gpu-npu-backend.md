# Add a GPU or NPU backend, or a GPU kernel

Backends live in `drex/kernels/gpu/<api>/` and `drex/kernels/npu/<api>/` and implement the interfaces in
[`drex/hal/`](../../drex/hal/README.md). The planner, tuner and runtime only see those interfaces.

## A new backend

1. **Kind:** add a value to `BackendKind` and its name in `drex/hal/device.hpp`.
2. **Implementation:** `drex/kernels/<gpu|npu>/<api>/<api>_backend.cpp` with a class implementing
   `hal::IComputeBackend` (`drex/hal/backend.hpp`):
   * identity and state: `kind`, `device_class`, `caps`, `is_available`, `initialize`, `shutdown`;
   * profiling (called by `drex_probe`): `profile_device`, `bench_compute_gflops`, `bench_bandwidth_gbps`,
     `bench_quant_prefill_gflops`, and optionally `profile_device_deep`, `bench_flash_gqa_gflops`;
   * offload: `upload_weight_shard`, `free_buffer`, `launch_linear_async`, `wait`, optionally
     `execute_flash_gqa`;
   * optional full residency: `create_resident_transformer` returning an `IResidentTransformer`
     (`drex/hal/resident_engine.hpp`) that keeps the whole forward pass on the device;
   * optional tuning: `kernel_variants`, `apply_tuned_profile`.
3. **Loading:** load the vendor runtime with `dlopen`/`LoadLibrary` inside `initialize()`. When it is missing,
   leave `is_available() == false` and return; never throw, never fail the build.
4. **Factory and registration:** declare `create_<api>_backend()` next to the others at the end of
   `drex/hal/backend.hpp` and call it from `BackendRegistry::discover_all()` in
   `drex/hal/backend_registry.cpp`, under the platform guard where it can exist.
5. **Build:** add the `.cpp` to [`cmake/DrexSources.cmake`](../../cmake/DrexSources.cmake) under the same
   platform condition.
6. **Tests:** cases in `tests/hal/test_backends.cpp` (init/teardown, linear parity per weight format against
   the CPU, attention parity, resident engine vs CPU) that skip when the device is absent.
7. **Docs:** a README in the backend folder (what it loads, which formats it runs, its environment
   variables), a row in the parent `kernels/gpu` or `kernels/npu` README, and the hardware matrix in
   [reference/models-formats-hardware.md](../reference/models-formats-hardware.md).

## A CUDA kernel (NVRTC)

DREX loads `libcuda`, NVRTC, cuBLAS and cuBLASLt at run time; kernels are compiled from source strings.

1. **Source:** add the kernel to `drex/kernels/gpu/cuda/cuda_fast_kernels.hpp` inside an `R"CU(...)CU"` raw
   string. Every raw string literal must stay under 16,380 bytes (MSVC C2026); start a new `static const char*`
   literal and append it to the NVRTC source list in `cuda_backend.cpp` past about 15,500 bytes.
2. **Load:** resolve it with `cuModuleGetFunction_` in `cuda_backend.cpp`. For more than 48 KB of shared
   memory set `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES` and
   `CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT = 100`.
3. **Make it a candidate, not a threshold:** add it to `autotune_decode_locked()` (M = 1 GEMV, split-KV) or
   `ensure_tuned_for_seq_locked(seq_len)` (M > 1 GEMM, attention), so it is used only on the shapes and GPUs
   where it measures faster. `DREX_CUDA_TUNE_LOG=1` prints the choices.
4. **Verify:** never time tensor-core kernels on zero-filled buffers (fill with non-zero finite values);
   check with `nsys profile --stats=true` that the kernel runs and CUDA Graph capture holds; check exact
   GPU-vs-CPU greedy parity on short, 256-token and 4K prompts; run `drex_test_hal`. Register-spill and
   `asm volatile` rules: [case-studies/cuda-engine-vs-vllm.md](../case-studies/cuda-engine-vs-vllm.md).

Vulkan shaders are GLSL in `drex/kernels/gpu/vulkan/shaders/`, compiled to SPIR-V and embedded by
`scripts/codegen/compile_vulkan_shaders.py` into `vulkan_spirv.hpp`.
