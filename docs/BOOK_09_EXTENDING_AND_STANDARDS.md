# Book 9: Extending `dreX_AI` — Kernels, Components, Models & Standards

This book documents the engineering standards and exact steps to extend `dreX_AI`.

---

## 1. Engineering Standards

1. **Error Handling:** Return `Result<T>` or `Status` (`include/drex/core/status.hpp`). Never throw exceptions in inference hot paths.
2. **Memory:** Use `aligned_vector<T>` (`64`-byte aligned) and `mdspan2d<T>` views (`include/drex/core/types.hpp`). Pre-allocate all per-token scratchpads during model load; perform **zero heap allocations** during `prefill()` / `decode_next()`.
3. **Cache-Line Discipline:** Annotate per-thread atomics with `alignas(64)` to prevent false sharing.
4. **Portability:** Guard ISA-specific intrinsics (`__AVX512F__`, `__ARM_FEATURE_MATMUL_INT8`, `__ARM_FEATURE_SVE`) with `#if defined(...)` and always provide a portable fallback.

---

## 2. Adding a New Kernel

1. Implement the microkernel in `include/drex/core/microkernels.hpp` (or elementwise op in `include/drex/core/simd_ops.hpp`).
2. Wire it into `RuntimePlanner` (`include/drex/core/planner.hpp`) or `quant_weights.hpp`.
3. Add a numerical accuracy test in `tests/core/test_kernels.cpp` (`drex_test_kernels`) comparing against a scalar/FP64 reference, and add the new path to the bitwise batch-invariance checks there (rows for M ∈ {1,2,3,4,5,8,17} must be identical).
4. If the kernel has tunable parameters (rows per pass, unroll, prefetch, tile sizes), give it a field in `CpuDtypeKernelPolicy` (`include/drex/core/hw_profile.hpp`), read it through `RuntimePlanner::plan_linear_for_format` into `OpPlan`, add a sweep in `include/drex/core/hw_autotuner_v6.hpp`, and keep today's value as the default so unprobed machines behave the same. Test every selectable variant against the reference.

---

## 3. Adding a New Component

1. Create a header-only component in `include/drex/components/`.
2. Accept `RuntimePlanner&` and `ThreadPool&` so it automatically uses `optimal_gemm_threads`, `optimal_gemv_threads`, and P/E work-stealing.

---

## 4. Adding a New Model Architecture

1. Subclass `IModel` (`include/drex/models/model_base.hpp`) in `include/drex/models/<name>.hpp` and `src/models/<name>.cpp`.
2. Implement `config()`, `reset()`, `prefill()`, `prefill_batch()`, `decode_next()`, `decode_batch()`, and `is_eos()`.
3. Register a factory in `ModelRegistry::instance()` and invoke registration in `DrexRuntime::DrexRuntime()` (`src/runtime.cpp`).
4. Add `src/models/<name>.cpp` to both `CMakeLists.txt` (`DREX_CORE_SOURCES`) and `android/app/src/main/cpp/CMakeLists.txt`.
