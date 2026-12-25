# drex/kernels/gpu/cuda: NVIDIA CUDA backend

**Files:** `cuda_backend.cpp` (backend, resident transformer, multi-GPU TP, CUDA Graphs), `cuda_fast_kernels.hpp` (NVRTC kernel sources: FlashAttention-2, Split-KV decode, quantized GEMV/GEMM, fused RoPE/KV scatter), `cuda_tuning.hpp` (per-input-size kernel selection records).

Loads `libcuda`/`nvcuda.dll`, NVRTC and cuBLAS/cuBLASLt with `dlopen`/`LoadLibrary`; no CUDA SDK at build time. `scripts/setup/machine_setup.*` stages NVRTC and cuBLAS into `lib/`. Every raw string literal in `cuda_fast_kernels.hpp` must stay under 16,380 bytes (MSVC C2026). `DREX_CUDA_TUNE_LOG=1` logs the kernel choices. Case study: [docs/case-studies/cuda-engine-vs-vllm.md](../../../../docs/case-studies/cuda-engine-vs-vllm.md).

**Numbers in F16** end at 65504. BF16 weights never use it. F16 weights go through cuBLAS, which reads and writes F16: with sums in F32, inputs and results are
stored divided by 64, which moves the end to 4.2 million. Sums in F16 are only tried for steps of more than 64 rows, where they are faster
(`half_sums()`). `drex_all_finite` then looks at the hidden state after the last layer, inside the recorded graph. An overflow stays visible there as infinite
or not a number: the step runs again in F32, and so does everything after it. Q and K could hide one and need a proof from the length of the weight rows
(`drex/hal/f16_sums.hpp`). Test: `long_prompts_survive_sums_beyond_f16`.

Implements `hal::IComputeBackend` (`drex/hal/backend.hpp`) and `hal::IResidentTransformer`; registered in
`drex/hal/backend_registry.cpp`. Overview and kernel details: [`../README.md`](../README.md). Tests: `tests/hal/`.
