# drex/kernels/gpu/cuda: NVIDIA CUDA backend

**Files:** `cuda_backend.cpp` (backend, resident transformer, multi-GPU TP, CUDA Graphs), `cuda_fast_kernels.hpp` (NVRTC kernel sources: FlashAttention-2, Split-KV decode, quantized GEMV/GEMM, fused RoPE/KV scatter), `cuda_tuning.hpp` (per-input-size kernel selection records).

Loads `libcuda`/`nvcuda.dll`, NVRTC and cuBLAS/cuBLASLt with `dlopen`/`LoadLibrary`; no CUDA SDK at build time. `scripts/setup/machine_setup.*` stages NVRTC and cuBLAS into `lib/`. Every raw string literal in `cuda_fast_kernels.hpp` must stay under 16,380 bytes (MSVC C2026). `DREX_CUDA_TUNE_LOG=1` logs the kernel choices. Case study: [docs/case-studies/cuda-engine-vs-vllm.md](../../../../docs/case-studies/cuda-engine-vs-vllm.md).

Implements `hal::IComputeBackend` (`drex/hal/backend.hpp`) and `hal::IResidentTransformer`; registered in
`drex/hal/backend_registry.cpp`. Overview and kernel details: [`../README.md`](../README.md). Tests: `tests/hal/`.
