# drex/kernels/gpu/rocm: AMD ROCm / HIP backend

**Files:** `rocm_backend.cpp`.

Loads `amdhip64`, hipRTC and rocBLAS at start-up (`ROCM_PATH`/`HIP_PATH`). Kernels are compiled at run time with hipRTC.

Implements `hal::IComputeBackend` (`drex/hal/backend.hpp`) and `hal::IResidentTransformer`; registered in
`drex/hal/backend_registry.cpp`. Overview and kernel details: [`../README.md`](../README.md). Tests: `tests/hal/`.
