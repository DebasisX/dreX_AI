# drex/kernels/npu/directml: DirectML backend

**Files:** `directml_backend.cpp`.

Windows only. Full path with MSVC or Intel oneAPI (DirectML headers from the Windows SDK); MinGW builds compile a stub. FP16 weights, FP32 accumulation.

Implements `hal::IComputeBackend` (`drex/hal/backend.hpp`); registered in
`drex/hal/backend_registry.cpp`. Overview and kernel details: [`../README.md`](../README.md). Tests: `tests/hal/`.
