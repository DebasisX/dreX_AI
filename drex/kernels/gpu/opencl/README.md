# drex/kernels/gpu/opencl: OpenCL backend

**Files:** `opencl_backend.cpp` (backend, kernels, resident transformer), `opencl_dyn.hpp` (dynamic loader).

Works on Adreno, Mali, Intel and NVIDIA ICDs. `image2d_t` weight textures where the probe found them faster; `DREX_OPENCL_ALLOW_CPU=1` admits CPU OpenCL devices (useful for CI with PoCL).

Implements `hal::IComputeBackend` (`drex/hal/backend.hpp`) and `hal::IResidentTransformer`; registered in
`drex/hal/backend_registry.cpp`. Overview and kernel details: [`../README.md`](../README.md). Tests: `tests/hal/`.
