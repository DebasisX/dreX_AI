# drex/kernels/gpu/metal: Apple Metal backend

**Files:** `metal_backend.mm`.

Compiled on Apple platforms only and linked with Metal and Foundation. Uses shared storage buffers (`MTLResourceStorageModeShared`) for zero-copy UMA.

Implements `hal::IComputeBackend` (`drex/hal/backend.hpp`) and `hal::IResidentTransformer`; registered in
`drex/hal/backend_registry.cpp`. Overview and kernel details: [`../README.md`](../README.md). Tests: `tests/hal/`.
