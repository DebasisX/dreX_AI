# drex/kernels/npu/openvino: OpenVINO backend

**Files:** `openvino_backend.cpp`.

Loads `openvino_c` at start-up (`OPENVINO_DIR` or `lib/openvino/`, staged by `scripts/setup/machine_setup.*`). Compiled models are cached in `DREX_NPU_CACHE_DIR`.

Implements `hal::IComputeBackend` (`drex/hal/backend.hpp`); registered in
`drex/hal/backend_registry.cpp`. Overview and kernel details: [`../README.md`](../README.md). Tests: `tests/hal/`.
