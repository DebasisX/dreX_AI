# drex/kernels/npu/hailo: Hailo-8 / 8L / 10H backend

**Files:** `hailo_backend.cpp`.

Uses HailoRT when CMake finds it (`hailo-all` on Raspberry Pi OS). Linear layers run from precompiled `.hef` tiles in `DREX_HAILO_HEF_DIR` (`linear_<N>x<K>.hef`, made with `scripts/tools/hailo_export_linear_hef.py`); layers without a tile stay on the CPU/GPU.

Implements `hal::IComputeBackend` (`drex/hal/backend.hpp`); registered in
`drex/hal/backend_registry.cpp`. Overview and kernel details: [`../README.md`](../README.md). Tests: `tests/hal/`.
