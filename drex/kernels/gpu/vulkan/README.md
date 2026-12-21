# drex/kernels/gpu/vulkan: Vulkan compute backend

**Files:** `vulkan_backend.cpp`, `vulkan_dyn.hpp` (dynamic loader), `vulkan_spirv.hpp` (generated SPIR-V), `shaders/*.comp` (GLSL sources).

After editing a shader run `python3 scripts/codegen/compile_vulkan_shaders.py` (needs `glslc`, optional `spirv-val`) and commit the regenerated `vulkan_spirv.hpp`. Runs on Mesa lavapipe for CI parity tests.

Implements `hal::IComputeBackend` (`drex/hal/backend.hpp`) and `hal::IResidentTransformer`; registered in
`drex/hal/backend_registry.cpp`. Overview and kernel details: [`../README.md`](../README.md). Tests: `tests/hal/`.
