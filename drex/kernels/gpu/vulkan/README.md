# drex/kernels/gpu/vulkan: Vulkan compute backend

**Files:** `vulkan_backend.cpp`, `vulkan_dyn.hpp` (dynamic loader), `vulkan_spirv.hpp` (generated SPIR-V), `shaders/*.comp` (GLSL sources).

After editing a shader run `python3 scripts/codegen/compile_vulkan_shaders.py` (needs `glslc`, optional `spirv-val`) and commit the regenerated `vulkan_spirv.hpp`. Runs on Mesa lavapipe for CI parity tests.

**Matrix units:** `drex_gemm_coopmat.comp` uses `VK_NV_cooperative_matrix2`. `kMatrixTiles` in the engine and `VARIANTS` in the compile script list the same
tile sizes. `matrix_tile_allowed()` compares each with what the driver reports: rows and outputs must be multiples of a granularity
that depends on the invocations of a workgroup (16 rows with 64, 32 rows with 128 on an RTX 5050). Drivers accept a shader that breaks this
and compute wrong numbers, so never skip the check, and run `serving_slots_match_single_requests` after changing a tile.

**Few rows:** `drex_few_rows.comp` multiplies up to 64 rows (running requests, short prompts) with a matrix and reads every weight once for 1, 4,
8 or 16 of them. The compile script builds one variant per weight format and number of rows (`VARIANTS`). The engine times them against the older
shaders for every shape and power of two of rows when it first needs them, and stores the choice; `DREX_VULKAN_TUNE_LOG=1` prints the times.

**Serving:** `forward_slots()` runs a batch with one contiguous KV cache per request. The shaders look the sequence of a row up in a table of
offsets and lengths, so the batch index is the slot and a request that sits out a step has length 0. A step of one request binds only its
part of the cache and takes the faster prompt shaders. Long steps are cut into several submissions, because Windows resets a GPU that works
on one for two seconds. `reserve_slots()` never asks for more memory than the device has or a shader can see.

Implements `hal::IComputeBackend` (`drex/hal/backend.hpp`) and `hal::IResidentTransformer`; registered in
`drex/hal/backend_registry.cpp`. Overview and kernel details: [`../README.md`](../README.md). Tests: `tests/hal/`.
