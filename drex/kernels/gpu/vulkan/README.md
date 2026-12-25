# drex/kernels/gpu/vulkan: Vulkan compute backend

**Files:** `vulkan_backend.cpp`, `vulkan_dyn.hpp` (dynamic loader), `vulkan_spirv.hpp` (generated SPIR-V), `shaders/*.comp` (GLSL sources).

After editing a shader run `python3 scripts/codegen/compile_vulkan_shaders.py` (needs `glslc`, optional `spirv-val`) and commit the regenerated `vulkan_spirv.hpp`. Runs on Mesa lavapipe for CI parity tests.

**Recorded steps:** `run_impl()` keeps the command buffer of every step shape (`recorded_`) and submits it again. So nothing that changes from token to
token may go into a push constant or a dispatch size: it belongs into the table of the step (`d_meta_u32_`). Whatever replaces descriptor
sets, buffers or kernel choices calls `forget_recorded_locked()`.

**Matrix units:** `drex_gemm_coopmat.comp` uses `VK_NV_cooperative_matrix2`. `kMatrixTiles` in the engine and `VARIANTS` in the compile script list the same
tile sizes. `matrix_tile_allowed()` compares each with what the driver reports: outputs and rows must be multiples of granularities
that depend on the invocations of a workgroup (16 and 16 with 64, 32 and 16 with 128, 32 and 32 with 256 on an RTX 5050). Drivers accept a shader that breaks this
and compute wrong numbers, so never skip the check, and run `serving_slots_match_single_requests` after changing a tile.

**Quantized weights in prompts:** unpacking a Q8_0 or Q4_0 matrix takes as long as multiplying a few hundred rows with it, so `copy_weights_locked()` unpacks
them once at load time and keeps the F16 copies in video memory, for at most half of what is left. Single tokens read the original. Without
room for a copy `drex_unpack_f16.comp` runs in every step. The copies are dropped when serving slots need the space.

**Numbers in F16** end at 65504. The matrix units multiply F16, and long prompts are also summed in it, which is up to twice as fast as F32. So
`drex_all_finite.comp` looks at the hidden state after every step of more than one token: an overflow stays visible there as infinite or not a number. The
step then runs again, and everything after it: sums in F32, and the older shaders for attention and for the two matrices whose inputs are not
normalized (`wide()`). An overflow in Q or K could go unnoticed, so they need a proof from the length of the weight rows (`drex/hal/f16_sums.hpp`).
Without one their sums are in F32 and attention uses the older shaders. The `*_f16` shaders for GPUs without matrix units have no such check: they
clamp activations at 65500. `long_prompts_survive_sums_beyond_f16` tests large sums, activations and keys.

**Activations in F16:** norms, activation functions and attention write F16 when all matrices that read the result take it (`half_input_pipe()`), which saves a
conversion in every tile and keeps three more bits.

`drex_res_attention_coopmat.comp` does the attention of prompts with two such products per 64 tokens, for one or more sequences in a step. Sequences with
fewer than 16 new tokens, heads of other sizes than 64, 128 and 256, and GPUs without these units use the older attention shaders.

**Few rows:** `drex_few_rows.comp` multiplies up to 64 rows (running requests, short prompts) with a matrix and reads every weight once for 1, 4,
8 or 16 of them. The compile script builds one variant per weight format and number of rows (`VARIANTS`). The engine times them against the older
shaders for every shape and power of two of rows when it first needs them, and stores the choice; `DREX_VULKAN_TUNE_LOG=1` prints the times.

**Serving:** `forward_slots()` runs a batch with one contiguous KV cache per request. The shaders look the sequence of a row up in a table of
offsets and lengths, so the batch index is the slot and a request that sits out a step has length 0. A step of one request binds only its
part of the cache and takes the faster prompt shaders. Long steps are cut into several submissions, because Windows resets a GPU that works
on one for two seconds. `reserve_slots()` never asks for more memory than the device has or a shader can see.

Implements `hal::IComputeBackend` (`drex/hal/backend.hpp`) and `hal::IResidentTransformer`; registered in
`drex/hal/backend_registry.cpp`. Overview and kernel details: [`../README.md`](../README.md). Tests: `tests/hal/`.
