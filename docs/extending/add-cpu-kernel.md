# Add a CPU kernel, a tunable parameter or an ISA

CPU kernels are header-only templates in [`drex/kernels/cpu/`](../../drex/kernels/cpu/README.md):
`microkernels.hpp` (register-blocked GEMM/GEMV), `gemm.hpp` (drivers), `pack_b.hpp` (weight re-layout),
`quant_weights.hpp` (every weight format and the dispatch entry point), `simd_ops.hpp` (element-wise and
attention helpers), `amx_kernels.hpp`, `head_screen.hpp` (screened LM head).

## A new kernel

1. Implement it in the right header, under its ISA guard, with a scalar fallback.
2. Wire it into the dispatch: `quant_weights.hpp` for weight-format ops, or the planner's op plan
   (`RuntimePlanner::plan_linear_for_format` in `drex/planner/planner.hpp`) when it needs threads or tiles.
3. Test it in `tests/kernels/cpu/test_kernels.cpp` against an FP64/scalar reference, and add the path to the
   bitwise batch-invariance checks there (rows for M ∈ {1, 2, 3, 4, 5, 8, 17} must be identical).

## A tunable parameter (rows per pass, unroll, prefetch, tile sizes)

1. Add a field to `CpuDtypeKernelPolicy` (`drex/profiler/hw_profile.hpp`), with today's value as the default
   so machines without a new profile behave the same. Serialise it in `hw_profile.cpp` (save/load JSON).
2. Read it through `RuntimePlanner::plan_linear_for_format` into the `OpPlan`.
3. Add the sweep to the probe stages in `drex/tuner/autotuner_stages.hpp`.
4. Test every selectable value against the reference (`tests/kernels/cpu`), and the profile round trip
   (`tests/profiler`).
5. Optionally add an override variable to `HardwareProfile::apply_env_overrides()` and document it in
   [reference/environment.md](../reference/environment.md).

## A new ISA (RISC-V RVV, Apple SME, ...)

1. Detection: extend `IsaLevel`, `isa_name`, `parse_isa_name` and the live probe in
   `drex/profiler/hw_profile.{hpp,cpp}`.
2. Compiler flags: add the value to `cmake/DrexIsa.cmake` (the `-march=` line) and to the `DREX_ISA` list in
   `CMakeLists.txt`.
3. Add `#elif defined(...)` branches in `microkernels.hpp`, `pack_b.hpp` and `quant_weights.hpp` in the
   right priority order (more specific first). Handle `K` tails.
4. Verify on hardware or under QEMU: add a device profile to `tests/devices/profiles.json` so
   `python/tests/run_all.py` builds and runs it.

## Numerical rules

* Activations are BF16, accumulation F32; integer dot products for quantized formats with per-row activation
  quantization (`vnni::quantize_row_act_q8`).
* Batched and single-row results must be bit-identical on the same build (native F16 is the documented
  exception, held to 1 BF16 ulp).
* See the correctness policy and the performance pitfalls in [drex/kernels](../../drex/kernels/README.md).
