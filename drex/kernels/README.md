# drex/kernels: compute kernels (stage 5)

**Pipeline role:** the code that does the arithmetic, grouped by processor:

| Folder | What | Built when |
|---|---|---|
| [`cpu/`](cpu/README.md) | SIMD/AMX/NEON/SVE microkernels, quantized linear ops, packing, attention, LM head screening | always |
| [`gpu/`](gpu/README.md) | CUDA, ROCm/HIP, OpenCL, Vulkan, Metal backends (each implements `hal::IComputeBackend` and usually `IResidentTransformer`) | always (runtimes are loaded dynamically); Metal on Apple only |
| [`npu/`](npu/README.md) | Qualcomm QNN HTP, DirectML, OpenVINO, Hailo | per platform (see `cmake/DrexSources.cmake`) |

GPU and NPU backends load their vendor runtime with `dlopen`/`LoadLibrary` at start-up, so a build needs no
vendor SDK and a missing driver only means the backend reports itself unavailable.

**Depends on:** common, profiler (compiled config), planner (plans), loader (GGUF block layouts), hal
(GPU/NPU backends). **Used by:** models, execution, tuner, hal.

> **Source Files Covered:**
> - CPU Core: `drex/kernels/cpu/gemm.hpp`, `drex/kernels/cpu/microkernels.hpp`, `drex/kernels/cpu/pack_b.hpp`, `drex/kernels/cpu/quant_weights.hpp`, `drex/kernels/cpu/simd_ops.hpp`, `drex/kernels/cpu/amx_kernels.hpp`
> - GPU Backends: `drex/kernels/gpu/opencl/opencl_backend.cpp`, `drex/kernels/gpu/vulkan/vulkan_backend.cpp`, `drex/kernels/gpu/vulkan/shaders/*.comp`, `drex/kernels/gpu/vulkan/vulkan_spirv.hpp`, `drex/kernels/gpu/metal/metal_backend.mm`, `drex/kernels/gpu/cuda/cuda_backend.cpp`, `drex/kernels/gpu/rocm/rocm_backend.cpp`
> - NPU Backends: `drex/kernels/npu/directml/directml_backend.cpp`, `drex/kernels/npu/qnn_htp/qnn_htp_backend.cpp`, `drex/kernels/npu/hailo/hailo_backend.cpp`
> - Transformer Ops: `drex/models/layers/{rms_norm.hpp,rope.hpp,swiglu_ffn.hpp,gqa_attention.hpp,gated_deltanet.hpp,moe_layer.hpp}`

In an LLM or Diffusion Transformer, **90%–98% of all floating-point operations and memory traffic** occur inside linear projections:
$$Y_{[M \times N]} = X_{[M \times K]} \cdot W_{[N \times K]}^T + b_{[N]}$$
DREX treats this single equation as a multi-backend, hardware-specialized pipeline where **CPU, GPU, and NPU execute disjoint output row ranges $[r_{\text{begin}}, r_{\text{begin}} + r_{\text{count}})$ concurrently** using the fastest kernel available on each silicon block.

---

## Unified Dispatch Entry Point (`drex/kernels/cpu/quant_weights.hpp`)

Every quantized or `BF16` linear projection in `Qwen2Model`, `Qwen3MoE`, `Qwen3.5 Hybrid`, `Qwen2-VL`, and `Qwen-Image-2.1` flows through:
```cpp
drex::ops::linear_quant_bf16_out(Y, X, weight, bias, planner, pool);
```

Inside `linear_quant_bf16_out`, DREX evaluates **four distinct execution tiers**:

1. **Tier 0 — Heterogeneous Multi-Device Hook (`planner.has_hetero_hook()`):**
   - If `DrexRuntime` registered a `HeterogeneousPlanner` + `WeightShardCache` hook (default whenever any GPU or NPU is discovered), control enters `MultiDeviceDispatcher::execute_linear_bf16_out(...)` (`drex/execution/dispatcher.hpp`).
   - The Roofline solver evaluates all 7 non-empty subsets of `{CPU, GPU, NPU}` in $O(1)$ time.
   - If the optimal plan is **CPU-only** (e.g., small decode layers where GPU/NPU launch latency $c_d$ exceeds CPU runtime), it immediately falls straight through to Tier 1/2/3 with zero allocation overhead.
   - If the optimal plan splits across GPU and/or NPU, it launches async GPU/NPU tickets on disjoint row ranges `[0 .. npu_rows)`, `[npu_rows .. npu_rows + gpu_rows)`, runs the CPU's disjoint shard `[cpu_begin .. N)` immediately on the local `ThreadPool` (using cached per-shard `Pack-B`/`VNNI` weights!), and then calls `wait()` on each accelerator ticket. If any accelerator returns an error (`DeviceLost`, `UnsupportedDtype`, etc.), the CPU transparently computes the failed shard so inference **never fails or loses accuracy**.
2. **Tier 1 — Decode GEMV (`M == 1`):**
   - Completely memory-bandwidth bound ($\text{AI} \le 2$ FLOP/byte).
   - Dispatches to `optimal_gemv_threads` (capped to avoid cross-cluster cache coherence thrashing) and unrolls `gemv_nr` output rows simultaneously so each input activation vector $x_k$ is loaded into registers **once** and reused across `gemv_nr` weight rows.
   - Since profile schema v6 the GEMV shape comes from the weight format's `CpuDtypeKernelPolicy` (`RuntimePlanner::plan_linear_for_format`): rows `{1,2,4,8}`, K-unroll, prefetch distance and hint (`none` / `T0` / `NTA`), and thread count. When a weight row's byte length is a multiple of `l1d_way_bytes` (e.g. `K = 2048` or `8192` in F16/BF16), consecutive rows map to the same L1d sets, so the planner switches to the separately measured `gemv_nr_aliased`.
   - For BF16 and the packed formats the GEMV is the Tier-2 GEMM microkernel run with `MR = 1`, so a row decoded alone is **bit-identical** to the same row decoded in a batch (batch invariance). F16 is the exception: its decode GEMV splits each dot product across SIMD lanes while its batched GEMM accumulates along K, so results may differ in the last bit (bounded in the tests to ≤ 1e-5 of the row maximum, ≤ 1 BF16 ulp).
3. **Tier 2 — 3-Level Cache-Blocked CPU GEMM (`M > 1`):**
   - Compute-bound prefill and batched decode ($B \ge 2$).
   - Tiles the loop nest into `MC × K` (activation panel, capped at ~1 MiB), `NC` weight panels, and `MR × NR` (register-resident FMA accumulator tile). BF16 GEMMs do not split K, so each output is summed in the same order as in the GEMV.
   - `MC`/`MR` for F16, the L2-resident M-tile for VNNI-4, and the VNNI-4 L1d K-tile (`kb_blocks`, previously fixed at 48 blocks for `Q8_VNNI4` and 64 for `Q4_VNNI4`) all come from the format's profiled policy, as does whether a raw `Q8_0`/`Q4_0`/`Q4_K` weight is repacked to VNNI-4 for this `M` (`vnni_pack_min_m`).
   - Uses `BF16_VNNI2` (`vdpbf16ps` / `vbfmmlaq_f32`), `Q8_VNNI4` (`vpdpbusd` / `vdotq_s32` / `vmmlaq_s32`), `AMX` (`_tile_dpbf16ps` / `_tile_dpbssd`), or `Pack-B` contiguous panels when enabled.
4. **Tier 3 — Zero-Copy Direct Dequant-on-the-Fly Microkernels:**
   - When weights stay untouched in mmap (`Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`–`Q6_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `IQ2_XXS`, plus zero-copy Safetensors `ST_AWQ_INT4`, `ST_GPTQ_INT4`, and OCP `ST_MXFP4`), DREX dequantizes directly inside SIMD registers (`AVX-512`, `AVX2`, `ARM64 NEON/DotProd/I8MM/SVE2`) without ever materializing an unpacked `FP32` or `BF16` matrix in RAM.

---

## Numerical correctness policy
* Accumulate in f32 (or int32 for int8) always; round to bf16 only on store.
* Kernels are validated against scalar/FP64 references; batched vs unbatched results are compared **bit-exact** (`max_diff = 0`) for every format except native F16 (see below).
* **Batch invariance:** on a given build and CPU, every output element is computed with the same reduction order whether it is produced by GEMV (`M = 1`), a batched GEMM, a fused op, or a different thread split. Decode tokens are therefore bit-identical at any batch size for every weight format (BF16, Pack-B, VNNI-2/4, all GGUF quants) except native F16. Rules that keep this true:
  * never split K for BF16 GEMMs; GEMV = GEMM microkernel with `MR = 1`;
  * single accumulator per output lane in Pack-B GEMVs;
  * elementwise activations (SwiGLU/GeGLU) use the same vector code for tails (padded) and partition work in fixed (row, 256-column) blocks;
  * thread grains are multiples of `pack_nr`;
  * shared scalar fallbacks are `DREX_NOINLINE` (`noinline, noipa` on GCC) so the compiler can't clone them per call site with different rounding.
  * all VNNI-4 tile heights (`MR = 12 / 8 / 4 / 1`) use the same per-block epilogue: Q8 `fmsub(i, d, d·sum128)`, symmetric Q4_0 the exact INT32 `i − sum8` cancellation;
  `tests/kernels/cpu/test_kernels.cpp` checks this bitwise for M ∈ {1,2,3,4,5,8,17}, and at K = 4096 for VNNI-4 so the K-tiled path is covered.
* **F16 exception:** the F16 decode GEMV (`gemv_f16_dispatch`) keeps several partial sums per output and adds them at the end, while the batched kernel (`gemm_f16_mr_nr4`) reuses each weight load across many rows. Making them bit-identical would slow decode or prefill, so F16 is held to a bound instead: batched rows stay within 1e-5 of the row's largest output and 1 BF16 ulp of the single-row result (measured drift ≈ 2e-7).
* `-ffast-math` is on for speed. Results are reproducible bit-for-bit on the same ISA build, but **not across ISAs** (AVX2 vs AVX-512 vs AMX vs NEON sum in different orders).

## Performance pitfalls checklist
1. Did you add a new `#if` branch *before* an existing one that now shadows it? (SVE before NEON!)
2. Arrays of SVE vectors, or `std::vector<svfloat32_t>` -> won't compile.
3. Unaligned `_mm512_load` -> use `loadu` or ensure 64B alignment.
4. Remainder loops: always handle `K % vector_width != 0` and `N % NR != 0`.
5. Tail blocks for quantized rows: `K` must be a multiple of the block size (32 / 256); otherwise convert/fallback (`if ((K % 32) != 0) return src;`).
6. Thread safety of scratch: scratch buffers are `thread_local` (`tls_a_scratch`, `tls_c_scratch`, `tls_act_q8_scratch`).
