# Book 5: Kernels — CPU SIMD/AMX, GPU OpenCL/Vulkan/Metal/CUDA & NPU Execution

> **Source Files Covered:**
> - CPU Core: `drex/kernels/cpu/gemm.hpp`, `drex/kernels/cpu/microkernels.hpp`, `drex/kernels/cpu/pack_b.hpp`, `drex/kernels/cpu/quant_weights.hpp`, `drex/kernels/cpu/simd_ops.hpp`, `drex/kernels/cpu/amx_kernels.hpp`
> - GPU Backends: `drex/kernels/gpu/opencl/opencl_backend.cpp`, `drex/kernels/gpu/vulkan/vulkan_backend.cpp`, `src/backends/vulkan/shaders/*.comp`, `drex/kernels/gpu/vulkan/vulkan_spirv.hpp`, `drex/kernels/gpu/metal/metal_backend.mm`, `drex/kernels/gpu/cuda/cuda_backend.cpp`, `drex/kernels/gpu/rocm/rocm_backend.cpp`
> - NPU Backends: `drex/kernels/npu/directml/directml_backend.cpp`, `drex/kernels/npu/qnn_htp/qnn_htp_backend.cpp`, `drex/kernels/npu/hailo/hailo_backend.cpp`
> - Transformer Ops: `include/drex/components/{rms_norm.hpp,rope.hpp,swiglu_ffn.hpp,gqa_attention.hpp,gated_deltanet.hpp,moe_layer.hpp}`

In an LLM or Diffusion Transformer, **90%–98% of all floating-point operations and memory traffic** occur inside linear projections:
$$Y_{[M \times N]} = X_{[M \times K]} \cdot W_{[N \times K]}^T + b_{[N]}$$
DREX v4.0 treats this single equation as a multi-backend, hardware-specialized pipeline where **CPU, GPU, and NPU execute disjoint output row ranges $[r_{\text{begin}}, r_{\text{begin}} + r_{\text{count}})$ concurrently** using the fastest kernel available on each silicon block.

---

## 1. Unified Dispatch Entry Point (`drex/kernels/cpu/quant_weights.hpp`)

Every quantized or `BF16` linear projection in `Qwen2Model`, `Qwen3MoE`, `Qwen3.5 Hybrid`, `Qwen2-VL`, and `Qwen-Image-2.1` flows through:
```cpp
drex::ops::linear_quant_bf16_out(Y, X, weight, bias, planner, pool);
```

Inside `linear_quant_bf16_out`, DREX evaluates **four distinct execution tiers**:

1. **Tier 0 — Heterogeneous Multi-Device Hook (`planner.has_hetero_hook()`):**
   - If `DrexRuntime` registered a `HeterogeneousPlanner` + `WeightShardCache` hook (default in v4.0 whenever any GPU or NPU is discovered), control enters `MultiDeviceDispatcher::execute_linear_bf16_out(...)` (`drex/execution/dispatcher.hpp`).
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

## 2. CPU SIMD & Matrix Microkernels

### 2.1 Register-Blocked GEMM (`drex/kernels/cpu/microkernels.hpp`)
`gemm_nt_micro_f32_bf16<MR, NR, UNROLL, PREFETCH_BYTES>` keeps an entire `MR × NR` tile of `float32` accumulators live in vector registers across the `K` loop:
- **AVX-512 (`zmm0`–`zmm31`, 32 × 512-bit regs):** 16 `f32` lanes per register; supports `MR = 6..16`, `NR = 16..32`.
- **AVX2 (`ymm0`–`ymm15`, 16 × 256-bit regs):** 8 `f32` lanes per register; typically `MR = 6`, `NR = 16` (12 accumulator regs + 4 scratch regs, zero register spills!).
- **ARM64 NEON (`v0`–`v31`, 32 × 128-bit regs):** 4 `f32` lanes per register; `MR = 4..8`, `NR = 8..16` with `vdotq_s32` (DotProd), `vmmlaq_s32` (I8MM 2×8 × 8×2 matrix-multiply-accumulate), and `vbfmmlaq_f32` (BF16).
- **ARM64 SVE / SVE2:** Vector-length-agnostic `svfloat32_t` predicated loops (`svwhilelt_b32`) handling arbitrary tail sizes without scalar cleanup code.

### 2.1b Native F16 Kernels (`quant_weights.hpp`)
`F16` (IEEE binary16) weights run without converting to BF16. On AVX-512, AVX2+F16C (`vcvtph2ps`) and ARM64 NEON (native FP16 loads), rows are widened to FP32 inside the kernel:
- **Decode (`gemv_f16_dispatch` → `gemv_f16_rows`):** compiled variants for 1, 2, 4 and 8 rows × K-unroll × prefetch hint, selected by the F16 policy (this replaced the old fixed one-row `gemv_f16_nr1`); activations can be read as BF16 directly (`direct_bf16_act`) instead of being widened to FP32 first.
- **Prefill / batches (`gemm_f16_mr_nr4<MR>`):** `MR ∈ {6, 4, 2, 1}` × `NR = 4` register tiles, with `MC` from the policy.
- Every combination is checked against an FP64 reference in `drex_test_kernels` (`f16_gemv_gemm_all_policy_variants_vs_fp64`).

### 2.2 Intel AMX Tile Kernels (`drex/kernels/cpu/amx_kernels.hpp`)
On 4th/5th/6th Gen Intel Xeon (`DREX_ISA=amx`), DREX uses the 8 hardware 2D tile registers (`tmm0`–`tmm7`, each 1 KB = `16 × 64` bytes):
- `AMX-BF16`: `_tile_loadd` + `_tile_dpbf16ps` computes `16 × 16` output `f32` tiles from `16 × 32` `bf16` inputs per instruction (1024 FLOPs per cycle per core).
- `AMX-INT8`: `_tile_dpbssd` computes `16 × 16` `int32` tiles from `16 × 64` `int8` inputs (2048 INT8 OPs per cycle per core).
- When AMX is available, all BF16 VNNI-2 rows (including `M = 1` decode) run through AMX tiles, so single and batched decode stay bit-identical.

### 2.3 Quantized Block Layouts Supported Natively (CPU + GPU)

| Format | Block Elements | Bytes / Block | Effective Bits/Weight | Structure |
|---|---:|---:|---:|---|
| `BF16` / `F16` | 1 | 2 | 16.00 | IEEE `bfloat16` or IEEE `binary16` (`float16`) |
| `FP8_E4M3` / `INT8_SCALED` | 1 | 1 | 8.00 | Safetensors `E4M3FN` or `int8` + tensor/row scales |
| `GGUF_Q8_0` | 32 | 34 | 8.50 | `fp16 d` (2B) + `int8 qs[32]` (32B) |
| `GGUF_Q4_0` / `GGUF_Q4_1` | 32 | 18 / 20 | 4.50 / 5.00 | `fp16 d` (+ `fp16 m` for `Q4_1`) + `uint8 qs[16]` |
| `GGUF_Q5_0` / `GGUF_Q5_1` | 32 | 22 / 24 | 5.50 / 6.00 | `fp16 d` (+ `fp16 m` for `Q5_1`) + `uint32 qh` + `uint8 qs[16]` |
| `GGUF_IQ4_NL` / `GGUF_IQ4_XS` | 32 / 256 | 18 / 136 | 4.50 / 4.25 | Non-linear `kvalues_iq4nl` LUT quantization |
| `GGUF_Q2_K` / `GGUF_Q3_K` | 256 | 84 / 110 | 2.63 / 3.44 | 256-weight super-block with 2-bit / 3-bit quants + packed scales |
| `GGUF_Q4_K` | 256 | 144 | 4.50 | `fp16 d, dmin` (4B) + 6-bit packed `scales[12]` + `uint8 qs[128]` |
| `GGUF_Q5_K` | 256 | 176 | 5.50 | `fp16 d, dmin` (4B) + `scales[12]` + `uint8 qh[32]` + `uint8 qs[128]` |
| `GGUF_Q6_K` | 256 | 210 | 6.56 | `uint8 ql[128]` + `uint8 qh[64]` + `int8 scales[16]` + `fp16 d` |
| `GGUF_IQ3_XXS` / `GGUF_IQ2_XXS` | 256 | 98 / 66 | 3.06 / 2.06 | Ultra-compact grid-codebook GGUF quants (98B / 66B per 256) |
| `ST_AWQ_INT4` / `ST_GPTQ_INT4` | group (`128`) | 4 / 8 elem | ~4.25 | Zero-copy Safetensors `uint32` packed nibbles + group scales + `qzeros` |
| `ST_MXFP4` | 32 | 16 + 1 | 4.25 | OCP `E2M1` 4-bit nibbles (`K/2`) + `E8M0` uint8 block scales (`K/32`) |

> **Packed VNNI-4 batch invariance:** the 1-, 4-, 8- and 12-row `Q8_VNNI4` / `Q4_VNNI4` tiles (`pack_b.hpp`) and the L1d K-tiled long-K path all fold each 32-value block's activation offset with the same rounding (`fmsub` for Q8; integer `-8` offset for symmetric Q4_0), so a token's outputs do not depend on how many rows share the batch.

> **CPU Integer Dot-Product Fast Paths (x86 AVX-VNNI & ARM64 NEON DotProd/I8MM, `quant_weights.hpp`):** In addition to `Q4_0`, `Q8_0`, `Q8_VNNI4`, and `Q4_VNNI4` online-packed 4-bit panels (`pack_b_q4_vnni4_from_q4_0`), DREX implements 4-row and 1-row integer dot kernels (`dot4_q5_0_act_q8`, `dot4_q4_k_act_q8`, `dot4_q5_k_act_q8`, `dot4_q6_k_act_q8`, plus `dot1_*` tails) using `dpbusd256_u8s8` on x86 and `vdotq_s32`/`vusdotq` on ARM64 NEON (`max_rel = 0.0067–0.0106` live verified).

---

## 3. GPU Compute Kernels (Mobile & Desktop)

### 3.1 OpenCL Backend (`drex/kernels/gpu/opencl/opencl_backend.cpp`)
Loaded dynamically via `OpenCL.dll` / `libOpenCL.so` (zero SDK required). Compiles embedded 5-part OpenCL C kernels once and caches the driver-compiled machine binary (`CL_PROGRAM_BINARIES`) on disk keyed by `(device_name, driver_version, source_length)` for near-instant subsequent startups. The workgroup size (`wg_x`/`wg_y`) and `image2d_t` choice that `drex_probe` measures are re-applied in every process through `apply_tuned_profile()` (before schema v6 a fresh process reset them to `16` and buffers).

**Embedded Kernels & Resident Engine (`OpenCLResidentTransformer`):**
1. **`drex_nop` & `drex_bw_stream`:** Measure true command-queue launch latency (µs) and cold-DRAM / VRAM `float4` streaming bandwidth (GB/s).
2. **`drex_gemm_bf16`, `drex_gemm_bf16_tiled` & `drex_gemm_bf16_img`:** Global baseline, **16×16×16 `__local` tiled GEMM**, and **Adreno / Intel `image2d_t` texture-cache GEMM** (`read_imageui` with `CL_RGBA` + `CL_UNSIGNED_INT16`), achieving **184.4 GF/s** live on Iris Xe.
3. **`drex_gemv_bf16_wg`, `drex_gemv_q8_0_wg`, `drex_gemv_q4_0_wg`:** **64-thread workgroup-reduced Decode GEMV** (`M == 1`) with 6-step `__local float smem[64]` tree reduction.
4. **Full Format Matrix & FlashGQA:** Native GPU kernels across `BF16`, `F16` (`drex_gemm_f16`), `FP8_E4M3` (`drex_gemm_fp8_e4m3`), `INT8_SCALED` (`drex_gemm_int8_scaled`), `GGUF_Q8_0`, `GGUF_Q4_0`, `GGUF_Q5_0` (`drex_gemm_q5_0`), `GGUF_Q4_K`, `GGUF_Q5_K`, `GGUF_Q6_K`, plus `drex_flash_gqa_bf16` (live verified at `max_rel <= 0.0048`).
5. **Zero-Host-Sync Resident Engine (`kOpenClKernelsSrcPart5` → `OpenCLResidentTransformer`):** Keeps hidden states and KV cache (`[B, L, nkv, max_seq, hd]`) resident on the OpenCL command queue with `drex_res_rmsnorm`, `drex_res_fused_res_norm`, `drex_res_add_bf16`, `drex_res_swiglu_bf16`, `drex_res_rope_kv`, `drex_res_flash_gqa`, `drex_res_gather_rows`, `drex_argmax_stage1_bf16` / `drex_argmax_stage2`, and `drex_res_bf16_to_f32` — single `clEnqueueReadBuffer` only for final tokens/logits (`prefill_max_err = 0.00098 BF16 / 0.00586 Q4_0` live on Intel Iris Xe).

### 3.2 Vulkan Compute Backend (`src/backends/vulkan/`)
Loaded dynamically via `vulkan-1.dll` / `libvulkan.so` (universal across Android Mali/Adreno/Xclipse, Raspberry Pi 4/5 Mesa `v3dv`, Windows, and Linux). All 33 GLSL 450 shaders in `src/backends/vulkan/shaders/` are AOT-compiled with `glslc -O` into `drex/kernels/gpu/vulkan/vulkan_spirv.hpp` (zero runtime GLSL compiler dependency!).

`select_linear_pipe()` picks the shader per weight format from the profiled `GpuDtypeKernelPolicy`: GEMV while `M <= gemv_max_m` (the probed GEMV→GEMM crossover, `4` when unprobed), then the profiled prefill variant first and DP4A > FP16 > FP32 only as the fallback order. The old fixed `M <= 4` / `Tile64x64` / DP4A-first rules are now just the defaults.

| Shader File | Pipeline Handle | Workgroup | Purpose & Dispatch Rule |
|---|---|---|---|
| `drex_nop.comp` / `drex_bw_stream.comp` | `pipe_nop_` / `pipe_bw_` | `1×1` / `256×1` | Queue fence latency & `uvec4` BW probe |
| `drex_gemm_bf16.comp` / `drex_gemv_bf16.comp` | `pipe_bf16_` / `pipe_gemv_bf16_` | `16×16` / `64×1` | 16×16 `shared` GEMM (`M > 1`) & 64-thread GEMV (`M == 1`) |
| `drex_gemm_{f16,fp8_e4m3,int8_scaled}.comp` | `pipe_f16_` / `pipe_fp8_` / `pipe_int8_` | `16×16×1` | Native Safetensors `F16`, `FP8_E4M3`, `INT8_SCALED` GEMM |
| `drex_gemm_{q8_0,q4_0,q5_0}.comp` | `pipe_q8_` / `pipe_q4_` / `pipe_q5_0_` | `16×16×1` | Direct 32-elem GGUF block dequant GEMM |
| `drex_gemm_{q4_k,q5_k,q6_k}.comp` | `pipe_q4k_` / `pipe_q5k_` / `pipe_q6k_` | `16×16×1` | Direct 256-elem GGUF K-quant dequant GEMM |
| `drex_gemm_{bf16_f16,f16_f16,q4_0_f16}.comp` | `pipe_bf16_f16_` / `pipe_f16_f16_` / `pipe_q4_f16_` | `16×16` | FP16-compute tiled GEMM (64×64 tiles) on GPUs with native FP16 |
| `drex_quantize_q8_1.comp` + `drex_gemm_{q8_0,q4_0}_dp4a.comp` | `pipe_quant_q8_1_` / `pipe_q8_dp4a_` / `pipe_q4_dp4a_` | `64×1` / `16×16` | Activations quantised once to `Q8_1`, then integer DP4A GEMM (`BM = BN = 64`, `BK = 32`) |
| `drex_gemv_{f16,q8_0,q4_0}.comp` | `pipe_gemv_f16_` / `pipe_gemv_q8_` / `pipe_gemv_q4_` | `32×4` / `16×4` | Multi-row decode GEMV (4 or 8 output rows per workgroup) |
| `drex_gemv_{q8_0,q4_0}_q8_dp4a.comp` | `pipe_gemv_q8_q8_dp4a_` / `pipe_gemv_q4_q8_dp4a_` | `16×4` | DP4A decode GEMV on `Q8_1` activations |
| `drex_flash_gqa_bf16.comp` | `pipe_flash_gqa_` | `64×1×1` | `B_c = 32` tiled causal GPU FlashAttention-2 (`head_dim <= 256`) |
| `drex_res_flash_gqa_prefill{,_f16,_hd}.comp` | resident prefill pipelines | `16×16` | Tiled FlashAttention-2 prefill: generic, `head_dim = 64` (`BQ = 64`, `BKV = 32`), and `head_dim = 128/256` (`BQ = BKV = 32`, used by Gemma 3) |
| `drex_res_{rmsnorm,elemwise,rope_kv,flash_gqa,argmax}.comp` | `pipe_res_*_` | `64×1×1` | **5 Zero-Host-Sync Resident SPIR-V shaders** (`bf16x2` word-atomic writes, `vkCmdPipelineBarrier` between dependent dispatches inside a single `VkCommandBuffer` submission with `vkResetDescriptorPool`) |

> Upgrading `drex_gemm_bf16.comp` to 16×16 `shared` tiling more than doubled live Vulkan throughput on Intel Iris Xe (from ~50 GF/s to **132.4 GF/s**), and `VulkanResidentTransformer` runs prefill, greedy decode, batched decode, and speculative verify in **one `vkQueueSubmit` per forward pass** (`prefill_max_err = 0.00083 BF16 / 0.00572 Q4_0` live verified).

### 3.3 Apple Metal Backend (`drex/kernels/gpu/metal/metal_backend.mm`)
Compiled on macOS/iOS with `-framework Metal -framework Foundation`:
- Uses `MTLResourceStorageModeShared` so Apple Silicon's Unified Memory Architecture (M1/M2/M3/M4) shares physical pages between CPU and GPU with **zero H2D/D2H copies**.
- **Full Format & FlashGQA MSL Coverage:** `drex_nop`, `drex_bw_stream`, `drex_gemm_bf16`, `drex_gemm_f16`, `drex_gemm_fp8_e4m3`, `drex_gemm_int8_scaled`, `drex_gemm_q8_0`, `drex_gemm_q4_0`, `drex_gemm_q5_0`, `drex_gemm_q4_k`, `drex_gemm_q5_k`, `drex_gemm_q6_k`, and `drex_flash_gqa_bf16`.
- **Single-CommandBuffer Resident Engine (`MetalResidentTransformer`):** Encodes all layer RMSNorms, linears, RoPE+KV scatter, FlashGQA, SwiGLU, residual adds, last-row gather, and 2-stage argmax (`kMetalResidentKernelsSrc`) into **one serial `MTLComputeCommandEncoder` inside one `MTLCommandBuffer`**.

### 3.4 NVIDIA CUDA Backend (`drex/kernels/gpu/cuda/cuda_backend.cpp`, `drex/kernels/gpu/cuda/cuda_fast_kernels.hpp`)
Loaded dynamically via `nvcuda.dll` / `libcuda.so.1` + NVRTC (`nvrtc64_120_0.dll` / `libnvrtc.so`) + `cuBLAS` + `cuBLASLt` (`libcublasLt.so.13`/`.12` / `cublasLt64_*.dll`, zero compile-time CUDA SDK headers required; all 12 raw string literals in `cuda_fast_kernels.hpp` are kept `< 16,000` bytes for MSVC compatibility):
- **PTX Compilation + Disk Cache:** Embedded CUDA C++ kernels compile once and cache PTX under the OS temp cache (`drex_ptx_cache`) keyed by `(device_ordinal, sm_arch, source_hash)` across `compute_80` (Ampere A100) / `compute_89` (Ada) / `sm_120` (Blackwell).
- **Dynamic Per-Input-Size Runtime Autotuner (`DREX_CUDA_TUNE_LOG=1`):** Empirically benchmarks candidate kernels on the live GPU with CUDA events at startup (`M=1` decode & `kv = 64..8192`) and per prefill input-length bucket (`M = 128..8192`):
  - **Decode (`M = 1`) GEMV & Fused FFN Suite:** Vectorized 128-bit `uint4` BF16 GEMVs (`vec4_r1/r2/r4`, `splitk_w2/w4`), GPU-aligned `Q8_0` repack + 5 DP4A GEMVs, 128-bit `Q4_K` GEMVs, GPU-aligned `Q6_K` repack + SWAR 4-wide DP4A GEMVs, plus fused `drex_fused_gu_swiglu_{bf16_vec4,q8a_dp4a,q4k_vec4}` (benchmarked live against split Gate+Up+SwiGLU).
  - **Prefill (`M > 1`) `cuBLAS` vs. `cuBLASLt` Top-32 Heuristic Search:** Uses a 32 MB workspace to time up to 32 `cuBLASLt` Tensor Core algorithms against `cublasGemmEx` per `(M, N, K, format)` — both direct BF16 (`270.7 TFLOP/s` on A100) and `dequant + cuBLASLt` (`drex_dequant_{q8a,q4k_v2,q6ka}_to_bf16` → BF16 Tensor Cores, beating vLLM 6×–18× on Q8_0/Q4_K_M prefill).
  - **Ampere BF16 Tensor Core FlashAttention-2 (`162.4 TFLOP/s` at `S = 8192`):** Dynamically selects across `drex_fa2_tc_d128_{32x32,64x32,64x64_causal,128x64_4w_causal}` and `d64_64x64` (`mma.sync.m16n8k16`, XOR smem swizzle, `cp.async`, `PreferredSharedMemoryCarveout=100`, reversed-Q causal grid, branchless full-tile loads, warp-level `__any_sync` lazy softmax rescaling, and `sliding_window == 0 || sliding_window >= max_seq` fast-path dispatch).
  - **Zero-Spill 128-bit Split-KV FlashDecoding v3 (`drex_flash_decode_gqa_v2` + `drex_flash_decode_reduce_v2`):** 16 threads/head GQA lockstep execution (`0` smem, `0` barriers, `exp2f` EX2), autotuning `num_splits` up to `256` across `kv = 64..8192` (`kv=8192` decode attention `33.5 µs/layer` on A100).
- **Full-Model Fusion, Zero-Copy GPU Embeddings & Prefill+Decode CUDA Graphs (`CudaResidentTransformer`):**
  - **1-Block-Per-Token Fused Bias+RoPE+KV-Scatter (`drex_rope_kv_scatter_packed_qkv_fast`):** Shared `cos`/`sin` load once per token + 128-bit `uint4` loads/stores across Q/K/V (`81 µs` → `39 µs` at `M=8192`), plus single-pass register-cached Residual+RMSNorm (`D <= 2048`).
  - **Zero-Copy GPU Token Embedding (`forward_tokens_greedy`):** For tied `embedding_` / `lm_head_` weights (`BF16`, `Q8_0`, `Q6_K`), uploads 4-byte token IDs instead of hidden matrices and runs `drex_embed_lookup_{bf16,q8a,q6ka}` directly on resident VRAM weights (`16 µs` for 8,192 tokens, 0 extra VRAM).
  - **Bucketed Prefill & Decode CUDA Graph Cache (`graph_cache_`):** Captures full prefill passes (`past_len == 0, seq_len = 16..8192`), single `M=1` decode (including GPU embedding), bucketed batch decode (`B in {1, 2, 4, 8, 16, 32}`), and speculative verification (`seq_len <= 16`).
  - **Multi-GPU Tensor-Parallel Resident Engine (`MultiGpuCudaResidentTransformer`):** Shards column-parallel / row-parallel projections and KV heads across `G >= 2` CUDA GPUs with P2P/NVLink `cuMemcpyPeerAsync`.
  - See [Book 15](BOOK_15_DYNAMIC_CUDA_ENGINE_VS_VLLM.md) for the full A100 dynamic tuning analysis and 45/45 benchmark vs. vLLM 0.19.1.

### 3.5 AMD ROCm / HIP Backend (`drex/kernels/gpu/rocm/rocm_backend.cpp`)
Loaded dynamically via `libamdhip64.so` / `amdhip64.dll` + `libhiprtc.so` + `librocblas.so` (zero compile-time ROCm SDK required, caches HSACO on disk keyed by `(dev_ordinal, FNV-1a(source))`):
- Supports `BF16` (`16×16` LDS tiled GEMM + `rocblas_gemm_ex` Matrix Core fast path for `M >= 8`), `F16`, `FP8_E4M3`, `INT8_SCALED`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `IQ4_NL`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, plus `drex_flash_gqa_bf16`.
- **`RocmResidentTransformer` (`kHipResidentSrc1` / `kHipResidentSrc2`):** Runs portable shared-memory reductions (`warpSize` 32 RDNA3/4 & 64 Instinct CDNA safe) for `drex_res_rmsnorm`, `drex_res_fused_res_norm`, `drex_res_add_bf16`, `drex_res_swiglu_bf16`, `drex_res_rope_kv`, `drex_res_flash_gqa`, `drex_res_gather_rows`, and 2-stage argmax completely inside device VRAM.

---

## 4. NPU Accelerator Backends

### 4.1 Windows DirectML Backend (`drex/kernels/npu/directml/directml_backend.cpp`)
Loaded dynamically via `d3d12.dll` + `dxgi.dll` + `DirectML.dll` (zero Windows SDK / DirectML NuGet required at runtime):
- Enumerates both **MCDM Compute-Only NPUs** (Intel Core Ultra AI Boost, Qualcomm Snapdragon X Elite Hexagon, AMD Ryzen AI XDNA — via `DXCore` / `DXGI` adapter discovery) and **D3D12 hardware GPUs**.
- Packs `BF16` weights once into **IEEE `FP16` (`DML_TENSOR_DATA_TYPE_FLOAT16`)** inside `upload_weight_shard()` (`cached_shard->is_fp16 = true`).
- Compiles a persistent **`DML_OPERATOR_GEMM`** (`TransB = DML_MATRIX_TRANSFORM_TRANSPOSE`) with `DML_EXECUTION_FLAG_ALLOW_HALF_PRECISION_COMPUTATION`, executes asynchronously on a `D3D12_COMMAND_LIST_TYPE_COMPUTE` queue, and synchronizes via `ID3D12Fence` (`max_err = 0.00195` live verified on Windows).

### 4.2 Qualcomm Hexagon HTP NPU (`drex/kernels/npu/qnn_htp/qnn_htp_backend.cpp`)
- Detects Snapdragon 8 Elite (Hexagon HTP **v79**, 8 MB VTCM, 75 TOPS INT4 / 45 TOPS INT8), 8 Gen 3 (**v75**), and 8 Gen 2 (**v73**) via Android `ro.soc.model` / `/sys/devices/soc0/soc_id` and `libcdsprpc.so`.
- Official `com.qualcomm.qti:qnn-runtime:2.53.0` AAR is bundled directly inside `dreX_AI.apk`, shipping `libQnnHtp.so`, `libQnnHtpPrepare.so`, `libQnnHtpV79Skel.so`/`Stub.so`, and setting `ADSP_LIBRARY_PATH` in `MainActivity.kt`.
- Under `#if defined(DREX_HAS_QNN_SDK)` (activated by passing `-DDREX_QNN_SDK_ROOT=<path-to-qairt>` to CMake/Gradle), wires full QNN Graph execution: `QnnBackend_create` → `QnnDevice_create` → `QnnContext_create` → `QnnGraph_create` → W8A16 static weight quantization → `QnnGraph_addNode("MatMul", transpose_in1=1)` → `QnnGraph_finalize` → `QnnGraph_execute`. Without QAIRT headers, safely validates `libQnnHtp.so` + `QnnInterface_getProviders` and falls back cleanly to CPU+Adreno GPU.

### 4.3 Hailo-8 / Hailo-8L / Hailo-10H NPU (`drex/kernels/npu/hailo/hailo_backend.cpp`)
- Built for **Raspberry Pi 5 + AI HAT+ (Hailo-8L 13 TOPS / Hailo-8 26 TOPS)**, **AI HAT+ 2 (Hailo-10H 40 TOPS GenAI NPU)**, and Linux/Windows PCIe Hailo cards.
- **Native HailoRT Mode (`DREX_HAS_HAILORT=1`):** Auto-detected by `CMakeLists.txt` when `sudo apt install hailo-all` is present. Uses `hailort::VDevice::create()`, loads precompiled `.hef` linear tiles from `DREX_HAILO_HEF_DIR` (`linear_<N_slice>x<K>.hef` or `linear_<M>x<N_slice>x<K>.hef`), configures `HAILO_FORMAT_TYPE_FLOAT32` input/output bindings, and dispatches **`ConfiguredInferModel::run_async()`** asynchronously over PCIe DMA.
- **Zero-Dependency Portable Mode:** Dynamically probes `libhailort.so` / `hailort.dll` and `/dev/hailo*` PCIe sysfs (`device`, `current_link_speed`, `current_link_width`) so `drex_probe` accurately models PCIe Gen2/Gen3 DMA bandwidth even without SDK headers.

---

## 5. Transformer & Attention Kernels (`include/drex/components/` & `simd_ops.hpp`)

- **Fused Residual + RMSNorm (`rms_norm.hpp`):** Single-pass residual add + vectorized `f32` sum-of-squares + fast `rsqrt` + `bf16` gamma multiply (halves activation DRAM traffic vs two separate passes).
- **Rotary Position Embeddings (`rope.hpp`):** Precomputed `cos`/`sin` tables for 1D RoPE (LLMs), 2D Vision RoPE (ViT), and 3D M-RoPE (Qwen2-VL / Qwen2.5-VL multimodal temporal+height+width positions).
- **Fused Gate + Up + SwiGLU (`swiglu_ffn.hpp`):** Vectorized `silu(gate) * up` using polynomial `expf` approximation inside SIMD registers.
- **FlashAttention-2 Block-Tiled Online-Softmax GQA (`kernels.hpp` + GPU OpenCL/Vulkan/CUDA/Metal):**
  - **CPU (`drex::ops::flash_gqa_bf16`):** Tiles the KV sequence into blocks of `B_c` tokens (`16`, `32` or `64`, measured per machine by `drex_probe` Stage 3 and stored as `AttentionProfile::cpu_tile_bc`; `32` when unprobed), computing `B_c` Q·K dot products with `t + 2` software prefetching, rescaling the output accumulator **once per tile** (`B_c`× fewer rescales), and running vectorized `fast_exp` + `axpy_f32_bf16` across **AVX-512, AVX2, and ARM64 NEON** (also vectorizing `add_inplace_bf16`, `gelu_tanh_inplace_bf16`, and `apply_rope_half_split_bf16` on ARM64 NEON).
  - **GPU (`execute_flash_gqa` across OpenCL, Vulkan SPIR-V, CUDA NVRTC, and Apple Metal MSL):** 64-thread workgroup per `(head, qi)` with `B_c = 32` shared-memory online-softmax tiling (`head_dim <= 256`, zero $O(S^2)$ matrix). Roofline-guarded via `RuntimePlanner::set_flash_gqa_hook` so short contexts stay zero-overhead on CPU while long contexts offload automatically to the fastest GPU. With a v6 profile the hook compares measured CPU vs GPU attention GFLOP/s at the model's `head_dim` plus the measured transfer cost (`h2d`/`d2h` bandwidth, KV-sync latency) instead of the old fixed `+150 µs` overhead and `0.75×` threshold (live verified at `max_err = 4.77e-7` on both OpenCL and Vulkan).
- **Gated DeltaNet (`gated_deltanet.hpp`):** Recurrent linear-attention state update for Qwen3.5 / 3.6 / 3.8 3:1 hybrid layers ($O(1)$ per-token memory regardless of context length), with `hetero_fn` GPU/NPU offload for `in_proj_qkvz`, `in_proj_ba`, and `out_proj`.
- **Grouped-GEMM MoE (`moe_ffn.hpp`):** For `M > 1` prefill/batching, buckets tokens by active expert and runs compact multi-token GEMMs (`hetero_fn` routed to GPU/NPU when available) alongside softmax or DeepSeek sigmoid routing (`routing_bias` + `routed_scaling_factor`).

---

## 6. Long-Context Attention, KV Quantization & PagedAttention Kernels (Steps 3–4)

- **KV-Cache Quantization (`kv_cache.hpp`, `kernels.hpp`, `cuda_backend.cpp`):**
  - Supports `BF16`, `INT8` (1 B/elem + `fp32` head-slice scale), `FP8_E4M3` (E4M3FN byte + L1 256-entry LUT), and `Q4_0` (0.5 B/elem packed nibbles + `fp32` scale).
  - Executed by `ops::flash_gqa_quant_kv` on CPU and `drex_kv_scatter_int8` / `drex_kv_scatter_q4_0` / `drex_flash_gqa_resident_quant` inside `CudaResidentTransformer`.
- **Split-KV FlashDecoding (`kernels.hpp`, `cuda_backend.cpp`, `cuda_fast_kernels.hpp`):**
  - Eliminates GPU/CPU under-utilization at `M == 1`, long context (on CPU from `kv_len >= AttentionProfile::split_kv_min_len`, default `256`, with at most `split_kv_max_splits` splits — both probed per machine; on CUDA via zero-spill 128-bit `drex_flash_decode_gqa_v2` + 8-warp `drex_flash_decode_reduce_v2` autotuning up to `256` splits across `kv = 64..8192` inside split-bucketed CUDA Graphs, plus quantized-KV fallback `drex_flash_decoding_split_kv`): partitions KV length across parallel blocks/workers and combines `(max_logit, lse, weighted_v)` with exact online log-sum-exp rescaling.
- **True PagedAttention Kernel (`paged_kv_cache.hpp`, `gqa_attention.hpp`, `resident_engine.hpp`):**
  - `ops::flash_gqa_paged_bf16` (CPU) and `IResidentTransformer::forward_paged_greedy` (`CudaResidentTransformer` block-table lookup over 16-token KV pages) eliminate contiguous `[max_batch, max_seq]` padding waste and feed `ContinuousBatchScheduler::paged_worker_loop`.
- **Universal Decoder & Vision/Diffusion Kernel Extensions:**
  - **Gemma 1 / 2 / 3 & Mistral:** `ops::flash_gqa_bf16` and `CudaResidentTransformer` support GeGLU (`gelu_tanh(gate) * up`) and zero-centered `1 + w` RMSNorm (Gemma 1–3), plus `sliding_window`, `attn_logit_softcap` (`tanh(s / cap) * cap`), and `attn_scale_override` (Gemma 2–3 & Mistral).
  - **DeepSeek-V2/V3/R1 (`mla_attention.hpp`):** `MlaAttention` + `MlaCache` project latent vectors `(c_kv, k_pe)` and attend directly over compressed latent state.
  - **Phi-3 / Phi-4 (`quant_weights.hpp`):** Zero-copy `QuantLinearWeight::slice_rows` splits fused `qkv_proj`/`gate_up_proj` weights without extra allocation.
  - **Vision & VAE (`vision_encoder.hpp`, `vae_qwen_image.hpp`):** Offloads ViT blocks and 2D/3D VAE `conv2d_bf16_f32` to GPU/NPU via `hetero_fn` + parallelized `vae_channel_rmsnorm_silu`.

---

## 7. Next-Level NPU Kernels: Hexagon VTCM Block Fusion, `NpuBinaryCache` & OpenVINO/DirectML (Step 5)

- **Hexagon HTP Native W4A16/W8A16 & `FP16`/`UFIXED16` (`qnn_htp_backend.cpp`, `npu_cache.hpp`):**
  - **Activation Precision (`DREX_QNN_ACT`):** Switches `QnnHtpBackend` inputs/outputs from heavy `FLOAT_32` casts to native `FLOAT_16` (default) or dynamic asymmetric `UFIXED_POINT_16`, configured alongside `QnnHtpGraph_CustomConfig_t` (8 MB VTCM SRAM, FP16 precision, graph optimization level 3).
  - **Weight Packing:** 4-bit formats (`GGUF_Q4_0`, `Q4_1`, `Q4_K`, `IQ4_NL`, `IQ4_XS`, `ST_AWQ_INT4`, `ST_GPTQ_INT4`, `ST_MXFP4`) pack into `QNN_DATATYPE_SFIXED_POINT_4` (`W4A16`), halving HTP DRAM traffic vs `SFIXED_POINT_8` (`W8A16`) used for `BF16`/`F16`/`F32`/`Q8_0`/`Q5_*`/`Q2_K`/`Q3_K`/`Q6_K`/`FP8`/`INT8`.
  - **Resident Transformer Block Fusion (`QnnHtpResidentTransformer`):** Fuses `RMSNorm -> QKV` (`drex_qkv_l{l}`) and `Residual -> RMSNorm -> SwiGLU -> Residual` (`drex_ffn_l{l}`) inside 8 MB VTCM SRAM so intermediate tensors stay on-chip.
  - **Zero-Compile Startup (`NpuBinaryCache`):** Serializes compiled `QnnContext` graphs via `contextGetBinary` into `<DREX_NPU_CACHE_DIR>/*.qnnbin` with FNV-1a 64-bit model/config hashes and reloads instantaneously on subsequent runs via `contextCreateFromBinary` + `graphRetrieve`.
- **OpenVINO & DirectML Polish:**
  - `OpenVinoBackend` wires `"CACHE_DIR"` via `ov_core_set_property` for instant zero-compile NPU/iGPU startup across all GGUF/SafeTensors formats.
  - `DirectMLBackend` supports every DREX `WeightFormat` universally via `dequantize_row_to_bf16` -> resident `FP16` packing.
