# drex/kernels/gpu: GPU backends

One folder per API. Each backend implements `hal::IComputeBackend` (offloaded ops, profiling, tuned-profile
application) and most also `hal::IResidentTransformer` (the whole forward pass on the device, no host round trips).

| Folder | API | Runtime loaded at start-up | Notes |
|---|---|---|---|
| [`cuda/`](cuda/README.md) | NVIDIA CUDA | `libcuda`, NVRTC, cuBLAS/cuBLASLt | NVRTC kernels in `cuda_fast_kernels.hpp`, per-input-size autotuning (`cuda_tuning.hpp`), CUDA Graphs, multi-GPU TP |
| [`rocm/`](rocm/README.md) | AMD ROCm/HIP | `amdhip64`, hipRTC, rocBLAS | |
| [`opencl/`](opencl/README.md) | OpenCL 1.2+ | `OpenCL` ICD (`opencl_dyn.hpp`) | Adreno/Intel `image2d_t` paths |
| [`vulkan/`](vulkan/README.md) | Vulkan compute | `vulkan-1` (`vulkan_dyn.hpp`) | AOT SPIR-V from `shaders/` (`vulkan_spirv.hpp`, generated) |
| [`metal/`](metal/README.md) | Apple Metal | framework | Apple builds only (`metal_backend.mm`) |

**Depends on:** hal. **Used by:** planner and execution through `hal::BackendRegistry`.
**Extend:** [docs/extending/add-gpu-npu-backend.md](../../../docs/extending/add-gpu-npu-backend.md).
**Tests:** [`tests/hal/`](../../../tests/hal/) (start-up, parity, resident decode; Vulkan/OpenCL run on software
drivers when no GPU is present, CUDA/ROCm/Metal skip without hardware).

## GPU Compute Kernels (Mobile & Desktop)

### OpenCL Backend (`drex/kernels/gpu/opencl/opencl_backend.cpp`)
Loaded dynamically via `OpenCL.dll` / `libOpenCL.so` (zero SDK required). Compiles embedded 5-part OpenCL C kernels once and caches the driver-compiled machine binary (`CL_PROGRAM_BINARIES`) on disk keyed by `(device_name, driver_version, source_length)` for near-instant subsequent startups. The workgroup size (`wg_x`/`wg_y`) and `image2d_t` choice that `drex_probe` measures are re-applied in every process through `apply_tuned_profile()` (before schema v6 a fresh process reset them to `16` and buffers).

**Embedded Kernels & Resident Engine (`OpenCLResidentTransformer`):**
1. **`drex_nop` & `drex_bw_stream`:** Measure true command-queue launch latency (µs) and cold-DRAM / VRAM `float4` streaming bandwidth (GB/s).
2. **`drex_gemm_bf16`, `drex_gemm_bf16_tiled` & `drex_gemm_bf16_img`:** Global baseline, **16×16×16 `__local` tiled GEMM**, and **Adreno / Intel `image2d_t` texture-cache GEMM** (`read_imageui` with `CL_RGBA` + `CL_UNSIGNED_INT16`), achieving **184.4 GF/s** live on Iris Xe.
3. **`drex_gemv_bf16_wg`, `drex_gemv_q8_0_wg`, `drex_gemv_q4_0_wg`:** **64-thread workgroup-reduced Decode GEMV** (`M == 1`) with 6-step `__local float smem[64]` tree reduction.
4. **Full Format Matrix & FlashGQA:** Native GPU kernels across `BF16`, `F16` (`drex_gemm_f16`), `FP8_E4M3` (`drex_gemm_fp8_e4m3`), `INT8_SCALED` (`drex_gemm_int8_scaled`), `GGUF_Q8_0`, `GGUF_Q4_0`, `GGUF_Q5_0` (`drex_gemm_q5_0`), `GGUF_Q4_K`, `GGUF_Q5_K`, `GGUF_Q6_K`, plus `drex_flash_gqa_bf16` (live verified at `max_rel <= 0.0048`).
5. **Zero-Host-Sync Resident Engine (`kOpenClKernelsSrcPart5` → `OpenCLResidentTransformer`):** Keeps hidden states and KV cache (`[B, L, nkv, max_seq, hd]`) resident on the OpenCL command queue with `drex_res_rmsnorm`, `drex_res_fused_res_norm`, `drex_res_add_bf16`, `drex_res_swiglu_bf16`, `drex_res_rope_kv`, `drex_res_flash_gqa`, `drex_res_gather_rows`, `drex_argmax_stage1_bf16` / `drex_argmax_stage2`, and `drex_res_bf16_to_f32` — single `clEnqueueReadBuffer` only for final tokens/logits (`prefill_max_err = 0.00098 BF16 / 0.00586 Q4_0` live on Intel Iris Xe).

### Vulkan Compute Backend (`drex/kernels/gpu/vulkan/`)
Loaded dynamically via `vulkan-1.dll` / `libvulkan.so` (universal across Android Mali/Adreno/Xclipse, Raspberry Pi 4/5 Mesa `v3dv`, Windows, and Linux). All 33 GLSL 450 shaders in `drex/kernels/gpu/vulkan/shaders/` are AOT-compiled with `glslc -O` into `drex/kernels/gpu/vulkan/vulkan_spirv.hpp` (zero runtime GLSL compiler dependency!).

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

### Apple Metal Backend (`drex/kernels/gpu/metal/metal_backend.mm`)
Compiled on macOS/iOS with `-framework Metal -framework Foundation`:
- Uses `MTLResourceStorageModeShared` so Apple Silicon's Unified Memory Architecture (M1/M2/M3/M4) shares physical pages between CPU and GPU with **zero H2D/D2H copies**.
- **Full Format & FlashGQA MSL Coverage:** `drex_nop`, `drex_bw_stream`, `drex_gemm_bf16`, `drex_gemm_f16`, `drex_gemm_fp8_e4m3`, `drex_gemm_int8_scaled`, `drex_gemm_q8_0`, `drex_gemm_q4_0`, `drex_gemm_q5_0`, `drex_gemm_q4_k`, `drex_gemm_q5_k`, `drex_gemm_q6_k`, and `drex_flash_gqa_bf16`.
- **Single-CommandBuffer Resident Engine (`MetalResidentTransformer`):** Encodes all layer RMSNorms, linears, RoPE+KV scatter, FlashGQA, SwiGLU, residual adds, last-row gather, and 2-stage argmax (`kMetalResidentKernelsSrc`) into **one serial `MTLComputeCommandEncoder` inside one `MTLCommandBuffer`**.

### NVIDIA CUDA Backend (`drex/kernels/gpu/cuda/cuda_backend.cpp`, `drex/kernels/gpu/cuda/cuda_fast_kernels.hpp`)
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
  - See the [A100 case study](../../../docs/case-studies/cuda-engine-vs-vllm.md) for the full A100 dynamic tuning analysis and 45/45 benchmark vs. vLLM 0.19.1.

### AMD ROCm / HIP Backend (`drex/kernels/gpu/rocm/rocm_backend.cpp`)
Loaded dynamically via `libamdhip64.so` / `amdhip64.dll` + `libhiprtc.so` + `librocblas.so` (zero compile-time ROCm SDK required, caches HSACO on disk keyed by `(dev_ordinal, FNV-1a(source))`):
- Supports `BF16` (`16×16` LDS tiled GEMM + `rocblas_gemm_ex` Matrix Core fast path for `M >= 8`), `F16`, `FP8_E4M3`, `INT8_SCALED`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `IQ4_NL`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, plus `drex_flash_gqa_bf16`.
- **`RocmResidentTransformer` (`kHipResidentSrc1` / `kHipResidentSrc2`):** Runs portable shared-memory reductions (`warpSize` 32 RDNA3/4 & 64 Instinct CDNA safe) for `drex_res_rmsnorm`, `drex_res_fused_res_norm`, `drex_res_add_bf16`, `drex_res_swiglu_bf16`, `drex_res_rope_kv`, `drex_res_flash_gqa`, `drex_res_gather_rows`, and 2-stage argmax completely inside device VRAM.

---
