# Book 5: Kernels — CPU SIMD/AMX, GPU OpenCL/Vulkan/Metal/CUDA & NPU Execution

> **Source Files Covered:**
> - CPU Core: `include/drex/core/gemm.hpp`, `include/drex/core/microkernels.hpp`, `include/drex/core/pack_b.hpp`, `include/drex/core/quant_weights.hpp`, `include/drex/core/simd_ops.hpp`, `include/drex/core/amx_kernels.hpp`
> - GPU Backends: `src/backends/opencl/opencl_backend.cpp`, `src/backends/vulkan/vulkan_backend.cpp`, `src/backends/vulkan/shaders/*.comp`, `src/backends/vulkan/vulkan_spirv.hpp`, `src/backends/metal/metal_backend.mm`, `src/backends/cuda/cuda_backend.cpp`
> - NPU Backends: `src/backends/npu/directml_backend.cpp`, `src/backends/npu/qnn_htp_backend.cpp`, `src/backends/npu/hailo_backend.cpp`
> - Transformer Ops: `include/drex/components/{rms_norm.hpp,rope.hpp,swiglu_ffn.hpp,gqa_attention.hpp,gated_deltanet.hpp,moe_layer.hpp}`

In an LLM or Diffusion Transformer, **90%–98% of all floating-point operations and memory traffic** occur inside linear projections:
$$Y_{[M \times N]} = X_{[M \times K]} \cdot W_{[N \times K]}^T + b_{[N]}$$
DREX v4.0 treats this single equation as a multi-backend, hardware-specialized pipeline where **CPU, GPU, and NPU execute disjoint output row ranges $[r_{\text{begin}}, r_{\text{begin}} + r_{\text{count}})$ concurrently** using the fastest kernel available on each silicon block.

---

## 1. Unified Dispatch Entry Point (`include/drex/core/quant_weights.hpp`)

Every quantized or `BF16` linear projection in `Qwen2Model`, `Qwen3MoE`, `Qwen3.5 Hybrid`, `Qwen2-VL`, and `Qwen-Image-2.1` flows through:
```cpp
drex::ops::linear_quant_bf16_out(Y, X, weight, bias, planner, pool);
```

Inside `linear_quant_bf16_out`, DREX evaluates **four distinct execution tiers**:

1. **Tier 0 — Heterogeneous Multi-Device Hook (`planner.has_hetero_hook()`):**
   - If `DrexRuntime` registered a `HeterogeneousPlanner` + `WeightShardCache` hook (default in v4.0 whenever any GPU or NPU is discovered), control enters `MultiDeviceDispatcher::execute_linear_bf16_out(...)` (`include/drex/hal/dispatcher.hpp`).
   - The Roofline solver evaluates all 7 non-empty subsets of `{CPU, GPU, NPU}` in $O(1)$ time.
   - If the optimal plan is **CPU-only** (e.g., small decode layers where GPU/NPU launch latency $c_d$ exceeds CPU runtime), it immediately falls straight through to Tier 1/2/3 with zero allocation overhead.
   - If the optimal plan splits across GPU and/or NPU, it launches async GPU/NPU tickets on disjoint row ranges `[0 .. npu_rows)`, `[npu_rows .. npu_rows + gpu_rows)`, runs the CPU's disjoint shard `[cpu_begin .. N)` immediately on the local `ThreadPool` (using cached per-shard `Pack-B`/`VNNI` weights!), and then calls `wait()` on each accelerator ticket. If any accelerator returns an error (`DeviceLost`, `UnsupportedDtype`, etc.), the CPU transparently computes the failed shard so inference **never fails or loses accuracy**.
2. **Tier 1 — Decode GEMV (`M == 1`):**
   - Completely memory-bandwidth bound ($\text{AI} \le 2$ FLOP/byte).
   - Dispatches to `optimal_gemv_threads` (capped to avoid cross-cluster cache coherence thrashing) and unrolls `gemv_nr` output rows simultaneously (typically `4` or `8`) so each input activation vector $x_k$ is loaded into registers **once** and reused across `gemv_nr` weight rows.
3. **Tier 2 — 3-Level Cache-Blocked CPU GEMM (`M > 1`):**
   - Compute-bound prefill and batched decode ($B \ge 2$).
   - Tiles the loop nest into `MC × KC` (L2-resident activation panel), `NC × KC` (L3-resident weight panel), and `MR × NR` (register-resident FMA accumulator tile).
   - Uses `BF16_VNNI2` (`vdpbf16ps` / `vbfmmlaq_f32`), `Q8_VNNI4` (`vpdpbusd` / `vdotq_s32` / `vmmlaq_s32`), `AMX` (`_tile_dpbf16ps` / `_tile_dpbssd`), or `Pack-B` contiguous panels when enabled.
4. **Tier 3 — Zero-Copy Direct GGUF Dequant-on-the-Fly Microkernels:**
   - When weights stay untouched in mmap (`Q8_0`, `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`), DREX dequantizes directly inside SIMD registers (`AVX-512`, `AVX2`, `ARM64 NEON/DotProd/I8MM/SVE2`) without ever materializing an unpacked `FP32` or `BF16` matrix in RAM.

---

## 2. CPU SIMD & Matrix Microkernels

### 2.1 Register-Blocked GEMM (`include/drex/core/microkernels.hpp`)
`gemm_nt_micro_f32_bf16<MR, NR, UNROLL, PREFETCH_BYTES>` keeps an entire `MR × NR` tile of `float32` accumulators live in vector registers across the `K` loop:
- **AVX-512 (`zmm0`–`zmm31`, 32 × 512-bit regs):** 16 `f32` lanes per register; supports `MR = 6..16`, `NR = 16..32`.
- **AVX2 (`ymm0`–`ymm15`, 16 × 256-bit regs):** 8 `f32` lanes per register; typically `MR = 6`, `NR = 16` (12 accumulator regs + 4 scratch regs, zero register spills!).
- **ARM64 NEON (`v0`–`v31`, 32 × 128-bit regs):** 4 `f32` lanes per register; `MR = 4..8`, `NR = 8..16` with `vdotq_s32` (DotProd), `vmmlaq_s32` (I8MM 2×8 × 8×2 matrix-multiply-accumulate), and `vbfmmlaq_f32` (BF16).
- **ARM64 SVE / SVE2:** Vector-length-agnostic `svfloat32_t` predicated loops (`svwhilelt_b32`) handling arbitrary tail sizes without scalar cleanup code.

### 2.2 Intel AMX Tile Kernels (`include/drex/core/amx_kernels.hpp`)
On 4th/5th/6th Gen Intel Xeon (`DREX_ISA=amx`), DREX uses the 8 hardware 2D tile registers (`tmm0`–`tmm7`, each 1 KB = `16 × 64` bytes):
- `AMX-BF16`: `_tile_loadd` + `_tile_dpbf16ps` computes `16 × 16` output `f32` tiles from `16 × 32` `bf16` inputs per instruction (1024 FLOPs per cycle per core).
- `AMX-INT8`: `_tile_dpbssd` computes `16 × 16` `int32` tiles from `16 × 64` `int8` inputs (2048 INT8 OPs per cycle per core).

### 2.3 Quantized GGUF Block Layouts Supported Natively (CPU + GPU)

| Format | Block Elements | Bytes / Block | Effective Bits/Weight | Structure |
|---|---:|---:|---:|---|
| `BF16` | 1 | 2 | 16.00 | IEEE bfloat16 (`uint16_t` upper 16 bits of `float32`) |
| `GGUF_Q8_0` | 32 | 34 | 8.50 | `fp16 d` (2B) + `int8 qs[32]` (32B) |
| `GGUF_Q4_0` | 32 | 18 | 4.50 | `fp16 d` (2B) + `uint8 qs[16]` (32 4-bit nibbles, offset `-8`) |
| `GGUF_Q5_0` | 32 | 22 | 5.50 | `fp16 d` (2B) + `uint32 qh` (4B, 5th bit) + `uint8 qs[16]` (offset `-16`) |
| `GGUF_Q4_K` | 256 | 144 | 4.50 | `fp16 d, dmin` (4B) + 6-bit packed `scales[12]` + `uint8 qs[128]` (8 sub-blocks of 32) |
| `GGUF_Q5_K` | 256 | 176 | 5.50 | `fp16 d, dmin` (4B) + `scales[12]` + `uint8 qh[32]` (5th bit) + `uint8 qs[128]` |
| `GGUF_Q6_K` | 256 | 210 | 6.56 | `uint8 ql[128]` + `uint8 qh[64]` + `int8 scales[16]` + `fp16 d` (2B at offset 208) |

> **CPU AVX2-VNNI4 Fast Paths (`quant_weights.hpp`):** In addition to `Q4_0`, `Q8_0`, and packed `Q8_VNNI4`, DREX v4.1 includes `dpbusd256_u8s8` 4-row + 1-row kernels (`dot4_q5_0_act_q8`, `dot4_q4_k_act_q8`, `dot4_q6_k_act_q8`, plus `dot1_*` tails) so `GGUF_Q5_0`, `GGUF_Q4_K`, and `GGUF_Q6_K` quantizations stream directly through AVX-VNNI integer dot units (`max_rel = 0.0067–0.0106`).

---

## 3. GPU Compute Kernels (Mobile & Desktop)

### 3.1 OpenCL Backend (`src/backends/opencl/opencl_backend.cpp`)
Loaded dynamically via `OpenCL.dll` / `libOpenCL.so` (zero SDK required). Compiles embedded OpenCL C kernels once and caches the driver-compiled machine binary (`CL_PROGRAM_BINARIES`) on disk keyed by `(device_name, driver_version, source_length)` for near-instant subsequent startups.

**Embedded Kernels (10 total):**
1. **`drex_nop` & `drex_bw_stream`:** Measure true command-queue launch latency (µs) and cold-DRAM / VRAM `float4` streaming bandwidth (GB/s).
2. **`drex_gemm_bf16`:** Coalesced global-buffer `BF16` GEMM baseline.
3. **`drex_gemm_bf16_tiled`:** **16×16×16 `__local` shared-memory tiled GEMM** (`__local float As[16][16], Bs[16][16]`). Loads each input/weight tile once from DRAM into on-chip local memory, cutting global memory traffic by **16×** during prefill ($M \ge 16$).
4. **`drex_gemm_bf16_img`:** **Adreno / Intel `image2d_t` texture-cache GEMM** (`read_imageui` with `CL_RGBA` + `CL_UNSIGNED_INT16` = 4 `bf16` weights per 64-bit texel read). Routes weight streaming through the GPU's dedicated read-only L1 texture cache (`TP` on Qualcomm Adreno 830 / sampler cache on Intel Iris Xe), achieving **184.4 GF/s** live on Iris Xe!
5. **`drex_gemv_bf16_wg`, `drex_gemv_q8_0_wg`, `drex_gemv_q4_0_wg`:** **64-thread workgroup-reduced Decode GEMV** (`M == 1`). Each workgroup of 64 threads cooperates on a single output row `n`, striding across `K` by 64 (or blocks by 64) for coalesced 128-byte memory transactions, followed by a 6-step `__local float smem[64]` parallel tree reduction (`32 → 16 → 8 → 4 → 2 → 1`). Automatically dispatched whenever `desc.M == 1`!
6. **`drex_gemm_q8_0`, `drex_gemm_q4_0`, `drex_gemm_q4_k`, `drex_gemm_q5_k`, `drex_gemm_q6_k`:** Direct dequant-in-register GPU kernels for **all 6 GGUF weight formats**, verified **bit-exact (`max_err = 0`)** against CPU reference kernels.

**Autotuned Kernel Selection (`profile_device()`):**
During hardware profiling, `OpenCLBackend` benchmarks `drex_gemm_bf16`, `drex_gemm_bf16_tiled`, and `drex_gemm_bf16_img` across workgroup sizes (`8×8`, `16×16`, `32×8`) and automatically locks onto the empirically fastest path (`use_image2d_` vs `use_tiled_`).

### 3.2 Vulkan Compute Backend (`src/backends/vulkan/`)
Loaded dynamically via `vulkan-1.dll` / `libvulkan.so` (universal across Android Mali/Adreno/Xclipse, Raspberry Pi 4/5 Mesa `v3dv`, Windows, and Linux). All 9 GLSL 450 shaders in `src/backends/vulkan/shaders/` are AOT-compiled with `glslc -O` into `src/backends/vulkan/vulkan_spirv.hpp` (zero runtime GLSL compiler dependency!):

| Shader File | Pipeline Handle | Workgroup | Purpose & Dispatch Rule |
|---|---|---|---|
| `drex_nop.comp` | `pipe_nop_` | `1×1×1` | Dispatch & queue fence latency probe |
| `drex_bw_stream.comp` | `pipe_bw_` | `256×1×1` | `uvec4` streaming memory bandwidth probe |
| `drex_gemm_bf16.comp` | `pipe_bf16_` | `16×16×1` | **16×16 `shared` memory tiled `BF16` GEMM** (`M > 1`) |
| `drex_gemv_bf16.comp` | `pipe_gemv_bf16_` | `64×1×1` | **64-thread `shared` tree-reduced Decode GEMV** (`M == 1`, dispatches `(N_slice, 1, 1)`) |
| `drex_gemm_q8_0.comp` | `pipe_q8_` | `16×16×1` | Direct `GGUF_Q8_0` (`34B/32`) dequant GEMM |
| `drex_gemm_q4_0.comp` | `pipe_q4_` | `16×16×1` | Direct `GGUF_Q4_0` (`18B/32`) dequant GEMM |
| `drex_gemm_q4_k.comp` | `pipe_q4k_` | `16×16×1` | Direct `GGUF_Q4_K` (`144B/256`) dequant GEMM |
| `drex_gemm_q5_k.comp` | `pipe_q5k_` | `16×16×1` | Direct `GGUF_Q5_K` (`176B/256`) dequant GEMM |
| `drex_gemm_q6_k.comp` | `pipe_q6k_` | `16×16×1` | Direct `GGUF_Q6_K` (`210B/256`) dequant GEMM |
| `drex_flash_gqa_bf16.comp` | `pipe_flash_gqa_` | `64×1×1` | **GPU FlashAttention-2** (`B_c = 32` tiled causal GQA, `head_dim <= 256`, zero $O(S^2)$ matrix) |

> Upgrading `drex_gemm_bf16.comp` to 16×16 `shared` tiling more than doubled live Vulkan throughput on Intel Iris Xe (from ~50 GF/s to **132.4 GF/s**) with **`max_err = 0`** across GEMM, Decode GEMV, and all 3 K-quant shaders!

### 3.3 Apple Metal Backend (`src/backends/metal/metal_backend.mm`)
Compiled on macOS/iOS with `-framework Metal -framework Foundation`:
- Uses `MTLResourceStorageModeShared` so Apple Silicon's Unified Memory Architecture (M1/M2/M3/M4) shares physical pages between CPU and GPU with **zero H2D/D2H copies**.
- Compiles MSL kernels (`drex_gemm_bf16`, `drex_gemm_q8_0`, `drex_gemm_q4_0`, `drex_nop`, `drex_bw_stream`) and dispatches asynchronously via `MTLCommandBuffer` (`[cmd commit]` in `launch_linear_async`, `[cmd waitUntilCompleted]` in `wait`).

### 3.4 NVIDIA CUDA Backend (`src/backends/cuda/cuda_backend.cpp`)
Loaded dynamically via `nvcuda.dll` / `libcuda.so.1` + NVRTC (`nvrtc64_120_0.dll` / `libnvrtc.so`, zero compile-time CUDA SDK headers required):
- **PTX Compilation (`compute_89` / SM 80+ / Blackwell SM 120):** Embedded CUDA C++ kernels compile at runtime to PTX for all supported compute capabilities, driving a dedicated `CUstream` asynchronously (`cuMemcpyHtoDAsync`, `cuLaunchKernel`, `cuMemcpyDtoHAsync`, `cuStreamSynchronize`).
- **Tensor Core Prefill GEMMs (`M >= 8`, `__CUDA_ARCH__ >= 800`):** `drex_tc_gemm_bf16`, `drex_tc_gemm_q8_0`, `drex_tc_gemm_q4_0`, `drex_tc_gemm_q5_0`, `drex_tc_gemm_q4_k`, and `drex_tc_gemm_q6_k` execute `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` directly on Ampere/Ada/Blackwell Tensor Cores (`32×36`-padded shared-memory tiles with on-the-fly dequantization in shared memory). Achieves **`2,247.26 GF/s`** live on RTX 5050 Laptop GPU (`2,173.66 tok/s` prefill on `Qwen2.5-0.5B Q4_K_M`).
- **Coalesced `dp4a` Decode GEMVs (`M <= 4`):** `drex_quantize_x_q8_1` quantizes input activations into `Q8_1` (`40B/32` with precomputed sum compensation), then dispatches warp-cooperative `dp4a.s32.s32` kernels (`drex_gemv_q8_0_dp4a`, `drex_gemv_q4_0_dp4a`, `drex_gemv_q5_0_dp4a`, `drex_gemv_q4_k_dp4a`, `drex_gemv_q6_k_dp4a`) — live verified against CPU reference (`max_rel = 0.00181–0.00699`).
- **Zero-Host-Sync GPU-Resident Transformer + CUDA Graphs (`CudaResidentTransformer`):** For models fitting in VRAM, all transformer weights and BF16 KV caches stay resident on device and execute end-to-end without returning to host between layers:
  - Resident CUDA kernels: `drex_rmsnorm_bf16`, `drex_fused_res_rmsnorm_bf16`, `drex_residual_add_bf16`, `drex_rope_kv_scatter_bf16`, `drex_flash_gqa_resident_bf16`, `drex_swiglu_inplace_bf16`, `drex_gather_last_rows_bf16`, `drex_argmax_stage1_bf16`, `drex_argmax_stage2`, `drex_bf16_to_f32`.
  - **CUDA Graph `M=1` Decode:** Dynamically loads `cuStreamBeginCapture_v2`, `cuStreamEndCapture`, `cuGraphInstantiate_v2`, and `cuGraphLaunch` from `nvcuda.dll`, capturing the entire 24-layer decode step once and replaying it in a single driver launch (**`3.60 ms` p50 / `3.33 ms` min ITL**).

---

## 4. NPU Accelerator Backends

### 4.1 Windows DirectML Backend (`src/backends/npu/directml_backend.cpp`)
Loaded dynamically via `d3d12.dll` + `dxgi.dll` + `DirectML.dll` (zero Windows SDK / DirectML NuGet required at runtime):
- Enumerates both **MCDM Compute-Only NPUs** (Intel Core Ultra AI Boost, Qualcomm Snapdragon X Elite Hexagon, AMD Ryzen AI XDNA — via `DXCore` / `DXGI` adapter discovery) and **D3D12 hardware GPUs**.
- Packs `BF16` weights once into **IEEE `FP16` (`DML_TENSOR_DATA_TYPE_FLOAT16`)** inside `upload_weight_shard()` (`cached_shard->is_fp16 = true`).
- Compiles a persistent **`DML_OPERATOR_GEMM`** (`TransB = DML_MATRIX_TRANSFORM_TRANSPOSE`) with `DML_EXECUTION_FLAG_ALLOW_HALF_PRECISION_COMPUTATION`, executes asynchronously on a `D3D12_COMMAND_LIST_TYPE_COMPUTE` queue, and synchronizes via `ID3D12Fence` (`max_err = 0.00195` live verified on Windows).

### 4.2 Qualcomm Hexagon HTP NPU (`src/backends/npu/qnn_htp_backend.cpp`)
- Detects Snapdragon 8 Elite (Hexagon HTP **v79**, 8 MB VTCM, 75 TOPS INT4 / 45 TOPS INT8), 8 Gen 3 (**v75**), and 8 Gen 2 (**v73**) via Android `ro.soc.model` / `/sys/devices/soc0/soc_id` and `libcdsprpc.so`.
- Official `com.qualcomm.qti:qnn-runtime:2.53.0` AAR is bundled directly inside `dreX_AI.apk`, shipping `libQnnHtp.so`, `libQnnHtpPrepare.so`, `libQnnHtpV79Skel.so`/`Stub.so`, and setting `ADSP_LIBRARY_PATH` in `MainActivity.kt`.
- Under `#if defined(DREX_HAS_QNN_SDK)` (activated by passing `-DDREX_QNN_SDK_ROOT=<path-to-qairt>` to CMake/Gradle), wires full QNN Graph execution: `QnnBackend_create` → `QnnDevice_create` → `QnnContext_create` → `QnnGraph_create` → W8A16 static weight quantization → `QnnGraph_addNode("MatMul", transpose_in1=1)` → `QnnGraph_finalize` → `QnnGraph_execute`. Without QAIRT headers, safely validates `libQnnHtp.so` + `QnnInterface_getProviders` and falls back cleanly to CPU+Adreno GPU.

### 4.3 Hailo-8 / Hailo-8L / Hailo-10H NPU (`src/backends/npu/hailo_backend.cpp`)
- Built for **Raspberry Pi 5 + AI HAT+ (Hailo-8L 13 TOPS / Hailo-8 26 TOPS)**, **AI HAT+ 2 (Hailo-10H 40 TOPS GenAI NPU)**, and Linux/Windows PCIe Hailo cards.
- **Native HailoRT Mode (`DREX_HAS_HAILORT=1`):** Auto-detected by `CMakeLists.txt` when `sudo apt install hailo-all` is present. Uses `hailort::VDevice::create()`, loads precompiled `.hef` linear tiles from `DREX_HAILO_HEF_DIR` (`linear_<N_slice>x<K>.hef` or `linear_<M>x<N_slice>x<K>.hef`), configures `HAILO_FORMAT_TYPE_FLOAT32` input/output bindings, and dispatches **`ConfiguredInferModel::run_async()`** asynchronously over PCIe DMA.
- **Zero-Dependency Portable Mode:** Dynamically probes `libhailort.so` / `hailort.dll` and `/dev/hailo*` PCIe sysfs (`device`, `current_link_speed`, `current_link_width`) so `drex_probe` accurately models PCIe Gen2/Gen3 DMA bandwidth even without SDK headers.

---

## 5. Transformer & Attention Kernels (`include/drex/components/` & `simd_ops.hpp`)

- **Fused Residual + RMSNorm (`rms_norm.hpp`):** Single-pass residual add + vectorized `f32` sum-of-squares + fast `rsqrt` + `bf16` gamma multiply (halves activation DRAM traffic vs two separate passes).
- **Rotary Position Embeddings (`rope.hpp`):** Precomputed `cos`/`sin` tables for 1D RoPE (LLMs), 2D Vision RoPE (ViT), and 3D M-RoPE (Qwen2-VL / Qwen2.5-VL multimodal temporal+height+width positions).
- **Fused Gate + Up + SwiGLU (`swiglu_ffn.hpp`):** Vectorized `silu(gate) * up` using polynomial `expf` approximation inside SIMD registers.
- **FlashAttention-2 Block-Tiled Online-Softmax GQA (`kernels.hpp` + GPU OpenCL/Vulkan/CUDA/Metal):**
  - **CPU (`drex::ops::flash_gqa_bf16`):** Tiles the KV sequence into blocks of `B_c = 32` tokens, computing 32 Q·K dot products with `t + 2` software prefetching, rescaling the output accumulator **once per 32 tokens** (32× fewer rescales), and running vectorized `fast_exp` + `axpy_f32_bf16` across **AVX-512, AVX2, and ARM64 NEON** (also vectorizing `add_inplace_bf16`, `gelu_tanh_inplace_bf16`, and `apply_rope_half_split_bf16` on ARM64 NEON).
  - **GPU (`execute_flash_gqa` across OpenCL, Vulkan SPIR-V, CUDA NVRTC, and Apple Metal MSL):** 64-thread workgroup per `(head, qi)` with `B_c = 32` shared-memory online-softmax tiling (`head_dim <= 256`, zero $O(S^2)$ matrix). Roofline-guarded via `RuntimePlanner::set_flash_gqa_hook` (`flops >= 3e7`) so short contexts stay zero-overhead on CPU while long contexts offload automatically to the fastest GPU (live verified at `max_err = 4.77e-7` on both OpenCL and Vulkan).
- **Gated DeltaNet (`gated_deltanet.hpp`):** Recurrent linear-attention state update for Qwen3.5 / 3.6 / 3.8 3:1 hybrid layers ($O(1)$ per-token memory regardless of context length).
- **MoE Router & Packed 3D Experts (`moe_layer.hpp`):** Top-$K$ softmax gating + sparse expert dispatch + shared expert fusion for Qwen3-MoE.
