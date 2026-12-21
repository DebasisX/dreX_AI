# Book 13: Supported Models, Dtypes & Hardware Execution Path Matrix

> **Source Files Covered:**
> - Model Registry & Architectures: `drex/models/decoder.cpp`, `include/drex/models/{qwen2.hpp,qwen_image.hpp,model_base.hpp}`, `drex/models/qwen_image.cpp`
> - Attention, MoE, DeltaNet & Vision Components: `include/drex/components/{model_config.hpp,gqa_attention.hpp,mla_attention.hpp,gated_deltanet.hpp,moe_ffn.hpp,swiglu_ffn.hpp,gelu_ffn.hpp,vision_encoder.hpp,vae_qwen_image.hpp,kv_cache.hpp,rope.hpp}`
> - Quantization & Pack-B Formats: `drex/kernels/cpu/quant_weights.hpp`, `include/drex/loader/{gguf.hpp,safetensors.hpp}`, `drex/kernels/cpu/pack_b.hpp`
> - Hardware Execution Planners & Backends: `include/drex/hal/{device.hpp,hetero_planner.hpp,resident_engine.hpp,npu_cache.hpp}`, `src/backends/{cuda,rocm,opencl,vulkan,metal,npu}/*`

This reference book catalogs **every model family**, **every weight / KV-cache / activation dtype**, and the **exact runtime execution path** taken on **Mobiles, Laptops, Servers, and Raspberry Pi / Edge** hardware.

---

## 1. Supported Model Families & Architectures (`ModelRegistry`)

All decoder LLMs and VLMs register through `register_qwen2_model()` (`drex/models/decoder.cpp`) and support both **GGUF** (`create_from_gguf`) and **SafeTensors** (`create`), while multimodal image diffusion registers via `QwenImagePipeline` (`drex/models/qwen_image.cpp`). Check availability at runtime with `ModelRegistry::instance().supports(model_type)`.

### 1.1 Registered `model_type` Matrix

| Family | Registered `model_type` Keys | Attention & Position Mechanism | FFN / Routing Type | Key Architectural Features & Offload Path |
|---|---|---|---|---|
| **Qwen 2 / 2.5** | `qwen2`, `qwen2.5` | GQA + QKV bias (`bq`, `bk`, `bv`), 1D RoPE | SwiGLU | Full `IResidentTransformer` offload on CUDA (single & multi-GPU TP), ROCm, OpenCL, Vulkan, Metal, and Hexagon `QnnHtpResidentTransformer` |
| **Qwen 2 / 2.5 / 3 VL** | `qwen2_vl`, `qwen2_5_vl`, `qwen3_vl`, `qwen3_vl_moe` | M-RoPE (temporal + H + W) + ViT 2D RoPE + QK-Norm (`qwen3_vl`) | SwiGLU or Top-K MoE (`qwen3_vl_moe`) | `VisionEncoder` (`vision_encoder.hpp`) offloads ViT patch & merger projections via `hetero_fn` to GPU/NPU; decoder dense layers execute resident on GPU/NPU |
| **Qwen 3** | `qwen3` | GQA + per-head QK-Norm (`q_norm`, `k_norm`), YaRN / Dynamic RoPE | SwiGLU | Zero-host-sync `IResidentTransformer` across all GPU backends + `QnnHtpResidentTransformer` |
| **Qwen 3 / 2 MoE** | `qwen2_moe`, `qwen3_moe` | GQA (+ QK-Norm on Qwen3) | Sparse Top-K routed + shared experts (`MoeFfn`) | **Grouped-GEMM MoE** (`moe_ffn.hpp`) buckets tokens by expert (`M > 1`) + routes via `hetero_fn` GPU/NPU offload |
| **Qwen 3.5 / 3.6 / 3.8 Hybrid & MoE** | `qwen3_5`, `qwen3_5_text`, `qwen3_5_moe`, `qwen3_5_moe_text`, `qwen3_6`, `qwen3_6_text`, `qwen3_6_moe`, `qwen3_6_moe_text`, `qwen3_8`, `qwen3_8_text`, `qwen3_8_moe`, `qwen3_8_moe_text` | 3:1 Hybrid: Gated DeltaNet recurrent linear attention (`gated_deltanet.hpp`) + Output-Gated GQA (`has_output_gate`) | SwiGLU or Grouped-GEMM MoE | `GatedDeltaNet` (`in_proj_qkvz`, `in_proj_ba`, `out_proj`) offloads all projections via `hetero_fn`; dense output-gated layers run in `CudaResidentTransformer` (`kCudaResHasOutputGate`), hybrid/MoE layers execute via partial dense-prefix resident + `MultiDeviceDispatcher` |
| **Llama 3 / 3.1 / 3.2 / 3.3 / 4** | `llama`, `llama3`, `llama4`, `llama4_text` | GQA + `llama3` piecewise frequency RoPE scaling (`rope.hpp`) + iRoPE (`llama4`) | SwiGLU (`llama`/`llama3`) or MoE (`llama4`) | Auto-parsed `llama.rope.scaling.*` & `config.json` `rope_scaling`; dense variants run 100% resident on GPU/NPU |
| **Mistral / Mixtral** | `mistral`, `mixtral` | GQA + Sliding-Window Attention (`sliding_window`) | SwiGLU (`mistral`) or Top-K MoE (`mixtral`) | Sliding-window enforced cleanly in both CPU `flash_gqa` and CUDA `CudaResidentTransformer` |
| **Gemma 1 / 2 / 3** | `gemma`, `gemma2`, `gemma3`, `gemma3_text` | GQA + Zero-Centered RMSNorm (`1 + w`) + `attn_scale_override` + Soft-Capping + Local/Global Sliding Window + **Dual RoPE** (`rope_local_` + `linear`/`yarn` global) | GeGLU (`use_geglu`) + 4-Norm Sandwich (`in_norm`, `post_attn_norm`, `pre_ffn_norm`, `post_ffn_norm`) | Embedding scaling (`sqrt(hidden_size)`), GeGLU (`gelu_tanh(gate) * up`), attention & final `final_logit_softcapping` supported natively inside `CudaResidentTransformer` as well as CPU |
| **Phi-3 / Phi-4** | `phi3`, `phi4` | GQA + `longrope` frequency scaling (`rope.hpp`) | SwiGLU | **Zero-copy fused weight slicing** (`QuantLinearWeight::slice_rows` in `quant_weights.hpp`) splits fused `qkv_proj` into `[Q, K, V]` and `gate_up_proj` into `[gate, up]` without duplicating RAM/VRAM, enabling full resident GPU/NPU execution |
| **DeepSeek-V2 / V3 / R1** | `deepseek_v2`, `deepseek_v3` | **Multi-Head Latent Attention (`MlaAttention`, `mla_attention.hpp`)** + decoupled RoPE | Sigmoid Router (`routing_bias` / `e_score_correction_bias`, `routed_scaling_factor`) + Shared & Routed `MoeFfn` | `MlaCache` stores compressed `(c_kv [kv_lora_rank], k_pe [qk_rope_head_dim])` rather than full KV heads (5–15× KV memory reduction); projections run via `MultiDeviceDispatcher` (`hetero_fn`) |
| **Qwen-Image (DiT + VAE)** | `qwen_image` (`QwenImagePipeline`) | MMDiT 2D/3D RoPE (`nd_rope.hpp`) + FlashGQA | Parallel `GeluFfn` + AdaLN-Zero + 3D Causal Conv VAE (`vae_qwen_image.hpp`) | DiT linear ops + `GeluFfn` + VAE `conv2d_bf16_f32` run via `hetero_fn` on GPU/NPU; FlashGQA hook (`set_flash_gqa_hook`) offloads long sequence spatial attention to GPU; VAE channels use parallel `vae_channel_rmsnorm_silu` |

> **Partial Dense-Prefix Resident Offload:** For hybrid or mixed architectures (e.g., `qwen3_5` with 24 DeltaNet + 8 GQA layers, or DeepSeek/Mixtral where selected dense layers fit resident constraints), `Qwen2Model::ensure_resident_ready()` checks contiguous dense layers from Layer 0 cleanly rather than immediately dropping the whole model, and dispatches remaining hybrid/MoE/MLA blocks through `MultiDeviceDispatcher`.

---

## 2. Complete Dtype & Quantization Matrix

### 2.1 Weight Formats (`WeightFormat` in `drex/kernels/cpu/quant_weights.hpp`)

DREX zero-copy memory-maps SafeTensors and GGUF files and preserves native quantized blocks whenever a device has a native kernel.

| Category | `WeightFormat` | Block / Bits per Weight | CPU Fast Path (`quant_weights.hpp`) | CUDA | ROCm | OpenCL / Vulkan / Metal | DirectML / OpenVINO | Hexagon QNN HTP (`qnn_htp_backend.cpp`) |
|---|---|---|---|---|---|---|---|---|
| **Dense Float** | `BF16`, `F16`, `F32` | 16–32 bpw | AMX (`_tile_dpbf16ps`), AVX-512 BF16, NEON BFMMLA, Pack-B; native `F16` GEMV/GEMM (AVX-512, AVX2+F16C, ARM64 NEON FP16) without BF16 conversion | cuBLAS / `cublasLt` Tensor Cores + `mma.sync` (`BF16`/`F16`) + NVRTC | `rocblas_gemm_ex` + HIP kernels | Native (`image2d_t` BF16 OpenCL, FP16/BF16 SPIR-V & MSL) | Packs to resident `FP16` | Native `W8A16` / `W4A16` shard packing (`FP16`/`UFIXED16` acts) |
| **Scaled 8-bit Dense** | `FP8_E4M3`, `INT8_SCALED` | 8 bpw (+ scalar/row scale) | LUT-in-L1 (`fp8_e4m3_lut`, AVX2/NEON) / `vpdpbusd` / `sdot` | `cublasLtMatmul` E4M3 Tensor Cores (Ada/Hopper/Blackwell) + custom `FP8`/`INT8` NVRTC kernels | Native HIP `f_fp8_` / `f_int8_` | Native `FP8_E4M3` & scalar `INT8_SCALED` OpenCL/SPIR-V/MSL kernels | Packs to resident `FP16` | Packs to `W8A16` (`SFIXED_POINT_8`) |
| **CPU Packed Panels** | `BF16_PACKED`, `BF16_VNNI2`, `F32_PACKED`, `Q8_VNNI4`, `Q4_VNNI4` | `NR`-wide interleaved strips | **Fastest CPU Prefill/GEMM** (zero stride thrashing, XOR `0x80` on x86 `vpdpbusd`, native `sdot`/`smmla` on ARM) | N/A (CPU `WeightShardCache` only) | N/A (CPU only) | N/A (CPU only) | N/A (CPU only) | N/A (CPU only) |
| **GGUF Legacy 4/5/8-bit** | `GGUF_Q8_0` (34B/32), `Q4_0` (18B/32), `Q4_1` (20B/32), `Q5_0` (22B/32), `Q5_1` (24B/32) | 4.5–8.5 bpw | **AVX-512 VNNI, AVX2-VNNI, ARM NEON `sdot`/`smmla` integer `dot4` kernels** (`Q8_0`, `Q4_0`, `Q5_0`) + vectorized dequant (`Q4_1`, `Q5_1`) | Native **`dp4a` GEMV** + **`mma.sync` prefill** (all 5 formats) | Native **wave32/wave64 HIP** (all 5 formats) | Native OpenCL/SPIR-V/MSL (`Q8_0`, `Q4_0`, `Q5_0`); dequant->BF16 fallback for `Q4_1`/`Q5_1` | Dequantizes row shards -> resident `FP16` | Packs `Q4_0`/`Q4_1` -> **`W4A16` (`SFIXED_POINT_4`)**; `Q8_0`/`Q5_*` -> **`W8A16` (`SFIXED_POINT_8`)** |
| **GGUF K-Quants** | `GGUF_Q2_K` (84B/256), `Q3_K` (110B/256), `Q4_K` (144B/256), `Q5_K` (176B/256), `Q6_K` (210B/256) | 2.6–6.6 bpw | **Integer `dot4` AVX2-VNNI + ARM NEON `sdot`** for **`Q4_K`, `Q5_K`, `Q6_K`**; vectorized dequant for `Q2_K`, `Q3_K` | Native NVRTC **`Q2_K`–`Q6_K`** + Fused `M=1` Decode for `Q4_K`, `Q5_K`, `Q6_K` | Native HIP **`Q2_K`–`Q6_K`** | Native OpenCL/SPIR-V/MSL for **`Q4_K`, `Q5_K`, `Q6_K`**; CPU or BF16 fallback for `Q2_K`/`Q3_K` | Dequantizes row shards -> resident `FP16` | Packs `Q4_K` -> **`W4A16`**; `Q2_K`/`Q3_K`/`Q5_K`/`Q6_K` -> **`W8A16`** |
| **GGUF IQ (Importance)** | `GGUF_IQ4_NL` (18B/32), `IQ4_XS` (136B/256), `IQ3_XXS` (98B/256), `IQ2_XXS` (66B/256) | 2.1–4.5 bpw | Table-assisted dequant (`kIq4NlValues`, grid LUTs) + SIMD FMA | Native NVRTC (`IQ4_NL`, `IQ4_XS`) + dequant fallback (`IQ3_XXS`/`IQ2_XXS`) | Native HIP (`IQ4_NL`, `IQ4_XS`) | CPU fallback or dequant->FP16 | Dequantizes row shards -> resident `FP16` | Packs `IQ4_NL`/`IQ4_XS` -> **`W4A16`**; `IQ3_XXS`/`IQ2_XXS` -> **`W8A16`** |
| **SafeTensors 4-bit** | `ST_AWQ_INT4`, `ST_GPTQ_INT4`, `ST_MXFP4` | 4.25–4.5 bpw | Vectorized group scale/qzero (`AWQ`/`GPTQ`) & OCP E2M1×E8M0 LUT (`MXFP4`) | Dequantized / group-kernel path | CPU fallback | CPU fallback | Dequantizes row shards -> resident `FP16` | Packs to **`W4A16` (`SFIXED_POINT_4`)** |

### 2.2 KV-Cache Dtypes (`--kv-dtype` / `DREX_KV_DTYPE` / `KvCacheDtype`)

Configured via CLI `--kv-dtype <bf16|int8|fp8|q4_0>`, environment variable `DREX_KV_DTYPE`, or `RuntimeConfig::kv_dtype` (`kv_cache.hpp`):

| `KvCacheDtype` | Bytes / Element | Memory vs `BF16` | Where Quantized Storage & Attention Execute |
|---|---|---|---|
| `bf16` (default) | 2.0 B | 1.0× | CPU (`flash_gqa_bf16` Split-KV + `flash_gqa_paged_bf16`) + GPU Resident (CUDA, ROCm, OpenCL, Vulkan, Metal) |
| `int8` | 1.0 B + 4 B `fp32` scale per head-token | **~1.94× smaller** (at `D=128`) | CPU (`ops::flash_gqa_quant_kv`) + `CudaResidentTransformer` (`drex_kv_scatter_int8` / `drex_flash_gqa_resident_quant` + Split-KV) |
| `fp8` (`fp8_e4m3`) | 1.0 B (`E4M3FN`) + 4 B `fp32` scale per head-token | **~1.94× smaller** (at `D=128`) | CPU (`kv_fp8_e4m3_lut`) + `CudaResidentTransformer` (`E4M3` LUT inside warp-shuffle attention) |
| `q4_0` | 0.5 B (paired nibbles) + 4 B `fp32` scale per head-token | **~3.76× smaller** (at `D=128`; ~3.8×) | CPU (`ops::flash_gqa_quant_kv`) + `CudaResidentTransformer` (`drex_kv_scatter_q4_0` / quantized FlashGQA) |

> **DeepSeek MLA Note:** When running `deepseek_v2` / `deepseek_v3`, `MlaCache` compresses K & V jointly into `(c_kv, k_pe)` of dimension `kv_lora_rank + qk_rope_head_dim` (576 floats/token instead of `2 * 128 * 128`!), multiplying context capacity even further.

### 2.3 Hexagon HTP NPU Activation & Weight Precisions (`DREX_QNN_ACT`)

| Env Var `DREX_QNN_ACT` | QNN Activation Datatype | Paired Weight Packing | Notes |
|---|---|---|---|
| `fp16` (default) | `QNN_DATATYPE_FLOAT_16` | `SFIXED_POINT_4` (`Q4_*`/`IQ4_*`/`AWQ`/`GPTQ`/`MXFP4`) or `SFIXED_POINT_8` (all others) | Runs natively on Hexagon HTP FP16/INT Tensor MACs (`HtpArch::FP16`) with 8 MB VTCM SRAM |
| `u16` / `ufixed16` | `QNN_DATATYPE_UFIXED_POINT_16` | `SFIXED_POINT_4` or `SFIXED_POINT_8` | Dynamic per-row `[min, max]` asymmetric quantization (`bf16_to_ufixed16_row`) for pure fixed-point HVX/HTP pipelines |
| `fp32` | `QNN_DATATYPE_FLOAT_32` | `SFIXED_POINT_4` or `SFIXED_POINT_8` | Diagnostic / high-precision fallback if host prefers HTP internal cast |

---

## 3. Hardware Execution Path Matrix

DREX never hardcodes device rules at coding time; at load time `HeterogeneousPlanner::plan_model_placement()` evaluates empirical profiles from `drex_hw_profile.json` + live `free_memory_bytes()` to pick the strictly fastest valid tier:

```text
1. GpuResidentFull (Single GPU or MultiGpuCudaResidentTransformer across G GPUs)
     ├── Fits in GPU VRAM AND GPU empirical score beats NPU/CPU? -> YES: Zero-host-sync device execution!
     └── On CUDA: Split-KV FlashDecoding (M=1, kv_len>=256), Fused M=1 QKV & Gate+Up+SwiGLU,
                  Bucketed CUDA Graphs (B in {1,2,4,8,16,32} + verify), or PagedAttention!
2. NpuResidentFull (Hexagon QnnHtpResidentTransformer)
     └── When NPU wins or GPU cannot hold full model & NPU `--hw-npu` active: fuses RMSNorm->QKV
         and Residual->RMSNorm->SwiGLU->Residual into cached `.qnnbin` graphs inside 8 MB VTCM!
3. Partial Dense-Prefix Resident + Per-Op MultiDeviceDispatcher (Hybrid / MoE / Overflow)
     ├── Prefix dense layers run zero-sync on GPU (`gpu_layers`)
     └── Overflow / MoE / DeltaNet / MLA / ViT / VAE ops solve O(1) water-filling across S in {CPU, GPU, NPU}
4. CpuOnly (--hw-cpu / --no-hetero / tiny launch-bound ops)
     └── Runs Pack-B / VNNI / AMX / NEON / SVE2 + Split-KV FlashGqa with 0 GPU/NPU dispatch tax!
```

### 3.1 Android Mobiles

| Device / Silicon | CPU Path | GPU Path | NPU Path | Typical End-to-End Execution Flow |
|---|---|---|---|---|
| **Snapdragon 8 Elite** (`SM8750`, S25 Ultra) | **2× Oryon Prime + 6× Perf** (`armv8.6-a+dotprod+i8mm+bf16`): `Q4_0`/`Q8_0`/`Q4_K`/`Q5_K`/`Q6_K`/`Q5_0` `sdot`/`smmla` kernels; caller pinned to Core 0; Spin-Then-Park (`0%` idle) | **Adreno 830 (`OpenCLBackend` preferred vs Vulkan)**: `image2d_t` BF16 L1 texture + 64-thread GEMV + K-quants + **`OpenCLResidentTransformer`** with zero-copy UMA `DeviceBuffer`s | **Hexagon HTP `v79` (8 MB VTCM)**: QAIRT `2.44.0` + `qnn-runtime:2.53.0` (`ADSP_LIBRARY_PATH` via `dladdr`); W4A16/W8A16 `FP16`/`UFIXED16` fused `QnnGraph`s + `.qnnbin` disk cache | Model ≤ ~4–6 GB runs **100% `OpenCLResidentTransformer`** or **`QnnHtpResidentTransformer` + Per-Op GPU+NPU split** (whichever profiles faster on-device in Peak Mode); `PowerManager.getThermalHeadroom(10)` smoothly derates before throttling |
| **Snapdragon 8s Gen 4 / 8 Gen 3 / 8 Gen 2** (`SM8735`/`SM8650`/`SM8550`) | ARMv8.6 `dotprod+i8mm` + `Q4_K`/`Q5_K`/`Q6_K` NEON | **Adreno GPU (`OpenCLResidentTransformer` or `VulkanResidentTransformer`)** | **Hexagon HTP `v73` (8s Gen 4) / `v75` (8 Gen 3) / `v69`**: Bundled skels (`libQnnHtpV73Skel.so`, etc.) discovered cleanly via `__system_property_get` + `libcdsprpc.so` | Identical tiered logic: small models go full-resident GPU/NPU; large prefill ops water-fill CPU+GPU+NPU dynamically; tiny M=1 small-K ops guard onto Prime/Perf CPU cores |
| **MediaTek Dimensity / Exynos / Pixel** | ARMv8.2+ `dotprod`/`i8mm` NEON | **Mali / Immortalis / Xclipse / Adreno (`VulkanResidentTransformer` 33 AOT SPIR-V shaders)** | None (`QnnHtp` disabled cleanly on non-Qualcomm SoCs) | Full **`VulkanResidentTransformer`** single-`VkCommandBuffer` forward pass when fitting UMA budget, or CPU+Vulkan N-row sharding |

### 3.2 Windows & macOS Laptops

| Laptop Class | CPU Path | GPU Path | NPU Path | Typical End-to-End Execution Flow |
|---|---|---|---|---|
| **Windows + NVIDIA RTX Laptop** (`RTX 4050–5090`) | `avx2_vnni` / `avx512_vnni` + P/E-core weighted `ThreadPool` + `Pack-B` (`BF16_VNNI2` / `Q8_VNNI4` / `Q4_VNNI4`) | **`CudaBackend` + `CudaResidentTransformer`** (`sm_80..sm_120`): `mma.sync` prefill, fused M=1 QKV & Gate+Up+SwiGLU, **`dp4a` GEMV**, Split-KV FlashDecoding, **bucketed CUDA Graphs (`B=1..32`)** | Optional Intel AI Boost / AMD XDNA (`DirectMLBackend`) | **99% of ≤8B GGUF models fit in 8–16 GB VRAM -> `GpuResidentFull`** with zero CPU sync per token (`2000–3500+ tok/s` prefill, `250–725 tok/s` decode). Models exceeding VRAM cascade overflow layers to DirectML NPU + AVX2-VNNI CPU (`TieredGpuNpuCpu`) |
| **Windows Thin & Light / Copilot+ PC** (Intel Core Ultra / AMD Ryzen AI / Snapdragon X) | `avx512_vnni` / `avx2_vnni` (Intel/AMD) or NEON (Snapdragon X) + `Pack-B` | **Intel Iris Xe/Arc or Radeon iGPU (`OpenCLResidentTransformer` / `VulkanResidentTransformer`)** (`drex_probe` Stage 8 picks winner!) | **`DirectMLBackend` (`D3D12` + `DirectML.dll` MCDM NPU)**: FP16 GEMM on Intel AI Boost / XDNA / Hexagon via DXCore | Resident iGPU (`OpenCL`/`Vulkan` single-command-buffer pass) handles most dense GGUFs; compute-heavy prefills split across **iGPU + DirectML NPU + CPU** concurrently |
| **macOS Apple Silicon** (`M1 / M2 / M3 / M4`) | `neon_i8mm` (`-march=armv8.6-a+dotprod+i8mm+bf16`) `smmla` / `bfmmla` + `dot4_*` K-quants | **`MetalBackend` + `MetalResidentTransformer`**: MSL compute kernels (`BF16`, `F16`, `FP8`, `INT8`, `Q8_0`, `Q4_0`, `Q5_0`, `Q4_K`, `Q5_K`, `Q6_K`, FlashGQA) over zero-copy `MTLResourceStorageModeShared` | Apple Metal GPU handles compute directly (100–546 GB/s UMA) | **Zero-copy `MetalResidentTransformer`** encodes the whole layer stack into 1 `MTLCommandBuffer` per forward pass with no H2D/D2H memory copy ever |

### 3.3 Linux & Windows Servers

| Server Configuration | CPU Path | GPU / NPU Path | Serving & Multi-Device Execution Flow |
|---|---|---|---|
| **Single-GPU NVIDIA Server** (`H100`, `B200`, `L40S`, `RTX 4090/5090`) | AVX-512 BF16/VNNI or Intel AMX (`DREX_NO_SLEEP=1` spinning pool) | **`CudaResidentTransformer`**: `cublasLt` BF16/FP8 Tensor Cores + `mma.sync` + `dp4a` + **Split-KV FlashDecoding** (`8K–128K` ctx saturating all SMs) + **KV quant (`--kv-dtype int8\|fp8\|q4_0`)** + **Bucketed CUDA Graphs** + **GPU `PagedKVCache`** | `drex_serve` runs **True Iteration-Level PagedAttention** inside `CudaResidentTransformer` (`forward_paged_greedy`), Copy-on-Write prefix sharing, SSE streaming & Prometheus `/metrics` |
| **Multi-GPU NVIDIA Server** (`2×–8× H100 / A100 / 4090`, even **Mixed GPUs** e.g. `4090 + 3090`) | NUMA-bound AMX / AVX-512 / SVE2 (`libnuma`) | **`MultiGpuCudaResidentTransformer` (`NVLink/P2P`)** OR **`HeterogeneousPlanner` N-way water-filling** | For uniform `2×/4×/8×` GPUs: **Resident Tensor Parallelism** shards QKV/Gate/Up/KV-heads column-parallel & O/Down row-parallel with direct **`cuMemcpyPeerAsync` AllReduce**. For heterogeneous mixed GPUs / overflow: exact $O(1)$ water-filling across GPUs + CPU! |
| **AMD Instinct / Radeon Server** (`MI250X`, `MI300X`, `MI325X`, `RDNA3/4`) | Zen 4/5 AVX-512 VNNI/BF16 + `NumaBuffer` | **`RocmBackend` + `RocmResidentTransformer`** (`libamdhip64.so` + `libhiprtc.so` + `librocblas.so` + HSACO disk cache, wave32/wave64, MFMA/`rocblas_gemm_ex`, full GGUF/IQ/FP8) | Multi-GPU enumeration (`0..G-1`), zero-host-sync `RocmResidentTransformer` for resident models, or HIP+AVX-512 water-filling |
| **Intel Server / Xeon + GPU Max / Core Ultra Linux** | **Intel AMX** (`_tile_dpbf16ps` / `_tile_dpbssd`) + AVX-512 + `libnuma` `commit_by_kv_head` | **`OpenVinoBackend`** (`libopenvino_c.so` dynamic IR + `"CACHE_DIR"` disk cache) + `VulkanBackend` / `OpenCLBackend` | Offloads dense layers to Intel Data Center GPU Max / NPU while dual-socket AMX Xeon runs NUMA-local shards & continuous `PagedKVCache` batching |
| **ARMv9 Cloud Server** (`NVIDIA Grace / AWS Graviton4 / Neoverse V2`) | **`sve2`** (`-march=armv9-a+sve2+bf16+i8mm`) + NEON `sdot`/`smmla` + `libnuma` | Paired with Grace-Hopper/Blackwell CUDA GPUs or CPU-only NUMA execution | NUMA-local weight sharding + `DREX_NO_SLEEP=1` spinning pool + full CUDA Resident when paired with NVIDIA Hopper/Blackwell |

### 3.4 Raspberry Pi 4 / 5 & Edge SBCs

| SBC / Accelerator | CPU Path (Zero-Flag Auto-ISA) | GPU Path | NPU Path | Typical End-to-End Execution Flow |
|---|---|---|---|---|
| **Raspberry Pi 5** (`BCM2712`, 4× Cortex-A76) | Auto-ISA **`neon_dotprod`** (`-march=armv8.2-a+dotprod+fp16`) + ARM `dot4` kernels (`Q4_0`, `Q8_0`, `Q5_0`, `Q4_K`, `Q5_K`, `Q6_K`) | **Broadcom VideoCore VII** via Mesa `v3dv` (**`VulkanBackend` + `VulkanResidentTransformer`**) | Optional **Hailo-8 (26 TOPS) / Hailo-8L (13 TOPS) / Hailo-10H (40 TOPS)** via `DREX_HAILO_HEF_DIR` (`ConfiguredInferModel::run_async`) | `M=1` small decode layers stay on Cortex-A76 CPU or VideoCore VII (avoiding ~180 µs / ~0.85 GB/s PCIe Gen3 x1 launch penalty); compute-heavy prefill splits dynamically **3-way across Hailo NPU + VideoCore VII GPU + Cortex-A76 CPU**! |
| **Raspberry Pi 4** (`BCM2711`, 4× Cortex-A72) | Auto-ISA **`neon`** (`-march=armv8-a`) | **VideoCore VI** via Mesa `v3dv` Vulkan Compute | None | CPU NEON + VideoCore VI Vulkan compute with automatic small-op CPU guard |
