# Heterogeneous CPU + GPU + NPU Compute Architecture

> **Source Files Covered:**
> - HAL Core: `drex/hal/{device.hpp,buffer.hpp,backend.hpp,resident_engine.hpp,hetero_planner.hpp,dispatcher.hpp,online_calibrator.hpp}`
> - Backend Registry: `drex/hal/backend_registry.cpp`
> - Runtime Wiring: `drex/execution/runtime.cpp`, `drex/execution/runtime.hpp`, `drex/planner/planner.hpp`, `drex/models/decoder.cpp`
> - All 7 Accelerator Backends: `drex/kernels/gpu/{cuda,rocm,opencl,vulkan,metal}/*`, `drex/kernels/npu/*`
> - Verification Suites: `tests/hal/test_live_backends.cpp`, `tests/profiler/test_profile.cpp`

DREX transforms dreX_AI from a CPU-only engine into a **zero-dependency, transfer-aware, dynamically load-balanced heterogeneous AI runtime** that utilizes every compute unit available on the host — **CPU + GPU + NPU concurrently** — while staying 100% lean, deterministic, and fault-tolerant.

---

## Architectural Pillars

1. **Zero-Dependency Runtime Discovery:** Every GPU/NPU driver (`OpenCL.dll`/`libOpenCL.so`, `vulkan-1.dll`/`libvulkan.so`, `nvcuda.dll`/`libcuda.so.1`, `d3d12.dll`+`DirectML.dll`, `libQnnHtp.so`, `libhailort.so`) is loaded dynamically via `dlopen`/`LoadLibrary`. A single portable binary runs on bare CPUs, laptops, phones, Raspberry Pis, and multi-GPU servers without missing-DLL crashes.
2. **Empirically Fastest Backend Wins:** When multiple backends drive the same device class (e.g., OpenCL vs Vulkan vs DirectML on Intel Iris Xe or Adreno 830), `drex_probe` benchmarks them live and calls `BackendRegistry::set_preferred_backend(DeviceClass::GPU, winner)` — automatically switching only if a format is unsupported or a device faults.
3. **Transfer-Aware Closed-Form Roofline Solver ($O(1)$):** Never offloads small ops when launch latency or PCIe transfer exceeds CPU compute time.
4. **Disjoint N-Row Sharding + Per-Device Weight Caching:** Eliminates cross-device reduction traffic and amortizes packing/upload to load time.
5. **Graceful Fault Tolerance:** Any accelerator failure (`DeviceLost`, `OutOfDeviceMemory`, `UnsupportedDtype`) transparently triggers CPU execution of that exact row range — inference **never crashes or corrupts output**.

---

## Transfer-Aware Multi-Device Roofline Math (`drex/planner/hetero_planner.hpp`)

For any linear layer $Y_{[M, N]} = X_{[M, K]} W_{[N, K]}^T + b_{[N]}$ with weight format $\text{fmt}$, let $\mathcal{S} \subseteq \{\text{CPU}, \text{GPU}, \text{NPU}\}$ be one of the 7 non-empty device subsets (`mask = 1..7`).

Each device $d \in \mathcal{S}$ receives a fraction $\alpha_d \in [0, 1]$ of the $N$ output rows ($\sum_{d \in \mathcal{S}} \alpha_d = 1$), with predicted wall-clock execution time:
$$T_d(\alpha_d, \mathcal{S}) = c_d + \alpha_d \cdot N \cdot s_d$$

### Fixed Launch & Input Transfer Overhead ($c_d$)
$$c_d = L_d^{\text{launch}} + L_d^{\text{sync}} + \begin{cases} L_d^{\text{flush}} & \text{if UMA zero-copy} \\ \dfrac{2 M K}{B_d^{\text{H2D}}} & \text{if discrete PCIe} \end{cases}$$

### Per-Row Roofline Slope ($s_d$)
Let $W_{\text{row}}(K, \text{fmt})$ be the byte size of 1 weight row (e.g., $2K$ for `BF16`, $\frac{34}{32}K$ for `Q8_0`, $\frac{18}{32}K$ for `Q4_0`, $\frac{144}{256}K$ for `Q4_K`, $\frac{176}{256}K$ for `Q5_K`, $\frac{210}{256}K$ for `Q6_K`). Using the contention-adjusted effective ceilings $P_d^{\text{eff}}(\text{fmt}, \mathcal{S})$ and $B_d^{\text{mem,eff}}(\mathcal{S})$ from Stage 4 profiling:
$$s_d = \max\!\left(\frac{2 M K}{P_d^{\text{eff}}(\text{fmt}, \mathcal{S})},\; \frac{W_{\text{row}}(K, \text{fmt})}{B_d^{\text{mem,eff}}(\mathcal{S})}\right) + \begin{cases} 0 & \text{if UMA zero-copy} \\ \dfrac{2 M}{B_d^{\text{D2H}}} & \text{if discrete PCIe} \end{cases}$$

### Exact $O(1)$ Min-Max Water-Filling Solution
Because all devices in $\mathcal{S}$ run concurrently, total layer time is $T^* = \max_{d \in \mathcal{S}} T_d(\alpha_d, \mathcal{S})$. At the optimum, every active device finishes at the exact same instant $T^*$:
$$c_d + \alpha_d N s_d = T^* \implies \alpha_d N = \frac{T^* - c_d}{s_d}$$
Summing over $d \in \mathcal{S}$ gives the closed-form optimal completion time in **5 floating-point operations**:
$$T^*(\mathcal{S}) = \frac{N + \sum_{d \in \mathcal{S}} \dfrac{c_d}{s_d}}{\sum_{d \in \mathcal{S}} \dfrac{1}{s_d}}$$
- If $T^*(\mathcal{S}) \le c_d$ for any $d \in \mathcal{S}$, that device's fixed overhead alone exceeds the rest of the team's total time — so subset $\mathcal{S}$ is pruned immediately (its smaller subset without $d$ strictly dominates!).
- Across all 7 subsets, the planner selects $\arg\min_{\mathcal{S}} T^*(\mathcal{S})$, rounds row counts to 16-row boundaries, and records `speedup_est = T_CPU / T_best`.

### Closed-Loop Runtime Adaptation (`OnlineCalibrator`, `record_timing` & `set_thermal_headroom`)
- **`OnlineCalibrator` (`drex/planner/online_calibrator.hpp`):** Lock-free, allocation-free EMA (alpha 0.4, < 50 ns per update) holding a separate `compute_scale` and `bw_scale` for each of {CPU, GPU, NPU}, plus a `Phase` channel for whole-prefill timings. A step change is 87 % absorbed after 4 samples and 92 % after 5, so thermal throttling or background CPU load re-balances the per-op row split (`alpha_cpu / alpha_gpu / alpha_npu`) and re-solves `prefill_gpu_min_seq` within about 5 steps.
- **`record_timing(DeviceClass, predicted_us, actual_us)`:** Feeds the calibrator; compute-bound and bandwidth-bound ops update their own scale, so a slow DRAM phase does not distort the compute prediction.
- **Inspection:** `DrexRuntime::calibration_summary()` and the `/peak` command in `drex_cli` print the live scales and the current crossover.
- **`set_thermal_headroom(float headroom)`:** Wired to Android `PowerManager.getThermalHeadroom(10)` (`0.0` = cool → `1.0` = throttling). Smoothly scales down GPU/NPU thermal derate factors before the SoC hits hard frequency throttling.

### Measured Cost Model (Profile Schema v6)
- **Per-dtype ceilings:** `dtype_profile_key()` maps every `WeightFormat` to its own roofline entry (`F16 → "f16"`, `Q4_VNNI4 → "q4_vnni4"`; previously F16 borrowed BF16 numbers and Q4_VNNI4 was mis-mapped to `"q4_0"`).
- **Separate contention entries:** the subset matrix is measured for dense (BF16/FP16) and quantized (Q4_0/Q8_0, DP4A + VNNI) workloads, and the planner uses the one matching the op.
- **GPU-prefill / CPU-decode crossover:** `plan_model_placement` solves the exact crossover of the measured cost curves — per-layer dispatch + measured KV export (`kv_export_fixed_us`, `kv_export_bw_gbps` / `AttentionProfile::gpu_kv_sync_*`) and measured CPU vs GPU attention GFLOP/s at the model's `head_dim` — with no clamps. If the curves never cross within the sequence cap the model stays CPU-only. Unprobed machines keep the legacy rule (2500 µs switch bias, `[96, 384]` / `[256, 512]` clamps).
- **Per-dtype GPU backend:** each dtype carries a `GpuDtypeKernelPolicy` (best backend, prefill/decode variants, `gemv_max_m`, split-K, image2d, subgroup reduction). The probe scores backends per dtype with a resident-engine bonus so one model does not alternate between two APIs on the same GPU.
- **NPU gating:** an NPU joins a split only when `M >= npu_min_m` (measured graph compile/launch amortisation); its chunk size comes from the probed `npu_chunk_m`.
- **Persisted backend tuning:** `configure_hetero_hooks()` calls `apply_tuned_profile()` on every discovered backend, so probed OpenCL `wg_x/wg_y` + `image2d`, Vulkan variants, CUDA `dp4a_max_m` and ROCm rocBLAS cutoffs survive into a fresh process.

### Multi-GPU Tensor Parallelism, Capacity-Tiered Placement & Zero-Ping-Pong Resident Execution
- **`PlacementMode` (`hetero_planner.hpp`):** `CpuOnly`, `GpuResidentFull`, `TieredGpuNpuCpu`, `GpuPrefillCpuDecode` (UMA iGPUs where the GPU wins long prefills but the CPU wins decode: prompts of at least `prefill_gpu_min_seq` tokens run GPU-resident, then the KV cache is exported and decode runs on the CPU), and `NpuResidentFull`.
- **Mixed & Multi-GPU Water-Filling (`GpuDeviceSlice[]`):** `BackendRegistry::all_for_class()` enumerates every NVIDIA (`create_all_cuda_backends()`) and AMD (`create_all_rocm_backends()`) GPU. When multiple GPUs are present, `HeterogeneousPlanner::plan_linear()` solves exact closed-form water-filling across all $G$ GPUs + optional CPU/NPU concurrently, emitting disjoint row slices (`gpu_slices[]`) and falling back per-slice to CPU if any individual GPU faults.
- **`plan_model_placement(ModelMemoryFootprint, gpu_free_bytes, npu_free_bytes)`:** Packs layers + KV cache + workspace into `GpuResidentFull` or `NpuResidentFull` (whichever empirical tier wins and fits) or cascades `TieredGpuNpuCpu`.
- **`IResidentTransformer` Across Every GPU Backend (`resident_engine.hpp`):** All 5 GPU backends (`CudaResidentTransformer`, `MultiGpuCudaResidentTransformer`, `OpenCLResidentTransformer`, `VulkanResidentTransformer`, `RocmResidentTransformer`, and `MetalResidentTransformer`) now keep layer weights, BF16 KV caches, RMSNorm, RoPE+KV-scatter, FlashAttention-2, SwiGLU, last-row gather, and argmax completely inside device memory (`forward_greedy`, `forward_batch_greedy`, `forward_verify_greedy`, `forward_logits`, `forward_layers`):
  - **CUDA Fused Decode & Bucketed Graphs (`cuda_backend.cpp`):** `kCudaFusedDecodeSrc1`/`kCudaFusedDecodeSrc2` fuse `wq + wk + wv` and `w_gate + w_up + swiglu` for `M == 1` across `BF16`, `Q8_0`, `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, while `graph_cache_` captures single decode, bucketed batch decode (`B in {1, 2, 4, 8, 16, 32}`), and speculative verification (`forward_verify_greedy`, `seq_len <= 16`).
  - **Multi-GPU Tensor Parallelism (`create_multi_gpu_resident_transformer`):** Shards column-parallel QKV/Gate/Up + KV heads and K-sliced row-parallel O/Down across 2–8 CUDA GPUs with direct `cuMemcpyPeerAsync` AllReduce (and host-staged fallback), wired automatically into `Qwen2Model::ensure_resident_ready()`.
  - **OpenCL / Vulkan / ROCm / Metal:** OpenCL compiles `kOpenClKernelsSrcPart5`; Vulkan runs **33 AOT SPIR-V shaders** (incl. the resident shaders) recorded into one `VkCommandBuffer` per forward call; ROCm compiles `kHipResidentSrc1`/`kHipResidentSrc2` with wave32/64 portable reductions; Metal encodes `kMetalResidentKernelsSrc` into one `MTLCommandBuffer`.
- **Server Serving Layer (`paged_kv_cache.hpp`, `continuous_scheduler.hpp`, `tools/drex_serve.cpp`):** `PagedKVCache` manages 16-token KV blocks with Copy-on-Write prefix sharing (`fork_sequence`); `ContinuousBatchScheduler::paged_worker_loop` drives **True PagedAttention** directly inside `GqaAttention::forward_paged()` (CPU) and `IResidentTransformer::forward_slots()` (CUDA and Vulkan GPUs, one contiguous cache per request) with `--kv-dtype <bf16|int8|fp8|q4_0>` compression and Split-KV FlashDecoding; `drex_serve` serves OpenAI SSE streaming & Prometheus `/metrics`.
- **Hexagon HTP Fused VTCM Resident Blocks (`QnnHtpResidentTransformer`) & Zero-Compile Cache (`npu_cache.hpp`):** On Android Snapdragon SoCs (`v73`/`v75`/`v79`/`v81`), `QnnHtpBackend` fuses `RMSNorm -> QKV` (`drex_qkv_l{l}`) and `Residual -> RMSNorm -> SwiGLU -> Residual` (`drex_ffn_l{l}`) into compiled `QnnGraph` blocks pinned inside **8 MB VTCM SRAM**, running `W4A16` (`SFIXED_POINT_4`) / `W8A16` (`SFIXED_POINT_8`) with native `FLOAT_16`/`UFIXED_POINT_16` activations (`DREX_QNN_ACT`) and caching compiled binaries to `<DREX_NPU_CACHE_DIR>/*.qnnbin` via `contextGetBinary` / `contextCreateFromBinary`.
- **Universal Architectures & Partial Prefix Offload (`drex/models/decoder.cpp`, `mla_attention.hpp`):** Supports Qwen 2–3.8 (+ VL, MoE, Gated DeltaNet), Qwen-Image DiT + VAE (`conv2d_bf16_f32` GPU offload), Llama 3/4, Mistral/Mixtral, Gemma 1/2/3 (GeGLU, dual RoPE, sliding window, soft-capping, 4-norm sandwich), Phi-3/4 (`QuantLinearWeight::slice_rows`), and DeepSeek-V2/V3/R1 (`MlaAttention` + compressed `MlaCache`). Hybrid/MoE models cleanly offload their contiguous dense prefix to `IResidentTransformer` and execute MoE/DeltaNet/MLA blocks via `MultiDeviceDispatcher`.

---

## Supported Accelerator Backends Matrix

| `BackendKind` | Class | Target Hardware | Key Kernels & Formats | Async Mechanism | Status |
|---|---|---|---|---|---|
| `OpenCL` | GPU | Adreno 830, Intel Iris Xe/Arc, AMD, NVIDIA | `image2d_t` BF16, 16×16 tiled BF16, 64-thread Decode GEMV (`M=1`), `F16`, `FP8_E4M3`, `INT8_SCALED`, `Q8_0`, `Q4_0`, `Q5_0`, `Q4_K`, `Q5_K`, `Q6_K`, FlashGQA + **`OpenCLResidentTransformer`** + binary disk cache | `cl_event` + queue resident | **Live Verified (`max_err <= 0.0059` resident)** |
| `Vulkan` | GPU | Android (Adreno/Mali/Xclipse), Raspberry Pi 4/5 (`v3dv`), Windows/Linux | **33 AOT SPIR-V shaders**: 16×16 `shared` BF16, 64-thread GEMV (`M=1`), `F16`, `FP8_E4M3`, `INT8_SCALED`, `Q8_0`, `Q4_0`, `Q5_0`, `Q4_K`, `Q5_K`, `Q6_K`, FlashGQA + **`VulkanResidentTransformer`** | Single `VkCommandBuffer` + `VkFence` | **Live Verified (`max_err <= 0.0057` resident)** |
| `DirectML` | NPU / GPU | Windows Copilot+ NPUs (`DXCore.dll` MCDM: Intel AI Boost, Snapdragon X, AMD XDNA) & D3D12 GPUs | FP16-packed `DML_OPERATOR_GEMM` across **all GGUF/IQ/SafeTensors formats** (via generic `dequantize_row_to_f32` + FP16 pack) | `ID3D12CommandQueue` + `ID3D12Fence` | **Live Verified (`Q4_K/Q5_K/Q6_K` < 1.8% FP16 rel_err)** |
| `Metal` | GPU | Apple Silicon M1/M2/M3/M4 (UMA Zero-Copy) | MSL `BF16`, `F16`, `FP8_E4M3`, `INT8_SCALED`, `Q8_0`, `Q4_0`, `Q5_0`, `Q4_K`, `Q5_K`, `Q6_K`, FlashGQA + **`MetalResidentTransformer`** on `MTLResourceStorageModeShared` | Single `MTLCommandBuffer` | **Implemented (macOS)** |
| `CUDA` | GPU | NVIDIA GeForce / RTX / A100 / H100 / B200 / Jetson (single & multi-GPU `0..G-1`) | Driver API + NVRTC PTX cache + `dlopen` `cuBLAS`/`cuBLASLt` top-32 heuristic autotuner (`270.7 TFLOP/s`) + `162.4 TFLOP/s` Ampere BF16 FA2 + zero-spill Split-KV FlashDecoding (`16→256` splits) + GPU-aligned `Q8_0`/`Q4_K`/`Q6_K` DP4A/SWAR GEMVs + fused `M=1` Gate+Up+SwiGLU + 1-block-per-token Bias+RoPE+KV + zero-copy GPU embeddings + **`CudaResidentTransformer`** + **`MultiGpuCudaResidentTransformer`** | `CUstream` + **Prefill (`M=16..8192`) & Decode CUDA Graphs (`B=1..32` & verify)** | **Live Verified (`A100-80GB` 45/45 vs vLLM 0.19.1; `RTX 5050 sm_120`, `max_err <= 0.0059`)** |
| `ROCm` | GPU | AMD Instinct (`MI250X`/`MI300X`/`MI325X`) & Radeon `RDNA3/4` (single & multi-GPU `0..G-1`) | Zero-SDK `libamdhip64.so` + `hipRTC` HSACO cache + `rocblas_gemm_ex`, wave32/wave64 GEMV, full GGUF/IQ/FP8/F16/INT8, FlashAttention-2 + **`RocmResidentTransformer`** | `hipStream` resident | **Implemented + Compiled (`test_drex_hetero` Verified)** |
| `OpenVino` | NPU / GPU | Intel Linux Core Ultra / Xeon NPU & Data Center GPU Max | Zero-SDK `libopenvino_c.so` dynamic IR XML+BIN `MatMul` compiler + `"CACHE_DIR"` persistent binary disk cache + universal GGUF/IQ/SafeTensors→FP16 shard packing | `ov_infer_request_start_async` | **Implemented + Registered (`test_drex_hetero` Verified)** |
| `QnnHtp` | NPU | Qualcomm Snapdragon 8 Elite (`v79`), 8s Gen 4 (`v73`), 8 Gen 3 (`v75`), 8 Elite Gen 2 (`v81`) | Official `qnn-runtime:2.53.0` + QAIRT SDK `2.44.0` (`DREX_HAS_QNN_SDK=1`), **`W4A16`/`W8A16`** (`SFIXED_POINT_4`/`8`) + native **`FLOAT_16`/`UFIXED_POINT_16`** (`DREX_QNN_ACT`), **8 MB VTCM fused QKV & FFN blocks (`QnnHtpResidentTransformer`)**, `.qnnbin` `NpuBinaryCache`, FastRPC `ADSP_LIBRARY_PATH` via `dladdr` | `QnnGraph_execute` + safe CPU fallback | **Active (QAIRT 2.44.0 + Tests 10–12 Verified)** |
| `Hailo` | NPU | Raspberry Pi 5 AI HAT+ (Hailo-8L 13T / Hailo-8 26T / Hailo-10H 40T) & PCIe | Native HailoRT `VDevice` + `ConfiguredInferModel::run_async` over `.hef` tiles + zero-SDK sysfs probe | `hailort::AsyncInferJob` | **Implemented + Roofline Verified** |

---

## Live Measured Benchmarks & Parity (`tests/hal/test_live_backends.cpp`)

Verified directly on Windows host (Intel Core + Iris Xe Graphics) and synthetic SoC profiles:

1. **Snapdragon 8 Elite (S25 Ultra) Q8_0 Prefill (`128 × 4096 × 2048`):**
   - Split: **NPU = 2192 rows**, **GPU = 1904 rows**, **CPU = 0** (**19.99× estimated speedup** over CPU-only).
   - Tiny op (`1 × 64 × 64`): **100% CPU-guarded** (avoids GPU/NPU launch overhead).
2. **Raspberry Pi 5 + VideoCore VII + Hailo-8L AI HAT+ (`64 × 2048 × 1024`, Q8_0):**
   - Split: **Hailo-8L NPU = 1168 rows**, **VideoCore VII GPU = 336 rows**, **Cortex-A76 CPU = 544 rows** (**3.72× estimated speedup**).
   - Tiny decode (`1 × 256 × 256`): **guarded off Hailo PCIe NPU** (avoids 180 µs PCIe launch penalty).
3. **Live Host GPU Parity & End-to-End CLI Benchmark (Intel Core i7-1165G7 + Iris Xe Graphics):**
   - **OpenCL:** `170.3–184.4 GF/s`, `23.1 GB/s`, `is_image2d = true` — `M=16` GEMM: **`max_err = 0`**, `M=1` Decode GEMV: **`max_err = 0`**, `Q4_K`/`Q5_K`/`Q6_K`: **`max_err = 0`**, **GPU FlashAttention-2**: **`max_err = 4.77e-7`**.
   - **Vulkan Compute:** `128.8–132.4 GF/s`, `18.6 GB/s`, 16×16 shared-tiled — `M=16` GEMM: **`max_err = 0`**, `M=1` Decode GEMV: **`max_err = 0`**, `Q4_K`/`Q5_K`/`Q6_K`: **`max_err = 0`**, **GPU FlashAttention-2**: **`max_err = 4.77e-7`**.
   - **DirectML FP16:** `is_fp16 = true` — `M=16` & `M=1`: `max_err = 0.00195`, `Q4_K`/`Q5_K`/`Q6_K`: `rel_err = 0.0078–0.0176`.
   - **Profile-Guided FlashAttention-2 Dispatch (`drex/execution/runtime.cpp`):** Compares profiled `T_gpu_us` (launch + sync + transfer + compute/BW roofline) vs `T_cpu_us`; uses the probe's measured CPU FlashGQA and GPU FlashAttention-2 GFLOP/s at the op's `head_dim`, scaled by the `OnlineCalibrator`, plus the measured KV round-trip cost; offloads when the GPU wins by the probe's 3 % noise margin. Unprobed machines keep the legacy rule (GPU must be ≥ 25 % faster, fixed 150 µs staging cost).
   - **Live `scripts\run\chat.bat --bench` (`qwen2.5-0.5b-q4_0.gguf`, zero-Python native BPE):** `0.03 s` load, **`190.30 tok/s`** prefill (`TTFT 236.5 ms`), **`85.25 tok/s`** decode (`ITL avg 11.73 ms`, `p95 12.92 ms`).
4. **Live RTX 5050 Laptop GPU (`sm_120`, 8,150 MB VRAM) + `i7-13700HX` (`avx2_vnni`, 16C 8P/8E) Benchmarks (`Qwen2.5-0.5B-Instruct Q4_K_M`):**
   - **Hardware Probe (`drex_probe`):** RTX 5050 CUDA `BF16 = 2,247.26 GF/s`, `Q8 = 750.10 GOPS`, `Q4 = 815.09 GOPS`, `BW = 258.83 GB/s`, `launch = 17.50 µs`; CPU `608.84 GF/s` BF16 / `1,780.08 GF/s` VNNI4 / `45.58 GB/s` DDR5; Aggregate `[CPU+GPU]` `2,622.82 GF/s | 241.35 GB/s`.
   - **Kernel Parity (`drex_test_hal`, formerly `test_drex_hetero`):** CPU AVX2-VNNI `Q5_0` (`max_rel = 0.00670`), `Q4_K` (`0.00677`), `Q6_K` (`0.01063`); Live CUDA `M=1 dp4a` & `M=45 mma.sync` across `Q8_0`, `Q4_0`, `Q5_0`, `Q4_K`, `Q6_K` (`max_rel = 0.00181–0.00699`).
   - **Native CLI (`drex_cli.exe --mode bench`, 45 prompt → 32 gen tokens):** Placement `GPU-Resident Full (24/24 layers + LM Head, CUDA Graph)`, `100.00%` GPU (`5408/5408` ops), **TTFT `20.70 ms`** (**`2,173.66 tok/s`**, **18.6× faster** than `385.30 ms` before), **Decode `255.93 tok/s`** (**`3.91 ms` avg / `3.60 ms` p50 / `3.33 ms` min ITL**, **5.62× faster** than `45.53 tok/s` before).
   - **Shared Library (`scripts\run\bench.bat` via `lib\drex_lib.dll`):** `auto B=1`: **`2,002.5 tok/s` prefill / `288.39 tok/s` decode**; `auto B=4`: **`3,249.0 tok/s` prefill / `686.40 tok/s` decode**; `q8_0 B=1`: **`322.83 tok/s`**; `q4_0 B=4`: **`725.16 tok/s`** (all `100.0%` GPU).
   - **Greedy Parity (`--temp 0`):** GPU-resident (`315.58 tok/s` decode) matches CPU-only `--no-hetero` (`284.79 tok/s` prefill / `58.83 tok/s` decode) bit-for-bit across 10 generated tokens (`9707 0 2585 646 358 7789 498 3351 30 151645`).
   - **Roofline View:** At `3.10–3.47 ms/tok` (`288–323 tok/s`), decode reaches **~44–49% of the raw `1.48 ms` GPU DRAM streaming floor** (~391.86 MB decode weights at 258.8 GB/s).
5. **Fault-Tolerance Verification:** Simulated `DeviceLost` on both GPU and NPU transparently recovered on CPU with exact parity (`max_err < 1e-3`).
6. **Live Non-CUDA Resident Parity (`tests/hal/test_backends.cpp`, Intel Iris Xe):**
   - Verified `OpenCLResidentTransformer` and `VulkanResidentTransformer` on both `BF16` and `GGUF_Q4_0` 2-layer synthetic transformers across `forward_logits` (prefill), `forward_greedy`, `forward_batch_greedy`, `forward_verify_greedy`, and `forward_layers`:
     - **OpenCL (`Iris Xe`):** `prefill_max_err = 0.00098` (`BF16`) / `0.00586` (`Q4_0`), greedy/batch/verify/layers all **PASS**.
     - **Vulkan (`Iris Xe`):** `prefill_max_err = 0.00083` (`BF16`) / `0.00572` (`Q4_0`), greedy/batch/verify/layers all **PASS**.
7. **Steps 3–5 Runtime Squeeze Verification (`tests/planner/` and `tests/execution/` suites):**
   - **Test 10 (Long-Context & Serving Squeeze):** Verified Split-KV FlashDecoding (`seq_q == 1, kv_len >= 256`), quantized `INT8` / `FP8_E4M3` / `Q4_0` KV-cache parity against `BF16`, and `PagedKVCache` + `ops::flash_gqa_paged_bf16` continuous batching parity.
   - **Test 11 (Universal Model Coverage):** Verified `ModelRegistry::supports()` for all 35 registered `model_type` strings (`llama`, `llama3`, `llama4`, `mistral`, `mixtral`, `gemma`, `gemma2`, `gemma3`, `phi3`, `phi4`, `deepseek_v2`, `deepseek_v3`, Qwen 2–3.8 + VL + MoE), `MlaAttention` + `MlaCache`, `MoeFfn` grouped-GEMM + sigmoid routing, Gemma GeGLU + soft-capping, `QuantLinearWeight::slice_rows`, and partial prefix offload.
   - **Test 12 (Edge NPU Squeeze & QAIRT 2.44.0):** Verified `NpuBinaryCache` FNV-1a hashing & `.qnnbin` persistence, `FP16`/`UFIXED16` activation pack/unpack helpers, `INT4` symmetric weight pack/unpack roundtrip, plus zero-warning `/DDREX_HAS_QNN_SDK=1` compilation against QAIRT SDK `2.44.0`.
8. **Profile v6 & Zero-Static Placement (`tests/profiler/test_profile.cpp`, ctest `drex_test_profiler`, 13 tests):**
   - Schema v6 JSON round trip of every section, v5 profiles loading with v6 defaults, and stale-fingerprint detection.
   - `OnlineCalibrator` convergence with independent compute/bandwidth channels, and the prefill crossover solver checked against brute force.
   - Six synthetic machines: Tiger Lake UMA laptop (measured crossover), RTX 4090 desktop (full residency + attention offload), dual-socket Xeon (per-dtype CPU policies), UMA SoC with NPU (`npu_min_m` gate), Raspberry Pi 5 + Hailo-8L, and a thermally throttled laptop where the calibrator re-balances the split.
   - Quantized contention entries used only for integer formats, and per-dtype GPU API selection with the resident-engine bonus.
9. **Live NVIDIA A100-SXM4-80GB Dynamic CUDA Engine vs. vLLM 0.19.1 (`benchmarks/profiles/a100.json`, `python -m python.benchmarks`, `benchmark_report_vs_vllm.pdf`):**
   - **45 / 45 Wins vs. vLLM 0.19.1** (`enable_prefix_caching=False`, `max_model_len=8500`, `dtype=bfloat16`) across `pp128..pp8192`, `tg128`, and `pg128,128..pg8192,128` (**3.57× overall geomean** vs. vLLM, up to **18.41×** vs. vLLM and **53.00×** vs. baseline DREX):
     - **Qwen2.5-1.5B-Instruct (BF16):** 15/15 wins — prefill up to **`68,448 tok/s`** (`pp2048`), `pp8192` **`59,396 tok/s`** (`1.04×` vs. vLLM; FA2 `1,269 µs/layer` = `162.4 TFLOP/s`), `tg128` **`388.6 tok/s`** (`1.57×` vs. vLLM).
     - **Phi-4-mini-instruct (Q8_0):** 15/15 wins — prefill up to **`28,861 tok/s`** (`18.41×` vs. vLLM), `pp8192` **`25,645 tok/s`** (`16.45×` vs. vLLM), `tg128` **`270.2 tok/s`** (`1.70×` vs. vLLM).
     - **Llama-3.2-3B-Instruct (Q4_K_M):** 15/15 wins — prefill up to **`32,301 tok/s`** (`16.61×` vs. vLLM), `pp8192` **`29,003 tok/s`** (`15.00×` vs. vLLM, `53.00×` vs. baseline), `tg128` **`369.9 tok/s`** (`1.55×` vs. vLLM).
   - **Parity:** Exact GPU-vs-CPU greedy match verified across all 3 models + live CUDA `drex_test_hal` (`BF16 prefill_max_err = 0.00098`, `Q4_0 prefill_max_err = 0.00586`). See the [A100 case study](case-studies/cuda-engine-vs-vllm.md) for the complete analysis.
