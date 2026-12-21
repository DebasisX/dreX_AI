# Optimization, Execution Paths & Silicon Architectures

> **Source Files Covered:**
> - Planner & Dispatch: `drex/planner/hetero_planner.hpp`, `drex/execution/dispatcher.hpp`, `drex/planner/planner.hpp`, `drex/execution/runtime.cpp`
> - Threading & Affinity: `drex/common/parallel.hpp`, `drex/common/parallel.cpp`
> - Platform Builds: `CMakeLists.txt`, `android/app/src/main/cpp/CMakeLists.txt`, `android/app/build.gradle.kts`, `android/app/src/main/java/com/drex/ai/MainActivity.kt`

This page explains **every execution path** inside DREX and how each hardware platform — **Windows Laptops**, **macOS Apple Silicon**, **Android Flagships (Snapdragon 8 Elite)**, **Raspberry Pi 4/5 + Hailo AI HAT+**, and **x86/ARM Servers** — is optimized down to the silicon level.

---

## End-to-End Execution & Capacity-Tiered Placement Decision Tree

Before launching individual ops, **DREX** solves model-level memory placement (`HeterogeneousPlanner::plan_model_placement()`): if the model + KV cache + workspace fit in GPU VRAM (`kGpuResidentPreferred`), the entire forward pass runs **GPU-resident** with zero per-op host syncs; if larger than VRAM, layers cascade **`GPU -> NPU -> CPU`** (`TieredGpuNpuCpu`), and CPU/multi-device linear ops follow the $O(1)$ roofline dispatch below:

```mermaid
flowchart TD
    ModelLoad["Model Load (Qwen2Model)"] --> PlanModel["HeterogeneousPlanner::plan_model_placement()"]
    PlanModel -->|Fits in VRAM| ResGpu["PlacementMode::GpuResidentFull\nUpload weights + KV cache once;\nCUDA Graph M=1 decode + Tensor Core prefill"]
    PlanModel -->|Exceeds VRAM| Cascade["PlacementMode::TieredGpuNpuCpu\nFill GPU VRAM -> Overflow NPU -> Remainder CPU"]
    Cascade --> Start["linear_quant_bf16_out(Y, X, W, bias, M, N, K, fmt)"]
    PlanModel -->|CPU Only| Start
    PlanModel -->|UMA iGPU, prompt >= prefill_gpu_min_seq| Hybrid["PlacementMode::GpuPrefillCpuDecode\nGPU-resident prefill -> KV export;\nCPU decode (crossover from measured costs)"]
    Hybrid --> Start
    Start --> CheckHook{"Heterogeneous hook active & GPU or NPU available?"}
    CheckHook -- No --> CpuOnly["CPU-Only Fast Path"]
    CheckHook -- Yes --> Roofline["HeterogeneousPlanner::plan_linear(M, N, K, fmt)\n(Evaluates all 7 subsets S in O(1))"]
    Roofline --> SmallGuard{"Tiny op / launch latency c_d > T_CPU\nor thermal headroom critical?"}
    SmallGuard -- Yes --> CpuOnly
    SmallGuard -- No --> Split["Disjoint N-row Split:\nNPU: [0 .. npu_rows)\nGPU: [npu_rows .. npu_rows+gpu_rows)\nCPU: [cpu_begin .. N)"]
    Split --> LaunchNpu["1. Launch NPU async (QNN HTP / DirectML / Hailo)"]
    LaunchNpu --> LaunchGpu["2. Launch GPU async (CUDA / Metal / OpenCL / Vulkan)"]
    LaunchGpu --> RunCpu["3. Execute CPU shard concurrently\n(using cached Pack-B/VNNI shard)"]
    RunCpu --> WaitAll["4. Wait on GPU & NPU tickets"]
    WaitAll --> Fault{"Any accelerator fault / unsupported fmt?"}
    Fault -- No --> Done["Return Y (all N columns complete!)"]
    Fault -- Yes --> Fallback["CPU computes failed row range seamlessly"] --> Done

    CpuOnly --> CheckM{"M == 1 (Decode)?"}
    CheckM -- Yes --> Gemv["CPU GEMV Path\n(optimal_gemv_threads, gemv_nr row unroll,\ndirect quant / AVX2-VNNI4 / Pack-B)"] --> Done
    CheckM -- No --> Gemm["CPU 3-Level Tiled GEMM\n(MCxKC L2, NCxKC L3, MRxNR regs,\nAMX / VNNI2 / VNNI4 / Pack-B)"] --> Done
```

### Why Disjoint N-Row Sharding?
Because $Y_{m, n} = \sum_{k=0}^{K-1} X_{m, k} W_{n, k} + b_n$ is completely independent across output rows $n \in [0, N)$:
- **Zero inter-device reduction!** NPU writes columns `[0, npu_rows)`, GPU writes `[npu_rows, npu_rows + gpu_rows)`, and CPU writes `[cpu_begin, N)`.
- **Zero memory races or atomic locks!** Each device reads the same read-only input activation `X[M, K]` and writes non-overlapping output columns of `Y[M, N]`.
- **16-row alignment:** Shard boundaries are rounded to multiples of 16 rows so SIMD register tiles (`NR = 8/16`), GPU `16×16` workgroups, and NPU tile sizes align cleanly with zero unaligned edge penalties.

---

## Platform-by-Platform Silicon Optimization Guide

### Windows Laptops (Intel Core / Core Ultra, AMD Ryzen AI, NVIDIA/Intel/AMD GPUs)
- **CPU:** Auto-ISA selects `avx512_vnni` / `avx2_vnni` / `avx2` / `amd` automatically from `drex_hw_profile.json`. Hybrid P-core / E-core thread weighting (`ThreadPool`) gives P-cores proportionally larger chunks (`weight = 2` vs `1`) so E-cores never stall the barrier.
- **GPU (Tier-First Selection: Discrete CUDA > Intel/AMD Vulkan/OpenCL — Zero-Host-Sync Resident Everywhere):**
  - **NVIDIA Laptop GPU (`CudaBackend`):** Ranked first in `emit_compiled_accel_header()`. When a model fits in VRAM (e.g., `Qwen2.5-0.5B Q4_K_M` ~392 MB decode weights in RTX 5050's 8,150 MB VRAM), `CudaResidentTransformer` keeps all weights and KV caches resident on device — running `mma.sync` Tensor Cores for prefill (**2,173.66 tok/s**, **20.70 ms TTFT**), fused single-launch QKV & Gate+Up+SwiGLU decode kernels, **bucketed CUDA Graphs** (`B in {1, 2, 4, 8, 16, 32}` + `forward_verify_greedy`) to eliminate per-op host sync bottlenecks (**3.60 ms p50 ITL**, **255.93 tok/s** CLI / **288–323 tok/s** `scripts\run\bench.bat` `B=1` / **686–725 tok/s** `B=4`).
  - **Intel Iris Xe / Arc / AMD Radeon:** Both `OpenCLBackend` (`OpenCLResidentTransformer` + `image2d_t` + `F16`/`FP8`/`INT8`/`Q5_0`/`Q4_K`/`Q5_K`/`Q6_K`) and `VulkanBackend` (`VulkanResidentTransformer` single-command-buffer SPIR-V + `F16`/`FP8`/`INT8`/`Q5_0`/`Q4_K`/`Q5_K`/`Q6_K`) execute end-to-end with zero per-layer host bounce, while `drex_probe` Stage 8 sweeps **all dtypes including `Q5_K`** on GPU so `BackendRegistry::set_preferred_backend` locks in whichever measures fastest!
- **Windows Copilot+ NPU (`DirectMLBackend`):**
  - Discovers MCDM Compute-Only NPUs (Intel AI Boost, Snapdragon X Elite, AMD XDNA) via `DXGI` / `D3D12` + `DirectML.dll`, packs weights once to `FP16`, and executes `DML_OPERATOR_GEMM` asynchronously on a compute queue.

### macOS Apple Silicon (M1 / M2 / M3 / M4)
- **CPU:** Auto-ISA selects `neon_i8mm` (`-march=armv8.6-a+dotprod+i8mm+bf16`), activating hardware `smmla` (INT8 matrix multiply) and `bfmmla` (BF16 matrix multiply) on Firestorm/Avalanche/Everest P-cores plus `dot4_*` NEON DotProd kernels for `Q5_0`, `Q4_K`, `Q5_K`, `Q6_K`.
- **GPU (`MetalBackend` & `MetalResidentTransformer`):** Uses `MTLResourceStorageModeShared` directly over Apple's high-bandwidth Unified Memory (100–546 GB/s!), eliminating H2D/D2H transfers completely. Compiles MSL kernels across `BF16`, `F16`, `FP8_E4M3`, `INT8_SCALED`, `Q8_0`, `Q4_0`, `Q5_0`, `Q4_K`, `Q5_K`, `Q6_K`, plus `drex_flash_gqa_bf16`, and encodes the full transformer layer stack into a single `MTLCommandBuffer` via `MetalResidentTransformer`.

### Android Flagships (Samsung Galaxy S25 Ultra — Snapdragon 8 Elite, Snapdragon 8s Gen 4, Mali, Xclipse)
Mobile SoCs require extreme care around **heterogeneous clusters, thermal throttling, packaging, SELinux device probing, and GPU/DSP driver loading**:
1. **CPU (Oryon Gen2 / Cortex Prime + Performance + Efficiency):**
   - Compiled with `-O3 -ffast-math -fno-math-errno -funroll-loops -fomit-frame-pointer -DNDEBUG -march=armv8.6-a+dotprod+i8mm+bf16` (`android/app/src/main/cpp/CMakeLists.txt`).
   - **Prime Core Recovery:** Fixed Qualcomm `core_id == 0` collision bug in `drex/profiler/hw_profile.cpp` so all 8 cores (including both 4.32 GHz Prime cores!) are discovered and scheduled.
   - **Caller-Thread Affinity Pinning (`drex/common/parallel.cpp`):** `thread_local` pinning keeps the JNI caller thread on `workers_[0]` (Prime Core 0) so the main dispatch thread never bounces onto slower cores.
   - **Android Spin-Then-Park (`no_sleep = false` forced on `__ANDROID__`):** Spins for `kSpinIterations = 40000` (~100 µs) during active token generation for instant barrier wakeup, then parks cleanly on a condition variable at **0% CPU** between user messages so the phone stays cool and never hits thermal throttling!
2. **Adreno 830 / 825 / Mali / Xclipse GPU:**
   - `AndroidManifest.xml` declares `<uses-native-library>` (`required="false"`) for `libOpenCL.so`, `libOpenCL-pixel.so`, and `libcdsprpc.so` so Android 12+ linker namespaces allow dynamic loading.
   - On Adreno GPUs, `OpenCLBackend` unlocks `image2d_t` L1 texture-cache streaming + 64-thread Decode GEMV + `F16`/`FP8`/`INT8`/`Q5_0`/`Q4_K`/`Q5_K`/`Q6_K` + **`OpenCLResidentTransformer`**. On Mali / Xclipse / Pixel devices without OpenCL, `VulkanBackend` automatically takes over with 16×16 shared-memory tiled SPIR-V + 64-thread Decode GEMV + `F16`/`FP8`/`INT8`/`Q5_0`/`Q4_K`/`Q5_K`/`Q6_K` + **`VulkanResidentTransformer`** (single `VkCommandBuffer` per token, zero per-layer host sync). Both OpenCL and Vulkan are benchmarked head-to-head inside `hw_profiler_bridge.hpp`, and `PeakModeScreen` displays the exact active GPU backend badge dynamically.
3. **Hexagon HTP NPU (v79 on 8 Elite, v73 on 8s Gen 4, v75 on 8 Gen 3, v81 on 8 Elite Gen 2):**
   - **SELinux-Safe Discovery (`probe_hexagon_silicon()`):** Instead of relying solely on OEM-restricted sysfs files, reads `__system_property_get` (`ro.soc.model`, `ro.soc.manufacturer`, `ro.board.platform`, `ro.hardware`) and dynamically verifies `libcdsprpc.so` (`dlopen`), detecting `SM8750` (8 Elite `v79`), `SM8735` (8s Gen 4 `v73`), `SM8650`, `SM8635`, `SM8550`, `SM7675`, and `SM8850`.
    - **Active `QnnGraph` Execution (`DREX_HAS_QNN_SDK=1`) & Resident VTCM Fusion (`QnnHtpResidentTransformer`):** Compiled with Qualcomm QAIRT SDK headers (`CMakeLists.txt` + `build.gradle.kts`) alongside official `com.qualcomm.qti:qnn-runtime:2.53.0` (`useLegacyPackaging = true`). `QnnHtpBackend::initialize()` automatically configures `ADSP_LIBRARY_PATH` via `dladdr` to the APK `nativeLibraryDir` so FastRPC loads `libQnnHtpV73Skel.so` / `libQnnHtpV79Skel.so`. Uses native `FLOAT_16` / `UFIXED_POINT_16` activations (`DREX_QNN_ACT`) + **`W4A16` (`SFIXED_POINT_4`) / `W8A16` (`SFIXED_POINT_8`)**, fuses `RMSNorm -> QKV` and `Residual -> RMSNorm -> SwiGLU -> Residual` inside **8 MB VTCM SRAM**, and persists compiled contexts to `.qnnbin` (`NpuBinaryCache`) for instant warm startup.
   - **Universal Quantized Support & Live Profiling:** `upload_weight_shard()` packs `BF16`, `F16`, `F32`, `FP8_E4M3`, `INT8_SCALED`, all GGUF `Q`/`IQ` quants, and SafeTensors `AWQ`/`GPTQ`/`MXFP4`; `free_memory_bytes()` budgets 50% of available UMA RAM, and `profile_device()` measures live `QnnGraph` compute, decode BW, and launch latency.
   - **Optimal Path Selection (`hetero_planner.hpp` + `drex_jni.cpp`):** `drex_jni.cpp` enables `enable_hetero = true, hw_mask = kMaskAll`; Android's profiler builds full `contention_matrix` (`CPU+GPU`, `CPU+NPU`, `GPU+NPU`, `CPU+GPU+NPU`), `dtype_rooflines`, and `subset_rooflines` so the planner automatically chooses whichever single device (`CpuOnly`, Full GPU, Full NPU) or combined split is strictly fastest on your phone. Also supports **partial dense-prefix resident offload** for hybrid/MoE models alongside `--kv-dtype` KV-cache compression (`int8`, `fp8`, `q4_0`).
4. **Closed-Loop Thermal Protection:**
   - `MainActivity.kt` / `PeakModeViewModel` forwards `PowerManager.getThermalHeadroom(10)` into `HeterogeneousPlanner::set_thermal_headroom()`. As headroom approaches `1.0` (throttling threshold), DREX smoothly derates GPU/NPU share to prevent sudden FPS/tok/s cliffs.

### Raspberry Pi 4, Raspberry Pi 5 & Hailo AI HAT+ (ARM64 SBCs)
- **Zero-Flag Auto-ISA:** Running `scripts/build/build.sh` automatically compiles:
  - **Raspberry Pi 5 (4× Cortex-A76):** `neon_dotprod` (`-march=armv8.2-a+dotprod+fp16`)
  - **Raspberry Pi 4 (4× Cortex-A72):** `neon` (`-march=armv8-a`)
- **Broadcom VideoCore VI / VII GPU:** Automatically discovered through Raspberry Pi OS's Mesa `v3dv` Vulkan Compute driver (`libvulkan.so.1`) with our 16×16 tiled GEMM, 64-thread Decode GEMV, and K-quant SPIR-V shaders.
- **Hailo-8 (26 TOPS) / Hailo-8L (13 TOPS AI HAT+) / Hailo-10H (40 TOPS AI HAT+ 2):**
  - Auto-detected in `CMakeLists.txt` when `sudo apt install hailo-all` is installed (`DREX_HAS_HAILORT=1`).
  - Transfer-Aware Roofline models Pi 5's PCIe Gen3 x1 link (`~0.85 GB/s`, `180 µs` launch latency): tiny decode (`M = 1`) stays on Cortex-A76 CPU (avoiding PCIe tax), while compute-bound prefill (`M = 64, N = 2048, K = 1024`) automatically achieves a **3-way split (NPU 1168 rows + VideoCore VII GPU 336 rows + Cortex-A76 CPU 544 rows → 3.72× estimated speedup)**!

### x86_64 & ARM64 Servers ("The Final Boss")
- **CPU ISAs:** Intel AMX (`_tile_dpbf16ps` / `_tile_dpbssd`), AVX-512 BF16/VNNI, AMD Zen 4/5 AVX-512, ARMv9 SVE2 (`-march=armv9-a+sve2+bf16+i8mm`).
- **NUMA Awareness (`DREX_HAS_LIBNUMA`):** Multi-socket Linux servers bind weight slices (`row-mbind`) and `KVCache` pages (`commit_by_kv_head`) to local NUMA nodes via `NumaBuffer` deferred commit, preventing cross-socket UPI/Infinity Fabric stalls.
- **Zero-Sleep Server ThreadPool (`DREX_NO_SLEEP=1`):** Keeps worker threads spinning between operators and tokens for sub-microsecond barrier latency. They park after 200 ms without work.
- **Supercharged NVIDIA CUDA & Zero-Ping-Pong VRAM Residency:** `CudaBackend` adds full GGUF/IQ/FP8/F16 coverage (`Q4_1`, `Q5_1`, `Q2_K`, `Q3_K`, `Q5_K`, `IQ4_NL`, `IQ4_XS`, `F16`, `FP8_E4M3`, `INT8_SCALED`), pinned host DMA staging (`cuMemHostAlloc`/`cuMemFreeHost`), on-disk NVRTC PTX caching (`drex_ptx_cache`), fused decode kernels (`drex_fused_qkv_*`, `drex_fused_gate_up_swiglu_*`), and `CudaResidentTransformer` **bucketed CUDA Graphs (`B in {1, 2, 4, 8, 16, 32}` + speculative `forward_verify_greedy`)**.
- **Multi-GPU Tensor Parallelism (2× / 4× / 8× — Even Mixed GPUs!):** `create_all_cuda_backends()` and `create_all_rocm_backends()` enumerate all discrete GPUs (`device_index = 0..G-1`).
  - **Resident TP (`MultiGpuCudaResidentTransformer` via `create_multi_gpu_resident_transformer`):** When a model spans 2–8 NVIDIA GPUs cleanly, `Qwen2Model::ensure_resident_ready()` shards `wq`/`wk`/`wv`/`w_gate`/`w_up` + KV heads column-parallel and `wo`/`w_down` row-parallel across GPUs, synchronizing via direct NVLink/P2P `cuMemcpyPeerAsync` AllReduce without host bounce.
  - **Heterogeneous Water-Filling (`HeterogeneousPlanner`):** For spill/mixed setups, solves closed-form water-filling across all $G$ GPUs + NPU + CPU — e.g., `RTX 4090 (5312 rows) + RTX 3090 (2784 rows) + CPU (96 rows)` (`80.77×` predicted speedup).
- **AMD Datacenter (`BackendKind::ROCm` & `RocmResidentTransformer`) & Intel Server (`BackendKind::OpenVino`):** Zero-SDK `libamdhip64.so` + `libhiprtc.so` + `librocblas.so` (HSACO disk cache, MFMA/`rocblas_gemm_ex`, portable wave32/wave64 `RocmResidentTransformer`, full GGUF/IQ/FP8/F16 formats, FlashAttention-2) and `libopenvino_c.so` (Intel Data Center GPU Max / Core Ultra Linux NPU).
- **Production Serving (`PagedKVCache`, `ContinuousBatchScheduler`, `drex_serve`):** Dynamic 16-token block allocation + Copy-on-Write prefix sharing (`fork_sequence`), **True PagedAttention** wired directly into `GqaAttention::forward_paged()` (CPU) and `CudaResidentTransformer::forward_paged_greedy()` (GPU) inside `ContinuousBatchScheduler::paged_worker_loop`, **Split-KV FlashDecoding** (`kv_len >= 256` on CPU, `drex_flash_decoding_split_kv` + `drex_flash_decoding_reduce` on CUDA), **KV-Cache Quantization** (`--kv-dtype bf16|int8|fp8|q4_0`), and a zero-dependency C++23 OpenAI SSE streaming + Prometheus `/metrics` HTTP server (`tools/drex_serve.cpp`).
- **Full Model Coverage:** Beyond Qwen 2/2.5/3/3.5/3.6/3.8 (+ VL, MoE, Gated DeltaNet, and Qwen-Image DiT+VAE), DREX natively runs Llama 3/4, Mistral/Mixtral, Gemma 1/2/3 (GeGLU, dual RoPE, sliding window, soft-capping), Phi-3/4 (zero-copy `slice_rows`), and DeepSeek-V2/V3/R1 (`MlaAttention` + compressed `MlaCache`). For exact per-model, per-dtype, and per-hardware paths, see the [models, formats and hardware matrix](reference/models-formats-hardware.md).
