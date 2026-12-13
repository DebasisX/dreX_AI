# Book 6: Optimization, Execution Paths & Silicon Architectures

> **Source Files Covered:**
> - Planner & Dispatch: `include/drex/hal/hetero_planner.hpp`, `include/drex/hal/dispatcher.hpp`, `include/drex/core/planner.hpp`, `src/runtime.cpp`
> - Threading & Affinity: `include/drex/core/parallel.hpp`, `src/parallel.cpp`
> - Platform Builds: `CMakeLists.txt`, `android/app/src/main/cpp/CMakeLists.txt`, `android/app/build.gradle.kts`, `android/app/src/main/java/com/drex/ai/MainActivity.kt`

This book explains **every execution path** inside DREX v4.1 and how each hardware platform — **Windows Laptops**, **macOS Apple Silicon**, **Android Flagships (Snapdragon 8 Elite)**, **Raspberry Pi 4/5 + Hailo AI HAT+**, and **x86/ARM Servers** — is optimized down to the silicon level.

---

## 1. End-to-End Execution & Capacity-Tiered Placement Decision Tree

Before launching individual ops, **DREX v4.1** solves model-level memory placement (`HeterogeneousPlanner::plan_model_placement()`): if the model + KV cache + workspace fit in GPU VRAM (`kGpuResidentPreferred`), the entire forward pass runs **GPU-resident** with zero per-op host syncs; if larger than VRAM, layers cascade **`GPU -> NPU -> CPU`** (`TieredGpuNpuCpu`), and CPU/multi-device linear ops follow the $O(1)$ roofline dispatch below:

```mermaid
flowchart TD
    ModelLoad["Model Load (Qwen2Model)"] --> PlanModel["HeterogeneousPlanner::plan_model_placement()"]
    PlanModel -->|Fits in VRAM| ResGpu["PlacementMode::GpuResidentFull\nUpload weights + KV cache once;\nCUDA Graph M=1 decode + Tensor Core prefill"]
    PlanModel -->|Exceeds VRAM| Cascade["PlacementMode::TieredGpuNpuCpu\nFill GPU VRAM -> Overflow NPU -> Remainder CPU"]
    Cascade --> Start["linear_quant_bf16_out(Y, X, W, bias, M, N, K, fmt)"]
    PlanModel -->|CPU Only| Start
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

## 2. Platform-by-Platform Silicon Optimization Guide

### 2.1 Windows Laptops (Intel Core / Core Ultra, AMD Ryzen AI, NVIDIA/Intel/AMD GPUs)
- **CPU:** Auto-ISA selects `avx512_vnni` / `avx2_vnni` / `avx2` / `amd` automatically from `drex_hw_profile.json`. Hybrid P-core / E-core thread weighting (`ThreadPool`) gives P-cores proportionally larger chunks (`weight = 2` vs `1`) so E-cores never stall the barrier.
- **GPU (Tier-First Selection: Discrete CUDA > Intel/AMD Vulkan/OpenCL):**
  - **NVIDIA Laptop GPU (`CudaBackend`):** Ranked first in `emit_compiled_accel_header()`. When a model fits in VRAM (e.g., `Qwen2.5-0.5B Q4_K_M` ~392 MB decode weights in RTX 5050's 8,150 MB VRAM), `CudaResidentTransformer` keeps all weights and KV caches resident on device — running `mma.sync` Tensor Cores for prefill (**2,173.66 tok/s**, **20.70 ms TTFT**), `dp4a` GEMV for decode, and **CUDA Graphs** to eliminate per-op host sync bottlenecks (**3.60 ms p50 ITL**, **255.93 tok/s** CLI / **288–323 tok/s** `bench.bat` `B=1` / **686–725 tok/s** `B=4`).
  - **Intel Iris Xe / Arc / AMD Radeon:** `OpenCLBackend` (`image2d_t` L1 texture cache + 64-thread Decode GEMV + `Q4_K`/`Q5_K`/`Q6_K`) competes head-to-head against `VulkanBackend` (16×16 `shared` tiled SPIR-V + 64-thread GEMV + K-quants) during `drex_probe`, and `BackendRegistry::set_preferred_backend` locks in whichever measures faster!
- **Windows Copilot+ NPU (`DirectMLBackend`):**
  - Discovers MCDM Compute-Only NPUs (Intel AI Boost, Snapdragon X Elite, AMD XDNA) via `DXGI` / `D3D12` + `DirectML.dll`, packs weights once to `FP16`, and executes `DML_OPERATOR_GEMM` asynchronously on a compute queue.

### 2.2 macOS Apple Silicon (M1 / M2 / M3 / M4)
- **CPU:** Auto-ISA selects `neon_i8mm` (`-march=armv8.6-a+dotprod+i8mm+bf16`), activating hardware `smmla` (INT8 matrix multiply) and `bfmmla` (BF16 matrix multiply) on Firestorm/Avalanche/Everest P-cores.
- **GPU (`MetalBackend`):** Uses `MTLResourceStorageModeShared` directly over Apple's high-bandwidth Unified Memory (100–546 GB/s!), eliminating H2D/D2H transfers completely. Dispatches MSL `BF16` / `Q8_0` / `Q4_0` compute pipelines asynchronously via `MTLCommandBuffer`.

### 2.3 Android Flagships (Samsung Galaxy S25 Ultra — Snapdragon 8 Elite, Mali, Xclipse)
Mobile SoCs require extreme care around **heterogeneous clusters, thermal throttling, packaging, and GPU/DSP driver loading**:
1. **CPU (Oryon Gen2 2× Prime + 6× Performance):**
   - Compiled with `-O3 -ffast-math -fno-math-errno -funroll-loops -fomit-frame-pointer -DNDEBUG -march=armv8.6-a+dotprod+i8mm+bf16` (`android/app/src/main/cpp/CMakeLists.txt`).
   - **Prime Core Recovery:** Fixed Qualcomm `core_id == 0` collision bug in `src/hw_profile.cpp` so all 8 cores (including both 4.32 GHz Prime cores!) are discovered and scheduled.
   - **Caller-Thread Affinity Pinning (`src/parallel.cpp`):** `thread_local` pinning keeps the JNI caller thread on `workers_[0]` (Prime Core 0) so the main dispatch thread never bounces onto slower cores.
   - **Android Spin-Then-Park (`no_sleep = false` forced on `__ANDROID__`):** Spins for `kSpinIterations = 40000` (~100 µs) during active token generation for instant barrier wakeup, then parks cleanly on a condition variable at **0% CPU** between user messages so the phone stays cool and never hits thermal throttling!
2. **Adreno 830 / Mali / Xclipse GPU:**
   - `AndroidManifest.xml` declares `<uses-native-library>` (`required="false"`) for `libOpenCL.so`, `libOpenCL-pixel.so`, and `libcdsprpc.so` so Android 12+ linker namespaces allow dynamic loading.
   - On Adreno 830, `OpenCLBackend` unlocks `image2d_t` L1 texture-cache streaming + 64-thread Decode GEMV + `Q4_K`/`Q5_K`/`Q6_K`. On Mali / Xclipse / Pixel devices without OpenCL, `VulkanBackend` automatically takes over with 16×16 shared-memory tiled SPIR-V + 64-thread Decode GEMV + `Q4_K`/`Q5_K`/`Q6_K`.
3. **Hexagon HTP v79 NPU (8 MB VTCM):**
   - Official `com.qualcomm.qti:qnn-runtime:2.53.0` AAR is packaged in `dreX_AI.apk` with `useLegacyPackaging = true` so uncompressed `.so` files (including `libQnnHtpV79Skel.so`) extract cleanly to `applicationInfo.nativeLibraryDir`, and `MainActivity.kt` sets `ADSP_LIBRARY_PATH` before loading JNI so FastRPC finds the Hexagon DSP skeleton.
4. **Closed-Loop Thermal Protection:**
   - `MainActivity.kt` / `PeakModeViewModel` forwards `PowerManager.getThermalHeadroom(10)` into `HeterogeneousPlanner::set_thermal_headroom()`. As headroom approaches `1.0` (throttling threshold), DREX smoothly derates GPU/NPU share to prevent sudden FPS/tok/s cliffs.

### 2.4 Raspberry Pi 4, Raspberry Pi 5 & Hailo AI HAT+ (ARM64 SBCs)
- **Zero-Flag Auto-ISA:** Running `./build.sh` automatically compiles:
  - **Raspberry Pi 5 (4× Cortex-A76):** `neon_dotprod` (`-march=armv8.2-a+dotprod+fp16`)
  - **Raspberry Pi 4 (4× Cortex-A72):** `neon` (`-march=armv8-a`)
- **Broadcom VideoCore VI / VII GPU:** Automatically discovered through Raspberry Pi OS's Mesa `v3dv` Vulkan Compute driver (`libvulkan.so.1`) with our 16×16 tiled GEMM, 64-thread Decode GEMV, and K-quant SPIR-V shaders.
- **Hailo-8 (26 TOPS) / Hailo-8L (13 TOPS AI HAT+) / Hailo-10H (40 TOPS AI HAT+ 2):**
  - Auto-detected in `CMakeLists.txt` when `sudo apt install hailo-all` is installed (`DREX_HAS_HAILORT=1`).
  - Transfer-Aware Roofline models Pi 5's PCIe Gen3 x1 link (`~0.85 GB/s`, `180 µs` launch latency): tiny decode (`M = 1`) stays on Cortex-A76 CPU (avoiding PCIe tax), while compute-bound prefill (`M = 64, N = 2048, K = 1024`) automatically achieves a **3-way split (NPU 1168 rows + VideoCore VII GPU 336 rows + Cortex-A76 CPU 544 rows → 3.72× estimated speedup)**!

### 2.5 x86_64 & ARM64 Servers
- **CPU ISAs:** Intel AMX (`_tile_dpbf16ps` / `_tile_dpbssd`), AVX-512 BF16/VNNI, AMD Zen 4/5 AVX-512, ARMv9 SVE2 (`-march=armv9-a+sve2+bf16+i8mm`).
- **NUMA Awareness (`DREX_HAS_LIBNUMA`):** Multi-socket Linux servers bind weight slices (`row-mbind`) and `KVCache` pages (`commit_by_kv_head`) to local NUMA nodes via `NumaBuffer` deferred commit, preventing cross-socket UPI/Infinity Fabric stalls.
- **Zero-Sleep Server ThreadPool (`DREX_NO_SLEEP=1`):** Keeps worker threads spinning continuously for sub-microsecond barrier latency in dedicated server deployments.
- **Discrete GPUs:** `CudaBackend` (NVIDIA) and `OpenCLBackend` / `VulkanBackend` with PCIe H2D/D2H bandwidth accounted for in the Roofline cost model.
