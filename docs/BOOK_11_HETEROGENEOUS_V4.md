# Book 11: DREX v4.1 — Heterogeneous CPU + GPU + NPU Compute Architecture

> **Source Files Covered:**
> - HAL Core: `include/drex/hal/{device.hpp,buffer.hpp,backend.hpp,resident_engine.hpp,hetero_planner.hpp,dispatcher.hpp}`
> - Backend Registry: `src/backends/backend_registry.cpp`
> - Runtime Wiring: `src/runtime.cpp`, `include/drex/runtime/runtime.hpp`, `include/drex/core/planner.hpp`, `src/models/qwen2.cpp`
> - All 7 Accelerator Backends: `src/backends/{opencl,vulkan,cuda,metal,npu}/*`
> - Verification Suite: `tests/test_drex_v4_hetero.cpp`

DREX v4.0 transforms dreX_AI from a CPU-only engine into a **zero-dependency, transfer-aware, dynamically load-balanced heterogeneous AI runtime** that utilizes every compute unit available on the host — **CPU + GPU + NPU concurrently** — while staying 100% lean, deterministic, and fault-tolerant.

---

## 1. Architectural Pillars

1. **Zero-Dependency Runtime Discovery:** Every GPU/NPU driver (`OpenCL.dll`/`libOpenCL.so`, `vulkan-1.dll`/`libvulkan.so`, `nvcuda.dll`/`libcuda.so.1`, `d3d12.dll`+`DirectML.dll`, `libQnnHtp.so`, `libhailort.so`) is loaded dynamically via `dlopen`/`LoadLibrary`. A single portable binary runs on bare CPUs, laptops, phones, Raspberry Pis, and multi-GPU servers without missing-DLL crashes.
2. **Empirically Fastest Backend Wins:** When multiple backends drive the same device class (e.g., OpenCL vs Vulkan vs DirectML on Intel Iris Xe or Adreno 830), `drex_probe` benchmarks them live and calls `BackendRegistry::set_preferred_backend(DeviceClass::GPU, winner)` — automatically switching only if a format is unsupported or a device faults.
3. **Transfer-Aware Closed-Form Roofline Solver ($O(1)$):** Never offloads small ops when launch latency or PCIe transfer exceeds CPU compute time.
4. **Disjoint N-Row Sharding + Per-Device Weight Caching:** Eliminates cross-device reduction traffic and amortizes packing/upload to load time.
5. **Graceful Fault Tolerance:** Any accelerator failure (`DeviceLost`, `OutOfDeviceMemory`, `UnsupportedDtype`) transparently triggers CPU execution of that exact row range — inference **never crashes or corrupts output**.

---

## 2. Transfer-Aware Multi-Device Roofline Math (`include/drex/hal/hetero_planner.hpp`)

For any linear layer $Y_{[M, N]} = X_{[M, K]} W_{[N, K]}^T + b_{[N]}$ with weight format $\text{fmt}$, let $\mathcal{S} \subseteq \{\text{CPU}, \text{GPU}, \text{NPU}\}$ be one of the 7 non-empty device subsets (`mask = 1..7`).

Each device $d \in \mathcal{S}$ receives a fraction $\alpha_d \in [0, 1]$ of the $N$ output rows ($\sum_{d \in \mathcal{S}} \alpha_d = 1$), with predicted wall-clock execution time:
$$T_d(\alpha_d, \mathcal{S}) = c_d + \alpha_d \cdot N \cdot s_d$$

### 2.1 Fixed Launch & Input Transfer Overhead ($c_d$)
$$c_d = L_d^{\text{launch}} + L_d^{\text{sync}} + \begin{cases} L_d^{\text{flush}} & \text{if UMA zero-copy} \\ \dfrac{2 M K}{B_d^{\text{H2D}}} & \text{if discrete PCIe} \end{cases}$$

### 2.2 Per-Row Roofline Slope ($s_d$)
Let $W_{\text{row}}(K, \text{fmt})$ be the byte size of 1 weight row (e.g., $2K$ for `BF16`, $\frac{34}{32}K$ for `Q8_0`, $\frac{18}{32}K$ for `Q4_0`, $\frac{144}{256}K$ for `Q4_K`, $\frac{176}{256}K$ for `Q5_K`, $\frac{210}{256}K$ for `Q6_K`). Using the contention-adjusted effective ceilings $P_d^{\text{eff}}(\text{fmt}, \mathcal{S})$ and $B_d^{\text{mem,eff}}(\mathcal{S})$ from Stage 4 profiling:
$$s_d = \max\!\left(\frac{2 M K}{P_d^{\text{eff}}(\text{fmt}, \mathcal{S})},\; \frac{W_{\text{row}}(K, \text{fmt})}{B_d^{\text{mem,eff}}(\mathcal{S})}\right) + \begin{cases} 0 & \text{if UMA zero-copy} \\ \dfrac{2 M}{B_d^{\text{D2H}}} & \text{if discrete PCIe} \end{cases}$$

### 2.3 Exact $O(1)$ Min-Max Water-Filling Solution
Because all devices in $\mathcal{S}$ run concurrently, total layer time is $T^* = \max_{d \in \mathcal{S}} T_d(\alpha_d, \mathcal{S})$. At the optimum, every active device finishes at the exact same instant $T^*$:
$$c_d + \alpha_d N s_d = T^* \implies \alpha_d N = \frac{T^* - c_d}{s_d}$$
Summing over $d \in \mathcal{S}$ gives the closed-form optimal completion time in **5 floating-point operations**:
$$T^*(\mathcal{S}) = \frac{N + \sum_{d \in \mathcal{S}} \dfrac{c_d}{s_d}}{\sum_{d \in \mathcal{S}} \dfrac{1}{s_d}}$$
- If $T^*(\mathcal{S}) \le c_d$ for any $d \in \mathcal{S}$, that device's fixed overhead alone exceeds the rest of the team's total time — so subset $\mathcal{S}$ is pruned immediately (its smaller subset without $d$ strictly dominates!).
- Across all 7 subsets, the planner selects $\arg\min_{\mathcal{S}} T^*(\mathcal{S})$, rounds row counts to 16-row boundaries, and records `speedup_est = T_CPU / T_best`.

### 2.4 Closed-Loop Runtime Adaptation (`record_timing` & `set_thermal_headroom`)
- **`record_timing(DeviceClass, predicted_us, actual_us)`:** Exponentially smooths per-device correction factors if live workloads experience OS scheduling noise or cache pressure.
- **`set_thermal_headroom(float headroom)`:** Wired to Android `PowerManager.getThermalHeadroom(10)` (`0.0` = cool → `1.0` = throttling). Smoothly scales down GPU/NPU thermal derate factors before the SoC hits hard frequency throttling.

### 2.5 Capacity-Tiered Placement (`GPU -> NPU -> CPU`) & Zero-Host-Sync GPU-Resident Execution (`IResidentTransformer`)
Per-op host-synchronized GPU offload copies activations CPU ↔ GPU on every linear op (`169 ops/token` on a 24-layer transformer × ~20–33 µs launch/sync overhead = 3.4–5.6 ms of pure sync overhead). For models smaller than GPU VRAM, DREX v4.1 eliminates per-op host round-trips completely:
- **`PlacementMode` (`hetero_planner.hpp`):** `CpuOnly`, `GpuResidentFull`, `TieredGpuNpuCpu`, and `PerOpHetero`.
- **`plan_model_placement(ModelMemoryFootprint, gpu_free_bytes, npu_free_bytes)`:** Packs layers + KV cache + workspace into GPU VRAM first.
  - When all layers + `lm_head` + KV cache + workspace fit in GPU VRAM, selects **`GpuResidentFull`**.
  - When a large model (e.g., 14B–32B) exceeds VRAM, fills GPU VRAM to capacity (`gpu_layers`), overflows remaining layers to NPU (`npu_layers` up to NPU memory), and runs the residual tail (`cpu_layers`) on CPU (`TieredGpuNpuCpu`).
- **`IResidentTransformer` & `CudaResidentTransformer` (`resident_engine.hpp`, `cuda_backend.cpp`):** Keeps all layer weights and BF16 KV caches in GPU VRAM and runs GPU RMSNorm, Fused Residual+RMSNorm, RoPE+KV-scatter, FlashAttention-2, SwiGLU, and Argmax end-to-end on `CUstream` — capturing the entire `M=1` decode forward pass into a **CUDA Graph** (`cuStreamBeginCapture_v2` / `cuGraphInstantiate_v2` / `cuGraphLaunch`) so decode incurs one single graph launch per token instead of ~169 host syncs.

---

## 3. Supported Accelerator Backends Matrix (v4.1)

| `BackendKind` | Class | Target Hardware | Key Kernels & Formats | Async Mechanism | Status |
|---|---|---|---|---|---|
| `OpenCL` | GPU | Adreno 830, Intel Iris Xe/Arc, AMD, NVIDIA | `image2d_t` BF16, 16×16 tiled BF16, 64-thread Decode GEMV (`M=1`), `Q8_0`, `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K` + binary disk cache | `cl_event` + `clWaitForEvents` | **Live Verified (`max_err=0`)** |
| `Vulkan` | GPU | Android (Adreno/Mali/Xclipse), Raspberry Pi 4/5 (`v3dv`), Windows/Linux | 9 AOT SPIR-V shaders: 16×16 `shared` tiled BF16, 64-thread tree-reduced Decode GEMV (`M=1`), `Q8_0`, `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K` | `VkQueueSubmit` + `VkFence` | **Live Verified (`max_err=0`)** |
| `DirectML` | NPU / GPU | Windows Copilot+ NPUs (`DXCore.dll` MCDM: Intel AI Boost, Snapdragon X, AMD XDNA) & D3D12 GPUs | FP16-packed `DML_OPERATOR_GEMM` (`BF16`, `F16`, `F32`, `Q8_0`, `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`) | `ID3D12CommandQueue` + `ID3D12Fence` | **Live Verified (`Q4_K/Q5_K/Q6_K` < 1.8% FP16 rel_err)** |
| `Metal` | GPU | Apple Silicon M1/M2/M3/M4 (UMA Zero-Copy) | MSL `BF16`, `Q8_0`, `Q4_0` on `MTLResourceStorageModeShared` | `MTLCommandBuffer` | **Implemented (macOS)** |
| `CUDA` | GPU | NVIDIA GeForce / RTX / Hopper / Jetson | Dynamic Driver API + NVRTC `compute_89` PTX: Tensor Core `mma.sync` prefill (`M >= 8`), `Q8_1` + coalesced `dp4a` GEMV (`M <= 4`) across `BF16`/`Q8_0`/`Q4_0`/`Q5_0`/`Q4_K`/`Q6_K`, + `CudaResidentTransformer` | `CUstream` + **CUDA Graph** | **Live Verified (`RTX 5050 sm_120`, `max_rel <= 0.0070`)** |
| `QnnHtp` | NPU | Qualcomm Snapdragon 8 Elite (Hexagon HTP v79, 8 MB VTCM) & 8 Gen 2/3 | Official `qnn-runtime:2.53.0` bundled in APK + complete `QnnGraph` MatMul under `DREX_HAS_QNN_SDK` | `QnnGraph_execute` + safe fallback | **Bundled + Graph Wired** |
| `Hailo` | NPU | Raspberry Pi 5 AI HAT+ (Hailo-8L 13T / Hailo-8 26T / Hailo-10H 40T) & PCIe | Native HailoRT `VDevice` + `ConfiguredInferModel::run_async` over `.hef` tiles + zero-SDK sysfs probe | `hailort::AsyncInferJob` | **Implemented + Roofline Verified** |

---

## 4. Live Measured Benchmarks & Parity (`tests/test_drex_v4_hetero.cpp`)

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
   - **Profile-Guided FlashAttention-2 Dispatch (`src/runtime.cpp`):** Compares profiled `T_gpu_us` (launch + sync + transfer + compute/BW roofline) vs `T_cpu_us`; offloads to GPU **only when `T_gpu_us < 0.90 * T_cpu_us`** (zero magic constants!).
   - **Live `chat_win.bat --bench` (`qwen2.5-0.5b-q4_0.gguf`, zero-Python native BPE):** `0.03 s` load, **`190.30 tok/s`** prefill (`TTFT 236.5 ms`), **`85.25 tok/s`** decode (`ITL avg 11.73 ms`, `p95 12.92 ms`).
4. **Live RTX 5050 Laptop GPU (`sm_120`, 8,150 MB VRAM) + `i7-13700HX` (`avx2_vnni`, 16C 8P/8E) Benchmarks (`Qwen2.5-0.5B-Instruct Q4_K_M`):**
   - **Hardware Probe (`drex_probe`):** RTX 5050 CUDA `BF16 = 2,247.26 GF/s`, `Q8 = 750.10 GOPS`, `Q4 = 815.09 GOPS`, `BW = 258.83 GB/s`, `launch = 17.50 µs`; CPU `608.84 GF/s` BF16 / `1,780.08 GF/s` VNNI4 / `45.58 GB/s` DDR5; Aggregate `[CPU+GPU]` `2,622.82 GF/s | 241.35 GB/s`.
   - **Kernel Parity (`test_drex_v4_hetero`):** CPU AVX2-VNNI `Q5_0` (`max_rel = 0.00670`), `Q4_K` (`0.00677`), `Q6_K` (`0.01063`); Live CUDA `M=1 dp4a` & `M=45 mma.sync` across `Q8_0`, `Q4_0`, `Q5_0`, `Q4_K`, `Q6_K` (`max_rel = 0.00181–0.00699`).
   - **Native CLI (`drex_cli.exe --mode bench`, 45 prompt → 32 gen tokens):** Placement `GPU-Resident Full (24/24 layers + LM Head, CUDA Graph)`, `100.00%` GPU (`5408/5408` ops), **TTFT `20.70 ms`** (**`2,173.66 tok/s`**, **18.6× faster** than `385.30 ms` before), **Decode `255.93 tok/s`** (**`3.91 ms` avg / `3.60 ms` p50 / `3.33 ms` min ITL**, **5.62× faster** than `45.53 tok/s` before).
   - **Shared Library (`bench.bat` via `lib\drex_lib.dll`):** `auto B=1`: **`2,002.5 tok/s` prefill / `288.39 tok/s` decode**; `auto B=4`: **`3,249.0 tok/s` prefill / `686.40 tok/s` decode**; `q8_0 B=1`: **`322.83 tok/s`**; `q4_0 B=4`: **`725.16 tok/s`** (all `100.0%` GPU).
   - **Greedy Parity (`--temp 0`):** GPU-resident (`315.58 tok/s` decode) matches CPU-only `--no-hetero` (`284.79 tok/s` prefill / `58.83 tok/s` decode) bit-for-bit across 10 generated tokens (`9707 0 2585 646 358 7789 498 3351 30 151645`).
   - **Roofline View:** At `3.10–3.47 ms/tok` (`288–323 tok/s`), decode reaches **~44–49% of the raw `1.48 ms` GPU DRAM streaming floor** (~391.86 MB decode weights at 258.8 GB/s).
5. **Fault-Tolerance Verification:** Simulated `DeviceLost` on both GPU and NPU transparently recovered on CPU with exact parity (`max_err < 1e-3`).
