# Book 4: Hardware Profiling, Auto-ISA & Compile-Time Specialization

> **Source Files Covered:**
> - `include/drex/core/hw_profile.hpp`, `src/hw_profile.cpp`
> - `tools/drex_probe.cpp`
> - `include/drex/hal/device.hpp`, `include/drex/hal/hetero_planner.hpp`
> - `CMakeLists.txt`, `build.sh`, `build.bat`

A core philosophy of **dreX_AI** is **Measure Once, Specialize Statically, Adapt Dynamically**:
1. **Measure Once (`drex_probe`):** Probe every CPU core cluster, cache hierarchy, ISA feature, NUMA node, GPU, and NPU empirically on the real machine.
2. **Specialize Statically (`CMakeLists.txt` + `drex_compiled_config.hpp` + `drex_compiled_accel_config.hpp`):** Feed the measured profile back into the compiler so the fastest ISA flags (`avx512_bf16`, `neon_i8mm`, `neon_dotprod`, `sve2`, etc.) and microkernel tile parameters (`MR`, `NR`, `UNROLL`, `PREFETCH_BYTES`) become compile-time `constexpr` constants (`if constexpr` removes runtime dispatch branches completely!).
3. **Adapt Dynamically (`HeterogeneousPlanner`):** At runtime, combine the measured profile with live op dimensions $(M, N, K, \text{fmt})$ and thermal headroom (`PowerManager.getThermalHeadroom` on Android) to split work across CPU, GPU, and NPU in $O(1)$ time.

---

## 1. The 4-Stage Heterogeneous Hardware Profiler (`src/hw_profile.cpp` & `tools/drex_probe.cpp`)

### Stage 1 — Silicon Discovery & Core Topology (`HardwareProfile::probe_live()`)
- **x86_64 (`__cpuid` / `__cpuidex`):** Detects AVX2, FMA, F16C, AVX-VNNI, AVX-512F/BW/VL/VNNI/BF16, Intel AMX-BF16/INT8, hybrid Intel P-core / E-core topology (`CPUID 0x1A`), L1d/L2/L3 cache sizes, and NUMA nodes (`libnuma` on Linux).
- **ARM64 (Linux / Android / Raspberry Pi `getauxval(AT_HWCAP)` & `/sys/devices/system/cpu/`):**
  - Detects NEON, FP16, `ASIMDDP` (DotProd), `I8MM`, `BF16`, `SVE`, `SVE2`.
  - Reads per-CPU `cpuinfo_max_freq` to classify **Prime / Big / Little** clusters (e.g., Snapdragon 8 Elite 2× 4.32 GHz Prime Oryon + 6× 3.53 GHz Performance Oryon).
  - **Qualcomm Android `core_id` Collision Fix:** On many Snapdragon kernels, `/sys/devices/system/cpu/cpu*/topology/core_id` reports `0` for multiple distinct physical cores across clusters. DREX deduplicates physical cores by `(physical_package_id, core_id)` AND falls back to counting unique logical CPUs when `core_id` collides — preventing Prime cores from being mistakenly dropped!
- **Accelerator Discovery & Profiling (`tools/drex_probe.cpp` Step 7 + `BackendRegistry::discover_all()`):**
  - Probes all compiled backends safely via dynamic `dlopen`/`LoadLibrary`: **CUDA**, **Metal**, **OpenCL**, **Vulkan Compute**, **Qualcomm QNN HTP**, **Windows DirectML (`DXCore.dll` compute-only MCDM NPU + DXGI)**, and **Hailo-8/8L/10H**.
  - Runs live `profile_device()` micro-benchmarks for every discovered GPU and NPU, records their measured `AcceleratorProfile` entries into `drex_hw_profile.json`, and emits `drex_compiled_accel_config.hpp`.
  - Missing drivers never throw or crash; they simply leave `is_available() == false`.

### Stage 2 — Isolated Compute, Bandwidth & Latency Micro-Benchmarks
For the CPU and **every discovered GPU / NPU backend**, DREX runs live empirical micro-benchmarks:

| Metric | How DREX Measures It | Why It Matters |
|---|---|---|
| **Launch & Sync Latency (`launch_latency_us`, `sync_latency_us`)** | Runs 40 iterations of an empty `drex_nop` kernel / command buffer and averages round-trip wall-clock time. | Prevents sending tiny `M=1` layers to a GPU/NPU whose launch latency (35–180 µs) exceeds CPU runtime. |
| **Isolated Peak Compute (`peak_fp32_gflops`, `peak_bf16_gflops`, `peak_int8_gops`, `peak_int4_gops`)** | Runs compute-bound GEMM (`M=64, N=896, K=896`) across multiple iterations and reports sustained `2·M·N·K / t`. | Establishes the horizontal Roofline compute ceiling $P_d$. |
| **Isolated Cold-DRAM / VRAM Bandwidth (`mem_bw_gbps`)** | Streams a buffer larger than L3 cache (`>= 16 MB`) via `drex_bw_stream` (`float4`/`uvec4` copy) and measures `2·bytes / t`. | Establishes the sloped Roofline memory ceiling $B_d$. |
| **Interconnect Bandwidth (`h2d_bw_gbps`, `d2h_bw_gbps`, `cache_flush_us`)** | `0` H2D/D2H + `~3 µs` `cache_flush_us` on UMA (Android / Apple Metal / iGPU); measured PCIe DMA bandwidth on discrete GPUs & Hailo PCIe NPUs (`~0.85 GB/s` on Pi 5 Gen3 x1, `~12–24 GB/s` on PCIe Gen3/4 x16). | Captures real transfer tax $T_{\text{H2D}} + T_{\text{D2H}}$ for discrete accelerators. |
| **CPU Microkernel Sweep** | Sweeps `(MR, NR, UNROLL, MC, NC, KC, gemv_nr, optimal_gemv_threads)` and benchmarks `Pack-B` + `BF16_VNNI2` / `Q8_VNNI4` vs unpacked baselines. | Picks the exact fastest register tile and only enables `Pack-B`/`VNNI` when it empirically wins. |
| **GPU Kernel & Workgroup Autotune** | Benchmarks OpenCL `image2d_t` vs `16×16` `__local` tiled vs global buffer across `8×8`, `16×16`, `32×8` workgroups, AND compares **OpenCL vs Vulkan vs DirectML** to set `BackendRegistry::set_preferred_backend(DeviceClass::GPU, fastest)`. | Automatically uses the empirically fastest backend & kernel on every GPU (e.g., OpenCL `image2d_t` at 184 GF/s on Iris Xe / Adreno, or Vulkan if OpenCL is missing/slower). |

### Stage 3 — Derived Roofline Ridge Points
For every compute unit $d$ and weight format $\text{fmt}$, DREX computes the **Roofline Ridge Point** (FLOP/byte where a kernel transitions from memory-bound to compute-bound):
$$\text{AI}_{\text{ridge}}(d, \text{fmt}) = \frac{P_d(\text{fmt})}{B_d^{\text{mem}}}$$
- If an operation's arithmetic intensity $\text{AI} = \frac{2MNK}{\text{bytes\_read} + \text{bytes\_written}} < \text{AI}_{\text{ridge}}$, it is **Memory-Bandwidth Bound** (e.g., Decode `M = 1`).
- If $\text{AI} \ge \text{AI}_{\text{ridge}}$, it is **Compute Bound** (e.g., Prefill `M >= 16` or Batched Decode `B >= 8`).

### Stage 4 — Concurrent Contention Matrix (`contention_matrix`)
On Unified Memory (UMA) devices (Snapdragon 8 Elite, Snapdragon 8s Gen 4, Apple Silicon, Intel iGPU laptops, Raspberry Pi 5), CPU, GPU, and NPU all share the same LPDDR DRAM controller! Running them simultaneously can reduce each unit's effective bandwidth (e.g., from `42 + 60 = 102 GB/s` theoretical down to `72 GB/s` measured aggregate).

Both desktop (`tools/drex_probe.cpp`) and Android (`android/app/src/main/cpp/hw_profiler_bridge.hpp`) measure concurrent subsets $\mathcal{S} \in \{1..7\}$ (bitmask `kMaskCPU | kMaskGPU | kMaskNPU`) by running CPU, GPU, and NPU benchmarks **in parallel** (`CPU+GPU`, `CPU+NPU`, `GPU+NPU`, and `CPU+GPU+NPU` on Android) and recording `ContentionEntry` (`cpu_eff_bw_gbps`, `gpu_eff_bw_gbps`, `npu_eff_bw_gbps`, `aggregate_bw_gbps`, `aggregate_gflops`) inside `drex_hw_profile.json`. For **Qualcomm Hexagon HTP NPU**, `QnnHtpBackend::profile_device()` also runs live `QnnGraph` MatMul micro-benchmarks (compiling graphs during warmup before starting any timer) to measure true `launch_latency_us`, compute `peak_int8_gops`/`peak_fp16_gflops`, and `mem_bw_gbps` instead of relying on constants. The `HeterogeneousPlanner` uses these **measured contention-adjusted ceilings** rather than naive isolated sums!

### Stage 5 / Step 8 — Exhaustive Per-Dtype Roofline & Subset Ceilings (`dtype_rooflines`, `subset_rooflines`)
Both `tools/drex_probe.cpp` (`[8/8]`) and Android `hw_profiler_bridge.hpp` sweep every weight format empirically across CPU, fastest GPU, and NPU:
- **`dtype_rooflines[]`:** Measures isolated prefill (`GFLOP/s`), cold-DRAM decode bandwidth (`GB/s`), theoretical Roofline ceiling, and achieved Roofline `%` efficiency across `f32`, `bf16`, `bf16_vnni2`, `q8_0`, `q8_vnni4`, `q5_0`, `q4_0`, `q4_k`, `q5_k`, and `q6_k` (plus GPU empirical `Q8_0`/`Q4_0` compute probing).
- **`subset_rooflines[]`:** Summarizes effective compute (`GF/s`), bandwidth (`GB/s`), and optimal execution strategy (`CPU Peak`, `Full GPU Offload`, `Full NPU Offload`, `Tiered GPU -> NPU -> CPU Auto`, `Tiered Multi-Device Auto`) for each available subset mask (`1..7`), ensuring every platform follows whichever path is genuinely fastest for a given model and op size.

---

## 2. Zero-Flag Automatic ISA Selection (`CMakeLists.txt` + `build.sh` / `build.bat`)

Previously, users on Raspberry Pi 4 vs Pi 5 vs S25 Ultra vs Intel Xeon had to remember manual `-DDREX_ISA=...` flags. DREX v4.0 automates this completely:

```mermaid
flowchart LR
    A["1. First CMake configure (DREX_ISA=auto)"] --> B["2. Build & run drex_probe"]
    B --> C["3. Writes drex_hw_profile.json (best_isa) + drex_compiled_config.hpp"]
    C --> D["4. build.sh / build.bat re-configures CMake"]
    D --> E["5. CMake reads best_isa from JSON -> sets exact -march / /arch flags"]
    E --> F["6. Full optimized build of libdrex_lib, drex_cli & tests"]
```

In `CMakeLists.txt`:
```cmake
if(_DREX_ISA_LC STREQUAL "auto" AND NOT ANDROID AND NOT CMAKE_CROSSCOMPILING AND EXISTS "${DREX_HW_PROFILE_FILE}")
    file(READ "${DREX_HW_PROFILE_FILE}" _DREX_PROF_JSON)
    string(JSON _DREX_PROBED_ISA ERROR_VARIABLE _DREX_JSON_ERR GET "${_DREX_PROF_JSON}" "best_isa")
    if(NOT _DREX_JSON_ERR AND _DREX_PROBED_ISA AND NOT _DREX_PROBED_ISA STREQUAL "scalar")
        string(TOLOWER "${_DREX_PROBED_ISA}" _DREX_ISA_LC)
        message(STATUS "[DREX Auto-ISA] Selected '${_DREX_ISA_LC}' automatically from ${DREX_HW_PROFILE_FILE}")
    endif()
endif()
```

What `best_isa` automatically selects on every machine with **zero manual flags**:
- **Raspberry Pi 4 (Cortex-A72):** `neon` → `-march=armv8-a`
- **Raspberry Pi 5 (Cortex-A76):** `neon_dotprod` → `-march=armv8.2-a+dotprod+fp16`
- **Apple Silicon (M1–M4) / Jetson Orin / S25 Ultra:** `neon_i8mm` → `-march=armv8.6-a+dotprod+i8mm+bf16`
- **ARMv9 Servers (Neoverse V2 / Grace):** `sve2` → `-march=armv9-a+sve2+bf16+i8mm`
- **Intel Laptops (11th–14th Gen / Core Ultra):** `avx512_vnni` or `avx2_vnni`
- **Intel Xeon (Sapphire/Emerald/Granite Rapids):** `amx` / `avx512_bf16`
- **AMD Zen 4 / Zen 5:** `avx512_bf16` / `amd`

---

## 3. Generated Compile-Time Artifacts

1. **`drex_hw_profile.json` (v5 Schema):** Human-readable & machine-loadable JSON containing CPU topology, ISA flags, `best_isa`, tuned tile constants, `accelerators[]` array (every GPU/NPU `AcceleratorProfile`, including `supports_tensor_cores` and `supports_graph_exec`), `contention_matrix[]`, `dtype_rooflines[]`, and `subset_rooflines[]`.
2. **`drex_compiled_config.hpp`:** Static CPU `constexpr` constants (`kMr`, `kNr`, `kGemvNr`, `kUnroll`, `kMc`, `kNc`, `kKc`, `kPackB`, `kPackVnni`, `kPrefetchBytes`, `kOptimalGemvThreads`) plus fallback heterogeneous defaults exposed via `compiled_config_json()`.
3. **`drex_compiled_accel_config.hpp` (`emit_compiled_accel_header()`):** Ranks live GPUs by **tier first (`CUDA > discrete !is_uma > UMA`)** before selecting the primary accelerator, and emits static heterogeneous v4.1 `constexpr` constants (`DREX_COMPILED_ACCEL_V41_PRESENT`, `kHasGpuBackend`, `kHasNpuBackend`, `kIsUmaZeroCopy`, `kPreferredGpuBackendName`, `kGpuVramMb`, `kGpuResidentPreferred`, `kGpuHasTensorCores`, `kGpuHasGraphExec`, `kGpuUseImage2d`, `kGpuWgX`, `kGpuWgY`, `kDecodeOptimalMask`, `kPrefillOptimalMask`, `kNpuChunkM`).
