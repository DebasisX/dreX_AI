# Book 4: Hardware Profiling, Auto-ISA & Compile-Time Specialization

> **Source Files Covered:**
> - `include/drex/core/hw_profile.hpp`, `src/hw_profile.cpp`
> - `tools/drex_probe.cpp`, `include/drex/core/hw_autotuner.hpp`, `include/drex/core/hw_autotuner_v6.hpp`, `include/drex/core/hw_autotuner_v7.hpp`
> - `include/drex/hal/online_calibrator.hpp`
> - `include/drex/hal/device.hpp`, `include/drex/hal/hetero_planner.hpp`
> - `CMakeLists.txt`, `build.sh`, `build.bat`

A core philosophy of **dreX_AI** is **Measure Once, Specialize Statically, Adapt Dynamically**:
1. **Measure Once (`drex_probe`):** Probe every CPU core cluster, cache hierarchy, ISA feature, NUMA node, GPU, and NPU empirically on the real machine.
2. **Specialize Statically (`CMakeLists.txt` + `drex_compiled_config.hpp` + `drex_compiled_accel_config.hpp`):** Feed the measured profile back into the compiler so the fastest ISA flags (`avx512_bf16`, `neon_i8mm`, `neon_dotprod`, `sve2`, etc.) and microkernel tile parameters (`MR`, `NR`, `UNROLL`, `PREFETCH_BYTES`) become compile-time `constexpr` constants (`if constexpr` removes runtime dispatch branches completely!).
3. **Adapt Dynamically (`HeterogeneousPlanner` + `OnlineCalibrator`):** At runtime, combine the measured profile with live op dimensions $(M, N, K, \text{fmt})$ and thermal headroom (`PowerManager.getThermalHeadroom` on Android) to split work across CPU, GPU, and NPU in $O(1)$ time, then correct the profile's predictions from measured per-device timings (see §2).

---

## 1. The Heterogeneous Hardware Profiler (`src/hw_profile.cpp` & `tools/drex_probe.cpp`)

`drex_probe` runs the original eight-step sweep (`[1/8]`–`[8/8]` in its output) described in this section, with the **schema v6** (§1.6) and **v7** (§1.9) stages interleaved. The stage names below group that work by purpose.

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
| **CPU Microkernel Sweep** | Sweeps `(MR, NR, UNROLL, MC, NC, KC, gemv_nr, optimal_gemv_threads)` and benchmarks `Pack-B` + `BF16_VNNI2` / `Q8_VNNI4` vs unpacked baselines; v6 Stage 2 then tunes a separate policy per weight format (§1.6). | Picks the exact fastest register tile and only enables `Pack-B`/`VNNI` when it empirically wins. |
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
- **`dtype_rooflines[]`:** Measures isolated prefill (`GFLOP/s`), cold-DRAM decode bandwidth (`GB/s`), theoretical Roofline ceiling, and achieved Roofline `%` efficiency across `f32`, `f16`, `bf16`, `bf16_vnni2`, `q8_0`, `q8_vnni4`, `q5_0`, `q4_0`, `q4_vnni4`, `q4_k`, `q5_k`, and `q6_k` (plus GPU empirical `Q8_0`/`Q4_0` compute probing). In schema v6 each entry also carries that format's CPU and GPU kernel policy (§1.6).
- **`subset_rooflines[]`:** Summarizes effective compute (`GF/s`), bandwidth (`GB/s`), and optimal execution strategy (`CPU Peak`, `Full GPU Offload`, `Full NPU Offload`, `Tiered GPU -> NPU -> CPU Auto`, `Tiered Multi-Device Auto`) for each available subset mask (`1..7`), ensuring every platform follows whichever path is genuinely fastest for a given model and op size.

### 1.6 Schema v6 Stages — Per-Dtype Kernel Policies (`hw_autotuner_v6.hpp`)

Before v6, the hot paths still contained fixed shapes: F16 decode always used one row at a time, the VNNI-4 K-tiles were 48/64 blocks, the VNNI repack crossover was "always for `Q8_0`, `M >= 4` for `Q4_0`/`Q4_K`", FlashGQA used `B_c = 32`, the Vulkan GEMV→GEMM cutoff was `M <= 4`, and the placement solver used a fixed 2500 µs GPU-switch bias. v6 measures all of these. Every decision keeps the analytical default unless a candidate wins by a margin (≥ 3 % unless noted), so a noisy probe never makes a machine slower than an unprobed one.

| Stage | Measures | Stored in |
|---|---|---|
| **1 — Memory hierarchy & thread pool** | Barrier latency of an empty parallel dispatch, single-core bandwidth, work-stealing sub-chunks `{1,2,4,8}`, GEMV grain rows, NUMA remote/local and E/P-core bandwidth ratios | `ThreadPoolProfile`, `numa_remote_bw_ratio`, `e_to_p_bw_ratio` |
| **2 — Per-dtype CPU microkernels** | For every format: GEMV rows `{1,2,4,8}` × K-unroll × prefetch distance/hint `{none, T0, NTA}` on **both** an L1d-way-aliased stride (row bytes a multiple of `l1d_way_bytes`, e.g. `K = 2048/8192`) and an unaliased one; direct-BF16 activations; SwiGLU stream order; GEMV threads; GEMM `MR`/`MC`; VNNI-4 K-tile (`kb_blocks`); and the `M` where repacking to VNNI-4 starts to win | `CpuDtypeKernelPolicy` per `dtype_rooflines[]` entry |
| **3 — Attention & KV cache** | FlashGQA KV tile `B_c ∈ {16,32,64}` (decode and AVX-512 prefill), split-KV trigger length and max splits, attention GFLOP/s at `head_dim ∈ {64,128,256}`, CPU prefill chunk `{128,256,512,1024}` | `AttentionProfile` |
| **4 — Deep per-accelerator** | Real H2D/D2H and KV-export cost, burst vs sustained thermal derate (2 s window, 5 s with `--exhaustive`), per-dtype kernel variant and GEMV→GEMM cutoff sweeps (applied through `apply_tuned_profile`), FlashAttention-2 GFLOP/s at `hd ∈ {64,128,256}`, GPU prefill chunk, NPU `chunk_m` and graph-compile cost | `AcceleratorProfile` (`kv_export_bw_gbps`, `sustained_thermal_derate`, `gpu_prefill_chunk_tok`, `npu_min_m`, …), `GpuDtypeKernelPolicy`, `AttentionProfile::gpu_*` |
| **5 — Quantized contention & P2P** | Concurrent CPU/GPU/NPU contention for quantized (DP4A + VNNI) work as well as dense, and peer bandwidth between GPUs | `contention_matrix[]` (dense and quantized entries), `p2p_bw_gbps` |

**`CpuDtypeKernelPolicy`** (per format): `gemv_nr`, `gemv_nr_aliased`, `gemv_k_unroll`, `gemv_prefetch_bytes`, `gemv_prefetch_hint`, `gemv_threads`, `gemm_mr`, `gemm_nr`, `gemm_mc`, `gemm_kb_blocks`, `vnni_pack_min_m` (`0` = never, `1` = always, `N` = when `M >= N`), `swiglu_contiguous`, `direct_bf16_act`. `RuntimePlanner` indexes these by `WeightFormat` at construction, so the hot path does an array lookup, never a string lookup, and picks `gemv_nr_aliased` when a row's byte length aliases L1d sets.

**`GpuDtypeKernelPolicy`** (per format and accelerator): `best_backend`, `prefill_variant` (e.g. `dp4a`, `fp16`, `tile64x64`), `decode_variant` (e.g. `gemv4row`, `splitk`), `gemv_max_m`, `gemv_split_k`, `use_image2d`, `use_subgroup_red`. Every backend implements `apply_tuned_profile(...)`, so probed choices (including OpenCL `wg_x`/`image2d`, which a fresh process used to reset) survive into every run.

### 1.7 Probe Tiers & CLI

```bash
drex_probe --output drex_hw_profile.json --emit-header build/generated/drex_compiled_config.hpp
```

| Flag | Effect |
|---|---|
| `--quick` | ~10–15 s: coarse sweeps, no thermal window |
| *(default)* | Full sweeps with a 2 s thermal window (about 12 s on a 4-core CPU-only machine; longer with GPUs/NPUs to profile) |
| `--exhaustive`, `--deep` | ~90–120 s: wider sweeps, 512 MB cold buffers, 5 s thermal window |
| `--dtypes f16,q4_0,q8_0` | Only tune these formats' kernel policies |
| `--no-thermal` | Skip the sustained accelerator thermal-derate window |
| `--verify-only` | Load the existing profile, check its fingerprint and re-validate the tuned decode policies against the analytical defaults without rewriting it. Exit code `0` ok, `2` stale, `3` a tuned policy now loses |

`profile.bat` / `profile.sh` forward any of these flags to `drex_probe`.

### 1.8 Fingerprint & Stale Profiles

Every profile since v6 stores a `ProfileFingerprint`: CPU model, ISA, primary GPU name and driver, OS kernel/ABI version, and the probe timestamp. When `DrexRuntime` starts (and again once it has discovered its GPU), it compares that with the live machine. On a mismatch it prints a single `[drex] WARNING: hardware profile '...' is stale: <reason>` line, keeps running on the old profile, and exposes the reason through `profile_stale_reason()` (shown by `/peak` in `drex_cli`). It never re-probes on its own: run `profile.bat` / `profile.sh` again after a CPU, GPU-driver or kernel change.

Schema v5 files still load: missing v6 fields fall back to the analytical defaults derived from cache sizes, and a machine with no profile at all runs entirely on those defaults.

### 1.9 Schema v7 — Physical Devices & Measured Ceilings (`profile_records.hpp`, `hw_autotuner_v7.hpp`)

Schema v7 adds two lists to the profile. Everything in v6 is unchanged, and v4–v6 files still load with both lists empty, which means "unknown".

- **`physical_devices[]`**: one entry per piece of silicon, with a stable `id` and the APIs that drive it. An integrated GPU reachable through Vulkan, OpenCL and DirectML is one device with three backends, so its capacity is never counted twice.
- **`ceilings[]`**: one record per measured rate. Memory records cover sequential reads from L1, L2, last-level cache and DRAM (one thread and all threads), strided and L1d-aliased reads, read + write, and four parallel streams. Compute records cover GEMV and GEMM per weight format on one core, all cores and every accelerator. Each record stores the median, the best sample (`burst`), the relative spread and the sample count. A measurement a backend cannot run is stored as `supported: false` with the reason, not as zero.

---

## 1b. Execution Strategies (`include/drex/core/strategy*.hpp`, `src/strategy_manager.cpp`)

The profile describes the machine. A **strategy** is the plan for one model on that machine: where prefill and decode run, where the LM head runs, which kernel each weight-matrix shape uses, and how many threads. DREX finds it by measuring the loaded model, stores it, and reuses it.

### Modes

| `--tune` | Effect |
|---|---|
| `auto` *(default)* | Apply the stored strategy. If there is none, or it is not validated yet, measure for up to 10 s after loading |
| `quick` | Measure now within the same 10 s budget |
| `deep` | Search without the startup budget (900 s by default). Can be cancelled, and continues where it stopped |
| `verify` | Compare the stored strategy with the default, without changing anything |
| `off` | Automatic placement and profile kernels only |

```bash
drex_cli --model model.gguf --show-strategy                    # what was selected and how well it is proven
drex_cli --model model.gguf --tune deep --strategy-report r.json
```

| Where | How |
|---|---|
| `drex_cli`, `drex_serve` | `--tune`, `--tune-budget <s>`, `--strategy-cache <dir>`; `/tune <mode>` in the interactive chat; `drex_strategy_*` lines in the server's `/metrics` |
| Python | `tune=`, `startup_budget_s=`, `cache_dir=` when creating the runtime, then `tune()`, `cancel_tuning()`, `strategy_summary()`, `strategy_report()` |
| C ABI | `drex_set_tune_options`, `drex_tune`, `drex_cancel_tuning`, `drex_get_strategy_summary`, `drex_get_strategy_report` |
| Environment | `DREX_TUNE` (mode), `DREX_CACHE_DIR` (default: `%LOCALAPPDATA%\drex`, `$XDG_CACHE_HOME/drex` or `~/.cache/drex`) |

### How a strategy wins

1. **Workload.** The model reports its weight-matrix shapes, formats and how often each runs per token.
2. **Kernels.** For each shape, rows per kernel, K-unroll, prefetch, activation format and threads are searched together, because they interact. The current kernel always reaches the final comparison. A shape keeps even a small gain (from 0.5 %), and all changes are then judged together as one candidate under the rules in step 5.
3. **Placements.** CPU only, accelerator resident and accelerator prefill + CPU decode are generated for each device and API. Those that cannot run at the requested precision or do not fit in memory, including the RAM needed while weights are uploaded, are dropped with a recorded reason.
4. **Comparison.** Candidates run on the real model with a fixed synthetic prompt. Plans that share a prefill decode the same sequence in short alternating blocks, so temperature and background load affect both equally. A candidate whose tokens differ from the reference run is rejected.
5. **Promotion.** A challenger replaces the current plan only with a median gain of at least 2 % (TTFT and inter-token latency weighted equally), at most 5 % regression in TTFT, median or p95 inter-token latency, at least five pairs in two windows, a gain in every window, and a 95 % confidence interval above zero. Otherwise the current plan stays.

With an empty cache, the fastest correct candidate is used at once and marked **provisional**. Later starts add measurements until it is **validated**, and from then on a start measures nothing. A changed driver, OS or kernel version triggers a new comparison; the old strategy stays a candidate.

During generation nothing is searched or read from disk. The runtime only records latencies. If the median is more than 10 % slower over three windows in a row, the strategy is marked for comparison at the next start, and it stays active until then.

### Screened LM head

Decode speed with F16 weights is limited by memory bandwidth, so the LM head can only get faster by reading fewer bytes. For greedy decoding on the CPU, the tuner can add an 8-bit copy of the LM head (`include/drex/core/head_screen.hpp`):

1. The 8-bit copy gives every token an approximate score and a proven upper limit for its error.
2. Tokens that cannot reach the best score even with that error are ruled out.
3. The remaining tokens are evaluated with the original F16 weights. If too many remain, the full F16 pass runs instead.

The result is always the F16 argmax. The copy takes about half the size of the F16 LM head in extra RAM (263 MB for Llama-3.2-1B). It is a tuning candidate like any other, so it is only used where it was measured to be faster. Sampling, penalties and other weight formats use the full LM head. The strategy summary shows `screened LM head` when it is active.

### Reading the roofline report

`--strategy-report` and the benchmark PDF list three times for each phase:

- **Ceiling**: the time at the profile's peak compute and bandwidth. Nothing should be faster.
- **Predicted**: the time at sustained rates plus launch overhead.
- **Achieved**: the measured time.

Efficiency is ceiling divided by achieved. It is not capped: more than 100 % means the profile's ceiling is too low, and the report marks it.

The profile's `ceilings` also hold KV reads at 128 to 8192 context tokens (`kv_read`) and the transfer, KV export, launch and sync costs of every accelerator (`kind` = `transfer`). The strategy report's `live` object has the medians of the latest complete window of real requests and the share of operators that ran on the GPU.

### Batched serving

`drex_serve` tunes batches as a workload of their own (`TuneOptions::server_batch`, set from `--max-batch`), stored under a separate key. A trial admits up to four sequences together into a paged KV pool, with the hinted prompt length shared out between them, and measures the batched prefill and 12 decode steps. The candidates are CPU only, operators shared with the GPU, and a resident engine where the backend has a paged KV cache (CUDA). CPU only is measured first because it needs no upload. A candidate that cannot finish one trial in the budget is ruled out for automatic tuning; `deep` still measures it.

The batch stage runs first and shares the startup budget with the text stage. When it uses more than 70 % of the budget, single requests are tuned at the next start. A batch of one uses the single-token kernels found by the text stage. `/metrics` reports the result as `drex_server_strategy_*`, and the strategy report has a `server` section. `verify` does not measure batches.

### What is not covered yet

Strategies are tuned for single text requests and for batched serving. Speculative decoding uses the strategy of its main model without measuring latency per accepted token. Requests with images use the text strategy. Image generation keeps the v6 behaviour. Drift detection watches single requests only, not batches.

---

## 2. Online Calibration (`include/drex/hal/online_calibrator.hpp`)

The profile is measured once, on an idle machine. At runtime, `MultiDeviceDispatcher` reports the wall time of every slice it ran, and `OnlineCalibrator` keeps two multiplicative corrections per device class (CPU, GPU, NPU): `compute_scale` for compute-bound slices and `bw_scale` for memory-bound ones, plus a separate whole-phase channel for resident GPU prefill vs CPU chunked prefill. Each update is an EMA with weight 0.4 (a step change is 87 % absorbed after 4 samples, 92 % after 5), so the row splits `alpha_cpu` / `alpha_gpu` / `alpha_npu` and the GPU-prefill crossover `prefill_gpu_min_seq` follow thermal throttling or a background process within 3–5 steps. Updates are lock-free and allocation-free (one relaxed CAS loop, < 50 ns). `DrexRuntime::calibration_summary()` and `/peak` in `drex_cli` print the current scales.

---

## 3. Zero-Flag Automatic ISA Selection (`CMakeLists.txt` + `build.sh` / `build.bat`)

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

## 4. Generated Compile-Time Artifacts

1. **`drex_hw_profile.json` (v7 schema, `profile_schema_version: 7`; v5 and v6 files still load):** Human-readable & machine-loadable JSON containing CPU topology (including `l1d_ways`, `l1d_way_bytes`, `l2_ways`, `numa_remote_bw_ratio`), ISA flags, `best_isa`, tuned tile constants, `fingerprint`, `attention` (`AttentionProfile`), `threadpool` (`ThreadPoolProfile`), `accelerators[]` (every GPU/NPU `AcceleratorProfile`, including `supports_tensor_cores`, `supports_graph_exec` and the v6 transfer/thermal/NPU fields), `contention_matrix[]` (dense and quantized), `dtype_rooflines[]` (each with its `cpu_policy` and `gpu_policy`), and `subset_rooflines[]`.
2. **`drex_compiled_config.hpp`:** Static CPU `constexpr` constants (`kMr`, `kNr`, `kGemvNr`, `kUnroll`, `kMc`, `kNc`, `kKc`, `kPackB`, `kPackVnni`, `kPrefetchBytes`, `kOptimalGemvThreads`) plus fallback heterogeneous defaults exposed via `compiled_config_json()`. With schema v6 it also bakes `kHasCompiledV6`, the per-format `kCompiledCpuPolicyTable`, `kL1dWayBytes`, `kStealSubchunks`, `kGemvGrainRows`, `kCpuTileBc`, `kCpuPrefillTileBc`, `kSplitKvMinLen`, `kSplitKvMaxSplits` and `kCpuPrefillChunk`, used as the defaults when no JSON is loaded at runtime.
3. **`drex_compiled_accel_config.hpp` (`emit_compiled_accel_header()`):** Ranks live GPUs by **tier first (`CUDA > discrete !is_uma > UMA`)** before selecting the primary accelerator, and emits static heterogeneous v4.1 `constexpr` constants (`DREX_COMPILED_ACCEL_V41_PRESENT`, `kHasGpuBackend`, `kHasNpuBackend`, `kIsUmaZeroCopy`, `kPreferredGpuBackendName`, `kGpuVramMb`, `kGpuResidentPreferred`, `kGpuHasTensorCores`, `kGpuHasGraphExec`, `kGpuUseImage2d`, `kGpuWgX`, `kGpuWgY`, `kDecodeOptimalMask`, `kPrefillOptimalMask`, `kNpuChunkM`), plus the v6 accelerator measurements `kGpuGemvMaxM`, `kGpuKvSyncFixedUsX10` and `kGpuKvSyncBwGbpsX10`.
