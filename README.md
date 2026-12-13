# DREX v4.1 (`dreX_AI`) — Profile-Guided, Zero-Copy, Heterogeneous CPU+GPU+NPU AI Engine

DREX (`dreX_AI`) is a zero-dependency C++23/C++26 **heterogeneous CPU + GPU + NPU AI inference engine** built for **LLMs, Multimodal VLMs, and Diffusion / Flow-Matching Image Models** (`Qwen2/2.5`, `Qwen2-VL/2.5-VL`, `Qwen3/Qwen3-MoE`, `Qwen3.5/3.6/3.8 Hybrid DeltaNet`, and `Qwen-Image-2.1`). It combines strict zero-copy `mmap` weight streaming and universal on-load quantization/packing with **compile-time profile-guided specialization (`DREX_ISA=auto` + `drex_compiled_accel_config.hpp`)**, **capacity-tiered `GPU -> NPU -> CPU` model placement**, **zero-host-sync GPU-resident CUDA Graph execution** with Blackwell/Ampere+ Tensor Core (`mma.sync`) prefill + coalesced `dp4a` decode, **AVX2-VNNI4 / AVX-512 / AMX / ARMv9 CPU microkernels**, **full multi-sequence batching (`B >= 1`)**, and a single canonical **shared library (`lib/drex_lib.dll` / `lib/libdrex_lib.so`) with Python ctypes bindings**.

---

## Table of Contents

1. [Key Capabilities & Design Philosophy](#1-key-capabilities--design-philosophy)
2. [Repository Structure](#2-repository-structure)
3. [How Compile-Time Profile-Guided Optimization Works](#3-how-compile-time-profile-guided-optimization-works)
4. [Microkernels, Multi-ISA Support & Pack-B Weight Layout](#4-microkernels-multi-isa-support--pack-b-weight-layout)
5. [Zero-Idle P:E-Weighted Work-Stealing ThreadPool](#5-zero-idle-pe-weighted-work-stealing-threadpool)
6. [Universal Precision Paths & Full `B >= 1` Batching](#6-universal-precision-paths--full-b--1-batching)
7. [Quick-Start Scripts (`.bat` & `.sh`) & Environment Variables](#7-quick-start-scripts-bat--sh--environment-variables)
8. [Shared Library C ABI & Python Bindings](#8-shared-library-c-abi--python-bindings)
9. [Verified Models, Test Suites & Measured Benchmarks](#9-verified-models-test-suites--measured-benchmarks)
10. [How to Extend Kernels, Components, and Models](#10-how-to-extend-kernels-components-and-models)

---

## 1. Key Capabilities & Design Philosophy

- **Zero matrix abstractions**: 64-byte aligned `drex::aligned_vector<T>` buffers and C++23 `std::mdspan` views (`mdspan1d`, `mdspan2d`, `mdspan3d`)—no matrix class hierarchies or hidden copies.
- **Compile-time hardware & heterogeneous accelerator specialization**: `drex_probe` sweeps CPU microkernel shapes (`4x3`, `4x4`, `6x4`, `4x6`), `K`-unroll factors (`1, 2, 4`), L1/L2/L3 cache tiles `(MC, NC, KC)`, prefetch distances, `Pack-B` / `Q8_VNNI4` bandwidth, P:E core ratios, AND all live GPU/NPU accelerators (CUDA, OpenCL, Vulkan, Metal, DirectML, QNN HTP, Hailo) + contention matrix—then emits `generated/drex_compiled_config.hpp` and `generated/drex_compiled_accel_config.hpp` (`kPreferredGpuBackendName`, `kGpuVramMb`, `kGpuResidentPreferred`, `kGpuHasTensorCores`, `kGpuHasGraphExec`, `kDecodeOptimalMask`, `kPrefillOptimalMask`).
- **Capacity-tiered `GPU -> NPU -> CPU` placement & GPU-resident CUDA Graphs (`v4.1`)**: `HeterogeneousPlanner::plan_model_placement()` places an entire model on GPU (`GpuResidentFull`) when model + KV cache + workspace fit in VRAM, eliminating per-op host syncs via `IResidentTransformer` (`CudaResidentTransformer`: GPU RMSNorm, Fused Residual+RMSNorm, RoPE+KV-scatter, FlashAttention-2, SwiGLU, Argmax, and `cuStreamBeginCapture_v2`/`cuGraphLaunch` for `M=1` decode). Models exceeding VRAM cascade overflow layers GPU -> NPU -> CPU (`TieredGpuNpuCpu`), while compute-bound ops can also shard across devices via the $O(1)$ roofline solver.
- **Blackwell/Ampere+ Tensor Core & `dp4a` CUDA kernels**: Runtime-compiled (`compute_89`) NVRTC kernels accelerate prefill (`M >= 8`) via `mma.sync.aligned.m16n8k16` (`BF16`, `Q8_0`, `Q4_0`, `Q5_0`, `Q4_K`, `Q6_K`) and `M <= 4` decode via `drex_quantize_x_q8_1` + coalesced `dp4a` GEMV across `Q8_0`, `Q4_0`, `Q5_0`, `Q4_K`, and `Q6_K`.
- **Cross-platform builds & scripts**: Lean, self-explanatory workflow (`machine_setup.bat/.sh` → `profile.bat/.sh` → `build_lib.bat/.sh` → `bench.bat/.sh` → `chat_win.bat` / `chat_linux.sh`) building canonical `lib/drex_lib.dll` / `lib/libdrex_lib.so`, `drex_probe`, `drex_cli`, and tests (`test_drex_v3`, `test_drex_v4_hetero`, `test_python_shared.py`). Supports composable `--hw-cpu`, `--hw-gpu`, `--hw-npu`, `--hw-all`, and `--hw <spec>` hardware flags across CLI, benchmark suite, C ABI, and Python SDK (`python/drex.py`).
- **Multi-ISA CPU kernels**:
  - **Intel AMX** (`__AMX_TILE__`, `__AMX_BF16__`, `_tile_dpbf16ps` with OS XSAVE tile permission validation and automatic AVX-512 fallback)
  - **AVX-512** (`AVX-512F`, `AVX-512 VNNI`, `AVX-512 BF16` `_mm512_dpbf16_ps`)
  - **AVX2 / FMA / AVX-VNNI** (`dpbusd256_u8s8` INT8 streaming across `Q8_0`, `Q4_0`, `Q8_VNNI4`, **`GGUF_Q5_0`**, **`GGUF_Q4_K`**, and **`GGUF_Q6_K`**)
  - **AMD Zen 1–5** CPUID detection + CCX L3 shared-cache sizing & prefetch tuning
  - **ARM64 & Android (`aarch64`)**: Hardware-probed (`getauxval`) **ARMv9 SVE2 (`svbfdot_f32`, `svusdot_s32`)**, **VLA SVE (`svmla_f32_m`, `svdot_s32`)**, **NEON `i8mm` / `bf16` / `dotprod` (`vbfdotq_f32`, `vusdotq_s32`, `vdotq_s32`)** across `BF16_VNNI2`, `Q8_VNNI4`, `Q4_0`, `Q8_0`, `Pack-B`, and Android big.LITTLE P/E-core frequency scheduling
  - Portable C++23 scalar fallback
- **Universal on-load precision & layout paths**: Seamlessly executes zero-copy `mmap` weights (`.safetensors` `BF16`/`F16`/`F32`/`FP8 E4M3`/`INT8` and standalone `.gguf` `Q8_0`/`Q6_K`/`Q5_K`/`Q4_K`/`Q4_0`/`BF16`/`F16`/`F32`) or converts any checkpoint—even an `FP32` Safetensors model—on load into `BF16`, `F32`, `Q8_0`, or `Q4_0`, optionally interleaved into cache-sequential **`Pack-B` (`BF16_PACKED` / `F32_PACKED`)** panels.
- **Zero-idle always-active `ThreadPool`**: Keeps threads spinning (`DREX_NO_SLEEP=1` default) so worker threads never park/sleep between tight micro-ops, dispatches without `std::mutex`/`condition_variable` overhead, and balances heterogeneous P/E cores using per-worker cache-aligned `WorkSlot` steal queues weighted by empirical P:E speed ratios.
- **Full `B >= 1` Batching across all 5 model families**: Batched prefill, batched multi-sequence decode, batched `KVCache`, batched `GqaAttention`, batched `GatedDeltaNet` recurrent states, and batched `QwenImageDiT::forward_denoise_batch` + `QwenImagePipeline::generate_batch`.
- **Lossless Speculative Decoding**: Both draft-model (`--draft-model`) and zero-RAM N-gram prompt-lookup (`--speculative`) with single-pass `M = K + 1` batch verification and $O(1)$ `KVCache::rewind()`.

---

## 2. Repository Structure

```text
drex_AI/
├── CMakeLists.txt                   # Builds drex_v3_static, lib/drex_lib (.dll/.so), drex_probe, drex_cli, tests
├── machine_setup.bat / .sh          # One-time machine setup (compilers, CUDA NVRTC+cuBLAS staging, initial probe)
├── profile.bat / profile.sh         # Exhaustive per-dtype & HW-subset roofline probe + compile-time header codegen
├── build_lib.bat / build_lib.sh     # Builds optimized lib/drex_lib.dll (.so/.dylib) & drex_cli (Auto-ISA)
├── bench.bat / bench.sh             # Model benchmark suite (--dtype, --batch, --hw-cpu/--hw-gpu/--hw-npu/--hw-all)
├── chat_win.bat / chat_linux.sh     # Interactive chat, /bench, /peak, /tune, /hw, and /models launchers
├── build.bat / build.sh             # Convenience wrapper (probe | shared | all incl. tests)
├── build-android.bat / build-android.sh # Android NDK arm64-v8a cross-build (NEON / DotProd / I8MM / SVE / SVE2)
├── drex_hw_profile.json              # Machine-specific autotuned JSON profile (schema v5 incl. per-dtype rooflines)
├── include/drex/
│   ├── core/
│   │   ├── compiled_config.hpp      # Compile-time constexpr constants + compiled_config_json()
│   │   ├── hw_profile.hpp           # HardwareProfile, ISA enum, AMD Zen detection, env overrides, header emitter
│   │   ├── planner.hpp              # RuntimePlanner (constant-folded when drex_compiled_config.hpp exists)
│   │   ├── parallel.hpp             # Always-active spin ThreadPool + WorkSlot P:E work-stealing
│   │   ├── microkernels.hpp         # Parameterized A*W^T GEMM (MRxNR), GEMV, K_UNROLL & AVX-512 BF16/VNNI
│   │   ├── amx_kernels.hpp          # Intel AMX tile config, OS permission check, BF16 (_tile_dpbf16ps) & INT8 (_tile_dpbsud)
│   │   ├── pack_b.hpp               # Linear Pack-B, VNNI-2 (BF16_VNNI2) & VNNI-4 (Q8_VNNI4) packing + kernels
│   │   ├── quant_weights.hpp        # QuantLinearWeight, convert_and_pack_weight(), GGUF/VNNI/Pack-B ops
│   │   ├── gemm.hpp                 # Cache-blocked parallel linear, Fused SwiGLU & LM-head Argmax
│   │   ├── kernels.hpp              # RMSNorm, Residual+RMSNorm, RoPE, GELU, Online-Softmax Flash-GQA
│   │   ├── simd_ops.hpp             # Cross-ISA SIMD primitives (AVX-512 / AVX2 / scalar)
│   │   ├── status.hpp               # Result<T> / Status (std::expected)
│   │   ├── numa_mem.hpp             # Windows VirtualAllocExNuma & Linux mbind/numa_alloc_onnode + page sharding
│   │   └── types.hpp                # bf16, aligned_vector (64B + NUMA), mdspan1d/2d/3d/strided
│   ├── hal/
│   │   ├── device.hpp / buffer.hpp  # DeviceClass, BackendKind, accelerator capability & DeviceBuffer contracts
│   │   ├── backend.hpp              # IComputeBackend (async GEMM/GEMV, Flash-GQA, free_memory_bytes, resident factory)
│   │   ├── resident_engine.hpp      # IResidentTransformer, ResidentModelDesc, ResidentLayerDesc
│   │   ├── hetero_planner.hpp       # O(1) water-filling roofline solver + GPU -> NPU -> CPU capacity placement
│   │   └── dispatcher.hpp           # WeightShardCache & async multi-device GEMM/GEMV dispatcher
│   ├── loader/
│   │   ├── json_lite.hpp            # Lightweight in-place JSON parser
│   │   ├── mmap_file.hpp            # Zero-copy POSIX/Windows file mmap
│   │   ├── safetensors.hpp          # Zero-copy Safetensors loader (+ F16 fallback conversion)
│   │   └── gguf.hpp                 # Zero-copy GGUF v2/v3 archive
│   ├── components/
│   │   ├── model_config.hpp         # Auto-detect HF config.json or GGUF metadata
│   │   ├── kv_cache.hpp             # Batched KVCache [B, layers, kv_heads, max_seq, head_dim] + rewind()
│   │   ├── gqa_attention.hpp        # Single-barrier Fused QKV + M-RoPE + forward_batch()
│   │   ├── gated_deltanet.hpp       # O(1) recurrent linear attention + forward_batch()
│   │   ├── vision_encoder.hpp       # ViT + 2D RoPE + 2x2 Spatial Patch Merger
│   │   ├── vae_qwen_image.hpp       # AutoencoderKLQwenImage (RGBA <-> packed latents)
│   │   ├── moe_ffn.hpp / swiglu_ffn.hpp / gelu_ffn.hpp / adaln_norm.hpp
│   │   └── embedding.hpp / rms_norm.hpp / rope.hpp / nd_rope.hpp / timestep_embed.hpp / flow_euler_scheduler.hpp / image_io.hpp / lm_head.hpp
│   ├── models/
│   │   ├── model_base.hpp           # IModel interface (single & batch prefill/decode, resident placement hook)
│   │   ├── qwen2.hpp                # Unified Dense / MoE / Hybrid DeltaNet / VL model + GPU-resident fast paths
│   │   └── qwen_image.hpp           # QwenImageDiT (prefix KV-cache, forward_denoise_batch) & QwenImagePipeline
│   └── runtime/
│       ├── runtime.hpp              # DrexRuntime (single, batch, speculative, draft-model)
│       └── c_api.h                  # Flat C ABI exported by lib/drex_lib.dll / lib/libdrex_lib.so
├── lib/
│   └── drex_lib.dll / libdrex_lib.so # Single canonical shared library output (+ staged NVRTC/cuBLAS DLLs on Windows)
├── src/
│   ├── hw_profile.cpp               # CPUID + OS topology probe + accelerator probe + v5 JSON & C++ header codegen
│   ├── parallel.cpp                 # Lock-free always-active work-stealing ThreadPool implementation
│   ├── runtime.cpp                  # DrexRuntime + full C ABI (v2 create, hw_mask, sampling, stream, speculative, batch, image)
│   ├── backends/
│   │   ├── backend_registry.cpp     # Dynamic GPU/NPU discovery & empirical fastest-backend selection
│   │   ├── cuda/cuda_backend.cpp    # NVRTC + cuBLAS CUDA Driver API (Tensor Core prefill, dp4a decode, CUDA Graph resident pass)
│   │   ├── opencl/ & vulkan/        # Mobile & desktop GPU backends (image2d_t, 64-thread GEMV, Flash-GQA)
│   │   ├── metal/metal_backend.mm   # Apple Silicon UMA GPU backend
│   │   └── npu/                     # DirectML (Copilot+ NPU/GPU), QNN HTP (Snapdragon 8 Elite), HailoRT (Pi AI HAT+)
│   └── models/
│       ├── qwen2.cpp                # Unified Qwen LLM/VLM loader, GPU-resident & tiered layer execution
│       └── qwen_image.cpp           # Qwen-Image-2.1 DiT, T2I/I2I/OmniEdit & batched denoising
├── python/
│   ├── drex.py                      # Canonical zero-dependency ctypes SDK (DrexRuntime, SamplingParams, HW masks, DrexImagePipeline)
│   └── drex_v3.py                   # Backward-compatible re-export shim for python.drex
├── scripts/
│   ├── synth_models.py              # Pure-Python deterministic Safetensors test/bench generator (all 5 families)
│   ├── bench_models.py              # Shared-library benchmark runner (--dtype, --batch, --hw-*, sampling)
│   ├── probe_hardware.py            # Probe wrapper
│   ├── drex_io_helper.py             # HuggingFace tokenizer & Pillow bridge
│   └── quantize_to_gguf.py          # Offline HF Safetensors -> GGUF (Q4_0 / Q4_K / Q8_0) converter
├── tools/
│   ├── drex_probe.cpp               # Exhaustive hardware probe, per-dtype roofline table & header autotuner
│   └── drex_cli.cpp                 # Unified CLI (chat, bench, llm, t2i, i2i, edit, --hw-cpu/--hw-gpu/--hw-npu/--hw-all, full sampling)
└── tests/
    ├── test_drex_v3.cpp             # 23 C++ core ISA, kernel & E2E verification tests
    ├── test_drex_v4_hetero.cpp      # Heterogeneous planner, hw_mask, CPU VNNI K-quant, & live GPU/NPU parity tests
    └── test_python_shared.py        # 11 shared-library Python tests (all 5 models, batching, sampling, hw_mask)
```

---

## 3. How Compile-Time Profile-Guided Optimization Works

Traditional runtimes defer tile sizes, unroll depths, prefetch distances, and thread policies to runtime branches on every kernel call. DREX v3 resolves those decisions **before compilation**:

```text
  [1] drex_probe (CPUID + L1/L2/L3 + Microkernel & Bandwidth Sweeps)
                       │
                       ▼  (merged with DREX_* environment overrides)
         drex_hw_profile.json  +  build-intel/generated/drex_compiled_config.hpp
                                        │
                                        ▼  (#if __has_include("drex_compiled_config.hpp"))
                         drex::cfg::kMr, kNr, kGemvNr, kUnroll,
                         kPrefetchBytes, kMc, kNc, kKc, kPackB,
                         kPackVnni, kNoSleep, kThreads, kPeRatioPct
                                        │
                                        ▼
               CMake (-march / -QxAVX512 / -DDREX_ISA_*) compiles:
               • microkernels.hpp / pack_b.hpp (template constexpr loops)
               • planner.hpp (zero-overhead constant-folded tile plans)
               • drex_lib.dll / libdrex_lib.so + drex_cli
```

1. **Autotuning & Override Merge (`hw_profile.cpp` / `drex_probe.cpp`)**:
   - Empirically benchmarks `4x3`, `4x4`, `6x4`, and `4x6` GEMM register tiles, sweeps `K_UNROLL` (`1`, `2`, `4`), measures cold-DRAM GEMV bandwidth (`> 8x L3`) for unpacked streaming vs `Pack-B`, sweeps **`VNNI-2` (`BF16_VNNI2` vs unpacked BF16)** and **`VNNI-4` (`Q8_VNNI4` vs row-major `Q8_0`)** GEMMs (`M=32, N=1024, K=1024`), and probes heterogeneous P/E core throughput (`e_to_p_ratio`).
   - Calls `apply_env_overrides()` so explicit user settings (`DREX_DTYPE`, `DREX_PACK_B`, `DREX_PACK_VNNI`, `DREX_UNROLL`, etc.) override auto-selected choices deterministically.
2. **Codegen Header (`emit_compiled_header()`)**:
   - Writes `build-intel/generated/drex_compiled_config.hpp` defining `DREX_COMPILED_PROFILE 1` and compile-time `constexpr` constants in namespace `drex::cfg`.
3. **Runtime Inspection**:
   - `drex::cfg::compiled_config_json()` / C ABI `drex_get_compiled_config()` / Python `compiled_config()` returns the exact parameters baked into the compiled binary.

---

## 4. Microkernels, Multi-ISA Support, `Pack-B`, and VNNI-2 / VNNI-4 Packing

### 4.1 Dynamic `MR x NR` & `K_UNROLL` Parameterized Microkernels
- In [`include/drex/core/microkernels.hpp`](include/drex/core/microkernels.hpp), hot GEMM and GEMV inner loops are templated on `K_UNROLL = cfg::kUnroll`, `PREFETCH_BYTES = cfg::kPrefetchBytes`, and register tile `MR x NR`. Because these are compile-time constants (`if constexpr`), the compiler eliminates branch checks, emits optimal FMA accumulation chains, and schedules software `PREFETCHT0` instructions at the probed byte distance.
- On CPUs with `__AVX512BF16__`, GEMM tiles automatically use native `_mm512_dpbf16_ps` paired BF16 dot instructions.
- On Intel AMX-capable CPUs (`__AMX_TILE__` + `__AMX_BF16__` / `__AMX_INT8__`), [`include/drex/core/amx_kernels.hpp`](include/drex/core/amx_kernels.hpp) verifies OS XSAVE tile permission (via `GetEnabledXStateFeatures` on Windows or `arch_prctl` on Linux) before dispatching `_tile_dpbf16ps` (`BF16_VNNI2`) or `_tile_dpbsud` (INT8 TMUL), seamlessly falling back to AVX-512 when OS permission or tile alignment is absent.
- On AMD CPUs (`AuthenticAMD`), [`src/hw_profile.cpp`](src/hw_profile.cpp) parses CPUID family/model to identify **Zen 1 through Zen 5**, determines CCX L3 topology, and sets cache-aware `(MC, NC, KC)` tiling.

### 4.2 Persistent Linear `Pack-B`, `BF16_VNNI2`, and `Q8_VNNI4` Layouts ([`pack_b.hpp`](file:///c:/Users/debas/Desktop/drex_AI/include/drex/core/pack_b.hpp))
HuggingFace `.safetensors` store row-major `W[N, K]`, where reading `NR` rows simultaneously across `k` splits L2/TLB hardware prefetch streams:

- **Linear `Pack-B` (`BF16_PACKED` / `F32_PACKED`)**: Reorganizes `W[N, K]` into `ceil(N / NR)` panels of `[K, NR]` (`b_panel[k * NR + r]`), turning `NR` strided streams into 1 sequential unit-stride stream per panel.
- **`VNNI-2` Packing (`BF16_VNNI2`, `NR = 16` AVX-512/AMX or `8` AVX2)**:
  - Layout: `[ceil(N / NR), (K + 1) / 2, NR, 2]` storing adjacent `(2k, 2k+1)` BF16 weight pairs per output lane.
  - Matches Intel AMX `_tile_dpbf16ps` (`64B` per `2-K` step) and AVX-512 BF16 `_mm512_dpbf16_ps` 1:1 with zero extra permutation.
  - Even on AVX-512F / AVX2 CPUs without `_mm512_dpbf16_ps` (such as Tiger Lake `i7-1165G7`), ONE 512-bit load `_mm512_loadu_si512` unpacks two `K`-slices (`k0` via `_mm512_slli_epi32(v, 16)`, `k1` via `_mm512_and_epi32(v, 0xFFFF0000)`) across 16 outputs simultaneously—boosting `M=32, N=1024, K=1024` GEMM from **230.9 GFLOP/s** (unpacked) to **280.3 GFLOP/s** (`+21.4%`) and raising real `Qwen2.5-0.5B` `B=4` decode from **84.50 tok/s** to **114.67 tok/s** (`+35.7%`).
- **`VNNI-4` Packing (`Q8_VNNI4`, `NR = 16` AVX-512 VNNI or `8` AVX-VNNI/AVX2)**:
  - Layout per 32-`K` block inside each `NR`-wide panel: `[float scales[NR]]` followed by `uint8_t qs_u8[8][NR][4]`, where each `int8` weight quad `[4q..4q+3]` is stored shifted by `+128` (`u8`) so **ONE 64-byte load + broadcast `int32` activation quad** drives `_mm512_dpbusd_epi32` (`u8 * s8 -> i32`) across 16 outputs with zero horizontal reductions (plus exact `ab.d_sum128` offset subtraction per block).
  - Supports both on-load quantization (`F32`/`BF16`/`F16` -> `Q8_VNNI4`) and direct zero-dequantization repacking from `GGUF Q8_0` (`convert_and_pack_weight`), delivering **698.9 tok/s `B=1` prefill** (`2.84×` vs `q8_0`) and **176.38 tok/s `B=4` decode** (`2.0×` vs `q8_0`) on real `Qwen2.5-0.5B-Instruct`.

---

## 5. Zero-Idle P:E-Weighted Work-Stealing ThreadPool

Small models execute over 150 tiny kernels per token; sleeping OS worker threads in condition variables destroys tail latency.

- **Always-Active Spin Mode (`DREX_NO_SLEEP=1`, default `true`)** in [`include/drex/core/parallel.hpp`](include/drex/core/parallel.hpp) & [`src/parallel.cpp`](src/parallel.cpp):
  - All workers—including caller **Worker 0** pinned to P-core 0—spin with `_mm_pause()` on atomic epoch generation counters (`active_gen_`), bypassing kernel `std::mutex` / `condition_variable` syscalls completely so threads never go idle between model layers or ops.
  - Note: A process exiting or switching pools cleanly shuts workers down when `ThreadPool` is destroyed (`stop_ = true`), keeping zero leaked background threads.
- **P:E-Weighted & NUMA-Local-First Dynamic `WorkSlot` Work-Stealing**:
  - Instead of a single contended global atomic cursor or fixed static chunks that stall when one core hits an OS interrupt or E-core latency, each worker owns a cache-line padded (`alignas(64)`) `WorkSlot` initialized with a **P:E capacity weight** (`DREX_PE_RATIO`, default `60%` for E-cores relative to P-cores).
  - Once a P-core finishes its own range `[cur, end)`, it steals **half of the remaining items** from **same-NUMA-node peers first** before crossing sockets (`numa_aware_`), guaranteeing 100% core utilization without needless remote-socket cache traffic.
- **Full Multi-Socket NUMA Awareness (`DREX_NUMA`, auto-enabled when `numa_nodes > 1`)**:
  - **Topology & Processor-Group Affinity**: Maps per-core NUMA nodes + Windows `processor_group` masks (`SetThreadGroupAffinity`, scaling beyond 64 logical CPUs) and Linux `CPU_ALLOC` (>1024 CPUs) in [`src/hw_profile.cpp`](file:///c:/Users/debas/Desktop/drex_AI/src/hw_profile.cpp) and [`src/parallel.cpp`](file:///c:/Users/debas/Desktop/drex_AI/src/parallel.cpp).
  - **Zero-Worker-0-Init Sharded Allocation (`NumaBuffer<T>`)**: Uses [`numa::NumaBuffer`](file:///c:/Users/debas/Desktop/drex_AI/include/drex/core/numa_mem.hpp) (`VirtualAlloc(MEM_RESERVE)` on Windows / `mmap` on Linux + parallel per-worker `VirtualAllocExNuma(MEM_COMMIT)` or `mbind(MPOL_BIND)`) so large packed weights and KV tensors never fault first on Worker 0 before workers touch their slices.
  - **Zero-Copy `mmap` Row & KV-Head Sharding**: Binds unmodified `mmap` weight row slices per socket via [`numa::bind_tensor_rows_by_workers`](file:///c:/Users/debas/Desktop/drex_AI/include/drex/core/numa_mem.hpp) and shards [`KVCache`](file:///c:/Users/debas/Desktop/drex_AI/include/drex/components/kv_cache.hpp) (`commit_by_kv_head`) across `(batch, layer, kv_head)` blocks so GQA attention heads read local DRAM during long-context decode.
- **Roofline Ridge-Point Probing & Machine-Tier Adaptation**:
  - [`tools/drex_probe.cpp`](file:///c:/Users/debas/Desktop/drex_AI/tools/drex_probe.cpp) and `HardwareProfile::compute_roofline_metrics()` measure peak FP/BF16 GFLOP/s, VNNI-4 GFLOP/s, aggregate DRAM bandwidth (`mem_bw_gbps`), and single-socket local bandwidth (`local_mem_bw_gbps`) to compute exact Arithmetic Intensity ridge points (`ridge_ai_bf16 = Peak / BW`, `ridge_batch_bf16 = ceil(I*)`, `ridge_ai_q8`, `ridge_batch_q8`).
  - Automatically classifies hosts into `MachineTier` (`low_end`, `mid_range`, `high_end_server`), bakes `DREX_COMPILED_ROOFLINE_PRESENT` constants into `drex_compiled_config.hpp` (`drex_get_compiled_config()` in the shared library), and drives [`RuntimePlanner`](file:///c:/Users/debas/Desktop/drex_AI/include/drex/core/planner.hpp) (`is_compute_bound`, thread count, and work-stealing `min_grain`) for peak memory-bound and compute-bound utilization across laptops, desktops, and multi-socket servers.

---

## 6. Universal Precision Paths & Full `B >= 1` Batching

### 6.1 Universal On-Load Precision & Layout Engine (`convert_and_pack_weight`)
Defined in [`include/drex/core/quant_weights.hpp`](include/drex/core/quant_weights.hpp):
- Every linear layer in Dense LLMs, VLMs, Qwen3-MoE, Qwen3.5 Hybrid DeltaNet, and Qwen-Image-2.1 DiT passes through `convert_and_pack_weight(W, target_fmt, pack_b, arena, pool)`:
  - Zero-copy `mmap` when the on-disk format already matches the requested runtime format (`DREX_DTYPE=auto`).
  - Parallel in-RAM conversion from any source format (`F32`, `F16`, `BF16`) to **`bf16`**, **`bf16_vnni2`**, **`f32`**, **`q8_0`**, **`q8_vnni4`**, or **`q4_0`**, plus linear **`Pack-B`** interleaving (`bf16_packed`, `f32_packed`) or direct `GGUF Q8_0 -> Q8_VNNI4` repacking.
  - Example: An `FP32` HuggingFace checkpoint on disk can be run directly in `BF16 + Pack-B`, `Q8_0`, or `Q4_0` purely via `DREX_DTYPE` or `--quant` / `dtype=` without converting files on disk.

### 6.2 Full Multi-Sequence Batching (`B >= 1`)
- **KV Cache ([`include/drex/components/kv_cache.hpp`](include/drex/components/kv_cache.hpp))**: Stores per-sequence KV slots `[B, layers, kv_heads, max_seq, head_dim]` with `ensure_batch_size(B)` and per-slot length tracking (`seq_len(b)`).
- **Attention & Linear Attention**: `GqaAttention::forward_batch` and `GatedDeltaNet::forward_batch` process `B` active sequences simultaneously in shared `M = B` GEMMs (turning memory-bound `M = 1` GEMVs into register-blocked `MR x NR` GEMMs!) while updating each sequence's independent causal/recurrent state—verified bit-exact (`max_diff = 0`) against independent `B = 1` runs.
- **Image Diffusion ([`src/models/qwen_image.cpp`](src/models/qwen_image.cpp))**: `QwenImageDiT::forward_denoise_batch` locks the `t=0` prefix KV cache once across all `B` latent trajectories and denoises `M = B * img_seq` patches together with distinct per-item seeds, feeding `QwenImagePipeline::generate_batch`.

---

## 7. Quick-Start Scripts (`.bat` & `.sh`) & Environment Variables

### 7.1 Environment Variables (Applied at Profile/Compile Time & Runtime)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `DREX_DTYPE` | `auto` | Target runtime weight format: `auto`, `bf16`, `bf16_vnni2`, `f32`, `q8_0`, `q8_vnni4`, `q4_0`, `bf16_packed`, `f32_packed` |
| `DREX_PACK_B` | `0` (probed) | Force `NR`-interleaved Pack-B layout (`1` = enable, `0` = disable) |
| `DREX_PACK_VNNI` | `1` (probed) | Enable `BF16_VNNI2` / `Q8_VNNI4` VNNI-2/VNNI-4 panel packing when `pack_b=1` (`1` = enable, `0` = disable) |
| `DREX_NO_SLEEP` | `1` | Keep worker threads spinning (`1` = always active zero-idle spin, `0` = park when idle) |
| `DREX_NUMA` | auto (`numa_nodes > 1`) | Force multi-socket NUMA mode (`1` = local-first stealing + sharded weights/`KVCache` + `mbind`/`VirtualAllocExNuma`, `0` = off) |
| `DREX_ISA` | `auto` | Force ISA target: `auto`, `avx2`, `avx2_vnni`, `avx512f`, `avx512_vnni`, `amx`, `neon`, `neon_dotprod`, `neon_i8mm`, `sve`, `sve2`, `scalar` |
| `DREX_THREADS` | auto (`physical_cores`) | Total worker threads including Worker 0 |
| `DREX_PE_RATIO` | `0.60` (60%) | E-core throughput weight relative to P-cores for dynamic work partitioning & stealing |
| `DREX_BATCH_SIZE` | `1` | Default compiled batch capacity (`B`) |
| `DREX_MR`, `DREX_NR`, `DREX_GEMV_NR` | probed | Override GEMM `MR x NR` and GEMV `NR` microkernel widths |
| `DREX_UNROLL` | probed (`1, 2, 4`) | Inner K-loop unroll factor compiled into microkernels |
| `DREX_PREFETCH_DIST` | probed (`256`) | Software prefetch distance in bytes (`0` disables prefetch) |
| `DREX_MC`, `DREX_NC`, `DREX_KC` | probed | L2/L3/L1 cache tile sizes |
| `DREX_REPROFILE` | `0` (`1` in `run`) | Force re-running `drex_probe` and regenerating `drex_compiled_config.hpp` |
| `DREX_QUICK_PROBE` | `0` (`1` default in `run`) | Fast micro-sweep mode for rapid build-and-run iteration |
| `DREX_BUILD_DIR` | `build-intel` / `build` | Custom CMake build directory |

### 7.2 Cross-Platform Workflow Examples

**Clean 5-Step Workflow (Windows / Linux / macOS / Raspberry Pi):**
```powershell
# 1. One-time machine setup (compilers, CMake, CUDA NVRTC + cuBLAS staging into lib\)
.\machine_setup.bat             # Add --check for diagnostics, --msvc for DirectML NPU/GPU SDK

# 2. Profile machine: prints per-dtype roofline vs. achieved % + HW subset guide, emits compiled headers
.\profile.bat

# 3. Build optimized canonical shared library (lib\drex_lib.dll) & CLI (build\drex_cli.exe)
.\build_lib.bat

# 4. Benchmark any model (pick --dtype and --hw-cpu / --hw-gpu / --hw-npu / --hw-all)
.\bench.bat models\qwen2.5-0.5b-instruct-q4_k_m.gguf --dtype auto,bf16,q8_vnni4 --batch 1,4 --hw-all
.\bench.bat models\qwen2.5-0.5b-instruct-q4_k_m.gguf --dtype auto,f32,q8_vnni4 --batch 1 --hw-cpu

# 5. Launch interactive chat / CLI
.\chat_win.bat                  # Interactive Chat + /bench + /peak + /tune + /hw <spec> + /models
```
```bash
# Linux / macOS / Raspberry Pi equivalent
chmod +x machine_setup.sh
./machine_setup.sh              # Add --with-hailo on Raspberry Pi AI HAT+
./profile.sh                    # Exhaustive per-dtype roofline & HW subset probe
./build_lib.sh                  # Compile optimized lib/libdrex_lib.so (.dylib) & build/drex_cli
./bench.sh models/your-model.gguf --dtype auto,bf16,q8_vnni4 --hw-all
./chat_linux.sh                 # Interactive Chat / CLI

# Android ARM64 (NDK cross-compile: neon, neon_dotprod, neon_i8mm, sve, sve2)
DREX_ISA=neon_dotprod ANDROID_NDK_HOME=/path/to/android-ndk ./build-android.sh all
```
```powershell
# Windows -> Android ARM64 NDK cross-compile
set ANDROID_NDK_HOME=C:\Android\Sdk\ndk\27.0.12077973&& set DREX_ISA=neon_dotprod&& .\build-android.bat all
```
*(You can also run `.\bench.bat all` or `.\build\drex_cli.exe --mode bench --model <path> --hw-gpu --dtype bf16 --top-k 40 --top-p 0.9 --min-p 0.05 --repeat-penalty 1.1` directly.)*

---

## 8. Shared Library C ABI & Python Bindings

### 8.1 Flat C ABI ([`include/drex/runtime/c_api.h`](include/drex/runtime/c_api.h))
Exported with `DREX_API` (`__declspec(dllexport)` / `__attribute__((visibility("default")))`) by `drex_lib.dll` / `libdrex_lib.so`:
- **Introspection & Hardware Mask**: `drex_get_compiled_config(buf, cap)`, `drex_set_hw_mask(rt, DREX_HW_CPU|DREX_HW_GPU|DREX_HW_NPU)`, `drex_get_hw_mask(rt)`, `drex_get_placement_summary(rt, buf, cap)`, `drex_vocab_size(rt)`
- **LLM / VLM Runtime**:
  - `drex_create_v2(hw_profile_json, max_seq_len, max_batch_size, dtype, pack_b, hw_mask)` (plus `drex_create_ex` / `drex_create`)
  - `drex_load_model(handle, model_path)` / `drex_load_draft_model(handle, draft_path)` / `drex_destroy(handle)` / `drex_last_error(handle)`
  - `drex_sampling_default()`, `drex_prefill_ex(...)`, `drex_decode_next_ex(...)`, `drex_generate_stream(...)`, `drex_generate_speculative(...)`, `drex_forward_logits(...)`
  - `drex_prefill_batch_ex(...)`, `drex_decode_batch_ex(...)`, `drex_generate_batch_ex(...)` (plus legacy temperature-only overloads)
  - `drex_get_stats(handle, &drex_stats_t)` (including `itl_p50_ms`, `itl_p95_ms`, `active_hw_mask`, `gpu_ops`, `total_ops`, `gpu_row_pct`)
- **Diffusion / Qwen-Image-2.1**:
  - `drex_image_create_ex(hw_profile_json, dit_path, dit_config, vae_dir, text_encoder_dir, dtype, pack_b, hw_mask)`
  - `drex_image_t2i_batch(...)`, `drex_image_destroy(handle)`, `drex_image_last_error(handle)`

### 8.2 Python SDK ([`python/drex.py`](python/drex.py))
Zero external dependencies (uses standard library `ctypes`; `python/drex_v3.py` remains as a compatibility shim):

```python
from python.drex import DrexRuntime, SamplingParams, HW_CPU, HW_GPU, HW_ALL, compiled_config

print(compiled_config())  # Inspect baked MR/NR, unroll, ISA, pack_b, no_sleep, threads

sp = SamplingParams(temperature=0.7, top_k=40, top_p=0.9, min_p=0.05, repeat_penalty=1.1, seed=42)
with DrexRuntime(max_seq_len=512, max_batch_size=4, dtype="auto", hw_mask=HW_ALL) as rt:
    rt.load_model("./models/qwen2.5-0.5b-instruct-q4_k_m.gguf")
    out = rt.generate([1, 2, 3], max_new_tokens=32, sampling=sp, on_token=lambda t: None)
    batch_out = rt.generate_batch([[1, 2, 3], [4, 5, 6, 7]], max_new_tokens=32)
    print(rt.placement_summary(), rt.stats())
```

---

## 9. Verified Models, Test Suites & Measured Benchmarks

### 9.1 Running All Verification Tests

**C++ Suites (`ctest --test-dir build --output-on-failure`):**
```powershell
ctest --test-dir build --output-on-failure -V
# Or run individually:
.\build\test_drex_v3.exe         # 23 core CPU/ISA/model tests
.\build\test_drex_v4_hetero.exe  # Heterogeneous planner, CPU VNNI K-quant, & live GPU/NPU parity tests
```
`test_drex_v3` verifies (23 tests):
1–4. GEMM/GEMV microkernels, Fused Gate+Up+SwiGLU, Fused Residual+RMSNorm, Flash-GQA vs FP64
5. Heterogeneous P/E-core dynamic weighted scheduler
6. Zero-copy mmap + Qwen2.5 prefill/decode KV-cache consistency (`max_diff=0`)
7. Qwen3-MoE (QK-Norm + packed 3D experts + shared expert, `max_diff=0`)
8. Qwen3.5 / 3.6 / 3.8 Hybrid (3:1 Gated DeltaNet + Gated Full Attn, `max_diff=0`)
9. Qwen2-VL / Qwen2.5-VL Multimodal (ViT + 2D RoPE + 2x2 Merger + 3D M-RoPE)
10–11. SIMD GELU & Zero-copy Quantized kernels (`INT8` & `GGUF Q8_0`)
12. Qwen-Image-2.1 Pipeline (`T2I` + `I2I` + Multi-Image `OmniEdit` + Prefix KV-Cache + RGBA I/O)
13–15. Vectorized `Q4_0`/`Q4_K`/`Q6_K` kernels, Standalone `GGUF Q4_0` E2E, Lossless Speculative Decoding (`accepted=10/10`)
16. `Pack-B` (`BF16`/`F32`, `NR=4,8`) & universal `FP32 -> BF16/Q8_0/Q4_0` conversion
17. Zero-Idle Always-Active P:E Work-Stealing `ThreadPool` (`256/256 exact`)
18. Full Batching (`B=3`) bit-exact match vs `B=1` (`FP32->BF16 + Pack-B + Hybrid DeltaNet`)
19. Batched (`B=2`) Qwen-Image-2.1 T2I Pipeline + `Pack-B`
20. Expanded C ABI Shared-Lib Interface (`drex_create_ex`, `drex_generate_batch`, `drex_get_stats`, `drex_get_compiled_config`)
21. VNNI-2 (`BF16_VNNI2`, odd `K=63` & `K=128`) & VNNI-4 (`Q8_VNNI4` vs `Q8_0` & FP64) kernels + E2E `B=3` batching
22. Multi-socket NUMA & Roofline support (`DREX_NUMA`, local-first stealing, `NumaBuffer` deferred commit without Worker-0 zero-init, `commit_by_kv_head`, `bind_tensor_rows_by_workers`, and `LowEnd`/`HighEndServer` Roofline Ridge-Point checks)
23. ARM64 NEON / DotProd / I8MM / SVE / SVE2 ISA parsing, `Q8_VNNI4` XOR-0x80 signed identity, and mobile-vs-SVE2 Roofline scaling

**Python Shared-Library Suite (10 end-to-end checks via `drex_lib.dll` / `libdrex_lib.so`):**
```powershell
.\env\Scripts\python.exe -u .\tests\test_python_shared.py
```
Verifies `B=1` vs `B=3` bit-exact batching across `qwen2-dense-fp32` (`-> BF16+PackB`, `BF16_VNNI2`, `Q8_0`, `Q8_VNNI4`, `Q4_0`, `F32+PackB`), `qwen3-moe`, `qwen3.5-hybrid`, `qwen2-vl`, and `B=2` batched `qwen-image-2.1` T2I via the compiled shared library.

### 9.2 Freshly Measured Benchmarks (`i7-1165G7`, 4P/0E Cores, `avx512_vnni`, `MR=6, NR=4, unroll=2, pack_vnni=1`)

Measured via `.\bench.bat all` (`scripts/bench_models.py` through `drex_lib.dll`):

| Model | Path / Format | Batch `B` | Prefill | Decode / Throughput | Wall |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `qwen2-dense-fp32` (synth) | `f32` | 1 | 60,491.5 tok/s | 33,458.80 tok/s | 1.3 ms |
| `qwen2-dense-fp32` (synth) | `f32` | 4 | 72,108.6 tok/s | 43,511.76 tok/s | 4.0 ms |
| `qwen2-dense-fp32` (synth) | `bf16` | 1 | 88,300.2 tok/s | 41,251.29 tok/s | 1.0 ms |
| `qwen2-dense-fp32` (synth) | `bf16` | 4 | 122,970.5 tok/s | 62,075.65 tok/s | 2.6 ms |
| `qwen2-dense-fp32` (synth) | `bf16+packb` | 4 | 176,187.2 tok/s | 74,597.87 tok/s | 2.1 ms |
| `qwen2-dense-fp32` (synth) | `bf16_vnni2` | 1 | 167,714.9 tok/s | **51,020.41 tok/s** | 0.7 ms |
| `qwen2-dense-fp32` (synth) | `bf16_vnni2` | 4 | 165,652.9 tok/s | 89,938.17 tok/s | 1.9 ms |
| `qwen2-dense-fp32` (synth) | `q8_0` | 1 | 131,741.5 tok/s | 47,971.22 tok/s | 0.8 ms |
| `qwen2-dense-fp32` (synth) | `q8_vnni4` | 1 | **233,406.3 tok/s** | 46,367.85 tok/s | 0.7 ms |
| `qwen2-dense-fp32` (synth) | `q8_vnni4` | 4 | 37,493.8 tok/s | **101,716.47 tok/s** | 4.4 ms |
| `qwen2-dense-fp32` (synth) | `q4_0` | 4 | 113,104.2 tok/s | 49,789.95 tok/s | 3.1 ms |
| `qwen3-moe` (synth) | `bf16` | 4 | 59,024.3 tok/s | 46,396.98 tok/s | 4.3 ms |
| `qwen3-moe` (synth) | `q8_0` | 4 | 64,555.2 tok/s | **49,296.50 tok/s** | 4.0 ms |
| `qwen3.5-hybrid` (synth) | `bf16` | 4 | **71,000.7 tok/s** | 42,769.31 tok/s | 4.1 ms |
| `qwen3.5-hybrid` (synth) | `bf16+packb` | 4 | 33,313.4 tok/s | **50,769.47 tok/s** | 5.9 ms |
| `qwen2-vl` (synth) | `bf16` | 4 | 304,182.5 tok/s | **143,734.09 tok/s** | 1.1 ms |
| `qwen2-vl` (synth) | `q8_0` | 1 | **338,983.1 tok/s** | 115,495.67 tok/s | 0.3 ms |
| `qwen-image-2.1` (synth, 32x32 4-step) | `bf16` | 2 | — | 503.92 img/s | 3.97 ms |
| `qwen-image-2.1` (synth, 32x32 4-step) | `bf16_vnni2+packb` | 1 | — | **558.78 img/s** | 1.79 ms |
| **`Qwen2.5-0.5B-Instruct` (real)** | `bf16` | 1 | 256.3 tok/s | 27.06 tok/s | 1,012.0 ms |
| **`Qwen2.5-0.5B-Instruct` (real)** | `bf16` | 4 | 312.6 tok/s | 84.50 tok/s | 1,545.7 ms |
| **`Qwen2.5-0.5B-Instruct` (real)** | `bf16_vnni2` | 1 | 179.4 tok/s | 26.55 tok/s | 1,082.3 ms |
| **`Qwen2.5-0.5B-Instruct` (real)** | `bf16_vnni2` | 4 | 336.0 tok/s | **114.67 tok/s** | 1,218.2 ms |
| **`Qwen2.5-0.5B-Instruct` (real)** | `q8_0` | 1 | 246.5 tok/s | 47.90 tok/s | 630.9 ms |
| **`Qwen2.5-0.5B-Instruct` (real)** | `q8_0` | 4 | 236.4 tok/s | 88.82 tok/s | 1,622.5 ms |
| **`Qwen2.5-0.5B-Instruct` (real)** | `q8_vnni4` | 1 | **698.9 tok/s** | **55.09 tok/s** | 481.5 ms |
| **`Qwen2.5-0.5B-Instruct` (real)** | `q8_vnni4` | 4 | **767.0 tok/s** | **176.38 tok/s** | 711.3 ms |
| **`Qwen2.5-0.5B-Instruct` (real)** | `q4_0` | 1 | 124.3 tok/s | 39.45 tok/s | 865.8 ms |
| **`Qwen2.5-0.5B-Instruct` (real)** | `q4_0` | 4 | 144.0 tok/s | 95.42 tok/s | 1,895.0 ms |

On real `Qwen2.5-0.5B-Instruct`, **`q8_vnni4` + VNNI-4 packing** reaches **698.9 tok/s (`B=1`) prefill**, **55.09 tok/s single-stream decode**, and **176.38 tok/s (`B=4`) batched decode** on a 4-core laptop CPU (`i7-1165G7`, `37.2 GB/s` cold DRAM bandwidth), while **`bf16_vnni2`** boosts `B=4` BF16 batched decode from **84.50 tok/s** to **114.67 tok/s** (`+35.7%`).

### 9.3 Measured v4.1 GPU-Resident & Heterogeneous Benchmarks (`i7-13700HX` + `NVIDIA GeForce RTX 5050 Laptop GPU`, `sm_120`, 8,150 MB VRAM)

Probed via `.\build\drex_probe.exe` on `i7-13700HX` (`avx2_vnni`, 8P/8E cores, `608.84 GF/s` BF16 / `1780.08 GF/s` VNNI4 / `45.58 GB/s` DDR5) + `RTX 5050 Laptop GPU` (`BF16 = 2247.26 GF/s`, `Q8 = 750.10 GOPS`, `Q4 = 815.09 GOPS`, `BW = 258.83 GB/s`, `launch = 17.50 us`, Aggregate CPU+GPU `2622.82 GF/s | 241.35 GB/s`):

**1. Native CLI Benchmark (`drex_cli.exe --mode bench` on `qwen2.5-0.5b-instruct-q4_k_m.gguf`, 45 prompt -> 32 gen tokens):**

| Metric | Per-Op Hetero Baseline | v4.1 GPU-Resident (CUDA Graph + Tensor Core + `dp4a`) | Speedup |
| :--- | ---: | ---: | ---: |
| **Placement** | Per-Op Split (`36.63%` GPU rows, 169 host syncs/tok) | **`GPU-Resident Full (24/24 layers + LM Head, CUDA Graph)` (`100.00%` GPU)** | Zero host syncs |
| **TTFT** | 385.30 ms | **`20.70 ms`** | **18.6× faster** |
| **Prefill Speed** | 116.79 tok/s | **`2,173.66 tok/s`** | **18.6× faster** |
| **Decode Speed** | 45.53 tok/s | **`255.93 tok/s`** | **5.62× faster** |
| **ITL Avg / p50 / min** | 21.96 ms / 20.28 ms / 14.56 ms | **`3.91 ms` / `3.60 ms` / `3.33 ms`** (`p95 = 5.51 ms`) | **5.6×–6.6× faster** |

**2. Greedy Parity Check (`--temp 0`, `--tokens "151644,..."`, 10 generated tokens):**
- **GPU-resident (`drex_cli.exe`)**: `9707 0 2585 646 358 7789 498 3351 30 151645` (`315.58 tok/s` decode, `3.17 ms/tok`).
- **CPU-only (`--no-hetero`, `AVX2-VNNI4 Q4_K/Q6_K`)**: `9707 0 2585 646 358 7789 498 3351 30 151645` (`284.79 tok/s` prefill, `58.83 tok/s` decode) — **bit-for-bit token match**.

**3. Shared-Library Suite (`.\bench.bat models\qwen2.5-0.5b-instruct-q4_k_m.gguf` via `lib\drex_lib.dll`):**

| Model (`Qwen2.5-0.5B-Instruct Q4_K_M`) | Path / Format | Batch `B` | Prefill | Decode | Wall | GPU Offload |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `qwen2.5-0.5b-instruct-q4_k_m.gguf` | `auto` | 1 | 2,002.5 tok/s | **288.39 tok/s** | 99.3 ms | 100.0% (4056/4056 ops) |
| `qwen2.5-0.5b-instruct-q4_k_m.gguf` | `auto` | 4 | **3,249.0 tok/s** | **686.40 tok/s** | 179.4 ms | 100.0% (4056/4056 ops) |
| `qwen2.5-0.5b-instruct-q4_k_m.gguf` | `bf16` | 1 | 1,903.3 tok/s | 280.27 tok/s | 102.5 ms | 100.0% (4056/4056 ops) |
| `qwen2.5-0.5b-instruct-q4_k_m.gguf` | `bf16` | 4 | 3,218.0 tok/s | 720.26 tok/s | 173.4 ms | 100.0% (4056/4056 ops) |
| `qwen2.5-0.5b-instruct-q4_k_m.gguf` | `q8_0` | 1 | 2,010.0 tok/s | **322.83 tok/s** | 90.3 ms | 100.0% (4056/4056 ops) |
| `qwen2.5-0.5b-instruct-q4_k_m.gguf` | `q8_0` | 4 | **3,251.5 tok/s** | 710.75 tok/s | 174.5 ms | 100.0% (4056/4056 ops) |
| `qwen2.5-0.5b-instruct-q4_k_m.gguf` | `q8_vnni4` | 1 | 1,934.0 tok/s | 306.09 tok/s | 95.0 ms | 100.0% (4056/4056 ops) |
| `qwen2.5-0.5b-instruct-q4_k_m.gguf` | `q8_vnni4` | 4 | 3,226.9 tok/s | 707.09 tok/s | 175.8 ms | 100.0% (4056/4056 ops) |
| `qwen2.5-0.5b-instruct-q4_k_m.gguf` | `q4_0` | 1 | 1,981.7 tok/s | **320.39 tok/s** | 91.3 ms | 100.0% (4056/4056 ops) |
| `qwen2.5-0.5b-instruct-q4_k_m.gguf` | `q4_0` | 4 | 3,248.9 tok/s | **725.16 tok/s** | 171.9 ms | 100.0% (4056/4056 ops) |

And `ctest` (`test_drex_v4_hetero.exe`) verifies CPU AVX2-VNNI parity on `Q5_0`/`Q4_K`/`Q6_K` (`max_rel = 0.0067–0.0106`) and live RTX 5050 CUDA `dp4a` (`M=1`) + Tensor Core `mma.sync` (`M=45`) parity across `Q8_0`, `Q4_0`, `Q5_0`, `Q4_K`, and `Q6_K` (`max_rel = 0.00181–0.00699`).

---

## 10. How to Extend Kernels, Components, and Models

1. **New SIMD / AMX / Packed Microkernels**: Add primitives in [`include/drex/core/simd_ops.hpp`](include/drex/core/simd_ops.hpp), templates in [`include/drex/core/microkernels.hpp`](include/drex/core/microkernels.hpp) or [`include/drex/core/pack_b.hpp`](include/drex/core/pack_b.hpp), register tuning sweeps in [`tools/drex_probe.cpp`](tools/drex_probe.cpp), and verify against FP64 in [`tests/test_drex_v3.cpp`](tests/test_drex_v3.cpp).
2. **New Components**: Accept `QuantLinearWeight`, external `Scratch`, `RuntimePlanner`, and `ThreadPool`; use `mdspan2d` views and provide `forward_batch` where sequence state exists.
3. **New Models**: Extend [`include/drex/components/model_config.hpp`](include/drex/components/model_config.hpp), implement `IModel` (`prefill_batch`, `decode_batch`, `forward_logits`, `apply_quant_and_pack`), register in `ModelRegistry`, and add C++ + Python shared-library tests.
