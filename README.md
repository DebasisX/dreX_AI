# DREX (`dreX_AI`) v4.1 — Profile-Guided Heterogeneous CPU + GPU + NPU Inference Engine

> **Zero dependencies. Empirically tuned to your exact silicon. Built for Mobiles, Laptops, Servers, and Edge.**

Most inference engines ship static runtime heuristics and hardcode a single compute path. **DREX (`dreX_AI`)** is a from-scratch C++23 inference engine for **LLMs, Vision-Language Models, and Flow-Matching Image Diffusion** that **benchmarks your live hardware first**, bakes the winning microkernel tiles, unroll factors, and roofline parameters directly into the compiled binary (`drex_compiled_config.hpp`), and dynamically orchestrates **CPUs, GPUs, and NPUs together** via an analytical $O(1)$ Roofline solver and zero-host-sync resident execution.

---

## Why DREX?

- **Profile-Guided, Static After Compilation:** [`drex_probe`](tools/drex_probe.cpp) ([`hw_autotuner.hpp`](include/drex/core/hw_autotuner.hpp) + [`hw_autotuner_v6.hpp`](include/drex/core/hw_autotuner_v6.hpp) + [`hw_autotuner_v7.hpp`](include/drex/core/hw_autotuner_v7.hpp)) benchmarks your CPU, GPUs, and NPUs — real GFLOP/s, cold-DRAM/VRAM bandwidth, launch latency, multi-device bus contention — and writes **profile schema v7**: a kernel policy per weight format (GEMV rows / unroll / prefetch, GEMM tiles, VNNI-4 K-tile and repack crossover), attention tiles and split-KV thresholds, thread-pool granularity, and per-accelerator kernel variants. The same numbers are baked into `drex_compiled_config.hpp` at build time, so the hot paths carry no static tile constants.
- **Finds the Best Strategy for Each Model by Itself:** after loading a model, DREX measures where prefill and decode should run and which kernels to use, on the real model and within a 10 s startup budget. A plan replaces the current one only after repeated paired measurements prove it faster with identical tokens. The result is stored and reused, and nothing is searched during generation. `--tune deep` searches longer. See [Execution Strategies](docs/BOOK_04_HARDWARE_PROFILING.md#1b-execution-strategies-includedrexcorestrategyhpp-srcstrategy_managercpp).
- **Self-Correcting at Runtime:** A hardware/driver fingerprint warns when `drex_hw_profile.json` no longer matches the machine, and a lock-free [`OnlineCalibrator`](include/drex/hal/online_calibrator.hpp) compares predicted vs measured time per device so CPU/GPU/NPU splits re-balance within 3–5 steps under thermal throttling or background load.
- **100% Compute Utilization (`GPU -> NPU -> CPU`):** Capacity-tiered placement keeps entire models inside VRAM/VTCM (`GpuResidentFull` / `NpuResidentFull`) with zero host round-trips, or cascades overflow layers `GPU -> NPU -> CPU` (`TieredGpuNpuCpu`) and shards large prefills across all accelerators concurrently.
- **Zero-Host-Sync Resident Engines Across Every GPU & NPU:** Native [`IResidentTransformer`](include/drex/hal/resident_engine.hpp) implementations keep hidden states, KV caches, RMSNorm, RoPE, SwiGLU/GeGLU, Split-KV FlashDecoding, and argmax completely on-device across **CUDA** (with fused decode kernels & bucketed **CUDA Graphs**), **Multi-GPU Tensor Parallelism** (`cuMemcpyPeerAsync` NVLink/P2P), **ROCm/HIP**, **OpenCL**, **Vulkan** (33 AOT SPIR-V shaders), **Apple Metal** (`MTLResourceStorageModeShared`), and **Qualcomm Hexagon HTP NPU**.
- **Server-Grade Serving & Long-Context Squeeze:** True **PagedAttention** with 16-token Copy-on-Write prefix-sharing blocks, **Continuous Batching** scheduler, **4-bit / 8-bit KV-Cache quantization** (`BF16`, `INT8`, `FP8_E4M3`, `Q4_0`), **Split-KV FlashDecoding**, lossless **Speculative Decoding**, and an **OpenAI-compatible SSE HTTP server** (`drex_serve`) with live Prometheus `/metrics`.
- **Android Peak Mode App + Zero-Dep C ABI & Python SDK:** Ships a Jetpack Compose + Kotlin Android app with HuggingFace GGUF search/download, Thermal Headroom control, on-device profiler, and Hexagon HTP NPU execution — alongside a flat C ABI (`drex_lib.dll` / `libdrex_lib.so`) and standard-library Python bindings ([`python/drex.py`](python/drex.py)).

---

## Supported Models

Every registered model architecture runs across DREX's CPU SIMD/AMX/NEON/SVE kernels, HAL GPU/NPU backends, and batching APIs:

| Family | Variants Supported | Highlights |
| :--- | :--- | :--- |
| **Qwen 2 / 2.5 / 3** | Dense & **Qwen3-MoE** | QK-Norm, Grouped-GEMM Top-K experts + shared expert |
| **Qwen 3.5 / 3.6 / 3.8** | **Hybrid Gated DeltaNet** & MoE | 3:1 O(1)-memory Gated DeltaNet linear attention + Gated Full Attention |
| **Qwen2-VL / Qwen2.5-VL** | Multimodal Vision-Language | ViT + 2D RoPE + 2×2 Spatial Patch Merger + 3D M-RoPE |
| **Llama 3 / 3.1 / 3.2 / 3.3 / 4** | Dense & scaled-RoPE LLMs | Llama-3 low-freq/smooth RoPE frequency scaling, GQA |
| **Mistral & Mixtral** | Dense & Sparse MoE | Sliding-window attention, Top-K sparse experts |
| **Gemma 1 / 2 / 3** | Dense & Multimodal Text Backbones | GeGLU activation + zero-centered RMSNorm (Gemma 1–3); alternating sliding-window & attention/logit soft-capping (Gemma 2–3) |
| **Phi-3 & Phi-4** | Compact & Reasoning LLMs | LongRoPE / GQA support via unified registry |
| **DeepSeek-V2 / V3 / R1** | **MLA (Multi-Head Latent Attention)** & DeepSeek MoE | Compressed latent KV cache (`MlaCache`), sigmoid routing + bias, decoupled `k_pe` RoPE |
| **Qwen-Image-2.1** | Diffusion DiT + AutoencoderKL VAE | Flow-Matching Euler scheduler, **T2I, I2I, & Multi-Image OmniEdit**, prefix KV-cache, batched denoising, hooked VAE Conv2D |

---

## Supported Formats, Quantization & KV Precisions

| Category | Supported Formats |
| :--- | :--- |
| **GGUF (Zero-Copy `mmap`)** | `Q2_K`, `Q3_K`, `Q4_0`, `Q4_1`, `Q4_K`, `Q5_0`, `Q5_1`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ2_XXS`, `IQ3_XXS`, `IQ4_NL`, `IQ4_XS`, `F16`, `BF16`, `F32` |
| **Safetensors (Zero-Copy `mmap`)** | `BF16`, `F16`, `F32`, `FP8_E4M3`, `INT8_SCALED`, `ST_AWQ_INT4` (**AWQ**), `ST_GPTQ_INT4` (**GPTQ**), `ST_MXFP4` (**MXFP4**) |
| **Online CPU Weight Packing** | `BF16_PACKED`, `F32_PACKED`, **`BF16_VNNI2`**, **`Q8_VNNI4`**, **`Q4_VNNI4`** (auto-enabled by hardware probe) |
| **KV-Cache Dtypes (`--kv-dtype`)** | `BF16`, **`INT8`** (~1.94× smaller at `D=128`), **`FP8_E4M3`** (~1.94× smaller at `D=128`), **`Q4_0`** (~3.76× smaller at `D=128`; `0.5 B/elem + 4 B` scale/head-token) |
| **Native Tokenizers** | [`BpeTokenizer`](include/drex/loader/bpe_tokenizer.hpp): **Byte-Level BPE** (Qwen 2–3.8, Llama 3–4, DeepSeek, Phi-4) & **SentencePiece (`▁` + `<0xXX>`)** (Gemma 1–3, Mistral, Phi-3), plus [`drex_io_helper.py`](scripts/drex_io_helper.py) HF `AutoTokenizer` fallback |

---

## Repository Layout

```text
drex_AI/
├── CMakeLists.txt                   # Builds drex_static, lib/drex_lib, drex_probe, drex_cli, drex_serve + 10 C++ CTest programs
├── machine_setup.bat / .sh          # One-shot installer, persistent PATH/SDKs, DLL staging, probe & build
├── profile.bat / .sh                # drex_probe (schema v7) -> drex_hw_profile.json & compile headers
├── build_lib.bat / .sh              # Optimized lib/drex_lib (.dll/.so) + drex_cli build
├── bench.bat / .sh                  # Shared-library benchmarks (--dtype, --batch, --hw-*)
├── bench_vs_llamacpp.bat            # End-to-end apples-to-apples dreX_AI vs llama.cpp benchmark & PDF report generator
├── chat_win.bat / chat_linux.sh     # Interactive chat, /bench, /peak, /tune, /hw launcher
├── include/drex/
│   ├── core/                        # SIMD/AMX/NEON/SVE kernels, Pack-B, quant_weights, hw_profile (schema v7), hw_autotuner(_v6/_v7), strategy search, HeadScreen, planner, ThreadPool
│   ├── hal/                         # IComputeBackend, IResidentTransformer, HeterogeneousPlanner, OnlineCalibrator, WeightShardCache, NpuBinaryCache
│   ├── loader/                      # mmap_file, gguf, safetensors, json_lite, image_io, bpe_tokenizer (BPE + SentencePiece)
│   ├── components/                  # GqaAttention, MlaAttention, GatedDeltaNet, MoeFfn, SwigluFfn, VisionEncoder, VAE, KVCache
│   ├── models/                      # IModel, Qwen2Model (universal decoder registry), QwenImagePipeline
│   └── runtime/                     # DrexRuntime, StrategyManager/Store, PerfMonitor, PagedKVCache, ContinuousBatchScheduler, c_api.h
├── src/
│   ├── backends/                    # cuda/, rocm/, opencl/, vulkan/, metal/, npu/ (directml, qnn_htp, openvino, hailo)
│   └── models/                      # qwen2.cpp, qwen_image.cpp (+ runtime.cpp, strategy_manager.cpp, strategy_store.cpp, hw_profile.cpp, parallel.cpp)
├── tools/                           # drex_probe.cpp, drex_cli.cpp, drex_serve.cpp
├── tests/                           # core/ models/ hardware/ devices/ suites (incl. drex_test_v6_profile) + run_all.py (see tests/README.md), legacy test_drex_core/test_drex_hetero/test_python_shared
├── scripts/                         # win_env.bat, persist_win_env.ps1, install_qnn_libs.bat, bench_vs_llamacpp.py, synth_models.py, bench_models.py, hailo_export_linear_hef.py
├── python/                          # Zero-dependency ctypes SDK (drex.py)
├── android/                         # Jetpack Compose + Kotlin app, JNI bridge, & Qualcomm QAIRT/Vulkan integration
├── lib/                             # Canonical shared-library output (drex_lib.dll / libdrex_lib.so)
└── docs/                            # 14-Book technical guide, single-file guide.md, & quick-reference manuals
```

---

## Hardware & Backend Matrix

DREX compiles cleanly and runs natively across **9 hardware backends** with dynamic capability detection and `--hw-cpu` / `--hw-gpu` / `--hw-npu` / `--hw-all` user overrides:

| Platform | CPU Microkernels | GPU Backend(s) | NPU / Edge Accelerator | Execution Strategy |
| :--- | :--- | :--- | :--- | :--- |
| **Android Flagships & Mobiles** | ARMv8.2/v8.6/v9 (`NEON`, `DotProd`, `I8MM`, `BF16`, P/E-weighted `ThreadPool`) | **OpenCL** (`image2d_t`, K-quants, Resident) & **Vulkan** (33 SPIR-V shaders, Resident) | **Qualcomm Hexagon HTP** (`v79` 8 Elite / `v75` 8 Gen 3 / `v73` 8s Gen 4; QAIRT 2.44 W4A16/W8A16 fused graphs + `.qnnbin` cache) | Auto-picks fastest Adreno OpenCL vs Vulkan + Hexagon HTP; thermal headroom throttling via `PowerManager` |
| **Windows Laptops & Desktops** | x86-64 `AVX2` / `AVX-VNNI` / `AVX-512` / `AVX512-VNNI` (`Pack-B`, P/E core aware) | **NVIDIA CUDA** (`mma.sync` Tensor Cores, `dp4a`, CUDA Graphs), **OpenCL**, **Vulkan** | **Windows DirectML MCDM NPU/GPU** (`DML_OPERATOR_GEMM` FP16 + FP32 accumulation) | Discrete RTX GPUs run `GpuResidentFull`; Copilot+ laptops spill GPU → DirectML NPU → CPU |
| **macOS Apple Silicon** | ARM64 `neon_i8mm` (`smmla`/`bfmmla`) | **Apple Metal** (`MTLResourceStorageModeShared` UMA zero-copy `MetalResidentTransformer`) | Unified Apple Silicon GPU/CPU | Single `MTLCommandBuffer` zero-copy resident pass across unified memory |
| **Linux & Multi-GPU Servers** | **Intel AMX** (`BF16`/`INT8`), `AVX-512-BF16/VNNI`, AMD Zen 4/5 `AVX-512`, **ARMv9 Grace SVE2**, `libnuma` | **Multi-GPU CUDA** (`cuMemcpyPeerAsync` P2P/NVLink TP), **AMD ROCm/HIP** (MI250X/MI300X/RDNA), **OpenCL**, **Vulkan** | **Intel OpenVINO** (`CACHE_DIR` NPU & Data Center GPU Max) | Multi-GPU TP + True PagedAttention + Continuous Batching (`drex_serve` SSE + Prometheus `/metrics`) |
| **Raspberry Pi & Edge** | Cortex-A72/A76 (`NEON` / `DotProd`) | VideoCore Vulkan | **Hailo-8 / 8L / 10H AI HAT+** (PCIe `.hef` flow via `scripts/hailo_export_linear_hef.py`) | Offline-compiled Hailo `.hef` prefill offload + NEON decode |

---

## Quick Start

### Desktop / Server (5-Step Workflow)

Probe once per machine (`profile.bat` / `profile.sh` wrap this and pass flags through, e.g. `./profile.sh --quick`). `--quick` takes ~10–15 s, `--exhaustive` ~90–120 s, and the default sits in between; `--verify-only` re-checks an existing profile without rewriting it:
```bash
./build/drex_probe --output drex_hw_profile.json --emit-header build/generated/drex_compiled_config.hpp
```
Re-probe after a CPU, GPU-driver or OS-kernel change: the runtime prints a one-time `profile is stale` warning (it does not re-probe by itself).

**Windows (PowerShell / CMD):**
```powershell
# 1. One-shot setup: installs compilers/SDKs/Git/Python deps, persists PATH & env vars, probes HW, builds & tests
.\machine_setup.bat --auto

# 2. Run benchmarks, llama.cpp PDF comparison, interactive chat, or Android APK build
.\bench.bat models\your-model.gguf --dtype auto --hw-all
.\bench_vs_llamacpp.bat
.\chat_win.bat
.\build-android.bat apk
```

**Linux / macOS / Raspberry Pi:**
```bash
chmod +x machine_setup.sh
./machine_setup.sh --auto   # Installs packages/SDKs, probes HW, builds all targets & runs CTest (--with-hailo / --android)
./bench.sh models/your-model.gguf --dtype auto --hw-all
./chat_linux.sh
./build-android.sh apk
```

### OpenAI-Compatible Server (`drex_serve`)
```powershell
.\build\drex_serve.exe --model .\models\your-model.gguf --port 8080 --kv-dtype fp8_e4m3
```
Exposes `POST /v1/chat/completions` (SSE token streaming + sampling params), `GET /v1/models`, and `GET /metrics` (Prometheus telemetry).

### Zero-Dependency Python SDK ([`python/drex.py`](python/drex.py))
```python
from python.drex import DrexRuntime, SamplingParams, HW_ALL, compiled_config

print(compiled_config())  # Inspect baked ISA, MR/NR, unroll, pack_b, roofline config

sp = SamplingParams(temperature=0.7, top_k=40, top_p=0.9, min_p=0.05, repeat_penalty=1.1)
with DrexRuntime(max_seq_len=2048, max_batch_size=4, dtype="auto", hw_mask=HW_ALL) as rt:
    rt.load_model("./models/your-model.gguf")
    tokens = rt.generate([1, 2, 3], max_new_tokens=64, sampling=sp)
    batch_out = rt.generate_batch([[1, 2, 3], [4, 5, 6]], max_new_tokens=64)
    print(rt.placement_summary(), rt.stats())
```

### Android APK (`dreX_AI.apk`)
- `build-android.sh` / `build-android.bat` write the APK, with **Qualcomm QAIRT 2.44.0** Hexagon HTP (`v73`/`v75`/`v79`) libraries, to `dreX_AI.apk` in the repository root (the APK itself is not committed).
- To build from source with QNN HTP enabled (uses bundled Gradle `8.10.2` wrapper):
  ```powershell
  scripts\install_qnn_libs.bat C:\path\to\qairt\2.44.0.260225
  set QNN_SDK_ROOT=C:\path\to\qairt\2.44.0.260225
  .\build-android.bat apk
  ```

---

## Verification & Benchmarks

### Test Suite (`tests/`)
A layered suite checks DREX against **independent references** (HuggingFace `transformers`, `gguf-py` dequantisers, llama.cpp reference vocabularies, FP64 loops), from single kernels up to whole models, on every device profile (Android, laptops, x86/ARM servers, Raspberry Pi):
```bash
python3 tests/run_all.py                                   # fixtures + every device profile this host can run
python3 tests/run_all.py --profiles laptop-avx2 --no-fixtures
```
- **`drex_test_kernels`:** all 22 GGUF formats, fused ops, on-load packing, RoPE (vs `transformers` 4.x **and** 5.x, including `rope_parameters` configs), norms, attention, sampling, and every probe-selectable kernel variant (F16 GEMV/GEMM, VNNI-4 K-tiles, FlashGQA tiles). Includes **batch-invariance** checks for M ∈ {1,2,3,4,5,8,17}: every format must give bit-identical rows, except F16 (bounded last-bit drift, see below).
- **`drex_test_strategy`, `drex_test_tuner`, `drex_test_manager`:** strategy records and promotion rules, the kernel search and the screened LM head (its token must always equal the F16 argmax), and the full tuning cycle on a simulated model.
- **`drex_test_tokenizer`:** llama.cpp reference vocabularies, pre-tokenizer fuzzing, chat templates, streaming UTF-8.
- **`drex_test_models`:** 14 model families vs HuggingFace logits/greedy tokens for BF16, Pack-B and every quant; batched decode must match single-sequence decode token-for-token.
- **`drex_test_hardware`:** GPU/NPU backend start-up and parity (Vulkan/OpenCL run on software drivers in CI).
- **`drex_test_v6_profile`:** profile round-trip, v5 backward-compatible loading, stale-fingerprint detection, the online calibrator, and simulated placement on six machine types (UMA laptop, RTX desktop, dual-socket Xeon, Apple/Snapdragon UMA, Raspberry Pi 5 + Hailo, a thermally throttled laptop).
- Results go to `tests/results/REPORT.md`; the full write-up of what passes and what is untested is in [`tests/TEST_REPORT.md`](tests/TEST_REPORT.md).

**Reproducibility:** on a given build and CPU, decode is bit-identical at any batch size for every weight format (BF16 and packed VNNI-4 included) except F16, whose decode GEMV and batched GEMM sum in different orders for speed; the tests bound that drift to ≤ 1e-5 of the row maximum and ≤ 1 BF16 ulp. Results are not bit-identical across ISAs (AVX2 vs AVX-512 vs AMX vs NEON).

### Automated Verification (`ctest`)
`ctest` runs the programs above plus the legacy suites (the kernel fixture comes from `python3 tests/core/gen_kernel_vectors.py`, which needs `gguf`, `numpy`, `torch` and `transformers` 4.x or 5.x):
```powershell
ctest --test-dir build --output-on-failure -V
```
- **`test_drex_core` (25/25 tests):** GEMM/GEMV microkernels, Fused SwiGLU & Residual+RMSNorm, Flash-GQA vs FP64, P/E `ThreadPool`, Qwen2.5, Qwen3-MoE, Qwen3.5 Hybrid DeltaNet, Qwen2-VL, Qwen-Image-2.1, speculative decoding, `Pack-B`, `BF16_VNNI2`, `Q8_VNNI4`, `Q4_VNNI4`, NUMA `NumaBuffer`, ARMv9 SVE/SVE2, GGUF/Safetensors quants (`Q2_K`, `Q3_K`, `Q4_1`, `Q5_1`, `IQ*`, `AWQ`, `GPTQ`, `MXFP4`), and native SentencePiece (`▁` + `<0xXX>`) tokenization.
- **`test_drex_hetero`:** $O(1)$ water-filling & capacity-tiered planner, `--hw-*` subsets, CPU VNNI K-quant parity, live GPU (`OpenCL` / `Vulkan` / `DirectML` / `CUDA`) parity across all quants + FlashAttention-2, GPU-resident decode/batch/speculative checks, quantized KV-cache, True PagedAttention, Grouped MoE, Llama/Gemma/DeepSeek MLA components, VAE Conv2D hook, and NPU QNN/DirectML/OpenVINO/Hailo tests.
- **`test_python_shared` (11 checks):** End-to-end C ABI + `ctypes` validation across `DrexRuntime`, `DrexImagePipeline`, `SamplingParams`, and batching (`B=1` vs `B=3`).

### Apples-to-Apples Benchmark vs. `llama.cpp` (`--hw all` ahead in 15 of 15 workloads on each of 3 models)
Measured on an **11th Gen Intel Core i7-1165G7** (4C/8T, `avx512_vnni`, 16 GB RAM, Iris Xe iGPU) against official `llama.cpp` `b13333` (CPU and Vulkan builds). 2026-12-19, `-t 4`, greedy, 3 timed runs per test; before every test of both engines a 5 s cooldown and 2 untimed warm-up runs. Values are mean ± standard deviation.

**Qwen2.5-0.5B-Instruct Q4_0:**

| Metric (tok/s) | `dreX_AI` (`all`) | `dreX_AI` (`cpu`) | `dreX_AI` (`gpu`) | `llama.cpp` CPU (`-ngl 0`) | `llama.cpp` Vulkan (`-ngl 99`) | `all` vs. `llama.cpp` |
|---|---:|---:|---:|---:|---:|---|
| `pp128` | **1,600.88 ± 25.51** | 1,399.65 ± 14.50 | 1,593.71 ± 18.87 | 674.58 ± 17.54 | 1,075.29 ± 62.48 | 2.37× vs CPU / 1.49× vs Vulkan |
| `pp256` | **1,675.52 ± 7.73** | 1,314.14 ± 9.74 | 1,674.43 ± 23.54 | 1,113.73 ± 3.51 | 1,499.38 ± 15.31 | 1.50× vs CPU / 1.12× vs Vulkan |
| `pp512` | 1,704.61 ± 8.26 | 1,311.72 ± 4.63 | **1,710.41 ± 3.15** | 1,160.98 ± 8.25 | 1,518.63 ± 74.99 | 1.47× vs CPU / 1.12× vs Vulkan |
| `pp1024` | 1,561.99 ± 6.87 | 1,145.58 ± 10.38 | **1,565.08 ± 1.71** | 992.64 ± 6.84 | 1,435.08 ± 1.93 | 1.57× vs CPU / 1.09× vs Vulkan |
| `pp2048` | 1,343.24 ± 1.89 | 609.46 ± 14.49 | **1,344.38 ± 1.39** | 818.87 ± 40.82 | 1,148.55 ± 7.54 | 1.64× vs CPU / 1.17× vs Vulkan |
| `pp4096` | **1,045.57 ± 0.37** | 452.05 ± 10.73 | 1,044.14 ± 0.39 | 534.38 ± 5.07 | 742.82 ± 4.27 | 1.96× vs CPU / 1.41× vs Vulkan |
| `pp8192` | **665.70 ± 4.06** | 293.54 ± 5.73 | 664.24 ± 4.76 | 337.09 ± 0.82 | 513.02 ± 3.08 | 1.97× vs CPU / 1.30× vs Vulkan |
| `tg128` | **99.58 ± 5.11** | 93.43 ± 11.17 | 56.26 ± 0.65 | 71.88 ± 10.51 | 51.97 ± 0.23 | 1.39× vs CPU / 1.92× vs Vulkan |
| `pg128,128` | **172.08 ± 7.47** | 164.14 ± 4.18 | 105.81 ± 0.42 | 113.23 ± 14.96 | 98.98 ± 0.61 | 1.52× vs CPU / 1.74× vs Vulkan |
| `pg256,128` | **235.05 ± 8.44** | 226.33 ± 13.48 | 151.01 ± 0.54 | 151.50 ± 7.17 | 142.67 ± 0.86 | 1.55× vs CPU / 1.65× vs Vulkan |
| `pg512,128` | **354.08 ± 17.58** | 305.61 ± 5.19 | 230.17 ± 0.62 | 222.70 ± 1.34 | 221.38 ± 0.72 | 1.59× vs CPU / 1.60× vs Vulkan |
| `pg1024,128` | **495.01 ± 7.67** | 383.52 ± 17.77 | 340.09 ± 0.61 | 297.68 ± 13.60 | 343.68 ± 1.17 | 1.66× vs CPU / 1.44× vs Vulkan |
| `pg2048,128` | **604.68 ± 5.22** | 429.15 ± 2.22 | 463.30 ± 1.64 | 384.88 ± 8.91 | 476.65 ± 12.61 | 1.57× vs CPU / 1.27× vs Vulkan |
| `pg4096,128` | **637.01 ± 6.92** | 374.83 ± 3.55 | 530.34 ± 0.11 | 382.06 ± 2.65 | 502.14 ± 1.78 | 1.67× vs CPU / 1.27× vs Vulkan |
| `pg8192,128` | **531.47 ± 0.74** | 267.61 ± 0.89 | 479.48 ± 5.45 | 278.75 ± 1.82 | 424.14 ± 5.34 | 1.91× vs CPU / 1.25× vs Vulkan |

**Llama-3.2-1B F16 and Gemma-3-1B Q8_0**, `--hw all` vs. the better of `llama.cpp` CPU and Vulkan:

| Metric (tok/s) | Llama-3.2-1B **F16** `dreX_AI` | `llama.cpp` best | | Gemma-3-1B **Q8_0** `dreX_AI` | `llama.cpp` best | |
|---|---:|---:|---|---:|---:|---|
| `pp128` | 413.25 | 210.48 | **1.96×** | 511.14 | 494.64 | **1.03×** |
| `pp256` | 417.47 | 206.03 | **2.03×** | 795.67 | 561.59 | **1.42×** |
| `pp512` | 426.25 | 183.34 | **2.32×** | 877.19 | 576.19 | **1.52×** |
| `pp1024` | 412.39 | 203.15 | **2.03×** | 850.18 | 557.95 | **1.52×** |
| `pp2048` | 357.79 | 235.15 | **1.52×** | 824.30 | 541.75 | **1.52×** |
| `pp4096` | 316.03 | 201.56 | **1.57×** | 718.65 | 463.79 | **1.55×** |
| `pp8192` | 256.49 | 151.65 | **1.69×** | 643.20 | 391.54 | **1.64×** |
| `tg128` | 16.43 | 14.58 | **1.13×** | 30.49 | 26.51 | **1.15×** |
| `pg128,128` | 30.71 | 26.64 | **1.15×** | 53.90 | 49.48 | **1.09×** |
| `pg256,128` | 45.50 | 38.26 | **1.19×** | 74.39 | 70.14 | **1.06×** |
| `pg512,128` | 69.36 | 57.75 | **1.20×** | 112.96 | 101.05 | **1.12×** |
| `pg1024,128` | 105.39 | 86.67 | **1.22×** | 177.83 | 153.66 | **1.16×** |
| `pg2048,128` | 154.10 | 116.65 | **1.32×** | 267.06 | 218.15 | **1.22×** |
| `pg4096,128` | 191.79 | 134.07 | **1.43×** | 398.66 | 280.69 | **1.42×** |
| `pg8192,128` | 194.38 | 123.53 | **1.57×** | 474.32 | 313.64 | **1.51×** |

- **Configuration.** Each strategy was found by the engine's own measurements (`--deep`) before the benchmark started: GPU prefill + CPU decode for all three models, with different kernels. A normal start finds one within its 10 s budget and validates it over the next starts.
- **Close results.** In 87 of the 90 comparisons (15 workloads, 2 `llama.cpp` backends, 3 models) the slowest `dreX_AI` run also beat the fastest `llama.cpp` run. The other three are Gemma `pp128` vs Vulkan, `pg128,128` vs CPU and `pg256,128` vs CPU, where single runs overlap.
- **CPU only.** Without the GPU, `dreX_AI` is slower than `llama.cpp` CPU on 13 of 15 Llama F16 workloads (all but `tg128` and `pg128,128`) and on 5 of 15 Qwen workloads (`pp2048`–`pp8192`, `pg4096,128`, `pg8192,128`).
- **F16 decode.** The Llama strategy uses the [screened LM head](docs/BOOK_04_HARDWARE_PROFILING.md#screened-lm-head): an 8-bit copy of the LM head rules out tokens that cannot win, and the rest are evaluated in F16. The chosen token is the F16 argmax. This applies to greedy decoding only.

Reproduce with `.\bench_vs_llamacpp.bat --prompts "128,256,512,1024,2048,4096,8192" --gen 128 --deep` (add `--model <file.gguf>` for another model). Full reports: [`Qwen`](benchmark_report.pdf), [`Llama`](benchmark_report_llama32_1b_f16.pdf), [`Gemma`](benchmark_report_gemma3_1b_q8.pdf).

See [`benchmark_report.pdf`](benchmark_report.pdf) for the full 4-page report with charts, and [**Book 14 (`BOOK_14_ROOFLINE_OPTIMIZATION_VS_LLAMACPP.md`)**](docs/BOOK_14_ROOFLINE_OPTIMIZATION_VS_LLAMACPP.md) for the complete roofline engineering breakdown (`MR=12` AVX-512 VNNI-4 + Vulkan `Q8_1` DP4A GEMM + Tiled FlashAttention-2 + Phase-Aware Hybrid routing). Additional multi-platform benchmark tables (Android Snapdragon 8 Elite / HTP, Apple Silicon Metal, CUDA Graphs) will follow.

---

## Documentation & Architecture Guides

Dive into the full 14-book technical reference in [`docs/`](docs/00_INDEX.md):
- [**Complete Book Index**](docs/00_INDEX.md) — Reading guide across all 14 deep-dive books
- [**All-in-One Complete Book (`guide.md`)**](docs/guide.md) — Everything in one single reference document
- [**Setup, Build & Run Guide (`BOOK_10`)**](docs/BOOK_10_SETUP_BUILD_AND_RUN.md) — Step-by-step instructions for Windows, Linux, macOS, Android, Servers, and Raspberry Pi
- [**DREX v4.1 Heterogeneous Architecture (`BOOK_11`)**](docs/BOOK_11_HETEROGENEOUS_V4.md) — Roofline solver, Resident Engines, PagedAttention, and Continuous Batching
- [**Models, Dtypes & Hardware Matrix (`BOOK_13`)**](docs/BOOK_13_MODELS_DTYPES_AND_HARDWARE_MATRIX.md) — Exact kernel & offload paths per device and precision
- [**Roofline Optimization & `llama.cpp` Benchmark (`BOOK_14`)**](docs/BOOK_14_ROOFLINE_OPTIMIZATION_VS_LLAMACPP.md) — End-to-end hardware roofline engineering case study & reproducible PDF benchmark suite
- [**C ABI Header (`c_api.h`)**](include/drex/runtime/c_api.h) & [**Repository Architecture (`02_ARCHITECTURE.md`)**](docs/02_ARCHITECTURE.md)

---

## License & Commercial Licensing

**Copyright (c) 2026 Debasis Sikdar. All Rights Reserved.**

- **License ([`LICENSE`](LICENSE)):** Source-available for **personal, non-commercial evaluation and benchmarking only**. **Commercial, production, enterprise, OEM/embedded, redistribution, or hosted/SaaS use requires a paid Commercial License** from Debasis Sikdar (contact: debasis.sikder123@gmail.com).
- **Attribution & Third-Party Notices ([`NOTICE`](NOTICE)):** Preserves required attribution and documents dynamically loaded third-party vendor runtimes.
- **Brand Protection ([`TRADEMARKS.md`](TRADEMARKS.md)):** Reserves `dreX_AI` and `DREX` marks exclusively.
- **Contributions ([`CLA.md`](CLA.md)):** All external contributions require agreement to the CLA so full commercial licensing rights remain with the author.
