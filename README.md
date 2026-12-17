# DREX (`dreX_AI`) v4.1 — Profile-Guided Heterogeneous CPU + GPU + NPU Inference Engine

> **Zero dependencies. Empirically tuned to your exact silicon. Built for Mobiles, Laptops, Servers, and Edge.**

Most inference engines ship static runtime heuristics and hardcode a single compute path. **DREX (`dreX_AI`)** is a from-scratch C++23 inference engine for **LLMs, Vision-Language Models, and Flow-Matching Image Diffusion** that **benchmarks your live hardware first**, bakes the winning microkernel tiles, unroll factors, and roofline parameters directly into the compiled binary (`drex_compiled_config.hpp`), and dynamically orchestrates **CPUs, GPUs, and NPUs together** via an analytical $O(1)$ Roofline solver and zero-host-sync resident execution.

---

## Why DREX?

- **Profile-Guided, Static After Compilation:** [`drex_probe`](tools/drex_probe.cpp) ([`hw_autotuner.hpp`](include/drex/core/hw_autotuner.hpp) + [`hw_autotuner_v6.hpp`](include/drex/core/hw_autotuner_v6.hpp)) benchmarks your CPU, GPUs, and NPUs — real GFLOP/s, cold-DRAM/VRAM bandwidth, launch latency, multi-device bus contention — and writes **profile schema v6**: a kernel policy per weight format (GEMV rows / unroll / prefetch, GEMM tiles, VNNI-4 K-tile and repack crossover), attention tiles and split-KV thresholds, thread-pool granularity, and per-accelerator kernel variants. The same numbers are baked into `drex_compiled_config.hpp` at build time, so the hot paths carry no static tile constants.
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
├── CMakeLists.txt                   # Builds drex_static, lib/drex_lib, drex_probe, drex_cli, drex_serve + 7 CTest programs
├── machine_setup.bat / .sh          # One-shot installer, persistent PATH/SDKs, DLL staging, probe & build
├── profile.bat / .sh                # drex_probe (schema v6) -> drex_hw_profile.json & compile headers
├── build_lib.bat / .sh              # Optimized lib/drex_lib (.dll/.so) + drex_cli build
├── bench.bat / .sh                  # Shared-library benchmarks (--dtype, --batch, --hw-*)
├── bench_vs_llamacpp.bat            # End-to-end apples-to-apples dreX_AI vs llama.cpp benchmark & PDF report generator
├── chat_win.bat / chat_linux.sh     # Interactive chat, /bench, /peak, /tune, /hw launcher
├── include/drex/
│   ├── core/                        # SIMD/AMX/NEON/SVE kernels, Pack-B, quant_weights, hw_profile (schema v6), hw_autotuner(_v6), planner, ThreadPool
│   ├── hal/                         # IComputeBackend, IResidentTransformer, HeterogeneousPlanner, OnlineCalibrator, WeightShardCache, NpuBinaryCache
│   ├── loader/                      # mmap_file, gguf, safetensors, json_lite, image_io, bpe_tokenizer (BPE + SentencePiece)
│   ├── components/                  # GqaAttention, MlaAttention, GatedDeltaNet, MoeFfn, SwigluFfn, VisionEncoder, VAE, KVCache
│   ├── models/                      # IModel, Qwen2Model (universal decoder registry), QwenImagePipeline
│   └── runtime/                     # DrexRuntime, PagedKVCache, ContinuousBatchScheduler, c_api.h
├── src/
│   ├── backends/                    # cuda/, rocm/, opencl/, vulkan/, metal/, npu/ (directml, qnn_htp, openvino, hailo)
│   └── models/                      # qwen2.cpp, qwen_image.cpp (+ runtime.cpp, hw_profile.cpp, parallel.cpp)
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
- **`drex_test_tokenizer`:** llama.cpp reference vocabularies, pre-tokenizer fuzzing, chat templates, streaming UTF-8.
- **`drex_test_models`:** 14 model families vs HuggingFace logits/greedy tokens for BF16, Pack-B and every quant; batched decode must match single-sequence decode token-for-token.
- **`drex_test_hardware`:** GPU/NPU backend start-up and parity (Vulkan/OpenCL run on software drivers in CI).
- **`drex_test_v6_profile`:** schema v6 round-trip, v5 backward-compatible loading, stale-fingerprint detection, the online calibrator, and simulated placement on six machine types (UMA laptop, RTX desktop, dual-socket Xeon, Apple/Snapdragon UMA, Raspberry Pi 5 + Hailo, a thermally throttled laptop).
- Results go to `tests/results/REPORT.md`; the full write-up of what passes and what is untested is in [`tests/TEST_REPORT.md`](tests/TEST_REPORT.md).

**Reproducibility:** on a given build and CPU, decode is bit-identical at any batch size for every weight format (BF16 and packed VNNI-4 included) except F16, whose decode GEMV and batched GEMM sum in different orders for speed; the tests bound that drift to ≤ 1e-5 of the row maximum and ≤ 1 BF16 ulp. Results are not bit-identical across ISAs (AVX2 vs AVX-512 vs AMX vs NEON).

### Automated Verification (`ctest`)
`ctest` runs the seven programs above plus the legacy suites (the kernel fixture comes from `python3 tests/core/gen_kernel_vectors.py`, which needs `gguf`, `numpy`, `torch` and `transformers` 4.x or 5.x):
```powershell
ctest --test-dir build --output-on-failure -V
```
- **`test_drex_core` (25/25 tests):** GEMM/GEMV microkernels, Fused SwiGLU & Residual+RMSNorm, Flash-GQA vs FP64, P/E `ThreadPool`, Qwen2.5, Qwen3-MoE, Qwen3.5 Hybrid DeltaNet, Qwen2-VL, Qwen-Image-2.1, speculative decoding, `Pack-B`, `BF16_VNNI2`, `Q8_VNNI4`, `Q4_VNNI4`, NUMA `NumaBuffer`, ARMv9 SVE/SVE2, GGUF/Safetensors quants (`Q2_K`, `Q3_K`, `Q4_1`, `Q5_1`, `IQ*`, `AWQ`, `GPTQ`, `MXFP4`), and native SentencePiece (`▁` + `<0xXX>`) tokenization.
- **`test_drex_hetero`:** $O(1)$ water-filling & capacity-tiered planner, `--hw-*` subsets, CPU VNNI K-quant parity, live GPU (`OpenCL` / `Vulkan` / `DirectML` / `CUDA`) parity across all quants + FlashAttention-2, GPU-resident decode/batch/speculative checks, quantized KV-cache, True PagedAttention, Grouped MoE, Llama/Gemma/DeepSeek MLA components, VAE Conv2D hook, and NPU QNN/DirectML/OpenVINO/Hailo tests.
- **`test_python_shared` (11 checks):** End-to-end C ABI + `ctypes` validation across `DrexRuntime`, `DrexImagePipeline`, `SamplingParams`, and batching (`B=1` vs `B=3`).

### Verified Apples-to-Apples Benchmark vs. `llama.cpp` (15–0 Long-Context Sweep)
Measured on **11th Gen Intel Core i7-1165G7** (4P/8T, `avx512_vnni`, 16 GB RAM, Iris Xe iGPU) with `Qwen2.5-0.5B-Instruct` (`qwen2.5-0.5b-q4_0.gguf`), `r=3`, `t=4`, `temp=0.0`, `dtype=auto` against official `llama.cpp` `b13333` (`ggml-cpu-icelake` & `ggml-vulkan`). Run `.\bench_vs_llamacpp.bat --prompts "128,256,512,1024,2048,4096,8192" --gen 128` to reproduce or view [`benchmark_report.pdf`](benchmark_report.pdf):

| Metric | `dreX_AI` (`--hw all`) | `dreX_AI` (`--hw cpu`) | `dreX_AI` (`--hw gpu`) | `llama.cpp` CPU (`-ngl 0`) | `llama.cpp` Vulkan (`-ngl 99`) | Best vs. `llama.cpp` |
|---|---:|---:|---:|---:|---:|---|
| **`pp128`** (tok/s) | **1,388.64 ± 18.23** | 1,033.23 ± 14.39 | 1,380.13 ± 26.36 | 549.36 ± 14.66 | 959.80 ± 23.73 | **1.45× vs Vulkan** / **2.53× vs CPU** |
| **`pp256`** (tok/s) | **1,476.24 ± 7.53** | 1,025.62 ± 8.43 | 1,389.00 ± 45.81 | 955.56 ± 62.14 | 1,246.04 ± 33.46 | **1.18× vs Vulkan** / **1.54× vs CPU** |
| **`pp512`** (tok/s) | **1,503.89 ± 9.41** | 941.44 ± 7.69 | 1,402.21 ± 6.93 | 1,083.30 ± 16.51 | 1,328.93 ± 4.67 | **1.13× vs Vulkan** / **1.39× vs CPU** |
| **`pp1024`** (tok/s) | **1,367.29 ± 8.14** | 561.09 ± 75.12 | 1,355.03 ± 5.57 | 922.53 ± 20.29 | 1,239.36 ± 15.43 | **1.10× vs Vulkan** / **1.48× vs CPU** |
| **`pp2048`** (tok/s) | **1,040.21 ± 139.70** | 440.96 ± 2.43 | 929.58 ± 85.49 | 780.26 ± 2.21 | 838.21 ± 7.80 | **1.24× vs Vulkan** / **1.33× vs CPU** |
| **`pp4096`** (tok/s) | 700.40 ± 7.75 | 318.08 ± 2.30 | **728.40 ± 7.79** | 514.34 ± 5.86 | 641.95 ± 7.14 | **1.13× vs Vulkan** / **1.42× vs CPU** |
| **`pp8192`** (tok/s) | 510.63 ± 2.59 | 206.60 ± 1.53 | **513.29 ± 3.70** | 291.43 ± 4.81 | 428.27 ± 3.82 | **1.20× vs Vulkan** / **1.76× vs CPU** |
| **`tg128`** (tok/s) | 61.48 ± 0.74 | **62.37 ± 1.76** | 52.39 ± 0.94 | 48.82 ± 0.19 | 46.89 ± 0.08 | **1.28× vs CPU** / **1.33× vs Vulkan** |
| **`pg128,128`** (tok/s) | **111.16 ± 3.72** | 110.41 ± 4.85 | 97.93 ± 0.62 | 87.90 ± 1.75 | 86.75 ± 1.52 | **1.26× vs CPU** / **1.28× vs Vulkan** |
| **`pg256,128`** (tok/s) | **159.68 ± 1.09** | 144.51 ± 11.70 | 134.75 ± 3.74 | 121.01 ± 1.04 | 126.73 ± 1.17 | **1.26× vs Vulkan** / **1.32× vs CPU** |
| **`pg512,128`** (tok/s) | **236.77 ± 2.27** | 212.71 ± 1.42 | 196.75 ± 4.64 | 185.77 ± 2.83 | 191.61 ± 3.21 | **1.24× vs Vulkan** / **1.27× vs CPU** |
| **`pg1024,128`** (tok/s) | **345.74 ± 3.73** | 270.99 ± 7.14 | 273.04 ± 9.32 | 264.34 ± 3.45 | 287.40 ± 5.52 | **1.20× vs Vulkan** / **1.31× vs CPU** |
| **`pg2048,128`** (tok/s) | **439.34 ± 3.91** | 297.16 ± 4.92 | 346.65 ± 8.93 | 332.86 ± 0.94 | 390.16 ± 6.91 | **1.13× vs Vulkan** / **1.32× vs CPU** |
| **`pg4096,128`** (tok/s) | **468.09 ± 4.65** | 259.21 ± 2.27 | 375.04 ± 3.33 | 334.20 ± 2.42 | 424.29 ± 2.91 | **1.10× vs Vulkan** / **1.40× vs CPU** |
| **`pg8192,128`** (tok/s) | **396.88 ± 1.64** | 185.77 ± 3.63 | 333.50 ± 4.16 | 242.51 ± 2.66 | 343.11 ± 3.28 | **1.16× vs Vulkan** / **1.64× vs CPU** |

**More models, same laptop and `llama.cpp` build (`b13333`), 15/15 metrics won** — best `dreX_AI` mode vs the better of `llama.cpp` CPU and Vulkan:

| Metric (tok/s) | Llama-3.2-1B **F16** `dreX_AI` | `llama.cpp` best | | Gemma-3-1B **Q8_0** `dreX_AI` | `llama.cpp` best | |
|---|---:|---:|---|---:|---:|---|
| `pp128` | 399.51 | 195.07 | **2.05×** | 782.50 | 479.36 | **1.63×** |
| `pp512` | 403.30 | 260.92 | **1.55×** | 867.65 | 556.12 | **1.56×** |
| `pp2048` | 362.66 | 244.68 | **1.48×** | 651.65 | 449.43 | **1.45×** |
| `pp8192` | 262.70 | 153.42 | **1.71×** | 599.35 | 356.52 | **1.68×** |
| `tg128` | 14.27 | 13.67 | **1.04×** | 29.94 | 25.80 | **1.16×** |
| `pg512,128` | 60.83 | 55.83 | **1.09×** | 123.91 | 91.76 | **1.35×** |
| `pg8192,128` | 179.61 | 124.64 | **1.44×** | 444.89 | 288.92 | **1.54×** |

Full sweeps: [`benchmark_report_llama32_1b_f16.pdf`](benchmark_report_llama32_1b_f16.pdf) and [`benchmark_report_gemma3_1b_q8.pdf`](benchmark_report_gemma3_1b_q8.pdf) (raw data in the matching `.json`). These runs predate the schema-v6 autotuner; re-run after `drex_probe` to measure the profile-driven kernels.

See [`benchmark_report.pdf`](benchmark_report.pdf) for the full 3-page report with charts, and [**Book 14 (`BOOK_14_ROOFLINE_OPTIMIZATION_VS_LLAMACPP.md`)**](docs/BOOK_14_ROOFLINE_OPTIMIZATION_VS_LLAMACPP.md) for the complete roofline engineering breakdown (`MR=12` AVX-512 VNNI-4 + Vulkan `Q8_1` DP4A GEMM + Tiled FlashAttention-2 + Phase-Aware Hybrid routing). Additional multi-platform benchmark tables (Android Snapdragon 8 Elite / HTP, Apple Silicon Metal, CUDA Graphs) will follow.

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
