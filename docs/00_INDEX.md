# DREX v4.1 / dreX_AI — Complete Documentation Index

> **Audience:** Developers of every level — from zero prior AI/C++ experience up to SIMD, GPU shader, and NPU kernel engineers.
> **Master Single-File Book:** Read everything end-to-end in [guide.md](guide.md).

---

## The 15-Book Master Series (DREX v4.1)

| Book | File | Topics Covered |
|---:|---|---|
| **1** | [BOOK_01_THEORY.md](BOOK_01_THEORY.md) | LLM math, tokens, attention, KV cache, quantization, memory vs. compute roofline theory |
| **2** | [BOOK_02_END_TO_END_FLOW.md](BOOK_02_END_TO_END_FLOW.md) | Complete lifecycle of a prompt & generated token from disk mmap to output text |
| **3** | [BOOK_03_IMPLEMENTATION.md](BOOK_03_IMPLEMENTATION.md) | C++23 codebase structure, universal `ModelRegistry` (Qwen 2/2.5/3/3.5/3.6/3.8 + VL + MoE, Llama 3/4, Mistral/Mixtral, Gemma 1/2/3, Phi-3/4, DeepSeek MLA, Qwen-Image), runtime, PagedKV & `drex_serve` |
| **4** | [BOOK_04_HARDWARE_PROFILING.md](BOOK_04_HARDWARE_PROFILING.md) | `profile.bat/.sh` (`drex_probe`), per-dtype roofline, kernel-policy & efficiency tables (`drex_hw_profile.json` schema v7 + hardware/driver fingerprint), execution strategies found per model (`--tune`), screened LM head, `--quick` / `--exhaustive` tiers, attention & thread-pool profiles, dense + quantized contention matrix, `OnlineCalibrator`, Auto-ISA (`best_isa`), `--hw-*` subset ceilings & compiled headers |
| **5** | [BOOK_05_KERNELS.md](BOOK_05_KERNELS.md) | CPU SIMD/AMX/NEON/SVE2 microkernels, OpenCL/Vulkan/Metal/ROCm/CUDA (`mma.sync`, `dp4a`, Split-KV FlashDecoding, PagedAttention), Grouped-GEMM MoE, MLA, DirectML, OpenVINO, QNN HTP VTCM fused blocks, HailoRT |
| **6** | [BOOK_06_OPTIMIZATION_AND_ARCHITECTURES.md](BOOK_06_OPTIMIZATION_AND_ARCHITECTURES.md) | Capacity-tiered `GPU -> NPU -> CPU` + Resident GPU/NPU + PagedAttention continuous batching + per-platform optimization guides (Windows, macOS Apple Silicon, Android S25 Ultra / 8s Gen 4, Raspberry Pi 4/5 + Hailo, Servers) |
| **7** | [BOOK_07_PARALLELIZATION.md](BOOK_07_PARALLELIZATION.md) | Lock-free work-stealing `ThreadPool`, P/E-core weighting, caller-thread pinning, Android spin-then-park, NUMA |
| **8** | [BOOK_08_LOADERS_APIS_RUNTIME.md](BOOK_08_LOADERS_APIS_RUNTIME.md) | Zero-copy GGUF & SafeTensors mmap loaders, on-load dtype conversion, C++ Runtime, expanded C ABI (`c_api.h` v2, full sampling, streaming, speculative, HW masks) & Python SDK (`python/drex.py`) |
| **9** | [BOOK_09_EXTENDING_AND_STANDARDS.md](BOOK_09_EXTENDING_AND_STANDARDS.md) | How to add new models, quant formats, CPU/GPU/NPU backends, and coding standards |
| **10** | [BOOK_10_SETUP_BUILD_AND_RUN.md](BOOK_10_SETUP_BUILD_AND_RUN.md) | Lean setup → `profile.bat/.sh` → `build_lib.bat/.sh` → `bench.bat/.sh` → `chat_win.bat`/`chat_linux.sh` → `drex_serve` guides + `--hw-*` / `--kv-dtype` flags & env var reference |
| **11** | [BOOK_11_HETEROGENEOUS_V4.md](BOOK_11_HETEROGENEOUS_V4.md) | DREX v4.1 HAL, capacity-tiered `GPU -> NPU -> CPU` & `NpuResidentFull`, zero-host-sync GPU/NPU resident engines + CUDA Graphs, Multi-GPU TP, $O(1)$ Roofline water-filling solver, measured GPU-prefill/CPU-decode crossover, online calibration, 9-backend matrix & benchmarks |
| **12** | [BOOK_12_PACKING_AND_MEMORY_LAYOUTS.md](BOOK_12_PACKING_AND_MEMORY_LAYOUTS.md) | Per-device weight packing (`Pack-B`, `BF16_VNNI2`, `Q8_VNNI4`, `Q4_VNNI4`, OpenCL `image2d_t`, DirectML `FP16`, QNN W4A16/W8A16, Hailo `.hef`), `DeviceBuffer` UMA zero-copy, and load-time `WeightShardCache` / NPU `.qnnbin` caching |
| **13** | [BOOK_13_MODELS_DTYPES_AND_HARDWARE_MATRIX.md](BOOK_13_MODELS_DTYPES_AND_HARDWARE_MATRIX.md) | **Complete Reference Matrix:** All supported models, 22+ weight / 4 KV-cache / NPU activation dtypes, and exact execution paths on Android Mobiles, Laptops, Servers, and Raspberry Pi / Edge |
| **14** | [BOOK_14_ROOFLINE_OPTIMIZATION_VS_LLAMACPP.md](BOOK_14_ROOFLINE_OPTIMIZATION_VS_LLAMACPP.md) | **End-to-End Roofline Case Study & `llama.cpp` Benchmark:** Intel Tiger Lake AVX-512 VNNI roofline analysis, `MR=12` VNNI-4 + INT32 zero-point cancellation, L1d/L2 blocking, multi-head Flash-GQA, Vulkan `Q8_1` DP4A + FA2, `--hw all` ahead in 15 of 15 workloads each on Qwen2.5-0.5B Q4_0, Llama-3.2-1B F16 & Gemma-3-1B Q8_0 with strategies the engine found itself, & `bench_vs_llamacpp.bat` PDF generator |
| **15** | [BOOK_15_DYNAMIC_CUDA_ENGINE_VS_VLLM.md](BOOK_15_DYNAMIC_CUDA_ENGINE_VS_VLLM.md) | **Dynamic Per-Input-Size CUDA Engine vs. vLLM 0.19.1 (NVIDIA A100 Case Study):** Zero-SDK `dlopen` `cuBLASLt` heuristic autotuner (`270.7 TFLOP/s`), `162.4 TFLOP/s` NVRTC Ampere BF16 FlashAttention-2 (`mma.sync` + XOR swizzle + `cp.async` + lazy softmax rescale), zero-spill 128-bit Split-KV FlashDecoding (`16→256` splits), GPU-aligned `Q8_0`/`Q4_K`/`Q6_K`, 1-block-per-token fused Bias+RoPE+KV-scatter, zero-copy GPU embeddings, prefill+decode CUDA Graphs, **45/45 wins vs. vLLM 0.19.1** (`benchmark_report_vs_vllm.pdf`), `drex_A100_profile.json`, & CUDA kernel postmortems |

---

## Quick-Reference Topical Manuals (`01_` – `08_`)

| # | File | Focus |
|---|---|---|
| 1 | [01_PRIMER_AI_AND_CPP.md](01_PRIMER_AI_AND_CPP.md) | Beginner primer on LLMs & C++23 idioms used in DREX |
| 2 | [02_ARCHITECTURE.md](02_ARCHITECTURE.md) | High-level folder map & class overview |
| 3 | [03_KERNELS_AND_QUANTIZATION.md](03_KERNELS_AND_QUANTIZATION.md) | Deep walkthrough of CPU GEMM/GEMV and GGUF quant layouts |
| 4 | [04_RUNTIME_THREADING_PROFILING.md](04_RUNTIME_THREADING_PROFILING.md) | Runtime planner, threading, and profiling walkthrough |
| 5 | [05_BUILD_RUN_TEST.md](05_BUILD_RUN_TEST.md) | Quick build/test cheat sheet |
| 6 | [06_ANDROID_APP.md](06_ANDROID_APP.md) | `dreX_AI` Android app (Jetpack Compose, JNI, Peak Mode, Benchmark, Chat IME, QNN AAR) |
| 7 | [07_EXTENDING.md](07_EXTENDING.md) | Practical extension recipes |
| 8 | [08_GLOSSARY_TROUBLESHOOTING.md](08_GLOSSARY_TROUBLESHOOTING.md) | Glossary, troubleshooting, and engineering postmortems |

---

## One-Paragraph Summary

**DREX v4.1 (`dreX_AI`)** is a zero-dependency, C++23 **heterogeneous CPU + GPU + NPU AI inference engine** that runs across Windows laptops/Copilot+ PCs, macOS Apple Silicon, Android flagships (Snapdragon 8 Elite S25 Ultra, Mali, Xclipse), Raspberry Pi 4/5 + Hailo-8/8L/10H AI HAT+, and Linux/Windows servers (including NVIDIA A100 data-center GPUs). Via a lean 5-step workflow (`machine_setup` → `profile` → `build_lib` → `bench` → `chat`), it memory-maps and converts GGUF/SafeTensors weights across precisions on load, benchmarks every supported dtype against its hardware roofline, automatically compiles with the optimal ISA (`DREX_ISA=auto`) and accelerator config into `lib/drex_lib.dll`/`.so`, honors composable `--hw-cpu` / `--hw-gpu` / `--hw-npu` / `--hw-all` device selection everywhere, executes full VRAM-resident forward passes (`GpuResidentFull` with live per-input-size CUDA kernel autotuning, `cuBLASLt` heuristic search, `162.4 TFLOP/s` NVRTC Ampere FlashAttention-2, zero-spill Split-KV FlashDecoding, zero-copy GPU embeddings, and prefill+decode CUDA Graph replay) or cascades overflow layers `GPU -> NPU -> CPU` (`TieredGpuNpuCpu`), and exposes batching, streaming, speculative decoding, raw logits, and full sampling (`temperature`, `top_k`, `top_p`, `min_p`, `repeat_penalty`) over both C ABI and `python/drex.py`.
