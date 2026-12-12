# DREX v4.0 / dreX_AI — Complete Documentation Index

> **Audience:** Developers of every level — from zero prior AI/C++ experience up to SIMD, GPU shader, and NPU kernel engineers.
> **Master Single-File Book:** Read everything end-to-end in [guide.md](guide.md).

---

## The 12-Book Master Series (DREX v4.0)

| Book | File | Topics Covered |
|---:|---|---|
| **1** | [BOOK_01_THEORY.md](BOOK_01_THEORY.md) | LLM math, tokens, attention, KV cache, quantization, memory vs. compute roofline theory |
| **2** | [BOOK_02_END_TO_END_FLOW.md](BOOK_02_END_TO_END_FLOW.md) | Complete lifecycle of a prompt & generated token from disk mmap to output text |
| **3** | [BOOK_03_IMPLEMENTATION.md](BOOK_03_IMPLEMENTATION.md) | C++23 codebase structure, models (`Qwen2`, `Qwen3-MoE`, `Qwen3.5 Hybrid`, `Qwen2-VL`, `Qwen-Image`), runtime classes |
| **4** | [BOOK_04_HARDWARE_PROFILING.md](BOOK_04_HARDWARE_PROFILING.md) | 4-stage `drex_probe`, Auto-ISA (`best_isa`), Stage 4 contention matrix, `drex_compiled_config.hpp` & `drex_compiled_accel_config.hpp` |
| **5** | [BOOK_05_KERNELS.md](BOOK_05_KERNELS.md) | CPU SIMD/AMX/NEON/SVE2 microkernels, OpenCL (tiled + `image2d_t` + 64-thread GEMV + `Q4_K`/`Q5_K`/`Q6_K`), Vulkan SPIR-V, Metal, CUDA, DirectML, QNN HTP, HailoRT |
| **6** | [BOOK_06_OPTIMIZATION_AND_ARCHITECTURES.md](BOOK_06_OPTIMIZATION_AND_ARCHITECTURES.md) | Full execution path decision tree + per-platform optimization guides (Windows, macOS Apple Silicon, Android S25 Ultra, Raspberry Pi 4/5 + Hailo, Servers) |
| **7** | [BOOK_07_PARALLELIZATION.md](BOOK_07_PARALLELIZATION.md) | Lock-free work-stealing `ThreadPool`, P/E-core weighting, caller-thread pinning, Android spin-then-park, NUMA |
| **8** | [BOOK_08_LOADERS_APIS_RUNTIME.md](BOOK_08_LOADERS_APIS_RUNTIME.md) | Zero-copy GGUF & SafeTensors mmap loaders, C++ Runtime, flat C ABI, Python bindings |
| **9** | [BOOK_09_EXTENDING_AND_STANDARDS.md](BOOK_09_EXTENDING_AND_STANDARDS.md) | How to add new models, quant formats, CPU/GPU/NPU backends, and coding standards |
| **10** | [BOOK_10_SETUP_BUILD_AND_RUN.md](BOOK_10_SETUP_BUILD_AND_RUN.md) | Copy-paste setup, build, test, and run guides for Windows, macOS, Linux, Raspberry Pi + Hailo AI HAT+, and Android APK + complete feature/env var table |
| **11** | [BOOK_11_HETEROGENEOUS_V4.md](BOOK_11_HETEROGENEOUS_V4.md) | DREX v4.0 HAL, $O(1)$ Transfer-Aware Roofline water-filling solver, 7-backend matrix, thermal headroom, live parity benchmarks |
| **12** | [BOOK_12_PACKING_AND_MEMORY_LAYOUTS.md](BOOK_12_PACKING_AND_MEMORY_LAYOUTS.md) | Per-device weight packing (`Pack-B`, `BF16_VNNI2`, `Q8_VNNI4` XOR-0x80, OpenCL `image2d_t`, DirectML `FP16`, QNN W8A16, Hailo `.hef`), `UnifiedSlab` UMA zero-copy, and load-time `WeightShardCache` pre-warming |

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

**DREX v4.0 (`dreX_AI`)** is a zero-dependency, C++23 **heterogeneous CPU + GPU + NPU AI inference engine** that runs across Windows laptops/Copilot+ PCs, macOS Apple Silicon, Android flagships (Snapdragon 8 Elite S25 Ultra, Mali, Xclipse), Raspberry Pi 4/5 + Hailo-8/8L/10H AI HAT+, and Linux/Windows servers. It memory-maps GGUF/SafeTensors weights, automatically profiles every CPU cluster, GPU, and NPU to compile with the optimal ISA (`DREX_ISA=auto`) and kernel config, packs per-device weight shards once at load time (`Pack-B`, `VNNI`, OpenCL `image2d_t`, DirectML `FP16`, QNN W8A16, Hailo `.hef`), and solves an $O(1)$ Transfer-Aware Multi-Device Roofline model to execute disjoint output row shards concurrently across CPU, GPU, and NPU with transparent CPU fault tolerance.
