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
| **4** | [BOOK_04_HARDWARE_PROFILING.md](BOOK_04_HARDWARE_PROFILING.md) | `profile.bat/.sh` (`drex_probe`), per-dtype roofline & efficiency tables (`drex_hw_profile.json` v5), Auto-ISA (`best_isa`), Stage 4 contention matrix, `--hw-*` subset ceilings & compiled headers |
| **5** | [BOOK_05_KERNELS.md](BOOK_05_KERNELS.md) | CPU SIMD/AMX/NEON/SVE2 microkernels (incl. AVX2-VNNI4 `Q5_0`/`Q4_K`/`Q6_K`), OpenCL (`image2d_t` + 64-thread GEMV + K-quants), Vulkan SPIR-V, Metal, CUDA (`mma.sync` Tensor Core prefill + `dp4a` decode + CUDA Graph resident pass), DirectML, QNN HTP, HailoRT |
| **6** | [BOOK_06_OPTIMIZATION_AND_ARCHITECTURES.md](BOOK_06_OPTIMIZATION_AND_ARCHITECTURES.md) | Capacity-tiered `GPU -> NPU -> CPU` + CUDA Graph execution path decision tree + per-platform optimization guides (Windows, macOS Apple Silicon, Android S25 Ultra, Raspberry Pi 4/5 + Hailo, Servers) |
| **7** | [BOOK_07_PARALLELIZATION.md](BOOK_07_PARALLELIZATION.md) | Lock-free work-stealing `ThreadPool`, P/E-core weighting, caller-thread pinning, Android spin-then-park, NUMA |
| **8** | [BOOK_08_LOADERS_APIS_RUNTIME.md](BOOK_08_LOADERS_APIS_RUNTIME.md) | Zero-copy GGUF & SafeTensors mmap loaders, on-load dtype conversion, C++ Runtime, expanded C ABI (`c_api.h` v2, full sampling, streaming, speculative, HW masks) & Python SDK (`python/drex.py`) |
| **9** | [BOOK_09_EXTENDING_AND_STANDARDS.md](BOOK_09_EXTENDING_AND_STANDARDS.md) | How to add new models, quant formats, CPU/GPU/NPU backends, and coding standards |
| **10** | [BOOK_10_SETUP_BUILD_AND_RUN.md](BOOK_10_SETUP_BUILD_AND_RUN.md) | Lean setup → `profile.bat/.sh` → `build_lib.bat/.sh` → `bench.bat/.sh` → `chat_win.bat`/`chat_linux.sh` guides + `--hw-*` flags & env var reference |
| **11** | [BOOK_11_HETEROGENEOUS_V4.md](BOOK_11_HETEROGENEOUS_V4.md) | DREX v4.1 HAL, capacity-tiered `GPU -> NPU -> CPU` placement, zero-host-sync GPU-resident `IResidentTransformer` + CUDA Graphs, $O(1)$ Roofline water-filling solver, 7-backend matrix, live RTX 5050 Tensor Core/`dp4a` benchmarks |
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

**DREX v4.1 (`dreX_AI`)** is a zero-dependency, C++23 **heterogeneous CPU + GPU + NPU AI inference engine** that runs across Windows laptops/Copilot+ PCs, macOS Apple Silicon, Android flagships (Snapdragon 8 Elite S25 Ultra, Mali, Xclipse), Raspberry Pi 4/5 + Hailo-8/8L/10H AI HAT+, and Linux/Windows servers. Via a lean 5-step workflow (`machine_setup` → `profile` → `build_lib` → `bench` → `chat`), it memory-maps and converts GGUF/SafeTensors weights across precisions on load, benchmarks every supported dtype against its hardware roofline, automatically compiles with the optimal ISA (`DREX_ISA=auto`) and accelerator config into `lib/drex_lib.dll`/`.so`, honors composable `--hw-cpu` / `--hw-gpu` / `--hw-npu` / `--hw-all` device selection everywhere, executes full VRAM-resident forward passes (`GpuResidentFull` with CUDA Graph `M=1` replay, `mma.sync` Tensor Core prefill, and `dp4a` decode) or cascades overflow layers `GPU -> NPU -> CPU` (`TieredGpuNpuCpu`), and exposes batching, streaming, speculative decoding, raw logits, and full sampling (`temperature`, `top_k`, `top_p`, `min_p`, `repeat_penalty`) over both C ABI and `python/drex.py`.
