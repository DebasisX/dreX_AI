# DREX (`dreX_AI`): profile-guided heterogeneous CPU + GPU + NPU inference engine

> **Zero dependencies. Measured on your exact silicon. One engine for phones, laptops, servers and edge boards.**

Most inference engines ship fixed heuristics and one compute path per device. **DREX** is a from-scratch
C++23 engine for **LLMs, vision-language models and flow-matching image diffusion** that **measures the
machine first**. The winning kernel tiles, unroll factors and roofline numbers are compiled into the
binary, a strategy is measured per model on first load, and CPUs, GPUs and NPUs **run together**, split by
measured rooflines, with on-device resident execution.

- **Profile-guided.** [`drex_probe`](tools/drex_probe.cpp) measures each CPU, GPU and NPU: real GFLOP/s,
  DRAM/VRAM bandwidth, launch latency and bus contention. It writes `drex_hw_profile.json` (schema v7): a
  kernel policy per weight format, attention tiles, split-KV thresholds, thread-pool granularity and
  per-accelerator kernel variants. CMake compiles those numbers into the hot paths
  ([drex/profiler](drex/profiler/README.md)).
- **Tuned per model.** On first load DREX measures where prefill and decode should run and which kernels to
  use, within a 10 s budget. A plan replaces the current one only after paired measurements show it faster
  with identical tokens. The result is stored, and nothing is searched during generation
  ([drex/tuner](drex/tuner/README.md)).
- **Heterogeneous.** Capacity-tiered placement keeps whole models resident on the GPU or NPU, or cascades
  layers GPU → NPU → CPU and shards prefill across every device at once. An online calibrator re-balances
  the splits within a few steps when a device throttles ([drex/planner](drex/planner/README.md)).
- **Every class of hardware.** CPU: AVX2, AVX-512, VNNI, AMX, NEON, SVE/SVE2. GPU: CUDA (with CUDA Graphs
  and multi-GPU tensor parallelism), ROCm/HIP, OpenCL, Vulkan, Metal. NPU: Qualcomm Hexagon HTP, DirectML,
  OpenVINO, Hailo. Accelerator runtimes are loaded at run time, so one binary runs everywhere
  ([drex/kernels](drex/kernels/README.md)).
- **Batching and serving.** Batched prefill and decode, continuous batching, PagedAttention with
  copy-on-write prefix sharing, BF16/INT8/FP8/Q4_0 KV cache, split-KV flash decoding, lossless speculative
  decoding and an OpenAI-compatible server (`drex_serve`) with Prometheus metrics
  ([drex/execution](drex/execution/README.md)). Batched throughput is implemented and tested for
  correctness but **not benchmarked yet**; the harness below can measure it (`--batch-sizes`).
- **Embeddable.** A flat C ABI (`libdrex_lib.so` / `drex_lib.dll`), a standard-library Python SDK
  ([python/drex](python/drex/README.md)) and an Android app with on-device profiling and Hexagon HTP
  ([android](android/README.md)).

## Pipeline

The source tree follows the runtime pipeline. Every folder has a README with its role, files, dependencies
and how to extend it; [docs/architecture.md](docs/architecture.md) shows how they connect.

```
 profiler ─► tuner ─► planner ─► models ─► kernels/{cpu,gpu,npu} ─► execution
 (machine)   (per-model  (placement,  (forward   (SIMD / CUDA / Vulkan /   (runtime, batching,
             strategy)   row splits)  pass)      Metal / HTP ...)          paged KV, C ABI)
```

```
drex/          the engine: common, profiler, tuner, planner, loader, models, kernels/{cpu,gpu,npu}, hal, execution
tools/         drex_probe, drex_cli, drex_serve, drex_servebench
tests/         C++ test suites, mirroring drex/
python/        drex/ (SDK), models/ (validation and conversion), tests/, benchmarks/ (harness, LaTeX/PDF reports)
scripts/       setup/, build/, run/, codegen/, tools/ (repo checks, guide generator)
benchmarks/    profiles/ (archived machine profiles), reports/ (one folder per benchmark campaign)
docs/          guides, reference, extension recipes, theory
android/       the Android app
cmake/         ISA selection and the shared source list
```

## Supported models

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

Full matrix of dtypes and execution paths per device: [docs/reference/models-formats-hardware.md](docs/reference/models-formats-hardware.md).

## Formats, quantization and KV precisions

| Category | Supported Formats |
| :--- | :--- |
| **GGUF (Zero-Copy `mmap`)** | `Q2_K`, `Q3_K`, `Q4_0`, `Q4_1`, `Q4_K`, `Q5_0`, `Q5_1`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ2_XXS`, `IQ3_XXS`, `IQ4_NL`, `IQ4_XS`, `F16`, `BF16`, `F32` |
| **Safetensors (Zero-Copy `mmap`)** | `BF16`, `F16`, `F32`, `FP8_E4M3`, `INT8_SCALED`, `ST_AWQ_INT4` (**AWQ**), `ST_GPTQ_INT4` (**GPTQ**), `ST_MXFP4` (**MXFP4**) |
| **Online CPU Weight Packing** | `BF16_PACKED`, `F32_PACKED`, **`BF16_VNNI2`**, **`Q8_VNNI4`**, **`Q4_VNNI4`** (auto-enabled by hardware probe) |
| **KV-Cache Dtypes (`--kv-dtype`)** | `BF16`, **`INT8`** (~1.94× smaller at `D=128`), **`FP8_E4M3`** (~1.94× smaller at `D=128`), **`Q4_0`** (~3.76× smaller at `D=128`; `0.5 B/elem + 4 B` scale/head-token) |
| **Native Tokenizers** | [`BpeTokenizer`](drex/loader/tokenizer/bpe_tokenizer.hpp): **Byte-Level BPE** (Qwen 2–3.8, Llama 3–4, DeepSeek, Phi-4) & **SentencePiece (`▁` + `<0xXX>`)** (Gemma 1–3, Mistral, Phi-3), plus an HF `AutoTokenizer` fallback in [`python/drex/io_helper.py`](python/drex/io_helper.py) |

## Quick start

Linux, macOS, Raspberry Pi (each script has a `.bat` twin for Windows with the same arguments):

```bash
scripts/setup/machine_setup.sh --auto     # install toolchain/SDKs, profile, build, run ctest
```

Or, with a toolchain already installed:

```bash
scripts/build/profile.sh                  # measure this machine -> drex_hw_profile.json + generated headers
scripts/build/build_lib.sh                # build the library and drex_cli for the profiled ISA
scripts/run/chat.sh --model models/qwen2.5-0.5b-instruct-q4_k_m.gguf
```

```bash
scripts/run/serve.sh --model models/model.gguf --port 8000 --max-batch 16   # OpenAI-compatible server
scripts/run/test.sh                                                         # ctest (-L <stage> for one stage)
scripts/run/bench.sh --model models/model.gguf --engines drex,llamacpp \
    --input-sizes 128,512,2k --output-sizes 128 --batch-sizes 1,4           # benchmark + PDF report
scripts/build/build_android.sh apk                                          # Android APK
```

```python
from python.drex import DrexRuntime, SamplingParams, HW_ALL

with DrexRuntime(max_seq_len=2048, max_batch_size=4, dtype="auto", hw_mask=HW_ALL) as rt:
    rt.load_model("models/qwen2.5-0.5b-instruct-q4_k_m.gguf")
    out = rt.generate([1, 2, 3], max_new_tokens=64, sampling=SamplingParams(temperature=0.7, top_p=0.9))
    outs = rt.generate_batch([[1, 2, 3], [4, 5, 6]], max_new_tokens=64)
```

Step by step, per OS: [docs/getting-started.md](docs/getting-started.md). Build options and cross-compiling:
[docs/building.md](docs/building.md).

## Benchmarks

Reports live in [`benchmarks/reports/`](benchmarks/README.md), one folder per campaign, each with the raw
JSON and a PDF. The harness ([python/benchmarks](python/benchmarks/README.md)) takes any set of input
sizes, output sizes and batch sizes and renders a LaTeX/PDF report; see
[docs/benchmarking.md](docs/benchmarking.md).

| Campaign | Result |
|---|---|
| [i7-1165G7 laptop vs llama.cpp b13333](benchmarks/reports/2026-12-19_i7-1165g7_vs_llamacpp/) (CPU + Iris Xe) | `--hw all` ahead in 15 of 15 workloads on each of 3 models; 1.03–2.32× vs the faster llama.cpp backend per workload |
| [A100-SXM4-80GB vs vLLM 0.19.1](benchmarks/reports/a100_vs_vllm/) | ahead in 45 of 45 workloads across 3 models; decode `tg128` 1.55–1.70× |
| [i7-13700HX + RTX 5050 Laptop vs llama.cpp](benchmarks/reports/2026-12-21_i7-13700hx_rtx5050_vs_llamacpp/) (CUDA and Vulkan builds) | ahead in 45 of 45 workloads across 3 models, all GPU-resident; 1.02–1.65× vs the faster llama.cpp backend per workload |

All published results are at batch size 1. Batched throughput is next.

### i7-1165G7 vs llama.cpp (2026-12-19)

**11th Gen Intel Core i7-1165G7** (4C/8T, `avx512_vnni`, 16 GB RAM, Iris Xe iGPU) against official
`llama.cpp` `b13333` (CPU and Vulkan builds). `-t 4`, greedy, 3 timed runs per test; before every test of
both engines a 5 s cooldown and 2 untimed warm-up runs. Values are mean ± standard deviation.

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
- **CPU only.** Without the GPU, `dreX_AI` is slower than `llama.cpp` CPU on 13 of 15 Llama F16 workloads (all but `tg128` and `pg128,128`) and on 5 of 15 Qwen workloads (`pp2048`–`pp8192`, `pg4096,128`, `pg8192,128`). **These `llama.cpp` CPU numbers are probably too high.** They come from a build with Vulkan, which computes large products on the GPU even with `-ngl 0`. On an i7-13700HX the same build ran prompts 8 to 9 times faster than with `-dev none`, which keeps it on the CPU. They will be measured again with that flag. The `--hw all` comparisons stand: `llama.cpp` had the GPU in both columns.
- **F16 decode.** The Llama strategy uses the [screened LM head](drex/tuner/README.md#screened-lm-head): an 8-bit copy of the LM head rules out tokens that cannot win, and the rest are evaluated in F16. The chosen token is the F16 argmax. This applies to greedy decoding only.

Full reports: [Qwen](benchmarks/reports/2026-12-19_i7-1165g7_vs_llamacpp/qwen25_05b_q4_0.pdf), [Llama](benchmarks/reports/2026-12-19_i7-1165g7_vs_llamacpp/llama32_1b_f16.pdf),
[Gemma](benchmarks/reports/2026-12-19_i7-1165g7_vs_llamacpp/gemma3_1b_q8_0.pdf). The engineering behind them:
[docs/case-studies/roofline-vs-llamacpp.md](docs/case-studies/roofline-vs-llamacpp.md).

## Testing

The C++ suites mirror `drex/` (`ctest -L profiler`, `-L planner`, `-L kernels`, …) and compare against
independent references: HuggingFace `transformers`, `gguf-py` dequantisers, llama.cpp vocabularies and FP64
loops. Batched decode must match single-sequence decode token for token, and on a given build and CPU every
weight format except F16 is bit-identical at any batch size. See [docs/testing.md](docs/testing.md).

## Documentation

| | |
|---|---|
| [docs/README.md](docs/README.md) | index of all pages |
| [docs/guide.md](docs/guide.md) | everything in one file (generated) |
| [docs/architecture.md](docs/architecture.md) | pipeline, layout, life of a request, stage dependencies |
| [docs/extending/](docs/extending/README.md) | step-by-step: add a model, CPU kernel, GPU/NPU backend, weight format, C ABI function |
| [docs/reference/](docs/reference/cli.md) | CLI, environment variables, C ABI, Python SDK |
| [docs/troubleshooting.md](docs/troubleshooting.md) | glossary, FAQ, debugging playbook |
| [CHANGELOG.md](CHANGELOG.md) | release notes, including the v5.0.0 path changes |

---

## License & Commercial Licensing

**Copyright (c) 2026 Debasis Sikdar. All Rights Reserved.**

- **License ([`LICENSE`](LICENSE)):** Source-available for **personal, non-commercial evaluation and benchmarking only**. **Commercial, production, enterprise, OEM/embedded, redistribution, or hosted/SaaS use requires a paid Commercial License** from Debasis Sikdar (contact: debasis.sikder123@gmail.com).
- **Attribution & Third-Party Notices ([`NOTICE`](NOTICE)):** Preserves required attribution and documents dynamically loaded third-party vendor runtimes.
- **Brand Protection ([`TRADEMARKS.md`](TRADEMARKS.md)):** Reserves `dreX_AI` and `DREX` marks exclusively.
- **Contributions ([`CLA.md`](CLA.md)):** All external contributions require agreement to the CLA so full commercial licensing rights remain with the author.
