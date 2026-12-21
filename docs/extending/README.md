# Extending DREX

Step-by-step guides for the common changes. Each guide names the files to touch in pipeline order and
the tests that must pass. Read the stage README of the folder you change first: it lists the folder's
files, dependencies and rules.

| To add | Guide |
|---|---|
| a model architecture | [add-model.md](add-model.md) |
| a CPU kernel, a tunable kernel parameter or a new ISA | [add-cpu-kernel.md](add-cpu-kernel.md) |
| a GPU or NPU backend, or a GPU kernel (CUDA NVRTC) | [add-gpu-npu-backend.md](add-gpu-npu-backend.md) |
| a weight or quantization format | [add-weight-format.md](add-weight-format.md) |
| a C ABI function (and its Python binding) | [add-c-api.md](add-c-api.md) |
| a sampling rule, tokenizer or chat-template change, an Android screen or catalog entry, a benchmark engine | [other.md](other.md) |

## Engineering standards

1. **Errors:** return `Result<T>` or `Status` (`drex/common/status.hpp`). No exceptions in inference hot
   paths; the C ABI catches everything and reports through `drex_last_error`.
2. **Memory:** `aligned_vector<T>` (64-byte aligned) and `mdspan` views (`drex/common/types.hpp`). Allocate
   all per-token scratch at model load: **no heap allocation** in `prefill()` / `decode_next()`.
3. **Cache lines:** `alignas(64)` on per-thread atomics to avoid false sharing.
4. **Portability:** guard ISA intrinsics with `#if defined(__AVX512F__)`, `__ARM_FEATURE_MATMUL_INT8`,
   `__ARM_FEATURE_SVE`, ... and always keep a portable fallback. Accelerator runtimes are loaded with
   `dlopen`/`LoadLibrary`; a missing runtime leaves the backend unavailable, it never fails the build or the run.
5. **Measure, then decide:** a new code path that is faster only on some machines becomes a candidate the
   probe or the strategy search can choose, with today's behaviour as the default, not a hard-coded switch.
6. **Layering:** include only from your own stage or the stages `scripts/tools/layering.json` allows; CI
   fails on a new cross-stage edge ([architecture.md](../architecture.md#stage-dependencies)).
7. **Every folder documents itself:** update the folder README when you add a file.

## General workflow for any kernel or model change

1. Write a scalar (or FP64) reference.
2. Add the fast path under its ISA or backend guard.
3. Add a test comparing with the reference in the stage's test folder, and keep batched rows bit-identical
   to single rows (see [testing.md](../testing.md#batch-invariance)).
4. Run the probe or the benchmark to confirm it wins (`scripts/run/bench.sh`), or document that it is
   correctness-only.
5. Update the folder README and, for user-visible changes, `CHANGELOG.md`.

## Review checklist

- [ ] Scalar path exists and is tested
- [ ] `K % block` and `N % NR` tails handled
- [ ] New `#if` branch order does not shadow older ISAs (more specific first)
- [ ] No per-call heap allocation in hot paths
- [ ] `thread_local` scratch used correctly; no pool call from inside a pool task
- [ ] Every raw string literal in `cuda_fast_kernels.hpp` / `cuda_backend.cpp` is under 16,380 bytes (MSVC C2026)
- [ ] The probe or benchmark shows it wins (or it is correctness-only) and GPU-vs-CPU parity passes
- [ ] The Android build still compiles (NDK Clang is stricter: sizeless SVE types, narrowing)
- [ ] `ctest` passes; `python3 scripts/tools/check_repo.py` passes
- [ ] Folder README and docs updated

## Open roadmap

Good next issues, roughly by difficulty:

| Idea | Where | Difficulty |
|---|---|---|
| Remove the backward stage edges listed in [architecture.md](../architecture.md#stage-dependencies) | `common`, `kernels/cpu`, `models`, `hal` | Easy–Medium |
| Batched-throughput benchmark campaign (continuous batching vs vLLM and llama.cpp server) | `python/benchmarks`, `benchmarks/reports` | Easy |
| RAM-aware download filtering and resumable downloads in the Android app | `HuggingFaceClient.kt`, `DrexViewModel.kt` | Easy |
| Per-family Android chat templates (Llama 3, Gemma turns) | `ChatRepository.kt`, `drex_jni.cpp` | Easy |
| Data-driven architecture table instead of the `model_type` if-chains | `drex/models/model_config.hpp` | Medium |
| Grammar / JSON-schema constrained decoding | `drex/models/layers/lm_head.hpp`, `tools/drex_serve.cpp` | Medium |
| OpenAI tool calling in `drex_serve` | `tools/drex_serve.cpp` | Medium |
| Runtime LoRA adapters | `drex/kernels/cpu/quant_weights.hpp`, `drex/execution/runtime.hpp` | Medium |
| Split the large GPU backends into backend glue and kernel files | `drex/kernels/gpu/*` | Medium (needs the hardware to verify) |
| Fused W4A16/W8A16 tensor-core GEMM for M = 8..128 | `drex/kernels/gpu/cuda/` | Hard |
| Hopper (`sm_90`) WGMMA/TMA attention and FP8 cuBLASLt candidates | `drex/kernels/gpu/cuda/` | Hard |
| New ISA kernels (RISC-V RVV, Apple SME) | `drex/kernels/cpu/` | Hard |
| ASan/UBSan builds and loader fuzzing (GGUF, safetensors, tokenizer) in CI | `.github/workflows`, `tests/loader` | Medium |
