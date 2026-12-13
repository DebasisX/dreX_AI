# dreX_AI (DREX v4.0) — The Complete Master Book

> **All 12 Books combined into one authoritative reference:** Theory, End-to-End Execution, C++23 Implementation, 4-Stage Hardware Profiling & Auto-ISA, CPU/GPU/NPU Kernels (including CPU+GPU FlashAttention-2), Platform Optimizations, Parallelization, Loaders & APIs, Extension Standards, Multi-Platform Setup & One-Click Chat/Bench Launchers, Heterogeneous v4.0 Architecture, and Per-Device Weight Packing & Memory Layouts.

## Table of Contents

1. **Book 1: Theory â€” AI, LLMs, Inference & C++23 From Scratch** (docs/BOOK_01_THEORY.md)
2. **Book 2: End-to-End Flow â€” From Disk & Hardware Probe to Token Output** (docs/BOOK_02_END_TO_END_FLOW.md)
3. **Book 3: Implementation & Architecture â€” Codebase & Core Types** (docs/BOOK_03_IMPLEMENTATION.md)
4. **Book 4: Hardware Profiling, Auto-ISA & Compile-Time Specialization** (docs/BOOK_04_HARDWARE_PROFILING.md)
5. **Book 5: Kernels â€” CPU SIMD/AMX, GPU OpenCL/Vulkan/Metal/CUDA & NPU Execution** (docs/BOOK_05_KERNELS.md)
6. **Book 6: Optimization, Execution Paths & Silicon Architectures** (docs/BOOK_06_OPTIMIZATION_AND_ARCHITECTURES.md)
7. **Book 7: Parallelization â€” ThreadPool, P/E Cores, Work-Stealing & NUMA** (docs/BOOK_07_PARALLELIZATION.md)
8. **Book 8: Loaders, APIs & Runtime** (docs/BOOK_08_LOADERS_APIS_RUNTIME.md)
9. **Book 9: Extending `dreX_AI` â€” Kernels, Components, Models & Standards** (docs/BOOK_09_EXTENDING_AND_STANDARDS.md)
10. **Book 10: Complete Setup, Installation, Build & Run Guide** (docs/BOOK_10_SETUP_BUILD_AND_RUN.md)
11. **Book 11: DREX v4.0 â€” Heterogeneous CPU + GPU + NPU Compute Architecture** (docs/BOOK_11_HETEROGENEOUS_V4.md)
12. **Book 12: Weight Packing, Memory Layouts & Zero-Overhead Caching** (docs/BOOK_12_PACKING_AND_MEMORY_LAYOUTS.md)

---

# Book 1: Theory — AI, LLMs, Inference & C++23 From Scratch

Welcome to **Book 1** of the **dreX_AI** complete engineering guide. This book assumes **zero prior knowledge** of Artificial Intelligence, Large Language Models (LLMs), or C++. Every concept is built from first principles and tied directly to the exact files and symbols in `dreX_AI`.

---

## 1. What is an LLM and What is "Inference"?

A **Large Language Model (LLM)** is a mathematical function that takes a sequence of text (your prompt) and predicts the **next piece of text** (a **token**), one token at a time.

- **Training** (done offline on massive GPU clusters) adjusts billions of floating-point numbers called **weights** until the model predicts human language accurately. Those weights are saved to disk as `.gguf` or `.safetensors` files.
- **Inference** is loading those frozen weights and executing the forward pass on your device's CPU (phone, laptop, or server) — **100% offline, zero GPU required**.

### Tokens: How AI Reads Text
Computers operate on integers, not characters. A **Byte-Pair Encoding (BPE) tokenizer** (`android/app/src/main/cpp/bpe_tokenizer.hpp`, `drex::BpeTokenizer`) splits text into sub-word chunks:
- `"Hello, world!"` → `[9707, 11, 1879, 0]`
- Special control tokens wrap chat turns in **ChatML** format (built by `ChatRepository.buildChatMlPrompt` in `android/app/src/main/java/com/drex/ai/data/ChatRepository.kt`):
  ```text
  <|im_start|>user
  Explain quantum entanglement<|im_end|>
  <|im_start|>assistant
  ```
- During streaming generation, `BpeTokenizer::StreamDecoder::push(tokenizer, tok)` buffers incomplete multi-byte UTF-8 sequences (such as emojis) until a complete character is formed, and `drex_jni.cpp`'s `to_jstring()` converts standard UTF-8 to UTF-16 `jchar`s so JNI never aborts on 4-byte UTF-8.

---

## 2. The Two Phases of LLM Inference: Prefill vs. Decode

Every prompt triggers two fundamentally different mathematical regimes:

### Phase 1: Prefill (`DrexRuntime::prefill` in `src/runtime.cpp`)
- You submit $M$ prompt tokens at once (e.g., $M = 128$).
- All $M$ tokens are projected through every layer simultaneously: `[M, K] × [N, K]^T → [M, N]`.
- This is **GEMM (General Matrix-Matrix Multiplication)**.
- **Bottleneck:** **Compute-bound** — each weight read from RAM is reused across all $M$ tokens, so performance is limited by CPU math throughput (GFLOP/s).
- **Metric:** **TTFT (Time To First Token)** in milliseconds, and `prefillTokSec`.

### Phase 2: Decode (`DrexRuntime::decode_next` in `src/runtime.cpp`)
- The model generates **1 token at a time** ($M = 1$).
- Each linear projection multiplies a single vector `[1, K]` by `[N, K]^T`: **GEMV (General Matrix-Vector Multiplication)**.
- **Bottleneck:** **Memory-bandwidth-bound** — every weight in the model must be streamed from DRAM just to process 1 token.
- **Metric:** **ITL (Inter-Token Latency)** in milliseconds (`avgItlMs`, `p50ItlMs`, `p95ItlMs`) and `decodeTokSec` (tok/s).

---

## 3. Inside a Transformer (`Qwen2Model` in `include/drex/models/qwen2.hpp` & `src/models/qwen2.cpp`)

`dreX_AI` implements modern decoder-only Transformers (e.g., Qwen2.5) by composing modular header-only blocks from `include/drex/components/`:

1. **Token Embedding (`embedding.hpp`):** Looks up row `token_id` in the embedding table to produce a vector of size `hidden_size` (e.g., `896` for Qwen2.5-0.5B).
2. **RMSNorm (`rms_norm.hpp`):** Normalizes each token vector by its root-mean-square:
   $$y_i = \frac{x_i}{\sqrt{\frac{1}{d}\sum_{j=0}^{d-1} x_j^2 + \epsilon}} \cdot \gamma_i$$
   This prevents activations from exploding or vanishing across 24+ layers.
3. **Grouped-Query Attention (`gqa_attention.hpp`) + RoPE (`rope.hpp`):**
   - Projects `normed` into Query ($Q$), Key ($K$), and Value ($V$).
   - **RoPE (Rotary Position Embedding)** rotates pairs of elements in $Q$ and $K$ by position-dependent angles ($\theta_i = \text{base}^{-2i/d}$), encoding token order without adding position vectors.
   - **GQA (Grouped-Query Attention):** Multiple $Q$ heads share a single $K/V$ head (e.g., 14 $Q$ heads sharing 2 $KV$ heads), cutting KV-cache memory by $7\times$.
4. **KV Cache (`kv_cache.hpp`, `drex::KVCache`):**
   - Stores past $K$ and $V$ tensors in a contiguous 5D layout: `[batch_size, num_layers, num_kv_heads, max_seq_len, head_dim]`.
   - Because `head_dim` is innermost and `max_seq_len` is contiguous, Flash-GQA decode streams sequentially through cache lines.
5. **SwiGLU Feed-Forward Network (`swiglu_ffn.hpp`):**
   - Computes $\text{down}(\text{SiLU}(\text{gate}(x)) \odot \text{up}(x))$, where $\text{SiLU}(z) = z \cdot \sigma(z)$.
6. **LM Head (`lm_head.hpp`) & Sampling:**
   - Final `RMSNorm` on the last token → projects to `vocab_size` logits (e.g., 151,936) → `SamplingParams` (`temperature`, greedy argmax when `temperature == 0.0f`).

---

## 4. Quantization & Number Formats (`types.hpp`, `quant_weights.hpp`)

- **`f32` (32-bit float):** 4 bytes/weight. Accurate, but $4\times$ too slow for mobile DRAM.
- **`bf16` (`drex::bf16` in `include/drex/core/types.hpp`):** 2 bytes/weight (1 sign, 8 exponent, 7 mantissa bits). `bf16::from_float()` uses round-to-nearest-even (RNE) and `bf16::to_float()` shifts `bits << 16`.
- **`GGUF_Q8_0`:** 32 weights per block: 1 `fp16` scale + 32 `int8` values ($\approx 1.06$ bytes/weight).
- **`GGUF_Q4_0`:** 32 weights per block: 1 `fp16` scale + 16 packed `uint8` bytes ($\approx 0.56$ bytes/weight).
- **`BF16_VNNI2` & `Q8_VNNI4`:** Hardware-reordered layouts for 2-way BF16 and 4-way INT8 dot-product instructions.

---

## 5. The Roofline Model (`planner.hpp`)

`RuntimePlanner::is_compute_bound(M, N, K, is_quant_8_or_4)` in `include/drex/core/planner.hpp` computes:

$$\text{AI} = \frac{2 \cdot M \cdot N \cdot K}{M \cdot K \cdot 2 + N \cdot K \cdot w_{\text{bytes}} + M \cdot N \cdot 2}$$

and compares $\text{AI}$ against `ridge_ai_bf16()` or `ridge_ai_q8()` (where $\text{Ridge Point} = \frac{\text{Peak GFLOP/s}}{\text{DRAM GB/s}}$). This single equation decides whether an operator uses `optimal_gemm_threads` (compute-bound) or `optimal_gemv_threads` (bandwidth-bound).

---

## 6. C++23 Primer for Reading `dreX_AI`

1. **`std::expected<T, Error>` (`Result<T>` / `Status` in `include/drex/core/status.hpp`):** Zero-exception error handling. Functions return `Result<T>`; callers check `if (!res) return std::unexpected(res.error());`.
2. **`std::mdspan` / `mdspan2d<T>` (`include/drex/core/types.hpp`):** Non-owning multi-dimensional view over flat memory.
3. **`aligned_vector<T>` (`include/drex/core/types.hpp`):** `std::vector<T, AlignedAllocator<T, 64>>` aligned to 64-byte cache lines and optionally bound to a NUMA node.
4. **`if constexpr`:** Compile-time branching in `compiled_config.hpp` and `microkernels.hpp` that eliminates dead branches at compile time.
5. **`alignas(64)`:** Prevents false sharing between CPU cores on per-thread atomics (`WorkSlot`, `generation_`, `completed_` in `parallel.hpp`).

---

# Book 2: End-to-End Flow — From Disk & Hardware Probe to Token Output

This book traces the **exact execution path** through `dreX_AI`, naming the exact files, classes, and methods involved at every step.

---

## 1. Stage A: Hardware Probe → `drex_hw_profile.json` → `drex_compiled_config.hpp`

1. **Live Probe (`HardwareProfile::probe_live()` in `src/hw_profile.cpp`):**
   - Reads CPU ISA flags (`CPUID`/`XGETBV` on x86, `getauxval` on ARM64), physical/logical cores, P-core vs E-core topology, L1d/L2/L3 cache sizes, RAM, and NUMA nodes.
   - Calls `compute_roofline_metrics()` to compute `ridge_ai_bf16`, `ridge_ai_q8`, `ridge_batch_bf16`, `ridge_batch_q8`, and `machine_tier`.
2. **Autotuner (`tools/drex_probe.cpp` or `drex::run_device_profiler()` in `android/app/src/main/cpp/hw_profiler_bridge.hpp`):**
   - Sweeps `gemm_mr × gemm_nr`, `k_unroll`, `tile_mc × tile_kc`, `e_to_p_ratio`, `gemv_nr`, `optimal_gemv_threads`, `prefetch_distance_bytes`, `pack_b`, and `pack_vnni`.
   - Saves `drex_hw_profile.json` (`HardwareProfile::save_json()`).
   - On desktop/server builds, `HardwareProfile::emit_compiled_header()` can generate `drex_compiled_config.hpp`, which `include/drex/core/compiled_config.hpp` includes via `__has_include("drex_compiled_config.hpp")`.

---

## 2. Stage B: Runtime Initialization & Model Loading (`src/runtime.cpp`)

1. **`DrexRuntime::DrexRuntime(opts)`:**
   - Calls `register_qwen2_model()` so `ModelRegistry::instance()` knows how to construct `Qwen2Model`.
   - Loads `opts.hw_profile_path` via `HardwareProfile::load_json()` if present, else calls `HardwareProfile::probe_live()`.
   - Resolves `opts_.runtime_quant` (`WeightFormat`), `opts_.pack_b`, and `opts_.max_batch_size`.
   - Constructs `planner_ = std::make_unique<RuntimePlanner>(hw)` and `pool_ = std::make_unique<ThreadPool>(planner_->hw())`.
2. **`DrexRuntime::load_model(model_path)`:**
   - Calls `load_model_impl(model_path)`:
     - If `.gguf`: opens `GgufArchive::open(model_path, opts_.prefetch_mmap)` → `ModelConfig::from_gguf(*garch)` → `ModelRegistry::instance().create_from_gguf(...)`.
     - If directory: checks for `.gguf` + `config.json` or `SafetensorsArchive::open(...)`.
   - Inside `Qwen2Model::load(...)` (`src/models/qwen2.cpp`), weights are converted/packed into `QuantLinearWeight` arenas (`convert_and_pack_weight` in `quant_weights.hpp` / `pack_b.hpp`) and `KVCache` is allocated.

---

## 3. Stage C: Android / JNI Call Flow (`drex_jni.cpp` & `DrexViewModel.kt`)

1. User taps **Send** in `ChatScreen.kt` → `DrexViewModel.sendMessage(userText)` (`DrexViewModel.kt`).
2. `ChatRepository.buildChatMlPrompt(session)` formats the conversation into ChatML.
3. `DrexViewModel` launches a coroutine on `Dispatchers.IO` calling `DrexNativeEngine.nativeGenerateChat(prompt, maxNewTokens, temperature, callback)`.
4. In `android/app/src/main/cpp/drex_jni.cpp`:
   - `engine().tokenizer.encode(prompt)` tokenizes the prompt.
   - If `tokens.size() + 8 >= max_seq_len`, oldest tokens are trimmed.
   - `rt->reset()` clears `KVCache` sequence lengths.
   - `rt->prefill(tokens, sp)` runs Prefill and returns the first token `*first` (timed for `ttftMs`).
   - Loop calls `rt->decode_next(tok, sp)` until `max_new`, `stop_requested`, or `is_stop_token(tok)` / `is_eos(tok)`.
   - `BpeTokenizer::StreamDecoder::push()` decodes each token to UTF-8 and invokes `TokenCallback.onToken(piece)` via `to_jstring()`.
   - Returns JSON with `ttftMs`, `itlMs`, `prefillTokSec`, `decodeTokSec`, `promptTokens`, `generatedTokens`.

---

# Book 3: Implementation & Architecture — Codebase & Core Types

This book documents the internal C++23 architecture of `dreX_AI`, file by file.

---

## 1. Core Primitives (`include/drex/core/`)

### `types.hpp`
- **`struct bf16`:** Exact 2-byte `uint16_t bits` storage (`static_assert(sizeof(bf16) == 2)`). `from_float(float)` implements IEEE-754 round-to-nearest-even (RNE) and canonical qNaN (`0x7FC0U`).
- **`AlignedAllocator<T, Alignment = 64>`:** Allocates 64-byte cache-line-aligned memory via `numa::alloc_on_node()` and frees via `numa::free_on_node()`.
- **`aligned_vector<T>`:** `std::vector<T, AlignedAllocator<T, 64>>` — replaces custom matrix classes.
- **`mdspan1d<T>`, `mdspan2d<T>`, `mdspan3d<T>`, `mdspan4d<T>`, `mdspan2d_strided<T>`:** Uses C++23 `std::mdspan` when `__cpp_lib_mdspan >= 202207L`, or a zero-overhead fallback struct.

### `status.hpp`
- **`enum class ErrorCode`:** `Ok`, `InvalidArgument`, `InvalidDimension`, `IoError`, `ParseError`, `UnsupportedDtype`, `UnsupportedModel`, `OutOfMemory`, `NotInitialized`, `InternalError`.
- **`Result<T>` / `Status`:** `std::expected<T, Error>` and `std::expected<void, Error>`.

### `numa_mem.hpp`
- Provides `numa::alloc_on_node`, `numa::free_on_node`, and `numa::NumaBuffer<T>` with `commit_by_kv_head(...)` for first-touch NUMA page placement.

---

## 2. Components (`include/drex/components/`)

- `model_config.hpp`: `ModelConfig` parsed from `config.json` or GGUF metadata.
- `embedding.hpp`: Token embedding lookup.
- `rms_norm.hpp`: Vectorized RMSNorm.
- `rope.hpp` & `nd_rope.hpp`: 1D and N-dimensional Rotary Position Embeddings.
- `kv_cache.hpp`: `KVCache` with `[batch_size, num_layers, num_kv_heads, max_seq_len, head_dim]` layout, `advance()`, `rewind()`, `reset()`, and `numa_first_touch()`.
- `gqa_attention.hpp`: Grouped-Query Attention with online softmax.
- `swiglu_ffn.hpp`, `gelu_ffn.hpp`, `moe_ffn.hpp`: Feed-forward network variants.
- `lm_head.hpp`: Output vocabulary projection + argmax/temperature sampling.

---

## 3. Models & Runtime (`include/drex/models/`, `include/drex/runtime/`)

- `models/model_base.hpp`: `IModel` abstract interface (`config()`, `reset()`, `prefill()`, `prefill_batch()`, `decode_next()`, `decode_batch()`, `is_eos()`) and `ModelRegistry` singleton.
- `models/qwen2.hpp` & `src/models/qwen2.cpp`: `Qwen2Model` implementation.
- `models/qwen_image.hpp` & `src/models/qwen_image.cpp`: `QwenImagePipeline` for batched diffusion.
- `runtime/runtime.hpp` & `src/runtime.cpp`: `DrexRuntime` managing `HardwareProfile`, `RuntimePlanner`, `ThreadPool`, `IModel`, and optional `draft_model_` for speculative decoding (or `draft_ngram_lookup()` for zero-RAM n-gram drafting).

---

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
On Unified Memory (UMA) devices (Snapdragon 8 Elite, Apple Silicon, Intel iGPU laptops, Raspberry Pi 5), CPU, GPU, and NPU all share the same LPDDR DRAM controller! Running them simultaneously can reduce each unit's effective bandwidth (e.g., from `42 + 60 = 102 GB/s` theoretical down to `72 GB/s` measured aggregate).

DREX measures concurrent subsets $\mathcal{S} \in \{1..7\}$ (bitmask `kMaskCPU | kMaskGPU | kMaskNPU`) by running CPU, GPU, and NPU benchmarks **in parallel** and recording `ContentionEntry` (`cpu_eff_bw_gbps`, `gpu_eff_bw_gbps`, `npu_eff_bw_gbps`, `aggregate_bw_gbps`, `aggregate_gflops`) inside `drex_hw_profile.json`. The `HeterogeneousPlanner` uses these **measured contention-adjusted ceilings** rather than naive isolated sums!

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

1. **`drex_hw_profile.json` (v4 Schema):** Human-readable & machine-loadable JSON containing CPU topology, ISA flags, `best_isa`, tuned tile constants, `accelerators[]` array (every GPU/NPU `AcceleratorProfile`, including `supports_tensor_cores` and `supports_graph_exec`), and `contention_matrix[]`.
2. **`drex_compiled_config.hpp`:** Static CPU `constexpr` constants (`kMr`, `kNr`, `kGemvNr`, `kUnroll`, `kMc`, `kNc`, `kKc`, `kPackB`, `kPackVnni`, `kPrefetchBytes`, `kOptimalGemvThreads`) plus fallback heterogeneous defaults exposed via `compiled_config_json()`.
3. **`drex_compiled_accel_config.hpp` (`emit_compiled_accel_header()`):** Ranks live GPUs by **tier first (`CUDA > discrete !is_uma > UMA`)** before selecting the primary accelerator, and emits static heterogeneous v4.1 `constexpr` constants (`DREX_COMPILED_ACCEL_V41_PRESENT`, `kHasGpuBackend`, `kHasNpuBackend`, `kIsUmaZeroCopy`, `kPreferredGpuBackendName`, `kGpuVramMb`, `kGpuResidentPreferred`, `kGpuHasTensorCores`, `kGpuHasGraphExec`, `kGpuUseImage2d`, `kGpuWgX`, `kGpuWgY`, `kDecodeOptimalMask`, `kPrefillOptimalMask`, `kNpuChunkM`).

---

# Book 5: Kernels — CPU SIMD/AMX, GPU OpenCL/Vulkan/Metal/CUDA & NPU Execution

> **Source Files Covered:**
> - CPU Core: `include/drex/core/gemm.hpp`, `include/drex/core/microkernels.hpp`, `include/drex/core/pack_b.hpp`, `include/drex/core/quant_weights.hpp`, `include/drex/core/simd_ops.hpp`, `include/drex/core/amx_kernels.hpp`
> - GPU Backends: `src/backends/opencl/opencl_backend.cpp`, `src/backends/vulkan/vulkan_backend.cpp`, `src/backends/vulkan/shaders/*.comp`, `src/backends/vulkan/vulkan_spirv.hpp`, `src/backends/metal/metal_backend.mm`, `src/backends/cuda/cuda_backend.cpp`
> - NPU Backends: `src/backends/npu/directml_backend.cpp`, `src/backends/npu/qnn_htp_backend.cpp`, `src/backends/npu/hailo_backend.cpp`
> - Transformer Ops: `include/drex/components/{rms_norm.hpp,rope.hpp,swiglu_ffn.hpp,gqa_attention.hpp,gated_deltanet.hpp,moe_layer.hpp}`

In an LLM or Diffusion Transformer, **90%–98% of all floating-point operations and memory traffic** occur inside linear projections:
$$Y_{[M \times N]} = X_{[M \times K]} \cdot W_{[N \times K]}^T + b_{[N]}$$
DREX v4.0 treats this single equation as a multi-backend, hardware-specialized pipeline where **CPU, GPU, and NPU execute disjoint output row ranges $[r_{\text{begin}}, r_{\text{begin}} + r_{\text{count}})$ concurrently** using the fastest kernel available on each silicon block.

---

## 1. Unified Dispatch Entry Point (`include/drex/core/quant_weights.hpp`)

Every quantized or `BF16` linear projection in `Qwen2Model`, `Qwen3MoE`, `Qwen3.5 Hybrid`, `Qwen2-VL`, and `Qwen-Image-2.1` flows through:
```cpp
drex::ops::linear_quant_bf16_out(Y, X, weight, bias, planner, pool);
```

Inside `linear_quant_bf16_out`, DREX evaluates **four distinct execution tiers**:

1. **Tier 0 — Heterogeneous Multi-Device Hook (`planner.has_hetero_hook()`):**
   - If `DrexRuntime` registered a `HeterogeneousPlanner` + `WeightShardCache` hook (default in v4.0 whenever any GPU or NPU is discovered), control enters `MultiDeviceDispatcher::execute_linear_bf16_out(...)` (`include/drex/hal/dispatcher.hpp`).
   - The Roofline solver evaluates all 7 non-empty subsets of `{CPU, GPU, NPU}` in $O(1)$ time.
   - If the optimal plan is **CPU-only** (e.g., small decode layers where GPU/NPU launch latency $c_d$ exceeds CPU runtime), it immediately falls straight through to Tier 1/2/3 with zero allocation overhead.
   - If the optimal plan splits across GPU and/or NPU, it launches async GPU/NPU tickets on disjoint row ranges `[0 .. npu_rows)`, `[npu_rows .. npu_rows + gpu_rows)`, runs the CPU's disjoint shard `[cpu_begin .. N)` immediately on the local `ThreadPool` (using cached per-shard `Pack-B`/`VNNI` weights!), and then calls `wait()` on each accelerator ticket. If any accelerator returns an error (`DeviceLost`, `UnsupportedDtype`, etc.), the CPU transparently computes the failed shard so inference **never fails or loses accuracy**.
2. **Tier 1 — Decode GEMV (`M == 1`):**
   - Completely memory-bandwidth bound ($\text{AI} \le 2$ FLOP/byte).
   - Dispatches to `optimal_gemv_threads` (capped to avoid cross-cluster cache coherence thrashing) and unrolls `gemv_nr` output rows simultaneously (typically `4` or `8`) so each input activation vector $x_k$ is loaded into registers **once** and reused across `gemv_nr` weight rows.
3. **Tier 2 — 3-Level Cache-Blocked CPU GEMM (`M > 1`):**
   - Compute-bound prefill and batched decode ($B \ge 2$).
   - Tiles the loop nest into `MC × KC` (L2-resident activation panel), `NC × KC` (L3-resident weight panel), and `MR × NR` (register-resident FMA accumulator tile).
   - Uses `BF16_VNNI2` (`vdpbf16ps` / `vbfmmlaq_f32`), `Q8_VNNI4` (`vpdpbusd` / `vdotq_s32` / `vmmlaq_s32`), `AMX` (`_tile_dpbf16ps` / `_tile_dpbssd`), or `Pack-B` contiguous panels when enabled.
4. **Tier 3 — Zero-Copy Direct GGUF Dequant-on-the-Fly Microkernels:**
   - When weights stay untouched in mmap (`Q8_0`, `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`), DREX dequantizes directly inside SIMD registers (`AVX-512`, `AVX2`, `ARM64 NEON/DotProd/I8MM/SVE2`) without ever materializing an unpacked `FP32` or `BF16` matrix in RAM.

---

## 2. CPU SIMD & Matrix Microkernels

### 2.1 Register-Blocked GEMM (`include/drex/core/microkernels.hpp`)
`gemm_nt_micro_f32_bf16<MR, NR, UNROLL, PREFETCH_BYTES>` keeps an entire `MR × NR` tile of `float32` accumulators live in vector registers across the `K` loop:
- **AVX-512 (`zmm0`–`zmm31`, 32 × 512-bit regs):** 16 `f32` lanes per register; supports `MR = 6..16`, `NR = 16..32`.
- **AVX2 (`ymm0`–`ymm15`, 16 × 256-bit regs):** 8 `f32` lanes per register; typically `MR = 6`, `NR = 16` (12 accumulator regs + 4 scratch regs, zero register spills!).
- **ARM64 NEON (`v0`–`v31`, 32 × 128-bit regs):** 4 `f32` lanes per register; `MR = 4..8`, `NR = 8..16` with `vdotq_s32` (DotProd), `vmmlaq_s32` (I8MM 2×8 × 8×2 matrix-multiply-accumulate), and `vbfmmlaq_f32` (BF16).
- **ARM64 SVE / SVE2:** Vector-length-agnostic `svfloat32_t` predicated loops (`svwhilelt_b32`) handling arbitrary tail sizes without scalar cleanup code.

### 2.2 Intel AMX Tile Kernels (`include/drex/core/amx_kernels.hpp`)
On 4th/5th/6th Gen Intel Xeon (`DREX_ISA=amx`), DREX uses the 8 hardware 2D tile registers (`tmm0`–`tmm7`, each 1 KB = `16 × 64` bytes):
- `AMX-BF16`: `_tile_loadd` + `_tile_dpbf16ps` computes `16 × 16` output `f32` tiles from `16 × 32` `bf16` inputs per instruction (1024 FLOPs per cycle per core).
- `AMX-INT8`: `_tile_dpbssd` computes `16 × 16` `int32` tiles from `16 × 64` `int8` inputs (2048 INT8 OPs per cycle per core).

### 2.3 Quantized GGUF Block Layouts Supported Natively (CPU + GPU)

| Format | Block Elements | Bytes / Block | Effective Bits/Weight | Structure |
|---|---:|---:|---:|---|
| `BF16` | 1 | 2 | 16.00 | IEEE bfloat16 (`uint16_t` upper 16 bits of `float32`) |
| `GGUF_Q8_0` | 32 | 34 | 8.50 | `fp16 d` (2B) + `int8 qs[32]` (32B) |
| `GGUF_Q4_0` | 32 | 18 | 4.50 | `fp16 d` (2B) + `uint8 qs[16]` (32 4-bit nibbles, offset `-8`) |
| `GGUF_Q5_0` | 32 | 22 | 5.50 | `fp16 d` (2B) + `uint32 qh` (4B, 5th bit) + `uint8 qs[16]` (offset `-16`) |
| `GGUF_Q4_K` | 256 | 144 | 4.50 | `fp16 d, dmin` (4B) + 6-bit packed `scales[12]` + `uint8 qs[128]` (8 sub-blocks of 32) |
| `GGUF_Q5_K` | 256 | 176 | 5.50 | `fp16 d, dmin` (4B) + `scales[12]` + `uint8 qh[32]` (5th bit) + `uint8 qs[128]` |
| `GGUF_Q6_K` | 256 | 210 | 6.56 | `uint8 ql[128]` + `uint8 qh[64]` + `int8 scales[16]` + `fp16 d` (2B at offset 208) |

> **CPU AVX2-VNNI4 Fast Paths (`quant_weights.hpp`):** In addition to `Q4_0`, `Q8_0`, and packed `Q8_VNNI4`, DREX v4.1 includes `dpbusd256_u8s8` 4-row + 1-row kernels (`dot4_q5_0_act_q8`, `dot4_q4_k_act_q8`, `dot4_q6_k_act_q8`, plus `dot1_*` tails) so `GGUF_Q5_0`, `GGUF_Q4_K`, and `GGUF_Q6_K` stream directly through AVX-VNNI integer dot units (`max_rel = 0.0067–0.0106`).

---

## 3. GPU Compute Kernels (Mobile & Desktop)

### 3.1 OpenCL Backend (`src/backends/opencl/opencl_backend.cpp`)
Loaded dynamically via `OpenCL.dll` / `libOpenCL.so` (zero SDK required). Compiles embedded OpenCL C kernels once and caches the driver-compiled machine binary (`CL_PROGRAM_BINARIES`) on disk keyed by `(device_name, driver_version, source_length)` for near-instant subsequent startups.

**Embedded Kernels (10 total):**
1. **`drex_nop` & `drex_bw_stream`:** Measure true command-queue launch latency (µs) and cold-DRAM / VRAM `float4` streaming bandwidth (GB/s).
2. **`drex_gemm_bf16`:** Coalesced global-buffer `BF16` GEMM baseline.
3. **`drex_gemm_bf16_tiled`:** **16×16×16 `__local` shared-memory tiled GEMM** (`__local float As[16][16], Bs[16][16]`). Loads each input/weight tile once from DRAM into on-chip local memory, cutting global memory traffic by **16×** during prefill ($M \ge 16$).
4. **`drex_gemm_bf16_img`:** **Adreno / Intel `image2d_t` texture-cache GEMM** (`read_imageui` with `CL_RGBA` + `CL_UNSIGNED_INT16` = 4 `bf16` weights per 64-bit texel read). Routes weight streaming through the GPU's dedicated read-only L1 texture cache (`TP` on Qualcomm Adreno 830 / sampler cache on Intel Iris Xe), achieving **184.4 GF/s** live on Iris Xe!
5. **`drex_gemv_bf16_wg`, `drex_gemv_q8_0_wg`, `drex_gemv_q4_0_wg`:** **64-thread workgroup-reduced Decode GEMV** (`M == 1`). Each workgroup of 64 threads cooperates on a single output row `n`, striding across `K` by 64 (or blocks by 64) for coalesced 128-byte memory transactions, followed by a 6-step `__local float smem[64]` parallel tree reduction (`32 → 16 → 8 → 4 → 2 → 1`). Automatically dispatched whenever `desc.M == 1`!
6. **`drex_gemm_q8_0`, `drex_gemm_q4_0`, `drex_gemm_q4_k`, `drex_gemm_q5_k`, `drex_gemm_q6_k`:** Direct dequant-in-register GPU kernels for **all 6 GGUF weight formats**, verified **bit-exact (`max_err = 0`)** against CPU reference kernels.

**Autotuned Kernel Selection (`profile_device()`):**
During hardware profiling, `OpenCLBackend` benchmarks `drex_gemm_bf16`, `drex_gemm_bf16_tiled`, and `drex_gemm_bf16_img` across workgroup sizes (`8×8`, `16×16`, `32×8`) and automatically locks onto the empirically fastest path (`use_image2d_` vs `use_tiled_`).

### 3.2 Vulkan Compute Backend (`src/backends/vulkan/`)
Loaded dynamically via `vulkan-1.dll` / `libvulkan.so` (universal across Android Mali/Adreno/Xclipse, Raspberry Pi 4/5 Mesa `v3dv`, Windows, and Linux). All 9 GLSL 450 shaders in `src/backends/vulkan/shaders/` are AOT-compiled with `glslc -O` into `src/backends/vulkan/vulkan_spirv.hpp` (zero runtime GLSL compiler dependency!):

| Shader File | Pipeline Handle | Workgroup | Purpose & Dispatch Rule |
|---|---|---|---|
| `drex_nop.comp` | `pipe_nop_` | `1×1×1` | Dispatch & queue fence latency probe |
| `drex_bw_stream.comp` | `pipe_bw_` | `256×1×1` | `uvec4` streaming memory bandwidth probe |
| `drex_gemm_bf16.comp` | `pipe_bf16_` | `16×16×1` | **16×16 `shared` memory tiled `BF16` GEMM** (`M > 1`) |
| `drex_gemv_bf16.comp` | `pipe_gemv_bf16_` | `64×1×1` | **64-thread `shared` tree-reduced Decode GEMV** (`M == 1`, dispatches `(N_slice, 1, 1)`) |
| `drex_gemm_q8_0.comp` | `pipe_q8_` | `16×16×1` | Direct `GGUF_Q8_0` (`34B/32`) dequant GEMM |
| `drex_gemm_q4_0.comp` | `pipe_q4_` | `16×16×1` | Direct `GGUF_Q4_0` (`18B/32`) dequant GEMM |
| `drex_gemm_q4_k.comp` | `pipe_q4k_` | `16×16×1` | Direct `GGUF_Q4_K` (`144B/256`) dequant GEMM |
| `drex_gemm_q5_k.comp` | `pipe_q5k_` | `16×16×1` | Direct `GGUF_Q5_K` (`176B/256`) dequant GEMM |
| `drex_gemm_q6_k.comp` | `pipe_q6k_` | `16×16×1` | Direct `GGUF_Q6_K` (`210B/256`) dequant GEMM |
| `drex_flash_gqa_bf16.comp` | `pipe_flash_gqa_` | `64×1×1` | **GPU FlashAttention-2** (`B_c = 32` tiled causal GQA, `head_dim <= 256`, zero $O(S^2)$ matrix) |

> Upgrading `drex_gemm_bf16.comp` to 16×16 `shared` tiling more than doubled live Vulkan throughput on Intel Iris Xe (from ~50 GF/s to **132.4 GF/s**) with **`max_err = 0`** across GEMM, Decode GEMV, and all 3 K-quant shaders!

### 3.3 Apple Metal Backend (`src/backends/metal/metal_backend.mm`)
Compiled on macOS/iOS with `-framework Metal -framework Foundation`:
- Uses `MTLResourceStorageModeShared` so Apple Silicon's Unified Memory Architecture (M1/M2/M3/M4) shares physical pages between CPU and GPU with **zero H2D/D2H copies**.
- Compiles MSL kernels (`drex_gemm_bf16`, `drex_gemm_q8_0`, `drex_gemm_q4_0`, `drex_nop`, `drex_bw_stream`) and dispatches asynchronously via `MTLCommandBuffer` (`[cmd commit]` in `launch_linear_async`, `[cmd waitUntilCompleted]` in `wait`).

### 3.4 NVIDIA CUDA Backend (`src/backends/cuda/cuda_backend.cpp`)
Loaded dynamically via `nvcuda.dll` / `libcuda.so.1` + NVRTC (`nvrtc64_120_0.dll` / `libnvrtc.so`, zero compile-time CUDA SDK headers required):
- **PTX Compilation (`compute_89` / SM 80+ / Blackwell SM 120):** Embedded CUDA C++ kernels compile at runtime to PTX for all supported compute capabilities, driving a dedicated `CUstream` asynchronously (`cuMemcpyHtoDAsync`, `cuLaunchKernel`, `cuMemcpyDtoHAsync`, `cuStreamSynchronize`).
- **Tensor Core Prefill GEMMs (`M >= 8`, `__CUDA_ARCH__ >= 800`):** `drex_tc_gemm_bf16`, `drex_tc_gemm_q8_0`, `drex_tc_gemm_q4_0`, `drex_tc_gemm_q5_0`, `drex_tc_gemm_q4_k`, and `drex_tc_gemm_q6_k` execute `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` directly on Ampere/Ada/Blackwell Tensor Cores (`32×36`-padded shared-memory tiles with on-the-fly dequantization in shared memory). Achieves **`2,247.26 GF/s`** live on RTX 5050 Laptop GPU (`2,173.66 tok/s` prefill on `Qwen2.5-0.5B Q4_K_M`).
- **Coalesced `dp4a` Decode GEMVs (`M <= 4`):** `drex_quantize_x_q8_1` quantizes input activations into `Q8_1` (`40B/32` with precomputed sum compensation), then dispatches warp-cooperative `dp4a.s32.s32` kernels (`drex_gemv_q8_0_dp4a`, `drex_gemv_q4_0_dp4a`, `drex_gemv_q5_0_dp4a`, `drex_gemv_q4_k_dp4a`, `drex_gemv_q6_k_dp4a`) — live verified against CPU reference (`max_rel = 0.00181–0.00699`).
- **Zero-Host-Sync GPU-Resident Transformer + CUDA Graphs (`CudaResidentTransformer`):** For models fitting in VRAM, all transformer weights and BF16 KV caches stay resident on device and execute end-to-end without returning to host between layers (`drex_rmsnorm_bf16`, `drex_fused_res_rmsnorm_bf16`, `drex_residual_add_bf16`, `drex_rope_kv_scatter_bf16`, `drex_flash_gqa_resident_bf16`, `drex_swiglu_inplace_bf16`, `drex_gather_last_rows_bf16`, `drex_argmax_stage1_bf16`, `drex_argmax_stage2`, `drex_bf16_to_f32`), capturing `M=1` decode via `cuStreamBeginCapture_v2` / `cuGraphInstantiate_v2` / `cuGraphLaunch` (**`3.60 ms` p50 / `3.33 ms` min ITL**).

---

## 4. NPU Accelerator Backends

### 4.1 Windows DirectML Backend (`src/backends/npu/directml_backend.cpp`)
Loaded dynamically via `d3d12.dll` + `dxgi.dll` + `DirectML.dll` (zero Windows SDK / DirectML NuGet required at runtime):
- Enumerates both **MCDM Compute-Only NPUs** (Intel Core Ultra AI Boost, Qualcomm Snapdragon X Elite Hexagon, AMD Ryzen AI XDNA — via `DXCore` / `DXGI` adapter discovery) and **D3D12 hardware GPUs**.
- Packs `BF16` weights once into **IEEE `FP16` (`DML_TENSOR_DATA_TYPE_FLOAT16`)** inside `upload_weight_shard()` (`cached_shard->is_fp16 = true`).
- Compiles a persistent **`DML_OPERATOR_GEMM`** (`TransB = DML_MATRIX_TRANSFORM_TRANSPOSE`) with `DML_EXECUTION_FLAG_ALLOW_HALF_PRECISION_COMPUTATION`, executes asynchronously on a `D3D12_COMMAND_LIST_TYPE_COMPUTE` queue, and synchronizes via `ID3D12Fence` (`max_err = 0.00195` live verified on Windows).

### 4.2 Qualcomm Hexagon HTP NPU (`src/backends/npu/qnn_htp_backend.cpp`)
- Detects Snapdragon 8 Elite (Hexagon HTP **v79**, 8 MB VTCM, 75 TOPS INT4 / 45 TOPS INT8), 8 Gen 3 (**v75**), and 8 Gen 2 (**v73**) via Android `ro.soc.model` / `/sys/devices/soc0/soc_id` and `libcdsprpc.so`.
- Official `com.qualcomm.qti:qnn-runtime:2.53.0` AAR is bundled directly inside `dreX_AI.apk`, shipping `libQnnHtp.so`, `libQnnHtpPrepare.so`, `libQnnHtpV79Skel.so`/`Stub.so`, and setting `ADSP_LIBRARY_PATH` in `MainActivity.kt`.
- Under `#if defined(DREX_HAS_QNN_SDK)` (activated by passing `-DDREX_QNN_SDK_ROOT=<path-to-qairt>` to CMake/Gradle), wires full QNN Graph execution: `QnnBackend_create` → `QnnDevice_create` → `QnnContext_create` → `QnnGraph_create` → W8A16 static weight quantization → `QnnGraph_addNode("MatMul", transpose_in1=1)` → `QnnGraph_finalize` → `QnnGraph_execute`. Without QAIRT headers, safely validates `libQnnHtp.so` + `QnnInterface_getProviders` and falls back cleanly to CPU+Adreno GPU.

### 4.3 Hailo-8 / Hailo-8L / Hailo-10H NPU (`src/backends/npu/hailo_backend.cpp`)
- Built for **Raspberry Pi 5 + AI HAT+ (Hailo-8L 13 TOPS / Hailo-8 26 TOPS)**, **AI HAT+ 2 (Hailo-10H 40 TOPS GenAI NPU)**, and Linux/Windows PCIe Hailo cards.
- **Native HailoRT Mode (`DREX_HAS_HAILORT=1`):** Auto-detected by `CMakeLists.txt` when `sudo apt install hailo-all` is present. Uses `hailort::VDevice::create()`, loads precompiled `.hef` linear tiles from `DREX_HAILO_HEF_DIR` (`linear_<N_slice>x<K>.hef` or `linear_<M>x<N_slice>x<K>.hef`), configures `HAILO_FORMAT_TYPE_FLOAT32` input/output bindings, and dispatches **`ConfiguredInferModel::run_async()`** asynchronously over PCIe DMA.
- **Zero-Dependency Portable Mode:** Dynamically probes `libhailort.so` / `hailort.dll` and `/dev/hailo*` PCIe sysfs (`device`, `current_link_speed`, `current_link_width`) so `drex_probe` accurately models PCIe Gen2/Gen3 DMA bandwidth even without SDK headers.

---

## 5. Transformer & Attention Kernels (`include/drex/components/` & `simd_ops.hpp`)

- **Fused Residual + RMSNorm (`rms_norm.hpp`):** Single-pass residual add + vectorized `f32` sum-of-squares + fast `rsqrt` + `bf16` gamma multiply (halves activation DRAM traffic vs two separate passes).
- **Rotary Position Embeddings (`rope.hpp`):** Precomputed `cos`/`sin` tables for 1D RoPE (LLMs), 2D Vision RoPE (ViT), and 3D M-RoPE (Qwen2-VL / Qwen2.5-VL multimodal temporal+height+width positions).
- **Fused Gate + Up + SwiGLU (`swiglu_ffn.hpp`):** Vectorized `silu(gate) * up` using polynomial `expf` approximation inside SIMD registers.
- **FlashAttention-2 Block-Tiled Online-Softmax GQA (`kernels.hpp` + GPU OpenCL/Vulkan/CUDA/Metal):**
  - **CPU (`drex::ops::flash_gqa_bf16`):** Tiles the KV sequence into blocks of `B_c = 32` tokens, computing 32 Q·K dot products with `t + 2` software prefetching, rescaling the output accumulator **once per 32 tokens** (32× fewer rescales), and running vectorized `fast_exp` + `axpy_f32_bf16` across **AVX-512, AVX2, and ARM64 NEON** (also vectorizing `add_inplace_bf16`, `gelu_tanh_inplace_bf16`, and `apply_rope_half_split_bf16` on ARM64 NEON).
  - **GPU (`execute_flash_gqa` across OpenCL, Vulkan SPIR-V, CUDA NVRTC, and Apple Metal MSL):** 64-thread workgroup per `(head, qi)` with `B_c = 32` shared-memory online-softmax tiling (`head_dim <= 256`, zero $O(S^2)$ matrix). Roofline-guarded via `RuntimePlanner::set_flash_gqa_hook` (`flops >= 3e7`) so short contexts stay zero-overhead on CPU while long contexts offload automatically to the fastest GPU (live verified at `max_err = 4.77e-7` on both OpenCL and Vulkan).
- **Gated DeltaNet (`gated_deltanet.hpp`):** Recurrent linear-attention state update for Qwen3.5 / 3.6 / 3.8 3:1 hybrid layers ($O(1)$ per-token memory regardless of context length).
- **MoE Router & Packed 3D Experts (`moe_layer.hpp`):** Top-$K$ softmax gating + sparse expert dispatch + shared expert fusion for Qwen3-MoE.

---

# Book 6: Optimization, Execution Paths & Silicon Architectures

> **Source Files Covered:**
> - Planner & Dispatch: `include/drex/hal/hetero_planner.hpp`, `include/drex/hal/dispatcher.hpp`, `include/drex/core/planner.hpp`, `src/runtime.cpp`
> - Threading & Affinity: `include/drex/core/parallel.hpp`, `src/parallel.cpp`
> - Platform Builds: `CMakeLists.txt`, `android/app/src/main/cpp/CMakeLists.txt`, `android/app/build.gradle.kts`, `android/app/src/main/java/com/drex/ai/MainActivity.kt`

This book explains **every execution path** inside DREX v4.1 and how each hardware platform — **Windows Laptops**, **macOS Apple Silicon**, **Android Flagships (Snapdragon 8 Elite)**, **Raspberry Pi 4/5 + Hailo AI HAT+**, and **x86/ARM Servers** — is optimized down to the silicon level.

---

## 1. End-to-End Execution & Capacity-Tiered Placement Decision Tree

Before launching individual ops, **DREX v4.1** solves model-level memory placement (`HeterogeneousPlanner::plan_model_placement()`): if the model + KV cache + workspace fit in GPU VRAM (`kGpuResidentPreferred`), the entire forward pass runs **GPU-resident** with zero per-op host syncs; if larger than VRAM, layers cascade **`GPU -> NPU -> CPU`** (`TieredGpuNpuCpu`), and CPU/multi-device linear ops follow the $O(1)$ roofline dispatch below:

```mermaid
flowchart TD
    ModelLoad["Model Load (Qwen2Model)"] --> PlanModel["HeterogeneousPlanner::plan_model_placement()"]
    PlanModel -->|Fits in VRAM| ResGpu["PlacementMode::GpuResidentFull\nUpload weights + KV cache once;\nCUDA Graph M=1 decode + Tensor Core prefill"]
    PlanModel -->|Exceeds VRAM| Cascade["PlacementMode::TieredGpuNpuCpu\nFill GPU VRAM -> Overflow NPU -> Remainder CPU"]
    Cascade --> Start["linear_quant_bf16_out(Y, X, W, bias, M, N, K, fmt)"]
    PlanModel -->|CPU Only| Start
    Start --> CheckHook{"Heterogeneous hook active & GPU or NPU available?"}
    CheckHook -- No --> CpuOnly["CPU-Only Fast Path"]
    CheckHook -- Yes --> Roofline["HeterogeneousPlanner::plan_linear(M, N, K, fmt)\n(Evaluates all 7 subsets S in O(1))"]
    Roofline --> SmallGuard{"Tiny op / launch latency c_d > T_CPU\nor thermal headroom critical?"}
    SmallGuard -- Yes --> CpuOnly
    SmallGuard -- No --> Split["Disjoint N-row Split:\nNPU: [0 .. npu_rows)\nGPU: [npu_rows .. npu_rows+gpu_rows)\nCPU: [cpu_begin .. N)"]
    Split --> LaunchNpu["1. Launch NPU async (QNN HTP / DirectML / Hailo)"]
    LaunchNpu --> LaunchGpu["2. Launch GPU async (CUDA / Metal / OpenCL / Vulkan)"]
    LaunchGpu --> RunCpu["3. Execute CPU shard concurrently\n(using cached Pack-B/VNNI shard)"]
    RunCpu --> WaitAll["4. Wait on GPU & NPU tickets"]
    WaitAll --> Fault{"Any accelerator fault / unsupported fmt?"}
    Fault -- No --> Done["Return Y (all N columns complete!)"]
    Fault -- Yes --> Fallback["CPU computes failed row range seamlessly"] --> Done

    CpuOnly --> CheckM{"M == 1 (Decode)?"}
    CheckM -- Yes --> Gemv["CPU GEMV Path\n(optimal_gemv_threads, gemv_nr row unroll,\ndirect quant / AVX2-VNNI4 / Pack-B)"] --> Done
    CheckM -- No --> Gemm["CPU 3-Level Tiled GEMM\n(MCxKC L2, NCxKC L3, MRxNR regs,\nAMX / VNNI2 / VNNI4 / Pack-B)"] --> Done
```

### Why Disjoint N-Row Sharding?
Because $Y_{m, n} = \sum_{k=0}^{K-1} X_{m, k} W_{n, k} + b_n$ is completely independent across output rows $n \in [0, N)$:
- **Zero inter-device reduction!** NPU writes columns `[0, npu_rows)`, GPU writes `[npu_rows, npu_rows + gpu_rows)`, and CPU writes `[cpu_begin, N)`.
- **Zero memory races or atomic locks!** Each device reads the same read-only input activation `X[M, K]` and writes non-overlapping output columns of `Y[M, N]`.
- **16-row alignment:** Shard boundaries are rounded to multiples of 16 rows so SIMD register tiles (`NR = 8/16`), GPU `16×16` workgroups, and NPU tile sizes align cleanly with zero unaligned edge penalties.

---

## 2. Platform-by-Platform Silicon Optimization Guide

### 2.1 Windows Laptops (Intel Core / Core Ultra, AMD Ryzen AI, NVIDIA/Intel/AMD GPUs)
- **CPU:** Auto-ISA selects `avx512_vnni` / `avx2_vnni` / `avx2` / `amd` automatically from `drex_hw_profile.json`. Hybrid P-core / E-core thread weighting (`ThreadPool`) gives P-cores proportionally larger chunks (`weight = 2` vs `1`) so E-cores never stall the barrier.
- **GPU (Tier-First Selection: Discrete CUDA > Intel/AMD Vulkan/OpenCL):**
  - **NVIDIA Laptop GPU (`CudaBackend`):** Ranked first in `emit_compiled_accel_header()`. When a model fits in VRAM (e.g., `Qwen2.5-0.5B Q4_K_M` ~392 MB decode weights in RTX 5050's 8,150 MB VRAM), `CudaResidentTransformer` keeps all weights and KV caches resident on device — running `mma.sync` Tensor Cores for prefill (**2,173.66 tok/s**, **20.70 ms TTFT**), `dp4a` GEMV for decode, and **CUDA Graphs** to eliminate per-op host sync bottlenecks (**3.60 ms p50 ITL**, **255.93 tok/s** CLI / **288–323 tok/s** `bench.bat` `B=1` / **686–725 tok/s** `B=4`).
  - **Intel Iris Xe / Arc / AMD Radeon:** `OpenCLBackend` (`image2d_t` L1 texture cache + 64-thread Decode GEMV + `Q4_K`/`Q5_K`/`Q6_K`) competes head-to-head against `VulkanBackend` (16×16 `shared` tiled SPIR-V + 64-thread GEMV + K-quants) during `drex_probe`, and `BackendRegistry::set_preferred_backend` locks in whichever measures faster!
- **Windows Copilot+ NPU (`DirectMLBackend`):**
  - Discovers MCDM Compute-Only NPUs (Intel AI Boost, Snapdragon X Elite, AMD XDNA) via `DXGI` / `D3D12` + `DirectML.dll`, packs weights once to `FP16`, and executes `DML_OPERATOR_GEMM` asynchronously on a compute queue.

### 2.2 macOS Apple Silicon (M1 / M2 / M3 / M4)
- **CPU:** Auto-ISA selects `neon_i8mm` (`-march=armv8.6-a+dotprod+i8mm+bf16`), activating hardware `smmla` (INT8 matrix multiply) and `bfmmla` (BF16 matrix multiply) on Firestorm/Avalanche/Everest P-cores.
- **GPU (`MetalBackend`):** Uses `MTLResourceStorageModeShared` directly over Apple's high-bandwidth Unified Memory (100–546 GB/s!), eliminating H2D/D2H transfers completely. Dispatches MSL `BF16` / `Q8_0` / `Q4_0` compute pipelines asynchronously via `MTLCommandBuffer`.

### 2.3 Android Flagships (Samsung Galaxy S25 Ultra — Snapdragon 8 Elite, Mali, Xclipse)
Mobile SoCs require extreme care around **heterogeneous clusters, thermal throttling, packaging, and GPU/DSP driver loading**:
1. **CPU (Oryon Gen2 2× Prime + 6× Performance):**
   - Compiled with `-O3 -ffast-math -fno-math-errno -funroll-loops -fomit-frame-pointer -DNDEBUG -march=armv8.6-a+dotprod+i8mm+bf16` (`android/app/src/main/cpp/CMakeLists.txt`).
   - **Prime Core Recovery:** Fixed Qualcomm `core_id == 0` collision bug in `src/hw_profile.cpp` so all 8 cores (including both 4.32 GHz Prime cores!) are discovered and scheduled.
   - **Caller-Thread Affinity Pinning (`src/parallel.cpp`):** `thread_local` pinning keeps the JNI caller thread on `workers_[0]` (Prime Core 0) so the main dispatch thread never bounces onto slower cores.
   - **Android Spin-Then-Park (`no_sleep = false` forced on `__ANDROID__`):** Spins for `kSpinIterations = 40000` (~100 µs) during active token generation for instant barrier wakeup, then parks cleanly on a condition variable at **0% CPU** between user messages so the phone stays cool and never hits thermal throttling!
2. **Adreno 830 / Mali / Xclipse GPU:**
   - `AndroidManifest.xml` declares `<uses-native-library>` (`required="false"`) for `libOpenCL.so`, `libOpenCL-pixel.so`, and `libcdsprpc.so` so Android 12+ linker namespaces allow dynamic loading.
   - On Adreno 830, `OpenCLBackend` unlocks `image2d_t` L1 texture-cache streaming + 64-thread Decode GEMV + `Q4_K`/`Q5_K`/`Q6_K`. On Mali / Xclipse / Pixel devices without OpenCL, `VulkanBackend` automatically takes over with 16×16 shared-memory tiled SPIR-V + 64-thread Decode GEMV + `Q4_K`/`Q5_K`/`Q6_K`.
3. **Hexagon HTP v79 NPU (8 MB VTCM):**
   - Official `com.qualcomm.qti:qnn-runtime:2.53.0` AAR is packaged in `dreX_AI.apk` with `useLegacyPackaging = true` so uncompressed `.so` files (including `libQnnHtpV79Skel.so`) extract cleanly to `applicationInfo.nativeLibraryDir`, and `MainActivity.kt` sets `ADSP_LIBRARY_PATH` before loading JNI so FastRPC finds the Hexagon DSP skeleton.
4. **Closed-Loop Thermal Protection:**
   - `MainActivity.kt` / `PeakModeViewModel` forwards `PowerManager.getThermalHeadroom(10)` into `HeterogeneousPlanner::set_thermal_headroom()`. As headroom approaches `1.0` (throttling threshold), DREX smoothly derates GPU/NPU share to prevent sudden FPS/tok/s cliffs.

### 2.4 Raspberry Pi 4, Raspberry Pi 5 & Hailo AI HAT+ (ARM64 SBCs)
- **Zero-Flag Auto-ISA:** Running `./build.sh` automatically compiles:
  - **Raspberry Pi 5 (4× Cortex-A76):** `neon_dotprod` (`-march=armv8.2-a+dotprod+fp16`)
  - **Raspberry Pi 4 (4× Cortex-A72):** `neon` (`-march=armv8-a`)
- **Broadcom VideoCore VI / VII GPU:** Automatically discovered through Raspberry Pi OS's Mesa `v3dv` Vulkan Compute driver (`libvulkan.so.1`) with our 16×16 tiled GEMM, 64-thread Decode GEMV, and K-quant SPIR-V shaders.
- **Hailo-8 (26 TOPS) / Hailo-8L (13 TOPS AI HAT+) / Hailo-10H (40 TOPS AI HAT+ 2):**
  - Auto-detected in `CMakeLists.txt` when `sudo apt install hailo-all` is installed (`DREX_HAS_HAILORT=1`).
  - Transfer-Aware Roofline models Pi 5's PCIe Gen3 x1 link (`~0.85 GB/s`, `180 µs` launch latency): tiny decode (`M = 1`) stays on Cortex-A76 CPU (avoiding PCIe tax), while compute-bound prefill (`M = 64, N = 2048, K = 1024`) automatically achieves a **3-way split (NPU 1168 rows + VideoCore VII GPU 336 rows + Cortex-A76 CPU 544 rows → 3.72× estimated speedup)**!

### 2.5 x86_64 & ARM64 Servers
- **CPU ISAs:** Intel AMX (`_tile_dpbf16ps` / `_tile_dpbssd`), AVX-512 BF16/VNNI, AMD Zen 4/5 AVX-512, ARMv9 SVE2 (`-march=armv9-a+sve2+bf16+i8mm`).
- **NUMA Awareness (`DREX_HAS_LIBNUMA`):** Multi-socket Linux servers bind weight slices (`row-mbind`) and `KVCache` pages (`commit_by_kv_head`) to local NUMA nodes via `NumaBuffer` deferred commit, preventing cross-socket UPI/Infinity Fabric stalls.
- **Zero-Sleep Server ThreadPool (`DREX_NO_SLEEP=1`):** Keeps worker threads spinning continuously for sub-microsecond barrier latency in dedicated server deployments.
- **Discrete GPUs:** `CudaBackend` (NVIDIA) and `OpenCLBackend` / `VulkanBackend` with PCIe H2D/D2H bandwidth accounted for in the Roofline cost model.

---

# Book 7: Parallelization — ThreadPool, P/E Cores, Work-Stealing & NUMA

This book documents `include/drex/core/parallel.hpp` and `src/parallel.cpp`.

---

## 1. Persistent Worker Team & Caller Pinning

- `ThreadPool::ThreadPool(const HardwareProfile& hw)` spawns `workers_.size() - 1` persistent `std::thread`s (`threads_`) once at runtime initialization.
- `workers_` is sorted via `std::stable_sort`: `CoreKind::Performance` first, then descending `speed_weight`, then `numa_node`, then `os_cpu_id`.
- `ThreadPool::pin_current_thread(os_cpu_id, processor_group)` binds each worker to its physical core (`SetThreadGroupAffinity` on Windows, `sched_setaffinity` on Android, `pthread_setaffinity_np` on Linux).
- In `ThreadPool::dispatch_team(active_threads, fn, ctx)`, a `thread_local std::uint64_t tls_pinned_pool_id` ensures that **any** calling thread (such as Kotlin `Dispatchers.IO` threads) is pinned to `workers_[0]` (the fastest Prime/P-core) on first use.

---

## 2. P/E-Weighted Partitioning & Work-Stealing (`parallel_for_stealing`)

- `parallel_for` and `parallel_for_static` partition `[0, total_items)` into `total_blocks = (total_items + grain - 1) / grain`.
- Each worker receives a `WorkSlot { alignas(64) std::atomic<std::size_t> next; std::size_t end; }` sized proportionally to `workers_[wid].speed_weight` (`e_to_p_ratio` for E-cores).
- When a worker finishes its own `WorkSlot`, it scans peer slots and steals half of the remaining blocks from the busiest worker.

---

## 3. Lock-Free Generation Barrier & Spin-Then-Park

- `dispatch_team` increments `generation_` (`std::memory_order_seq_cst`), wakes `sleep_cv_` only if `parked_count_ > 0`, runs `fn(ctx, 0)` inline, and spins on `completed_ < active_threads - 1` with `DREX_CPU_PAUSE()` (`_mm_pause()` on x86, `yield` on ARM64).
- In `worker_loop`:
  - If `no_sleep_ == true`: spins indefinitely on `generation_`.
  - If `no_sleep_ == false` (forced on `__ANDROID__`): spins for `kSpinIterations` (`40000` on Android, `12000` elsewhere) and then parks on `sleep_cv_`.

---

# Book 8: Loaders, APIs & Runtime

This book documents `include/drex/loader/`, `include/drex/runtime/`, and `android/app/src/`.

---

## 1. Zero-Copy Loaders (`include/drex/loader/`)

- **`mmap_file.hpp` (`MmapFile`):** Maps `.gguf` and `.safetensors` files directly into virtual memory (`mmap` on POSIX, `CreateFileMapping` + `MapViewOfFile` on Windows) with optional `prefetch_mmap` (`madvise(MADV_WILLNEED)`).
- **`gguf.hpp` (`GgufArchive`):** Parses GGUF v2/v3 headers, metadata key-value pairs (tokenizer vocab, merges, BOS/EOS, RoPE parameters), and tensor descriptors.
- **`safetensors.hpp` (`SafetensorsArchive`) & `json_lite.hpp`:** Parses HuggingFace `.safetensors` JSON headers and `config.json`.

---

## 2. `DrexRuntime` (`include/drex/runtime/runtime.hpp` & `src/runtime.cpp`)

- `load_model(path)` / `load_draft_model(path)`
- `prefill(tokens, sampling)` / `prefill_batch(sequences, sampling)`
- `decode_next(token_id, sampling)` / `decode_batch(tokens, sampling)`
- `generate(...)` / `generate_batch(...)` / `generate_speculative(...)` (with `draft_ngram_lookup()` for zero-RAM n-gram prompt-lookup drafting).

---

## 3. C ABI (`include/drex/runtime/c_api.h`)

Exports `drex_create`, `drex_create_ex`, `drex_destroy`, `drex_load_model`, `drex_prefill`, `drex_decode_next`, `drex_prefill_batch`, `drex_decode_batch`, `drex_generate_batch`, `drex_reset`, `drex_is_eos`, `drex_get_stats`, `drex_get_compiled_config`, and `drex_last_error`, plus `drex_image_*` for `QwenImagePipeline`.

---

## 4. Android App & JNI (`android/app/src/main/`)

- `cpp/drex_jni.cpp`: Implements `nativeGetDeviceInfo`, `nativeReadProfile`, `nativeRunProfiler`, `nativeLoadModel`, `nativeUnloadModel`, `nativeStopGeneration`, `nativeGenerateChat`, and `nativeRunBenchmark`.
- `java/com/drex/ai/MainActivity.kt` & `ui/screens/ChatScreen.kt`: Edge-to-edge Jetpack Compose UI with `.consumeWindowInsets(padding)` and `.imePadding()` so the chat composer rises cleanly above the soft keyboard.
- `java/com/drex/ai/data/HuggingFaceClient.kt`: Streams GGUF downloads to `<filename>.part` in `modelsDir` via OkHttp.

---

# Book 9: Extending `dreX_AI` — Kernels, Components, Models & Standards

This book documents the engineering standards and exact steps to extend `dreX_AI`.

---

## 1. Engineering Standards

1. **Error Handling:** Return `Result<T>` or `Status` (`include/drex/core/status.hpp`). Never throw exceptions in inference hot paths.
2. **Memory:** Use `aligned_vector<T>` (`64`-byte aligned) and `mdspan2d<T>` views (`include/drex/core/types.hpp`). Pre-allocate all per-token scratchpads during model load; perform **zero heap allocations** during `prefill()` / `decode_next()`.
3. **Cache-Line Discipline:** Annotate per-thread atomics with `alignas(64)` to prevent false sharing.
4. **Portability:** Guard ISA-specific intrinsics (`__AVX512F__`, `__ARM_FEATURE_MATMUL_INT8`, `__ARM_FEATURE_SVE`) with `#if defined(...)` and always provide a portable fallback.

---

## 2. Adding a New Kernel

1. Implement the microkernel in `include/drex/core/microkernels.hpp` (or elementwise op in `include/drex/core/simd_ops.hpp`).
2. Wire it into `RuntimePlanner` (`include/drex/core/planner.hpp`) or `quant_weights.hpp`.
3. Add a numerical accuracy test in `tests/test_drex_v3.cpp` comparing against a scalar `f32` reference.

---

## 3. Adding a New Component

1. Create a header-only component in `include/drex/components/`.
2. Accept `RuntimePlanner&` and `ThreadPool&` so it automatically uses `optimal_gemm_threads`, `optimal_gemv_threads`, and P/E work-stealing.

---

## 4. Adding a New Model Architecture

1. Subclass `IModel` (`include/drex/models/model_base.hpp`) in `include/drex/models/<name>.hpp` and `src/models/<name>.cpp`.
2. Implement `config()`, `reset()`, `prefill()`, `prefill_batch()`, `decode_next()`, `decode_batch()`, and `is_eos()`.
3. Register a factory in `ModelRegistry::instance()` and invoke registration in `DrexRuntime::DrexRuntime()` (`src/runtime.cpp`).
4. Add `src/models/<name>.cpp` to both `CMakeLists.txt` (`DREX_CORE_SOURCES`) and `android/app/src/main/cpp/CMakeLists.txt`.

---

# Book 10: Complete Setup, Installation, Build & Run Guide

This book provides exact, copy-paste setup, build, verification, and execution instructions for **dreX_AI (DREX v4.0)** across every supported platform:
1. **Windows 10/11 Laptops & Desktops** (CPU AVX2/AVX-512 + OpenCL + Vulkan + DirectML NPU/GPU + CUDA)
2. **macOS Apple Silicon (M1–M4)** (CPU NEON I8MM + Metal UMA Zero-Copy GPU)
3. **Linux x86_64 & ARM64 Laptops / Servers** (Auto-ISA AMX/AVX-512/SVE2 + NUMA + OpenCL + Vulkan + CUDA)
4. **Raspberry Pi 4 / Pi 5 + Hailo-8/8L/10H AI HAT+** (Auto-ISA NEON/DotProd + VideoCore Vulkan + HailoRT Async NPU)
5. **Android Flagships (Samsung Galaxy S25 Ultra / Snapdragon 8 Elite / Mali / Xclipse)** (Release APK + OpenCL/Vulkan + Bundled QNN HTP v79)

---

## 1. Prerequisites Matrix

| Platform | Required Tools | Optional Accelerator Runtimes (Auto-Detected) |
|---|---|---|
| **Windows 10/11** | MSVC 2022+ (or Intel oneAPI `icx`), CMake `>= 3.25`, Windows 10/11 SDK | GPU drivers (`OpenCL.dll`, `vulkan-1.dll`, `nvcuda.dll`), Windows 11 `DirectML.dll` (built-in / NPU driver) |
| **macOS Apple Silicon** | Xcode Command Line Tools (`clang++`), CMake `>= 3.25` | Metal & Foundation frameworks (built into macOS) |
| **Linux x86_64 / ARM64** | GCC 13+ or Clang 17+, CMake `>= 3.25`, Ninja/Make | `libnuma-dev` (multi-socket), Mesa/vendor OpenCL & Vulkan ICDs, NVIDIA CUDA Driver + NVRTC |
| **Raspberry Pi 4 / 5** | Raspberry Pi OS 64-bit (`aarch64`), `g++`/`clang++`, `cmake`, `mesa-vulkan-drivers` | `sudo apt install hailo-all` (enables native Hailo-8/8L/10H `InferModel::run_async`) |
| **Android APK** | JDK 17, Android SDK 35 (`minSdk 29`), Android NDK `r27c`, Gradle `8.10.2` | `com.qualcomm.qti:qnn-runtime:2.53.0` (auto-fetched from Maven Central); optional Qualcomm QAIRT SDK (`-DDREX_QNN_SDK_ROOT=...`) |

---

## 2. One-Click Interactive Chat, Benchmark & Peak Mode Launchers (Windows & Linux)

The fastest way to launch **dreX_AI** on any laptop, desktop, server, or Raspberry Pi is via the unified one-click launchers — which auto-build `drex_probe` + `drex_cli` (with Auto-ISA), auto-profile your CPU + GPU + NPU into `drex_hw_profile.json`, and launch a **zero-Python native C++ streaming TUI** (`include/drex/loader/bpe_tokenizer.hpp`) with full mobile-app parity:

**Windows (`chat_win.bat`):**
```powershell
.\profile.bat                              # Run exhaustive per-dtype & HW-subset roofline probe first
.\build_lib.bat                            # Compile optimized lib\drex_lib.dll & build\drex_cli.exe
.\chat_win.bat                             # Interactive Chat + /bench + /peak + /tune + /hw + /models
.\chat_win.bat --bench --hw-gpu            # One-shot pre-warmed TTFT + ITL benchmark on GPU
.\chat_win.bat --bench --hw-cpu            # CPU-only reference benchmark
.\chat_win.bat --model path\model.gguf     # Start with a specific GGUF model
```

**Linux / Raspberry Pi / macOS (`chat_linux.sh`):**
```bash
./profile.sh                               # Exhaustive per-dtype & HW-subset roofline probe
./build_lib.sh                             # Compile optimized lib/libdrex_lib.so (.dylib) & build/drex_cli
./chat_linux.sh                            # Interactive Chat + /bench + /peak + /tune + /hw + /models
./chat_linux.sh --bench --hw-all         # One-shot pre-warmed TTFT + ITL benchmark
```

### Interactive Slash Commands (Inside `--mode chat`)
| Command | What It Does |
|---|---|
| `/bench [N]` | Pre-warms GPU/NPU/CPU shards *before* timing, then measures `TTFT`, `Prefill tok/s`, `Decode tok/s`, and `ITL avg / p50 / p95 / min / max` |
| `/peak` | Shows CPU silicon, active ISA, P/E cores, cache tiles, Pack-B/VNNI, active `--hw-*` mask, and every profiled GPU/NPU accelerator |
| `/tune` | Runs `drex_probe` live to refresh `drex_hw_profile.json` and reloads Peak Mode |
| `/models` / `/load <idx\|path>` | Lists all local `.gguf` models and hot-switches without restarting |
| `/hw <spec>` | Live hardware selection (`cpu`, `gpu`, `npu`, `cpu+gpu`, `all`) without restarting |
| `/hetero on\|off` | Live toggle between Heterogeneous (`all`) and CPU-only execution |
| `/spec on\|off` | Toggle N-gram Speculative Decoding |
| `/temp <val>` / `/max <N>` | Adjust sampling temperature and max tokens per reply |
| `/clear` / `/help` / `/exit` | Clear conversation & KV cache, print help, or exit |

---

## 3. Manual Build & Run — Windows 10/11 (Laptops, Copilot+ PCs & Desktops)

### 2.1 One-Command Auto-Profiled Build
```powershell
# Runs drex_probe -> emits drex_hw_profile.json & compiled configs -> re-configures with Auto-ISA -> builds all targets
.\build.bat
```

### 2.2 Manual CMake Build (Visual Studio / MSVC / MinGW + Ninja)
```powershell
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --target drex_probe drex_cli test_drex_v3 test_drex_v4_hetero drex_lib
```
> **Note:** `CMakeLists.txt` outputs the shared library to the single canonical `lib/` folder (`lib\drex_lib.dll` on Windows — alongside staged `nvrtc64_120_0.dll` / `nvrtc-builtins64_129.dll` for NVIDIA CUDA NVRTC — or `lib/libdrex_lib.so` / `lib/libdrex_lib.dylib` on Linux/macOS). Executables (`drex_probe.exe`, `drex_cli.exe`, `test_*.exe`) are placed directly in `build\`.

### 2.3 Profile, Test & Run
```powershell
# 1. Profile CPU + OpenCL + Vulkan + DirectML NPU/GPU + CUDA (strictly idle)
.\build\drex_probe.exe --output drex_hw_profile.json --emit-header build\generated\drex_compiled_config.hpp

# 2. Verify all heterogeneous GPU/NPU + 23 core CPU tests
ctest --test-dir build --output-on-failure -V

# 3. Run GPU-resident / heterogeneous inference or benchmark (--no-hetero forces CPU-only)
.\build\drex_cli.exe --mode bench --model path\to\model.gguf --profile drex_hw_profile.json --max-tokens 32
.\build\drex_cli.exe --model path\to\model.gguf --profile drex_hw_profile.json --prompt "Explain roofline models."
```
- **Windows Copilot+ NPU & iGPU:** `DirectMLBackend` (`d3d12.dll` + `DirectML.dll`), `OpenCLBackend`, and `VulkanBackend` are all discovered dynamically with zero extra install steps!

---

## 3. macOS Apple Silicon (M1 / M2 / M3 / M4)

```bash
chmod +x profile.sh build_lib.sh build.sh bench.sh chat_linux.sh
./profile.sh && ./build_lib.sh
```
What happens automatically on macOS:
1. `CMakeLists.txt` detects `APPLE`, compiles `src/backends/metal/metal_backend.mm`, and links `-framework Metal -framework Foundation`.
2. `drex_probe` detects Apple Silicon `neon_i8mm` + Metal UMA GPU (zero-copy `MTLResourceStorageModeShared`), writes `drex_hw_profile.json`, and `build.sh` re-configures with `-march=armv8.6-a+dotprod+i8mm+bf16`.
3. Verify & run:
```bash
./build/test_drex_v4_hetero
./build/test_drex_v3
./build/drex_cli --model path/to/model.gguf --profile drex_hw_profile.json
```

---

## 4. Linux (x86_64 & ARM64 Laptops / Servers)

```bash
# Optional server packages (Ubuntu/Debian):
sudo apt update && sudo apt install -y build-essential cmake ninja-build libnuma-dev libvulkan1 mesa-vulkan-drivers ocl-icd-libopencl1

# Auto-profile + Auto-ISA build:
chmod +x profile.sh build_lib.sh build.sh bench.sh chat_linux.sh
./profile.sh && ./build_lib.sh
```
- **Force a specific ISA (optional override of `DREX_ISA=auto`):**
  ```bash
  DREX_ISA=avx512_bf16 ./build.sh      # Intel Xeon / Zen 4-5
  DREX_ISA=amx ./build.sh              # Intel Sapphire/Emerald/Granite Rapids
  DREX_ISA=sve2 ./build.sh             # ARMv9 Grace / Neoverse V2
  ```
- **Dedicated Server Low-Latency Mode:**
  ```bash
  DREX_NO_SLEEP=1 ./build/drex_cli --model model.gguf --profile drex_hw_profile.json
  ```

---

## 5. Raspberry Pi 4, Raspberry Pi 5 & Hailo AI HAT+ (8 / 8L / 10H)

### 5.1 Base Raspberry Pi 4 / 5 Setup (CPU + VideoCore VI/VII Vulkan GPU)
```bash
sudo apt update && sudo apt install -y git cmake g++ mesa-vulkan-drivers libvulkan1
git clone <repo-url> drex_AI && cd drex_AI
chmod +x build.sh
./build.sh
```
- **Zero manual ISA flags required!** `build.sh` runs `drex_probe`, detects:
  - **Pi 5 (Cortex-A76):** `best_isa = "neon_dotprod"` → automatically compiles with `-march=armv8.2-a+dotprod+fp16`.
  - **Pi 4 (Cortex-A72):** `best_isa = "neon"` → automatically compiles with `-march=armv8-a`.
- Mesa `v3dv` Vulkan Compute is automatically discovered and profiled for VideoCore VI/VII.

### 5.2 Enabling Hailo-8 (26 TOPS) / Hailo-8L (13 TOPS AI HAT+) / Hailo-10H (40 TOPS AI HAT+ 2)
1. **Install official Hailo packages on Raspberry Pi OS:**
   ```bash
   sudo apt update && sudo apt install -y hailo-all
   sudo reboot
   ```
   Verify the NPU appears at `/dev/hailo0` (`hailortcli fw-control identify`).
2. **Rebuild DREX (CMake auto-detects HailoRT!):**
   ```bash
   DREX_REPROFILE=1 ./build.sh
   ```
   Confirm CMake logs:
   `[DREX Hailo NPU] Found HailoRT SDK (/usr/lib/libhailort.so) — enabling native VDevice + InferModel::run_async!`
3. **Compile `.hef` Linear Tiles (on a host with Hailo Dataflow Compiler):**
   ```bash
   python3 tools/hailo_export_linear_hef.py \
       --weights shard_2048x1024.npy \
       --out-dir ./hailo_hefs \
       --hw-arch hailo8l \
       --batch 1
   ```
4. **Run DREX on Raspberry Pi 5 with CPU + VideoCore VII + Hailo-8L:**
   ```bash
   export DREX_HAILO_HEF_DIR=/home/pi/hailo_hefs
   ./build/drex_cli --model model.gguf --profile drex_hw_profile.json
   ```
   *(Any layer without a `.hef` tile transparently falls back to Cortex-A76 + VideoCore VII!)*

---

## 6. Android (Samsung Galaxy S25 Ultra & ARM64 Phones)

### 6.1 Build the Signed Release APK (`dreX_AI.apk`)
```powershell
cd android
C:\Gradle\gradle-8.10.2\bin\gradle.bat assembleRelease
```
- Output APK: `android\app\build\outputs\apk\release\app-release.apk` (also copied to root `dreX_AI.apk`).
- **What is bundled automatically:**
  - `libdrex_jni.so` compiled with `-O3 -ffast-math -DNDEBUG -march=armv8.6-a+dotprod+i8mm+bf16`.
  - Official `com.qualcomm.qti:qnn-runtime:2.53.0` (`libQnnHtp.so`, `libQnnHtpPrepare.so`, `libQnnHtpV79Skel.so`/`Stub.so` for S25 Ultra, plus V68–V85 and `libQnnGpu.so`), packaged uncompressed via `useLegacyPackaging = true`.
  - All 9 precompiled Vulkan SPIR-V shaders (16×16 tiled GEMM, 64-thread Decode GEMV, `Q4_K`/`Q5_K`/`Q6_K`) + OpenCL `image2d_t` / tiled / GEMV / K-quant kernels.

### 6.2 Optional: Enable Full Compiled Qualcomm QNN Graph Execution
If you have downloaded the Qualcomm QAIRT SDK (containing `include/QNN/QnnInterface.h` & `QnnGraph.h`) from Qualcomm Software Center:
```powershell
# Pass DREX_QNN_SDK_ROOT into Gradle's CMake externalNativeBuild arguments:
C:\Gradle\gradle-8.10.2\bin\gradle.bat assembleRelease -Pandroid.cmake.arguments="-DDREX_QNN_SDK_ROOT=C:/qairt/2.31.0"
```

### 6.3 Install & First-Run Workflow on Phone
```powershell
adb install -r dreX_AI.apk
```
1. **Models Tab:** Download any GGUF model (e.g., Qwen2.5-0.5B `Q4_K_M` or `Q8_0`) and tap **Load**.
2. **Peak Mode Tab:** Toggle **Peak Performance Mode** ON and tap **Auto Tune** once. This runs the on-device profiler across Oryon Prime/Perf cores + Adreno GPU + Hexagon HTP and saves `drex_hw_profile.json`.
3. **Benchmark Tab:** Tap **Run Benchmark**. DREX automatically pre-warms GPU/CPU weight shards *before* starting the timer so TTFT and ITL measure pure inference speed.
4. **Chat Tab:** Offline streaming chat with full IME keyboard-aware input bar and auto-scroll.

---

## 7. Complete Feature & Environment Variable Reference

| Feature / Env Var | Default | What It Controls |
|---|---|---|
| `DREX_ISA` (CMake) | `auto` | Reads `best_isa` from `drex_hw_profile.json`, or manually pins `amx`, `avx512_bf16`, `avx512_vnni`, `avx2_vnni`, `avx2`, `amd`, `sve2`, `sve`, `neon_i8mm`, `neon_dotprod`, `neon`. |
| `DREX_REPROFILE=1` | `0` | Forces `build.sh` / `build.bat` to re-run `drex_probe` and regenerate `drex_hw_profile.json` + compiled headers. |
| `DREX_QUICK_PROBE=1` | `0` | Runs a faster probe sweep during CI or rapid iteration. |
| `DREX_PACK_B=1` | Profile-driven | Enables/disables load-time `Pack-B` panel reordering (`NR`-wide contiguous strips). |
| `DREX_NO_SLEEP=1/0` | `1` (server) / `0` (Android) | `1` keeps CPU workers spinning for sub-µs wakeup; `0` spins `40000` iters then parks at 0% CPU (always forced to `0` on Android for thermal safety). |
| `DREX_DTYPE` | Model native | Selects/converts weight storage precision (`bf16`, `q8_0`, `q4_0`). |
| `DREX_HAILO_HEF_DIR` | `./hailo_hefs` | Directory containing compiled Hailo `.hef` linear tiles (`linear_<N>x<K>.hef`). |
| `DREX_QNN_SDK_ROOT` (CMake) | Unset | Path to Qualcomm QAIRT SDK headers to enable full `QnnGraph` MatMul execution on Hexagon HTP. |
| `ADSP_LIBRARY_PATH` (Android) | Auto-set in `MainActivity.kt` | Points Qualcomm FastRPC (`libcdsprpc.so`) to `nativeLibraryDir` for `libQnnHtpV79Skel.so`. |
| **Speculative Decoding** | Optional | Load a small draft model via `rt->load_draft_model(path)` or rely on zero-RAM `draft_ngram_lookup` in `generate_speculative()`. |
| **Batched Inference (`B >= 1`)** | `max_batch_size` | `prefill_batch` / `decode_batch` / `generate_batch` (C++ & C ABI) turns memory-bound decode into compute-bound GEMM across CPU+GPU+NPU. |
| **NUMA Binding** | Auto (`numa_nodes > 1`) | Automatically binds weight pages (`row-mbind`) and KV-cache heads (`commit_by_kv_head`) to local NUMA nodes when `libnuma` is present. |

---

# Book 11: DREX v4.1 — Heterogeneous CPU + GPU + NPU Compute Architecture

> **Source Files Covered:**
> - HAL Core: `include/drex/hal/{device.hpp,buffer.hpp,backend.hpp,resident_engine.hpp,hetero_planner.hpp,dispatcher.hpp}`
> - Backend Registry: `src/backends/backend_registry.cpp`
> - Runtime Wiring: `src/runtime.cpp`, `include/drex/runtime/runtime.hpp`, `include/drex/core/planner.hpp`, `src/models/qwen2.cpp`
> - All 7 Accelerator Backends: `src/backends/{opencl,vulkan,cuda,metal,npu}/*`
> - Verification Suite: `tests/test_drex_v4_hetero.cpp`

DREX v4.0 transforms dreX_AI from a CPU-only engine into a **zero-dependency, transfer-aware, dynamically load-balanced heterogeneous AI runtime** that utilizes every compute unit available on the host — **CPU + GPU + NPU concurrently** — while staying 100% lean, deterministic, and fault-tolerant.

---

## 1. Architectural Pillars

1. **Zero-Dependency Runtime Discovery:** Every GPU/NPU driver (`OpenCL.dll`/`libOpenCL.so`, `vulkan-1.dll`/`libvulkan.so`, `nvcuda.dll`/`libcuda.so.1`, `d3d12.dll`+`DirectML.dll`, `libQnnHtp.so`, `libhailort.so`) is loaded dynamically via `dlopen`/`LoadLibrary`. A single portable binary runs on bare CPUs, laptops, phones, Raspberry Pis, and multi-GPU servers without missing-DLL crashes.
2. **Empirically Fastest Backend Wins:** When multiple backends drive the same device class (e.g., OpenCL vs Vulkan vs DirectML on Intel Iris Xe or Adreno 830), `drex_probe` benchmarks them live and calls `BackendRegistry::set_preferred_backend(DeviceClass::GPU, winner)` — automatically switching only if a format is unsupported or a device faults.
3. **Transfer-Aware Closed-Form Roofline Solver ($O(1)$):** Never offloads small ops when launch latency or PCIe transfer exceeds CPU compute time.
4. **Disjoint N-Row Sharding + Per-Device Weight Caching:** Eliminates cross-device reduction traffic and amortizes packing/upload to load time.
5. **Graceful Fault Tolerance:** Any accelerator failure (`DeviceLost`, `OutOfDeviceMemory`, `UnsupportedDtype`) transparently triggers CPU execution of that exact row range — inference **never crashes or corrupts output**.

---

## 2. Transfer-Aware Multi-Device Roofline Math (`include/drex/hal/hetero_planner.hpp`)

For any linear layer $Y_{[M, N]} = X_{[M, K]} W_{[N, K]}^T + b_{[N]}$ with weight format $\text{fmt}$, let $\mathcal{S} \subseteq \{\text{CPU}, \text{GPU}, \text{NPU}\}$ be one of the 7 non-empty device subsets (`mask = 1..7`).

Each device $d \in \mathcal{S}$ receives a fraction $\alpha_d \in [0, 1]$ of the $N$ output rows ($\sum_{d \in \mathcal{S}} \alpha_d = 1$), with predicted wall-clock execution time:
$$T_d(\alpha_d, \mathcal{S}) = c_d + \alpha_d \cdot N \cdot s_d$$

### 2.1 Fixed Launch & Input Transfer Overhead ($c_d$)
$$c_d = L_d^{\text{launch}} + L_d^{\text{sync}} + \begin{cases} L_d^{\text{flush}} & \text{if UMA zero-copy} \\ \dfrac{2 M K}{B_d^{\text{H2D}}} & \text{if discrete PCIe} \end{cases}$$

### 2.2 Per-Row Roofline Slope ($s_d$)
Let $W_{\text{row}}(K, \text{fmt})$ be the byte size of 1 weight row (e.g., $2K$ for `BF16`, $\frac{34}{32}K$ for `Q8_0`, $\frac{18}{32}K$ for `Q4_0`, $\frac{144}{256}K$ for `Q4_K`, $\frac{176}{256}K$ for `Q5_K`, $\frac{210}{256}K$ for `Q6_K`). Using the contention-adjusted effective ceilings $P_d^{\text{eff}}(\text{fmt}, \mathcal{S})$ and $B_d^{\text{mem,eff}}(\mathcal{S})$ from Stage 4 profiling:
$$s_d = \max\!\left(\frac{2 M K}{P_d^{\text{eff}}(\text{fmt}, \mathcal{S})},\; \frac{W_{\text{row}}(K, \text{fmt})}{B_d^{\text{mem,eff}}(\mathcal{S})}\right) + \begin{cases} 0 & \text{if UMA zero-copy} \\ \dfrac{2 M}{B_d^{\text{D2H}}} & \text{if discrete PCIe} \end{cases}$$

### 2.3 Exact $O(1)$ Min-Max Water-Filling Solution
Because all devices in $\mathcal{S}$ run concurrently, total layer time is $T^* = \max_{d \in \mathcal{S}} T_d(\alpha_d, \mathcal{S})$. At the optimum, every active device finishes at the exact same instant $T^*$:
$$c_d + \alpha_d N s_d = T^* \implies \alpha_d N = \frac{T^* - c_d}{s_d}$$
Summing over $d \in \mathcal{S}$ gives the closed-form optimal completion time in **5 floating-point operations**:
$$T^*(\mathcal{S}) = \frac{N + \sum_{d \in \mathcal{S}} \dfrac{c_d}{s_d}}{\sum_{d \in \mathcal{S}} \dfrac{1}{s_d}}$$
- If $T^*(\mathcal{S}) \le c_d$ for any $d \in \mathcal{S}$, that device's fixed overhead alone exceeds the rest of the team's total time — so subset $\mathcal{S}$ is pruned immediately (its smaller subset without $d$ strictly dominates!).
- Across all 7 subsets, the planner selects $\arg\min_{\mathcal{S}} T^*(\mathcal{S})$, rounds row counts to 16-row boundaries, and records `speedup_est = T_CPU / T_best`.

### 2.4 Closed-Loop Runtime Adaptation (`record_timing` & `set_thermal_headroom`)
- **`record_timing(DeviceClass, predicted_us, actual_us)`:** Exponentially smooths per-device correction factors if live workloads experience OS scheduling noise or cache pressure.
- **`set_thermal_headroom(float headroom)`:** Wired to Android `PowerManager.getThermalHeadroom(10)` (`0.0` = cool → `1.0` = throttling). Smoothly scales down GPU/NPU thermal derate factors before the SoC hits hard frequency throttling.

### 2.5 Capacity-Tiered Placement (`GPU -> NPU -> CPU`) & Zero-Host-Sync GPU-Resident Execution (`IResidentTransformer`)
Per-op host-synchronized GPU offload copies activations CPU ↔ GPU on every linear op (`169 ops/token` on a 24-layer transformer × ~20–33 µs launch/sync overhead = 3.4–5.6 ms of pure sync overhead). For models smaller than GPU VRAM, DREX v4.1 eliminates per-op host round-trips completely:
- **`PlacementMode` (`hetero_planner.hpp`):** `CpuOnly`, `GpuResidentFull`, `TieredGpuNpuCpu`, and `PerOpHetero`.
- **`plan_model_placement(ModelMemoryFootprint, gpu_free_bytes, npu_free_bytes)`:** Packs layers + KV cache + workspace into GPU VRAM first.
  - When all layers + `lm_head` + KV cache + workspace fit in GPU VRAM, selects **`GpuResidentFull`**.
  - When a large model (e.g., 14B–32B) exceeds VRAM, fills GPU VRAM to capacity (`gpu_layers`), overflows remaining layers to NPU (`npu_layers` up to NPU memory), and runs the residual tail (`cpu_layers`) on CPU (`TieredGpuNpuCpu`).
- **`IResidentTransformer` & `CudaResidentTransformer` (`resident_engine.hpp`, `cuda_backend.cpp`):** Keeps all layer weights and BF16 KV caches in GPU VRAM and runs GPU RMSNorm, Fused Residual+RMSNorm, RoPE+KV-scatter, FlashAttention-2, SwiGLU, and Argmax end-to-end on `CUstream` — capturing the entire `M=1` decode forward pass into a **CUDA Graph** (`cuStreamBeginCapture_v2` / `cuGraphInstantiate_v2` / `cuGraphLaunch`) so decode incurs one single graph launch per token instead of ~169 host syncs.

---

## 3. Supported Accelerator Backends Matrix (v4.1)

| `BackendKind` | Class | Target Hardware | Key Kernels & Formats | Async Mechanism | Status |
|---|---|---|---|---|---|
| `OpenCL` | GPU | Adreno 830, Intel Iris Xe/Arc, AMD, NVIDIA | `image2d_t` BF16, 16×16 tiled BF16, 64-thread Decode GEMV (`M=1`), `Q8_0`, `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K` + binary disk cache | `cl_event` + `clWaitForEvents` | **Live Verified (`max_err=0`)** |
| `Vulkan` | GPU | Android (Adreno/Mali/Xclipse), Raspberry Pi 4/5 (`v3dv`), Windows/Linux | 9 AOT SPIR-V shaders: 16×16 `shared` tiled BF16, 64-thread tree-reduced Decode GEMV (`M=1`), `Q8_0`, `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K` | `VkQueueSubmit` + `VkFence` | **Live Verified (`max_err=0`)** |
| `DirectML` | NPU / GPU | Windows Copilot+ NPUs (`DXCore.dll` MCDM: Intel AI Boost, Snapdragon X, AMD XDNA) & D3D12 GPUs | FP16-packed `DML_OPERATOR_GEMM` (`BF16`, `F16`, `F32`, `Q8_0`, `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`) | `ID3D12CommandQueue` + `ID3D12Fence` | **Live Verified (`Q4_K/Q5_K/Q6_K` < 1.8% FP16 rel_err)** |
| `Metal` | GPU | Apple Silicon M1/M2/M3/M4 (UMA Zero-Copy) | MSL `BF16`, `Q8_0`, `Q4_0` on `MTLResourceStorageModeShared` | `MTLCommandBuffer` | **Implemented (macOS)** |
| `CUDA` | GPU | NVIDIA GeForce / RTX / Hopper / Jetson | Dynamic Driver API + NVRTC `compute_89` PTX: Tensor Core `mma.sync` prefill (`M >= 8`), `Q8_1` + coalesced `dp4a` GEMV (`M <= 4`) across `BF16`/`Q8_0`/`Q4_0`/`Q5_0`/`Q4_K`/`Q6_K`, + `CudaResidentTransformer` | `CUstream` + **CUDA Graph** | **Live Verified (`RTX 5050 sm_120`, `max_rel <= 0.0070`)** |
| `QnnHtp` | NPU | Qualcomm Snapdragon 8 Elite (Hexagon HTP v79, 8 MB VTCM) & 8 Gen 2/3 | Official `qnn-runtime:2.53.0` bundled in APK + complete `QnnGraph` MatMul under `DREX_HAS_QNN_SDK` | `QnnGraph_execute` + safe fallback | **Bundled + Graph Wired** |
| `Hailo` | NPU | Raspberry Pi 5 AI HAT+ (Hailo-8L 13T / Hailo-8 26T / Hailo-10H 40T) & PCIe | Native HailoRT `VDevice` + `ConfiguredInferModel::run_async` over `.hef` tiles + zero-SDK sysfs probe | `hailort::AsyncInferJob` | **Implemented + Roofline Verified** |

---

## 4. Live Measured Benchmarks & Parity (`tests/test_drex_v4_hetero.cpp`)

Verified directly on Windows host (Intel Core + Iris Xe Graphics) and synthetic SoC profiles:

1. **Snapdragon 8 Elite (S25 Ultra) Q8_0 Prefill (`128 × 4096 × 2048`):**
   - Split: **NPU = 2192 rows**, **GPU = 1904 rows**, **CPU = 0** (**19.99× estimated speedup** over CPU-only).
   - Tiny op (`1 × 64 × 64`): **100% CPU-guarded** (avoids GPU/NPU launch overhead).
2. **Raspberry Pi 5 + VideoCore VII + Hailo-8L AI HAT+ (`64 × 2048 × 1024`, Q8_0):**
   - Split: **Hailo-8L NPU = 1168 rows**, **VideoCore VII GPU = 336 rows**, **Cortex-A76 CPU = 544 rows** (**3.72× estimated speedup**).
   - Tiny decode (`1 × 256 × 256`): **guarded off Hailo PCIe NPU** (avoids 180 µs PCIe launch penalty).
3. **Live Host GPU Parity & End-to-End CLI Benchmark (Intel Core i7-1165G7 + Iris Xe Graphics):**
   - **OpenCL:** `170.3–184.4 GF/s`, `23.1 GB/s`, `is_image2d = true` — `M=16` GEMM: **`max_err = 0`**, `M=1` Decode GEMV: **`max_err = 0`**, `Q4_K`/`Q5_K`/`Q6_K`: **`max_err = 0`**, **GPU FlashAttention-2**: **`max_err = 4.77e-7`**.
   - **Vulkan Compute:** `128.8–132.4 GF/s`, `18.6 GB/s`, 16×16 shared-tiled — `M=16` GEMM: **`max_err = 0`**, `M=1` Decode GEMV: **`max_err = 0`**, `Q4_K`/`Q5_K`/`Q6_K`: **`max_err = 0`**, **GPU FlashAttention-2**: **`max_err = 4.77e-7`**.
   - **DirectML FP16:** `is_fp16 = true` — `M=16` & `M=1`: `max_err = 0.00195`, `Q4_K`/`Q5_K`/`Q6_K`: `rel_err = 0.0078–0.0176`.
   - **Profile-Guided FlashAttention-2 Dispatch (`src/runtime.cpp`):** Compares profiled `T_gpu_us` (launch + sync + transfer + compute/BW roofline) vs `T_cpu_us`; offloads to GPU **only when `T_gpu_us < 0.90 * T_cpu_us`** (zero magic constants!).
   - **Live `chat_win.bat --bench` (`qwen2.5-0.5b-q4_0.gguf`, zero-Python native BPE):** `0.03 s` load, **`190.30 tok/s`** prefill (`TTFT 236.5 ms`), **`85.25 tok/s`** decode (`ITL avg 11.73 ms`, `p95 12.92 ms`).
4. **Live RTX 5050 Laptop GPU (`sm_120`, 8,150 MB VRAM) + `i7-13700HX` (`avx2_vnni`, 16C 8P/8E) Benchmarks (`Qwen2.5-0.5B-Instruct Q4_K_M`):**
   - **Hardware Probe (`drex_probe`):** RTX 5050 CUDA `BF16 = 2,247.26 GF/s`, `Q8 = 750.10 GOPS`, `Q4 = 815.09 GOPS`, `BW = 258.83 GB/s`, `launch = 17.50 µs`; CPU `608.84 GF/s` BF16 / `1,780.08 GF/s` VNNI4 / `45.58 GB/s` DDR5; Aggregate `[CPU+GPU]` `2,622.82 GF/s | 241.35 GB/s`.
   - **Kernel Parity (`test_drex_v4_hetero`):** CPU AVX2-VNNI `Q5_0` (`max_rel = 0.00670`), `Q4_K` (`0.00677`), `Q6_K` (`0.01063`); Live CUDA `M=1 dp4a` & `M=45 mma.sync` across `Q8_0`, `Q4_0`, `Q5_0`, `Q4_K`, `Q6_K` (`max_rel = 0.00181–0.00699`).
   - **Native CLI (`drex_cli.exe --mode bench`, 45 prompt → 32 gen tokens):** Placement `GPU-Resident Full (24/24 layers + LM Head, CUDA Graph)`, `100.00%` GPU (`5408/5408` ops), **TTFT `20.70 ms`** (**`2,173.66 tok/s`**, **18.6× faster** than `385.30 ms` before), **Decode `255.93 tok/s`** (**`3.91 ms` avg / `3.60 ms` p50 / `3.33 ms` min ITL**, **5.62× faster** than `45.53 tok/s` before).
   - **Shared Library (`bench.bat` via `lib\drex_lib.dll`):** `auto B=1`: **`2,002.5 tok/s` prefill / `288.39 tok/s` decode**; `auto B=4`: **`3,249.0 tok/s` prefill / `686.40 tok/s` decode**; `q8_0 B=1`: **`322.83 tok/s`**; `q4_0 B=4`: **`725.16 tok/s`** (all `100.0%` GPU).
   - **Greedy Parity (`--temp 0`):** GPU-resident (`315.58 tok/s` decode) matches CPU-only `--no-hetero` (`284.79 tok/s` prefill / `58.83 tok/s` decode) bit-for-bit across 10 generated tokens (`9707 0 2585 646 358 7789 498 3351 30 151645`).
   - **Roofline View:** At `3.10–3.47 ms/tok` (`288–323 tok/s`), decode reaches **~44–49% of the raw `1.48 ms` GPU DRAM streaming floor** (~391.86 MB decode weights at 258.8 GB/s).
5. **Fault-Tolerance Verification:** Simulated `DeviceLost` on both GPU and NPU transparently recovered on CPU with exact parity (`max_err < 1e-3`).

---

# Book 12: Weight Packing, Memory Layouts & Zero-Overhead Caching

> **Source Files Covered:**
> - CPU Packing: `include/drex/core/pack_b.hpp`, `include/drex/core/quant_weights.hpp`
> - Unified Buffers & Shard Cache: `include/drex/hal/buffer.hpp`, `include/drex/hal/dispatcher.hpp` (`WeightShardCache`)
> - GPU/NPU Shard Uploaders: `opencl_backend.cpp`, `vulkan_backend.cpp`, `metal_backend.mm`, `cuda_backend.cpp`, `directml_backend.cpp`, `qnn_htp_backend.cpp`, `hailo_backend.cpp`
> - Load-Time Pre-Warm: `android/app/src/main/cpp/drex_jni.cpp` (`nativeRunBenchmark`)

One of the deepest architectural truths in high-performance AI inference is that **no single memory layout is optimal for every processor on a chip**:
- A **CPU** wants weights interleaved in `NR`-wide cache-line panels (`Pack-B`) or 2-way/4-way dot-product quads (`VNNI2` / `VNNI4`).
- A **Qualcomm Adreno / Intel GPU** wants weights packed into 2D RGBA `uint16` texture tiles (`image2d_t`) to hit its dedicated read-only L1 texture cache.
- A **Windows DirectML NPU / GPU** wants weights converted to IEEE `FP16` (`DML_TENSOR_DATA_TYPE_FLOAT16`) in `D3D12_HEAP_TYPE_DEFAULT` or upload buffers.
- A **Qualcomm Hexagon HTP NPU** wants per-channel quantized `INT8` static tensors sized to fit inside its 8 MB on-chip VTCM SRAM.
- A **Hailo-8 / 8L / 10H NPU** wants offline-compiled `.hef` dataflow graphs baked for its systolic neural cores.

DREX v4.0 solves this cleanly with **per-device, per-shard lazy packing and caching (`WeightShardCache`)**, ensuring every silicon block gets its mathematically ideal layout **once at load/warmup time** — never during hot token generation and never inside benchmark timers!

---

## 1. Master Weight Packing Matrix (Every Hardware Target)

| Hardware / Backend | Needs Separate Packing? | Packed Format / Layout | Where Packing Happens | Zero-Copy Possible? |
|---|---|---|---|---|
| **CPU — Unpacked Baseline** | No | Raw mmap `BF16`, `Q8_0`, `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K` | None (direct mmap read) | Yes (100% mmap) |
| **CPU — `Pack-B` (`BF16`/`FP32`)** | **Yes** | `NR`-wide contiguous row panels (`[N/NR, K, NR]`) | `pack_b.hpp` (`convert_and_pack_weight`) & `WeightShardCache::get_or_pack_cpu_shard` | No (1× load-time reorder) |
| **CPU — `BF16_VNNI2`** | **Yes** | Adjacent `bf16` pairs along `K` (`[N/NR, K/2, NR, 2]`) for `vdpbf16ps` / `vbfmmlaq_f32` | `pack_b.hpp` & `WeightShardCache` | No (1× load-time reorder) |
| **CPU — `Q8_VNNI4`** | **Yes** | 4 `int8` quads along `K` (`[N/NR, K/4, NR, 4]`) + per-row/block scales (+ `XOR 0x80` on x86 `vpdpbusd`) | `pack_b.hpp` & `WeightShardCache` | No (1× load-time reorder) |
| **OpenCL GPU (Adreno / Intel)** | **Yes (for `BF16`)** / No (for `Q8_0`/`Q4_0`/`Q*_K`) | **`image2d_t`** (`CL_RGBA` + `CL_UNSIGNED_INT16`, 4 `bf16`/pixel = 8B/pixel, width `K/4`, height `N_slice`) when `use_image2d` wins autotune; else raw SSBO buffer | `OpenCLBackend::upload_weight_shard` | Yes on UMA (`CL_MEM_USE_HOST_PTR`) for non-image buffers |
| **Vulkan Compute GPU** | No | Raw row-sliced `BF16` / `Q8_0` / `Q4_0` / `Q4_K` / `Q5_K` / `Q6_K` in 16-byte aligned `VK_BUFFER_USAGE_STORAGE_BUFFER_BIT`; 16×16 `shared` tiling happens on-chip inside the shader | `VulkanBackend::upload_weight_shard` | Yes on UMA (`HOST_VISIBLE \| HOST_COHERENT`) |
| **Apple Metal GPU (M1–M4)** | No | Raw row-sliced `BF16` / `Q8_0` / `Q4_0` in `MTLResourceStorageModeShared` | `MetalBackend::upload_weight_shard` | **Yes** (100% UMA shared pages) |
| **NVIDIA CUDA GPU** | No (VRAM copy) | Contiguous row-sliced `BF16` / `Q8_0` / `Q4_0` uploaded once to device VRAM via `cuMemcpyHtoD` | `CudaBackend::upload_weight_shard` | No (discrete PCIe VRAM; cached once) |
| **Windows DirectML (NPU / GPU)** | **Yes** | Converted once from `BF16` (or dequantized) to **IEEE `FP16`** (`uint16_t`, `DML_TENSOR_DATA_TYPE_FLOAT16`) for `DML_OPERATOR_GEMM` | `DirectMLBackend::upload_weight_shard` (`db.is_fp16 = true`) | Upload heap once, stays resident |
| **Qualcomm Hexagon HTP NPU** | **Yes** | Per-tensor symmetric **`INT8` static weight tensor** (`QNN_DATATYPE_SFIXED_POINT_8`) + scale baked into finalized `QnnGraph` | `QnnHtpBackend::upload_weight_shard` (under `DREX_HAS_QNN_SDK`) | UMA `AHardwareBuffer` for activations |
| **Hailo-8 / 8L / 10H NPU** | **Yes (Offline AOT)** | Pre-compiled **`.hef` (Hailo Executable Format)** binary dataflow tiles in `DREX_HAILO_HEF_DIR` | Offline via `tools/hailo_export_linear_hef.py` + Hailo DFC; loaded once by `HailoBackend` | No (PCIe DMA host buffers) |

---

## 2. Deep Dive: CPU `Pack-B`, `BF16_VNNI2` & `Q8_VNNI4` (`include/drex/core/pack_b.hpp`)

### 2.1 Why Standard Row-Major Weights Bottleneck CPUs
In row-major storage, weight matrix $W$ has shape `[N, K]`. When a GEMM microkernel computes `NR = 8` output rows simultaneously at step `k`:
- It reads `W[row+0, k]`, `W[row+1, k]`, …, `W[row+7, k]` — which are separated in memory by `stride = K * sizeof(T)` (often 4 KB–16 KB apart!).
- That forces **8 independent hardware prefetcher streams**, causes **L1/TLB set-associativity conflicts** (especially when `K` is a power of 2 like `2048` or `4096`), and prevents wide contiguous loads.

### 2.2 How `Pack-B` Fixes It
`Pack-B` reorders each `NR`-row strip into a single sequential panel along `K`:
```text
Row-major [N, K]:
  row 0: w00 w01 w02 w03 ...
  row 1: w10 w11 w12 w13 ...
  row 2: w20 w21 w22 w23 ...
  row 3: w30 w31 w32 w33 ...

Pack-B (NR = 4):
  [w00 w10 w20 w30 | w01 w11 w21 w31 | w02 w12 w22 w32 | ...]
   ^-- single sequential cache-line stream for the hardware prefetcher!
```

### 2.3 How `BF16_VNNI2` & `Q8_VNNI4` Unlock Single-Instruction Dot Products
Modern vector dot-product instructions consume **2 `bf16` elements** (`vdpbf16ps` on AVX-512 BF16, `vbfmmlaq_f32` on ARM64) or **4 `int8` elements** (`vpdpbusd` on x86 VNNI, `vdotq_s32` / `vmmlaq_s32` on ARM64 DotProd/I8MM) per lane in a single instruction:
- **`BF16_VNNI2` Layout:** Interleaves pairs `(k, k+1)` across `NR` rows so one 512-bit load fills 16 lanes of `[bf16_a, bf16_b]` pairs ready for `_mm512_dpbf16_ps`.
- **`Q8_VNNI4` Layout & The `XOR 0x80` Trick:**
  - On x86, `vpdpbusd` multiplies **unsigned `uint8` activations** by **signed `int8` weights** (`u8 × s8 → s32`).
  - Rather than forcing unsigned quantization on activations (which hurts accuracy), DREX dynamically quantizes activations to signed `int8` (`VnniActBlockQ8`), flips bit 7 (`x ^ 0x80` = `x + 128`, converting `[-128, 127]` → `[0, 255]`), runs `vpdpbusd`, and subtracts the precomputed `128 * sum(w_row)` bias stored inside each packed weight block!
  - On ARM64 (`sdot` / `smmla`), hardware supports native `s8 × s8 → s32`, so no `XOR 0x80` bias correction is required.

### 2.4 Per-Shard CPU Packing in Heterogeneous Mode (`WeightShardCache`)
When DREX splits a `4096`-row weight matrix across NPU (`[0..2048)`), GPU (`[2048..3584)`), and CPU (`[3584..4096)`), the CPU only ever touches rows `[3584..4096)`.
Inside `WeightShardCache` (`include/drex/hal/dispatcher.hpp`):
- Key: `(weight_ptr, backend_kind, row_begin, row_count)`.
- For `BackendKind::CPU`: `get_or_pack_cpu_shard(...)` packs **only the CPU's disjoint row slice `[row_begin .. row_begin + row_count)`** into a `Pack-B` or `VNNI` micro-weight buffer, saving RAM and keeping the CPU's L2/L3 footprint razor-thin!

---

## 3. Deep Dive: OpenCL `image2d_t` Texture Packing (Adreno & Intel)

On mobile GPUs like **Qualcomm Adreno 830** and integrated GPUs like **Intel Iris Xe**, the texture sampler (`TP`) has a dedicated, high-bandwidth **L1 texture cache** separate from the general load/store unit.

In `OpenCLBackend::upload_weight_shard()` (`src/backends/opencl/opencl_backend.cpp`):
- If `use_image2d_` won autotuning and `W.format == WeightFormat::BF16` and `(K % 4) == 0`:
  - `cl_image_format fmt{CL_RGBA, CL_UNSIGNED_INT16};`
    - **Critical ABI detail:** `CL_UNSIGNED_INT16` is `0x10DB` (8 bytes per RGBA pixel = 4 `bf16` values). Using `0x10D9` (`CL_SIGNED_INT32`, 16 bytes/pixel) would cause a 2× out-of-bounds read!
  - `cl_image_desc desc`: `CL_MEM_OBJECT_IMAGE2D`, `image_width = K / 4`, `image_height = row_count`, `image_row_pitch = K * sizeof(bf16)`.
  - Each `read_imageui(W_img, sampler, (int2)(k4, n))` fetches **4 `bf16` weights in 1 texture instruction** directly through the L1 texture cache with hardware 2D spatial prefetching.
  - Note: For Decode (`M == 1`), `drex_gemv_bf16_wg` uses raw `cl_mem` buffer loads when no `image2d_t` is bound, or `drex_gemm_bf16_img` directly when `cached_shard->is_image2d` is true — guaranteeing zero re-upload and zero format mismatch.

---

## 4. Deep Dive: DirectML `FP16` Packing (Windows NPU / GPU)

DirectML's `DML_OPERATOR_GEMM` does **not** natively accept `BF16` (`bfloat16`) across all D3D12 drivers and MCDM NPUs — it universally accelerates **IEEE `FP16` (`binary16`)** on Tensor Cores, XMX, RDNA WMMA, and NPU MAC arrays.

In `DirectMLBackend::upload_weight_shard()` (`src/backends/npu/directml_backend.cpp`):
- Converts each `bf16` weight in `[row_begin .. row_begin + row_count)` once via exact software `f32_to_f16()` (IEEE-754 round-to-nearest-even with subnormal/overflow clamping) into a resident D3D12 buffer (`db.is_fp16 = true`).
- At runtime, only the tiny input activation vector `X[M, K]` is converted to `FP16`, dispatched via `IDMLCommandRecorder::RecordDispatch`, and output `Y[M, N_slice]` is read back as `FP16` → `BF16`.

---

## 5. Unified Zero-Copy Memory (`UnifiedSlab` in `include/drex/hal/buffer.hpp`)

On Unified Memory Architecture (UMA) devices — **Android SoCs (Snapdragon 8 Elite)**, **Apple Silicon (M1–M4)**, **Intel/AMD iGPUs**, and **Raspberry Pi 4/5** — CPU, GPU, and NPU share the same physical LPDDR5X/LPDDR4X RAM. Copying tensors back and forth wastes 50%+ of available memory bandwidth!

`UnifiedSlab` abstracts zero-copy shared allocations:
- **Android (API ≥ 26):** Dynamically loads `AHardwareBuffer_allocate` / `AHardwareBuffer_lock` / `AHardwareBuffer_unlock` / `AHardwareBuffer_release` from `libandroid.so` (`AHARDWAREBUFFER_FORMAT_BLOB` + `CPU_READ_OFTEN | CPU_WRITE_OFTEN | GPU_DATA_BUFFER`). The exact same physical DMA-BUF pages can be accessed by CPU NEON, OpenCL/Vulkan GPU, and Hexagon DSP with only a ~3 µs cache clean/invalidate (`cache_flush_us`) instead of a multi-millisecond copy.
- **Desktop / Fallback:** Allocates 64-byte cache-line-aligned host memory (`_aligned_malloc` / `aligned_alloc`) compatible with `CL_MEM_USE_HOST_PTR` (OpenCL) and `MTLResourceStorageModeShared` (Metal).

---

## 6. Load-Time Pre-Warming & Benchmark Integrity

> **Design Rule:** Weight packing, GPU/NPU shard upload, OpenCL JIT compilation, and DirectML operator initialization are **load-time operations** — they MUST NEVER pollute inference latency (TTFT or ITL) benchmarks.

How DREX enforces this:
1. **OpenCL Disk Binary Cache:** Compiled GPU kernels are written to `<temp>/drex_ocl_<hash>.bin` on first run and reloaded via `clCreateProgramWithBinary` on every subsequent run.
2. **Persistent `WeightShardCache`:** Owned by `DrexRuntime`; once a layer's `(weight_ptr, backend, row_begin, row_count)` shard is uploaded/packed on the first call, every subsequent token reuses the resident handle in $O(1)$ hash-map lookup time.
3. **Android Benchmark Pre-Warm (`android/app/src/main/cpp/drex_jni.cpp`):** Inside `nativeRunBenchmark`, DREX executes a 2-token silent warmup pass (`prefill` + `decode`) and resets the KV cache **before** starting `t0` (`steady_clock::now()`), ensuring TTFT and ITL reflect pure steady-state compute + memory speed.

---

