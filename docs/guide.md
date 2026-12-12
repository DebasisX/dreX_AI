# dreX_AI: The Complete Engineering Book

A complete, beginner-friendly, ultra-detailed engineering guide to **dreX_AI** — grounded directly in the source code and covering AI & LLM theory, C++23 foundations, end-to-end execution flow, hardware profiling, compute kernels, x86/ARM64 architectures, parallelization, loaders/APIs/runtime, extending the library, and setup/build/run guides.

## Table of Contents
1. **Book 1:** Theory — AI, LLMs, Inference & C++23 From Scratch
2. **Book 2:** End-to-End Flow — From Disk & Hardware Probe to Token Output
3. **Book 3:** Implementation & Architecture — Codebase & Core Types
4. **Book 4:** Hardware Profiling & Compile-Time Decisions
5. **Book 5:** Kernels — GEMM, GEMV, Pack-B, VNNI & Transformer Ops
6. **Book 6:** Optimization & Hardware Architectures (x86_64 & ARM64)
7. **Book 7:** Parallelization — ThreadPool, P/E Cores, Work-Stealing & NUMA
8. **Book 8:** Loaders, APIs & Runtime
9. **Book 9:** Extending dreX_AI — Kernels, Components, Models & Standards
10. **Book 10:** Setup, Installation, Build & Run Guide

---
# Book 1: Theory â€” AI, LLMs, Inference & C++23 From Scratch

Welcome to **Book 1** of the **dreX_AI** complete engineering guide. This book assumes **zero prior knowledge** of Artificial Intelligence, Large Language Models (LLMs), or C++. Every concept is built from first principles and tied directly to the exact files and symbols in `dreX_AI`.

---

## 1. What is an LLM and What is "Inference"?

A **Large Language Model (LLM)** is a mathematical function that takes a sequence of text (your prompt) and predicts the **next piece of text** (a **token**), one token at a time.

- **Training** (done offline on massive GPU clusters) adjusts billions of floating-point numbers called **weights** until the model predicts human language accurately. Those weights are saved to disk as `.gguf` or `.safetensors` files.
- **Inference** is loading those frozen weights and executing the forward pass on your device's CPU (phone, laptop, or server) â€” **100% offline, zero GPU required**.

### Tokens: How AI Reads Text
Computers operate on integers, not characters. A **Byte-Pair Encoding (BPE) tokenizer** (`android/app/src/main/cpp/bpe_tokenizer.hpp`, `drex::BpeTokenizer`) splits text into sub-word chunks:
- `"Hello, world!"` â†’ `[9707, 11, 1879, 0]`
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
- All $M$ tokens are projected through every layer simultaneously: `[M, K] Ã— [N, K]^T â†’ [M, N]`.
- This is **GEMM (General Matrix-Matrix Multiplication)**.
- **Bottleneck:** **Compute-bound** â€” each weight read from RAM is reused across all $M$ tokens, so performance is limited by CPU math throughput (GFLOP/s).
- **Metric:** **TTFT (Time To First Token)** in milliseconds, and `prefillTokSec`.

### Phase 2: Decode (`DrexRuntime::decode_next` in `src/runtime.cpp`)
- The model generates **1 token at a time** ($M = 1$).
- Each linear projection multiplies a single vector `[1, K]` by `[N, K]^T`: **GEMV (General Matrix-Vector Multiplication)**.
- **Bottleneck:** **Memory-bandwidth-bound** â€” every weight in the model must be streamed from DRAM just to process 1 token.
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
   - Final `RMSNorm` on the last token â†’ projects to `vocab_size` logits (e.g., 151,936) â†’ `SamplingParams` (`temperature`, greedy argmax when `temperature == 0.0f`).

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

# Book 2: End-to-End Flow â€” From Disk & Hardware Probe to Token Output

This book traces the **exact execution path** through `dreX_AI`, naming the exact files, classes, and methods involved at every step.

---

## 1. Stage A: Hardware Probe â†’ `drex_hw_profile.json` â†’ `drex_compiled_config.hpp`

1. **Live Probe (`HardwareProfile::probe_live()` in `src/hw_profile.cpp`):**
   - Reads CPU ISA flags (`CPUID`/`XGETBV` on x86, `getauxval` on ARM64), physical/logical cores, P-core vs E-core topology, L1d/L2/L3 cache sizes, RAM, and NUMA nodes.
   - Calls `compute_roofline_metrics()` to compute `ridge_ai_bf16`, `ridge_ai_q8`, `ridge_batch_bf16`, `ridge_batch_q8`, and `machine_tier`.
2. **Autotuner (`tools/drex_probe.cpp` or `drex::run_device_profiler()` in `android/app/src/main/cpp/hw_profiler_bridge.hpp`):**
   - Sweeps `gemm_mr Ã— gemm_nr`, `k_unroll`, `tile_mc Ã— tile_kc`, `e_to_p_ratio`, `gemv_nr`, `optimal_gemv_threads`, `prefetch_distance_bytes`, `pack_b`, and `pack_vnni`.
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
     - If `.gguf`: opens `GgufArchive::open(model_path, opts_.prefetch_mmap)` â†’ `ModelConfig::from_gguf(*garch)` â†’ `ModelRegistry::instance().create_from_gguf(...)`.
     - If directory: checks for `.gguf` + `config.json` or `SafetensorsArchive::open(...)`.
   - Inside `Qwen2Model::load(...)` (`src/models/qwen2.cpp`), weights are converted/packed into `QuantLinearWeight` arenas (`convert_and_pack_weight` in `quant_weights.hpp` / `pack_b.hpp`) and `KVCache` is allocated.

---

## 3. Stage C: Android / JNI Call Flow (`drex_jni.cpp` & `DrexViewModel.kt`)

1. User taps **Send** in `ChatScreen.kt` â†’ `DrexViewModel.sendMessage(userText)` (`DrexViewModel.kt`).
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

# Book 3: Implementation & Architecture â€” Codebase & Core Types

This book documents the internal C++23 architecture of `dreX_AI`, file by file.

---

## 1. Core Primitives (`include/drex/core/`)

### `types.hpp`
- **`struct bf16`:** Exact 2-byte `uint16_t bits` storage (`static_assert(sizeof(bf16) == 2)`). `from_float(float)` implements IEEE-754 round-to-nearest-even (RNE) and canonical qNaN (`0x7FC0U`).
- **`AlignedAllocator<T, Alignment = 64>`:** Allocates 64-byte cache-line-aligned memory via `numa::alloc_on_node()` and frees via `numa::free_on_node()`.
- **`aligned_vector<T>`:** `std::vector<T, AlignedAllocator<T, 64>>` â€” replaces custom matrix classes.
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

# Book 4: Hardware Profiling & Compile-Time Decisions

This book documents `include/drex/core/hw_profile.hpp`, `src/hw_profile.cpp`, `include/drex/core/compiled_config.hpp`, `include/drex/core/planner.hpp`, `tools/drex_probe.cpp`, and `android/app/src/main/cpp/hw_profiler_bridge.hpp`.

---

## 1. Live Hardware Probing (`HardwareProfile::probe_live()` in `src/hw_profile.cpp`)

`probe_live()` detects CPU capabilities, cache hierarchy, and hybrid core topology at runtime:

- **ISA Detection:**
  - `probe_x86_isa(p)`: Uses `__cpuid` / `__cpuidex` and `_xgetbv(0)` to check OSXSAVE, AVX2, FMA, AVX-VNNI, AVX-512F/BW/VL/VNNI/BF16, Intel AMX (`has_amx_tile`, `has_amx_bf16`, `has_amx_int8`), and `is_amd` / `amd_zen_gen`.
  - `probe_arm_isa(p)`: Uses `getauxval(AT_HWCAP)` / `AT_HWCAP2` (and compile-time `__ARM_FEATURE_*` macros) to set `has_neon`, `has_neon_dotprod`, `has_neon_i8mm`, `has_neon_bf16`, `has_sve`, `has_sve2`, `has_sve_bf16`, `has_sve_i8mm`, and `sve_vl_bits`.
- **Topology & Hybrid P/E Cores:**
  - On Windows: `GetLogicalProcessorInformationEx` reads `EfficiencyClass`, `RelationCache`, and `RelationNumaNode`.
  - On Linux/Android: Scans `/sys/devices/system/cpu/cpu*` for `cpufreq/cpuinfo_max_freq` and `/sys/devices/cpu_atom/cpus`. Any core with `max_freq < 0.82 * global_max_freq` is classified as `CoreKind::Efficiency`.
  - *Android fix:* On `__ANDROID__`, `probe_live()` keys `phys_to_cpu` by `(0, cid)` instead of `(physical_package_id, core_id)` because Qualcomm ARM64 SoCs can repeat `core_id` across clusters, which would otherwise drop Prime cores. It also sets `p.no_sleep = false` on Android to prevent idle thermal throttling.
- **Caches & RAM:** Reads `/sys/devices/system/cpu/cpu0/cache` (L1d, L2, L3) and `/proc/meminfo` (`MemTotal`).

---

## 2. The Autotuner (`hw_profiler_bridge.hpp` & `tools/drex_probe.cpp`)

`drex::run_device_profiler(out_json, on_progress)` benchmarks representative Qwen2.5-0.5B dimensions (`M=48, N=896, K=896` and 32 MB cold-DRAM):
1. **GEMM `MR Ã— NR`:** Sweeps `{4,3}, {4,4}, {6,4}, {4,6}` via `bench_gemm_cfg()`.
2. **K-Unroll:** Sweeps `bench_gemm_unroll_cfg<1/2/4>()`.
3. **Cache Blocking:** Sweeps `kc âˆˆ {128, 256, 512}` Ã— `mc âˆˆ {32, 64}`.
4. **P-core vs E-core Ratio (`e_to_p_ratio`):** Benchmarks 1 P-core vs 1 E-core (`32Ã—512Ã—896`) and clamps `e_to_p_ratio` to `[0.15, 1.0]`.
5. **Cold-DRAM GEMV:** Sweeps `gemv_nr âˆˆ {4, 8}`, thread counts `1..physical_cores`, `prefetch_distance_bytes âˆˆ {0, 128, 256, 512}`, and `pack_b` (`packed_bw > best_bw * 1.02`).
6. **VNNI-2 / VNNI-4:** Benchmarks `BF16_VNNI2` and `Q8_VNNI4` vs unpacked `BF16` and `GGUF_Q8_0` (`pack_vnni`).
7. Saves `drex_hw_profile.json`.

---

## 3. Compile-Time Config & `RuntimePlanner`

- `include/drex/core/compiled_config.hpp`: Includes `drex_compiled_config.hpp` if present (`DREX_COMPILED_PROFILE_PRESENT == 1`), exposing `constexpr` constants (`kMr`, `kNr`, `kGemvNr`, `kUnroll`, `kPrefetchBytes`, `kMc`, `kNc`, `kKc`, `kPackB`, `kPackVnni`, `kNoSleep`, `kThreads`, `kPeRatioPct`, `kMachineTier`).
- `include/drex/core/planner.hpp`: `RuntimePlanner::plan_gemm(M, N, K)` and `plan_gemv(N, K)` compute `OpPlan` (`num_threads`, `mc`, `nc`, `kc`, `mr`, `nr`, `prefetch_bytes`, `compute_bound`). If `flops < 2e5`, `num_threads = 1` to avoid thread-wake overhead.


---

# Book 5: Kernels â€” GEMM, GEMV, Pack-B, VNNI & Transformer Ops

This book documents `include/drex/core/gemm.hpp`, `microkernels.hpp`, `pack_b.hpp`, `quant_weights.hpp`, `simd_ops.hpp`, and `amx_kernels.hpp`.

---

## 1. GEMM & GEMV Dispatch (`gemm.hpp` & `quant_weights.hpp`)

- **`drex::ops::linear_bf16_out(...)`:** Unpacked `bf16` linear projection.
- **`drex::ops::linear_quant_bf16_out(...)`:** Unified entry point for `QuantLinearWeight`:
  - Dispatches `M == 1` to the **GEMV** path (`optimal_gemv_threads`, `gemv_nr` row unrolling).
  - Dispatches `M > 1` to the **3-level cache-blocked GEMM** path (`MC Ã— KC` in L2, `NC Ã— KC` in L3, `MR Ã— NR` register tile).

---

## 2. Pack-B & VNNI-2 / VNNI-4 (`pack_b.hpp`)

`convert_and_pack_weight(src, target_fmt, pack_b, arena, pool, nr)` reorders weight matrices `[N, K]` into `NR`-wide contiguous panels:
- **Why:** Eliminates stride jumps across `NR` rows during the `K`-loop, turning `NR` scattered streams into 1 sequential stream for the hardware prefetcher.
- **`BF16_VNNI2`:** Pairs adjacent `bf16` elements along `K` for `vdpbf16ps` (AVX-512 BF16) and `vbfmmlaq_f32` (ARM64 BF16).
- **`Q8_VNNI4`:** Packs 4 `int8` elements along `K` for `vpdpbusd` (AVX-VNNI / AVX-512 VNNI), `vdotq_s32` (ARM64 DotProd), and `vmmlaq_s32` (ARM64 I8MM).

---

## 3. Microkernels (`microkernels.hpp` & `amx_kernels.hpp`)

- `gemm_nt_micro_f32_bf16<MR, NR, UNROLL>`: Accumulates an `MR Ã— NR` `f32` tile in SIMD registers (`zmm` on AVX-512, `ymm` on AVX2, `float32x4_t` on NEON, `svfloat32_t` on SVE/SVE2) with software prefetching (`PREFETCH_BYTES`).
- `amx_kernels.hpp`: Uses Intel AMX 2D tile registers (`_tile_loadd`, `_tile_dpbf16ps`, `_tile_dpbssd`, `_tile_stored`) for $16 \times 16$ / $16 \times 32$ matrix tiles.

---

## 4. Elementwise & Attention Kernels (`simd_ops.hpp` & `components/`)

- `rms_norm.hpp`: Vectorized `f32` sum-of-squares + `rsqrt` + `bf16` weight scaling.
- `rope.hpp`: Applies rotary `cos`/`sin` pairs to `Q` and `K` heads.
- `swiglu_ffn.hpp`: Computes `silu(gate) * up` using vectorized `expf` approximation.
- `gqa_attention.hpp`: Flash-style online softmax over `KVCache` `[batch, layer, kv_head, seq, head_dim]` without materializing `[seq, seq]`.


---

# Book 6: Optimization & Hardware Architectures (x86_64 & ARM64)

This book documents the ISA-specific compiler flags (`CMakeLists.txt`, `android/app/src/main/cpp/CMakeLists.txt`) and architectural optimizations across x86_64 and ARM64.

---

## 1. x86_64 ISA Ladder (`CMakeLists.txt`)

- **`amx` / `amx_bf16` / `amx_int8`:** `-march=native -mamx-tile -mamx-bf16 -mamx-int8 -mavx512bf16 -mavx512vnni`
- **`avx512_bf16` / `avx512_vnni` / `avx512`:** 512-bit `zmm` registers with `vdpbf16ps` / `vpdpbusd`.
- **`avx2_vnni` / `avx2`:** `-mavx2 -mfma -mf16c` (+ `-mavxvnni`).
- **`amd`:** `-march=native -mtune=native` for AMD Zen1â€“Zen5.

---

## 2. ARM64 ISA Ladder (`CMakeLists.txt` & `android/app/src/main/cpp/CMakeLists.txt`)

- **`neon`:** `-march=armv8.2-a+fp16`
- **`neon_dotprod`:** `-march=armv8.2-a+dotprod+fp16` (`vdotq_s32` / `sdot`)
- **`neon_i8mm`:** `-march=armv8.6-a+dotprod+i8mm+bf16` (`vmmlaq_s32` / `smmla`, `vbfmmlaq_f32` / `bfmmla`) â€” used by `android/app/src/main/cpp/CMakeLists.txt` for flagship Android SoCs like Snapdragon 8 Elite (S25 Ultra).
- **`sve` / `sve2`:** `-march=armv8.2-a+sve+dotprod+fp16` and `-march=armv9-a+sve2+bf16+i8mm`.

---

## 3. Android Release & Thermal Optimization

1. **Release + `NDEBUG`:** `android/app/build.gradle.kts` signs `release` with debug keys for direct installation, and `android/app/src/main/cpp/CMakeLists.txt` defines `NDEBUG` with `-O3 -ffast-math -fno-math-errno -funroll-loops -fomit-frame-pointer`.
2. **Spin-Then-Park (`no_sleep_ = false` on `__ANDROID__`):** Prevents 7 background worker threads from spinning at 100% CPU while idle between messages, eliminating thermal throttling on mobile SoCs while keeping `kSpinIterations = 40000` for zero-latency wakeup during active token generation.


---

# Book 7: Parallelization â€” ThreadPool, P/E Cores, Work-Stealing & NUMA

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

# Book 9: Extending `dreX_AI` â€” Kernels, Components, Models & Standards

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

# Book 10: Setup, Installation, Build & Run Guide

This book provides step-by-step instructions for setting up, building, and running **dreX_AI** across **Windows**, **Linux (x86_64 & ARM64)**, and **Android**.

---

## 1. Requirements

### Desktop / Server (C++23 Core & Tools)
- **Compiler:** C++23-capable compiler (MSVC 2022+, Intel oneAPI `icx`/`dpcpp`, GCC 13+, or Clang 17+).
- **CMake:** `3.25` or newer (`CMakeLists.txt`).
- **Build tool:** Ninja or Make (Linux), or Visual Studio / Ninja (Windows).
- **Optional:** OpenMP (`-DDREX_ENABLE_OPENMP=ON`), `libnuma-dev` on multi-socket Linux servers.

### Android (APK + Native JNI)
- **Android SDK:** `compileSdk = 35`, `minSdk = 29`, `targetSdk = 35` (`android/app/build.gradle.kts`).
- **Android NDK:** `r27c` (`27.2.12479018`).
- **Gradle:** `8.10.2` (or Android Studio).
- **JDK:** Java 17.
- **Device:** ARM64 (`arm64-v8a`) Android 10+ device (e.g., Samsung Galaxy S25 Ultra).

---

## 2. Building & Running on Windows

Use the provided batch scripts in the repository root:
```bat
build.bat
```
- Configures CMake in `Release` mode (with `DREX_BUILD_SHARED=ON`, `DREX_BUILD_TESTS=ON`, `DREX_BUILD_TOOLS=ON`) and builds `drex_v3.dll`, `drex_probe.exe`, `drex_cli.exe`, and `test_drex_v3.exe`.
- Run hardware profiler & inference:
  ```bat
  run.bat
  bench.bat
  ```
- Override target ISA if needed:
  ```bat
  cmake -S . -B build -DDREX_ISA=avx512_bf16
  cmake --build build --config Release
  ```

---

## 3. Building & Running on Linux (x86_64 & ARM64)

```bash
chmod +x build.sh run.sh bench.sh
./build.sh
```
- **Target ISA overrides (`-DDREX_ISA=...`):**
  - Intel Server: `amx`, `avx512_bf16`, `avx512_vnni`, `avx512`
  - Mainstream x86: `avx2_vnni`, `avx2`
  - AMD Ryzen / EPYC: `amd`
  - ARM64: `sve2`, `sve`, `neon_i8mm`, `neon_dotprod`, `neon`
- **Autotune for your exact machine:**
  ```bash
  ./build/drex_probe --out drex_hw_profile.json
  ./build/drex_cli --model path/to/model.gguf --profile drex_hw_profile.json
  ```

---

## 4. Building & Running on Android

### Option A: Build the Full APK (`dreX_AI.apk`)
```powershell
cd android
C:\Gradle\gradle-8.10.2\bin\gradle.bat assembleRelease
```
- Output: `android/app/build/outputs/apk/release/app-release.apk` (signed with debug keys for direct installation).
- Install on your phone via USB:
  ```powershell
  adb install -r android\app\build\outputs\apk\release\app-release.apk
  ```
- Inside the app:
  1. Open **Models** tab â†’ download a GGUF model (e.g., Qwen2.5-0.5B) and tap **Load**.
  2. Open **Peak Mode** tab â†’ tap **Auto Tune** once to generate `drex_hw_profile.json` for your phone.
  3. Open **Chat** tab to run 100% offline inference.

### Option B: Build Standalone Android Native Library (`libdrex_v3.so`)
```bat
set ANDROID_NDK_HOME=C:\android-ndk-r27c
build-android.bat shared
```
(Or `./build-android.sh` on Linux/macOS.)


---

## 5. Complete Feature Reference & How to Enable Them

| Feature | What It Does | How to Enable |
|---|---|---|
| **Peak Performance Mode** | Applies `drex_hw_profile.json` (tuned `MRÃ—NR`, `MC/NC/KC`, `gemv_nr`, `Pack-B`, `VNNI`, and optimal thread counts). | **Android:** Peak Mode tab â†’ toggle **Peak Performance Mode** & tap **Auto Tune**. **C++:** Pass `opts.hw_profile_path` to `DrexRuntime`. |
| **Pack-B (`pack_b`)** | Reorders weight matrices into contiguous `NR`-wide panels at load time so the hardware prefetcher streams sequentially. | **Env:** `DREX_PACK_B=1` \| **C++:** `opts.pack_b = true` \| **Profile:** `"pack_b": true` |
| **VNNI-2 / VNNI-4 (`pack_vnni`)** | Interleaves `BF16` pairs (`BF16_VNNI2`) or `INT8` quads (`Q8_VNNI4`) for single-instruction dot-product / matrix-multiply (`vdpbf16ps`, `vpdpbusd`, `sdot`, `smmla`). | Enabled automatically when `drex_probe` / Auto Tune detects speedup (`pack_vnni = true`). |
| **Quantization (`Q8_0`, `Q4_0`, `BF16`)** | Shrinks weights from 4 bytes (`f32`) to ~1.06 B (`Q8_0`) or ~0.56 B (`Q4_0`), multiplying decode tok/s on memory-bound CPUs. | Load a `.gguf` quantized model, or set `DREX_DTYPE=q8_0` / `q4_0` / `bf16`. |
| **Compile-Time Profile (`drex_compiled_config.hpp`)** | Bakes `kMr`, `kNr`, `kGemvNr`, `kUnroll`, `kPackB`, `kThreads` as `constexpr` constants so `if constexpr` eliminates runtime branches. | Run `drex_probe` and place `drex_compiled_config.hpp` in `${CMAKE_BINARY_DIR}/generated`. |
| **Speculative Decoding + N-Gram Draft** | Predicts multiple draft tokens per step and verifies them in one batched pass (`draft_model_` or zero-RAM `draft_ngram_lookup`). | **C++:** Call `rt->load_draft_model(path)` then `rt->generate(...)` (n-gram lookup activates automatically in `generate_speculative`). |
| **Batched Inference (`B >= 1`)** | Processes multiple prompts/sequences simultaneously (`prefill_batch`, `decode_batch`, `generate_batch`) to turn memory-bound decode into compute-bound GEMM. | **C++:** `opts.max_batch_size = B` \| **C API:** `drex_prefill_batch` / `drex_decode_batch` / `drex_generate_batch`. |
| **NUMA-Aware Memory (`numa_aware`)** | Binds `aligned_vector` and `KVCache` pages (`commit_by_kv_head`) to local NUMA nodes on multi-socket servers. | Detected automatically on multi-node Linux (`numa_nodes > 1`) when `libnuma` is installed. |
| **Zero-Sleep / Spin-Then-Park (`no_sleep`)** | `no_sleep = true` keeps workers spinning on `generation_` for sub-microsecond wakeup on servers; `no_sleep = false` (forced on Android) spins `40000` iters during active tokens then parks at 0% CPU when idle. | **Env:** `DREX_NO_SLEEP=1` or `0` (desktop/server). |
| **Android Benchmark (TTFT & ITL)** | Measures Time-To-First-Token (`ttftMs`), average/p50/p95/min/max Inter-Token Latency (`itlMs`), `prefillTokSec`, and `decodeTokSec`. | **Android:** Benchmark tab â†’ **Run Benchmark**. |
| **HuggingFace GGUF Browser** | Searches HuggingFace for GGUF models, lists quantizations, and downloads directly to on-device `modelsDir`. | **Android:** Models tab â†’ Search or pick from curated catalog. |

