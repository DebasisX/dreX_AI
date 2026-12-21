# Theory: LLM inference, hardware and C++ from zero

No prior knowledge is assumed: every term is explained before it is used. Part 1 builds the concepts
(tokens, transformers, KV cache, prefill vs decode, quantization, CPU facts, the C++ you need). Part 2
walks through the same ideas again, pointing at the code that implements each one.

## Part 1: concepts

### 1.1 What is a Large Language Model (LLM)?

An LLM is a **giant mathematical function**. You give it a list of numbers (representing text) and it returns, for each possible next word-piece, a **score**. The highest-scoring piece is (usually) the answer. To write a paragraph, we call the function repeatedly, each time appending the chosen piece to the input. This loop is called **autoregressive generation**.

The function's behaviour is determined by **weights** (also called parameters): billions of stored numbers learned during training. "Qwen2.5-0.5B" means ~0.5 billion (500 million) weights. A weight file is basically a giant list of numbers plus a table of contents saying which numbers belong to which part of the model.

**Inference** = running the already-trained function (what this repo does).
**Training** = adjusting the weights (NOT done here).

### 1.2 Tokens and the tokenizer

Computers cannot do math on letters, so text is chopped into **tokens**: frequently-occurring chunks such as `"Hello"`, `" world"`, `"ing"`, `"\n"`. Each token has an integer **id**. Vocabularies range from 32K–128K (Mistral/Llama) up to ~151K (Qwen) and ~256K (Gemma).

* **Tokenizer encode**: `"Hello world"` -> `[9707, 1879]`
* **Tokenizer decode**: ids -> text

DREX's native `BpeTokenizer` (`drex/loader/tokenizer/bpe_tokenizer.hpp`) supports both major tokenizer families directly from GGUF or HuggingFace `tokenizer.json`:
1. **Byte-Level BPE (Qwen 2–3.8, Llama 3–4, DeepSeek, Phi-4):** Splits text into pieces (words, digits, punctuation, whitespace), maps raw bytes to GPT-2 Unicode codepoints, and greedily merges adjacent pairs using the ranked `merges` list.
2. **SentencePiece (`▁` + `<0xXX>`) (Gemma 1–3, Mistral, Phi-3):** Replaces spaces with the metaspace prefix `▁` (`U+2581`), splits using `merges` or greedy longest-prefix vocabulary matching, and encodes rare/control bytes via `<0xXX>` byte tokens.

Special control tokens (such as `<|im_start|>`, `<|im_end|>`, `<|eot_id|>`, `<end_of_turn>`, `</s>`, `[INST]`) are matched literally *before* chunk encoding.

**Why it matters for accuracy:** if your tokenizer produces different ids than the one used in training, the model sees "slightly wrong" input and answers degrade. (We hit this on Android early on; see `docs/08`.)

### 1.3 Chat formats (ChatML & family templates)

Chat models are trained with family-specific templates (for example ChatML `<|im_start|>role ... <|im_end|>` for Qwen/Phi-4, header tags for Llama 3, or `<start_of_turn>role ... <end_of_turn>` for Gemma). For example, **ChatML** wraps turns like:

```
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
Hi!<|im_end|>
<|im_start|>assistant
```
The model continues after the last line. When done, it emits its stop/EOS token (`<|im_end|>`, `<|eot_id|>`, `<end_of_turn>`, or `</s>`). Generation halts on any recognized stop token.

### 1.4 Vectors, matrices, and the one operation that matters

* A **vector** is a list of numbers, e.g. 896 numbers for one token inside Qwen2.5-0.5B (`hidden_size = 896`).
* A **matrix** is a table of numbers. A weight matrix `W` has shape `[N, K]` (N rows, K columns).
* **Matrix-vector product (GEMV)**: `y = W * x` — each output is a dot product of one row of W with x. Cost: `N*K` multiply-adds, and you must **read all N*K weights** from memory.
* **Matrix-matrix product (GEMM)**: do many x's at once (`M` of them): `Y[M,N] = X[M,K] * W^T`. Each weight read is reused M times.

> 95%+ of LLM inference time is GEMV/GEMM. This repo = "the fastest GEMV/GEMM possible on each CPU, plus everything needed to feed them."

In this code the convention is **`A * W^T`** where `W` is stored as `[N, K]` row-major ("NT" = A normal, B transposed). That matches how HuggingFace stores `nn.Linear` weights.

### 1.5 Anatomy of a transformer layer

Qwen2.5-0.5B has 24 identical layers. Each layer does:

```
x  ──► RMSNorm ──► Attention(Q,K,V + RoPE + KV cache) ──► (+ residual add) ──►
   ──► RMSNorm ──► MLP (SwiGLU: gate, up, down) ────────► (+ residual add) ──► next layer
```

| Part | Plain-English meaning | Where in repo |
|------|----------------------|---------------|
| **Embedding** | Table lookup: token id -> vector | `drex/models/layers/embedding.hpp` |
| **RMSNorm** | Rescale a vector so its root-mean-square is 1, then multiply by learned gains. Keeps numbers stable. | `drex/models/layers/rms_norm.hpp`, `drex/kernels/cpu/kernels.hpp` |
| **Q, K, V projections** | Three matrix multiplies producing "query", "key", "value" vectors per token | `gqa_attention.hpp` |
| **RoPE (rotary position embedding)** | Rotates Q and K by an angle depending on token position so the model knows word order | `drex/models/layers/rope.hpp` |
| **Attention** | For each token: compare its Q with all earlier K's (dot products) -> softmax -> weighted sum of V's. "Which earlier words matter for me?" | `drex/kernels/cpu/kernels.hpp` (`flash_gqa_bf16`) |
| **GQA (grouped-query attention)** | Many query heads share fewer K/V heads (e.g. 14 Q heads, 2 KV heads) to shrink memory | `gqa_attention.hpp` |
| **Output projection (Wo)** | Mix the heads back together | `gqa_attention.hpp` |
| **MLP / SwiGLU** | `down( silu(gate(x)) * up(x) )` — the "thinking" feed-forward block, ~2/3 of all weights | `drex/models/layers/swiglu_ffn.hpp` |
| **LM head** | Final matrix `[vocab, hidden]` turning the last vector into a score per vocabulary token | `drex/models/layers/lm_head.hpp` |

After the last layer: final RMSNorm -> LM head -> pick a token.

#### Sampling (choosing the token)
* **Greedy / argmax** (`temperature = 0`): always pick the highest score. Deterministic, and the fastest path (no score vector written).
* **Temperature sampling**: divide scores by `T`, turn into probabilities (softmax), keep top-k (`top_k=40`) and top-p (`top_p=0.9`), then randomly pick. Higher T = more random. Code: `LmHead::sample_from_logits`.

### 1.6 The KV cache (why generation isn't quadratic)

For every token and every layer, attention needs that token's **K** and **V** vectors. They never change once computed, so we store them: the **KV cache**. When generating token #500 we compute K,V only for the new token and *read* the other 499 from the cache. Without this, we'd recompute everything every step.

Layout here: `[batch, layer, kv_head, position, head_dim]`, stored in `bf16` (see `drex/models/layers/kv_cache.hpp`). `rewind(n)` simply shortens the recorded length — an O(1) "undo", used by speculative decoding.

### 1.7 Prefill vs decode (two very different workloads)

| | **Prefill** | **Decode** |
|---|---|---|
| What | Process the whole prompt at once | Generate one new token |
| Matrix shape | `M = prompt_len` (many rows) -> **GEMM** | `M = 1` -> **GEMV** |
| Bottleneck | **Compute-bound** (CPU math units) | **Memory-bound** (RAM bandwidth) |
| Metric | **TTFT** (time to first token) | **ITL** (inter-token latency), tok/s |

**Memory-bound explained.** To produce 1 token we must stream *every weight* from RAM once. A 0.5B model in 16-bit is ~1 GB. If RAM delivers 30 GB/s, the theoretical max is ~30 tokens/s no matter how fast the CPU math is. Therefore the **only** ways to go faster in decode are: read fewer bytes (**quantization**), read more efficiently (**packing, prefetch, all cores**), or reuse each read for several tokens (**batching / speculative decoding**).

This is the single most important idea in the repo. The **roofline model** (doc 04) formalises it.

### 1.8 Number formats and quantization

| Format | Bits | Notes |
|--------|------|-------|
| `f32` | 32 | Full precision, big |
| `f16` | 16 | IEEE half |
| `bf16` | 16 | "Brain float": same range as f32, fewer mantissa bits. Cheap conversion: it is just the top 16 bits of an f32 (see `struct bf16` in `drex/common/types.hpp`). The engine's default activation/weight type |
| `Q8_0` | ~8.5 | 32 weights per block: one fp16 scale + 32 int8 |
| `Q4_0` | ~4.5 | 32 weights per block: fp16 scale + 16 bytes of 4-bit pairs |
| `Q4_K`/`Q5_K`/`Q6_K` | 4.5–6.6 | 256-weight "super-blocks" with sub-scales (llama.cpp "K-quants") |

**Quantization** = store weights with fewer bits plus a scale: `w ≈ scale * q`. Smaller file -> fewer bytes read per token -> faster decode (memory-bound!), at some accuracy cost. A 0.5B model suffers more from aggressive quantization than a 7B model, so for tiny models prefer `Q8_0` for quality.

**Activation quantization.** For int8 dot-product instructions, the *input vector* is also quantized per 32-element block on the fly (`ActBlockQ8` / `VnniActBlockQ8`: scale `d`, `qs[32]`, plus precomputed sums for zero-point correction).

### 1.9 CPU facts you need

* **SIMD** (Single Instruction, Multiple Data): one instruction processes a vector of numbers (e.g. 16 floats with AVX-512, 4 with ARM NEON). Using SIMD is a 4–16x speed-up.
* **Instruction sets (ISA)** used: x86 `AVX2`, `AVX-512`, `AVX-512 VNNI/BF16`, `AMX`; ARM `NEON`, `dotprod`, `i8mm`, `bf16`, `SVE`, `SVE2`. "Dot-product" instructions (VNNI, dotprod, i8mm) multiply int8 pairs and accumulate in one step — ideal for quantized weights.
* **Cache hierarchy**: L1 (tiny, fastest) -> L2 -> L3 -> RAM (slowest). Code should reuse data while it is in cache (**cache blocking / tiling**) and tell the CPU what's coming (**prefetch**).
* **Cores**: phones/new laptops have **P-cores** (fast) and **E-cores** (slow, efficient). Splitting work evenly makes you wait for the slow cores -> hence weighted work-stealing.
* **NUMA**: multi-socket servers where each CPU has "local" RAM; remote RAM is slower.

### 1.10 C++ you need to read this repo

You do not need to master C++; recognise these patterns:

| Pattern | Meaning |
|---------|---------|
| `#pragma once` | Include this header only once |
| `namespace drex { ... }` | Everything lives in the `drex` namespace |
| header-only (`.hpp`) | Most kernels are in headers, compiled into whoever includes them. `.cpp` files exist for heavy classes (`drex/execution/runtime.cpp`, `decoder.cpp`, `drex/profiler/hw_profile.cpp`, `drex/common/parallel.cpp`) |
| `template <size_t NR, size_t K_UNROLL>` | Compile-time parameters: the compiler generates a specialised copy per value (no runtime `if`) |
| `if constexpr (...)` | Branch resolved at compile time; dead branch is deleted |
| `inline constexpr` constants (namespace `cfg`) | Values baked at build time (`cfg::kMr`, `cfg::kUnroll`...) |
| `#if defined(__AVX512F__) ... #elif defined(__ARM_NEON) ... #else ... #endif` | Compile a different implementation per CPU. Compiler flags like `-march=...` decide which branch exists |
| `std::span<T>` | A pointer + length view (no ownership) |
| `mdspan2d<T>` | A 2-D view over a flat buffer: `.extent(0)` rows, `.extent(1)` cols, `.data_handle()` raw pointer |
| `aligned_vector<T>` | `std::vector` whose memory is 64-byte aligned (cache-line / SIMD friendly) |
| `Result<T>` / `Status` | `std::expected<T, Error>` — functions return a value *or* an error; check with `if (!r)` |
| `noexcept` | "Never throws" — hot paths use no exceptions |
| `__restrict` | Promise: pointers don't overlap -> compiler can optimise harder |
| `alignas(64)` | Align to a cache line; used to avoid "false sharing" between threads |
| SIMD intrinsics `_mm512_fmadd_ps`, `vfmaq_f32`, `svmla_f32_m` | Direct CPU instructions. Prefix tells the family: `_mm512` AVX-512, `_mm256` AVX2, `v...q_` NEON, `sv...` SVE |
| `std::mmap` / `MmapFile` | Map a file into memory so the OS pages it in lazily; "zero-copy" |

#### Sizeless SVE types (a gotcha we hit)
ARM SVE vectors (`svfloat32_t`) have a length unknown at compile time, so you **cannot** put them in arrays or structs. `svfloat32_t acc[NR]` fails to compile; use separate named variables (`acc0..acc3`). See `microkernels.hpp` `gemv_nt_micro_f32_bf16`.

### 1.11 How a number gets from disk to answer (cheat sheet)

1. `MmapFile` maps `model.gguf`/`model.safetensors`.
2. `GgufArchive` / `SafetensorsArchive` parse the header: a table `name -> (dtype, shape, byte offset)`.
3. `QuantLinearWeight` wraps a pointer into the mmap'd bytes + format + shape (no copy).
4. `convert_and_pack_weight` optionally re-quantizes/re-packs into a faster layout.
5. Each decode step: embedding lookup -> 24 layers -> final norm -> LM head argmax.
6. Tokenizer turns the id back into text.

## Part 2: the concepts in the code

### 2.1 What is an LLM and What is "Inference"?

A **Large Language Model (LLM)** is a mathematical function that takes a sequence of text (your prompt) and predicts the **next piece of text** (a **token**), one token at a time.

- **Training** (done offline on massive GPU clusters) adjusts billions of floating-point numbers called **weights** until the model predicts human language accurately. Those weights are saved to disk as `.gguf` or `.safetensors` files.
- **Inference** is loading those frozen weights and executing the forward pass on your device's CPU (phone, laptop, or server) — **100% offline, zero GPU required**.

#### Tokens: How AI Reads Text
Computers operate on integers, not characters. `drex::BpeTokenizer` (`drex/loader/tokenizer/bpe_tokenizer.hpp`) supports both **Byte-Level BPE** (Qwen 2–3.8, Llama 3–4, DeepSeek, Phi-4) and **SentencePiece (`▁` + `<0xXX>`)** (Gemma 1–3, Mistral, Phi-3), splitting text into sub-word token IDs:
- `"Hello, world!"` → `[9707, 11, 1879, 0]`
- Control/stop tokens (`<|im_start|>`, `<|im_end|>`, `<|eot_id|>`, `<end_of_turn>`, `</s>`) wrap multi-turn chats (e.g., **ChatML** via `ChatRepository.buildChatMlPrompt` in `android/app/src/main/java/com/drex/ai/data/ChatRepository.kt`):
  ```text
  <|im_start|>user
  Explain quantum entanglement<|im_end|>
  <|im_start|>assistant
  ```
- During streaming generation, `BpeTokenizer::StreamDecoder::push(tokenizer, tok)` buffers incomplete multi-byte UTF-8 sequences (such as emojis) until a complete character is formed, and `drex_jni.cpp`'s `to_jstring()` converts standard UTF-8 to UTF-16 `jchar`s so JNI never aborts on 4-byte UTF-8.

---

### 2.2 The Two Phases of LLM Inference: Prefill vs. Decode

Every prompt triggers two fundamentally different mathematical regimes:

#### Phase 1: Prefill (`DrexRuntime::prefill` in `drex/execution/runtime.cpp`)
- You submit $M$ prompt tokens at once (e.g., $M = 128$).
- All $M$ tokens are projected through every layer simultaneously: `[M, K] × [N, K]^T → [M, N]`.
- This is **GEMM (General Matrix-Matrix Multiplication)**.
- **Bottleneck:** **Compute-bound** — each weight read from RAM is reused across all $M$ tokens, so performance is limited by CPU math throughput (GFLOP/s).
- **Metric:** **TTFT (Time To First Token)** in milliseconds, and `prefillTokSec`.

#### Phase 2: Decode (`DrexRuntime::decode_next` in `drex/execution/runtime.cpp`)
- The model generates **1 token at a time** ($M = 1$).
- Each linear projection multiplies a single vector `[1, K]` by `[N, K]^T`: **GEMV (General Matrix-Vector Multiplication)**.
- **Bottleneck:** **Memory-bandwidth-bound** — every weight in the model must be streamed from DRAM just to process 1 token.
- **Metric:** **ITL (Inter-Token Latency)** in milliseconds (`avgItlMs`, `p50ItlMs`, `p95ItlMs`) and `decodeTokSec` (tok/s).

---

### 2.3 Inside a Transformer (`Qwen2Model` in `drex/models/decoder.hpp` & `drex/models/decoder.cpp`)

`dreX_AI` implements modern decoder-only Transformers (e.g., Qwen2.5) by composing modular header-only blocks from `drex/models/layers/`:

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

### 2.4 Quantization & Number Formats (`types.hpp`, `quant_weights.hpp`)

- **`f32` (32-bit float):** 4 bytes/weight. Accurate, but $4\times$ too slow for mobile DRAM.
- **`bf16` (`drex::bf16` in `drex/common/types.hpp`):** 2 bytes/weight (1 sign, 8 exponent, 7 mantissa bits). `bf16::from_float()` uses round-to-nearest-even (RNE) and `bf16::to_float()` shifts `bits << 16`.
- **`GGUF_Q8_0`:** 32 weights per block: 1 `fp16` scale + 32 `int8` values ($\approx 1.06$ bytes/weight).
- **`GGUF_Q4_0`:** 32 weights per block: 1 `fp16` scale + 16 packed `uint8` bytes ($\approx 0.56$ bytes/weight).
- **`BF16_VNNI2` & `Q8_VNNI4`:** Hardware-reordered layouts for 2-way BF16 and 4-way INT8 dot-product instructions.

---

### 2.5 The Roofline Model (`planner.hpp`)

`RuntimePlanner::is_compute_bound(M, N, K, is_quant_8_or_4)` in `drex/planner/planner.hpp` computes:

$$\text{AI} = \frac{2 \cdot M \cdot N \cdot K}{M \cdot K \cdot 2 + N \cdot K \cdot w_{\text{bytes}} + M \cdot N \cdot 2}$$

and compares $\text{AI}$ against `ridge_ai_bf16()` or `ridge_ai_q8()` (where $\text{Ridge Point} = \frac{\text{Peak GFLOP/s}}{\text{DRAM GB/s}}$). This single equation decides whether an operator uses `optimal_gemm_threads` (compute-bound) or `optimal_gemv_threads` (bandwidth-bound).

---

### 2.6 C++23 Primer for Reading `dreX_AI`

1. **`std::expected<T, Error>` (`Result<T>` / `Status` in `drex/common/status.hpp`):** Zero-exception error handling. Functions return `Result<T>`; callers check `if (!res) return std::unexpected(res.error());`.
2. **`std::mdspan` / `mdspan2d<T>` (`drex/common/types.hpp`):** Non-owning multi-dimensional view over flat memory.
3. **`aligned_vector<T>` (`drex/common/types.hpp`):** `std::vector<T, AlignedAllocator<T, 64>>` aligned to 64-byte cache lines and optionally bound to a NUMA node.
4. **`if constexpr`:** Compile-time branching in `compiled_config.hpp` and `microkernels.hpp` that eliminates dead branches at compile time.
5. **`alignas(64)`:** Prevents false sharing between CPU cores on per-thread atomics (`WorkSlot`, `generation_`, `completed_` in `parallel.hpp`).
