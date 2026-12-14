# Book 1: Theory — AI, LLMs, Inference & C++23 From Scratch

Welcome to **Book 1** of the **dreX_AI** complete engineering guide. This book assumes **zero prior knowledge** of Artificial Intelligence, Large Language Models (LLMs), or C++. Every concept is built from first principles and tied directly to the exact files and symbols in `dreX_AI`.

---

## 1. What is an LLM and What is "Inference"?

A **Large Language Model (LLM)** is a mathematical function that takes a sequence of text (your prompt) and predicts the **next piece of text** (a **token**), one token at a time.

- **Training** (done offline on massive GPU clusters) adjusts billions of floating-point numbers called **weights** until the model predicts human language accurately. Those weights are saved to disk as `.gguf` or `.safetensors` files.
- **Inference** is loading those frozen weights and executing the forward pass on your device's CPU (phone, laptop, or server) — **100% offline, zero GPU required**.

### Tokens: How AI Reads Text
Computers operate on integers, not characters. `drex::BpeTokenizer` (`include/drex/loader/bpe_tokenizer.hpp`) supports both **Byte-Level BPE** (Qwen 2–3.8, Llama 3–4, DeepSeek, Phi-4) and **SentencePiece (`▁` + `<0xXX>`)** (Gemma 1–3, Mistral, Phi-3), splitting text into sub-word token IDs:
- `"Hello, world!"` → `[9707, 11, 1879, 0]`
- Control/stop tokens (`<|im_start|>`, `<|im_end|>`, `<|eot_id|>`, `<end_of_turn>`, `</s>`) wrap multi-turn chats (e.g., **ChatML** via `ChatRepository.buildChatMlPrompt` in `android/app/src/main/java/com/drex/ai/data/ChatRepository.kt`):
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
