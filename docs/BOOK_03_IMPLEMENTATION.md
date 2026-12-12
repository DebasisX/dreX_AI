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
