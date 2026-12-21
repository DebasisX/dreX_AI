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

- `model_config.hpp`: Universal `ModelConfig` parsed from HuggingFace `config.json` or GGUF metadata (supports Qwen 2/2.5/3/3.5/3.6/3.8, Llama 3/4, Mistral/Mixtral, Gemma 1/2/3, Phi-3/4, and DeepSeek-V2/V3/R1 fields including sliding windows, logit soft-capping, GeGLU, 4-norm sandwich, RoPE scaling types, and MLA rank dimensions). RoPE settings are read from both the transformers 4.x `rope_scaling` block and the transformers 5.x `rope_parameters` block (including Gemma 3's nested per-layer-type layout), and an explicit YaRN `factor` is always kept.
- `embedding.hpp`: Token embedding lookup (+ optional `sqrt(hidden_size)` embedding scaling for Gemma).
- `rms_norm.hpp`: Vectorized RMSNorm + zero-centered `1 + weight` mode (`norm_zero_centered`) for Gemma/Qwen3.5.
- `rope.hpp` & `nd_rope.hpp`: 1D, `llama3`, `linear`, `yarn`, `dynamic`, `longrope`, Gemma 3 dual-RoPE (`rope_local_`), and N-dimensional Rotary Position Embeddings.
- `kv_cache.hpp`: `KVCache` (`KvCacheDtype`: `BF16`, `INT8`, `FP8_E4M3`, `Q4_0`) with `[batch_size, num_layers, num_kv_heads, max_seq_len, head_dim]` layout, `advance()`, `rewind()`, `reset()`, and `numa_first_touch()`.
- `gqa_attention.hpp`: Grouped-Query Attention with Split-KV FlashDecoding, sliding window, logit soft-capping, `forward_paged()` block-table execution, and quantized KV attention (`ops::flash_gqa_quant_kv`).
- `mla_attention.hpp`: DeepSeek-V2/V3/R1 **Multi-Head Latent Attention (`MlaAttention` + compressed `MlaCache`)** caching `(c_kv, k_pe)` instead of full multi-head K/V tensors.
- `gated_deltanet.hpp`: Recurrent linear attention with GPU/NPU `hetero_fn` projection offload for Qwen 3.5 / 3.6 / 3.8 hybrid layers.
- `swiglu_ffn.hpp`, `gelu_ffn.hpp`, `moe_ffn.hpp`: Feed-forward network variants including Gemma GeGLU (`use_geglu`), ViT/DiT `GeluFfn` (`hetero_fn` offload), and **Grouped-GEMM `MoeFfn`** (bucketed token dispatch + DeepSeek sigmoid routing / `routing_bias` / `routed_scaling_factor`).
- `vision_encoder.hpp` & `vae_qwen_image.hpp`: Vision transformer (`hetero_fn` offload) and parallelized 3D Causal Conv VAE (`conv2d_bf16_f32` `hetero_fn` offload + parallel `vae_channel_rmsnorm_silu`).
- `lm_head.hpp`: Output vocabulary projection + argmax/temperature/top-k/top-p/min-p/repeat-penalty sampling.

---

## 3. Models, HAL & Serving Runtime (`include/drex/models/`, `include/drex/hal/`, `include/drex/runtime/`, `tools/`)

- `models/model_base.hpp`: `IModel` abstract interface (`config()`, `reset()`, `prefill()`, `prefill_batch()`, `decode_next()`, `decode_batch()`, `forward_paged_batch()`, `is_eos()`) and `ModelRegistry` singleton (`supports()`, `create()`).
- `models/qwen2.hpp` & `drex/models/decoder.cpp`: Universal decoder transformer (`Qwen2Model`) powering all registered families (`qwen2`..`qwen3_8_moe`, `llama`..`llama4`, `mistral`/`mixtral`, `gemma`..`gemma3`, `phi3`/`phi4` with zero-copy `slice_rows`, `deepseek_v2`/`deepseek_v3`) plus partial dense-prefix `IResidentTransformer` offload.
- `models/qwen_image.hpp` & `drex/models/qwen_image.cpp`: `QwenImagePipeline` for batched MMDiT + VAE diffusion with `MultiDeviceDispatcher` and `set_flash_gqa_hook`.
- `hal/resident_engine.hpp` & `hal/npu_cache.hpp`: Zero-host-sync `IResidentTransformer` contract (CUDA single & Multi-GPU TP, ROCm, OpenCL, Vulkan, Metal, and `QnnHtpResidentTransformer` inside 8 MB VTCM SRAM) plus `NpuBinaryCache` (`.qnnbin` disk persistence + `NpuActMode`).
- `runtime/paged_kv_cache.hpp` & `runtime/continuous_scheduler.hpp`: 16-token block `PagedKVCache` with Copy-on-Write prefix sharing (`fork_sequence`) and iteration-level `ContinuousBatchScheduler::paged_worker_loop`.
- `runtime/runtime.hpp` & `drex/execution/runtime.cpp`: `DrexRuntime` managing `HardwareProfile`, `RuntimePlanner`, `ThreadPool`, `IModel`, `--kv-dtype` / `DREX_KV_DTYPE`, optional `draft_model_` / `draft_ngram_lookup()`, and `forward_paged_batch()`.
- `tools/drex_serve.cpp`: Zero-dependency C++23 OpenAI-compatible SSE streaming & Prometheus `/metrics` server backed by `PagedKVCache` + `ContinuousBatchScheduler`.
