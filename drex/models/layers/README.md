# drex/models/layers: transformer building blocks

Header-only components the models assemble. Each takes `QuantLinearWeight`s, the `RuntimePlanner` and the
`ThreadPool`, keeps its scratch buffers from load time (no allocation per token), and offers batch variants where
it holds per-sequence state.

## Components in detail

| Component | Contract | Notes |
|-----------|----------|-------|
| `TokenEmbedding` | `lookup(tokens, out[seq,H])` | Works on quantized embedding tables via `dequantize_row_to_bf16` (row-level dequant, O(1) lookup); on GPU-resident tied-weight models (`BF16`/`Q8_0`/`Q6_K`), `forward_tokens_greedy` bypasses CPU lookup and runs zero-copy `drex_embed_lookup_*` directly on GPU `lm_head_` weights |
| `RMSNorm` | `forward(x,out)`, `forward_fused_residual(residual, delta, norm_out)`, `apply_in_place(span)` | `zero_centered` mode = `(1+w)*x` used by Qwen3.5/3.6 |
| `RotaryEmbedding` | `apply_head(span, pos)`, `apply_head_3d(span, {t,h,w})` | 3-D M-RoPE for vision-language models |
| `GqaAttention` | `forward`, `forward_batch`, `forward_paged` | Fused QKV; QK-norm, output gate, biases, sliding-window & logit soft-capping; Split-KV `flash_gqa` & PagedAttention |
| `MlaAttention` | `forward_batch` + `MlaCache` | DeepSeek-V2/V3/R1 Multi-Head Latent Attention (compressed `(c_kv, k_pe)` cache) |
| `KVCache` / `PagedKVCache` | Contiguous & 16-tok COW blocks | Supports `BF16`, `INT8`, `FP8_E4M3`, and `Q4_0` KV storage (`--kv-dtype`) |
| `SwigluFfn` | `forward(x)` | `fused_gate_up_swiglu_*` & GeGLU support (Gemma 1–3) |
| `MoeFfn` | Grouped-GEMM Top-K router + shared expert | Qwen2/3-MoE, Mixtral, DeepSeek MoE, Llama 4 MoE |
| `GatedDeltaNet` | O(1)-state linear attention layer | Qwen3.5+ hybrid: 3 DeltaNet layers per 1 full-attention layer, so only 25% of layers need a KV cache |
| `LmHead` | `forward_argmax`, `forward_logits`, `forward_batch_argmax`, `sample_from_logits` | Greedy path never writes the 151k-entry logits vector |
| `VisionEncoder` | ViT + 2D RoPE + 2x2 patch merger | Qwen2-VL family |
| `QwenImage*` | DiT + VAE + flow-Euler scheduler | Diffusion image generation |

## Components (`drex/models/layers/`)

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

**Extend:** a new component lives here; parallelise through `planner.plan_*` and `pool.parallel_for`, run inline
for tiny inputs, and add an FP64-reference test under `tests/models/` or `tests/kernels/cpu/`.
