# drex/models: model architectures (stage 4)

**Pipeline role:** wires layers and kernels into whole models. One universal decoder covers every registered
LLM/VLM family; the Qwen-Image pipeline covers image generation.

| File | Contents |
|---|---|
| `model_base.hpp` | `IModel` interface (`prefill`, `decode_next`, batch and paged variants, `forward_logits`) and `ModelRegistry` |
| `model_config.hpp` | `ModelConfig` from HF `config.json` or GGUF metadata: architecture string → features (norms, RoPE scaling, MoE, MLA, sliding windows, soft-capping, ...) |
| `decoder.hpp`, `decoder.cpp` | `Qwen2Model`, the universal decoder for all registered families, and their registration (35+ `model_type` keys) |
| `qwen_image.hpp`, `qwen_image.cpp` | `QwenImagePipeline`: MMDiT + VAE flow-matching diffusion (T2I, I2I, edit) |
| [`layers/`](layers/README.md) | building blocks: attention (GQA, MLA), Gated DeltaNet, FFN/MoE, norms, RoPE, KV cache, LM head, vision, VAE |

**Inputs:** an archive from `loader`, the planner and thread pool. **Outputs:** tokens or logits per step.
**Depends on:** common, loader, kernels/cpu, planner, hal (offload), execution (KV/scheduler types), tuner,
profiler. **Used by:** execution (`DrexRuntime`), tuner (shapes for the strategy search), hal (resident engines
take the config).

**Extend:** most new architectures are a new `model_type` mapping plus feature flags in `model_config.hpp`,
not a new class. See [docs/extending/add-model.md](../../docs/extending/add-model.md). `decoder.cpp` is built
with `-ffinite-math-only` (`cmake/DrexIsa.cmake`); keep that when moving code. **Tests:**
[`tests/models/`](../../tests/models/) (14 families vs HuggingFace logits, batched == single decode; synthetic
families for every dtype).

## Life of one layer

```
residual = hidden
norm     = input_norm(hidden)                         [kernels::rms_norm_row_bf16]
attn_out = GqaAttention.forward(norm, kv_cache, ...)  [fused QKV -> RoPE -> KV scatter -> flash-GQA -> Wo]
hidden   = residual + attn_out ; norm = post_attn_norm(hidden)   [fused_residual_rms_norm]
mlp_out  = SwigluFfn.forward(norm)                    [fused gate+up+SiLU -> down]
hidden   = hidden + mlp_out
```
After all layers: `final_norm` -> `LmHead` -> argmax/sample.

## Speculative decoding (same output, faster)

One token needs a pass over all weights, and memory sets its speed. Checking a few guessed tokens in the same pass costs little more.

1. **Guess.** `LookupDrafter` (`drex/execution/speculation.hpp`) finds the longest earlier match of the last tokens in prompt and output
   and proposes what followed. With `load_draft_model`, a small model guesses when that promises more.
2. **Choose how many**, for every step: the number with the most expected tokens per second. It follows from two things measured while
   running: what a step with n rows costs (`StepCost`) and how often guesses of this kind were right (`HitRate`). It can be zero, for
   example for free text or on a machine where rows are expensive.
3. **Check.** `forward_verify_batch([current token, guesses...])` runs all of them in one pass and returns the tokens the model produces,
   up to the first that differs from its guess. `rewind` drops the rest from the cache.

The output is **identical** to plain decoding, for greedy decoding and for sampling with penalties: rows are computed with the bits of single
tokens, penalties see the same tokens, and rejected rows draw no random numbers. This needs at most 14 guesses for one sequence (from 16 rows
on, attention uses the prompt kernels) and 31 rows in a step. Models with recurrent state (`supports_speculative()` false) decode plainly.

It is on by default where the CPU runs the model, in `generate` and in `drex_serve` (guesses share the step with the other running requests).
On other devices ask for it: `--speculative`, `generate_speculative` or a draft model.

## Batching (`B >= 1`)

`prefill_batch`/`decode_batch` process B independent sequences at once. Each sequence has its own KV slot, but the matrix multiplies use `M = B`, so each weight read is reused B times — converting memory-bound GEMV into a much more efficient GEMM. Verified bit-exact vs running sequences one at a time.

## Supported models & formats (verified)

Registered across 35+ `model_type` keys in `ModelRegistry` (`drex/models/decoder.cpp`) plus `QwenImagePipeline`:
- **Qwen 2 / 2.5 / 3 / MoE**, **Qwen 3.5 / 3.6 / 3.8 Hybrid DeltaNet**, and **Qwen 2 / 2.5 / 3 VL** (multimodal).
- **Llama 3 / 3.1 / 3.2 / 3.3 / 4**, **Mistral / Mixtral**, **Gemma 1 / 2 / 3** (GeGLU, sliding-window, logit soft-capping), **Phi-3 / Phi-4** (`slice_rows` fused QKV/GateUp), and **DeepSeek-V2 / V3 / R1** (MLA latent KV).
- **Qwen-Image-2.1** (Diffusion DiT + AutoencoderKL VAE: T2I, I2I, OmniEdit).
- **Formats:** GGUF (`Q2_K`, `Q3_K`, `Q4_0`, `Q4_1`, `Q4_K`, `Q5_0`, `Q5_1`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ2_XXS`, `IQ3_XXS`, `IQ4_NL`, `IQ4_XS`, `F16`, `BF16`, `F32`) and Safetensors (`BF16`, `F16`, `F32`, `FP8_E4M3`, `INT8_SCALED`, `AWQ`, `GPTQ`, `MXFP4`), plus online `Pack-B` / `VNNI2` / `VNNI4` and 4 KV-cache dtypes (`BF16`, `INT8`, `FP8_E4M3`, `Q4_0`). See `docs/reference/models-formats-hardware.md` for the complete matrix.
