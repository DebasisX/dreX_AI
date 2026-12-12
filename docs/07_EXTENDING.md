# 7. Extending the library — recipes

General workflow for **any** change: (1) write a scalar reference, (2) add the fast path under an ISA `#if`, (3) add a test comparing to the reference/FP64, (4) run the probe/bench to confirm it actually wins, (5) update docs.

---

## 7.1 Add a new model architecture (e.g. Llama / Mistral / Gemma)

1. **Config**: in `components/model_config.hpp` add fields you need (RoPE scaling, sliding window, activation type, norm style) and parse them in `from_json_file` (`get_val("...")`) and `from_gguf` (`g.get_u64(prefix + "...")`, where prefix = `general.architecture + "."`). Map the architecture string: `if (arch == "llama") cfg.model_type = "llama";`.
2. **Weight names**: HF: `model.layers.N.self_attn.q_proj.weight`...; GGUF: `blk.N.attn_q.weight`, `token_embd.weight`, `output_norm.weight`, `output.weight`. Copy the dual-lookup pattern of `get_lin(k_gguf, k_hf)` from `Qwen2Model::create_from_gguf`.
3. **Model class**: implement `IModel` (`models/model_base.hpp`): `config, prefill, decode_next, forward_logits, reset, is_eos, kv_seq_len` (+ optional `prefill_batch, decode_batch, supports_speculative, rewind, forward_verify_batch`). Easiest route: if the architecture is "Qwen-like" (RMSNorm + GQA + SwiGLU), reuse `Qwen2Model` and only add the type strings in `register_qwen2_model()`; differences (e.g. different RoPE layout, bias presence) become config flags.
4. **Register**: `ModelRegistry::instance().register_model("llama", factory, gguf_factory);` (see bottom of `src/models/qwen2.cpp`).
5. **Tokenizer**: if it isn't Qwen-style byte-level BPE (Llama uses SentencePiece) you need a new tokenizer class in the Android app/CLI helper.
6. **Test**: add a tiny synthetic checkpoint generator in `scripts/synth_models.py` and a C++ test (compare prefill+decode vs full forward; `max_diff == 0`).

## 7.2 Add a new quantization format (e.g. Q5_0, IQ4_NL, FP8 variants)

1. `core/quant_weights.hpp`: add enum value to `WeightFormat`, string in `parse_weight_format`, bytes in `row_bytes()`.
2. `loader/gguf.hpp`: add to `GgmlType`, `ggml_block_elements`, `ggml_block_bytes`; map in `QuantLinearWeight::from_gguf`.
3. **Reference dequantizer** in `dequantize_row_to_bf16` (needed for embeddings) and scalar branch in `dot_f32_quant_row`.
4. **Fast kernels**: add per-ISA dot kernels (`dot4_*`, `dot1_*`) and wire them into `compute_quant_m_by_4_f32`, `compute_quant_rows_bf16`, `linear_argmax_quant`, `fused_*`. Search for `GGUF_Q4_0` to find every `switch` you must extend — the compiler will not warn if you miss one (they `default:` to zero!). Add a test that fails on unhandled formats.
5. Add to `isEngineSupportedQuant` in `HuggingFaceClient.kt` if the Android app should offer it.

## 7.3 Add a kernel for a new ISA (e.g. RISC-V RVV, Apple AMX, SME)

1. Detect it: extend `IsaLevel`, `isa_name`, `parse_isa_name`, probe code (`hw_profile.cpp`), and add CMake `DREX_ISA` mapping with the right `-march=`.
2. In `microkernels.hpp` / `pack_b.hpp` / `quant_weights.hpp` add `#elif defined(__riscv_v)` branches **in the right priority order** (more specific first).
3. Keep a scalar fallback; make sure `K` tails are handled.
4. Verify with an emulator (QEMU) or hardware; run the C++ suite.

## 7.4 Add a new model component (e.g. layer-norm variant, new attention)

* Place under `components/`. Accept `QuantLinearWeight`, `RuntimePlanner`, `ThreadPool&`, external scratch buffers (never allocate per call in hot paths).
* Parallelise via `planner.plan_elementwise/attention` and `pool.parallel_for`; run inline for tiny inputs.
* Provide `forward_batch` if it holds per-sequence state.
* Add FP64-reference test.

## 7.5 Add a new sampling strategy (min-p, repetition penalty, grammar)
`LmHead::sample_from_logits` is the single place. For repetition penalty you need the token history: add it to `SamplingParams` (e.g. `std::span<const size_t> history`), apply to logits before top-k. Remember the greedy fast path (`linear_argmax_*`) skips logits — penalties require the logits path.

## 7.6 Improve tokenization/chat templates
* Edit `bpe_tokenizer.hpp` for pre-tokenizer rules; validate by comparing ids to HuggingFace `tokenizers` on a corpus (write a Python script that dumps `ids` for 1000 strings and a C++ test that reads them).
* Chat templates live in Kotlin `ChatRepository.buildChatMlPrompt`. For a new model family add a `ChatTemplate` interface keyed by `arch` (returned by `nativeLoadModel`).

## 7.7 Add models to the Android catalog
Append to `curatedCatalog` in `HuggingFaceClient.kt`:
```kotlin
CatalogModel(id="qwen3-0.6b", name="Qwen3 0.6B", repoId="Qwen/Qwen3-0.6B-GGUF",
             paramsLabel="0.6B • Qwen3", description="...", recommendedQuant="Q8_0", badge="New")
```
Make sure the engine supports the architecture (7.1) and a RAM check (`ramMb`) prevents oversized downloads (not yet implemented — good first task).

## 7.8 Add a new app screen
1. Create `ui/screens/FooScreen.kt` composable taking `DrexUiState` + callbacks.
2. Add state fields to `DrexUiState`, logic to `DrexViewModel`.
3. Add an entry to `enum class DrexTab` and the `when(tab)` in `MainActivity`.
4. Native work: add `external fun` in `DrexNativeEngine.kt` and a `Java_com_drex_ai_engine_DrexNativeEngine_<name>` function in `drex_jni.cpp` (signature must match exactly: JNI name mangling uses `_` for `.`; callback method descriptors e.g. `(ILjava/lang/String;)V`).

## 7.9 Add a C-ABI function
1. Declare in `runtime/c_api.h` with `DREX_API`.
2. Implement in `src/runtime.cpp` inside the `extern "C"` block; catch all exceptions, store message for `drex_last_error`.
3. Mirror in `python/drex_v3.py` (`argtypes/restype`).
4. Add to `tests/test_python_shared.py`.

## 7.10 Ideas / roadmap (good first issues)
| Idea | Where | Difficulty |
|------|-------|-----------|
| RAM-aware download filtering in app | `HuggingFaceClient`, `ViewModel` | Easy |
| Resumable downloads | `downloadFile` (`Range` header) | Easy |
| Vectorised K-quant (Q4_K/Q5_K/Q6_K) NEON kernels | `quant_weights.hpp` | Medium |
| Sliding-window / long-context RoPE scaling (YaRN) | `rope.hpp`, `model_config.hpp` | Medium |
| Llama / Gemma architectures | doc 7.1 | Medium |
| SentencePiece tokenizer | new header | Medium |
| Prompt caching (reuse KV for shared prefix) | `KVCache`, `DrexRuntime::generate` | Medium |
| GPU/NPU backends (Vulkan, Hexagon) | new backend interface behind `ops::linear_*` | Hard |
| Thermal-aware Peak Mode | Android + planner | Medium |
| Continuous batching server | runtime + new service | Hard |

## 7.11 Code review checklist
- [ ] Scalar path exists and is tested
- [ ] `K % block` and `N % NR` tails handled
- [ ] New `#if` branch ordering doesn't shadow older ISAs
- [ ] No per-call heap allocation in hot paths
- [ ] `thread_local` scratch used correctly; no pool call from inside a pool task
- [ ] Probe/bench shows it wins (or it's correctness-only)
- [ ] Android build still compiles (NDK Clang is stricter: sizeless SVE types, narrowing)
- [ ] Docs updated
