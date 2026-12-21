# 7. Extending the library — recipes

General workflow for **any** change: (1) write a scalar reference, (2) add the fast path under an ISA `#if`, (3) add a test comparing to the reference/FP64 in `tests/core/test_kernels.cpp` (and keep batched == single rows bit-identical, see 3.7), (4) run the probe/bench to confirm it actually wins, (5) update docs.

---

## 7.1 Add a new model architecture (e.g. Falcon / Mamba / RWKV)

(Note: **Qwen 2–3.8 / MoE / VL**, **Llama 3–4**, **Mistral / Mixtral**, **Gemma 1–3**, **Phi-3/4**, and **DeepSeek-V2/V3/R1 MLA** are already implemented in `drex/models/decoder.cpp` and `include/drex/components/`.)

1. **Config**: in `components/model_config.hpp` add any new fields you need and parse them in `from_json_file` and `from_gguf`. Map the architecture string in `ModelConfig`.
2. **Weight names**: HF: `model.layers.N.self_attn.q_proj.weight`...; GGUF: `blk.N.attn_q.weight`, `token_embd.weight`, `output_norm.weight`, `output.weight`. Copy the dual-lookup pattern from `Qwen2Model::create_from_gguf`.
3. **Model class**: implement `IModel` (`models/model_base.hpp`) or extend `Qwen2Model` / `register_qwen2_model()` if the architecture shares RMSNorm + GQA + SwiGLU/GeGLU/MoE building blocks.
4. **Register**: `ModelRegistry::instance().register_model("my_arch", factory, gguf_factory);` (see bottom of `drex/models/decoder.cpp`).
5. **Tokenizer**: `BpeTokenizer` (`drex/loader/tokenizer/bpe_tokenizer.hpp`) already handles both Byte-Level BPE (Qwen, Llama 3–4, DeepSeek, Phi-4) and SentencePiece `▁` + `<0xXX>` (Gemma 1–3, Mistral, Phi-3). Add any new family-specific special/stop tokens or pre-tokenization rules there if needed.
6. **Test**: add a tiny synthetic checkpoint generator in `scripts/synth_models.py` and a C++ test (compare prefill+decode vs full forward; `max_diff == 0`).

## 7.2 Add a new quantization format (e.g. IQ2_S / custom 3-bit)

(Note: `Q2_K`–`Q8_0`, `Q4_1`, `Q5_1`, `IQ2_XXS`, `IQ3_XXS`, `IQ4_NL`, `IQ4_XS`, `AWQ`, `GPTQ`, `MXFP4`, `FP8_E4M3`, and `INT8_SCALED` are already built in.)

1. `core/quant_weights.hpp`: add enum value to `WeightFormat`, string in `parse_weight_format`, bytes in `row_bytes()`.
2. `loader/gguf.hpp`: add to `GgmlType`, `ggml_block_elements`, `ggml_block_bytes`; map in `QuantLinearWeight::from_gguf`.
3. **Reference dequantizer** in `dequantize_row_impl` (covers both `dequantize_row_to_bf16` and `dequantize_row_to_f32`) and scalar branch in `dot_f32_quant_row`.
4. **Fast kernels**: add per-ISA dot kernels (`dot4_*`, `dot1_*`) and wire them into `compute_quant_m_by_4_f32`, `compute_quant_rows_bf16`, `linear_argmax_quant`, `fused_*`. Search for `GGUF_Q4_0` to find every `switch` you must extend — add a test in `test_drex_core` / `test_drex_hetero` that fails on unhandled formats.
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

## 7.5 Add a new sampling strategy (e.g. JSON-schema / grammar constraints)
`LmHead::sample_from_logits` already implements `temperature`, `top_k`, `top_p`, `min_p`, `repeat_penalty` (`repeat_last_n`), and `seed`. Add new constraints/masks inside `sample_from_logits` before softmax/selection. Note that the greedy fast path (`linear_argmax_*`) skips materializing full logits — stateful sampling requires the logits path.

## 7.6 Improve tokenization/chat templates
* Edit `drex/loader/tokenizer/bpe_tokenizer.hpp` for Byte-Level BPE or SentencePiece rules; validate against HuggingFace `tokenizers` on a reference corpus in `tests/test_drex_v3.cpp`.
* Android chat formatting lives in Kotlin `ChatRepository.buildChatMlPrompt`. Adding per-architecture prompt templates (Llama 3 header tags, Gemma `<start_of_turn>`) keyed by `arch` returned by `nativeLoadModel` is a great open improvement.

## 7.7 Add models to the Android catalog
Append to `curatedCatalog` in `HuggingFaceClient.kt`:
```kotlin
CatalogModel(id="qwen3-1.7b", name="Qwen 3 1.7B", repoId="unsloth/Qwen3-1.7B-GGUF",
             paramsLabel="1.7B • Qwen3", description="...", recommendedQuant="Q4_K_M", badge="Reasoning")
```
Make sure the engine supports the architecture (7.1) and a RAM check (`ramMb`) prevents oversized downloads (not yet implemented — good first task).

## 7.8 Add a new app screen
1. Create `ui/screens/FooScreen.kt` composable taking `DrexUiState` + callbacks.
2. Add state fields to `DrexUiState`, logic to `DrexViewModel`.
3. Add an entry to `enum class DrexTab` and the `when(tab)` in `MainActivity`.
4. Native work: add `external fun` in `DrexNativeEngine.kt` and a `Java_com_drex_ai_engine_DrexNativeEngine_<name>` function in `drex_jni.cpp` (signature must match exactly: JNI name mangling uses `_` for `.`; callback method descriptors e.g. `(ILjava/lang/String;)V`).

## 7.9 Add a C-ABI function
1. Declare in `runtime/c_api.h` with `DREX_API`.
2. Implement in `drex/execution/runtime.cpp` inside the `extern "C"` block; catch all exceptions, store message for `drex_last_error`.
3. Mirror in `python/drex.py` (`argtypes/restype`).
4. Add to `tests/test_python_shared.py`.

## 7.10 Add & Autotune a CUDA NVRTC Kernel (`cuda_fast_kernels.hpp`)

DREX loads `libcuda`, `libnvrtc`, `libcublas`, and `libcublasLt` dynamically via `dlopen` (zero compile-time CUDA SDK headers). When adding a new CUDA kernel or FA2/GEMV/dequant variant:

1. **Place the kernel in `drex/kernels/gpu/cuda/cuda_fast_kernels.hpp`** inside one of the `R"CU(...)CU"` raw string literals — **every raw string literal MUST stay strictly under 16,380 bytes** (`MSVC C2026`). Split into a new `static const char*` literal and append it to the NVRTC source list in `cuda_backend.cpp` if it grows past ~15,500 bytes.
2. **Load & configure the `CUfunction` in `cuda_backend.cpp`**: resolve with `cuModuleGetFunction_`, and for shared-memory heavy kernels (>48 KB smem) set `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES` and `CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT = 100`.
3. **Register it as an autotuner candidate** instead of hardcoding a threshold: add it to `autotune_decode_locked()` (for `M=1` GEMV / Split-KV) or `ensure_tuned_for_seq_locked(seq_len)` (for `M > 1` GEMM / FA2) so DREX empirically picks it only on the shapes & GPUs where it wins. Inspect live picks with `DREX_CUDA_TUNE_LOG=1`.
4. **Verify correctness & real TDP performance**:
   - Never benchmark Tensor Core kernels on zero-filled (`0x00`) buffers (fake boost clocks); fill inputs with non-zero finite values (`0x3C`).
   - Profile end-to-end with `nsys profile --stats=true` to verify the expected kernel actually runs and check CUDA Graph capture.
   - Verify exact GPU-vs-CPU greedy parity on real prompts (short + `seq_len=256` + `4K`) and pass `./build/test_drex_hetero`.
   - See [Book 15](BOOK_15_DYNAMIC_CUDA_ENGINE_VS_VLLM.md) for detailed FA2 register-spill and `asm volatile` rules.

## 7.11 Open Roadmap (Good Next Issues)
All core v4.1 items (Llama/Gemma/Mistral/DeepSeek MLA, SentencePiece, NEON K-quants, sliding-window + YaRN RoPE scaling, prefix COW PagedKVCache, dynamic per-input-size CUDA engine beating vLLM 45/45 on A100, Vulkan/Hexagon/ROCm/OpenVINO/CUDA backends, thermal Peak Mode, and `drex_serve` continuous-batching server) are already shipped. Open improvements ready to pick up:

| Idea | Where | Difficulty |
|------|-------|-----------|
| RAM-aware download filtering in Android app | `HuggingFaceClient.kt`, `DrexViewModel.kt` | Easy |
| Resumable HuggingFace downloads (`Range` header) | `HuggingFaceClient.kt` (`downloadFile`) | Easy |
| Per-family Android chat templates (Llama 3, Gemma turns) | `ChatRepository.kt`, `drex_jni.cpp` | Easy |
| Grammar / JSON-schema constrained decoding | `lm_head.hpp`, `drex_serve.cpp` | Medium |
| OpenAI tool / function calling in `drex_serve` | `tools/drex_serve.cpp` | Medium |
| Runtime LoRA adapter loading & hot-swapping | `quant_weights.hpp`, `runtime.hpp` | Medium |
| Fused Marlin-style W4A16/W8A16 TC GEMM (`M=8..128`) | `cuda_fast_kernels.hpp`, `cuda_backend.cpp` | Hard |
| Hopper (`sm_90`) WGMMA/TMA FA3 & FP8 `cuBLASLt` candidates | `cuda_fast_kernels.hpp`, `cuda_backend.cpp` | Hard |
| New ISA kernels (RISC-V RVV, Apple SME) | `microkernels.hpp`, `quant_weights.hpp` | Hard |

## 7.12 Code review checklist
- [ ] Scalar path exists and is tested
- [ ] `K % block` and `N % NR` tails handled
- [ ] New `#if` branch ordering doesn't shadow older ISAs
- [ ] No per-call heap allocation in hot paths
- [ ] `thread_local` scratch used correctly; no pool call from inside a pool task
- [ ] Every raw string literal in `cuda_fast_kernels.hpp` / `cuda_backend.cpp` is `< 16,380` bytes (MSVC `C2026`)
- [ ] Probe/bench (`DREX_CUDA_TUNE_LOG=1` / `nsys`) shows it wins (or it's correctness-only) and GPU-vs-CPU parity passes
- [ ] Android build still compiles (NDK Clang is stricter: sizeless SVE types, narrowing)
- [ ] Docs updated
