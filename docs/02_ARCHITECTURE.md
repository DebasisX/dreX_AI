# 2. Architecture

## 2.1 Folder map

```
drex_AI/
├── CMakeLists.txt             Builds: drex_static, lib/drex_lib (.dll/.so shared), drex_probe, drex_cli, drex_serve, test_drex_core, test_drex_hetero
├── machine_setup.bat / .sh    First-time machine setup (compilers, NVRTC+cuBLAS staging, build & initial probe)
├── profile.bat / .sh          Exhaustive per-dtype & HW-subset roofline probe + compiled header codegen
├── build_lib.bat / .sh        Compile optimized lib/drex_lib (.dll/.so) & drex_cli (Auto-ISA)
├── bench.bat / .sh            Benchmark models via drex_lib (--dtype, --batch, --hw-cpu/--hw-gpu/--hw-npu/--hw-all)
├── chat_win.bat / chat_linux.sh  One-click interactive chat, /bench, /peak, /tune, /hw launchers
├── build.bat / build.sh       Convenience wrapper (probe | shared | all incl. tests)
├── build-android.bat/.sh      NDK cross-build for arm64-v8a native tools
├── drex_hw_profile.json       Autotuned CPU + GPU/NPU + per-dtype roofline & kernel-policy profile (schema v7)
├── drex_A100_profile.json     Reference NVIDIA A100-SXM4-80GB + Xeon AVX-512 VNNI hardware profile (schema v7)
├── benchmark_report_vs_vllm.pdf / .json  4-page vector benchmark report vs. vLLM 0.19.1 (45/45 wins on A100)
├── lib/                       Canonical shared-library output (drex_lib.dll + NVRTC DLLs / libdrex_lib.so)
├── include/drex/
│   ├── core/        Math engine: types, SIMD, microkernels, GEMM, pack-B, quant_weights, hw_autotuner, strategy search + promotion rules, planner, ThreadPool, NUMA, hw_profile
│   ├── hal/         Heterogeneous HAL: device, buffer, backend, resident_engine (IResidentTransformer), hetero_planner, dispatcher, npu_cache
│   ├── loader/      File formats: mmap, safetensors, GGUF, native BPE + SentencePiece tokenizer, image_io, json_lite
│   ├── components/  Building blocks: embedding, RMSNorm, RoPE, GQA, MLA, DeltaNet, KVCache, MLP/MoE, ViT, VAE...
│   ├── models/      Full models wired from components: Qwen2Model (universal decoder registry), QwenImagePipeline
│   └── runtime/     User-facing API: DrexRuntime, StrategyManager, StrategyStore, PerfMonitor, PagedKVCache, ContinuousBatchScheduler, c_api.h
├── src/
│   ├── backends/    cuda (cuda_backend.cpp + cuda_fast_kernels.hpp), rocm, opencl, vulkan, metal, npu (directml, qnn_htp, openvino, hailo), backend_registry.cpp
│   ├── models/      qwen2.cpp (all 35+ LLM/VLM keys), qwen_image.cpp (DiT + VAE)
│   └── ...          hw_profile.cpp, parallel.cpp, runtime.cpp, strategy_manager.cpp, strategy_store.cpp
├── tools/           drex_probe (autotuner), drex_cli (CLI + bench), drex_serve (OpenAI HTTP + SSE + /metrics server)
├── tests/           core/ (kernels, strategy, tuner, manager, tokenizer), models/ (HF-oracle end-to-end), hardware/ (backends), devices/ (profiles, serve), run_all.py; legacy test_drex_core, test_drex_hetero, test_python_shared
├── scripts/         win_env.bat, install_qnn_libs.bat, drex_io_helper.py, synth_models.py, bench_models.py, bench_vs_llamacpp.py, bench_vs_vllm.py, hailo_export_linear_hef.py, quantize_to_gguf.py
├── python/          drex.py ctypes SDK
├── android/         dreX_AI Android app (Kotlin + Jetpack Compose + JNI)
└── docs/            This manual
```

## 2.2 Layer diagram (dependencies point downward)

```
┌───────────────────────────────────────────────────────────────────┐
│ Apps:  drex_cli | drex_serve | Python (drex.py) | Android app       │
├───────────────────────────────────────────────────────────────────┤
│ Runtime API:  DrexRuntime | ContinuousBatchScheduler | C ABI      │
├───────────────────────────────────────────────────────────────────┤
│ Models:  IModel -> Qwen2Model (all LLM/VLM families), QwenImage   │
│          ModelRegistry (35+ model_type keys -> factory)           │
├───────────────────────────────────────────────────────────────────┤
│ Components: Embedding, RMSNorm, RoPE, GqaAttention, MlaAttention, │
│   KVCache/PagedKVCache, SwigluFfn, MoeFfn, GatedDeltaNet, ViT...  │
├───────────────────────────────────────────────────────────────────┤
│ Core & HAL: QuantLinearWeight + ops::linear_*, kernels.hpp,       │
│   HeterogeneousPlanner, IComputeBackend, IResidentTransformer     │
├───────────────────────────────────────────────────────────────────┤
│ Backends: CUDA (Single & Multi-GPU TP), ROCm/HIP, OpenCL, Vulkan, │
│   Metal, DirectML, QNN HTP, OpenVINO, HailoRT                     │
├───────────────────────────────────────────────────────────────────┤
│ Infrastructure: RuntimePlanner, ThreadPool, HardwareProfile,      │
│   compiled_config, numa_mem, types (bf16, aligned_vector, mdspan) │
├───────────────────────────────────────────────────────────────────┤
│ Loader: MmapFile, SafetensorsArchive, GgufArchive, json_lite      │
└───────────────────────────────────────────────────────────────────┘
```

Rule of thumb: **upper layers never include lower-layer internals they don't need; core never includes models.**

## 2.3 Key design decisions (and why)

| Decision | Reason | Trade-off |
|----------|--------|-----------|
| **No matrix class**; only `aligned_vector` + `mdspan` views | No hidden copies, trivial to pass raw pointers into SIMD code, easy to alias mmap memory | You manage shapes/strides manually |
| **Zero-copy mmap weights** | Loading a 1 GB model is near-instant; OS shares pages; low RAM | First touch triggers page faults (we `prefetch_mmap`) |
| **bf16 activations everywhere** | Half the memory traffic of f32 with f32-like range; hardware BF16 dot support on newer CPUs | Slight precision loss vs f32 |
| **Quantized weights stay quantized**, dot-products done in int8 with on-the-fly activation quantization | Decode is memory-bound: fewer bytes = more tokens/s | Accuracy loss; many kernels to write per format |
| **Compile-time profile-guided config** (`drex_compiled_config.hpp`) | Tile sizes/unroll become `constexpr`; zero branches in hot loops | Must rebuild after re-profiling; binary is machine-specific. Android app instead uses runtime JSON profile |
| **Header-only templates for kernels** | Compiler specialises per (MR,NR,unroll,ISA) and inlines | Long compile times; big headers |
| **Spinning thread pool** (`no_sleep`) | A token = ~150 tiny parallel regions; OS thread wake-ups cost more than the work | Uses full CPU power between tokens; workers park after 200 ms without work, or sooner with `DREX_NO_SLEEP=0` |
| **Work-stealing weighted by P/E speed** | Heterogeneous cores otherwise leave fast cores idle | Slightly more complex scheduler |
| **`IModel` interface + `ModelRegistry`** | Add architectures without touching runtime | Factory registration boilerplate |
| **Flat C ABI** | Any language (Python ctypes, JNI, Rust...) can call it; stable across compilers | Manual memory/ownership conventions |
| **Result<T>/std::expected, no exceptions in hot code** | Predictable performance, works with `-fno-exceptions` style | Verbose error plumbing |

## 2.4 Life of one request (end-to-end)

### A. Startup / load
1. **Create runtime**: `DrexRuntime(RuntimeOptions)` (`drex/execution/runtime.cpp`).
   * Calls `register_qwen2_model()` (puts Qwen factories in `ModelRegistry`).
   * Loads `HardwareProfile` from JSON if a path was given, else `HardwareProfile::probe_live()` (CPUID / `getauxval` / sysfs).
   * Resolves runtime weight format (`opts.runtime_quant` -> hw profile `target_dtype` -> compiled default).
   * Builds `RuntimePlanner(hw)` and `ThreadPool(hw)`.
2. **Load model**: `load_model(path)`:
   * `.gguf` file -> `GgufArchive::open` (mmap + parse header) -> `ModelConfig::from_gguf` -> `ModelRegistry::create_from_gguf`.
   * Directory with `config.json` + `*.safetensors` -> `ModelConfig::from_json_file` -> `SafetensorsArchive::open` -> `ModelRegistry::create`.
3. `Qwen2Model::create*` builds layers: for each layer wraps tensors in `QuantLinearWeight`, optionally `convert_and_pack_weight(...)`, constructs `GqaAttention`, `SwigluFfn`/`MoeFfn`/`GatedDeltaNet`, `RMSNorm`s; allocates `KVCache`.

### B. Generate (`DrexRuntime::generate`)
```
model->reset()                         // KV length = 0
first = model->prefill(prompt_tokens)  // one big GEMM pass over all prompt tokens, returns 1st new token
loop until EOS or max_new_tokens:
    next = model->decode_next(prev)    // GEMV pass for 1 token, reads KV cache
    on_token(next)                     // stream to caller
```
If a draft model is loaded or `generate_speculative` is used, see §2.7.

### C. Inside one layer (`Qwen2Model::run_layers`)
```
residual = hidden
norm     = input_norm(hidden)                         [kernels::rms_norm_row_bf16]
attn_out = GqaAttention.forward(norm, kv_cache, ...)  [fused QKV -> RoPE -> KV scatter -> flash-GQA -> Wo]
hidden   = residual + attn_out ; norm = post_attn_norm(hidden)   [fused_residual_rms_norm]
mlp_out  = SwigluFfn.forward(norm)                    [fused gate+up+SiLU -> down]
hidden   = hidden + mlp_out
```
After all layers: `final_norm` -> `LmHead` -> argmax/sample.

## 2.5 Core types (`core/types.hpp`, `status.hpp`)

* `bf16` — 2-byte struct holding the top 16 bits of a float. `from_float` rounds-to-nearest-even; `to_float` shifts left 16.
* `aligned_vector<T>` — vector with 64B-aligned (optionally NUMA-placed) allocation via `AlignedAllocator`.
* `mdspan1d/2d/3d/4d`, `mdspan2d_strided` — views. If the C++ library lacks `<mdspan>`, an API-compatible shim is used.
* `Result<T>` / `Status` / `fail(ErrorCode, msg)` — error handling. Error codes include `IoError`, `ParseError`, `InvalidArgument`, `InvalidDimension`, `UnsupportedDtype`, `UnsupportedModel`, `NotInitialized`.

## 2.6 Components in detail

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

## 2.7 Speculative decoding (lossless speedup)

Decode is memory-bound, so verifying K tokens costs almost the same as generating 1.

1. A cheap **drafter** proposes up to K tokens: either a small *draft model* (`load_draft_model`), or **n-gram prompt lookup** (search the history for the last 3–4 tokens, copy what followed; zero RAM, `draft_ngram_lookup` in `runtime.cpp`).
2. The big model runs `forward_verify_batch([cur, d0..dK-1])` as **one** M=K+1 GEMM and returns its own prediction at each position.
3. Accept draft tokens while `draft[j] == pred[j]`; the first mismatch uses the model's prediction. Then `kv_cache.rewind(...)` discards rejected K/V entries.
4. Output is **identical** to normal greedy decoding (hence "lossless"). Only models where `supports_speculative()` is true (no DeltaNet recurrent state) can do this.

## 2.8 Batching (`B >= 1`)

`prefill_batch`/`decode_batch` process B independent sequences at once. Each sequence has its own KV slot, but the matrix multiplies use `M = B`, so each weight read is reused B times — converting memory-bound GEMV into a much more efficient GEMM. Verified bit-exact vs running sequences one at a time.

## 2.9 Runtime API summary

C++ (`runtime/runtime.hpp`): `DrexRuntime::{load_model, load_draft_model, prefill, decode_next, prefill_batch, decode_batch, generate, generate_batch, generate_speculative, forward_logits, reset, hw_profile, planner, pool, model}`; `GenerationStats` gives prefill/decode ms and tok/s; `SamplingParams {temperature, top_k, top_p, seed}`.

C (`runtime/c_api.h`): `drex_create_ex`, `drex_load_model`, `drex_prefill/decode_next`, batch variants, `drex_generate_batch`, `drex_get_stats`, `drex_get_compiled_config`, image functions. Return codes: `0` ok / negative error; message via `drex_last_error`.

## 2.10 Supported models & formats (verified)

Registered across 35+ `model_type` keys in `ModelRegistry` (`drex/models/decoder.cpp`) plus `QwenImagePipeline`:
- **Qwen 2 / 2.5 / 3 / MoE**, **Qwen 3.5 / 3.6 / 3.8 Hybrid DeltaNet**, and **Qwen 2 / 2.5 / 3 VL** (multimodal).
- **Llama 3 / 3.1 / 3.2 / 3.3 / 4**, **Mistral / Mixtral**, **Gemma 1 / 2 / 3** (GeGLU, sliding-window, logit soft-capping), **Phi-3 / Phi-4** (`slice_rows` fused QKV/GateUp), and **DeepSeek-V2 / V3 / R1** (MLA latent KV).
- **Qwen-Image-2.1** (Diffusion DiT + AutoencoderKL VAE: T2I, I2I, OmniEdit).
- **Formats:** GGUF (`Q2_K`, `Q3_K`, `Q4_0`, `Q4_1`, `Q4_K`, `Q5_0`, `Q5_1`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ2_XXS`, `IQ3_XXS`, `IQ4_NL`, `IQ4_XS`, `F16`, `BF16`, `F32`) and Safetensors (`BF16`, `F16`, `F32`, `FP8_E4M3`, `INT8_SCALED`, `AWQ`, `GPTQ`, `MXFP4`), plus online `Pack-B` / `VNNI2` / `VNNI4` and 4 KV-cache dtypes (`BF16`, `INT8`, `FP8_E4M3`, `Q4_0`). See `docs/BOOK_13_MODELS_DTYPES_AND_HARDWARE_MATRIX.md` for the complete matrix.
