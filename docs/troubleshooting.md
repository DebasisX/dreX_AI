# Glossary, FAQ, debugging playbook, lessons learned

## Glossary

| Term | Meaning |
|------|---------|
| **Activation** | Intermediate vector flowing between layers (not a weight) |
| **ABI** | Binary interface; a flat C ABI is callable from any language |
| **Argmax** | Index of the largest value |
| **Autoregressive** | Generating one token at a time, feeding it back |
| **Batch (B)** | Number of sequences processed simultaneously |
| **BF16** | 16-bit float with f32's range |
| **BPE** | Byte-Pair Encoding tokenization |
| **Cache blocking / tiling** | Processing data in cache-sized chunks |
| **ChatML** | `<|im_start|>role ... <|im_end|>` prompt format |
| **Decode** | Producing one token with the KV cache |
| **DeltaNet** | Linear-attention variant with constant-size state |
| **DiT** | Diffusion Transformer (image model) |
| **EOS** | End-of-sequence token |
| **FMA** | Fused multiply-add instruction |
| **GEMM / GEMV** | Matrix×matrix / matrix×vector multiply |
| **GGUF** | llama.cpp single-file model format (metadata + tensors, often quantized) |
| **GQA** | Grouped-query attention |
| **ISA** | Instruction set architecture (AVX2, NEON, SVE2...) |
| **ITL** | Inter-token latency (ms per generated token) |
| **JNI** | Java Native Interface (Kotlin <-> C++) |
| **KV cache** | Stored keys/values of past tokens |
| **Logits** | Raw scores per vocabulary token |
| **LM head** | Final projection to vocabulary |
| **mmap** | Mapping a file into the address space |
| **MoE** | Mixture of Experts (only top-k expert MLPs run per token) |
| **NEON / SVE** | ARM SIMD families (fixed 128-bit / scalable) |
| **NUMA** | Non-uniform memory access |
| **P-core / E-core** | Performance / efficiency core |
| **Prefill** | Processing the prompt in one pass |
| **Quantization** | Storing numbers with fewer bits + scale |
| **Roofline** | Model bounding performance by compute or bandwidth |
| **RoPE** | Rotary position embedding |
| **safetensors** | HuggingFace's safe tensor file format |
| **Speculative decoding** | Draft many tokens, verify in one pass |
| **TTFT** | Time to first token (≈ prefill latency) |
| **VNNI** | Vector Neural Network Instructions (int8 dot products) |
| **Zero-copy** | Using data in place, no memcpy |

## FAQ

**Why is decode so much slower than prefill (per token)?** Decode reads the entire model for each token (memory-bound); prefill reuses each weight for many tokens (compute-bound).

**Why is my phone slower than my laptop?** Lower memory bandwidth (typically 20–60 GB/s vs. laptop 40–100), thermal throttling, and fewer big cores.

**Which quant should I pick?** `Q8_0` = best quality for small models; `Q4_K_M` = smallest with decent quality; `Q4_0` = fastest decode but lowest accuracy.

**Does "Peak Mode" change outputs?** It changes performance layout (Pack-B/profile). Numerics should be equivalent up to float rounding.

**Why does the app need the profiler?** Different SoCs have different best tile sizes/thread counts; measuring beats guessing.

**Where are chats/models stored on Android?** App-private `filesDir` (`chats/`, `models/`, `kai`→`drex_hw_profile` JSON). Uninstall deletes them.

**Why does the model stop mid-sentence sometimes?** It sampled `<|im_end|>` (EOS). Possible causes: (a) tiny model + aggressive quant, (b) malformed prompt/tokenization, (c) temperature sampling picking EOS, (d) context trimming removed the system/user context. Check by running the same prompt at `--temp 0` in `drex_cli` with Q8_0 and comparing token ids to HuggingFace.

## Debugging playbook

### Build problems
| Symptom | Cause / fix |
|---|---|
| `array has sizeless element type 'svfloat32_t'` | SVE vectors in arrays/structs; use named variables |
| `[CXX1100] android.ndkVersion is X but ndkPath refers to Y` | Set `ndkVersion` to the NDK's real revision |
| `no member named 'pack_b' in RuntimePlanner` | API drift; query `opts.pack_b`/`hw.pack_b` instead |
| NDK build uses wrong CMake/Ninja | Ensure Ninja on PATH (`winget install Ninja-build.Ninja`) |
| `dxcore.h: No such file or directory` / `PrefetchVirtualMemory was not declared` on MinGW-w64 | MinGW-w64 lacks DirectML Windows SDK headers and needs `_WIN32_WINNT=0x0A00`. Run `scripts\setup\machine_setup.bat` (auto-guarded in `CMakeLists.txt` & `directml_backend.cpp`; pass `--msvc` to install VS Build Tools + WinSDK for DirectML NPU/GPU) |
| MinGW-w64: "The assembler is older than binutils 2.38" while configuring, or crashes in AVX code | GCC writes vectors to a stack that Windows does not align enough; newer assemblers can encode moves that allow this. Install a current MinGW-w64 |
| `SIGILL` / `0xC000001D` on Windows/Linux (`drex_probe` or tests crash immediately) | A tracked `drex_hw_profile.json` from another CPU (e.g., AVX-512) caused Auto-ISA to emit unsupported instructions. Run `scripts\setup\machine_setup.bat` / `scripts/setup/machine_setup.sh` or `scripts\run\chat.bat --tune`; `CMakeLists.txt` now ignores `drex_hw_profile.json` until `generated/drex_compiled_config.hpp` exists locally |
| `SIGILL` on phone | Built for an ISA the CPU lacks (e.g. `sve2` on Snapdragon 8 Elite). Rebuild `neon_i8mm`/`neon_dotprod` |
| `error C2026: string too big` on MSVC in `cuda_fast_kernels.hpp` | MSVC caps string literals at 16,380 bytes. Split large `R"CU(...)CU"` blocks into separate literals `< 16,000` bytes and append to the NVRTC source list |
| JVM abort on emoji | Used `NewStringUTF` with 4-byte UTF-8; use UTF-16 conversion |

### Wrong / bad output
1. Compare token ids of your tokenizer vs HuggingFace `AutoTokenizer` for the same prompt (must match exactly).
2. Run `--temp 0` and compare logits/top-1 with a reference (e.g. HF `transformers` on a short prompt) using `forward_logits`.
3. Test with an **unquantized** (bf16) model to separate kernel bugs from quantization error.
4. Disable packing (`DREX_PACK_B=0`) and force scalar ISA (`DREX_ISA=scalar`) to isolate a fast-path bug.
5. Check `max_seq_len` and context trimming (answers degrade when the system prompt is trimmed off).
6. **Batched output differs from single-sequence output** on the same CPU: this is a bug (decode is batch-invariant by design) — except for native F16 weights, where a drift of up to 1 BF16 ulp is expected because the F16 GEMV and GEMM add in different orders. Run `./build/tests/drex_test_kernels_cpu --filter batch` to find the format/kernel; usual causes are a K-split, a GEMV with a different accumulator count than the GEMM, a thread grain that is not a multiple of `pack_nr`, or a scalar tail that GCC cloned per call site (mark it `DREX_NOINLINE`).

### Performance problems
0. A `[drex] WARNING: hardware profile ... is stale` line means the profile was probed on a different CPU, GPU driver or kernel. Re-run `drex_probe` (or `scripts/build/profile.sh` / `scripts\build\profile.bat`); `drex_probe --verify-only` checks a profile without rewriting it.
1. `drex_get_compiled_config` / `nativeReadProfile` — is a profile applied? Is `pack_b` chosen?
2. Compare decode tok/s to `bandwidth / model_bytes`; if far below, check threads (`optimal_gemv_threads`), E-core weights, prefetch.
3. On phones: check thermals; run twice; test with fewer threads (`DREX_THREADS`).
4. Profile with `perf` (Linux/Android `simpleperf`) — look for page-fault storms (cold mmap), barriers (many tiny parallel regions), or scalar fallbacks (unsupported format).
5. **CUDA dynamic engine runs slow or falls back to CPU:**
   - Pass `hw_profile_json="benchmarks/profiles/a100.json"` (or your local `drex_hw_profile.json`) when constructing `DrexRuntime(hw_mask="cuda")` if no compiled profile header is baked in; otherwise placement can fall back to CPU-only.
   - Run with `DREX_CUDA_TUNE_LOG=1` to confirm `cuBLASLt` loaded cleanly, `fa2_tc_d128_128x64_4w` / `64x64` is selected at long prompts, and Split-KV scales up to `128–256` splits.
   - Profile with `nsys profile --stats=true` to verify causal fast-path kernels (`_causal`) and CUDA Graph launches (`cuGraphLaunch`) are active.

### Android logs
`adb logcat -s dreX_AI` shows native load/error lines. `adb shell run-as com.drex.ai ls files/models` to inspect storage (debug builds).

## Lessons learned in this project (read before changing things)
1. **SVE vs NEON branch order**: SVE branches precede NEON; a build with SVE enabled silently never exercises NEON paths.
2. **Phone SoCs ≠ ARMv9 SVE2**: Snapdragon 8 Elite (Oryon) supports NEON+dotprod+i8mm+bf16 but not SVE2. Always detect with `getauxval`; ship NEON.
3. **Tokenizer fidelity matters**: an approximate pre-tokenizer (missing contraction splits, punctuation+newline grouping, optional-prefix-letter rule) changes token ids and subtly harms quality. Always diff against the reference.
4. **GGUF string arrays** (`tokenizer.ggml.tokens/merges`) were originally skipped by the parser; they must be stored for on-device tokenization.
5. **UTF-8 streaming**: tokens can split a multi-byte character; buffer until complete.
6. **Tiny models are fragile**: 0.5B with Q4 can end early or ramble; use Q8_0 for demos and lower temperature (≈0.2–0.4).
7. **Auto-scroll UX**: user drag must override auto-scroll; re-enable only at bottom or on send.
8. **Gradle/NDK versions** must be pinned consistently (`ndkVersion`, CMake 3.22.1, AGP 8.7.2).
9. **Batch invariance needs the same reduction order everywhere**: `-ffast-math` lets the compiler reorder sums, so the GEMV, GEMM, fused and packed paths must share one microkernel/accumulator scheme, and shared scalar fallbacks must be `noinline, noipa` (GCC IPA-CP otherwise clones them with different rounding). Otherwise BF16 models pick a different token when two candidates are nearly tied.
10. **CUDA FA2 register discipline (`cuda_fast_kernels.hpp`)**: Keep `asm volatile` on `ldmatrix`/`mma.sync`, precompute `pf[2][4][4]` before `cp_async_wait_0()` so `S` dies early, and never pin `Q` in registers in `64x64` — violating any of these increases local-memory spills and regresses `S=8192` FA2 by 200–320 µs/layer (see the [A100 case study](case-studies/cuda-engine-vs-vllm.md) §6).
11. **Non-zero TDP microbenchmarking on GPUs**: Never benchmark CUDA Tensor Core kernels on `cudaMemset(..., 0x00)` buffers — zero multiplies keep boost clocks artificially high and mask real TDP throttling. Fill with non-zero finite values (`0x3C`).
12. **`sliding_window` in HuggingFace configs**: Models like `Qwen2.5-1.5B-Instruct` set `"sliding_window": 32768` even when `"use_sliding_window": false`. Always check `(sliding_window == 0u || sliding_window >= max_seq)` so causal FA2 fast paths stay enabled.
13. **Inside `R"CU(...)CU"` macros for NVRTC**: Use `_Pragma("unroll")` instead of `#pragma unroll` inside `#define` macros (NVRTC rejects `#pragma` inside macro expansions).

## Where to read the code first (suggested order)
1. `drex/common/types.hpp` → `drex/common/status.hpp`
2. `drex/loader/gguf.hpp`, `drex/loader/safetensors.hpp`
3. `drex/kernels/cpu/quant_weights.hpp` (QuantLinearWeight, convert_and_pack_weight)
4. `drex/kernels/cpu/microkernels.hpp` (one ISA branch only, e.g. NEON or AVX2)
5. `drex/kernels/cpu/gemm.hpp` → `drex/planner/planner.hpp` → `drex/common/parallel.hpp`
6. `drex/models/layers/gqa_attention.hpp`, `drex/models/layers/kv_cache.hpp`, `drex/models/layers/swiglu_ffn.hpp`
7. `drex/models/decoder.hpp` + `drex/models/decoder.cpp` (`run_layers`)
8. `drex/execution/runtime.cpp` (`generate`, `generate_speculative`)
9. `tools/drex_probe.cpp`
10. `android/.../drex_jni.cpp` and `DrexViewModel.kt`
