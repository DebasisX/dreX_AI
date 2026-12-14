# DREX test report

Date: 2026-12-14 · Branch `claude/sharp-darwin-90v9mj` · Host: 4-core Xeon (Sapphire Rapids: AVX-512 BF16/VNNI + AMX),
no physical GPU/NPU. AArch64 profiles were cross-compiled and run under QEMU user-mode emulation; Vulkan and
OpenCL ran on Mesa lavapipe and PoCL (software devices). Reproduce with `python3 tests/run_all.py`
(raw per-suite results land in `tests/results/`).

The models used are tiny random-weight versions of each architecture (2–6 layers, hidden 256, vocab 512), built
with the official HuggingFace code. They exercise every code path of the real architectures but say nothing about
speed or output quality of real checkpoints.

## 1. Summary

| Area | Result |
|---|---|
| Kernels (22 GGUF formats, GEMM/GEMV for M=1..17, fused ops, RoPE, norms, attention, sampling) | **pass** on every ISA profile |
| Tokenizers (7 llama.cpp reference vocabularies, 378 strings; 7 pre-tokenizer families x 2037 fuzz strings) | **pass** (exact) |
| Model families vs HF oracle, safetensors BF16 (14 families) | **14/14 pass** |
| GGUF formats incl. llama.cpp-style IQ3_XXS / IQ2_XXS / IQ1_S / Q4_K_M mixes | **pass** (Gemma 1/2/3 K-quant drift resolved, 3.1) |
| On-load dtype conversion (bf16, f32, bf16_vnni2, q8_0, q8_vnni4, q4_0, Pack-B) | pass; Q8_0/Q4_0 byte-identical with llama.cpp |
| Batching B=2..8, lossless speculative decoding, quantised KV caches | **pass**; quantised-weight decode is now batch-invariant (3.2) |
| `drex_serve` (OpenAI HTTP + SSE, continuous batching, int8/q4_0 KV) | **27/27 pass** |
| Vulkan backend incl. GPU-resident engine (lavapipe) | **pass** |
| OpenCL backend (PoCL) incl. flash attention and GPU-resident engine | **pass** (kernel fixed, 3.3) |
| CUDA, ROCm, Metal, DirectML, OpenVINO, QNN HTP, Hailo | not testable here (no hardware); skipped with reason |
| Heterogeneous planner (synthetic phone / Pi+Hailo / RTX laptop / 2xGPU server / CPU-only) | pass |

ARM / device-profile table: see section 4.

## 2. Bugs found and fixed

The WIP commit (810d33a) reported Phi-4-mini and Llama-3.2 producing wrong tokens and "GGUF XXS" models failing to
load on Android. Root causes, each confirmed against the HF / llama.cpp references before and after the fix:

| # | Bug | Effect | Fix |
|---|---|---|---|
| 1 | LongRoPE attention factor never applied; `original_max_position_embeddings` only read from `rope_scaling` | **Phi-4-mini wrong logits** (cos 0.78 vs HF) | exact HF RoPE math for every rope_type, shared by both loaders |
| 2 | Llama-3 chat template looked for `<\|start_of_header_id\|>` | **Llama-3.x prompts silently fell back to a plain "User:" template** | correct header tokens (+ Phi-3 vs Phi-4 templates) |
| 3 | Pre-tokenizer treated every byte >= 0x80 as a letter; one Qwen2 regex for all models; no GPT-4o pattern | wrong token ids for non-ASCII text; Phi-4 (GPT-4o regex) wrong | Unicode-table regex engine running the exact per-model patterns; HF `ignore_merges` |
| 4 | SentencePiece used greedy longest-match and always added a dummy prefix | wrong ids for Llama-2/Mistral/Phi-3/Gemma GGUFs | llama.cpp score-based merging, `add_space_prefix` rules |
| 5 | llama.cpp IQ mixes contain IQ2_S / IQ3_S / IQ2_XS / IQ1_M tensors that DREX rejected | **"XXS" GGUFs failed to load** | 5 new i-quant formats (llama.cpp-exact) |
| 6 | Stacked MoE expert shapes read in ggml order after the loader had reversed them | **heap overflow / garbage for every GGUF MoE model** (Qwen-MoE, Mixtral, DeepSeek) | correct `[E, rows, cols]` slicing |
| 7 | Gemma GGUF norms shifted by +1 twice | Gemma 1/2/3 GGUF wrong (cos 0.42–0.77) | no extra shift for GGUF |
| 8 | Gemma 3 `layer_types: sliding_attention` ignored | wrong sliding-window layers | honour `layer_types` |
| 9 | DeepSeek: half-split RoPE, softmax router for V3, no group-limited routing, no YaRN mscale | DeepSeek-V2/V3 wrong (cos 0.44–0.77) | interleaved RoPE, sigmoid + `n_group/topk_group`, mscale² |
| 10 | Qwen2-MoE GGUF: shared-expert gate not loaded, `norm_topk_prob` wrong | Qwen2-MoE GGUF off | per llama.cpp |
| 11 | B=1 greedy LM head used int8-activation dots, logits / batched paths used FP32 | greedy output depended on batch size; `generate` != argmax(`forward_logits`) on near-ties | one act-Q8 kernel family everywhere (llama.cpp semantics) |
| 12 | On-load Q4_0 used symmetric `amax/7.5` scaling | ~7% higher error than llama.cpp Q4_0 | llama.cpp reference quantisers (byte-identical) |
| 13 | `dot_f32_quant_row` returned 0.0f for formats without a hand-written dot | silent zero logits for unsupported formats | generic dequantise + dot fallback |
| 14 | Vocab-only GGUFs rejected | — | accept tensor-less GGUF |
| 15 | Build: mdspan fallback shim lacked const conversion; hetero test referenced Windows-only DirectML | **project did not compile on Linux / GCC 13** | fixed |

Behaviour change to note: `linear_quant_f32_out` now rounds activations to Q8 for act-Q8 formats (#11). Four
assertions in the pre-existing `tests/test_drex_v3.cpp` that required FP32-exact results for those formats now use
relative tolerances (commented in place). The legacy SentencePiece test now relies on the SentencePiece default
dummy prefix when a `tokenizer.json` has no normaliser section.

## 3. The three former open issues (all resolved)

| # | Bug | Effect | Fix |
|---|---|---|---|
| 16 | Test oracle used HF's default SDPA attention, which silently ignores Gemma 2's `attn_logit_softcapping` | the *reference* was wrong for Gemma 2 at long positions | oracle runs `attn_implementation="eager"` |
| 17 | OpenCL flash-attention kernels kept the online-softmax state in `__local` memory updated by one lane (`if (lid==0)`) between barriers inside a loop; PoCL mis-executes that pattern | OpenCL attention and the GPU-resident engine wrong (max error 2.7) | every lane keeps the running max/sum in registers; no single-lane block |
| 18 | `apply_swiglu_f32_to_bf16` was inlined differently into the M=1 and M>1 FFN paths under `-ffast-math` | 1-ulp difference in one FFN element flipped near-tied tokens: B=1 decode != batched decode (Phi-4-mini IQ3_XXS/IQ4_XS) | function marked `noinline`, one rounding path |
| 19 | Batched MoE summed expert outputs in expert-id order, single-token path in router-rank order | MoE decode depended on batch size | batched path accumulates per token in rank order |

### 3.1 Gemma 2 / Gemma 3 K-quant "drift"
Two causes, neither a DREX logic bug. (a) Gemma 2: the oracle was wrong (#16). With eager attention, gemma2 Q4_K
matches at cos ≥ 0.9994 at every position. (b) Gemma 1 Q4_K_M mix (0.957) and Gemma 3 Q4_K (0.987): positions where
attention is nearly one-hot are ill-conditioned. HF itself, run with BF16 activations like DREX, lands at 0.972 /
0.978 from its own FP32 result, while DREX vs that BF16 HF run is 0.998. The fixture builder now measures each
oracle's own sensitivity to activation-sized noise (`noise_floor_cos`) and the runners widen the GGUF tolerance to
twice that floor. All Gemma variants pass on x86 and ARM.

Remaining design note: DREX keeps the residual stream and KV cache in BF16 where llama.cpp uses F32/F16, so on
ill-conditioned positions it is slightly less precise than llama.cpp. Still worth one check of a real Gemma 2/3
K-quant checkpoint against llama.cpp.

### 3.2 Batch invariance (Phi-4-mini IQ3_XXS / IQ4_XS)
Fixed by #18 and #19. Stress test, B=1 vs B=2 greedy decode for 24 tokens on random prompts: Phi-4-mini and
Llama-3 IQ3_XXS/IQ4_XS 0/200 divergent (was 5/800), every family x {Q4_K, Q4_K_M, IQ3_XXS mix, Q8_0} 0/40, MoE
families 0/120, F32 GGUF 0/40. The model suites now check quantised-weight batching strictly (all 12 tokens must
match). Remaining: **BF16-weight** models still diverge at near-ties (~10% of 24-token runs, logit gaps ≤ 0.02 std),
because the BF16 GEMV (M=1) and GEMM (M>1) kernels use different instructions. That is a speed/precision trade-off,
not fixed here.

### 3.3 OpenCL attention and resident engine
Fixed by #17. Flash-attention parity max error now ≤ 0.0075; the GPU-resident engine on an OpenCL-only device runs
"GPU-Resident Full" and matches the oracle (rel L2 ≤ 0.045 for Q8_0/Q4_0/Q4_K/Q6_K/Q4_K_M); the pre-existing
`test_drex_hetero` passes fully with PoCL. `run_all.py` now runs the resident test a second time with Vulkan hidden
so OpenCL is exercised (`hardware_opencl`). This was verified on a software OpenCL device only; confirm once on a
real Adreno or Intel GPU.

### 3.4 Coverage limits
* No physical GPU/NPU: CUDA (incl. CUDA graphs, multi-GPU), ROCm, Metal, DirectML, OpenVINO, QNN HTP and Hailo
  were only checked for safe discovery/teardown. The tests are in place and will run on machines that have them.
* GPU shards accept F16/BF16/FP8/INT8/Q8_0/Q4_0/Q5_0/Q4_K/Q5_K/Q6_K only; F32, Q4_1, Q5_1, Q2_K, Q3_K and all IQ
  formats stay on the CPU (graceful fallback, verified).
* No HF reference available in transformers 4.55 for Qwen3.5/3.6/3.8 hybrid DeltaNet, Llama 4, Qwen-VL vision and
  Qwen-Image; those remain covered only by DREX's own self-consistency tests.
* The Android app (Kotlin/JNI/Gradle) was not built: no Android SDK/NDK here. The native engine was tested with the
  app's exact ISA flags under emulation; `run_all.py --adb` runs the same binaries on a phone.
* Quantised KV caches: int8 tracks BF16 closely; fp8 and especially q4_0 are lossy on these tiny models (q4_0 cos
  0.76–0.96) — informational only.
* No performance benchmarking was done.

## 4. Device profiles

Passed / failed / skipped per suite from the final `tests/run_all.py` run (`legacy_*` = the pre-existing suites).

| Profile | kernels | tokenizer | legacy core | models (C++) | other |
|---|---|---|---|---|---|
| laptop-avx2 | 14/0 | 12/0 | pass | 179/0 | hardware 8 pass, 16 skip |
| laptop-avx2-vnni | 14/0 | – | pass | 128/0 | |
| laptop-avx512 | 14/0 | – | pass | 99/0 | |
| server-x86-amx | 14/0 | 12/0 | pass | 221/0 | Python models 221/0; serve 27/0; python shared-lib pass; hardware 10 pass, 14 skip; OpenCL resident 1/0; legacy_hetero pass |
| android-arm64-i8mm (app ISA) | 14/0 | 12/0 | pass | 66/0 | Peak Mode (Pack-B) 66/0; hardware 5 pass, 19 skip |
| android-arm64-dotprod | 14/0 | – | pass | 21/0 | |
| edge-rpi5 (A76) | – | – | – | 23/0 | |
| edge-rpi4 (A72, NEON) | 14/0 | – | pass | 28/0 | |
| server-arm64-sve2 | 14/0 | – | pass | 27/0 | |

No failures on any profile. Skips are the hardware backends this host does not have (section 3.4).
