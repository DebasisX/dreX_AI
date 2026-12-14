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
| GGUF formats incl. llama.cpp-style IQ3_XXS / IQ2_XXS / IQ1_S / Q4_K_M mixes | pass, except Gemma 2/3 with K-quants (see 3.1) |
| On-load dtype conversion (bf16, f32, bf16_vnni2, q8_0, q8_vnni4, q4_0, Pack-B) | pass; Q8_0/Q4_0 byte-identical with llama.cpp |
| Batching B=2..8, lossless speculative decoding, quantised KV caches | pass (one near-tie caveat, 3.2) |
| `drex_serve` (OpenAI HTTP + SSE, continuous batching, int8/q4_0 KV) | **27/27 pass** |
| Vulkan backend incl. GPU-resident engine (lavapipe) | **pass** |
| OpenCL backend (PoCL) | linear kernels pass; **attention + resident engine fail** (3.3) |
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

## 3. Open issues (not fixed)

### 3.1 Gemma 2 / Gemma 3 drift with K-quant GGUFs
`gemma2 Q4_K` cos 0.953, `gemma2 Q5_K` 0.92, `gemma2 IQ3_XXS` 0.988, `gemma3 Q4_K` 0.987, and Gemma/Gemma2 with the
Q4_K_M mix 0.88–0.96 (tolerance 0.99). Short prefixes match (≥0.9996); the drift appears at sliding-window
positions. Every tensor role quantised alone stays ≥0.997, and every kernel involved (incl. attention with
window + soft-cap + scale) passes in isolation; HF run in BF16 with DREX's activation rounding stays at 0.999. The
deviation is deterministic and identical on x86 and ARM. Root cause not isolated; real Gemma-2/3 K-quant
checkpoints should be validated against llama.cpp before shipping.

### 3.2 Phi-4-mini IQ3_XXS / IQ4_XS: B=1 decode differs from batched decode on a near-tie
Single-sequence incremental decode picks a token whose logit is 0.3% lower than batched decode / full-prefix
`forward_logits`. All projections, fused ops and the LM head are bit-identical between M=1 and M>1; the cause is in
the incremental decode path and was not isolated. Low severity.

### 3.3 OpenCL attention kernels wrong on PoCL
On PoCL, `execute_flash_gqa` and the OpenCL resident transformer (decode / Q4_0 prefill) give wrong results (max
error ~1.0), while the OpenCL linear kernels match the reference for every supported format and the same
tests pass on Vulkan. The author reported these kernels correct on an Intel Iris Xe GPU, so this may be
PoCL-specific — but OpenCL is DREX's preferred backend on Adreno (Android), so **verify on a real Adreno / Intel
GPU** before relying on it. The pre-existing `test_drex_hetero` reports the same 6 resident failures when PoCL is
present.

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
| laptop-avx2 | 14/0 | 12/0 | pass | 175/4 | hardware 8 pass, 16 skip |
| laptop-avx2-vnni | 14/0 | – | pass | 124/4 | |
| laptop-avx512 | 14/0 | – | pass | 95/4 | |
| server-x86-amx | 14/0 | 12/0 | pass | 217/4 | serve 27/0; python shared-lib pass; hardware 9/1 (OpenCL attention, 3.3); legacy_hetero 6 failures with PoCL (3.3) |
| android-arm64-i8mm (app ISA) | 14/0 | 12/0 | pass | 62/4 | Peak Mode (Pack-B) 62/4 |
| android-arm64-dotprod | 14/0 | – | pass | 20/1 | |
| edge-rpi5 (A76) | – | – | – | 22/1 | |
| edge-rpi4 (A72, NEON) | 14/0 | – | pass | 27/1 | |
| server-arm64-sve2 | 14/0 | – | pass | 27/0 | |

Every model failure in every profile is the Gemma K-quant drift of 3.1 (same variants, same numbers on x86 and ARM).
The Python runner's 5 MoE failures in that run came from a tolerance mismatch with the C++ runner, since fixed.
