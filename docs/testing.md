# Testing

Every correctness check compares DREX with an *independent* reference, never with DREX's own output.
The C++ suites are organised by pipeline stage ([tests/README.md](../tests/README.md)); the Python
suites, fixture generators and the device-profile runner are in [python/tests/](../python/tests/README.md).

## References ("oracles")

| Reference ("oracle") | Used for |
|---|---|
| HuggingFace `transformers` (FP32) running the official modelling code | logits / greedy tokens of every model family |
| `gguf-py` dequantisers (llama.cpp reference tables) | every GGUF weight format (F32 ... IQ1_M) |
| llama.cpp's reference quantisers | on-load Q8_0 / Q4_0 conversion (must be byte-identical) |
| `transformers.modeling_rope_utils` | RoPE frequencies + attention scaling for default / linear / llama3 / yarn / longrope |
| llama.cpp `models/ggml-vocab-*.gguf{,.inp,.out}` | tokenizer ids (Llama-3, Qwen2, Qwen3.5, DeepSeek, GPT-2, Llama-2/Mistral SPM, Phi-3 SPM) |
| Python `regex` (full Unicode properties) | pre-tokenizer splits for every family incl. GPT-4o/Phi-4, Tekken, DeepSeek-V3 |
| straightforward FP64 loops in the tests | GEMM/GEMV, attention (GQA, sliding window, soft-cap), norms, sampling |

Families with HF oracles: Qwen2, Qwen2-MoE, Qwen3, Qwen3-MoE, Llama-3 (llama3 RoPE, tied), Mistral (sliding
window), Mixtral, Gemma, Gemma 2 (soft-capping, sandwich norms), Gemma 3 (dual RoPE, layer_types), Phi-3,
Phi-4-mini (partial rotary + LongRoPE), DeepSeek-V2 and DeepSeek-V3 (MLA, sigmoid group routing).
Per family the runners check: logits for 8 prefix lengths, top-1 agreement, greedy tokens (up to the first
step where the oracle itself is ambiguous), B=2 vs B=1 decode equality, lossless speculative decoding, quantised
KV caches (int8 / fp8 / q4_0) and on-load dtypes (bf16, f32, bf16_vnni2, q8_0, q8_vnni4, q4_0, Pack-B).

## Batch invariance

**Batch invariance is strict.** B=2 decode must equal B=1 decode token-for-token for 12 tokens for every
weight format, BF16 included, and `drex_test_kernels_cpu` checks bitwise that every linear / fused / packed
kernel gives identical rows for M in {1,2,3,4,5,8,17} (VNNI-4 also at K = 4096). The one exception is native F16
weights: the F16 GEMV and GEMM add in different orders for speed, so batched rows are held to a bound instead
(within 1e-5 of the row's largest output and 1 BF16 ulp; measured drift about 2e-7). This holds per ISA build; results are not expected to
be bit-identical across ISAs (AVX2 vs AVX-512 vs AMX vs NEON).

## Running

```bash
scripts/run/test.sh                                     # build + ctest (Linux/macOS; scripts\run\test.bat on Windows)
ctest --test-dir build --output-on-failure -L core      # or -L <stage>, -L models, -L hardware, -L python
python3 python/tests/run_all.py                         # fixtures + every device profile this host can run
python3 python/tests/run_all.py --profiles laptop-avx2,server-x86-amx --no-fixtures
python3 python/tests/run_all.py --profiles android-arm64-i8mm --adb      # on a connected phone
```

`run_all.py` generates the fixtures (prerequisites: `pip install torch transformers gguf safetensors tokenizers
regex numpy`), configures and builds each device profile with its ISA, runs its suites and writes
`tests/results/<profile>/<suite>.json`, `tests/results/summary.json` and `tests/results/REPORT.md`.
Without fixtures the fixture-based cases skip with a reason.

## Device profiles

Device profiles (`tests/devices/profiles.json`):

| Profile | What it emulates | How it runs here |
|---|---|---|
| `laptop-avx2`, `laptop-avx2-vnni`, `laptop-avx512` | x86 laptops by ISA tier | native, ISA-restricted builds |
| `server-x86-amx` | Xeon AMX server, NUMA pool, batch 8, quantised KV, `drex_serve`, Python SDK | native |
| `android-arm64-i8mm` | Snapdragon 8 Gen 1+ / 8 Elite (the dreX_AI app ISA), GGUF models, Peak Mode | QEMU or `--adb` |
| `android-arm64-dotprod` | ARMv8.2 phones without i8mm | QEMU `-cpu cortex-a76` or `--adb` |
| `edge-rpi5`, `edge-rpi4` | Raspberry Pi 5 (A76 dotprod) / Pi 4 (A72 NEON) | QEMU |
| `server-arm64-sve2` | Graviton4 / Grace (SVE2) | QEMU `-cpu max` |

ARM profiles need `g++-aarch64-linux-gnu` and `qemu-user`. On a real phone: connect it with USB debugging and pass
`--adb` (binaries + fixtures are pushed to `/data/local/tmp/drex`). On a Raspberry Pi, build natively and run
`DREX_TEST_FIXTURES=<copied fixtures> ./build/tests/drex_test_models`.

Software GPUs for CI: Mesa lavapipe (`mesa-vulkan-drivers`) exercises the real Vulkan backend including the
GPU-resident engine; PoCL (`pocl-opencl-icd`) runs the OpenCL kernels when `DREX_OPENCL_ALLOW_CPU=1`.

## Tolerances

* BF16 tier (DREX BF16 activations vs FP32 oracle on identical weights): min cosine 0.995, rel-L2 0.10.
* GGUF / on-load quantised tiers: the oracle uses the *same* quantised weights (dequantised by the reference
  implementation) and mirrors DREX's Q8 activation rounding for act-Q8 formats, so only kernel error remains
  (cosine 0.99).
* MoE routers on random weights have near-tied experts: one outlier prefix is allowed (BF16), looser bounds once
  weights are quantised. Quantised KV caches are lossy by design (int8 0.99, fp8 0.96, q4_0 informational).
* Greedy tokens are compared up to the first oracle step whose top-1/top-2 margin is below the tier threshold.

## Test report (2026-12-14)

The latest full run. It predates the v5.0 move of files into pipeline-stage folders; suite names below are
the pre-v5 ones (`test_drex_core` and `test_drex_hetero` are now split across the stage suites, see
[CHANGELOG.md](../CHANGELOG.md)).

Date: 2026-12-14 · Branch `claude/sharp-darwin-90v9mj` · Host: 4-core Xeon (Sapphire Rapids: AVX-512 BF16/VNNI + AMX),
no physical GPU/NPU. AArch64 profiles were cross-compiled and run under QEMU user-mode emulation; Vulkan and
OpenCL ran on Mesa lavapipe and PoCL (software devices). Reproduce with `python3 python/tests/run_all.py`
(raw per-suite results land in `tests/results/`).

The models used are tiny random-weight versions of each architecture (2–6 layers, hidden 256, vocab 512), built
with the official HuggingFace code. They exercise every code path of the real architectures but say nothing about
speed or output quality of real checkpoints.

### 1. Summary

| Area | Result |
|---|---|
| Kernels (22 GGUF formats, GEMM/GEMV for M=1..17, fused ops, RoPE, norms, attention, sampling) | **pass** on every ISA profile |
| Tokenizers (7 llama.cpp reference vocabularies, 378 strings; 7 pre-tokenizer families x 2037 fuzz strings) | **pass** (exact) |
| Model families vs HF oracle, safetensors BF16 (14 families) | **14/14 pass** |
| GGUF formats incl. llama.cpp-style IQ3_XXS / IQ2_XXS / IQ1_S / Q4_K_M mixes | **pass** (Gemma 1/2/3 K-quant drift resolved, 3.1) |
| On-load dtype conversion (bf16, f32, bf16_vnni2, q8_0, q8_vnni4, q4_0, Pack-B) | pass; Q8_0/Q4_0 byte-identical with llama.cpp |
| Batching B=2..8, lossless speculative decoding, quantised KV caches | **pass**; decode is bit-identical at any batch size for every weight format (3.2); since the native F16 kernels, F16 is held to a 1-BF16-ulp bound instead (section 5) |
| `drex_serve` (OpenAI HTTP + SSE, continuous batching, int8/q4_0 KV) | **27/27 pass** |
| Vulkan backend incl. GPU-resident engine (lavapipe) | **pass** |
| OpenCL backend (PoCL) incl. flash attention and GPU-resident engine | **pass** (kernel fixed, 3.3) |
| CUDA, ROCm, Metal, DirectML, OpenVINO, QNN HTP, Hailo | not testable here (no hardware); skipped with reason |
| Heterogeneous planner (synthetic phone / Pi+Hailo / RTX laptop / 2xGPU server / CPU-only) | pass |

ARM / device-profile table: see section 4.

### 2. Bugs found and fixed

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
assertions in the pre-existing `tests/kernels/cpu/test_cpu_ops.cpp` that required FP32-exact results for those formats now use
relative tolerances (commented in place). The legacy SentencePiece test now relies on the SentencePiece default
dummy prefix when a `tokenizer.json` has no normaliser section.

### 3. The three former open issues (all resolved)

| # | Bug | Effect | Fix |
|---|---|---|---|
| 16 | Test oracle used HF's default SDPA attention, which silently ignores Gemma 2's `attn_logit_softcapping` | the *reference* was wrong for Gemma 2 at long positions | oracle runs `attn_implementation="eager"` |
| 17 | OpenCL flash-attention kernels kept the online-softmax state in `__local` memory updated by one lane (`if (lid==0)`) between barriers inside a loop; PoCL mis-executes that pattern | OpenCL attention and the GPU-resident engine wrong (max error 2.7) | every lane keeps the running max/sum in registers; no single-lane block |
| 18 | `apply_swiglu_f32_to_bf16` was inlined differently into the M=1 and M>1 FFN paths under `-ffast-math` | 1-ulp difference in one FFN element flipped near-tied tokens: B=1 decode != batched decode (Phi-4-mini IQ3_XXS/IQ4_XS) | function marked `noinline`, one rounding path |
| 19 | Batched MoE summed expert outputs in expert-id order, single-token path in router-rank order | MoE decode depended on batch size | batched path accumulates per token in rank order |
| 20 | BF16 weights: the GEMV (M=1) split each dot product over 2–4 accumulators, the GEMM (M>1) used one accumulator, `dpbf16` on AVX-512 BF16 and split K into 256-wide blocks | BF16 models picked a different token in batched decode on near-ties (1–6 of 40 runs per model) | one per-output reduction for both: the GEMV is the GEMM microkernel with one row; BF16 GEMMs no longer split K; out-of-line scalar tail |
| 21 | SwiGLU applied a vector `exp` to full chunks and a scalar `exp` to the leftover elements; decode calls it on 8-element tiles (all leftover on AVX-512), batched on whole rows | same element rounded differently at batch size 1 and > 1 | leftovers run through the same vector code (masked / padded) |
| 22 | GeGLU / hetero FFN activation split the flat `M x inter` array into thread ranges that depend on M | vectorised vs scalar `tanh` landed on different elements per batch size (Gemma) | fixed (row, 256-column) work blocks |
| 23 | Pack-B: packed GEMVs used 2–4 accumulators (and `bfdot` on ARM); the 4-row panel kernels used one. Batches of ≥ 4 rows took the panel kernel | Peak Mode (Pack-B) decode at B ≥ 4 differed from B=1 | GEMVs use the panel kernels' single-accumulator order; ranges starting inside a panel use the panel kernel too |
| 24 | AMX (`BF16_VNNI2`) only ran for blocks of ≥ 8 rows; other rows used AVX-512, whose summation order differs from the AMX tile's | on AMX CPUs, a token's logits depended on how many rows shared its tile | when AMX is available every row goes through AMX (an AMX row's result does not depend on the tile height: verified bitwise) |
| 25 | Batched LM-head argmax used a different dot routine for the last `N mod 4` vocabulary rows | could break greedy ties differently from B=1 | same microkernel for every row |
| 26 | Q8/Q4 VNNI-4 (quantised Pack-B) on CPUs without int8 dot instructions (plain AVX2, Raspberry Pi 4): the portable fallback was inlined into the GEMV and the panel kernel, and `-ffast-math` contracted `scale x d x isum` differently in each; ranges starting inside a panel used a third formula | hundreds of outputs (261–854 per format in the kernel test) differed between M=1 and M>1; found by the new bitwise test | fallback moved out of line; mid-panel ranges use the panel kernel |
| 27 | GCC clones `noinline` functions per call site (constant-propagated copies, e.g. `bias = nullptr`), and the clones can round differently under `-ffast-math` | defeated the out-of-line fixes above on AVX2 | `DREX_NOINLINE` is `noinline, noipa` on GCC: one body for every caller |

#### 3.1 Gemma 2 / Gemma 3 K-quant "drift"
Two causes, neither a DREX logic bug. (a) Gemma 2: the oracle was wrong (#16). With eager attention, gemma2 Q4_K
matches at cos ≥ 0.9994 at every position. (b) Gemma 1 Q4_K_M mix (0.957) and Gemma 3 Q4_K (0.987): positions where
attention is nearly one-hot are ill-conditioned. HF itself, run with BF16 activations like DREX, lands at 0.972 /
0.978 from its own FP32 result, while DREX vs that BF16 HF run is 0.998. The fixture builder now measures each
oracle's own sensitivity to activation-sized noise (`noise_floor_cos`) and the runners widen the GGUF tolerance to
twice that floor. All Gemma variants pass on x86 and ARM.

Remaining design note: DREX keeps the residual stream and KV cache in BF16 where llama.cpp uses F32/F16, so on
ill-conditioned positions it is slightly less precise than llama.cpp. Still worth one check of a real Gemma 2/3
K-quant checkpoint against llama.cpp.

#### 3.2 Batch invariance (all weight formats)
Fixed by #18–#27 (see section 5 for later changes: native F16 kernels and the VNNI-4 tile fix). A token's logits are now bit-identical whether it is decoded alone or with other sequences, for
every weight format: BF16, F32, F16, all GGUF quantisations, on-load Q8_0/Q4_0, and all Pack-B layouts (BF16
packed NR 4/8/16, BF16 VNNI-2 NR 8/16 incl. AMX, Q8/Q4 VNNI-4).

Stress test, B=1 vs B=2 and B=4 greedy decode for 24 tokens on random prompts, plus decode vs full-prefix
`forward_logits` argmax at 3 positions per prompt:

| Weights | Before | After |
|---|---|---|
| BF16, all 14 families (100 prompts each) | 1–6 of 40 runs diverged per model (Qwen2, Llama 3, Phi-4-mini, Qwen3-MoE) | **0 / 1400** runs diverged, 0 / 4200 prefill mismatches |
| Pack-B BF16 / VNNI-2 / packed (Qwen2, Llama 3, Phi-4-mini, Gemma 2, Qwen3-MoE; 60 prompts each) | up to 6 / 40 at B=4 | **0 / 900** |
| Pack-B quantised Q8_0 / Q4_0 / Q4_K | – | **0 / 780** |
| Quantised GGUF (previous round) | 5 / 800 (Phi-4-mini / Llama 3 IQ3_XXS, IQ4_XS) | 0 / 200 and 0 / 40 per family x format |

The tests now enforce this exactly: the kernel suite requires every row of an M-row linear (M = 1..17; FP32 and BF16
output; every GGUF format and every Pack-B layout; fused gate/up and QKV) to be bit-identical to the same row
computed alone; on the previous commit these checks fail with up to 965 differing outputs per format. Both model
runners require all 12 batched greedy tokens to match B=1 for every weight tier, not just quantised ones.

Speed (BF16 Qwen2-shaped 0.5 B model, 4 cores, best of 3, before -> after): prefill 256 tokens 195–228 -> 228–255
tok/s, decode B=1 42–46 -> 46 tok/s, decode B=4 89–93 -> 122–124 tok/s. Pack-B single-sequence decode 17–19 -> 16–17
tok/s (single-accumulator GEMV); Pack-B prefill and B=4 decode unchanged.

#### 3.3 OpenCL attention and resident engine
Fixed by #17. Flash-attention parity max error now ≤ 0.0075; the GPU-resident engine on an OpenCL-only device runs
"GPU-Resident Full" and matches the oracle (rel L2 ≤ 0.045 for Q8_0/Q4_0/Q4_K/Q6_K/Q4_K_M); the pre-existing
`test_drex_hetero` passes fully with PoCL. `run_all.py` now runs the resident test a second time with Vulkan hidden
so OpenCL is exercised (`hardware_opencl`). This was verified on a software OpenCL device only; confirm once on a
real Adreno or Intel GPU.

#### 3.4 Coverage limits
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

### 4. Device profiles

Passed / failed / skipped per suite from the final `python/tests/run_all.py` run (`legacy_*` = the pre-existing suites).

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

### 5. Update 2026-12-17: profile schema v6, transformers 5, VNNI-4 batch fix

Same host type (4-core Sapphire Rapids Xeon, no GPU/NPU). `ctest`: all 7 programs pass (`drex_test_kernels_cpu` 19/0/0
with the fixture generated, `drex_test_loader`, `drex_test_hal`, `drex_test_profiler` 13/0, `test_drex_core`,
`test_drex_hetero`; `drex_test_models` skipped its checks because the model fixtures were not built this round).

| # | Change | Effect | Test |
|---|---|---|---|
| 28 | Kernel tile sizes, GEMV rows, prefetch, VNNI-4 K-tiles, Flash-GQA `B_c`, Split-KV and prefill thresholds, thread-pool sub-chunks and GPU GEMV→GEMM cutoffs read from the probed profile (schema v6) | defaults unchanged on unprobed machines | every selectable variant vs FP64 in `drex_test_kernels_cpu`; `drex_test_profiler` |
| 29 | Config files saved by transformers 5 (`rope_parameters`, Gemma 3 nested layout) were read only partly | YaRN / LongRoPE / Llama-3 models saved with transformers 5 got wrong RoPE frequencies | `rope_parameters_v5_layout_matches_v4_rope_scaling`; RoPE vectors from transformers 4.57.6 and 5.27.1 |
| 30 | YaRN `factor` was recomputed from `max_position_embeddings / original_max_position_embeddings` when the original length was given | differed from current transformers when the two disagree | new `yarn_factor` RoPE case |
| 31 | Q8_VNNI4 `MR = 12` tile used `float(i − sum128) × d`, the other tiles `fmsub(i, d, d·sum128)` | batches of ≥ 12 rows differed in the last bit from single rows | VNNI-4 batch check, also at K = 4096 |
| 32 | Q4_VNNI4 (symmetric Q4_0): GEMV and `MR = 8 / 4` tiles folded the −8 offset in floating point, the `MR = 12` tile in exact INT32 | same as 31 | same |

Speed of 31–32 on this host: Q8_VNNI4 prefill 4–9 % faster, Q4_VNNI4 `M = 1..8` about 5–8 % faster, nothing slower
beyond noise.

**F16 exception.** The native F16 kernels (added before this round) use a multi-accumulator GEMV for decode and a
register-blocked GEMM for prefill; they add in different orders, so F16 batched rows are not bit-identical to
single rows. Making them identical would cost decode or prefill speed, so the kernel suite checks a bound instead:
within 1e-5 of the row's largest output and 1 BF16 ulp (measured drift about 2e-7, BF16 outputs identical in the
test).

Not covered here: `drex_probe` on real GPU/NPU hardware and end-to-end model comparisons against llama.cpp after
the v6 changes (they need the target laptop).

### 6. Update 2026-12-19: execution strategies, screened LM head, build scripts

Host: Windows 11 laptop, i7-1165G7 (AVX-512 VNNI), Iris Xe. `ctest`: all 11 programs pass.

**Fixed:** `backend_directml_linear_parity_all_formats` failed for all 22 weight formats. DirectML requires tensor sizes
that are a multiple of 4 bytes, and an FP16 tensor with an odd number of elements (odd batch x odd row count; the fixture
has 37 rows) is not. The backend now rounds the sizes it gives to DirectML. All formats match the reference for batches of
1, 16 and 45 on Iris Xe. No NPU was available to test.

| Suite | Covers |
|---|---|
| `drex_test_tuner` | strategy records and storage, promotion rules, roofline report |
| `drex_test_tuner` | joint kernel search; screened LM head vs full F16 argmax on 400 inputs including ties and near-ties (0 differences) |
| `drex_test_tuner` | full tuning cycle on a simulated model |

* Llama-3.2-1B F16 with tuning on and off gives identical tokens (6 prompts x 80 tokens, greedy).
* `scripts\build\build_lib.bat`, `scripts\build\build.bat`, `scripts\build\profile.bat`, `scripts\run\bench.bat` and `scripts\build\build_android.bat` treated an exit code of -1 as success,
  so a failed link ended with "Ready". They now stop with exit code 1 (checked for `scripts\build\build_lib.bat` with a stub compiler).
* Not covered: `drex_test_models` without generated fixtures, Android, and GPUs or NPUs of other vendors.
