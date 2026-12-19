# DREX test suite

Layered tests from single kernels up to whole models, organised by **what** is tested (core / models / hardware)
and **where** it runs (device profiles: android, laptop, server, edge). Every correctness check compares DREX with
an *independent* reference, never with DREX's own output:

| Reference ("oracle") | Used for |
|---|---|
| HuggingFace `transformers` (FP32) running the official modelling code | logits / greedy tokens of every model family |
| `gguf-py` dequantisers (llama.cpp reference tables) | every GGUF weight format (F32 ... IQ1_M) |
| llama.cpp's reference quantisers | on-load Q8_0 / Q4_0 conversion (must be byte-identical) |
| `transformers.modeling_rope_utils` | RoPE frequencies + attention scaling for default / linear / llama3 / yarn / longrope |
| llama.cpp `models/ggml-vocab-*.gguf{,.inp,.out}` | tokenizer ids (Llama-3, Qwen2, Qwen3.5, DeepSeek, GPT-2, Llama-2/Mistral SPM, Phi-3 SPM) |
| Python `regex` (full Unicode properties) | pre-tokenizer splits for every family incl. GPT-4o/Phi-4, Tekken, DeepSeek-V3 |
| straightforward FP64 loops in the tests | GEMM/GEMV, attention (GQA, sliding window, soft-cap), norms, sampling |

## Layout

```
tests/
  common/drex_test.hpp            tiny self-registering C++ test framework (--filter, --list, --json)
  core/
    test_kernels.cpp              quant formats (22 GGUF types) x M in {1..17}, fused ops, LM-head argmax,
                                  on-load conversion/packing, RoPE vs HF (incl. transformers 5 rope_parameters),
                                  RMSNorm, FlashGQA, GEMM, sampling, every probe-selectable kernel variant
                                  (F16 GEMV NR/unroll/prefetch, VNNI-4 kb_blocks, FlashGQA B_c) vs FP64
    test_strategy.cpp             strategy records and storage, promotion rules, roofline report
    test_tuner.cpp                joint kernel search, screened LM head == F16 argmax
    test_manager.cpp              full tuning cycle on a simulated model
    test_tokenizer.cpp            llama.cpp reference vocabs, pre-tokenizer fuzz vs Python regex, chat templates,
                                  stop tokens, streaming UTF-8
    gen_kernel_vectors.py         -> fixtures/kernel_vectors.gguf (needs gguf, numpy, torch, transformers 4.x or 5.x;
                                  without it the fixture-based kernel tests are skipped)
    gen_pretokenizer_vectors.py   -> fixtures/pretokenizer_cases.json
    fetch_vocabs.sh               -> fixtures/vocab/ (llama.cpp test vocabularies, MIT)
  models/
    build_reference_models.py     tiny random-weight checkpoints for 14 families + HF oracle logits/greedy,
                                  GGUF exports (F32..IQ1_M, llama.cpp-style mixes) with per-variant oracles
    gguf_export.py                llama.cpp-compatible HF -> GGUF exporter (Q/K permute, rope_freqs, LongRoPE,
                                  Gemma 1+w norms, fused Phi-3 tensors, stacked MoE experts, quant mixes)
    test_model_e2e.cpp            portable C++ runner (laptop / server / phone via adb / Pi / QEMU)
    test_models_e2e.py            same checks through the shared library + Python SDK
  hardware/
    test_backends.cpp             CUDA / ROCm / OpenCL / Vulkan / Metal / DirectML / OpenVINO / QNN / Hailo:
                                  linear parity per format, FlashAttention parity, GPU-resident model vs CPU vs
                                  oracle; heterogeneous planner invariants on synthetic phone/Pi/laptop/server
    test_v6_profile.cpp           profile schema v6 round trip, v5 compatibility, stale fingerprints,
                                  OnlineCalibrator, measured placement on six simulated machines
  devices/
    profiles.json                 device-class profiles (ISA, threads, batch, dtypes, formats, suites)
    test_serve.py                 drex_serve: OpenAI HTTP + SSE, continuous batching == sequential, KV dtypes
    toolchain-aarch64-linux-gnu.cmake
  run_all.py                      fixtures -> build every profile -> run -> results/REPORT.md
  test_drex_v3.cpp, test_drex_v4_hetero.cpp, test_python_shared.py   pre-existing suites (still run)
```

Families with HF oracles: Qwen2, Qwen2-MoE, Qwen3, Qwen3-MoE, Llama-3 (llama3 RoPE, tied), Mistral (sliding
window), Mixtral, Gemma, Gemma 2 (soft-capping, sandwich norms), Gemma 3 (dual RoPE, layer_types), Phi-3,
Phi-4-mini (partial rotary + LongRoPE), DeepSeek-V2 and DeepSeek-V3 (MLA, sigmoid group routing).
Per family the runners check: logits for 8 prefix lengths, top-1 agreement, greedy tokens (up to the first
step where the oracle itself is ambiguous), B=2 vs B=1 decode equality, lossless speculative decoding, quantised
KV caches (int8 / fp8 / q4_0) and on-load dtypes (bf16, f32, bf16_vnni2, q8_0, q8_vnni4, q4_0, Pack-B).

**Batch invariance is strict.** B=2 decode must equal B=1 decode token-for-token for 12 tokens for every
weight format, BF16 included, and `drex_test_kernels` checks bitwise that every linear / fused / packed
kernel gives identical rows for M in {1,2,3,4,5,8,17} (VNNI-4 also at K = 4096). The one exception is native F16
weights: the F16 GEMV and GEMM add in different orders for speed, so batched rows are held to a bound instead
(within 1e-5 of the row's largest output and 1 BF16 ulp; measured drift about 2e-7). This holds per ISA build; results are not expected to
be bit-identical across ISAs (AVX2 vs AVX-512 vs AMX vs NEON).

## Running

Prerequisites for fixtures (host only): `pip install torch transformers gguf safetensors tokenizers regex numpy`.

```bash
python3 tests/run_all.py                       # everything available on this machine
```

```bash
python3 tests/run_all.py --profiles laptop-avx2,server-x86-amx --no-fixtures
```

```bash
ctest --test-dir build --output-on-failure      # all 10 C++ programs: drex_test_{kernels,strategy,tuner,manager,tokenizer,models,hardware,v6_profile}, test_drex_core, test_drex_hetero
ctest --test-dir build -L core --output-on-failure
```

```bash
./build/tests/drex_test_models --filter phi4_mini
```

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
