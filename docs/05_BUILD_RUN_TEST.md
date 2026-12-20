# 5. Build, run, test, benchmark

## 5.1 Prerequisites

| Target | Needs |
|--------|-------|
| Windows desktop | CMake ≥ 3.25, MSVC 2022+ / Intel oneAPI `icx-cl` (full DirectML NPU/GPU) **or** MinGW-w64 GCC ≥ 13 + Ninja (CPU + OpenCL + Vulkan + CUDA; DirectML uses safe stub fallback), optional Python 3 (tokenizer helper) |
| Linux/macOS | CMake, GCC ≥ 13 or Clang ≥ 17 (C++23), optional libnuma |
| Android native tools | Android NDK r27c (`ANDROID_NDK_HOME`), Ninja, `adb` |
| Android app | JDK 17, Android SDK (platform 35, build-tools 35.0.0), Gradle 8.10.2, NDK `27.2.12479018` |

CMake notes: C++23 (C++26 with Intel LLVM); options `DREX_BUILD_SHARED`, `DREX_BUILD_TESTS`, `DREX_BUILD_TOOLS`, `DREX_NATIVE_ARCH` (use `-march=native`), `DREX_ENABLE_OPENMP`; cache var `DREX_ISA` (`auto, amx, avx512_bf16, avx512_vnni, avx512, avx2_vnni, avx2, amd, neon, neon_dotprod, neon_i8mm, sve, sve2`) selects the `-m...` flags.

## 5.2 Scripts

```powershell
.\machine_setup.bat --auto      # One-shot PCI-detected setup across CUDA, ROCm/HIP, OpenVINO, DirectML, OpenCL, Vulkan, Hailo & Android/QAIRT: installs tools/deps, persists PATH & env vars, probes HW, builds all targets & runs CTest
.\profile.bat                   # Exhaustive per-dtype roofline vs. achieved % + HW subset guide + header codegen
.\build_lib.bat                 # Compile optimized lib\drex_lib.dll (.so) & build\drex_cli.exe
.\bench.bat <model.gguf> --dtype auto,bf16,q8_vnni4 --batch 1,4 --hw-all
.\chat_win.bat                  # One-click interactive chat /bench /peak /tune /hw
.\build.bat all                 # Full build including C++ test binaries
.\build-android.bat all         # Cross-compile ARM64 native binaries via NDK
.\build-android.bat apk         # Build dreX_AI.apk cleanly via android\gradlew.bat (bundled Gradle wrapper)
```
On Linux / macOS / Raspberry Pi, run `./machine_setup.sh --auto` (add `--with-hailo` on Raspberry Pi AI HAT+, `--with-openvino` for Intel NPU/GPU runtime, or `--android` for Android SDK/NDK), then `./profile.sh` → `./build_lib.sh` → `./bench.sh` / `./chat_linux.sh` / `./build-android.sh apk`.
`build-android.bat` details: `all` / `shared` use ABI `arm64-v8a`, API `android-29`, default ISA `neon_dotprod`, build dir `build-android-<ISA>` (Ninja when present else NDK `make.exe`); `apk` uses `android\gradlew.bat` and copies `dreX_AI.apk` to the repo root.

### Which ISA for a phone?
| ISA value | Use for |
|-----------|---------|
| `neon_dotprod` | Broadest (ARMv8.2+ phones) |
| `neon_i8mm` | ARMv8.6+ (Snapdragon 8 Gen 1+/Elite, Dimensity 9000+, Tensor G2+...) — recommended; **used by the app** |
| `sve2` | ARMv9 chips that actually implement SVE2 (some MediaTek/Exynos/Tensor). **Snapdragon 8 Elite (Galaxy S25 Ultra) does not** -> `SIGILL` crash |

## 5.3 Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `DREX_DTYPE` | `auto` | Runtime weight format: `bf16, bf16_vnni2, f32, q8_0, q8_vnni4, q4_0, bf16_packed, f32_packed` |
| `DREX_PACK_B` | probed | Interleave weights into NR panels |
| `DREX_PACK_VNNI` | probed | Use VNNI-2/4 panel packing when pack_b |
| `DREX_NO_SLEEP` | `1` | `1`: spin between tokens, park after 200 ms without work; `0`: park much sooner |
| `DREX_NUMA` | auto | NUMA-aware allocation + stealing |
| `DREX_ISA` | `auto` | Force ISA |
| `DREX_THREADS` | physical cores | Worker count |
| `DREX_PE_RATIO` | 0.60 | E-core weight |
| `DREX_BATCH_SIZE` | 1 | Batch capacity |
| `DREX_MR/NR/GEMV_NR/UNROLL/PREFETCH_DIST/MC/NC/KC` | probed | Manual kernel tuning |
| `DREX_TUNE` | `auto` | Strategy tuning mode (`auto`, `quick`, `deep`, `verify`, `off`) |
| `DREX_CACHE_DIR` | per-user cache folder | Where tuned strategies are stored |
| `DREX_REPROFILE`, `DREX_QUICK_PROBE`, `DREX_BUILD_DIR` | — | Script controls |

## 5.4 CLI (`tools/drex_cli.cpp`)

```
drex_cli --mode chat|bench|llm --model <dir|file.gguf> --prompt "text" --max-tokens 64 --temp 0.0
         [--top-k 40 --top-p 0.9 --min-p 0.0 --repeat-penalty 1.0 --presence-penalty 0 --frequency-penalty 0 --seed 42]
         [--tokenizer <dir>] [--tokens 1,2,3] [--batch N] [--dtype auto|f32|bf16|bf16_vnni2|q8_0|q8_vnni4|q4_0] [--pack-b]
         [--hw-cpu | --hw-gpu | --hw-npu | --hw-all | --hw cpu+gpu] [--no-hetero]
         [--tune auto|quick|deep|verify|off] [--tune-budget <s>] [--strategy-cache <dir>] [--show-strategy] [--strategy-report <file>]
         [--speculative] [--draft-model <gguf>] [--draft-k 4] [--max-seq 2048] [--profile drex_hw_profile.json]
modes: chat | bench | llm | t2i | i2i | edit   (image modes take --dit --vae --text-encoder --width --height --steps --cfg --seed)
```
For GGUF models, `drex_cli` uses the zero-Python native BPE tokenizer; `--tokens` passes explicit token IDs directly. `--mode bench` pre-warms shards/resident buffers and prints `TTFT`, `Prefill Speed`, `Decode Speed`, `ITL Avg/p50/p95/min/max`, `GPU Offload`, `HW Mask`, and `Placement` (`GPU-Resident Full`, `Tiered`, `CPU-Only`). Composable hardware flags (`--hw-cpu`, `--hw-gpu`, `--hw-npu`, `--hw-all`, `--hw cpu+gpu`) route execution through `HeterogeneousPlanner::set_allowed_mask(...)`, while `--dtype` converts compressed GGUFs cleanly on load when requested.

Also includes [`tools/drex_serve.cpp`](../tools/drex_serve.cpp) for continuous-batching OpenAI HTTP (`POST /v1/chat/completions`, `GET /v1/models`, `GET /metrics`) with PagedAttention and `--kv-dtype <bf16|int8|fp8_e4m3|q4_0>`.

## 5.5 Tests

The full suite lives in `tests/` (see `tests/README.md`, results write-up in `tests/TEST_REPORT.md`):

```bash
python3 tests/run_all.py                                   # build + run every device profile this host can run
python3 tests/run_all.py --profiles server-x86-amx --no-fixtures
./build/tests/drex_test_kernels --filter batch                    # one suite, filtered (--list shows names)
```
`drex_test_kernels` compares against reference vectors from `tests/core/gen_kernel_vectors.py` (needs `gguf`, `numpy`, `torch` and `transformers` 4.x or 5.x); without the generated fixture those tests are skipped.
| Binary | What it checks |
|---|---|
| `drex_test_kernels` | 22 GGUF formats, fused ops, packing, RoPE (vs transformers 4.x/5.x, incl. the v5 `rope_parameters` layout), norms, FlashGQA, sampling; every probe-selectable kernel variant (F16 GEMV NR/unroll/prefetch, VNNI-4 `kb_blocks`, Flash-GQA `B_c`) vs FP64; bitwise batch invariance for M ∈ {1,2,3,4,5,8,17} (F16: bounded drift ≤ 1e-5 / 1 BF16 ulp) |
| `drex_test_strategy` | Strategy records and storage, promotion rules, roofline report |
| `drex_test_tuner` | Joint kernel search; the screened LM head always returns the F16 argmax |
| `drex_test_manager` | Full tuning cycle on a simulated model: provisional → validated, rejected candidates, budgets |
| `drex_test_tokenizer` | llama.cpp reference vocabs, pre-tokenizer fuzz vs Python `regex`, chat templates |
| `drex_test_models` | 14 families vs HuggingFace for BF16/Pack-B/quants; batched == single decode for 12 tokens |
| `drex_test_hardware` | GPU/NPU backend init/teardown and parity |
| `drex_test_v6_profile` | Profile round trip, v5 compatibility, stale fingerprints, `OnlineCalibrator`, and zero-static placement on six simulated machines |

Device profiles (`tests/devices/profiles.json`): `laptop-avx2`, `laptop-avx2-vnni`, `laptop-avx512`, `server-x86-amx`, `android-arm64-i8mm`, Raspberry Pi 4/5 and an SVE2 ARM server (AArch64 profiles cross-compile and run under QEMU, or on a phone with `--adb`).

Legacy suites (also run by `ctest`, 10 C++ programs in total with the 8 `drex_test_*` suites above):

```powershell
ctest --test-dir build --output-on-failure -V          # Runs the drex_test_* suites, test_drex_core, test_drex_hetero (+ test_python_shared when Python is found)
.\build\test_drex_core.exe                             # 25 core CPU/ISA/model/tokenizer tests
.\build\test_drex_hetero.exe                           # Heterogeneous planner, CPU VNNI K-quant, & live GPU/NPU parity tests
python .\tests\test_python_shared.py                   # 11 shared-library checks (via lib\drex_lib.dll)
```
What the C++ suites cover:
- `test_drex_core` (25 tests): microkernel/GEMV vs FP64; fused SwiGLU; fused residual-norm; flash-GQA vs FP64; P/E scheduler; mmap + prefill/decode KV consistency (`max_diff=0`); MoE; hybrid DeltaNet; VL; GELU; quantized kernels; Q4_0/Q4_K/Q6_K; GGUF E2E; speculative decoding; Pack-B; universal conversion; thread pool; batching bit-exactness; C ABI; VNNI-2/4; NUMA/roofline; ARM ISA parsing; `Q4_VNNI4`/`Q2_K`/`Q3_K`/`IQ*`/`AWQ`/`GPTQ`/`MXFP4`; native SentencePiece tokenizer.
- `test_drex_hetero`: multi-device $O(1)$ roofline planner, capacity-tiered `GPU -> NPU -> CPU` placement (`GpuResidentFull`, `NpuResidentFull`, `TieredGpuNpuCpu`), CPU AVX2-VNNI `Q5_0`/`Q4_K`/`Q6_K` parity (`max_rel <= 0.0106`), live CUDA/OpenCL/Vulkan/DirectML parity & FlashAttention-2, GPU-resident forward passes, Split-KV & quantized KV-cache, True PagedAttention, Llama/Gemma/Mistral/Phi/DeepSeek MLA components, simulated `DeviceLost` fallback, and QNN/OpenVINO/Hailo tests.

Synthetic test models are generated by `scripts/synth_models.py` (deterministic random weights for each architecture), so tests do not need downloads.

## 5.6 Benchmarks

`scripts/bench_models.py` (via `bench.bat`) drives the single canonical shared library (`lib/drex_lib.dll` / `lib/libdrex_lib.so`) and prints prefill tok/s, decode tok/s, wall time, and GPU offload per `(model, dtype, B)`. For A100 / datacenter CUDA comparisons against vLLM, use `scripts/bench_vs_vllm.py` (set `DREX_CUDA_TUNE_LOG=1` to inspect live per-input-size kernel selections).
- **NVIDIA A100-SXM4-80GB (`drex_A100_profile.json`, Dynamic CUDA Engine vs. vLLM 0.19.1 — 45/45 Wins, [`benchmark_report_vs_vllm.pdf`](../benchmark_report_vs_vllm.pdf)):**
  - `Qwen2.5-1.5B-Instruct` (BF16): prefill up to **68,448 tok/s** (`pp2048`), `pp8192` **59,396 tok/s** (**1.04×** vs. vLLM, **39.24×** vs. baseline DREX), `tg128` **388.6 tok/s** (**1.57×** vs. vLLM).
  - `Phi-4-mini-instruct` (Q8_0): prefill up to **28,861 tok/s** (`pp2048`, **18.41×** vs. vLLM), `pp8192` **25,645 tok/s** (**16.45×** vs. vLLM), `tg128` **270.2 tok/s** (**1.70×** vs. vLLM).
  - `Llama-3.2-3B-Instruct` (Q4_K_M): prefill up to **32,301 tok/s** (`pp2048`, **16.61×** vs. vLLM), `pp8192` **29,003 tok/s** (**15.00×** vs. vLLM, **53.00×** vs. baseline), `tg128` **369.9 tok/s** (**1.55×** vs. vLLM).
- **RTX 5050 + i7-13700HX (`Qwen2.5-0.5B-Instruct Q4_K_M`, v4.1 GPU-Resident + CUDA Graph):**
  - `drex_cli.exe --mode bench` (`45 -> 32` tok): Placement `GPU-Resident Full (24/24 layers + LM Head, CUDA Graph)`, `100.00%` GPU, **TTFT `20.70 ms`** (**`2,173.66 tok/s`**), **Decode `255.93 tok/s`** (**ITL `3.91 ms` avg, `3.60 ms` p50, `3.33 ms` min**).
  - `bench.bat` (`lib/drex_lib.dll`): `auto B=1` prefill **2,002.5 tok/s** / decode **288.39 tok/s**, `auto B=4` prefill **3,249.0 tok/s** / decode **686.40 tok/s**, `q8_0 B=1` **322.83 tok/s**, `q4_0 B=4` **725.16 tok/s** (`100.0%` GPU).
  - CPU-only reference (`--no-hetero`, `i7-13700HX` `avx2_vnni`): prefill **284.79 tok/s**, decode **58.83 tok/s** (exact greedy token parity with GPU-resident).
- **CPU-only laptop reference (`i7-1165G7`, 4P, `avx512_vnni`, 37 GB/s) for Qwen2.5-0.5B:** `q8_vnni4` `B=1` prefill 699 tok/s, decode 55 tok/s, `B=4` decode 176 tok/s.

Benchmarking rules: warm up once; fix `--temp 0`; use identical prompts; run 3+ times; close other apps (and run probes/builds/benchmarks strictly one at a time); on laptops/phones stay plugged in and in a consistent thermal/power state.

## 5.7 Shared library and Python

`lib/drex_lib.dll` (Windows) / `lib/libdrex_lib.so` (Linux) / `lib/libdrex_lib.dylib` (macOS) is the single canonical shared library output location and exports the C ABI in `runtime/c_api.h` (`drex_create_v2`, `drex_set_hw_mask`, `drex_sampling_default`, `drex_generate_stream`, `drex_generate_speculative`, `drex_forward_logits`, `drex_generate_batch_ex`, `drex_image_create_ex`). Python SDK [`python/drex.py`](../python/drex.py):

```python
from python.drex import DrexRuntime, SamplingParams, HW_CPU, HW_ALL, compiled_config
sp = SamplingParams(temperature=0.7, top_k=40, top_p=0.9, min_p=0.05, repeat_penalty=1.1, presence_penalty=0.0, seed=42)
with DrexRuntime(max_seq_len=512, max_batch_size=4, dtype="auto", hw_mask=HW_ALL) as rt:
    rt.load_model("./models/qwen2.5-0.5b-instruct-q4_k_m.gguf")
    out = rt.generate([1, 2, 3], max_new_tokens=32, sampling=sp)
    batch_out = rt.generate_batch([[1,2,3],[4,5,6,7]], max_new_tokens=32)
    print(rt.placement_summary(), rt.stats())
```
Ownership rules: caller allocates output buffers; `drex_destroy` frees the runtime; errors via negative return + `drex_last_error`.

## 5.8 Converting models
`scripts/quantize_to_gguf.py` turns a HF safetensors checkpoint into GGUF (`Q4_0`/`Q4_K`/`Q8_0`). Or download ready GGUFs from HuggingFace (the Android app does this).
