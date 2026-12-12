# Book 10: Setup, Installation, Build & Run Guide

This book provides step-by-step instructions for setting up, building, and running **dreX_AI** across **Windows**, **Linux (x86_64 & ARM64)**, and **Android**.

---

## 1. Requirements

### Desktop / Server (C++23 Core & Tools)
- **Compiler:** C++23-capable compiler (MSVC 2022+, Intel oneAPI `icx`/`dpcpp`, GCC 13+, or Clang 17+).
- **CMake:** `3.25` or newer (`CMakeLists.txt`).
- **Build tool:** Ninja or Make (Linux), or Visual Studio / Ninja (Windows).
- **Optional:** OpenMP (`-DDREX_ENABLE_OPENMP=ON`), `libnuma-dev` on multi-socket Linux servers.

### Android (APK + Native JNI)
- **Android SDK:** `compileSdk = 35`, `minSdk = 29`, `targetSdk = 35` (`android/app/build.gradle.kts`).
- **Android NDK:** `r27c` (`27.2.12479018`).
- **Gradle:** `8.10.2` (or Android Studio).
- **JDK:** Java 17.
- **Device:** ARM64 (`arm64-v8a`) Android 10+ device (e.g., Samsung Galaxy S25 Ultra).

---

## 2. Building & Running on Windows

Use the provided batch scripts in the repository root:
```bat
build.bat
```
- Configures CMake in `Release` mode (with `DREX_BUILD_SHARED=ON`, `DREX_BUILD_TESTS=ON`, `DREX_BUILD_TOOLS=ON`) and builds `drex_v3.dll`, `drex_probe.exe`, `drex_cli.exe`, and `test_drex_v3.exe`.
- Run hardware profiler & inference:
  ```bat
  run.bat
  bench.bat
  ```
- Override target ISA if needed:
  ```bat
  cmake -S . -B build -DDREX_ISA=avx512_bf16
  cmake --build build --config Release
  ```

---

## 3. Building & Running on Linux (x86_64 & ARM64)

```bash
chmod +x build.sh run.sh bench.sh
./build.sh
```
- **Target ISA overrides (`-DDREX_ISA=...`):**
  - Intel Server: `amx`, `avx512_bf16`, `avx512_vnni`, `avx512`
  - Mainstream x86: `avx2_vnni`, `avx2`
  - AMD Ryzen / EPYC: `amd`
  - ARM64: `sve2`, `sve`, `neon_i8mm`, `neon_dotprod`, `neon`
- **Autotune for your exact machine:**
  ```bash
  ./build/drex_probe --out drex_hw_profile.json
  ./build/drex_cli --model path/to/model.gguf --profile drex_hw_profile.json
  ```

---

## 4. Building & Running on Android

### Option A: Build the Full APK (`dreX_AI.apk`)
```powershell
cd android
C:\Gradle\gradle-8.10.2\bin\gradle.bat assembleRelease
```
- Output: `android/app/build/outputs/apk/release/app-release.apk` (signed with debug keys for direct installation).
- Install on your phone via USB:
  ```powershell
  adb install -r android\app\build\outputs\apk\release\app-release.apk
  ```
- Inside the app:
  1. Open **Models** tab → download a GGUF model (e.g., Qwen2.5-0.5B) and tap **Load**.
  2. Open **Peak Mode** tab → tap **Auto Tune** once to generate `drex_hw_profile.json` for your phone.
  3. Open **Chat** tab to run 100% offline inference.

### Option B: Build Standalone Android Native Library (`libdrex_v3.so`)
```bat
set ANDROID_NDK_HOME=C:\android-ndk-r27c
build-android.bat shared
```
(Or `./build-android.sh` on Linux/macOS.)


---

## 5. Complete Feature Reference & How to Enable Them

| Feature | What It Does | How to Enable |
|---|---|---|
| **Peak Performance Mode** | Applies `drex_hw_profile.json` (tuned `MR×NR`, `MC/NC/KC`, `gemv_nr`, `Pack-B`, `VNNI`, and optimal thread counts). | **Android:** Peak Mode tab → toggle **Peak Performance Mode** & tap **Auto Tune**. **C++:** Pass `opts.hw_profile_path` to `DrexRuntime`. |
| **Pack-B (`pack_b`)** | Reorders weight matrices into contiguous `NR`-wide panels at load time so the hardware prefetcher streams sequentially. | **Env:** `DREX_PACK_B=1` \| **C++:** `opts.pack_b = true` \| **Profile:** `"pack_b": true` |
| **VNNI-2 / VNNI-4 (`pack_vnni`)** | Interleaves `BF16` pairs (`BF16_VNNI2`) or `INT8` quads (`Q8_VNNI4`) for single-instruction dot-product / matrix-multiply (`vdpbf16ps`, `vpdpbusd`, `sdot`, `smmla`). | Enabled automatically when `drex_probe` / Auto Tune detects speedup (`pack_vnni = true`). |
| **Quantization (`Q8_0`, `Q4_0`, `BF16`)** | Shrinks weights from 4 bytes (`f32`) to ~1.06 B (`Q8_0`) or ~0.56 B (`Q4_0`), multiplying decode tok/s on memory-bound CPUs. | Load a `.gguf` quantized model, or set `DREX_DTYPE=q8_0` / `q4_0` / `bf16`. |
| **Compile-Time Profile (`drex_compiled_config.hpp`)** | Bakes `kMr`, `kNr`, `kGemvNr`, `kUnroll`, `kPackB`, `kThreads` as `constexpr` constants so `if constexpr` eliminates runtime branches. | Run `drex_probe` and place `drex_compiled_config.hpp` in `${CMAKE_BINARY_DIR}/generated`. |
| **Speculative Decoding + N-Gram Draft** | Predicts multiple draft tokens per step and verifies them in one batched pass (`draft_model_` or zero-RAM `draft_ngram_lookup`). | **C++:** Call `rt->load_draft_model(path)` then `rt->generate(...)` (n-gram lookup activates automatically in `generate_speculative`). |
| **Batched Inference (`B >= 1`)** | Processes multiple prompts/sequences simultaneously (`prefill_batch`, `decode_batch`, `generate_batch`) to turn memory-bound decode into compute-bound GEMM. | **C++:** `opts.max_batch_size = B` \| **C API:** `drex_prefill_batch` / `drex_decode_batch` / `drex_generate_batch`. |
| **NUMA-Aware Memory (`numa_aware`)** | Binds `aligned_vector` and `KVCache` pages (`commit_by_kv_head`) to local NUMA nodes on multi-socket servers. | Detected automatically on multi-node Linux (`numa_nodes > 1`) when `libnuma` is installed. |
| **Zero-Sleep / Spin-Then-Park (`no_sleep`)** | `no_sleep = true` keeps workers spinning on `generation_` for sub-microsecond wakeup on servers; `no_sleep = false` (forced on Android) spins `40000` iters during active tokens then parks at 0% CPU when idle. | **Env:** `DREX_NO_SLEEP=1` or `0` (desktop/server). |
| **Android Benchmark (TTFT & ITL)** | Measures Time-To-First-Token (`ttftMs`), average/p50/p95/min/max Inter-Token Latency (`itlMs`), `prefillTokSec`, and `decodeTokSec`. | **Android:** Benchmark tab → **Run Benchmark**. |
| **HuggingFace GGUF Browser** | Searches HuggingFace for GGUF models, lists quantizations, and downloads directly to on-device `modelsDir`. | **Android:** Models tab → Search or pick from curated catalog. |
