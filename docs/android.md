# Android app (dreX_AI)

Package `com.drex.ai`, `minSdk 29`, `targetSdk/compileSdk 35`, ABI `arm64-v8a`. Kotlin + Jetpack Compose (Material 3) UI, native C++ engine via JNI. **No model is bundled**; the user downloads GGUF files from HuggingFace inside the app.

## Layout

```
android/
├── settings.gradle.kts, build.gradle.kts, gradle.properties, gradlew(.bat)   (local.properties is generated, not committed)
└── app/
    ├── build.gradle.kts          AGP 8.7.2, Kotlin 2.0.21, ndkVersion 27.2.12479018 (ndkPath from ANDROID_NDK_HOME or -PndkPath), CMake 3.22.1
    └── src/main/
        ├── AndroidManifest.xml   INTERNET permission, largeHeap
        ├── res/                  theme, adaptive icon
        ├── cpp/                  Native side
        │   ├── CMakeLists.txt    builds libdrex_jni.so from drex_jni.cpp + the engine sources (cmake/DrexSources.cmake)
        │   ├── drex_jni.cpp      JNI functions + engine singleton
        │   └── hw_profiler_bridge.hpp  In-app autotuner ("Auto Tune")
        └── java/com/drex/ai/
            ├── MainActivity.kt   Scaffold + bottom nav (Chat/Models/Benchmark/Peak Mode)
            ├── engine/DrexNativeEngine.kt  external funs + callback interfaces
            ├── data/             Models.kt, ChatRepository.kt, HuggingFaceClient.kt
            └── ui/               DrexViewModel.kt, theme/Theme.kt, screens/{Chat,Models,Benchmark,PeakMode}Screen.kt
```

## Native build (CMake)
`cpp/CMakeLists.txt`: C++23, include root `<repo>`, compiles `drex_jni.cpp` plus the engine sources from
[`cmake/DrexSources.cmake`](../cmake/DrexSources.cmake), the same list as the desktop build (on Android it
selects the OpenCL, Vulkan and QNN HTP backends). Flags `-O3 -ffast-math ... -march=<DREX_ANDROID_ISA>`
(`armv8.6-a+dotprod+i8mm+bf16` for the app); links `log`, `android`, `Threads`. Gradle passes
`-DANDROID_STL=c++_shared` (so `libc++_shared.so` is packaged).

Because the NDK path is explicit, `ndkVersion` must match the folder's `source.properties` (`27.2.12479018` for r27c) or AGP raises `[CXX1100]`.

## JNI API (`DrexNativeEngine.kt` <-> `drex_jni.cpp`)

| Kotlin `external fun` | Purpose | Returns (JSON string) |
|---|---|---|
| `nativeGetDeviceInfo()` | Live probe of CPU/ISA/cores/caches + GPU (`OpenCL`/`Vulkan`) + NPU (`QnnHtp`) | `{cpuModel,bestIsa,physicalCores,pCores,eCores,ramMb,hasI8mm,gpuName,gpuBackend,gpuAvailable,npuName,npuStatus,npuAvailable,npuVtcmKb,...}` |
| `nativeRunProfiler(path, ProfilerCallback)` | Run in-app autotuner (CPU + GPU + NPU + contention + dtype/subset rooflines), save `drex_hw_profile.json` | profile JSON; callback `(percent, stage)` |
| `nativeReadProfile(path)` | Read saved profile | JSON or `""` |
| `nativeLoadModel(path, profilePath, peakMode, maxSeq)` | Load GGUF + tokenizer with `enable_hetero = true, hw_mask = kMaskAll` | `{ok, modelName, arch, vocabSize, isa, threads, gemvThreads, packB, peakMode, placement}` |
| `nativeUnloadModel()` | Free runtime | — |
| `nativeGenerateChat(prompt, maxNew, temp, TokenCallback)` | Stream a reply | `{ok, ttftMs, itlMs, prefillTokSec, decodeTokSec, promptTokens, generatedTokens}` |
| `nativeStopGeneration()` | Set atomic stop flag | — |
| `nativeRunBenchmark(in, out, BenchmarkCallback)` | Fixed-length TTFT/ITL benchmark | `{ttftMs, avg/p50/p95/min/maxItlMs, prefill/decodeTokSec, totalMs, isa, threads, peakMode}` |

### Native engine state (`EngineState`)
One global struct guarded by a `std::mutex`: `unique_ptr<DrexRuntime>`, `BpeTokenizer`, `stop_requested` atomic, `peak_mode`, `max_seq_len`. All generation/benchmark calls lock the mutex, so only one at a time.

### UTF-8 vs JNI
JNI "modified UTF-8" cannot encode 4-byte characters (emoji) and would abort. The code converts UTF-8 -> UTF-16 manually (`to_jstring`) and uses `NewString`. Never use `NewStringUTF` for model output.

### Load flow (`nativeLoadModel`)
1. Open the GGUF with `GgufArchive`, build the tokenizer from `tokenizer.ggml.tokens` / `merges` (support added in `drex/loader/gguf.hpp`: `has_str_array/get_str_array`, stored in `kv_str_arr_`).
2. `RuntimeOptions{max_seq_len, prefetch_mmap=true, max_batch_size=1, enable_hetero=true, hw_mask=kMaskAll, pack_b = peakMode}`; if peak mode and a profile exists, `hw_profile_path` is set so the runtime uses the full tuned profile (`accelerators`, `contention_matrix`, `dtype_rooflines`, `subset_rooflines`) to pick CPU-only, Full GPU, Full NPU, Tiered, or Combined.
3. `DrexRuntime::load_model(path)`, return summary JSON including `"placement"`.

### Generate flow (`nativeGenerateChat`)
1. `tokenizer.encode(prompt)`; trim oldest tokens if `tokens+8 >= max_seq`.
2. `rt->reset()`; time `rt->prefill(tokens)` -> **TTFT**; first token returned.
3. Loop `rt->decode_next(tok)` timing each step -> accumulates **ITL**; stop on EOS (`<|im_end|>` / `<|endoftext|>` / model EOS), `max_new`, or `stop_requested`.
4. Each token goes through `StreamDecoder`, which buffers incomplete UTF-8 byte sequences across tokens, then calls Kotlin `onToken(String)`.

### Benchmark flow (`nativeRunBenchmark`)
Builds a prompt of **exactly `inputTokens`** by cycling a base ChatML prompt, runs greedy prefill (TTFT), then `outputTokens-1` decode steps timing each (ITL list). EOS during the benchmark is replaced with a filler token so the requested output length is honoured. Percentiles from the sorted ITL list.

## Tokenizer (`drex/loader/tokenizer/bpe_tokenizer.hpp`)

* Shared single canonical header across Desktop, CLI, HTTP Server, and Android JNI. Loads from GGUF arrays (`tokenizer.ggml.tokens` / `merges` / `model`) or HF `tokenizer.json` (`model.vocab`, `model.merges`, `added_tokens`).
* Supports both **Byte-Level BPE** (Qwen 2–3.8, Llama 3–4, DeepSeek, Phi-4 — GPT-2 byte tables + Qwen2 regex `encode_plain_chunk`) and **SentencePiece (`▁` + `<0xXX>`)** (Gemma 1–3, Mistral, Phi-3 — auto-detected from vocab or `tokenizer.ggml.model == "llama"`, supporting both merged BPE and greedy longest-prefix matching with `<0xXX>` byte fallback).
* `decode_token_raw` reverses GPT-2 symbols or SentencePiece `▁`/`<0xXX>` back to raw UTF-8 bytes; `StreamDecoder` buffers incomplete multi-byte UTF-8 sequences before emitting complete characters.
* Stop tokens: matches `eos_id_`, `im_end_id_` (`<|im_end|>`, `<|endoftext|>`), and `eot_id_` (`<|eot_id|>`, `<end_of_turn>`, `<|end|>`), alongside `</s>` / `<eos>`.

* Chat templates: the app formats every conversation with the loaded model's own template through `nativeFormatChat` → `BpeTokenizer::format_messages` (ChatML for Qwen, Llama 3, Phi-3/4, Gemma, Mistral, DeepSeek-R1/V3 with its full-width `<｜User｜>` tokens). These are the same templates the server uses and `drex_test_loader` checks. Earlier assistant turns are sent back **without** their `<think>…</think>` reasoning, as in the official Qwen3 / DeepSeek-R1 templates. The Kotlin templates in `ChatRepository.kt` are only a fallback.
* Reasoning output: `<think>` / `</think>` are control tokens; the JNI emits them as text so the chat screen can show the reasoning muted above the answer.

Known limitation: on Byte-Level BPE, letters are approximated as ASCII letters or any byte ≥0x80 (fine for English and major UTF-8 scripts).

## In-app profiler (`hw_profiler_bridge.hpp` -> `drex/tuner/autotuner.hpp`)
`run_device_profiler(out_json, on_progress)` mirrors `tools/drex_probe.cpp` for mobile:
- **CPU Sweep (5%–84%):** GEMM tiles, K-unroll, cache blocks (`MC x KC`), P/E speed ratio, cold-DRAM GEMV (`threads`/`NR`/`prefetch`), Pack-B, and VNNI-2/4 microkernels.
- **Schema v6 CPU stages (85–86%):** thread-pool barrier latency and steal sub-chunks, a kernel policy per weight format (GEMV rows/unroll/prefetch on aliased and unaliased strides, GEMM tiles, VNNI crossover), and the attention profile (Flash-GQA `B_c`, Split-KV thresholds, prefill chunk).
- **Accelerator Discovery & Empirical Quant Benchmarks (87%):** Profiles `OpenCL`, `Vulkan`, and Qualcomm `QnnHtp` (`QnnGraph` live latency, compute `GF/s`, and decode `GB/s`), plus empirical GPU `Q8_0`/`Q4_0` compute, locking in the fastest GPU & NPU via `BackendRegistry::set_preferred_backend()`.
- **4-Way Concurrent UMA Contention (90–91%):** Measures simultaneous `CPU+GPU`, `CPU+NPU`, `GPU+NPU`, and `CPU+GPU+NPU` compute & bandwidth, for dense and for quantized (DP4A + int8 dot) workloads.
- **Per-Dtype & HW-Subset Rooflines (93%):** Sweeps `f32`, `f16`, `bf16`, `bf16_vnni2`, `q8_0`, `q8_vnni4`, `q5_0`, `q4_0`, `q4_vnni4`, `q4_k`, `q5_k`, `q6_k` into `dtype_rooflines` and populates `subset_rooflines` across all available hardware masks (`1..7`), saving `drex_hw_profile.json` in `filesDir`.

## Kotlin app architecture (MVVM)

* **`DrexViewModel`** (`AndroidViewModel`): a single `StateFlow<DrexUiState>` holding sessions, current chat, streaming text, model catalog/downloads, active model, peak-mode/profile state, benchmark state/history. All native calls run on `Dispatchers.IO`; UI updates via `_ui.update { ... }`.
* **Screens** are stateless composables taking `state` + callbacks.
* **`MainActivity`**: `Scaffold` + `NavigationBar`, `AnimatedContent` tab transitions, snackbar host.

### Chat & context
`ChatRepository` persists each `ChatSession` as `filesDir/chats/<id>.json` and builds the prompt (`buildChatPrompt`, using the model's template as above): system block + all turns, trimmed from the **oldest** side to a character budget (≈5500 chars ≈ 1.4–2k tokens), skipping empty replies and `[Engine error:` messages. Metrics (TTFT/ITL/tok/s) are stored per assistant message.

### Sampling (from the model, then the publisher)
On load the engine returns the checkpoint's own recommended sampling (`generation` in the `nativeLoadModel` JSON): HF `generation_config.json`, or the `general.sampling.*` keys llama.cpp's converter copies from it into GGUF. Anything the file doesn't state comes from the family's published values (`SamplingSettings.forModel` in `Models.kt`), then llama.cpp's defaults. All values are sent with every reply (`nativeGenerateChat`):

| Family (when the file has no values) | temp | top_k | top_p | repeat penalty | presence penalty | Source |
|---|---|---|---|---|---|---|
| Qwen3 / Qwen3.5 | 0.6 | 20 | 0.95 | 1.0 | 1.0 | generation_config + model card (presence 0–2 against endless repetition) |
| Qwen2.5 | 0.7 | 20 | 0.8 | 1.05 (last 256) | 0 | generation_config |
| DeepSeek-R1 distills | 0.6 | off | 0.95 | 1.0 | 0 | generation_config |
| Gemma 3 | 1.0 | 64 | 0.95 | 1.0 | 0 | generation_config |
| Llama 3.x | 0.6 | off | 0.9 | 1.0 | 0 | generation_config |
| Phi-3 / Phi-4-mini, Mistral, other | 0.8 | 40 | 0.95, min_p 0.05 | 1.0 | 0 | none published: llama.cpp defaults |

The repeat penalty is multiplicative over recent prompt + reply tokens (HF / llama.cpp); it is off by default because it hurts code (indentation, brackets). Presence and frequency penalties (OpenAI / vLLM style) count only the reply. Each reply uses a fresh seed.

### Reply length and context
There is no fixed reply cap: a reply runs until the model ends its turn, the user taps stop, or the context window is full (the app then says so). The context is sized per model at load (`maxSeqLen = 0` → auto): the model's trained context length, limited to a BF16 KV-cache budget of ~12% of RAM (max 1.5 GiB), between 2048 and 16384 tokens. Chat history is trimmed to about half of it.

### Chat scrolling
`ChatScreen` keeps `autoScrollEnabled`. While the list is being dragged (`isScrollInProgress && canScrollForward`) auto-scroll turns off; when `!canScrollForward` (bottom reached) or the user sends a message it turns on. A floating "scroll to bottom" button appears while off. During streaming, `scrollToItem(last, 100_000)` keeps the newest token in view.

### Models screen & HuggingFace
`HuggingFaceClient`:
* `curatedCatalog` — 8 pre-configured public GGUF models across supported families (`Qwen 2.5 0.5B`, `Qwen 3 1.7B`, `Llama 3.2 1B & 3B`, `Gemma 3 1B`, `Phi-4 Mini`, `DeepSeek-R1 Distill 1.5B`, `Mistral 7B v0.3`), plus open HuggingFace search (`searchGgufModels`) and full quant badge support (`Q2_K`–`Q8_0`, `IQ2_XXS`/`IQ3_XXS`/`IQ4_NL`/`IQ4_XS`, `BF16`, `F16`, `F32`). **Add more by appending entries.**
* `fetchRepoFiles(repoId)` -> `GET https://huggingface.co/api/models/{repo}?blobs=true`, parse `siblings[]`, keep `.gguf`, extract quant tag by regex, flag `supportedByEngine`, build `.../resolve/main/<file>` URLs.
* `searchGgufModels(q)` -> `GET /api/models?search=q&filter=gguf&sort=downloads&direction=-1&limit=15`.
* `downloadFile` streams with OkHttp to `<name>.part`, emits progress/speed every 120 ms, renames on success, writes `<name>.meta.json`, supports coroutine cancellation.
* Files are stored in `filesDir/models/`.

Pick **Q8_0** for best quality on 0.5B, **Q4_K_M/Q4_0** for smallest/fastest.

### Benchmark screen
Pure numbers: 2×2 grid (TTFT, ITL, Prefill tok/s, Decode tok/s), parameter card (input size + presets 32/128/256/512/1024, output tokens), latest-run table (p50, p95, min/max ITL, total, engine), history.

### Peak Mode / Auto Tune
`Auto Tune` runs the profiler and enables Peak Mode; the toggle reloads the active model with `peakMode` (`Pack-B` + full `drex_hw_profile.json` rooflines). Telemetry shows detected silicon (CPU cores/ISA, dynamic OpenCL/Vulkan GPU badge, and `Active` vs `Detected` Hexagon HTP NPU status with VTCM) alongside cleanly spaced hardware profile key/value rows.

## Build & install

```bash
scripts/build/build_android.sh apk     # Linux/macOS; scripts\build\build_android.bat apk on Windows -> dreX_AI.apk
adb install -r dreX_AI.apk
adb logcat -s dreX_AI          # native logs (LOGI/LOGE)
```
When `QNN_SDK_ROOT` (or the default local QAIRT SDK path) is present, `build.gradle.kts` + `CMakeLists.txt` automatically compile with `-DDREX_HAS_QNN_SDK=1` alongside `com.qualcomm.qti:qnn-runtime:2.53.0` (`useLegacyPackaging = true`, APK ≈ 121 MB). It installs as a normal sandboxed app; uninstalling removes all data.

## QNN HTP, APK contents and first run

### Release APK contents
- Output APK: `android\app\build\outputs\apk\release\app-release.apk` (also copied to `dreX_AI.apk` in the repository root).
- **What is bundled automatically:**
  - `libdrex_jni.so` compiled with `-O3 -ffast-math -DNDEBUG -march=armv8.6-a+dotprod+i8mm+bf16`.
  - Official `com.qualcomm.qti:qnn-runtime:2.53.0` (`libQnnHtp.so`, `libQnnHtpPrepare.so`, `libQnnHtpV73Skel.so`/`Stub.so` for 8s Gen 4 / 8 Gen 2 / 8s Gen 3, `libQnnHtpV75Skel.so`/`Stub.so` for 8 Gen 3, `libQnnHtpV79Skel.so`/`Stub.so` for 8 Elite, plus V68/V69/V81/V85 and `libQnnGpu.so`), packaged uncompressed via `useLegacyPackaging = true`.
  - All 9 precompiled Vulkan SPIR-V shaders (16×16 tiled GEMM, 64-thread Decode GEMV, `Q4_K`/`Q5_K`/`Q6_K`) + OpenCL `image2d_t` / tiled / GEMV / K-quant kernels.

### Compiled Qualcomm QNN Graph HTP NPU Execution (`DREX_HAS_QNN_SDK=1`)
`android/app/build.gradle.kts` and `android/app/src/main/cpp/CMakeLists.txt` automatically wire the Qualcomm QAIRT SDK when present:
1. Checks `QNN_SDK_ROOT` environment variable or `-PqnnSdkRoot` Gradle property (e.g., `<path-to-qairt-sdk>`).
2. `CMakeLists.txt` resolves both `${DREX_QNN_SDK_ROOT}/include/QNN/QnnInterface.h` and nested version directories (`*/include/QNN/QnnInterface.h`), defining `DREX_HAS_QNN_SDK=1`.
3. To override explicitly:
```powershell
$env:QNN_SDK_ROOT = "C:/path/to/qairt/2.44.0.260225"
scripts\build\build_android.bat apk
```

### Install & First-Run Workflow on Phone
```powershell
adb install -r dreX_AI.apk
```
1. **Models Tab:** Download any GGUF model (e.g., Qwen2.5-0.5B `Q4_K_M` or `Q8_0`) and tap **Load**.
2. **Peak Mode Tab:** Toggle **Peak Performance Mode** ON and tap **Auto Tune** once. This runs the on-device profiler across CPU Prime/Perf/Eff cores + Adreno GPU (OpenCL vs Vulkan) + Hexagon HTP NPU (live `QnnGraph` compute/BW benchmarks), builds the 4-way UMA contention matrix + per-dtype rooflines + subset rooflines, and saves `drex_hw_profile.json`.
3. **Benchmark Tab:** Tap **Run Benchmark**. DREX automatically pre-warms GPU/NPU/CPU weight shards *before* starting the timer so TTFT and ITL measure pure inference speed using the optimal placement path (`CpuOnly`, Full GPU, Full NPU, Tiered GPU/NPU/CPU, or Combined).
4. **Chat Tab:** Offline streaming chat with full IME keyboard-aware input bar and auto-scroll.

## Release hardening (not yet done)
* Build `assembleRelease` with a signing key; enable R8 (`isMinifyEnabled`) once ProGuard keep rules for JNI classes (`DrexNativeEngine`, callbacks) are added.
* Run generation in a foreground service if you need background inference.
* Add thermal monitoring (`PowerManager.getCurrentThermalStatus`) and back off Peak Mode when hot.
* Resume downloads using HTTP `Range` (currently restarts).
