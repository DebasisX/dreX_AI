# 6. The dreX_AI Android app

Package `com.drex.ai`, `minSdk 29`, `targetSdk/compileSdk 35`, ABI `arm64-v8a`. Kotlin + Jetpack Compose (Material 3) UI, native C++ engine via JNI. **No model is bundled**; the user downloads GGUF files from HuggingFace inside the app.

## 6.1 Layout

```
android/
├── settings.gradle.kts, build.gradle.kts, gradle.properties, local.properties (sdk.dir)
└── app/
    ├── build.gradle.kts          AGP 8.7.2, Kotlin 2.0.21, ndkVersion 27.2.12479018, ndkPath C:/android-ndk-r27c, CMake 3.22.1
    └── src/main/
        ├── AndroidManifest.xml   INTERNET permission, largeHeap
        ├── res/                  theme, adaptive icon
        ├── cpp/                  Native side
        │   ├── CMakeLists.txt    builds libdrex_jni.so from drex_jni.cpp + core engine sources
        │   ├── drex_jni.cpp      JNI functions + engine singleton
        │   ├── bpe_tokenizer.hpp On-device Qwen BPE tokenizer
        │   └── hw_profiler_bridge.hpp  In-app autotuner ("Auto Tune")
        └── java/com/drex/ai/
            ├── MainActivity.kt   Scaffold + bottom nav (Chat/Models/Benchmark/Peak Mode)
            ├── engine/DrexNativeEngine.kt  external funs + callback interfaces
            ├── data/             Models.kt, ChatRepository.kt, HuggingFaceClient.kt
            └── ui/               DrexViewModel.kt, theme/Theme.kt, screens/{Chat,Models,Benchmark,PeakMode}Screen.kt
```

## 6.2 Native build (CMake)
`cpp/CMakeLists.txt`: C++23, includes `<repo>/include`, compiles `drex_jni.cpp` + `src/hw_profile.cpp, parallel.cpp, models/qwen2.cpp, models/qwen_image.cpp, runtime.cpp`, flags `-O3 -ffast-math -fno-math-errno -funroll-loops -march=armv8.6-a+dotprod+i8mm+bf16`, links `log, android, m, Threads`. Gradle passes `-DANDROID_STL=c++_shared` (so `libc++_shared.so` is packaged).

Because the NDK path is explicit, `ndkVersion` must match the folder's `source.properties` (`27.2.12479018` for r27c) or AGP raises `[CXX1100]`.

## 6.3 JNI API (`DrexNativeEngine.kt` <-> `drex_jni.cpp`)

| Kotlin `external fun` | Purpose | Returns (JSON string) |
|---|---|---|
| `nativeGetDeviceInfo()` | Live probe of CPU/ISA/cores/caches | `{cpuModel,bestIsa,physicalCores,pCores,eCores,ramMb,hasI8mm,...}` |
| `nativeRunProfiler(path, ProfilerCallback)` | Run in-app autotuner, save `kai/drex_hw_profile.json` | profile JSON; callback `(percent, stage)` |
| `nativeReadProfile(path)` | Read saved profile | JSON or `""` |
| `nativeLoadModel(path, profilePath, peakMode, maxSeq)` | Load GGUF + tokenizer | `{ok, modelName, arch, vocabSize, isa, threads, packB, peakMode}` |
| `nativeUnloadModel()` | Free runtime | — |
| `nativeGenerateChat(prompt, maxNew, temp, TokenCallback)` | Stream a reply | `{ok, ttftMs, itlMs, prefillTokSec, decodeTokSec, promptTokens, generatedTokens}` |
| `nativeStopGeneration()` | Set atomic stop flag | — |
| `nativeRunBenchmark(in, out, BenchmarkCallback)` | Fixed-length TTFT/ITL benchmark | `{ttftMs, avg/p50/p95/min/maxItlMs, prefill/decodeTokSec, totalMs, isa, threads, peakMode}` |

### Native engine state (`EngineState`)
One global struct guarded by a `std::mutex`: `unique_ptr<DrexRuntime>`, `BpeTokenizer`, `stop_requested` atomic, `peak_mode`, `max_seq_len`. All generation/benchmark calls lock the mutex, so only one at a time.

### UTF-8 vs JNI
JNI "modified UTF-8" cannot encode 4-byte characters (emoji) and would abort. The code converts UTF-8 -> UTF-16 manually (`to_jstring`) and uses `NewString`. Never use `NewStringUTF` for model output.

### Load flow (`nativeLoadModel`)
1. Open the GGUF with `GgufArchive`, build the tokenizer from `tokenizer.ggml.tokens` / `merges` (support added in `loader/gguf.hpp`: `has_str_array/get_str_array`, stored in `kv_str_arr_`).
2. `RuntimeOptions{max_seq_len, prefetch_mmap=true, pack_b = peakMode}`; if peak mode and a profile exists, `hw_profile_path` is set so the runtime uses the tuned profile.
3. `DrexRuntime::load_model(path)`, return summary JSON.

### Generate flow (`nativeGenerateChat`)
1. `tokenizer.encode(prompt)`; trim oldest tokens if `tokens+8 >= max_seq`.
2. `rt->reset()`; time `rt->prefill(tokens)` -> **TTFT**; first token returned.
3. Loop `rt->decode_next(tok)` timing each step -> accumulates **ITL**; stop on EOS (`<|im_end|>` / `<|endoftext|>` / model EOS), `max_new`, or `stop_requested`.
4. Each token goes through `StreamDecoder`, which buffers incomplete UTF-8 byte sequences across tokens, then calls Kotlin `onToken(String)`.

### Benchmark flow (`nativeRunBenchmark`)
Builds a prompt of **exactly `inputTokens`** by cycling a base ChatML prompt, runs greedy prefill (TTFT), then `outputTokens-1` decode steps timing each (ITL list). EOS during the benchmark is replaced with a filler token so the requested output length is honoured. Percentiles from the sorted ITL list.

## 6.4 Tokenizer (`bpe_tokenizer.hpp`)

* Loads from GGUF arrays or HF `tokenizer.json` (`model.vocab`, `model.merges`, `added_tokens`).
* Builds GPT-2 byte<->unicode tables (`init_byte_tables`).
* `encode`: scan for special tokens (`<|...|>`, `<think>`, `<tool_call>`...), pre-tokenize plain text with `encode_plain_chunk` (implements Qwen2's regex: contractions; optional-prefix + letters; single digits; optional space + punctuation + trailing newlines; whitespace/newline runs), then `bpe_encode_piece` (greedy lowest-rank merge using a `"a b" -> rank` hash map).
* `decode_token_raw` maps vocab symbols back to bytes; `StreamDecoder` emits only complete UTF-8.
* Stop tokens: `im_end_id_` / `eos_id_` found by name.

Known limitation: letters are approximated as ASCII letters or any byte ≥0x80 (Unicode `\p{L}` approximation). Fine for English/most scripts; exotic Unicode categories (e.g. non-letter symbols ≥ U+0080) may split differently from the reference.

## 6.5 In-app profiler (`hw_profiler_bridge.hpp`)
`run_device_profiler(out_json, on_progress)` mirrors `drex_probe` but smaller: stages at 5/18/32/46/58/72/84/95/100 %. It benchmarks GEMM tiles, K-unroll, cache blocks, P/E ratio, DRAM GEMV (threads/NR/prefetch), Pack-B, VNNI, then `compute_roofline_metrics()` and `save_json`. The result file lives in the app's private `filesDir`.

## 6.6 Kotlin app architecture (MVVM)

* **`DrexViewModel`** (`AndroidViewModel`): a single `StateFlow<DrexUiState>` holding sessions, current chat, streaming text, model catalog/downloads, active model, peak-mode/profile state, benchmark state/history. All native calls run on `Dispatchers.IO`; UI updates via `_ui.update { ... }`.
* **Screens** are stateless composables taking `state` + callbacks.
* **`MainActivity`**: `Scaffold` + `NavigationBar`, `AnimatedContent` tab transitions, snackbar host.

### Chat & context
`ChatRepository` persists each `ChatSession` as `filesDir/chats/<id>.json` and builds the ChatML prompt (`buildChatMlPrompt`): system block + all turns, trimmed from the **oldest** side to a character budget (≈5500 chars ≈ 1.4–2k tokens), skipping empty replies and `[Engine error:` messages. Metrics (TTFT/ITL/tok/s) are stored per assistant message.

### Chat scrolling
`ChatScreen` keeps `autoScrollEnabled`. While the list is being dragged (`isScrollInProgress && canScrollForward`) auto-scroll turns off; when `!canScrollForward` (bottom reached) or the user sends a message it turns on. A floating "scroll to bottom" button appears while off. During streaming, `scrollToItem(last, 100_000)` keeps the newest token in view.

### Models screen & HuggingFace
`HuggingFaceClient`:
* `curatedCatalog` — list of `CatalogModel` (currently `Qwen/Qwen2.5-0.5B-Instruct-GGUF`). **Add models by appending entries.**
* `fetchRepoFiles(repoId)` -> `GET https://huggingface.co/api/models/{repo}?blobs=true`, parse `siblings[]`, keep `.gguf`, extract quant tag by regex, flag `supportedByEngine`, build `.../resolve/main/<file>` URLs.
* `searchGgufModels(q)` -> `GET /api/models?search=q&filter=gguf&sort=downloads&direction=-1&limit=15`.
* `downloadFile` streams with OkHttp to `<name>.part`, emits progress/speed every 120 ms, renames on success, writes `<name>.meta.json`, supports coroutine cancellation.
* Files are stored in `filesDir/models/`.

Pick **Q8_0** for best quality on 0.5B, **Q4_K_M/Q4_0** for smallest/fastest.

### Benchmark screen
Pure numbers: 2×2 grid (TTFT, ITL, Prefill tok/s, Decode tok/s), parameter card (input size + presets 32/128/256/512/1024, output tokens), latest-run table (p50, p95, min/max ITL, total, engine), history.

### Peak Mode / Auto Tune
`Auto Tune` runs the profiler and enables Peak Mode; the toggle reloads the active model with `peakMode` (Pack-B + tuned profile). Telemetry shows detected silicon and the tuned parameters.

## 6.7 Build & install

```powershell
$env:JAVA_HOME="C:\jdk-17"; $env:ANDROID_HOME="C:\Android\Sdk"; $env:ANDROID_NDK_HOME="C:\android-ndk-r27c"
cd android
C:\gradle\gradle-8.10.2\bin\gradle.bat assembleDebug --no-daemon
adb install -r app\build\outputs\apk\debug\app-debug.apk
adb logcat -s dreX_AI          # native logs (LOGI/LOGE)
```
APK ≈ 59 MB (native libs + Compose). It installs as a normal sandboxed app; uninstalling removes all data.

## 6.8 Release hardening (not yet done)
* Build `assembleRelease` with a signing key; enable R8 (`isMinifyEnabled`) once ProGuard keep rules for JNI classes (`DrexNativeEngine`, callbacks) are added.
* Run generation in a foreground service if you need background inference.
* Add thermal monitoring (`PowerManager.getCurrentThermalStatus`) and back off Peak Mode when hot.
* Resume downloads using HTTP `Range` (currently restarts).
