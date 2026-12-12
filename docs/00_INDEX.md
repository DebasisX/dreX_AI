# DREX v3 / dreX_AI — The Complete Developer Manual

> Audience: a developer who knows **nothing** about AI, C++, or kernel-level inference.
> Goal: after reading this manual you can build, run, debug, benchmark and **extend** the library.

## How to read this manual

| # | File | What you learn | Read it if... |
|---|------|----------------|---------------|
| 1 | [01_PRIMER_AI_AND_CPP.md](01_PRIMER_AI_AND_CPP.md) | What an LLM is, tokens, attention, KV cache, quantization, why inference is "memory bound", C++ basics used here | You are new to AI or C++ (start here) |
| 2 | [02_ARCHITECTURE.md](02_ARCHITECTURE.md) | Folder map, layers of the system, life of one token end-to-end, every major class | You want the big picture |
| 3 | [03_KERNELS_AND_QUANTIZATION.md](03_KERNELS_AND_QUANTIZATION.md) | GEMM/GEMV, microkernels, SIMD, Pack-B, VNNI, GGUF formats, conversion engine | You will touch performance code |
| 4 | [04_RUNTIME_THREADING_PROFILING.md](04_RUNTIME_THREADING_PROFILING.md) | Hardware profile, probe/autotuner, planner, thread pool, NUMA, roofline | You want to understand "why is it fast" |
| 5 | [05_BUILD_RUN_TEST.md](05_BUILD_RUN_TEST.md) | Build on Windows/Linux/Android, env vars, CLI, tests, benchmarks, C ABI & Python | You want to run things |
| 6 | [06_ANDROID_APP.md](06_ANDROID_APP.md) | The dreX_AI Android app: JNI, tokenizer, UI, HuggingFace download, benchmark, Peak Mode | You maintain the phone app |
| 7 | [07_EXTENDING.md](07_EXTENDING.md) | Step-by-step recipes: new model, quant format, ISA kernel, component, app screen | You want to add features |
| 8 | [08_GLOSSARY_TROUBLESHOOTING.md](08_GLOSSARY_TROUBLESHOOTING.md) | Glossary, FAQ, debugging playbook, past bugs and lessons | You are stuck |

## One-paragraph summary of the project

DREX v3 is a **CPU-only AI inference engine** written in modern C++ (C++23). It loads a trained language model (e.g. Qwen2.5-0.5B) from a file, and generates text one token at a time, as fast as the CPU allows. It does this by (1) memory-mapping the weight files so nothing is copied, (2) using hand-written SIMD "microkernels" tuned per CPU family (Intel AVX-512/AMX, AMD, ARM NEON/SVE), (3) optionally re-packing/quantizing weights on load, (4) using a custom always-spinning thread pool, and (5) running a **hardware profiler** ("probe") that measures the machine and bakes the best settings into the binary. On top of the engine there is a flat **C API**, **Python bindings**, a **CLI**, and an **Android app (`dreX_AI`)** that runs the engine on a phone.

## Naming note (important)

The repository was originally called `kai_v3` (namespace `kai`, tools `kai_probe`, `kai_cli`, env vars `KAI_*`). It has been renamed to **DREX** (`namespace drex`, `drex_probe`, `drex_cli`, `DREX_*`, folder `drex_AI`). If you see old logs or chat history mentioning `kai_*`, they mean the same thing.

## Quick start (5 minutes)

```powershell
# Windows (Intel oneAPI) — build everything and run the tests
.\build.bat all
.\build-intel\test_drex_v3.exe

# Run a model
.\run.bat qwen2.5-0.5b --python .\env\Scripts\python.exe --prompt "Hello" --max-tokens 32 --temp 0.0

# Android: cross-compile native tools for a phone
set ANDROID_NDK_HOME=C:\android-ndk-r27c
set DREX_ISA=neon_i8mm
.\build-android.bat all

# Android: build the app APK
cd android
C:\gradle\gradle-8.10.2\bin\gradle.bat assembleDebug --no-daemon
```

## The mental model in 6 lines

```
 file on disk (weights)  --mmap-->  QuantLinearWeight views (no copy)
 text  --tokenizer-->  token ids  --embedding-->  vectors
 vectors --[ N x transformer layer: norm -> attention(+KV cache) -> norm -> MLP ]--> final vector
 final vector --LM head--> score for every vocabulary word --pick one--> next token id
 next token id --tokenizer.decode--> text   (then repeat, feeding the new token back in)
 everything heavy is a matrix multiply; making matrix multiplies fast IS this project.
```
