# Book 8: Loaders, APIs & Runtime

This book documents `include/drex/loader/`, `include/drex/runtime/`, and `android/app/src/`.

---

## 1. Zero-Copy Loaders (`include/drex/loader/`)

- **`mmap_file.hpp` (`MmapFile`):** Maps `.gguf` and `.safetensors` files directly into virtual memory (`mmap` on POSIX, `CreateFileMapping` + `MapViewOfFile` on Windows) with optional `prefetch_mmap` (`madvise(MADV_WILLNEED)`).
- **`gguf.hpp` (`GgufArchive`):** Parses GGUF v2/v3 headers, metadata key-value pairs (tokenizer vocab, merges, model type, BOS/EOS, RoPE parameters), and tensor descriptors.
- **`safetensors.hpp` (`SafetensorsArchive`) & `json_lite.hpp`:** Parses HuggingFace `.safetensors` JSON headers and `config.json` (configs saved by transformers 4.x with `rope_scaling` and by 5.x with `rope_parameters` both load, and give identical RoPE tables).
- **`bpe_tokenizer.hpp` (`BpeTokenizer`):** Shared Byte-Level BPE (Qwen 2–3.8, Llama 3–4, DeepSeek, Phi-4) + SentencePiece (`▁` + `<0xXX>`) (Gemma 1–3, Mistral, Phi-3) tokenizer with multi-family stop tokens (`<|im_end|>`, `<|eot_id|>`, `<end_of_turn>`, `</s>`) and `StreamDecoder` UTF-8 buffering.

---

## 2. `DrexRuntime` (`include/drex/runtime/runtime.hpp` & `src/runtime.cpp`)

- `load_model(path)` / `load_draft_model(path)`
- `prefill(tokens, sampling)` / `prefill_batch(sequences, sampling)`
- `decode_next(token_id, sampling)` / `decode_batch(tokens, sampling)`
- `generate(...)` / `generate_batch(...)` / `generate_speculative(...)` (with `draft_ngram_lookup()` for zero-RAM n-gram prompt-lookup drafting).

---

## 3. C ABI (`include/drex/runtime/c_api.h`)

Exports `drex_create`, `drex_create_ex`, `drex_destroy`, `drex_load_model`, `drex_prefill`, `drex_decode_next`, `drex_prefill_batch`, `drex_decode_batch`, `drex_generate_batch`, `drex_reset`, `drex_is_eos`, `drex_get_stats`, `drex_get_compiled_config`, and `drex_last_error`, plus `drex_image_*` for `QwenImagePipeline`.

---

## 4. Android App & JNI (`android/app/src/main/`)

- `cpp/drex_jni.cpp`: Implements `nativeGetDeviceInfo`, `nativeReadProfile`, `nativeRunProfiler`, `nativeLoadModel`, `nativeUnloadModel`, `nativeStopGeneration`, `nativeGenerateChat`, and `nativeRunBenchmark`.
- `java/com/drex/ai/MainActivity.kt` & `ui/screens/ChatScreen.kt`: Edge-to-edge Jetpack Compose UI with `.consumeWindowInsets(padding)` and `.imePadding()` so the chat composer rises cleanly above the soft keyboard.
- `java/com/drex/ai/data/HuggingFaceClient.kt`: Streams GGUF downloads to `<filename>.part` in `modelsDir` via OkHttp.
