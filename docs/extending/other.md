# Other extensions

## A sampling rule (grammar, JSON schema, ...)

`LmHead::sample_from_logits` (`drex/models/layers/lm_head.hpp`) implements temperature, top-k, top-p,
min-p, repeat/presence/frequency penalties and the seed. Add constraints or masks there, before softmax and
selection. The greedy fast path (`linear_argmax_*` and the screened LM head) never materialises the full
logits, so a stateful rule must use the logits path. `drex_sampling_params_t` has no size field, so
new parameters reach the C ABI through a new struct and entry point, not new fields in the old one.

## Tokenization and chat templates

* Byte-level BPE and SentencePiece rules: `drex/loader/tokenizer/bpe_tokenizer.hpp`; pre-tokenizer patterns:
  `pretokenizer.hpp`. Validate against the llama.cpp reference vocabularies and Python `regex` in
  `tests/loader/test_tokenizer.cpp` (fixtures from `python/tests/fixtures/`).
* Chat templates: `BpeTokenizer::detect_chat_template()` picks the family template that `drex_cli` and
  `drex_serve` (`build_chat_from_messages`) use; the Android app formats prompts in
  `ChatRepository.buildChatMlPrompt`. Per-architecture templates keyed by the `arch` that `nativeLoadModel`
  returns are an open improvement.

## Android: a catalog model

Append to `curatedCatalog` in `HuggingFaceClient.kt`:

```kotlin
CatalogModel(id = "qwen3-1.7b", name = "Qwen 3 1.7B", repoId = "unsloth/Qwen3-1.7B-GGUF",
             paramsLabel = "1.7B • Qwen3", description = "...", recommendedQuant = "Q4_K_M", badge = "Reasoning")
```

The engine must support the architecture ([add-model.md](add-model.md)).

## Android: a screen

1. A `ui/screens/FooScreen.kt` composable taking `DrexUiState` and callbacks.
2. State in `DrexUiState`, logic in `DrexViewModel`.
3. An entry in `enum class DrexTab` and the `when(tab)` in `MainActivity`.
4. Native work: an `external fun` in `DrexNativeEngine.kt` and a matching
   `Java_com_drex_ai_engine_DrexNativeEngine_<name>` in `drex_jni.cpp` (JNI name mangling and method
   descriptors such as `(ILjava/lang/String;)V` must match exactly).

## A benchmark engine or workload

See [python/benchmarks/README.md](../../python/benchmarks/README.md#extending): subclass `Engine` in
`python/benchmarks/engines/<name>.py`, register it in `make_engines`, and give it a `family` for the report.

## A device test profile

Add an entry to `tests/devices/profiles.json` (CMake flags, suites, environment); `python/tests/run_all.py`
builds and runs it, under QEMU for foreign ISAs or over `adb` for phones.
