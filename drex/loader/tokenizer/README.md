# drex/loader/tokenizer: native tokenizers

| File | Contents |
|---|---|
| `bpe_tokenizer.hpp` | `BpeTokenizer`: byte-level BPE (Qwen 2–3.8, Llama 3–4, DeepSeek, Phi-4) and SentencePiece `▁` + `<0xXX>` (Gemma 1–3, Mistral, Phi-3) from GGUF metadata; stop tokens per family; `StreamDecoder` for UTF-8 safe streaming |
| `pretokenizer.hpp` | Unicode-aware pre-tokenizer: a compact backtracking regex engine with exactly the features the HF/tiktoken/llama.cpp split patterns use |
| `unicode_tables.hpp` | generated Unicode category tables (`scripts/codegen/gen_unicode_tables.py`) |

**Used by:** `drex_cli`, `drex_serve`, the Android JNI bridge and the C ABI. GGUF models need no Python;
HF directories can fall back to `python/drex/io_helper.py` (transformers `AutoTokenizer`).

**Extend:** a new family's special tokens or split rules go into `bpe_tokenizer.hpp` / `pretokenizer.hpp`;
add its reference vocabulary to `python/tests/fixtures/fetch_vocabs.sh` and a case to
[`tests/loader/test_tokenizer.cpp`](../../../tests/loader/test_tokenizer.cpp). Regenerate the Unicode tables
only when upgrading the Unicode version.
