# tests/loader

Tests for [`drex/loader`](../../drex/loader/README.md). Binary `drex_test_loader` (ctest label `loader`).

**Covers:** tokenizers against llama.cpp reference vocabularies, pre-tokenizer fuzzing against Python `regex`, chat templates, stop tokens, streaming UTF-8, SentencePiece.

**Files:** test_tokenizer.cpp. Run: `ctest --test-dir build -L loader` or `build/tests/loader/drex_test_loader --list`.
