# tests/models

Tests for [`drex/models`](../../drex/models/README.md).

| Binary | File | Covers |
|---|---|---|
| `drex_test_models` | `test_model_e2e.cpp` | 14 families against the HuggingFace oracle fixtures (`python/models/build_reference_models.py`): logits, top-1, greedy tokens, B = 2 vs B = 1, speculative decoding, quantized KV, on-load dtypes, every GGUF format. Own `main`: also runs over `adb`, on a Pi and under QEMU. Skips without fixtures |
| `drex_test_model_families` | `test_model_families.cpp` | synthetic checkpoints built in-process: dense, MoE, hybrid DeltaNet, VL, Qwen-Image, speculative decoding, batching bit-exactness |

Run: `ctest --test-dir build -L models`.
