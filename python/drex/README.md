# python/drex: Python SDK

`ctypes` binding of the C ABI (`drex/execution/c_api.h`); standard library only. `DrexRuntime` (text models,
batching, speculative decoding, logits, tuning, statistics), `DrexImagePipeline` (Qwen-Image),
`SamplingParams`, `compiled_config()`, `library_version()`. Reference:
[docs/reference/python-sdk.md](../../docs/reference/python-sdk.md).

`io_helper.py` is the tokenizer and image helper `drex_cli` calls for HF model directories (HuggingFace
`AutoTokenizer`, image loading).

**Depends on:** the shared library (`lib/libdrex_lib.*`, built by `scripts/build/build_lib`).
**Used by:** `python/models/validate.py`, `python/tests/`, `python/benchmarks/`.
**Extend:** new C functions are bound here ([docs/extending/add-c-api.md](../../docs/extending/add-c-api.md)).
**Tests:** `python/tests/test_shared_lib.py` (ctest `python_shared_lib`).
