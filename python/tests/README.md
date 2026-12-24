# python/tests: Python-side tests and fixtures

| File | What it does |
|---|---|
| `run_all.py` | the full suite: generate fixtures, build every device profile this host can run (`tests/devices/profiles.json`; QEMU for foreign ISAs, `--adb` for phones), run its suites, write `tests/results/REPORT.md` |
| `test_shared_lib.py` | the SDK through the shared library: runtime, image pipeline, sampling, batching (ctest `python_shared_lib`) |
| `test_serve.py` | `drex_serve`: OpenAI HTTP + SSE, continuous batching equals sequential, KV dtypes |
| `test_next_steps.py` | the win matrix and the ranking of open work, with made-up reports whose right order is known (ctest `python_next_steps`) |
| `test_cuda_cache.py` | the CUDA tuner and offline replay with a local model (needs an NVIDIA GPU) |
| `fixtures/gen_kernel_vectors.py` | kernel reference vectors (gguf-py dequantizers, transformers RoPE) → `tests/fixtures/kernels/` |
| `fixtures/gen_pretokenizer_vectors.py` | pre-tokenizer oracle from Python `regex` → `tests/fixtures/tokenizer/` |
| `fixtures/fetch_vocabs.sh` | llama.cpp reference vocabularies → `tests/fixtures/vocab/` |

The C++ suites that consume the fixtures are in [`tests/`](../../tests/README.md); how to run everything:
[docs/testing.md](../../docs/testing.md).
