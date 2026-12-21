# python/benchmarks/engines: engines under test

| File | Engine |
|---|---|
| `base.py` | `Engine` interface, `RunConfig`, deterministic prompts, the warm-up/timed loop |
| `drex.py` | dreX through the Python SDK: one engine per hardware mode × dtype, strategy settling before measurement |
| `llamacpp.py` | `llama-bench` (B = 1) and `llama-batched-bench` (B > 1); finds or downloads the release build |
| `gguf_compat.py` | fixes GGUF metadata llama.cpp rejects, in a cached copy |
| `vllm.py` | vLLM `LLM.generate` with token-id prompts (when `vllm` is installed) |

Adding an engine: [../README.md](../README.md#extending).
