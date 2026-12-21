# python/models: model preparation and validation

| File | What it does |
|---|---|
| `synth_models.py` | deterministic random-weight checkpoints for each structure (dense, MoE, hybrid DeltaNet, VL, Qwen-Image); no torch needed. Used by the smoke benchmark (`synthetic:<family>`) and the tests |
| `build_reference_models.py` | tiny random-weight versions of 14 families built with the official HuggingFace code, their oracle logits/greedy tokens, and GGUF exports (F32 … IQ1_M, llama.cpp-style mixes) into `tests/fixtures/models/` |
| `gguf_export.py` | llama.cpp-compatible HF → GGUF exporter used by the reference builder |
| `validate.py` | end-to-end correctness through the shared library vs the HF oracle: logits, top-1, greedy tokens, batch equality, speculative decoding, quantized KV, on-load dtypes |
| `quantize_to_gguf.py` | turn a Qwen-family safetensors checkpoint into a Q4_0 / Q8_0 GGUF (NumPy only) |

**Pipeline:** these produce the inputs of the loader and models stages and check their outputs.
**Depends on:** `python/drex` (validate), `torch` + `transformers` + `gguf` (reference builder).
**Used by:** `python/tests/run_all.py`, `tests/models/` (fixtures), `python/benchmarks` (synthetic models).
**Extend:** a new family gets a builder here ([docs/extending/add-model.md](../../docs/extending/add-model.md)).
