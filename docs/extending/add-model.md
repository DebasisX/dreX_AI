# Add a model architecture

Already supported: Qwen 2 / 2.5 / 3 (dense, MoE, VL), Qwen 3.5 / 3.6 / 3.8 (hybrid DeltaNet), Llama 3 / 4,
Mistral / Mixtral, Gemma 1 / 2 / 3, Phi-3 / 4, DeepSeek-V2 / V3 / R1 (MLA), and the Qwen-Image pipeline.
All decoder-only families run through one universal decoder (`Qwen2Model` in `drex/models/decoder.*`;
the class name is historical). Most new architectures are a configuration of it plus, at most, a new layer.

## 1. Configuration: `drex/models/model_config.hpp`

* Add the fields the architecture needs to `ModelConfig` (feature flags such as soft-capping, sliding window
  pattern, norm placement, RoPE variant), with defaults that leave other families unchanged.
* HF checkpoints: parse them in `from_json_file` from `config.json` (both `rope_scaling` and transformers 5
  `rope_parameters` layouts are handled; reuse that code).
* GGUF: map `general.architecture` to a `model_type` in `from_gguf` and read the `<arch>.*` keys.

## 2. Weights: `drex/models/decoder.cpp`

* Tensor names: HF `model.layers.N.self_attn.q_proj.weight`, GGUF `blk.N.attn_q.weight`, `token_embd.weight`,
  `output_norm.weight`, `output.weight`. Follow the dual lookup in `Qwen2Model::create` and
  `Qwen2Model::create_from_gguf`. Every weight is wrapped in `QuantLinearWeight` (converted and packed for the
  runtime dtype at load).
* New building block (attention variant, FFN, norm): add it under `drex/models/layers/`
  ([layers README](../../drex/models/layers/README.md)). Take `RuntimePlanner&` and `ThreadPool&`, use external
  scratch buffers, parallelise with `planner.plan_*` and `pool.parallel_for`, and provide `forward_batch` if it
  keeps per-sequence state.

## 3. Register: `register_qwen2_model()` at the end of `drex/models/decoder.cpp`

Add the `model_type` string to the `types[]` list. An architecture that cannot reuse the universal decoder
implements `IModel` (`drex/models/model_base.hpp`: `config`, `reset`, `prefill`, `prefill_batch`,
`decode_next`, `decode_batch`, `is_eos`) in its own `drex/models/<name>.{hpp,cpp}`, registers a factory with
`ModelRegistry::instance().register_model(type, factory, gguf_factory)`, and adds the `.cpp` to
[`cmake/DrexSources.cmake`](../../cmake/DrexSources.cmake) (one list for desktop and Android).

## 4. Tokenizer: `drex/loader/tokenizer/bpe_tokenizer.hpp`

`BpeTokenizer` handles byte-level BPE (Qwen, Llama 3–4, DeepSeek, Phi-4) and SentencePiece (Gemma, Mistral,
Phi-3). Add family stop tokens or a pre-tokenizer pattern if needed; the pattern engine is
`pretokenizer.hpp`. Tests: `tests/loader/`.

## 5. Tests

1. **HF oracle** (correctness against the official modelling code): add a `fam_<name>()` builder and a
   `Family` entry in [`python/models/build_reference_models.py`](../../python/models/build_reference_models.py).
   It writes a tiny random-weight checkpoint, GGUF exports and the oracle logits/greedy tokens into
   `tests/fixtures/models/`; `drex_test_models` (`tests/models/test_model_e2e.cpp`) and
   `python/models/validate.py` pick the new family up from there.
2. **Synthetic smoke model** (no torch needed): add a builder to
   [`python/models/synth_models.py`](../../python/models/synth_models.py) if the family has a new structure,
   and a case in `tests/models/test_model_families.cpp` (prefill+decode equals full forward, batched equals
   single, `max_diff == 0`).
3. Run `ctest -L models` and `python3 python/tests/run_all.py --profiles <your machine's profile>`.

## 6. Documentation

Add the family to [reference/models-formats-hardware.md](../reference/models-formats-hardware.md), the
models table in [drex/models/README.md](../../drex/models/README.md) and the main README.
