# Python SDK reference

[`python/drex/`](../../python/drex/__init__.py) is a standard-library-only `ctypes` binding over the
[C ABI](c-api.md). Import it from the repository root as `python.drex`.

```python
from python.drex import DrexRuntime, DrexImagePipeline, SamplingParams, HW_CPU, HW_GPU, HW_NPU, HW_ALL
from python.drex import compiled_config, library_version, parse_hw_mask, hw_mask_name
```

## Finding the library

In order: the `lib_path` argument, the `DREX_SHARED_LIB` environment variable, then `lib/` in the repository
or the current directory, `DREX_BUILD_DIR`, `build/` and `build/Release/`. Build it with
`scripts/build/build_lib.sh`.

## Module functions

| Function | Returns |
|---|---|
| `library_version(lib_path=None)` | `"5.0.0"`, or `""` for libraries older than v5 |
| `compiled_config(lib_path=None)` | dict of what the library was compiled for (ISA, tiles, pack-B, roofline constants) |
| `parse_hw_mask("cpu+gpu")`, `hw_mask_name(3)` | device mask from a spec (`cpu`, `gpu`, `npu`, `all`, `cpu+gpu`, ...) and back |

## `DrexRuntime`

```python
DrexRuntime(hw_profile_json=None, max_seq_len=2048, max_batch_size=1, dtype="auto", pack_b=None,
            hw_mask=HW_ALL, lib_path=None, tune=None, startup_budget_s=0.0, deep_budget_s=0.0,
            prompt_tokens_hint=0, cache_dir=None, expected_decode_steps=0, prepare_lengths=(),
            benchmark_pin=None, validation_tokens=(), validation_logits=())
```

A context manager (`with DrexRuntime(...) as rt:`) that closes the runtime on exit. `hw_profile_json=None`
probes live; `dtype` is the runtime weight format (`auto`, `bf16`, `f32`, `q8_0`, `q4_0`, ...); `pack_b=None`
follows the profile. `tune` is `auto`, `quick`, `deep`, `offline`, `verify` or `off` (`None`: `DREX_TUNE`,
else `auto`); zero budgets keep the defaults (10 s startup, 900 s deep).

| Method | What it does |
|---|---|
| `load_model(path)`, `load_draft_model(path)` | GGUF file or HF directory; the draft model is for speculative decoding |
| `prefill(tokens, temperature=0.0, sampling=None) -> int` | run the prompt, return the first new token |
| `decode_next(token_id, temperature=0.0, sampling=None) -> int` | one decode step |
| `generate(prompt_tokens, max_new_tokens=32, temperature=0.0, sampling=None, on_token=None) -> list[int]` | prefill + decode until EOS or the limit; `on_token` is called per token |
| `generate_speculative(prompt_tokens, max_new_tokens=32, draft_k=0, ...)` | speculative decoding on any device, with a draft model or earlier text; `draft_k`: most guesses per step, 0 = as many as pay off. `generate` does it by itself on the CPU |
| `forward_logits(tokens) -> list[float]` | next-token logits (one vocab-sized row) |
| `prefill_batch(sequences, ...) -> list[int]`, `decode_batch(tokens, ...) -> list[int]` | B sequences at once (B ≤ `max_batch_size`) |
| `generate_batch(prompts, max_new_tokens=32, ...) -> list[list[int]]` | batched generation |
| `reset()`, `is_eos(token_id)`, `vocab_size()` | clear the KV cache, EOS check, vocabulary size |
| `set_hw_mask(mask)`, `hw_mask()`, `placement_summary()` | device selection and where each layer runs |
| `stats() -> StatsSummary` | prompt/generated tokens, prefill/decode ms and tok/s, ITL p50/p95, GPU share, active mask |
| `tune(mode="quick") -> dict`, `cancel_tuning()` | re-tune the strategy between requests |
| `strategy_summary() -> str`, `strategy_report() -> dict` | the selected strategy; every candidate with measurements |
| `last_error()`, `close()` | last error message; free the runtime |

`SamplingParams(temperature=0.0, top_k=40, top_p=0.9, min_p=0.0, repeat_penalty=1.0, repeat_last_n=64,
seed=42, presence_penalty=0.0, frequency_penalty=0.0)`. Temperature 0 is greedy.

## `DrexImagePipeline`

```python
with DrexImagePipeline(dit_path, vae_dir, dit_config=None, text_encoder_dir=None, hw_profile_json=None,
                       dtype="auto", pack_b=None, hw_mask=HW_ALL) as pipe:
    rgba = pipe.t2i_batch(text_embeds_flat, text_len, text_dim, width=512, height=512, steps=20,
                          batch_size=1, seed=42)    # bytes: batch x height x width x RGBA
```

Batched Qwen-Image text-to-image through `drex_image_*`.

## Example

```python
from python.drex import DrexRuntime, SamplingParams, HW_ALL

with DrexRuntime("drex_hw_profile.json", max_seq_len=4096, max_batch_size=4, hw_mask=HW_ALL) as rt:
    rt.load_model("models/qwen2.5-0.5b-instruct-q4_k_m.gguf")
    print(rt.strategy_summary())
    out = rt.generate([1, 2, 3], max_new_tokens=64, sampling=SamplingParams(temperature=0.7, seed=1),
                      on_token=lambda t: print(t, end=" ", flush=True))
    print("\n", rt.stats())
```

Tests: [`python/tests/test_shared_lib.py`](../../python/tests/test_shared_lib.py). Tokenization helpers
for HF tokenizers: `python/drex/io_helper.py`.
