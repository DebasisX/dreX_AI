# drex/execution: runtime, batching and the C ABI (stage 6)

**Pipeline role:** the last stage and the public API. `DrexRuntime` owns the profile, planner, thread pool and
model, runs the strategy search at load, and executes prefill/decode, batches, speculative decoding and image
pipelines. Every front end (`drex_cli`, `drex_serve`, Python, Android) goes through it.

| File | Contents |
|---|---|
| `runtime.hpp`, `drex/execution/runtime.cpp` | `DrexRuntime` (C++ API) and the `extern "C"` implementation of the C ABI |
| `c_api.h` | the C ABI: `drex_create_*`, load, prefill/decode (single and batch), generate (stream, speculative), logits, sampling, hardware masks, tuning, image pipeline, `drex_version` |
| `dispatcher.hpp` | `MultiDeviceDispatcher`: runs planned row slices on CPU/GPU/NPU concurrently and reports timings to the calibrator; `WeightShardCache` (per-device weight shards) |
| `weight_prep.hpp`, `weight_prep.cpp` | `PreparedWeights`: chooses, packs and pages in the CPU weights while the model loads |
| `continuous_scheduler.hpp` | `ContinuousBatchScheduler`: iteration-level batching over the paged KV cache (`drex_serve`) |
| `paged_kv_cache.hpp` | `PagedKVCache`: 16-token blocks, copy-on-write sharing, prefix cache |
| `speculation.hpp` | speculative decoding: cost of a step by rows, lookup drafter, how many guesses to check |
| `perf_monitor.hpp` | latency recording and drift detection for the active strategy |
| `npu_cache.hpp` | `NpuBinaryCache`: compiled NPU graphs on disk |

**Inputs:** model path, options (`RuntimeOptions` / `drex_create_v2`), tokens. **Outputs:** tokens, logits,
stats, images. **Depends on:** every earlier stage. **Used by:** `tools/`, `python/drex`, the Android JNI bridge.

**Extend:** C ABI additions: [docs/extending/add-c-api.md](../../docs/extending/add-c-api.md). Keep existing
functions binary compatible. **Tests:** [`tests/execution/`](../../tests/execution/) (runtime, dispatcher, paged
KV), `python/tests/test_shared_lib.py` (C ABI through Python), `python/tests/test_serve.py` (server).
Reference: [docs/reference/c-api.md](../../docs/reference/c-api.md), [docs/reference/python-sdk.md](../../docs/reference/python-sdk.md).

## Serving on the CPU

`ContinuousBatchScheduler` repeats three things: give every running sequence a cache slot, admit waiting requests, run one step.

* **A step** is one token for every running sequence, then a piece of prompt. A piece takes about `prompt_step_ms`, or longer when
  more requests wait for their first token than run (at most 4 times), and is never so small that the fixed cost of a pass over
  the weights (measured on decode steps) is more than a quarter of it.
* **The load does not change an answer.** Kernels are chosen by the length of a request's own prompt, not by the piece or its
  neighbours, and prompts of different kernel classes do not share a step. (Batches of 32 or more running sequences and prompts
  that had to be computed again after a pause can differ in the last bits.)
* **Full cache.** The request admitted last is paused: its blocks go to the others, and it is computed again when there is room.
  Only a request that is alone and fills the whole cache ends early.
* **Prefix cache.** Full blocks of computed prompts stay findable by their tokens until the space is needed; the block unused for
  longest goes first. At least 32 tokens of every prompt are computed, so a reused prefix gives the same bits.
* **Guesses.** Rows for guessed tokens join a decode step while they raise the expected tokens per second over all running requests
  (`speculation.hpp`). They never take the last cache blocks and never change an answer.
* **On CUDA and Vulkan GPUs** every running sequence owns a slot, one contiguous cache in GPU memory (`IResidentTransformer::reserve_slots`),
  and all of the above applies. Another number of rows can take another GPU kernel there, whose last bits differ. Other accelerators run the
  older scheme: whole prompts in one step with the running sequences, without prefix cache or guesses.

`drex_servebench` measures all of this without HTTP.

## Startup and generation

### A. Startup / load
1. **Create runtime**: `DrexRuntime(RuntimeOptions)` (`drex/execution/runtime.cpp`).
   * Calls `register_qwen2_model()` (puts Qwen factories in `ModelRegistry`).
   * Loads `HardwareProfile` from JSON if a path was given, else `HardwareProfile::probe_live()` (CPUID / `getauxval` / sysfs).
   * Resolves runtime weight format (`opts.runtime_quant` -> hw profile `target_dtype` -> compiled default).
   * Builds `RuntimePlanner(hw)` and `ThreadPool(hw)`.
2. **Load model**: `load_model(path)`:
   * `.gguf` file -> `GgufArchive::open` (mmap + parse header) -> `ModelConfig::from_gguf` -> `ModelRegistry::create_from_gguf`.
   * Directory with `config.json` + `*.safetensors` -> `ModelConfig::from_json_file` -> `SafetensorsArchive::open` -> `ModelRegistry::create`.
3. `Qwen2Model::create*` builds layers: for each layer wraps tensors in `QuantLinearWeight`, optionally `convert_and_pack_weight(...)`, constructs `GqaAttention`, `SwigluFfn`/`MoeFfn`/`GatedDeltaNet`, `RMSNorm`s; allocates `KVCache`.

4. **Get ready** (`DREX_PREPARE=off` skips this and leaves the work to the first request):
   * `PreparedWeights::prepare`: times the file layout against the packed one per weight format on the model's own matrices,
     stores the answer next to the strategy, packs with every thread into 2 MB pages. Too little free memory: file layout.
   * The strategy search runs on the prepared weights.
   * `PreparedWeights::settle`: reads weights used in place from disk, gives back the file pages that packed copies replace.
   * One hidden request creates working memory, KV pages, device uploads and pipelines. `late_work()` counts packing and
     uploads after this point; `drex_cli --mode bench` prints it with the time until ready and the first request.
   * Not covered: with work split between CPU and accelerators per operator, a split that moves later still uploads again.

### B. Generate (`DrexRuntime::generate`)
```
model->reset()                         // KV length = 0
first = model->prefill(prompt_tokens)  // one big GEMM pass over all prompt tokens, returns 1st new token
loop until EOS or max_new_tokens:
    next = model->decode_next(prev)    // GEMV pass for 1 token, reads KV cache
    on_token(next)                     // stream to caller
```
If a draft model is loaded or `generate_speculative` is used, see §2.7.

## Runtime API summary

C++ (`drex/execution/runtime.hpp`): `DrexRuntime::{load_model, load_draft_model, prefill, decode_next, prefill_batch, decode_batch, generate, generate_batch, generate_speculative, forward_logits, reset, hw_profile, planner, pool, model}`; `GenerationStats` gives prefill/decode ms and tok/s; `SamplingParams {temperature, top_k, top_p, seed}`.

C (`drex/execution/c_api.h`): `drex_create_ex`, `drex_load_model`, `drex_prefill/decode_next`, batch variants, `drex_generate_batch`, `drex_get_stats`, `drex_get_compiled_config`, image functions. Return codes: `0` ok / negative error; message via `drex_last_error`.

## `DrexRuntime` (`drex/execution/runtime.hpp` & `drex/execution/runtime.cpp`)

- `load_model(path)` / `load_draft_model(path)`
- `prefill(tokens, sampling)` / `prefill_batch(sequences, sampling)`
- `decode_next(token_id, sampling)` / `decode_batch(tokens, sampling)`
- `generate(...)` / `generate_batch(...)` / `generate_speculative(...)`.

---
