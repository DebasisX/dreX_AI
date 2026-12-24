# C ABI reference

The shared library (`lib/drex_lib.dll`, `lib/libdrex_lib.so`, `lib/libdrex_lib.dylib`) exports a flat C
interface declared in [`drex/execution/c_api.h`](../../drex/execution/c_api.h). The Python SDK, the Android
JNI bridge and any other language binding sit on top of it. The header is the authoritative list of
signatures; this page explains the conventions and groups the functions.

## Conventions

* **Handles.** `drex_create*` returns an opaque `drex_runtime_t*` (NULL on failure); `drex_destroy` frees it.
  `drex_image_create*` / `drex_image_destroy` do the same for the Qwen-Image pipeline.
* **Errors.** Functions returning `int` give `0` (or a non-negative count) on success and a negative value on
  failure; functions returning a token id (`int64_t`) give a negative value on failure. The message is in
  `drex_last_error(rt)` (`drex_image_last_error(img)`), valid until the next call on that handle. No
  exception crosses the boundary.
* **Buffers.** The caller allocates every output buffer and passes its capacity. String getters
  (`drex_get_placement_summary`, `drex_get_strategy_summary`, `drex_get_strategy_report`,
  `drex_get_compiled_config`) return the full length without the terminator: call again with a larger buffer
  when it did not fit.
* **Batches.** Prompts are passed flat (`flat_tokens`) with a `seq_lens` array of `batch_size` entries.
* **Threads.** A runtime handle is used by one thread at a time. `drex_cancel_tuning` is the exception: it
  is meant to be called from another thread while `drex_tune` runs.
* **Compatibility.** Functions are only added, never changed. Structs that may grow carry `struct_size`
  (`drex_tune_options_t`). Bindings should look up newer symbols optionally (`drex_tune` appeared with
  execution strategies, `drex_version` in v5.0).

## Functions

| Group | Functions |
|---|---|
| version and build | `drex_version()` (e.g. `"5.0.0"`), `drex_get_compiled_config(buf, size)` (JSON: ISA, tiles, pack-B, roofline constants baked into this library) |
| create / destroy | `drex_create(profile, max_seq)`, `drex_create_ex(profile, max_seq, max_batch, dtype, pack_b)`, `drex_create_v2(..., hw_mask)`, `drex_destroy` |
| devices | `drex_set_hw_mask`, `drex_get_hw_mask` (`DREX_HW_CPU` 1, `DREX_HW_GPU` 2, `DREX_HW_NPU` 4, `DREX_HW_ALL` 7, OR-able), `drex_get_placement_summary` |
| models | `drex_load_model(rt, path)` (GGUF file or HF directory), `drex_load_draft_model`, `drex_vocab_size`, `drex_is_eos` |
| one sequence | `drex_prefill`, `drex_decode_next` (temperature only); `drex_prefill_ex`, `drex_decode_next_ex` (full `drex_sampling_params_t`); `drex_reset` |
| generation | `drex_generate_stream` (callback per token), `drex_generate_speculative` (draft model or earlier text; `draft_k`: most guesses per step, 0 = as many as pay off), `drex_forward_logits` (next-token logits after the given tokens: one vocab-sized row; returns the vocab size) |
| batches (B ≥ 1) | `drex_prefill_batch`, `drex_decode_batch`, `drex_generate_batch` and their `_ex` variants with sampling parameters |
| statistics | `drex_get_stats` → `drex_stats_t` (tokens, prefill/decode ms and tok/s, ITL p50/p95, GPU share, active mask) |
| execution strategy | `drex_set_tune_options` (before `drex_load_model`), `drex_tune(rt, mode)` (between requests), `drex_cancel_tuning`, `drex_get_strategy_summary`, `drex_get_strategy_report` (JSON) |
| images (Qwen-Image) | `drex_image_create`, `drex_image_create_ex(..., hw_mask)`, `drex_image_t2i_batch` (RGBA output), `drex_image_destroy`, `drex_image_last_error` |

`drex_sampling_default()` returns the default `drex_sampling_params_t` (temperature, top-k, top-p, min-p,
repeat penalty and window, seed, presence and frequency penalties). Tuning modes are `auto`, `quick`,
`deep`, `verify`, `off`, `offline` ([drex/tuner](../../drex/tuner/README.md)).

## Example

```c
#include "drex/execution/c_api.h"
#include <stdio.h>

int main(void) {
    drex_runtime_t* rt = drex_create_v2("drex_hw_profile.json", 2048, 1, "auto", 0, DREX_HW_ALL);
    if (!rt) return 1;
    if (drex_load_model(rt, "models/qwen2.5-0.5b-instruct-q4_k_m.gguf") != 0) {
        fprintf(stderr, "%s\n", drex_last_error(rt));
        drex_destroy(rt);
        return 1;
    }
    const uint64_t prompt[] = {1, 2, 3};
    uint64_t out[64];
    size_t n = 0;
    drex_sampling_params_t sp = drex_sampling_default();
    sp.temperature = 0.0f;                                   /* greedy */
    drex_generate_stream(rt, prompt, 3, 64, &sp, NULL, NULL, out, &n);
    printf("drex %s generated %zu tokens\n", drex_version(), n);
    drex_destroy(rt);
    return 0;
}
```

Adding a function: [extending/add-c-api.md](../extending/add-c-api.md).
