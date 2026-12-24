# tests: C++ test suites, one per pipeline stage

The folders mirror [`drex/`](../drex/README.md): a change to `drex/<stage>/` is tested in `tests/<stage>/`.
Each folder builds one binary (`drex_test_<stage>`) with its own ctest label. Python-side tests (SDK,
server, fixture generators, the device-profile runner) live in [`python/tests/`](../python/tests/README.md).
How to run everything, the references the tests compare against, tolerances and the latest test report:
[docs/testing.md](../docs/testing.md).

```
tests/
  framework/   drex_test.hpp (DREX_TEST self-registration, --filter/--shard/--list/--json), main.cpp, fixtures.hpp
  common/      drex_test_common        thread pool: P/E partitioning, work stealing, NUMA buffers
  profiler/    drex_test_profiler      profile schema round trip, v5/v6 compatibility, stale fingerprints,
                                       online calibrator, measured placement on six simulated machines
  tuner/       drex_test_tuner         strategy records/store, promotion rules, roofline report, joint kernel
                                       search, screened LM head == F16 argmax, full tuning cycle (simulated model)
  planner/     drex_test_planner       roofline water-filling, capacity-tiered GPU -> NPU -> CPU placement,
                                       --hw-* subsets, simulated phone / Pi+Hailo / laptop / server profiles
  loader/      drex_test_loader        llama.cpp reference vocabularies, pre-tokenizer fuzz vs Python regex,
                                       chat templates, stop tokens, streaming UTF-8, SentencePiece
  models/      drex_test_models        HF-oracle runner (own main; also runs over adb, on a Pi, under QEMU)
               drex_test_model_families  synthetic checkpoints of every family built in-process: MoE, hybrid
                                       DeltaNet, VL, Qwen-Image, speculative decoding, batching bit-exactness
  kernels/cpu/ drex_test_kernels_cpu   22 GGUF formats x M in {1..17}, fused ops, LM-head argmax, packing,
                                       RoPE vs HF, norms, FlashGQA, every probe-selectable kernel variant vs FP64
  hal/         drex_test_hal           every GPU/NPU backend: init/teardown, linear and attention parity, resident
                                       engines, device-lost fallback (each case skips when its device is absent)
  execution/   drex_test_execution     runtime and C ABI, multi-device dispatcher, paged KV cache, batching
  devices/     profiles.json (device classes for python/tests/run_all.py), aarch64 cross toolchain file
```

GPU and NPU kernels are tested through their backends in `hal/`; there is no separate `kernels/gpu` binary.

## Running

```bash
ctest --test-dir build --output-on-failure            # everything this machine can run
ctest --test-dir build -L core                         # no fixtures, no accelerators
ctest --test-dir build -L planner                      # one stage (any folder name above)
build/tests/tuner/drex_test_tuner --list               # cases in one binary
build/tests/kernels/cpu/drex_test_kernels_cpu --filter batch   # cases whose name or tags contain "batch"
build/tests/kernels/cpu/drex_test_kernels_cpu --shard 0/3      # the first of three parts that can run at the same time
```

| Label | Meaning |
|---|---|
| `common`, `profiler`, `tuner`, `planner`, `loader`, `models`, `kernels`, `hal`, `execution` | the stage folder |
| `core` | runs anywhere: no model fixtures, no accelerator |
| `models` | end-to-end model correctness (needs the HF-oracle fixtures for `drex_test_models`) |
| `hardware` | GPU/NPU backends |
| `python` | `python_shared_lib` (Python SDK through `lib/drex_lib`) |

Every suite runs with `DREX_TUNE=off`, so tests never read or write the user's strategy cache.

## Adding a test

1. Put it in the folder of the stage the code lives in, in an existing `test_*.cpp` or a new one.
2. Write a case:

   ```cpp
   #include "framework/drex_test.hpp"
   #include "framework/fixtures.hpp"          // CHECK/EXPECT, live_hw(), live_pool(), simulated profiles

   DREX_TEST(my_kernel_matches_fp64, "kernels,mykernel") {
       ...
       t.near(got, want, 1e-3, "row 0");     // or EXPECT(cond, "msg"); CHECK stops the case on failure
       if (!have_device) { t.skip("no device"); return; }
   }
   ```

3. A new file is added to the `SOURCES` of the folder's `drex_add_test(...)` call. A new stage folder gets a
   `CMakeLists.txt` with one `drex_add_test(drex_test_<stage> SOURCES ... LABELS "<stage>;core")` and an
   `add_subdirectory` line in `tests/CMakeLists.txt`.
4. Compare against an independent reference (FP64 loop, HF transformers, gguf-py, llama.cpp vocabularies),
   never against DREX's own output. Use fixed seeds. Skip, don't fail, when hardware or fixtures are missing.

The rules for new kernels (batch invariance, every selectable variant) are in
[docs/extending/add-cpu-kernel.md](../docs/extending/add-cpu-kernel.md).
