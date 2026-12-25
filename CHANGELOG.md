# Changelog

## Unreleased

- **Faster generation on the CPU:** 8 to 19% ahead of llama.cpp b13333 at its best thread count (6) on an i7-13700HX with one channel of
  DDR5-4800, for five models from Q4_0 to F16 (greedy, 64 tokens, medians of 3 alternating rounds; one Q4_K_M round overlaps).
  Two changes the tuner picks by measuring:
  - The screened LM head works for Q8_0, Q6_K and F32 heads too, not only F16. It reads a 5-bit copy and evaluates only the few tokens that
    can still win with the original weights, so the chosen token is the same.
  - The number of threads for single tokens is measured on whole layers and tries parts of the fast cores. Before, operators were timed one
    by one, and the gain was lost in the noise.
- **Faster prompts on the CPU:** 10 to 15% on an i7-13700HX (512 tokens, alternating with the version before: Qwen2.5-0.5B Q4_0 2592 to 2910
  tokens/s, Llama-3.2-1B F16 342 to 395, Gemma-3-1B Q8_0 1508 to 1653; llama.cpp's CPU build at the same time: 1228, 285, 262).
  - **Fixed:** layers cut along their columns prefetched several times too much, from wrong addresses. One wide F16 layer alone: +34% with 8 threads.
  - Layers with few outputs are cut along the rows as well, so nobody waits for a slow core at the end.
  - Integer sums become floats without a conversion instruction (AVX2 and AVX-VNNI), with the same bits.
  - Long prompts run in equal pieces instead of full ones and a small rest.
- **Fixed: CPU servers with larger models stayed on the slow default for good.** Tuning batches, for which the CPU has only one plan, took half
  of the startup time. The search for single requests was then cut short, found nothing, and that was stored as a proven result.
  Single requests come first there now, and a search that ran out of time goes on at the next start. Llama-3.2-1B F16: 77 instead of 90 ms
  per token, from the first start on.
- **The first client of a CPU server** no longer waits for the memory of the KV cache: its prompt of 128 tokens takes 321 instead of 515 ms
  with Llama-3.2-1B F16, and 55 instead of 143 ms with Qwen2.5-0.5B Q4_0.
- **Recorded:** every device mode against llama.cpp b13333 on an i7-13700HX with an RTX 5050, for three models, prompts, generation and up
  to 8 clients: 88 of 99 cases ahead, 11 ties, no loss (`benchmarks/reports/2026-12-25_i7-13700hx_rtx5050_all_modes`). `benchmarks/win_matrix.json`
  now holds all recorded cases, with the open losses on the i7-1165G7, which were measured before this version.
- **Steadier kernel choice on CUDA GPUs:** kernels were timed once each, and noise decided between close ones. The fastest four run again in
  turns now. Prompts of 512 tokens on an RTX 5050: +17% for Qwen2.5-0.5B Q4_0, +9% for Gemma-3-1B Q8_0, unchanged within the spread for
  Llama-3.2-1B F16 (medians of 3 searches from scratch, in turns). The first start takes 0.3 to 0.7 s longer.
- **`all` uses the GPU kernels that `gpu` found** for the same model, and the other way round, so it cannot end up with slower ones.
- **A server with one request at work** uses the screened output layer too: 34 to 35 instead of 28 to 30 tokens/s for Llama-3.2-1B F16 on the CPU
  (prompt 128, 64 generated, prompt included; llama.cpp at the same time: 33.2). It was the last case in the report where dreX lost.
- **`ignore_eos`** in requests (`drex_serve` and the scheduler) goes on after the end of the text. `drex_servebench` and `--mode report` use
  it: before, models that stopped early made serving look faster than it was. The report also times short workloads several times per round.
- **Vulkan runs Q4_0 files of llama.cpp on its fast engine:** these files hold a few Q4_1 matrices, which have no shader, and the whole model
  fell back to single operators. Such matrices are decoded to F16 for the device now (OpenCL too). Qwen2.5-0.5B Q4_0 on an RTX 5050
  through Vulkan: 353 instead of 16 tokens/s.
- **Serving on Vulkan GPUs** works like on CUDA: a place in GPU memory for every request, sampled requests, prompt pieces, shared prefixes,
  pausing and guesses. Total speed with 1 to 8 clients is 2.2 to 5 times that of the old path (three models, one run each).
- **Vulkan uses the matrix units of NVIDIA GPUs** (`VK_NV_cooperative_matrix2`, `VK_KHR_shader_bfloat16`) for prompts, for 2 and more
  running requests, and for the attention of prompts. Q8_0 and Q4_0 layers can be unpacked once per step instead of once per tile. The engine times
  tile sizes per shape and number of rows, and asks the driver which ones it allows: a tile that breaks its rules gives wrong
  numbers, not an error.
- **Vulkan keeps its working buffers in video memory.** The hidden state lived in system memory, so every layer read it over the bus.
- **Prompts on Vulkan:** Q8_0 and Q4_0 weights are unpacked once at load time and stay in video memory as F16 next to the original, if there is room.
  Sums of long prompts run in F16, with a check after every step and F32 as the fallback. Pieces of a prompt follow the measured speed of the GPU instead
  of a fixed limit. On an RTX 5050, 1024 tokens: 16300
  tokens/s for Gemma-3-1B Q8_0 (4500 before the matrix units, llama.cpp's Vulkan build: 11800), 13200 for Llama-3.2-1B F16 (6100, 11600) and
  28800 for Qwen2.5-0.5B Q4_0 (7500, 19300).
- **Vulkan submits recorded steps again** instead of recording hundreds of commands for every token. Generation with Qwen2.5-0.5B Q4_0 on an
  RTX 5050: about 420 instead of 320 tokens/s (llama.cpp's Vulkan build: 358).
- **Fixed (benchmarks):** llama.cpp's serving runs on a GPU included the compilation of its Vulkan shaders. Every number of clients runs twice now,
  and the second time counts.
- **Fixed: wrong results on GPUs when numbers go beyond the range of F16 (65504).** None of the tested models gets there, larger ones may.
  - CUDA: with F16, Q8_0 and Q4_0 weights, long prompts are summed in F16. The engine now looks for an overflow after such a step and runs it again in F32.
    Smaller steps with F16 weights summed in F32, but stored inputs and results in F16: that range now ends at 4.2 million.
  - Vulkan, matrix units: attention and the inputs of two matrices had the same limit. Both are covered by the check, from two tokens on.
  - Queries and keys could hide an overflow. They use F16 only with a proof from the size of the weights (`drex/hal/f16_sums.hpp`, both backends).
- **Fixed: the Python module could not use CUDA** when NVIDIA's compiler and BLAS were only reachable through PATH, which Python does not
  search. It quietly ran on Vulkan. It adds their folders now.
- **Vulkan shaders for a few rows** (running requests, short prompts): every weight is read once for up to 16 rows, instead of 64-row tiles that
  are mostly empty. A layer runs 2 to 4 times faster with 2 to 16 rows, and 8 clients get 2.3 to 2.4 times the output on an RTX 5050. The
  engine times the variants for each shape and number of rows on the GPU at hand and stores the choice.
- **Fixed (benchmarks):** llama.cpp's "CPU" runs used the GPU when its build had one, `-ngl 0` or not. They run with `-dev none` now, and with
  the thread counts and attention mode that a short trial, forwards and backwards, finds fastest. Earlier CPU-only comparisons are marked in the README.
- **CI** keeps the Windows folder for every CPU as a download for 14 days.
- **Tuning of large models:** what gains most is searched first when time is short, and a better plan that clearly leads replaces a default
  that was never validated at once. Before, a model with 90 ms per token could stay on the slower default for several starts.
- **Fixed (CUDA):** choosing attention kernels for batches with more rows than the context length read and wrote outside of the KV cache.
- **Fixed (CUDA):** servers prepare kernels for every batch size at the start. With guessed tokens or late requests, some batches had sizes
  nobody had prepared, and requests waited for the choice.
- **Fixed:** MinGW-w64 builds crashed at random. GCC frees `thread_local` memory before the destructors run, and it writes AVX vectors to
  a stack that Windows aligns to 16 bytes only. Both are corrected (`mingw_tls.cpp`, `-muse-unaligned-vector-move`, needs binutils
  2.38). The runtime libraries of MinGW are linked in: the DLLs of Git for Windows stopped every program at the start.
- **Other busy programs no longer stall the engine:** a parallel step ends when its work is done instead of when every worker has shown up,
  and long waits yield the core. Two engines on the same cores took minutes for work of half a second.
- **The GPU is used without `drex_probe`:** a machine without `drex_hw_profile.json` ran everything on the CPU and did not say so. The first
  start now finds the devices, measures them and the memory for one or two seconds, and stores the result.
- **Fixed:** the check that compares a GPU with the CPU rejected correct GPUs for some models, which then ran on the CPU. One of its
  prompts repeats a single token, where rounding grows far beyond that of any text; that prompt now has a limit of its own.
  The strategy report says how far a rejected device was off.
- **Serving on CUDA GPUs:** every running request has its own place in the resident engine ("slot"), so a batch uses the same kernels and
  graphs as a single request, serves sampled requests too, and gets prompt pieces, shared prefixes, pausing and guesses like the CPU.
  Before, only greedy requests ran on the GPU, through a slower path. `drex_servebench --slots off` measures the old one.
- **Fixed:** a server that may use every device never tried the GPU's own engine for batches and served from the CPU. Single requests are
  tuned first now, and batches start from their verified plan.
- **No client waits for the GPU to get ready:** the scheduler runs hidden requests for every batch size before it accepts the first one, and
  the kernels it chose are stored for the next start. Before, the first request of every start waited more than a second.
- **CUDA kernels for 2 to 64 rows** (few requests, short prompts, guesses): integer dot products for up to 16 rows and int8 tensor cores for
  16 to 64. Short kernels are timed inside a graph on a warm GPU, because the time of a launch hid the differences between them.
- `drex_cli --mode report`: one command that measures a machine, all its device modes and, with `--llama-bin`, llama.cpp in turns, and
  writes `report.json` without names or folders. `python -m python.benchmarks next` turns all reports into a win matrix and a worklist.
- Test programs: `--filter` takes several names, `--shard k/n` splits a suite into parts that run at the same time.
- **Tile kernels** (`drex/kernels/cpu/tile`): prompts and batches of 32 or more rows run on AMX BF16 or AVX-512 tiles
  for every weight format, chosen at run time. Last bits differ from the row kernels, see the folder README.
- **AVX2 and AVX-VNNI kernels**: laptops without AVX-512 get the same treatment. F32, F16, BF16 and attention use a 6x32 FMA
  kernel; quantized weights use integer panels decoded on the fly. Chosen at run time, so Windows (MSVC) builds use VNNI too.
- **Prompt attention** runs as two matrix products on the same tile kernels, for contiguous, paged and quantized KV.
- **Decode of quantized weights** prefetches the next row group: 45-80% more throughput on weights in DRAM (4-core Xeon),
  same results.
- **Thread choice for prompts**: tuning measures how many threads prompts should use (all cores, fast cores only, ...) and stores it
  with the strategy. Generation also tries the fast cores alone. A choice made while other programs were busy is checked again.
  Stored strategies from older versions are measured again, because the kernels changed.
- **Ready before the first request**: loading a model now chooses the weight layout of each format by measuring, packs with every
  thread, reads the rest of the file and runs one hidden request. No request packs or uploads weights any more (except when a
  CPU/GPU split moves). The CPU path no longer takes a lock to find packed weights. `DREX_PREPARE=off` restores the old behaviour.
- **Compact panels for Q4_K, Q5_K and Q6_K**: the same bits as the file, about 3% larger, in the order the kernels read them.
  Used where measured faster. The file pages they replace are given back.
- **AVX-512 VNNI prompts**: CPUs with AVX-512 but no AMX use integers for quantized weights instead of floats.
- **Faster prompts**: the prompt drivers keep a piece of the prompt in each core's cache while they work through all the weights, and
  cut wide layers along their columns. Quantized weights are decoded 30% faster for AMX, and the integer kernels read
  interleaved activations.
- **One folder for every x86-64 CPU** (`scripts/build/build.sh portable`, `-DDREX_PORTABLE=ON`): the engine once per CPU level, from AVX2 to
  AMX, and starters that load the right one. `drex_lib` works the same way, so C and Python programs need no change.
- `libnuma` is no longer needed: NUMA placement uses the system calls directly.
- Stored tuning results also depend on the instruction set the engine was compiled for, so they are measured again once.
- **Fixed:** builds with Microsoft's compiler read the UTF-8 sources in the Windows code page. The `deepseek-llm` tokenizer lost most of its
  letters that way. CI now builds and tests on Windows.
- **Speculative decoding decides for itself** how many guesses to check, from measured step costs and hit rates, and stops when they do not
  pay off. On by default on the CPU, in `generate` and `drex_serve` (`--no-speculative`, `DREX_SPECULATE=off`). `draft_k` is now an upper
  limit, 0 by default. A draft model says how sure it is and is skipped when reading a long prompt costs more than it brings.
- **Fixed:** speculative decoding ignored repeat, presence and frequency penalties and used other random numbers than plain decoding.
- **Fixed:** F16 tokens could differ in the last bits with other requests running, with guesses, or with another number of threads.
  Batches of F16 requests are also faster without AVX-512.
- **Serving on the CPU** (`drex_serve`): a long prompt is computed in pieces between the tokens of running requests, so it no longer
  freezes them for seconds. Repeated prompt beginnings are computed once (prefix cache). When the cache is full, a request is
  paused and finished later; before, running requests were cut off with finish reason `length`. An answer no longer depends on
  which other requests are running.
- `drex_servebench`: load generator for the scheduler (clients or random arrivals), without HTTP.
- **Fixed:** sampled requests in a batch could share penalties and random numbers when they shared cache blocks.
- **Fixed:** on Linux, the connection threads of `drex_serve` were all tied to the core of the engine's busiest thread.
- `forward_paged_batch` takes an optional `ServedSequence` per sequence, which holds its sampling state.
- **Short prompts, decode batches and speculative checks** with Q8_0 and Q4_0 weights: both formats now have compact panels,
  exactly the size of the file. The CPU kernels run 4 to 16 rows 3 to 5 times faster, with the bits of a single row.
- **Short prompts from weights that are not packed** (F16, BF16, F32, other quantized formats) use the prompt kernels from 6 to 12
  tokens on instead of 32. A prompt still gives the same tokens alone, in a batch and with speculative decoding.
- **Fixed:** packed Q6_K was slower than the file layout for long prompts on AVX2.
- `DREX_TILE_KERNEL=avx2_...` now also limits the kernels for packed weights. Before, a run limited to AVX2 still used
  AVX-512 for packed K-quants.
- **One-token attention** reads keys and values once for all heads that share them: 1.3 to 2.5 times faster on AVX-512 and AVX2
  for models with shared heads, so generation slows down less as the context grows. A single request, a batch and a paged cache
  now give the same bits here.
- **Fixed:** very peaked attention could produce denormal numbers, which AVX processors handle slowly. They are now zero.
- `drex_cli --mode bench` reports the first request, the time until ready and the memory used, instead of hiding a warm-up.
- **True ceilings**: `drex/profiler/probes` measures instruction and memory peaks with bare loops, and `drex_kbench`
  reports each CPU kernel as a percentage of them. It also runs without probes (MSVC) and can pretend to be an older CPU
  (`--isa`).
- **Fixed:** requests served in one batch all used the sampling settings of the first request. Each request now has
  its own settings and its own random generator. `forward_paged_batch` takes one `SamplingParams` per sequence.
- **Fixed:** the paged path counted every sampled token twice in the repeat-penalty window.
- **Fixed:** 16-wide `BF16_VNNI2` weights on AVX2 builds gave different bits for one row than for a batch.
- **Fixed:** with tied scores, greedy decoding could return a different token from run to run on several threads. The lowest
  index now always wins.
- **Fixed:** `drex_cli --mode bench` ignored `--tokens`.
- **Docs:** removed claims about AMX-INT8, `smmla` and `bfmmla` kernels, which did not exist.

## v5.0.0: pipeline-stage layout (2026-12)

A clean-up and restructuring release. **The engine's behaviour and performance are unchanged.** Files were
moved and renamed. Include paths, build scripts, tests and docs were updated to match. No kernel, planner
or model logic changed. The C ABI only gains one function. Versioned as a major release because every
include path and script path changed.

### Verified unchanged

- Built from the same frozen hardware profile and generated headers before and after the move. The
  `drex_static` disassembly is identical function by function, and its symbols and sizes match. The one
  new symbol is `drex_version`.
- Logits and greedy tokens from the synthetic models are bit-identical to the pre-move build for every
  dtype at batch sizes 1 and 3.
- Every pre-v5 test case still runs. The two legacy monolithic suites were split into self-registering
  cases in the stage suites, and the assertion count went up.

### Layout

Source files are grouped by pipeline stage, **profiler → tuner → planner → models → kernels → execution**,
with headers and sources side by side. Every folder has a README covering its role, files, dependencies
and how to extend it. `tests/` mirrors `drex/`. See [docs/architecture.md](docs/architecture.md).

| Before (v4.x) | Now (v5.0) |
|---|---|
| `include/drex/core/{types,status,parallel,numa_mem,weight_format}.hpp`, `src/parallel.cpp`, `include/drex/loader/{mmap_file,json_lite,json_write}.hpp` | `drex/common/` |
| `include/drex/core/{hw_profile,compiled_config,roofline,profile_records,workload}.hpp`, `src/hw_profile.cpp` | `drex/profiler/` |
| `include/drex/core/hw_autotuner.hpp`, `hw_autotuner_v6.hpp`, `hw_autotuner_v7.hpp` | `drex/tuner/autotuner.hpp`, `autotuner_stages.hpp`, `autotuner_rooflines.hpp` |
| `include/drex/core/strategy*.hpp`, `include/drex/runtime/strategy_*`, `src/strategy_*.cpp` | `drex/tuner/` |
| `include/drex/core/planner.hpp`, `include/drex/hal/{hetero_planner,online_calibrator,backend_select}.hpp` | `drex/planner/` |
| `include/drex/loader/{gguf,safetensors,image_io}.hpp` | `drex/loader/` |
| `include/drex/loader/{bpe_tokenizer,pretokenizer,unicode_tables}.hpp` | `drex/loader/tokenizer/` |
| `include/drex/models/qwen2.hpp`, `src/models/qwen2.cpp` (the universal decoder) | `drex/models/decoder.hpp`, `decoder.cpp` (class names unchanged) |
| `include/drex/models/{model_base,qwen_image}.hpp`, `src/models/qwen_image.cpp`, `include/drex/components/model_config.hpp` | `drex/models/` |
| `include/drex/components/*` (all other layers) | `drex/models/layers/` |
| `include/drex/core/{kernels,gemm,microkernels,pack_b,quant_weights,amx_kernels,simd_ops,…}.hpp` | `drex/kernels/cpu/` |
| `src/backends/{cuda,rocm,opencl,vulkan,metal}/` (Vulkan shaders included) | `drex/kernels/gpu/{cuda,rocm,opencl,vulkan,metal}/` |
| `src/backends/npu/{qnn_htp,directml,openvino,hailo}_backend.cpp` | `drex/kernels/npu/{qnn_htp,directml,openvino,hailo}/` |
| `include/drex/hal/{backend,device,buffer,resident_engine}.hpp`, `include/drex/core/kernel_search.hpp`, `src/backends/backend_registry.cpp` | `drex/hal/` |
| `include/drex/runtime/{runtime,continuous_scheduler,paged_kv_cache,perf_monitor}.hpp`, `c_api.h`, `src/runtime.cpp`, `include/drex/hal/{dispatcher,npu_cache}.hpp` | `drex/execution/` |
| — | `drex/version.hpp` (`DREX_VERSION_STRING`) |
| root CMake ISA logic and source list | `cmake/DrexIsa.cmake`, `cmake/DrexSources.cmake` (the source list is shared with the Android build) |

`#include "drex/<stage>/<file>"` resolves from the repository root. Namespaces (`drex`, `drex::hal`,
`drex::strategy`, …) did not change.

### Tests

| Before | Now |
|---|---|
| `tests/test_drex_v3.cpp` (`test_drex_core`, 25 blocks in one `main`) | `DREX_TEST` cases in `tests/kernels/cpu`, `tests/models`, `tests/loader`, `tests/common`, … |
| `tests/test_drex_v4_hetero.cpp` (`test_drex_hetero`) | `DREX_TEST` cases in `tests/planner`, `tests/hal`, `tests/execution`, … |
| `tests/core/`, `tests/hardware/`, `tests/hardware/test_v6_profile.cpp` | `tests/<stage>/`, `tests/profiler/test_profile.cpp` |
| `tests/common/drex_test.hpp` | `tests/framework/drex_test.hpp` |
| `tests/run_all.py`, `tests/test_python_shared.py`, `tests/models/test_models_e2e.py` | `python/tests/run_all.py`, `python/tests/test_shared_lib.py`, `python/models/validate.py` |
| one binary per area | `build/tests/<stage>/drex_test_<stage>`; `ctest -L <stage>` runs one stage |

### Python

| Before | Now |
|---|---|
| `python/drex.py` | `python/drex/__init__.py` (`from python.drex import …` still works) |
| `scripts/drex_io_helper.py` | `python/drex/io_helper.py` |
| `scripts/synth_models.py`, `scripts/quantize_to_gguf.py`, `tests/models/*` | `python/models/` |
| `scripts/bench_vs_llamacpp.py`, `scripts/bench_vs_vllm.py`, `scripts/bench_models.py` | `python/benchmarks/` (`python -m python.benchmarks run\|render\|import-legacy`; `smoke.py`) |
| `scripts/{check,recheck,report}_profiled_routes.py` | `python/benchmarks/cuda_routes/` |

The new benchmark harness takes any grid of `--input-sizes`, `--output-sizes` and `--batch-sizes`.
Workloads are named `ppP`, `tgN`, `pgP,N` and `…@bB`. It runs dreX, llama.cpp (`llama-bench`, or
`llama-batched-bench` for B > 1) and vLLM, writes `results.json` (schema `drex-bench/1`) and renders a
LaTeX/PDF report. `import-legacy` re-renders pre-v5 report JSON.

### Scripts

| Before | Now |
|---|---|
| root `machine_setup.{sh,bat}` | `scripts/setup/` |
| root `profile`, `build`, `build_lib`, `build-android` (`.sh`/`.bat`) | `scripts/build/` (`build-android` → `build_android`) |
| root `bench.{sh,bat}`, `bench_vs_llamacpp.bat`, `chat_linux.sh`, `chat_win.bat` | `scripts/run/{bench,chat,serve,test}.{sh,bat}` |
| `scripts/win_env.bat`, `persist_win_env.ps1`, `install_qnn_libs.bat` | `scripts/setup/windows/` |
| `scripts/compile_vulkan_shaders.py`, `gen_iq_grids.py`, `gen_unicode_tables.py` | `scripts/codegen/` |
| `scripts/hailo_export_linear_hef.py` | `scripts/tools/` |
| duplicated compiler/ninja/build-dir logic in every script | `scripts/lib/common.{sh,bat}` |

New: `scripts/tools/check_repo.py`, which CI runs. It checks that every folder has a README, that every
relative link and anchor resolves, that no pre-v5 path is referenced, that stage-to-stage includes stay
within `scripts/tools/layering.json`, and that `docs/guide.md` is up to date.
`scripts/tools/build_guide.py` generates `docs/guide.md`.

### Benchmarks

Benchmark output moved out of the repository root into `benchmarks/`:

| Before | Now |
|---|---|
| `benchmark_report.pdf`, `benchmark_report_llama32_1b_f16.*`, `benchmark_report_gemma3_1b_q8.*` | `benchmarks/reports/2026-12-19_i7-1165g7_vs_llamacpp/` |
| `benchmark_report_vs_vllm.{pdf,json}` | `benchmarks/reports/a100_vs_vllm/report.*` |
| `docs/profile_guided_engine.md`, `docs/profiled_cuda_*` | `benchmarks/reports/rtx5050_profile_guided/` |
| — | `benchmarks/reports/2026-12-21_i7-13700hx_rtx5050_vs_llamacpp/` (new: RTX 5050 laptop vs llama.cpp CUDA/Vulkan, 45/45 ahead; supersedes the route-selection sweep's throughput numbers) |
| `drex_hw_profile.json`, `drex_A100_profile.json` (committed) | `benchmarks/profiles/i7-1165g7.json`, `a100.json` (a freshly probed `drex_hw_profile.json` at the root is ignored by git) |

### Documentation

The 15 `BOOK_*.md` files, the 8 numbered manuals and the hand-maintained `guide.md` repeated each other.
They were merged into one tree; content was merged, not dropped:

| Before | Now |
|---|---|
| `00_INDEX.md` | `docs/README.md` |
| `01_PRIMER_AI_AND_CPP.md`, `BOOK_01_THEORY.md` | `docs/theory.md` |
| `02_ARCHITECTURE.md`, `BOOK_02_END_TO_END_FLOW.md` | `docs/architecture.md` |
| `03_KERNELS_AND_QUANTIZATION.md`, `BOOK_05_KERNELS.md` | `drex/kernels/*/README.md` |
| `04_RUNTIME_THREADING_PROFILING.md`, `BOOK_04_HARDWARE_PROFILING.md`, `BOOK_07_PARALLELIZATION.md` | `drex/profiler`, `drex/tuner`, `drex/planner`, `drex/common` READMEs |
| `BOOK_03_IMPLEMENTATION.md`, `BOOK_08_LOADERS_APIS_RUNTIME.md` | `drex/models`, `drex/models/layers`, `drex/loader`, `drex/execution` READMEs; `docs/reference/` |
| `05_BUILD_RUN_TEST.md`, `BOOK_10_SETUP_BUILD_AND_RUN.md` | `docs/getting-started.md`, `docs/building.md`, `docs/testing.md` |
| `06_ANDROID_APP.md` | `docs/android.md` |
| `07_EXTENDING.md`, `BOOK_09_EXTENDING_AND_STANDARDS.md` | `docs/extending/` (one step-by-step page per extension type) |
| `08_GLOSSARY_TROUBLESHOOTING.md` | `docs/troubleshooting.md` |
| `BOOK_06`, `BOOK_11`, `BOOK_12`, `BOOK_13` | `docs/platforms.md`, `docs/heterogeneous-execution.md`, `docs/memory-layouts.md`, `docs/reference/models-formats-hardware.md` |
| `BOOK_14`, `BOOK_15` | `docs/case-studies/` |
| `tests/TEST_REPORT.md` | `docs/testing.md#test-report-2026-12-14` |
| `docs/guide.md` (hand-written) | `docs/guide.md` (generated) |

New pages: `docs/benchmarking.md`, `docs/reference/{cli,environment,c-api,python-sdk}.md`. Facts were
re-checked against the code, including paths, the schema version, environment variables and API
signatures.

### Added

- `drex_version()` in the C ABI, `python.drex.library_version()`, and `DREX_VERSION_STRING`. The CLI
  banners use it in place of the hard-coded "DREX v4.0".
- CI (`.github/workflows/ci.yml`): GCC and Clang builds, ctest by label, the Python tests, repository
  checks, script syntax checks and an aarch64 cross build.
- `.editorconfig`, `.clang-format` (for new code; existing code was not reformatted) and a pull request
  template.

### Removed

- Committed build output: `android/.gradle/`, `android/app/.cxx/`, and `android/local.properties`, which
  held a machine-specific SDK path.
- Root-level wrapper scripts and benchmark files, all moved as listed above.

### Roadmap

Not part of this release, because each item changes logic:

- Stricter layering: split `quant_weights.hpp` into the format and the kernels, and forward-declare HAL
  types, so kernels no longer include the planner and models no longer include execution.
- Split the large GPU backends (CUDA, ROCm, OpenCL, Vulkan) into backend glue plus kernel files. This
  needs GPU hardware to verify.
- A table-driven model-architecture registry and self-registering backends.
- A batched-throughput campaign (continuous batching vs vLLM and the llama.cpp server) with the new
  harness.
- ASan/UBSan and loader fuzzing (GGUF, safetensors, tokenizer) in CI; a pip-installable SDK.
