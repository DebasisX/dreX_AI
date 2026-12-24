# drex/tuner: probe sweeps and per-model strategies (stage 2)

**Pipeline role:** two kinds of tuning. At probe time, `autotuner*.hpp` are the sweeps `drex_probe` runs to fill
the hardware profile. At model load, the strategy search measures the loaded model and picks where prefill,
decode and the LM head run and which kernel each weight shape uses, then stores that plan.

| File | Contents |
|---|---|
| `autotuner.hpp` | probe sweeps: GEMM tiles, unroll, cache blocking, P/E ratio, cold-DRAM GEMV, packing, accelerators |
| `autotuner_stages.hpp` | schema v6 stages: thread pool, per-dtype CPU kernel policies, attention, deep accelerator, contention |
| `autotuner_rooflines.hpp` | schema v7 stages: physical devices and measured ceilings |
| `strategy.hpp` | strategy records: placement, kernels, threads, measurements, validation state |
| `joint_tuner.hpp` | joint kernel search per weight shape; screened LM head candidate |
| `strategy_optimizer.hpp` | candidate placements per device/API, memory checks |
| `promotion.hpp` | promotion rules (paired measurements, confidence interval) |
| `strategy_manager.hpp/.cpp` | the tuning cycle at load: budget, provisional → validated, drift detection |
| `strategy_store.hpp/.cpp` | on-disk strategy cache (`DREX_CACHE_DIR`) |

**Inputs:** hardware profile, loaded model, `--tune` mode. **Outputs:** profile fields (probe time); a stored,
validated strategy per (model, machine) (load time). **Depends on:** common, profiler, planner, kernels/cpu,
hal, models (shapes), execution (measures real runs). **Used by:** `tools/drex_probe`, `DrexRuntime::load_model`,
`drex_serve` (batched strategies).

**Extend:** a new tunable kernel parameter needs a policy field (`drex/profiler/hw_profile.hpp`), a sweep here and
a planner read; a new placement kind needs a candidate in `strategy_optimizer.hpp`. Keep today's value as the
default so unprobed machines behave the same. **Tests:** [`tests/tuner/`](../../tests/tuner/) (records and
promotion, kernel search and screened LM head, full cycle on a simulated model, archived A100/i7 profiles).

## Thread choice

The number of threads is measured on the model's own operators when a model is tuned, never taken from the core count alone.

| Work | Limited by | Setting | Candidates |
|---|---|---|---|
| one token (`StrategyPlan::token_threads`) | memory | `RuntimePlanner::set_token_threads` | all, all but one, 3/4, half, 3/8, a quarter; the fast cores, all but one, 3/4 and half of them, fast + half of the slow ones; 0 = every core |
| one operator of a token (`gemv_threads` per weight shape), only when no team above was faster | memory | `ShapeKernel::policy` | half, 3/4, all but one, all, fast cores, fast + half of the slow cores |
| prompts and large batches (`StrategyPlan::prompt_threads`) | arithmetic | `RuntimePlanner::set_prompt_threads` | the same; 0 = every core |

Teams are compared in paired samples, and the whole plan must then win against the default end to end. The team for one token is judged
on whole layers in the order a token reads them, about 20 ms per sample: a few fast cores saturate the memory, and the gain of 5 to 10%
disappears in the noise when single operators are timed. On an i7-13700HX, 6 to 8 of 16 cores generate fastest.
A plan that leaves cores out may have been measured while another program used them. Each start with such a plan therefore spends
up to half a second comparing it with all cores, and reopens the comparison when all cores are clearly faster
(`idle_cores_would_help`). `drex_kbench --only threads` prints the scaling of a machine.

## Execution Strategies (`drex/tuner/strategy*.hpp`, `drex/tuner/strategy_manager.cpp`)

The profile describes the machine. A **strategy** is the plan for one model on that machine: where prefill and decode run, where the LM head runs, which kernel each weight-matrix shape uses, and how many threads. DREX finds it by measuring the loaded model, stores it, and reuses it.

### Modes

| `--tune` | Effect |
|---|---|
| `auto` *(default)* | Apply the stored strategy. If there is none, or it is not validated yet, measure for up to 10 s after loading |
| `quick` | Measure now within the same 10 s budget |
| `deep` | Search without the startup budget (900 s by default). Can be cancelled, and continues where it stopped |
| `verify` | Compare the stored strategy with the default, without changing anything |
| `off` | Automatic placement and profile kernels only |

```bash
drex_cli --model model.gguf --show-strategy                    # what was selected and how well it is proven
drex_cli --model model.gguf --tune deep --strategy-report r.json
```

| Where | How |
|---|---|
| `drex_cli`, `drex_serve` | `--tune`, `--tune-budget <s>`, `--strategy-cache <dir>`; `/tune <mode>` in the interactive chat; `drex_strategy_*` lines in the server's `/metrics` |
| Python | `tune=`, `startup_budget_s=`, `cache_dir=` when creating the runtime, then `tune()`, `cancel_tuning()`, `strategy_summary()`, `strategy_report()` |
| C ABI | `drex_set_tune_options`, `drex_tune`, `drex_cancel_tuning`, `drex_get_strategy_summary`, `drex_get_strategy_report` |
| Environment | `DREX_TUNE` (mode), `DREX_CACHE_DIR` (default: `%LOCALAPPDATA%\drex`, `$XDG_CACHE_HOME/drex` or `~/.cache/drex`) |

### How a strategy wins

1. **Workload.** The model reports its weight-matrix shapes, formats and how often each runs per token.
2. **Kernels.** For each shape, rows per kernel, K-unroll, prefetch, activation format and threads are searched together, because they interact. The current kernel always reaches the final comparison. A shape keeps even a small gain (from 0.5 %), and all changes are then judged together as one candidate under the rules in step 5.
3. **Placements.** CPU only, accelerator resident and accelerator prefill + CPU decode are generated for each device and API. Those that cannot run at the requested precision or do not fit in memory, including the RAM needed while weights are uploaded, are dropped with a recorded reason.
4. **Comparison.** Candidates run on the real model with a fixed synthetic prompt. Plans that share a prefill decode the same sequence in short alternating blocks, so temperature and background load affect both equally. A candidate whose tokens differ from the reference run is rejected.
5. **Promotion.** A challenger replaces the current plan only with a median gain of at least 2 % (TTFT and inter-token latency weighted equally), at most 5 % regression in TTFT, median or p95 inter-token latency, at least five pairs in two windows, a gain in every window, and a 95 % confidence interval above zero. Otherwise the current plan stays.

With an empty cache, the fastest correct candidate is used at once and marked **provisional**. Later starts add measurements until it is **validated**, and from then on a start measures nothing. A changed driver, OS or kernel version triggers a new comparison; the old strategy stays a candidate.

During generation nothing is searched or read from disk. The runtime only records latencies. If the median is more than 10 % slower over three windows in a row, the strategy is marked for comparison at the next start, and it stays active until then.

### Screened LM head

Decode speed is limited by memory bandwidth, so the LM head can only get faster by reading fewer bytes. It is 30 to 40% of what a small quantized model reads per token. For greedy decoding on the CPU, the tuner can add a 5-bit copy of the LM head (`drex/kernels/cpu/head_screen.hpp`):

1. The copy gives every token an approximate score and a proven upper limit for its error.
2. Tokens that cannot reach the best score even with that error are ruled out.
3. The remaining tokens, some 10 of 150,000 on text, are evaluated with the original weights and the kernel of the full pass. If too many remain, the full pass runs instead.

The result is always the token of the full pass. It works for F16, F32, Q8_0 and Q6_K heads; the copy takes 0.7 bytes per weight of extra RAM (182 MB for Llama-3.2-1B, 211 MB for Gemma-3-1B). It is a tuning candidate like any other, so it is only used where it was measured to be faster. It is timed on the hidden states of a few generated tokens, because they decide how many rows remain. Sampling, penalties and other weight formats use the full LM head. The strategy summary shows `screened LM head` when it is active.

### Reading the roofline report

`--strategy-report` and the benchmark PDF list three times for each phase:

- **Ceiling**: the time at the profile's peak compute and bandwidth. Nothing should be faster.
- **Predicted**: the time at sustained rates plus launch overhead.
- **Achieved**: the measured time.

Efficiency is ceiling divided by achieved. It is not capped: more than 100 % means the profile's ceiling is too low, and the report marks it.

The profile's `ceilings` also hold KV reads at 128 to 8192 context tokens (`kv_read`) and the transfer, KV export, launch and sync costs of every accelerator (`kind` = `transfer`). The strategy report's `live` object has the medians of the latest complete window of real requests and the share of operators that ran on the GPU.

### Batched serving

`drex_serve` tunes batches as a workload of their own (`TuneOptions::server_batch`, set from `--max-batch`), stored under a separate key. A trial admits up to four sequences together into a paged KV pool, with the hinted prompt length shared out between them, and measures the batched prefill and 12 decode steps. The candidates are CPU only, operators shared with the GPU, and a resident engine where the backend has a paged KV cache (CUDA). CPU only is measured first because it needs no upload. A candidate that cannot finish one trial in the budget is ruled out for automatic tuning; `deep` still measures it.

The batch stage runs first and shares the startup budget with the text stage. When it uses more than 70 % of the budget, single requests are tuned at the next start. A batch of one uses the single-token kernels found by the text stage. `/metrics` reports the result as `drex_server_strategy_*`, and the strategy report has a `server` section. `verify` does not measure batches.

### What is not covered yet

Strategies are tuned for single text requests and for batched serving. Speculative decoding uses the strategy of its main model without measuring latency per accepted token. Requests with images use the text strategy. Image generation keeps the v6 behaviour. Drift detection watches single requests only, not batches.

---
