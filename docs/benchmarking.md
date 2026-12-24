# Benchmarking

One harness measures DREX and the engines it is compared with on the same model and the same workloads.
It writes a versioned JSON file and a LaTeX report compiled to PDF.

| What | Where |
|---|---|
| harness code, CLI flags, engines, report template | [python/benchmarks/](../python/benchmarks/README.md) |
| recorded campaigns and the machine profiles they ran on | [benchmarks/](../benchmarks/README.md) |
| entry point with the repository's build and profile paths | `scripts/run/bench.sh` / `scripts\run\bench.bat` |

## Choosing the workload

```bash
scripts/run/bench.sh --model models/qwen2.5-0.5b-instruct-q4_0.gguf --engines drex,llamacpp \
    --input-sizes 128,512,2k,8k --output-sizes 128 --batch-sizes 1,4,8 --reps 3 --warmups 2 --cooldown 5
```

* `--input-sizes` (prompt lengths P), `--output-sizes` (generated lengths N) and `--batch-sizes` (B)
  span the grid. Each combination gives `ppP` (prefill), `tgN` (decode) and `pgP,N` (prefill + decode),
  with `@bB` appended when B > 1. `--kinds` restricts the kinds.
* `--engines drex,llamacpp,vllm`; `--drex-modes cpu,gpu,all` and `--drex-dtypes auto,q8_0` multiply the
  dreX configurations. `--deep` lets the strategy search finish before measuring.
* `--model synthetic:<family>` uses a generated checkpoint when no model file is at hand (dreX only).

Output: `benchmarks/reports/<date>_<host>_<model>/results.json`, `report.tex`, `report.pdf`.
`python -m python.benchmarks render <results.json>` rebuilds the report after a template change;
`import-legacy` converts the pre-v5 report JSON files.

A quick per-model smoke run over every synthetic family, dtype and batch size (no report):
`scripts/run/bench.sh --smoke all`.

## One command for a machine

```bash
drex_cli --mode report --model <file.gguf> --llama-bin <folder of llama.cpp programs>
python -m python.benchmarks next --reports <folder with the reports>
```

The first command needs no Python. It measures the machine, prompts, generation and serving for `cpu`, `gpu` and `all`, and runs
llama.cpp in turns with dreX, so heat meets both alike. Before that it measures which thread counts and which attention mode llama.cpp is
fastest with on this CPU, for prompts and generation apart, and uses those. `report.json` names the CPU, the GPUs and the model, and holds no user name or
folder. The second one reads every report, updates `benchmarks/win_matrix.json` and ranks what to improve next. A case where dreX loses,
to another engine or to one of its own single-device modes, comes before making a win larger; a difference inside the spread is a tie.

## Rules for fair numbers

* Close other applications and run probes, builds and benchmarks one at a time.
* Laptops and phones: plugged in, the same power mode, `--cooldown` between workloads.
* Profile the machine first (`scripts/build/profile`) and let the per-model strategy settle; the harness
  restarts the dreX runtime until the stored strategy stops changing, so no timed run includes tuning.
* Greedy decoding and identical token prompts for every engine; warm-up runs are untimed for every engine.
* At least 3 timed runs; the report shows mean ± standard deviation from every sample.

## Published results

| Campaign | Result |
|---|---|
| i7-13700HX + RTX 5050 laptop vs llama.cpp b13333, CPU and CUDA, 1 to 8 clients | dreX ahead in 88 of 99 cases, 11 ties, no loss, over the modes `cpu`, `gpu` and `all` for Qwen2.5-0.5B Q4_0, Gemma-3-1B Q8_0 and Llama-3.2-1B F16 ([report](../benchmarks/reports/2026-12-25_i7-13700hx_rtx5050_all_modes/README.md)) |
| i7-1165G7 laptop (4 cores, AVX-512 VNNI, Iris Xe) vs llama.cpp b13333 CPU and Vulkan, B = 1 | dreX `--hw all` ahead on all 15 workloads (pp128–pp8192, tg128, pg*,128) for each of Qwen2.5-0.5B Q4_0, Llama-3.2-1B F16 and Gemma-3-1B Q8_0; 1.03–2.32× vs the faster llama.cpp backend per workload |
| A100-SXM4-80GB vs vLLM 0.19.1, B = 1 | 45 of 45 workloads ahead across Qwen2.5-1.5B BF16, Phi-4-mini Q8_0 and Llama-3.2-3B Q4_K_M; decode `tg128` 1.55–1.70× |
| i7-13700HX + RTX 5050 Laptop (8 GB) vs llama.cpp CUDA and Vulkan, B = 1 | dreX `--hw all` ahead on all 15 workloads for each of Qwen2.5-0.5B Q4_0, Gemma-3-1B Q8_0 and Llama-3.2-1B F16 (45/45); 1.02–1.65× vs the faster llama.cpp backend; Llama F16 decode margins are narrow (1.02–1.07×) |

Full tables, conditions and PDFs: [benchmarks/](../benchmarks/README.md). Engineering write-ups:
[case-studies/roofline-vs-llamacpp.md](case-studies/roofline-vs-llamacpp.md) and
[case-studies/cuda-engine-vs-vllm.md](case-studies/cuda-engine-vs-vllm.md).

**Text under load.** On the CPU an answer does not depend on the other requests, on guesses or on the number of threads. On a GPU another
number of rows takes another kernel, whose last bits differ. Close calls between two words can then go the other way under load, as in
llama.cpp. The same request alone gives the same answer every time.

**Batching.** Batched decode (`prefill_batch`/`decode_batch`), continuous batching (`drex_serve`) and the
paged KV cache are implemented and tested for exactness (batched decode equals single-sequence decode token
for token). `drex_servebench` measures continuous batching under load; the harness measures batched decode with
`--batch-sizes`.
