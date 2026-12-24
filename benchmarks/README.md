# benchmarks: recorded results

Results only. The code that produces them is [`python/benchmarks`](../python/benchmarks/README.md), and
`scripts/run/bench.sh` (or `.bat`) is the entry point.

```
profiles/   hardware profiles (drex_probe output) of the machines the reports were measured on
reports/    one folder per campaign: <date>_<machine>_<what>/ with results.json, report.tex, report.pdf
```

## Campaigns

| Folder | Machine | Comparison | Notes |
|---|---|---|---|
| [`reports/2026-12-25_i7-13700hx_rtx5050_all_modes/`](reports/2026-12-25_i7-13700hx_rtx5050_all_modes/README.md) | i7-13700HX + RTX 5050 Laptop (8 GB) | dreX `cpu`, `gpu`, `all` vs llama.cpp b13333 (CPU, CUDA) | Same three models. Prompts, generation and serving with 1, 4 and 8 clients: 88 of 99 cases ahead, 11 ties, no loss. |
| [`reports/2026-12-19_i7-1165g7_vs_llamacpp/`](reports/2026-12-19_i7-1165g7_vs_llamacpp/) | Intel i7-1165G7 laptop (AVX-512, Iris Xe) | dreX (CPU, GPU, CPU+GPU) vs llama.cpp b13333 (CPU, Vulkan) | Qwen2.5-0.5B Q4_0, Llama-3.2-1B F16, Gemma-3-1B Q8_0. Batch size 1. Recorded with the pre-v5 script; `python -m python.benchmarks import-legacy <file>.json` re-renders the JSON ones in the current report layout. |
| [`reports/a100_vs_vllm/`](reports/a100_vs_vllm/) | NVIDIA A100-SXM4-80GB | dreX CUDA (tuned, untuned) vs vLLM 0.19.1 | Qwen2.5-1.5B BF16, Phi-4-mini Q8_0, Llama-3.2-3B Q4_K_M. Batch size 1. |
| [`reports/2026-12-21_i7-13700hx_rtx5050_vs_llamacpp/`](reports/2026-12-21_i7-13700hx_rtx5050_vs_llamacpp/README.md) | i7-13700HX + RTX 5050 Laptop (8 GB) | dreX `--hw all` vs llama.cpp (CUDA, Vulkan) | Qwen2.5-0.5B Q4_0, Gemma-3-1B Q8_0, Llama-3.2-1B F16. Batch size 1. 45/45 ahead by mean. |
| [`reports/rtx5050_profile_guided/`](reports/rtx5050_profile_guided/README.md) | RTX 5050 laptop | dreX GPU routes (CUDA, Vulkan, OpenCL, hybrid) | Earlier route-selection study behind the profile-guided GPU planner; predates the CUDA kernels in the 2026-12-21 campaign, which supersedes its throughput numbers. |

The matching hardware profiles are `profiles/i7-1165g7.json` and `profiles/a100.json`.
`tests/tuner/test_strategy.cpp` reads both, plus the A100 report, to check that the tuner reproduces the
recorded decisions.

**Batching:** the engine supports batched decode, continuous batching and paged KV, and the harness
measures batch sizes greater than 1 (`--batch-sizes 1,4,8`). The 2026-12-25 report has the first numbers for several clients.

**Win matrix:** `win_matrix.json` holds every recorded case with the best rival and the best single-device mode. It is written by
`python -m python.benchmarks next`, which also ranks what to improve.

## Adding a campaign

```bash
scripts/run/bench.sh --model models/<m>.gguf --engines drex,llamacpp \
    --input-sizes 128,512,2k --output-sizes 128 --batch-sizes 1,4,8 --cooldown 5
```

That writes `reports/<date>_<host>_<model>/results.json`, `report.tex` and `report.pdf`. Commit that folder,
copy the machine's `drex_hw_profile.json` into `profiles/<machine>.json`, and add a row to the table above.
