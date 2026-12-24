# python/benchmarks: benchmark harness and LaTeX/PDF reports

**Pipeline role:** measurement on top of the whole runtime. Nothing in the engine depends on this folder.
It drives the shared library (`drex_lib`) through the Python SDK (`python/drex`) and runs competitor
engines on the same model and workloads. Results go to `benchmarks/reports/<campaign>/`.

```
python -m python.benchmarks run --model <model> --engines drex,llamacpp --input-sizes ... --output-sizes ... --batch-sizes ...
        │
        ├─ workloads.py     grid of input × output × batch sizes  →  pp / tg / pg workloads
        ├─ engines/*.py     one Engine per configuration (dreX per hardware mode × dtype, llama.cpp CPU/GPU, vLLM)
        ├─ results.py       results.json (schema "drex-bench/1"): machine, model, config, samples, mean ± std
        └─ report/          latex.py → report.tex  →  compile.py → report.pdf  (tectonic or TeX Live)
```

## Quick start

```bash
# build the shared library first (scripts/build/build_lib.sh), then:
python -m python.benchmarks run --model models/qwen2.5-0.5b-instruct-q4_0.gguf \
    --engines drex,llamacpp --input-sizes 128,512,2k --output-sizes 128 --batch-sizes 1,4,8

# no model at hand: a generated synthetic checkpoint (dreX only)
python -m python.benchmarks run --model synthetic:qwen2-dense-bf16 --engines drex \
    --input-sizes 16,32 --output-sizes 8 --batch-sizes 1,2

# re-render a report after editing the template or results
python -m python.benchmarks render benchmarks/reports/<campaign>/results.json

# convert a pre-v5 report JSON (bench_vs_llamacpp / bench_vs_vllm) and render it in the new layout
python -m python.benchmarks import-legacy benchmarks/reports/a100_vs_vllm/report.json --out-dir /tmp/a100
```

`scripts/run/bench.sh` (or `.bat`) wraps `run` with the repository's build and profile paths.

## Workloads

| Name | Meaning | Rate counted |
|---|---|---|
| `ppP` | prefill a P-token prompt | B·P / t |
| `tgN` | N decode steps after a 1-token prompt (the clock starts after the prompt) | B·N / t |
| `pgP,N` | prefill P, then decode until N tokens are generated | B·(P+N) / t |
| `…@bB` | the same with B independent sequences run together (batch size B > 1) | total over the batch |

`--input-sizes` sets every P, `--output-sizes` every N, `--batch-sizes` every B (sizes accept a `k`
suffix: `2k` = 2048). `--kinds pp,tg` drops the combined workloads. The names match llama-bench, so
dreX and llama.cpp rows line up.

## Engines

| `--engines` | What runs | Notes |
|---|---|---|
| `drex` | one engine per `--drex-modes` × `--drex-dtypes` (e.g. `cpu,gpu,all` × `auto,q8_0`) | B = 1 uses `prefill`/`decode_next`; B > 1 uses `prefill_batch`/`decode_batch` on a runtime sized for B. Before measuring, the runtime is restarted until the per-model strategy search has settled, so no timed run includes tuning. `--deep` runs the long search first. |
| `llamacpp` | `llama-bench` for B = 1, `llama-batched-bench` for B > 1 | Uses `--llama-bin` (folder or path), else `llama-bench` on `PATH`, else the release build for this OS/arch (`--llama-tag`, default `b13333`), downloaded into `.cache/benchmarks/llama.cpp/`. `--llama-configs auto` measures CPU plus the GPU backend the build reports. GGUF metadata that llama.cpp rejects is fixed in a cached copy (`engines/gguf_compat.py`). |
| `vllm` | `vllm.LLM.generate` with token-id prompts and `ignore_eos` | Only when `vllm` is importable. The model must be an HF directory or a GGUF that vLLM supports. |

## Protocol and fairness

* Each workload: `--warmups` untimed runs, then `--reps` timed runs. `--cooldown` seconds of idle before
  every workload of every engine keeps thermals comparable on laptops.
* Greedy decoding; deterministic synthetic prompts (`engines/base.py: prompt_tokens`), identical for every engine.
* llama.cpp's own warm-up is disabled: its warm-up runs are full runs whose samples are dropped, the same as for dreX.
* `results.json` keeps every sample, so the report shows mean ± standard deviation.
* Each engine is checkpointed to `results.json` as soon as it finishes, and a failing engine or workload is
  recorded under `errors` without stopping the campaign.

## Report

`report.tex` / `report.pdf` contain the machine, model and method; a summary of the best dreX configuration
against each competitor family (workloads won, geometric-mean and lowest speedup); per batch size a table
(best value bold, speedup column) and one bar chart per workload kind; and an appendix with the strategy
each dreX engine selected (placement, roofline efficiency).

PDF compilation uses, in order, `tectonic`, `pdflatex`, `xelatex` or `lualatex` from `PATH`, then a cached
tectonic, then a tectonic download from its GitHub release. Tectonic fetches its TeX bundle on first use.
`--no-pdf` writes only the `.tex`, which compiles anywhere.

## Files

| File | Purpose |
|---|---|
| `__main__.py` | CLI (`run`, `render`, `next`, `import-legacy`) |
| `workloads.py` | `Workload`, `build_grid`, `parse_sizes`, `parse_name` |
| `results.py` | schema, statistics, machine info |
| `engines/base.py` | `Engine` interface, `RunConfig`, warm-up/timed loop |
| `engines/drex.py`, `llamacpp.py`, `vllm.py` | engines; `gguf_compat.py` fixes GGUF metadata for llama.cpp |
| `report/latex.py`, `report/compile.py` | LaTeX template and PDF compilation |
| `next_steps.py` | `next`: reads every recorded report, updates `benchmarks/win_matrix.json`, ranks what to improve next (losses first) |
| `legacy.py` | converts the two pre-v5 report formats |
| `smoke.py` | quick per-model smoke benchmark across synthetic families, dtypes and batch sizes, including the Qwen-Image pipeline (`python -m python.benchmarks.smoke --help`) |
| `cuda_routes/` | recorded CUDA route-selection study (see `benchmarks/reports/rtx5050_profile_guided/`) |

## Extending

* **New engine:** subclass `Engine` in `engines/<name>.py`. Implement `setup` and `run_once` (tokens/s
  for one workload), or override `run_suite` when the tool measures a whole suite per process. Then
  register it in `make_engines` in `__main__.py` and give it a `family` (the report groups competitors by family).
* **New workload kind:** add it to `KINDS` and `Workload.name/tokens` in `workloads.py`, then teach each
  engine to run it.
* **Report changes:** edit `report/latex.py`, then `render` the existing `results.json` again.

**Depends on:** `python/drex` (dreX engine), `python/models/synth_models.py` (synthetic models); optionally
llama.cpp binaries, `vllm`, a TeX engine. **Tests:** the smoke command above;
`python/tests/test_next_steps.py` covers the ranking; `python/tests/test_shared_lib.py` covers the SDK calls the dreX engine uses.
