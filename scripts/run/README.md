# scripts/run: run, serve, benchmark, test

Part of [scripts/](../README.md). `.sh` and `.bat` versions take the same arguments. Each builds what it
needs on first use (profiling the machine when there is no profile yet).

| Script | What it does |
|---|---|
| `chat` | `drex_cli --mode chat` with the repository profile; `--bench` for a one-shot benchmark, `--tune` to re-profile, `--rebuild`; other flags go to `drex_cli` |
| `serve` | `drex_serve --profile <profile>` plus your flags (`--model`, `--port`, ...); `DREX_REBUILD=1` rebuilds first |
| `bench` | `python -m python.benchmarks run` with the repository's library and profile ([python/benchmarks](../../python/benchmarks/README.md)); `--smoke <alias>` runs the quick smoke benchmark instead |
| `test` | build, then `ctest` (flags go to ctest, e.g. `-L planner`); `--full` runs `python/tests/run_all.py` over every device profile |

**Pipeline:** these drive the execution stage through `drex_cli`, `drex_serve` and the shared library.
