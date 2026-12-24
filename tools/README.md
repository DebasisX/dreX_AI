# tools: command-line programs

| Program | Stage | What it does |
|---|---|---|
| `drex_probe.cpp` | profiler (+ tuner sweeps) | measures the machine and writes `drex_hw_profile.json` and the compiled-config headers |
| `drex_kbench.cpp` | profiler | runs each CPU operator and reports it as a percentage of the measured instruction and memory ceilings |
| `drex_cli.cpp` | execution | chat, one-shot generation, benchmarks, Qwen-Image generation; `--mode report` measures the whole machine (`drex_report.hpp`) |
| `drex_servebench.cpp` | execution | load generator for the batching scheduler: fixed numbers of clients or random arrivals; throughput, first-token time, gaps between tokens |
| `drex_serve.cpp` | execution | OpenAI-compatible HTTP server with continuous batching and paged KV |

All options: [docs/reference/cli.md](../docs/reference/cli.md). Each links `drex_static` (the whole engine)
and is built with `DREX_BUILD_TOOLS=ON` (default). They print the release version from `drex/version.hpp`.

**Depends on:** every `drex/` stage. **Tests:** `drex_serve` by `python/tests/test_serve.py`; the probe's
profile format by `tests/profiler/`.
