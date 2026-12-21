# scripts/tools: repository tools

| File | What it does |
|---|---|
| `check_repo.py` | the repository checks CI runs: a README in every source folder, no broken relative links in Markdown, no stale pre-v5 paths, stage include layering against `layering.json`, `docs/guide.md` up to date. `--list-edges` prints today's stage include graph |
| `layering.json` | the allowed include edges between `drex/` stages, each with a reason ([docs/architecture.md](../../docs/architecture.md#stage-dependencies)) |
| `build_guide.py` | regenerates `docs/guide.md` (all docs and folder READMEs in one file); `--check` fails when it is out of date |
| `hailo_export_linear_hef.py` | compiles `.hef` linear tiles for the Hailo NPU backend (needs the Hailo Dataflow Compiler) |

Run `python3 scripts/tools/check_repo.py` before committing.
