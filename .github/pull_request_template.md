## What and why

<!-- One paragraph: the change and the reason for it. Link the issue if there is one. -->

## Pipeline stage(s) touched

<!-- profiler / tuner / planner / loader / models / kernels (cpu|gpu|npu) / hal / execution / tools / python / scripts / docs -->

## Checklist

- [ ] Builds with `scripts/build/build.sh` (or `.bat`); `ctest --test-dir build` passes (`-L <stage>` for the stages touched)
- [ ] New behaviour has a test in the matching `tests/<stage>/` folder (or `python/tests/`)
- [ ] `python3 scripts/tools/check_repo.py` passes (folder READMEs, links, layering, generated guide)
- [ ] The folder README of every stage touched is updated; new docs pages are listed in `docs/README.md` and `scripts/tools/build_guide.py`
- [ ] No new stage-to-stage include, or it is added to `scripts/tools/layering.json` with a reason and `docs/architecture.md` is updated
- [ ] Performance-sensitive change: before/after numbers from `python -m python.benchmarks run` (machine, model, sizes)
- [ ] Bit-exactness: model logits unchanged, or the reason they changed is explained

## Hardware tested

<!-- CPU / GPU / NPU and OS the change was run on; say which backends were only compile-checked. -->
