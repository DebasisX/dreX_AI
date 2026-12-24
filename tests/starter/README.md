# tests/starter

Tests for [`drex/starter`](../../drex/starter/README.md).

**Covers:** `test_cpu_level.cpp` (binary `drex_test_starter`, ctest label `starter`, in every build): which CPUID bits a level needs, and agreement
with the engine's own probe. `test_portable.py` (test `portable_starters`, in all-CPU builds only): the starters and their messages, the
Python SDK suite through `drex_lib` with every engine this CPU runs, and a scan of each engine for instructions above its level.

**CPUs you do not have:** `qemu-user` emulates them, up to AVX2 (`-cpu Haswell`, `EPYC-Rome`; `Nehalem` has no AVX at all):

```bash
qemu-x86_64 -cpu Haswell build-portable/dist/drex_cli --mode llm --hw-cpu --tune off --model tiny.gguf --tokens 1,5,9 --max-tokens 4
```
