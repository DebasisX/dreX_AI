# drex/profiler/probes: true hardware ceilings

| File | What it measures |
|---|---|
| `cpu_peak.hpp`, `cpu_peak.cpp` | multiply-accumulate instructions (latency, throughput, clock under load) and the memory ladder (L1, L2, last-level cache, DRAM; 4 KB and 2 MB pages) |

**Rule.** A ceiling never comes from one of the engine's own kernels: a slow kernel would lower its own
ceiling and look efficient. The probes are bare instruction loops in inline assembly, so neither the
compiler nor the engine's code generation affects them.

**Inputs:** a `HardwareProfile` with its ISA flags and cache sizes, and a `ThreadPool`.
**Outputs:** `ComputePeak` and `MemoryPeak`. `ComputePeak::min_accumulators()` is the number of independent
accumulators a kernel needs (latency x throughput): the starting point for register blocking.

**Used by:** `tools/drex_kbench.cpp`, which reports every kernel as a percentage of these ceilings.

**Depends on:** `drex/common` (thread pool), `drex/profiler` (profile types).

**Extending.** Add a `DREX_VEC` (x86), `DREX_TILE` (AMX) or `DREX_NEON` (ARM) line for the instruction and
list it in `probes_for()` behind its CPU feature flag. Compilers without GNU inline assembly (MSVC) report
`cpu_peak_supported() == false` instead of a made-up number.
