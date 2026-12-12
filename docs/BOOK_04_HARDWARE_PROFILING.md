# Book 4: Hardware Profiling & Compile-Time Decisions

This book documents `include/drex/core/hw_profile.hpp`, `src/hw_profile.cpp`, `include/drex/core/compiled_config.hpp`, `include/drex/core/planner.hpp`, `tools/drex_probe.cpp`, and `android/app/src/main/cpp/hw_profiler_bridge.hpp`.

---

## 1. Live Hardware Probing (`HardwareProfile::probe_live()` in `src/hw_profile.cpp`)

`probe_live()` detects CPU capabilities, cache hierarchy, and hybrid core topology at runtime:

- **ISA Detection:**
  - `probe_x86_isa(p)`: Uses `__cpuid` / `__cpuidex` and `_xgetbv(0)` to check OSXSAVE, AVX2, FMA, AVX-VNNI, AVX-512F/BW/VL/VNNI/BF16, Intel AMX (`has_amx_tile`, `has_amx_bf16`, `has_amx_int8`), and `is_amd` / `amd_zen_gen`.
  - `probe_arm_isa(p)`: Uses `getauxval(AT_HWCAP)` / `AT_HWCAP2` (and compile-time `__ARM_FEATURE_*` macros) to set `has_neon`, `has_neon_dotprod`, `has_neon_i8mm`, `has_neon_bf16`, `has_sve`, `has_sve2`, `has_sve_bf16`, `has_sve_i8mm`, and `sve_vl_bits`.
- **Topology & Hybrid P/E Cores:**
  - On Windows: `GetLogicalProcessorInformationEx` reads `EfficiencyClass`, `RelationCache`, and `RelationNumaNode`.
  - On Linux/Android: Scans `/sys/devices/system/cpu/cpu*` for `cpufreq/cpuinfo_max_freq` and `/sys/devices/cpu_atom/cpus`. Any core with `max_freq < 0.82 * global_max_freq` is classified as `CoreKind::Efficiency`.
  - *Android fix:* On `__ANDROID__`, `probe_live()` keys `phys_to_cpu` by `(0, cid)` instead of `(physical_package_id, core_id)` because Qualcomm ARM64 SoCs can repeat `core_id` across clusters, which would otherwise drop Prime cores. It also sets `p.no_sleep = false` on Android to prevent idle thermal throttling.
- **Caches & RAM:** Reads `/sys/devices/system/cpu/cpu0/cache` (L1d, L2, L3) and `/proc/meminfo` (`MemTotal`).

---

## 2. The Autotuner (`hw_profiler_bridge.hpp` & `tools/drex_probe.cpp`)

`drex::run_device_profiler(out_json, on_progress)` benchmarks representative Qwen2.5-0.5B dimensions (`M=48, N=896, K=896` and 32 MB cold-DRAM):
1. **GEMM `MR × NR`:** Sweeps `{4,3}, {4,4}, {6,4}, {4,6}` via `bench_gemm_cfg()`.
2. **K-Unroll:** Sweeps `bench_gemm_unroll_cfg<1/2/4>()`.
3. **Cache Blocking:** Sweeps `kc ∈ {128, 256, 512}` × `mc ∈ {32, 64}`.
4. **P-core vs E-core Ratio (`e_to_p_ratio`):** Benchmarks 1 P-core vs 1 E-core (`32×512×896`) and clamps `e_to_p_ratio` to `[0.15, 1.0]`.
5. **Cold-DRAM GEMV:** Sweeps `gemv_nr ∈ {4, 8}`, thread counts `1..physical_cores`, `prefetch_distance_bytes ∈ {0, 128, 256, 512}`, and `pack_b` (`packed_bw > best_bw * 1.02`).
6. **VNNI-2 / VNNI-4:** Benchmarks `BF16_VNNI2` and `Q8_VNNI4` vs unpacked `BF16` and `GGUF_Q8_0` (`pack_vnni`).
7. Saves `drex_hw_profile.json`.

---

## 3. Compile-Time Config & `RuntimePlanner`

- `include/drex/core/compiled_config.hpp`: Includes `drex_compiled_config.hpp` if present (`DREX_COMPILED_PROFILE_PRESENT == 1`), exposing `constexpr` constants (`kMr`, `kNr`, `kGemvNr`, `kUnroll`, `kPrefetchBytes`, `kMc`, `kNc`, `kKc`, `kPackB`, `kPackVnni`, `kNoSleep`, `kThreads`, `kPeRatioPct`, `kMachineTier`).
- `include/drex/core/planner.hpp`: `RuntimePlanner::plan_gemm(M, N, K)` and `plan_gemv(N, K)` compute `OpPlan` (`num_threads`, `mc`, `nc`, `kc`, `mr`, `nr`, `prefetch_bytes`, `compute_bound`). If `flops < 2e5`, `num_threads = 1` to avoid thread-wake overhead.
