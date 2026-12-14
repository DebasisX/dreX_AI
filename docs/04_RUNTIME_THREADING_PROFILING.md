# 4. Hardware profile, probe/autotuner, planner, thread pool, NUMA, roofline

## 4.1 `HardwareProfile` (`core/hw_profile.hpp`, `src/hw_profile.cpp`)

A plain struct describing the machine and the tuned parameters:

| Group | Fields |
|-------|--------|
| Identity | `cpu_vendor, cpu_model, best_isa` (`IsaLevel` enum: Scalar, NEON, NEON_DotProd, NEON_I8MM, SVE, SVE2, AVX2_FMA, AVX2_VNNI, AVX512F, AVX512_VNNI, AVX512_BF16, AMX_INT8, AMX_BF16) |
| Feature flags | `has_avx2, has_avx512f, has_avx512_vnni, has_amx_*, has_neon, has_neon_dotprod, has_neon_i8mm, has_neon_bf16, has_sve, has_sve2, sve_vl_bits` |
| Topology | `physical_cores, logical_cores, p_core_count, e_core_count, numa_nodes, ram_mb, cores[] (CoreInfo: os_cpu_id, numa_node, kind P/E, speed_weight)` |
| Caches | `l1d_bytes, l2_bytes, l3_bytes, cache_line_bytes` |
| Tuned kernel params | `gemm_mr, gemm_nr, gemv_nr, k_unroll, tile_mc/nc/kc, prefetch_distance_bytes, pack_b, pack_vnni, no_sleep, numa_aware, target_dtype, batch_size` |
| Measured performance | `p_core_gflops, e_core_gflops, e_to_p_ratio, mem_bw_gbps, local_mem_bw_gbps, peak_gflops, vnni_peak_gflops, ridge_ai_*, ridge_batch_*, machine_tier, optimal_gemv_threads, optimal_gemm_threads` |

Key methods: `probe_live()` (detect now), `load_json/save_json`, `compute_roofline_metrics()`, `apply_env_overrides()`, `emit_compiled_header(path)`, and a derivation step that picks cache tiles from cache sizes (`tile_kc` from L1, `tile_mc` from L2/2, `tile_nc` from L3 share).

### How detection works
* **x86**: `CPUID` leaves for ISA bits and vendor; AMD family/model -> Zen generation; OS check for AVX-512/AMX state.
* **ARM Linux/Android**: `getauxval(AT_HWCAP/AT_HWCAP2)` bits: `ASIMDDP` (dotprod), `SVE`, `SVE2`, `SVEI8MM`, `SVEBF16`, `I8MM`, with compile-time `__ARM_FEATURE_*` fallbacks. SVE vector length via `svcntb()*8`.
* **Topology on Linux/Android** (`/sys/devices/system/cpu`): unique `(package, core_id)` -> physical cores; `cpufreq/cpuinfo_max_freq` — a core below **82%** of the fastest core's max frequency is classified as an **E-core**. NUMA from `/sys/devices/system/node`. Caches from `cpu0/cache/index*/{level,type,size}`. RAM from `/proc/meminfo`.
* **Windows**: processor groups, `GetLogicalProcessorInformationEx`, NUMA APIs.

## 4.2 The probe (`tools/drex_probe.cpp`)

A micro-benchmark suite that fills the profile. Steps (each measured empirically with GFLOP/s or GB/s):

1. **GEMM microkernel shape**: try `(MR,NR)` in `{4x3, 4x4, 6x4, 4x6}` on a Qwen-sized problem (`M=64,N=1536,K=1536`), keep the fastest.
2. **K-unroll**: run the raw 4x4 microkernel with unroll 1, 2, 4.
3. **Cache blocking**: sweep `KC ∈ {128,256,512}` × `MC ∈ {32,64}`. `KC` is used by attention and the quantized paths; BF16 GEMMs always run the full K (no K split) so batched and single-row results stay bit-identical, and cap `MC` so the A panel stays ≈1 MiB.
4. **P/E ratio**: pin a single worker to one P core and one E core, compare GFLOP/s -> `e_to_p_ratio` (clamped 0.15–1.0).
5. **Cold-DRAM GEMV**: use a matrix > 8x L3 (≥128 MB; 64 MB with `--quick`) so DRAM, not cache, is measured. Sweep `gemv_nr ∈ {4,8}` and thread count (powers/evens up to physical cores), then **prefetch distance** `{0,128,256,512}`.
6. **Pack-B vs unpacked**: enable `pack_b` only if packed bandwidth > 1.03× unpacked.
7. **VNNI-2 / VNNI-4**: compare BF16 vs `BF16_VNNI2`, Q8_0 row-major vs `Q8_VNNI4`; set `pack_vnni` if either wins by > 2%.
8. Compute roofline numbers; apply `DREX_*` env overrides last (user always wins).
9. Save `drex_hw_profile.json` and (with `--emit-header path`) `drex_compiled_config.hpp`.

`--quick` shortens sweeps. The Android in-app profiler (`hw_profiler_bridge.hpp`) is the same logic scaled down (smaller matrices 896x896, ~32 MB DRAM test, fewer iterations) so it completes in ~5–12 s and thermal throttling is limited.

## 4.3 Compile-time config (`compiled_config.hpp`)

Two modes:
* **No profile compiled in**: constants hold safe defaults (`kMr=4,kNr=4,kUnroll=2,...`) and `kHasCompiledProfile=false`; the planner reads the runtime `HardwareProfile` instead.
* **Profile compiled in**: CMake puts `build/generated` on the include path; `__has_include("drex_compiled_config.hpp")` pulls in generated `constexpr` values and defines `DREX_COMPILED_PROFILE_PRESENT`. `if constexpr (cfg::kHasCompiledProfile)` branches (e.g. in `RuntimePlanner`) then constant-fold.

`compiled_config_json()` / `drex_get_compiled_config()` expose exactly what is baked in — use this when debugging "why is this machine slow".

## 4.4 `RuntimePlanner` (`core/planner.hpp`)

Pure function of (shape, hardware profile) -> `OpPlan {num_threads, mc, nc, kc, mr, nr, min_grain, prefetch_bytes, compute_bound, tier}`.

* `is_compute_bound(M,N,K,quant)` — arithmetic intensity `AI = flops / bytes` vs the machine's **ridge point** `peak_gflops / mem_bw_gbps`. If AI ≥ ridge -> compute-bound (use all cores for FLOPs), else memory-bound (use the thread count that saturates bandwidth: `optimal_gemv_threads`).
* `plan_gemm` — `M==1` delegates to `plan_gemv`. Tiny ops (`flops < 2e5`) run single-threaded to avoid sync overhead. `min_grain` is a multiple of `NR` (8 or 16).
* `plan_gemv_bytes(N,K,row_bytes)` — thread count by total bytes streamed: `<16 KiB` -> 1 thread, `<48 KiB` -> ≤2, else `N/16` up to `max_t`. Byte-aware so a Q4 row (¼ the bytes) is not over-threaded.
* `plan_attention(num_heads, seq_len)` — `kv_ops = heads*seq`; `<2048` inline on one thread, `<8192` ≤2 threads, else heads-parallel. K-block `kc = clamp(l1d/512, 32, 128)`.
* `plan_elementwise(rows, cols)` — 1 thread below 16384 elements.

**Machine tiers**: `HighEndServer` if `numa_nodes>1 || cores>=16 || bw>=100 GB/s`; `MidRange` if `cores>=6 || bw>=35`; else `LowEnd`.

## 4.5 Roofline model in one picture

```
 attainable GFLOP/s
   ▲        ________  peak compute (flat roof)
   │      /
   │    /   <- slope = memory bandwidth
   │  /
   └──────────────────► arithmetic intensity (FLOP per byte)
        ridge point = peak / bandwidth
```
* Decode GEMV: AI ≈ 1 FLOP/byte (bf16) -> far left of ridge -> **memory-bound** -> speed = bandwidth / model bytes.
* Prefill GEMM with `M` large: AI ∝ M -> crosses ridge near `ridge_batch_bf16` rows -> **compute-bound**.
* Batching / speculative decoding move decode to the right on the plot.

## 4.6 `ThreadPool` (`core/parallel.hpp`, `src/parallel.cpp`)

### Why a custom pool?
A token requires ~150 tiny parallel regions. A standard pool (mutex + condition variable) pays 5–50 µs wake-up per region. A custom spin pool pays ~100 ns.

### Design
* **Persistent workers** created once; worker 0 is the **caller's thread**, pinned to P-core 0.
* **`no_sleep` (default)**: workers busy-wait (`_mm_pause`/yield) on an atomic **generation counter**; publishing a new task increments it. `no_sleep=false` falls back to a condition variable (saves battery).
* **`WorkSlot`** (`alignas(64)` to avoid false sharing): `{atomic next, end}` per worker.
* **Weighted initial partition**: each worker's share ∝ `speed_weight` (P=1.0, E=`e_to_p_ratio`).
* **Stealing**: when a worker's slot is empty it steals **half** of the busiest *same-NUMA-node* peer's remaining range first, then remote.
* **>64 workers**: switches to a single shared cursor with weighted shares.
* APIs: `parallel_for(total, min_grain, threads, fn(begin,end,worker))` (dynamic), `parallel_for_static(...)` (contiguous owner chunks first — cache friendlier; used for GEMV), `parallel_workers(threads, fn(wid,active))` (e.g. per-worker argmax reduce).
* Small jobs (`active<=1`) call `fn` inline: zero overhead.

> Gotcha: an ill-timed call into the pool from *inside* a pool task would deadlock. Components call `pool.*` only from the caller thread.

## 4.7 NUMA (`numa_mem.hpp`)
For multi-socket machines: `NumaBuffer<T>` reserves virtual memory and **commits pages per worker** (`VirtualAllocExNuma` / `mbind`) so each socket's workers first-touch their own slice; `KVCache::numa_first_touch` shards by KV head; `bind_tensor_rows_by_workers` binds mmap'd weight rows. Enabled automatically if `numa_nodes > 1` or `DREX_NUMA=1`. On phones/laptops this is inert.

## 4.8 Environment-variable override reference
(Applied in `apply_env_overrides()`, applied last so users win.) `DREX_MR, DREX_NR, DREX_GEMV_NR, DREX_UNROLL, DREX_PREFETCH_DIST, DREX_MC, DREX_NC, DREX_KC, DREX_THREADS, DREX_BATCH_SIZE, DREX_PACK_B, DREX_PACK_VNNI, DREX_NO_SLEEP, DREX_NUMA, DREX_DTYPE, DREX_ISA, DREX_PE_RATIO`. Full table in doc 05.
