# 4. Hardware profile, probe/autotuner, planner, thread pool, NUMA, roofline

## 4.1 `HardwareProfile` (`core/hw_profile.hpp`, `drex/profiler/hw_profile.cpp`)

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

A micro-benchmark suite that fills the profile (schema v7). The classic 8-step sweep runs with the v6 and v7 stages interleaved; each number is measured empirically in GFLOP/s, GB/s or µs:

1. **GEMM microkernel shape**: try `(MR,NR)` in `{4x3, 4x4, 6x4, 4x6}` on a Qwen-sized problem (`M=64,N=1536,K=1536`), keep the fastest.
2. **K-unroll**: run the raw 4x4 microkernel with unroll 1, 2, 4.
3. **Cache blocking**: sweep `KC ∈ {128,256,512}` × `MC ∈ {32,64}`. `KC` is used by attention and the quantized paths; BF16 GEMMs always run the full K (no K split) so batched and single-row results stay bit-identical, and cap `MC` so the A panel stays ≈1 MiB.
4. **P/E ratio**: pin a single worker to one P core and one E core, compare GFLOP/s -> `e_to_p_ratio` (clamped 0.15–1.0).
5. **Cold-DRAM GEMV**: use a matrix > 8x L3 (≥128 MB; 64 MB with `--quick`) so DRAM, not cache, is measured. Sweep the generic `gemv_nr`, thread count and prefetch distance `{0,128,256,512}` (the per-dtype stage below refines these per format).
6. **Pack-B / VNNI**: enable `pack_b` only if packed bandwidth > 1.03× unpacked; set `pack_vnni` if `BF16_VNNI2` / `Q8_VNNI4` / `Q4_VNNI4` beats the row-major layout by > 2%.
7. **Thread pool (v6 stage 1)**: measure `barrier_latency_us` (empty dispatches), single-core streaming bandwidth, and sweep `steal_subchunks ∈ {1,2,4,8}` × `gemv_grain_rows` on a cold buffer; measure the NUMA remote/local bandwidth ratio on multi-socket machines.
8. **Per-dtype kernel policies (v6 stage 2)**: for every format (`f32`, `f16`, `bf16`, `bf16_vnni2`, `q8_0`, `q8_vnni4`, `q5_0`, `q4_0`, `q4_vnni4`, `q4_k`, `q5_k`, `q6_k`) run a cold-DRAM GEMV sweep over `NR ∈ {1,2,4,8}`, unroll and prefetch hint (`none / T0 / NTA`) on both an L1d-way-aliased row stride and an unaliased one; tune GEMM `MR / MC / kb_blocks`; find the `M` where VNNI packing starts to win (`vnni_pack_min_m`). Results go into each dtype's `CpuDtypeKernelPolicy`.
9. **Attention (v6 stage 3)**: sweep Flash-GQA `B_c ∈ {16,32,64}`, the Split-KV start length and the CPU prefill chunk; record CPU attention GFLOP/s at `head_dim ∈ {64,128,256}` into `AttentionProfile`.
10. **Accelerators and contention (v6 stages 4–5)**: per GPU/NPU backend measure H2D/D2H bandwidth, KV export cost, sustained thermal derate, kernel variants per dtype, the GEMV→GEMM cutoff `gemv_max_m`, GPU attention GFLOP/s and NPU `chunk_m`; then the dense and quantized contention matrix for every CPU/GPU/NPU subset.
11. Compute roofline numbers and the hardware/driver fingerprint; apply `DREX_*` env overrides last (user always wins).
12. Save `drex_hw_profile.json` and (with `--emit-header path`) `drex_compiled_config.hpp`.

Run tiers: `--quick` (~10–15 s, smaller buffers, no thermal window), default (2 s thermal window), `--exhaustive` (~90–120 s, 5 s thermal window, 512 MB cold buffers). `--dtypes q4_0,f16` limits the per-dtype sweep, `--no-thermal` skips the sustained window, and `--verify-only` checks an existing profile (exit 0 = valid, 2 = stale fingerprint, 3 = a tuned decode policy no longer beats the defaults). The Android in-app profiler (`hw_profiler_bridge.hpp`) is a scaled-down version (smaller matrices 896x896, ~32 MB DRAM test, fewer iterations) so it completes in ~5–12 s and thermal throttling is limited.

**Stale profiles:** at startup the runtime compares the profile's fingerprint (CPU model, ISA, GPU name and driver, kernel ABI) with the live machine. On a mismatch it prints one `[drex] WARNING: hardware profile ... is stale` line and keeps running with the old numbers; re-run `drex_probe` to refresh. Schema v5 files still load, with v6 fields at their defaults.

## 4.3 Compile-time config (`compiled_config.hpp`)

Two modes:
* **No profile compiled in**: constants hold safe defaults (`kMr=4,kNr=4,kUnroll=2,...`) and `kHasCompiledProfile=false`; the planner reads the runtime `HardwareProfile` instead.
* **Profile compiled in**: CMake puts `build/generated` on the include path; `__has_include("drex_compiled_config.hpp")` pulls in generated `constexpr` values and defines `DREX_COMPILED_PROFILE_PRESENT`. `if constexpr (cfg::kHasCompiledProfile)` branches (e.g. in `RuntimePlanner`) then constant-fold.

`compiled_config_json()` / `drex_get_compiled_config()` expose exactly what is baked in — use this when debugging "why is this machine slow".

## 4.4 `RuntimePlanner` (`core/planner.hpp`)

Pure function of (shape, hardware profile) -> `OpPlan {num_threads, mc, nc, kc, mr, nr, min_grain, prefetch_bytes, compute_bound, tier}` plus the v6 fields `fmt, k_unroll, prefetch_hint, l1d_aliased, kb_blocks, panel_step, swiglu_contiguous, direct_bf16_act, attn_tile_bc, split_kv_min_len, split_kv_max_splits`.

* `is_compute_bound(M,N,K,quant)` — arithmetic intensity `AI = flops / bytes` vs the machine's **ridge point** `peak_gflops / mem_bw_gbps`. If AI ≥ ridge -> compute-bound (use all cores for FLOPs), else memory-bound (use the thread count that saturates bandwidth: `optimal_gemv_threads`).
* `plan_gemm` — `M==1` delegates to `plan_gemv`. Tiny ops (`flops < 2e5`) run single-threaded to avoid sync overhead. `min_grain` is a multiple of `NR` (8 or 16).
* `plan_linear_for_format(M,N,K,fmt,row_bytes)` — the entry point used by the quantized linear layers. Looks up the dtype's `CpuDtypeKernelPolicy` in an O(1) table and fills NR (the aliased variant when `row_bytes` is a multiple of the L1d way size), unroll, prefetch, `mc`, `mr`, `kb_blocks` and the SwiGLU / activation flags. Untuned formats keep the generic plan.
* `plan_gemv_bytes(N,K,row_bytes)` — thread count by total bytes streamed. With a measured `barrier_latency_us` it picks the thread count that minimises `barrier + bytes / (threads × per-core bandwidth)`; without one it falls back to `<16 KiB` -> 1 thread, `<48 KiB` -> ≤2, else `N/16` up to `max_t`. Byte-aware so a Q4 row (¼ the bytes) is not over-threaded.
* `plan_attention(num_heads, seq_len, head_dim)` — returns the profiled Flash-GQA tile `B_c` and Split-KV thresholds. With measured barrier latency and attention GFLOP/s the thread count minimises `barrier + t1 / n`; otherwise `kv_ops = heads*seq`, `<2048` inline on one thread, `<8192` ≤2 threads, else heads-parallel. K-block `kc = clamp(l1d/512, 32, 128)`.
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

## 4.6 `ThreadPool` (`core/parallel.hpp`, `drex/common/parallel.cpp`)

### Why a custom pool?
A token requires ~150 tiny parallel regions. A standard pool (mutex + condition variable) pays 5–50 µs wake-up per region. A custom spin pool pays ~100 ns.

### Design
* **Persistent workers** created once; worker 0 is the **caller's thread**, pinned to P-core 0.
* **`no_sleep` (default)**: workers busy-wait (`_mm_pause`/yield) on an atomic **generation counter**; publishing a new task increments it. After 200 ms without work they park on a condition variable; `no_sleep=false` parks much sooner (saves battery).
* **`WorkSlot`** (`alignas(64)` to avoid false sharing): `{atomic next, end}` per worker.
* **Weighted initial partition**: each worker's share ∝ `speed_weight` (P=1.0, E=`e_to_p_ratio`).
* **Stealing**: when a worker's slot is empty it steals **half** of the busiest *same-NUMA-node* peer's remaining range first, then remote. `parallel_for_static` hands each owner its range in `steal_subchunks` pieces (probed; default from the compiled header), so idle workers can take the tail without heavy atomic traffic.
* **>64 workers**: switches to a single shared cursor with weighted shares.
* APIs: `parallel_for(total, min_grain, threads, fn(begin,end,worker))` (dynamic), `parallel_for_static(...)` (contiguous owner chunks first — cache friendlier; used for GEMV), `parallel_workers(threads, fn(wid,active))` (e.g. per-worker argmax reduce).
* Small jobs (`active<=1`) call `fn` inline: zero overhead.

> Gotcha: an ill-timed call into the pool from *inside* a pool task would deadlock. Components call `pool.*` only from the caller thread.

## 4.7 NUMA (`numa_mem.hpp`)
For multi-socket machines: `NumaBuffer<T>` reserves virtual memory and **commits pages per worker** (`VirtualAllocExNuma` / `mbind`) so each socket's workers first-touch their own slice; `KVCache::numa_first_touch` shards by KV head; `bind_tensor_rows_by_workers` binds mmap'd weight rows. Enabled automatically if `numa_nodes > 1` or `DREX_NUMA=1`. On phones/laptops this is inert.

## 4.8 Environment-variable override reference
(Applied in `apply_env_overrides()`, applied last so users win.) `DREX_MR, DREX_NR, DREX_GEMV_NR, DREX_UNROLL, DREX_PREFETCH_DIST, DREX_MC, DREX_NC, DREX_KC, DREX_THREADS, DREX_BATCH_SIZE, DREX_PACK_B, DREX_PACK_VNNI, DREX_NO_SLEEP, DREX_NUMA, DREX_DTYPE, DREX_ISA, DREX_PE_RATIO, DREX_CUDA_TUNE_LOG`. Reference datacenter profile: [`drex_A100_profile.json`](../drex_A100_profile.json). Full table in doc 05 & [Book 10](BOOK_10_SETUP_BUILD_AND_RUN.md).
