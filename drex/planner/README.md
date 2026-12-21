# drex/planner: per-op plans and device placement (stage 3)

**Pipeline role:** turns the profile into decisions for each operation: how many threads, which tiles, compute-
or memory-bound, and how to split rows between CPU, GPU and NPU. It runs on every op, so every function here is
O(1) and allocation-free.

| File | Contents |
|---|---|
| `planner.hpp` | `RuntimePlanner`: `OpPlan` per GEMM/GEMV/attention/elementwise op from (shape, profile) |
| `hetero_planner.hpp` | `HeterogeneousPlanner`: transfer-aware roofline water-filling across devices, capacity-tiered placement |
| `online_calibrator.hpp` | `OnlineCalibrator`: lock-free EMA corrections from measured per-device timings |
| `backend_select.hpp` | backend choice per device class held by the planner (so two runtimes can drive one GPU through different APIs), tensor-parallel peers, resident/KV-sync/paged-KV capable engines |

**Inputs:** op shape and format, hardware profile, allowed device mask (`--hw-*`), live timings.
**Outputs:** `OpPlan`, row splits, placement mode (`CpuOnly`, `GpuResidentFull`, `TieredGpuNpuCpu`, ...).
**Depends on:** common, profiler, hal (device descriptions), kernels/cpu (cost of CPU kernels).
**Used by:** models (every layer), kernels/cpu (quantized linear), execution (dispatcher), tuner (candidates).

**Extend:** a new decision belongs here when it depends only on shape and profile. Read tuned values from the
profile with a default for unprobed machines. **Tests:** [`tests/planner/`](../../tests/planner/) (water-filling,
capacity tiers, `--hw-*` subsets, six simulated machines). The full placement math is in
[docs/heterogeneous-execution.md](../../docs/heterogeneous-execution.md).

## `RuntimePlanner` (`drex/planner/planner.hpp`)

Pure function of (shape, hardware profile) -> `OpPlan {num_threads, mc, nc, kc, mr, nr, min_grain, prefetch_bytes, compute_bound, tier}` plus the v6 fields `fmt, k_unroll, prefetch_hint, l1d_aliased, kb_blocks, panel_step, swiglu_contiguous, direct_bf16_act, attn_tile_bc, split_kv_min_len, split_kv_max_splits`.

* `is_compute_bound(M,N,K,quant)` — arithmetic intensity `AI = flops / bytes` vs the machine's **ridge point** `peak_gflops / mem_bw_gbps`. If AI ≥ ridge -> compute-bound (use all cores for FLOPs), else memory-bound (use the thread count that saturates bandwidth: `optimal_gemv_threads`).
* `plan_gemm` — `M==1` delegates to `plan_gemv`. Tiny ops (`flops < 2e5`) run single-threaded to avoid sync overhead. `min_grain` is a multiple of `NR` (8 or 16).
* `plan_linear_for_format(M,N,K,fmt,row_bytes)` — the entry point used by the quantized linear layers. Looks up the dtype's `CpuDtypeKernelPolicy` in an O(1) table and fills NR (the aliased variant when `row_bytes` is a multiple of the L1d way size), unroll, prefetch, `mc`, `mr`, `kb_blocks` and the SwiGLU / activation flags. Untuned formats keep the generic plan.
* `plan_gemv_bytes(N,K,row_bytes)` — thread count by total bytes streamed. With a measured `barrier_latency_us` it picks the thread count that minimises `barrier + bytes / (threads × per-core bandwidth)`; without one it falls back to `<16 KiB` -> 1 thread, `<48 KiB` -> ≤2, else `N/16` up to `max_t`. Byte-aware so a Q4 row (¼ the bytes) is not over-threaded.
* `plan_attention(num_heads, seq_len, head_dim)` — returns the profiled Flash-GQA tile `B_c` and Split-KV thresholds. With measured barrier latency and attention GFLOP/s the thread count minimises `barrier + t1 / n`; otherwise `kv_ops = heads*seq`, `<2048` inline on one thread, `<8192` ≤2 threads, else heads-parallel. K-block `kc = clamp(l1d/512, 32, 128)`.
* `plan_elementwise(rows, cols)` — 1 thread below 16384 elements.

**Machine tiers**: `HighEndServer` if `numa_nodes>1 || cores>=16 || bw>=100 GB/s`; `MidRange` if `cores>=6 || bw>=35`; else `LowEnd`.

## Roofline model in one picture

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

## Online Calibration (`drex/planner/online_calibrator.hpp`)

The profile is measured once, on an idle machine. At runtime, `MultiDeviceDispatcher` reports the wall time of every slice it ran, and `OnlineCalibrator` keeps two multiplicative corrections per device class (CPU, GPU, NPU): `compute_scale` for compute-bound slices and `bw_scale` for memory-bound ones, plus a separate whole-phase channel for resident GPU prefill vs CPU chunked prefill. Each update is an EMA with weight 0.4 (a step change is 87 % absorbed after 4 samples, 92 % after 5), so the row splits `alpha_cpu` / `alpha_gpu` / `alpha_npu` and the GPU-prefill crossover `prefill_gpu_min_seq` follow thermal throttling or a background process within 3–5 steps. Updates are lock-free and allocation-free (one relaxed CAS loop, < 50 ns). `DrexRuntime::calibration_summary()` and `/peak` in `drex_cli` print the current scales.

---
