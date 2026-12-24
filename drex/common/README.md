# drex/common: foundation types, memory and threading

**Pipeline role:** used by every stage. Nothing here knows about models or devices.

| File | Contents |
|---|---|
| `types.hpp` | `bf16`, `AlignedAllocator`, `aligned_vector<T>`, `mdspan` views (std or shim) |
| `status.hpp` | `ErrorCode`, `Result<T>` / `Status` (`std::expected`), `fail(...)` |
| `numa_mem.hpp` | NUMA-placed allocation, `NumaBuffer<T>`, row binding |
| `parallel.hpp`, `drex/common/parallel.cpp` | `ThreadPool`: persistent P/E-aware workers, work stealing, spin-then-park |
| `mingw_tls.cpp` | `thread_local` storage for GCC on Windows, freed after the C++ destructors of a thread have run (empty for other compilers) |
| `weight_format.hpp` | `WeightFormat` enum and names, shared by loaders, kernels and the profile |
| `json_lite.hpp`, `json_write.hpp` | dependency-free JSON reader and writer (profiles, configs, strategy store) |
| `mmap_file.hpp` | `MmapFile`: read-only file mapping with optional prefetch |

**Inputs/outputs:** none at the pipeline level. **Depends on:** `profiler/hw_profile.hpp` (the thread pool and
NUMA helpers read core topology and the tuned steal/grain values). **Used by:** every other stage.

**Extend:** keep this folder free of model, kernel and device code. A helper used by one stage belongs in
that stage. **Tests:** [`tests/common/`](../../tests/common/) (thread pool, weighted partitioning, NUMA buffers).

## Core primitives (`drex/common/`)

### `types.hpp`
- **`struct bf16`:** Exact 2-byte `uint16_t bits` storage (`static_assert(sizeof(bf16) == 2)`). `from_float(float)` implements IEEE-754 round-to-nearest-even (RNE) and canonical qNaN (`0x7FC0U`).
- **`AlignedAllocator<T, Alignment = 64>`:** Allocates 64-byte cache-line-aligned memory via `numa::alloc_on_node()` and frees via `numa::free_on_node()`.
- **`aligned_vector<T>`:** `std::vector<T, AlignedAllocator<T, 64>>` — replaces custom matrix classes.
- **`mdspan1d<T>`, `mdspan2d<T>`, `mdspan3d<T>`, `mdspan4d<T>`, `mdspan2d_strided<T>`:** Uses C++23 `std::mdspan` when `__cpp_lib_mdspan >= 202207L`, or a zero-overhead fallback struct.

### `status.hpp`
- **`enum class ErrorCode`:** `Ok`, `InvalidArgument`, `InvalidDimension`, `IoError`, `ParseError`, `UnsupportedDtype`, `UnsupportedModel`, `OutOfMemory`, `NotInitialized`, `InternalError`.
- **`Result<T>` / `Status`:** `std::expected<T, Error>` and `std::expected<void, Error>`.

### `numa_mem.hpp`
- Provides `numa::alloc_on_node`, `numa::free_on_node`, and `numa::NumaBuffer<T>` with `commit_by_kv_head(...)` for first-touch NUMA page placement.

---

## `ThreadPool` (`drex/common/parallel.hpp`, `drex/common/parallel.cpp`)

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

### Implementation details

### Persistent Worker Team & Caller Pinning

- `ThreadPool::ThreadPool(const HardwareProfile& hw)` spawns `workers_.size() - 1` persistent `std::thread`s (`threads_`) once at runtime initialization.
- `workers_` is sorted via `std::stable_sort`: `CoreKind::Performance` first, then descending `speed_weight`, then `numa_node`, then `os_cpu_id`.
- `ThreadPool::pin_current_thread(os_cpu_id, processor_group)` binds each worker to its physical core (`SetThreadGroupAffinity` on Windows, `sched_setaffinity` on Android, `pthread_setaffinity_np` on Linux).
- In `ThreadPool::dispatch_team(active_threads, fn, ctx)`, a `thread_local std::uint64_t tls_pinned_pool_id` ensures that **any** calling thread (such as Kotlin `Dispatchers.IO` threads) is pinned to `workers_[0]` (the fastest Prime/P-core) on first use.


### P/E-Weighted Partitioning & Work-Stealing (`parallel_for_stealing`)

- `parallel_for` and `parallel_for_static` partition `[0, total_items)` into `total_blocks = (total_items + grain - 1) / grain`.
- Each worker receives a `WorkSlot { alignas(64) std::atomic<std::size_t> next; std::size_t end; }` sized proportionally to `workers_[wid].speed_weight` (`e_to_p_ratio` for E-cores).
- When a worker finishes its own `WorkSlot`, it scans peer slots and steals half of the remaining blocks from the busiest worker.
- `parallel_for_static` serves each owner's range in `steal_subchunks` pieces (`ThreadPool::set_steal_subchunks`, 1–16). The value is probed by `drex_probe` (stage 1, together with `barrier_latency_us` and `gemv_grain_rows`) and defaults to `cfg::kStealSubchunks` from the compiled header.


### Lock-Free Generation Barrier & Spin-Then-Park

- `dispatch_team` increments `generation_` (`std::memory_order_seq_cst`), wakes `sleep_cv_` only if `parked_count_ > 0`, runs `fn(ctx, 0)` inline, and spins on `completed_ < active_threads - 1` with `DREX_CPU_PAUSE()` (`_mm_pause()` on x86, `yield` on ARM64).
- In `worker_loop`:
  - If `no_sleep_ == true`: spins on `generation_` and parks only after 200 ms without work, or while an integrated GPU needs the shared power budget.
  - If `no_sleep_ == false` (forced on `__ANDROID__`): spins for `kSpinIterations` (`40000` on Android, `12000` elsewhere) and then parks on `sleep_cv_`.

## NUMA (`numa_mem.hpp`)
For multi-socket machines: `NumaBuffer<T>` reserves virtual memory and **commits pages per worker** (`VirtualAllocExNuma` / `mbind`) so each socket's workers first-touch their own slice; `KVCache::numa_first_touch` shards by KV head; `bind_tensor_rows_by_workers` binds mmap'd weight rows. Enabled automatically if `numa_nodes > 1` or `DREX_NUMA=1`. On phones/laptops this is inert.
