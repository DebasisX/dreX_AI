# Book 7: Parallelization — ThreadPool, P/E Cores, Work-Stealing & NUMA

This book documents `drex/common/parallel.hpp` and `drex/common/parallel.cpp`.

---

## 1. Persistent Worker Team & Caller Pinning

- `ThreadPool::ThreadPool(const HardwareProfile& hw)` spawns `workers_.size() - 1` persistent `std::thread`s (`threads_`) once at runtime initialization.
- `workers_` is sorted via `std::stable_sort`: `CoreKind::Performance` first, then descending `speed_weight`, then `numa_node`, then `os_cpu_id`.
- `ThreadPool::pin_current_thread(os_cpu_id, processor_group)` binds each worker to its physical core (`SetThreadGroupAffinity` on Windows, `sched_setaffinity` on Android, `pthread_setaffinity_np` on Linux).
- In `ThreadPool::dispatch_team(active_threads, fn, ctx)`, a `thread_local std::uint64_t tls_pinned_pool_id` ensures that **any** calling thread (such as Kotlin `Dispatchers.IO` threads) is pinned to `workers_[0]` (the fastest Prime/P-core) on first use.

---

## 2. P/E-Weighted Partitioning & Work-Stealing (`parallel_for_stealing`)

- `parallel_for` and `parallel_for_static` partition `[0, total_items)` into `total_blocks = (total_items + grain - 1) / grain`.
- Each worker receives a `WorkSlot { alignas(64) std::atomic<std::size_t> next; std::size_t end; }` sized proportionally to `workers_[wid].speed_weight` (`e_to_p_ratio` for E-cores).
- When a worker finishes its own `WorkSlot`, it scans peer slots and steals half of the remaining blocks from the busiest worker.
- `parallel_for_static` serves each owner's range in `steal_subchunks` pieces (`ThreadPool::set_steal_subchunks`, 1–16). The value is probed by `drex_probe` (stage 1, together with `barrier_latency_us` and `gemv_grain_rows`) and defaults to `cfg::kStealSubchunks` from the compiled header.

---

## 3. Lock-Free Generation Barrier & Spin-Then-Park

- `dispatch_team` increments `generation_` (`std::memory_order_seq_cst`), wakes `sleep_cv_` only if `parked_count_ > 0`, runs `fn(ctx, 0)` inline, and spins on `completed_ < active_threads - 1` with `DREX_CPU_PAUSE()` (`_mm_pause()` on x86, `yield` on ARM64).
- In `worker_loop`:
  - If `no_sleep_ == true`: spins on `generation_` and parks only after 200 ms without work, or while an integrated GPU needs the shared power budget.
  - If `no_sleep_ == false` (forced on `__ANDROID__`): spins for `kSpinIterations` (`40000` on Android, `12000` elsewhere) and then parks on `sleep_cv_`.
