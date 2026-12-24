#pragma once

#include "drex/profiler/compiled_config.hpp"
#include "drex/profiler/hw_profile.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <thread>
#include <vector>

namespace drex {

// ============================================================================
// Persistent Zero-Idle NUMA + P/E-Core-Aware Work-Stealing Thread Pool
//
// Key strategies for 100% CPU utilization & minimal dispatch latency:
//  1. Workers created ONCE and reused across all layers & tokens (zero per-region
//     thread create/destroy overhead).
//  2. Always-Active Mode (`no_sleep = true` / DREX_NO_SLEEP=1): workers spin with
//     `_mm_pause()` on generation counters and NEVER sleep/park -> sub-microsecond
//     wake latency across layers. Optional `no_sleep = false` falls back to CV park.
//  3. P:E-Speed-Weighted Contiguous Partitioning + Dynamic Work-Stealing:
//     - Initial work is partitioned proportionally to each core's `speed_weight`
//       (controlled by profiled e_to_p_ratio / DREX_PE_RATIO).
//     - Each worker has a cache-line-aligned WorkSlot; as soon as a core finishes
//       its slice, it immediately steals half the remaining work from the busiest
//       peer slot so NO core sits idle even under OS/thermal jitter!
//  4. Elastic teams: a dispatch ends when its work is done, not when every worker has shown up. A worker whose core is
//     busy with another program is not waited for; the others have taken its share. Long waits yield the core.
// ============================================================================
class ThreadPool {
public:
    explicit ThreadPool(const HardwareProfile& hw);
    ~ThreadPool();

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    std::size_t   num_workers() const noexcept  { return workers_.size(); }

    // The thread that creates a pool or runs work on it is pinned to the fastest core, and on Linux every thread it starts later
    // inherits that. Call this in a thread that is done with the engine, before it starts others: they would all compete with
    // worker 0. Running work on a pool pins the thread again.
    static void unpin_current_thread() noexcept;
    bool          no_sleep() const noexcept     { return no_sleep_; }
    std::size_t   steal_subchunks() const noexcept { return steal_subchunks_; }
    void          set_steal_subchunks(std::size_t n) noexcept { steal_subchunks_ = n < 1 ? 1 : (n > 16 ? 16 : n); }
    bool          numa_aware() const noexcept   { return numa_aware_; }
    std::size_t   numa_nodes() const noexcept   { return numa_nodes_; }
    std::uint32_t worker_numa_node(std::size_t wid) const noexcept {
        return wid < workers_.size() ? workers_[wid].numa_node : 0;
    }

    // Park no_sleep spinning workers while a UMA accelerator executes heavy kernels
    // so the shared chip TDP goes 100% to the GPU/NPU instead of CPU spin-waits.
    void set_accel_yield(bool yield) noexcept;

    class ScopedAccelYield {
    public:
        ScopedAccelYield(ThreadPool& pool, bool enable = true) noexcept
            : pool_(pool), active_(enable && pool.no_sleep() && pool.num_workers() > 1) {
            if (active_) pool_.set_accel_yield(true);
        }
        ~ScopedAccelYield() {
            if (active_) pool_.set_accel_yield(false);
        }
        ScopedAccelYield(const ScopedAccelYield&) = delete;
        ScopedAccelYield& operator=(const ScopedAccelYield&) = delete;
    private:
        ThreadPool& pool_;
        bool active_ = false;
    };

    // Dynamic P/E-weighted work-stealing parallel_for over [0, total_items).
    // `fn(std::size_t begin, std::size_t end, std::size_t worker_id)`
    template <typename Fn>
    void parallel_for(std::size_t total_items,
                      std::size_t min_grain,
                      std::size_t requested_threads,
                      Fn&& fn) {
        parallel_for_stealing(total_items, min_grain, requested_threads, false, std::forward<Fn>(fn));
    }

    // Cache-friendly P/E-weighted static-first contiguous partitioning WITH automatic
    // work-stealing fallback whenever a core finishes early -> 100% utilization!
    template <typename Fn>
    void parallel_for_static(std::size_t total_items,
                             std::size_t grain,
                             std::size_t requested_threads,
                             Fn&& fn) {
        parallel_for_stealing(total_items, grain, requested_threads, true, std::forward<Fn>(fn));
    }

    // Runs fn once on each of the requested workers, all at the same time, and waits for every one of them. For measuring and
    // for first touch; work that any worker can do belongs in parallel_for, which does not wait for a delayed worker.
    template <typename Fn>
    void parallel_workers(std::size_t requested_threads, Fn&& fn) {
        std::size_t active = resolve_active(requested_threads);
        if (active <= 1) {
            fn(0, 1);
            return;
        }
        auto task = [&](std::size_t wid) { fn(wid, active); };
        using Closure = decltype(task);
        dispatch_team(active,
                      [](void* ctx, std::size_t wid) { (*static_cast<Closure*>(ctx))(wid); },
                      &task, true);
    }

private:
    struct alignas(64) WorkSlot {
        std::atomic<std::size_t> next{0};
        std::size_t end = 0;
    };

    std::size_t resolve_active(std::size_t requested_threads) const noexcept {
        std::size_t req = requested_threads;
        if (req == 0 && cfg::kThreads > 0) req = cfg::kThreads;
        return req == 0 ? workers_.size() : std::min(req, workers_.size());
    }

    template <typename Fn>
    void parallel_for_stealing(std::size_t total_items,
                               std::size_t grain,
                               std::size_t requested_threads,
                               bool coarse_owner_chunks,
                               Fn&& fn) {
        if (total_items == 0) return;
        if (grain == 0) grain = 1;
        std::size_t active = resolve_active(requested_threads);
        const std::size_t total_blocks = (total_items + grain - 1) / grain;
        active = std::min(active, total_blocks);
        if (active <= 1) {
            fn(0, total_items, 0);
            return;
        }

        // Dynamic fallback for >64 worker systems
        if (active > 64) {
            double total_weight = 0.0;
            for (std::size_t i = 0; i < active; ++i) total_weight += workers_[i].speed_weight;
            if (total_weight <= 0.0) total_weight = static_cast<double>(active);
            alignas(64) std::atomic<std::size_t> cursor{0};
            auto task = [&](std::size_t wid) {
                const double share = workers_[wid].speed_weight / total_weight;
                while (true) {
                    std::size_t cur = cursor.load(std::memory_order_relaxed);
                    if (cur >= total_items) break;
                    std::size_t chunk = static_cast<std::size_t>(static_cast<double>(total_items - cur) * share * 0.5);
                    chunk = std::max(grain, (chunk / grain) * grain);
                    std::size_t begin = cursor.fetch_add(chunk, std::memory_order_relaxed);
                    if (begin >= total_items) break;
                    fn(begin, std::min(begin + chunk, total_items), wid);
                }
            };
            using Closure = decltype(task);
            dispatch_team(active, [](void* ctx, std::size_t wid) { (*static_cast<Closure*>(ctx))(wid); }, &task);
            return;
        }

        // Precompute P:E-weighted contiguous initial ranges into per-worker WorkSlots
        double total_weight = 0.0;
        for (std::size_t i = 0; i < active; ++i) total_weight += workers_[i].speed_weight;
        if (total_weight <= 0.0) total_weight = static_cast<double>(active);

        WorkSlot slots[64];
        std::size_t prev = 0;
        double cum_w = 0.0;
        for (std::size_t i = 0; i < active; ++i) {
            cum_w += workers_[i].speed_weight;
            std::size_t next_pos = total_items;
            if (i + 1 < active) {
                std::size_t raw_blk = static_cast<std::size_t>(
                    (cum_w / total_weight) * static_cast<double>(total_blocks) + 0.5);
                next_pos = std::clamp(raw_blk * grain, prev, total_items);
            }
            slots[i].next.store(prev, std::memory_order_relaxed);
            slots[i].end = next_pos;
            prev = next_pos;
        }

        auto worker_task = [&](std::size_t wid) {
            auto run_slot_chunk = [&](std::size_t target, bool stealing) -> bool {
                WorkSlot& s = slots[target];
                std::size_t cur = s.next.load(std::memory_order_relaxed);
                if (cur >= s.end) return false;
                std::size_t rem = s.end - cur;
                std::size_t chunk;
                if (stealing) {
                    // Steal half of remaining victim work (aligned to grain)
                    std::size_t half = std::max(grain, ((rem / 2) / grain) * grain);
                    chunk = std::min(rem, half);
                } else if (coarse_owner_chunks) {
                    // Profiled local sub-chunks (default 4) keep atomic overhead near zero while still
                    // permitting late-stage steals (drex_probe sweeps {1, 2, 4, 8} per machine)
                    std::size_t q = std::max(grain, ((rem / steal_subchunks_) / grain) * grain);
                    chunk = (rem <= grain * 2) ? rem : std::min(rem, q);
                } else {
                    std::size_t h = std::max(grain, ((rem / 2) / grain) * grain);
                    chunk = (rem <= grain) ? rem : std::min(rem, h);
                }
                std::size_t begin = s.next.fetch_add(chunk, std::memory_order_relaxed);
                if (begin >= s.end) return false;
                fn(begin, std::min(begin + chunk, s.end), wid);
                return true;
            };

            // 1. Process own P/E-weighted queue first for spatial cache locality
            while (run_slot_chunk(wid, false)) {}

            // 2. Work-stealing loop: NUMA-local-first when multi-socket NUMA is active,
            //    crossing sockets only when all local-NUMA peers are empty!
            const std::uint32_t my_node = workers_[wid].numa_node;
            while (true) {
                std::size_t best_local_victim  = wid, best_local_rem  = 0;
                std::size_t best_remote_victim = wid, best_remote_rem = 0;
                for (std::size_t off = 1; off < active; ++off) {
                    std::size_t v = (wid + off) % active;
                    std::size_t c = slots[v].next.load(std::memory_order_relaxed);
                    if (c < slots[v].end) {
                        std::size_t r = slots[v].end - c;
                        if (!numa_aware_ || numa_nodes_ <= 1 || workers_[v].numa_node == my_node) {
                            if (r > best_local_rem) {
                                best_local_rem    = r;
                                best_local_victim = v;
                            }
                        } else if (r > best_remote_rem) {
                            best_remote_rem    = r;
                            best_remote_victim = v;
                        }
                    }
                }
                if (best_local_rem > 0) {
                    (void)run_slot_chunk(best_local_victim, true);
                } else if (best_remote_rem > 0) {
                    (void)run_slot_chunk(best_remote_victim, true);
                } else {
                    break;
                }
            }
        };

        using Closure = decltype(worker_task);
        dispatch_team(active,
                      [](void* ctx, std::size_t wid) { (*static_cast<Closure*>(ctx))(wid); },
                      &worker_task);
    }

    using TaskFn = void (*)(void*, std::size_t);

    struct WorkerMeta {
        std::uint32_t os_cpu_id = 0;
        std::uint32_t numa_node = 0;
        CoreKind kind = CoreKind::Performance;
        double speed_weight = 1.0;
        std::uint16_t processor_group = 0;
    };

    // `everyone`: wait for all workers of the team. Otherwise only for those that have started when worker 0 returns, so
    // fn(ctx, 0) may only return when no work is left to claim.
    void dispatch_team(std::size_t active_threads, TaskFn fn, void* ctx, bool everyone = false);
    void worker_loop(std::size_t worker_id);
    static void pin_current_thread(std::uint32_t os_cpu_id, std::uint16_t processor_group = 0) noexcept;

    std::vector<WorkerMeta> workers_;
    std::vector<std::thread> threads_; // workers_[1..N-1]; worker 0 is caller thread
    bool no_sleep_ = cfg::kNoSleep;
    bool numa_aware_ = cfg::kNumaAware;
    std::size_t steal_subchunks_ = cfg::kStealSubchunks;   // owner sub-chunks per stealing dispatch
    std::size_t numa_nodes_ = 1;
    std::uint64_t pool_id_ = 0;

    // Ring-buffered per-generation slots eliminate partial-team data races between consecutive dispatches
    static constexpr std::size_t kDispatchSlots = 16;
    struct alignas(64) DispatchSlot {
        TaskFn fn = nullptr;                      // fn and ctx may be read only after joining
        void*  ctx = nullptr;
        std::atomic<std::size_t> active_threads{0};
        std::atomic<std::uint64_t> state{0};      // generation << 16 | kClosed | workers that joined
        alignas(64) std::atomic<std::size_t> completed{0};
    };
    static constexpr std::uint64_t kClosed = 0x8000, kJoined = 0x7FFF;

    alignas(64) std::atomic<std::uint64_t> generation_{0};
    alignas(64) std::atomic<std::size_t> parked_count_{0};
    alignas(64) std::atomic<bool> accel_yield_{false};
    alignas(64) std::atomic<bool> stop_{false};
    DispatchSlot slots_[kDispatchSlots];

    std::mutex sleep_mtx_;
    std::condition_variable sleep_cv_;
};

} // namespace drex
