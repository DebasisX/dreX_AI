#pragma once

#include "kai/core/hw_profile.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace kai {

// ============================================================================
// Persistent NUMA + P/E-Core-Aware Dynamic Work-Stealing Thread Pool
//
// Key strategies for ultimate CPU LLM throughput:
//  1. 1 worker pinned per physical core (P-cores ordered first so low-thread
//     ops always land on fast P-cores!).
//  2. Spin-wait briefly (~150us) before parking on CV -> sub-microsecond
//     dispatch latency between transformer layers.
//  3. Weighted Guided-Dynamic Partitioning:
//     - Each worker has a measured `speed_weight` (1.0 for P-core, ~0.55 for E-core).
//     - Chunks are dynamically grabbed from an atomic cursor sized proportionally
//       to `remaining * (worker_weight / total_weight) * 0.5`, decaying smoothly
//       down to `min_grain`.
//     - Result: P-cores get larger contiguous cache-friendly chunks, E-cores get
//       proportionally smaller chunks, and all cores finish at the exact same
//       instant with zero straggler tail!
// ============================================================================
class ThreadPool {
public:
    explicit ThreadPool(const HardwareProfile& hw);
    ~ThreadPool();

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    std::size_t num_workers() const noexcept { return workers_.size(); }

    // Dynamic P/E-weighted parallel_for over [0, total_items).
    // `fn(std::size_t begin, std::size_t end, std::size_t worker_id)`
    template <typename Fn>
    void parallel_for(std::size_t total_items,
                      std::size_t min_grain,
                      std::size_t requested_threads,
                      Fn&& fn) {
        if (total_items == 0) return;
        std::size_t active = requested_threads == 0
            ? workers_.size()
            : std::min(requested_threads, workers_.size());
        if (active <= 1 || total_items <= min_grain) {
            fn(0, total_items, 0);
            return;
        }

        // Precompute total speed weight of active workers (P-cores are first!)
        double total_weight = 0.0;
        for (std::size_t i = 0; i < active; ++i) {
            total_weight += workers_[i].speed_weight;
        }
        if (total_weight <= 0.0) total_weight = static_cast<double>(active);

        alignas(64) std::atomic<std::size_t> cursor{0};

        auto worker_task = [&](std::size_t wid) {
            const double my_share = workers_[wid].speed_weight / total_weight;
            while (true) {
                std::size_t cur = cursor.load(std::memory_order_relaxed);
                if (cur >= total_items) break;
                std::size_t rem = total_items - cur;

                // Guided weighted chunk: big cache-friendly blocks early, fine tail late
                std::size_t chunk = static_cast<std::size_t>(static_cast<double>(rem) * my_share * 0.6);
                // Snap chunk to multiple of min_grain for clean vectorization & zero false sharing
                if (chunk < min_grain) {
                    chunk = min_grain;
                } else if (min_grain > 1) {
                    chunk = (chunk / min_grain) * min_grain;
                    if (chunk == 0) chunk = min_grain;
                }

                std::size_t begin = cursor.fetch_add(chunk, std::memory_order_relaxed);
                if (begin >= total_items) break;
                std::size_t end = std::min(begin + chunk, total_items);
                fn(begin, end, wid);
            }
        };

        using Closure = decltype(worker_task);
        dispatch_team(active,
                      [](void* ctx, std::size_t wid) { (*static_cast<Closure*>(ctx))(wid); },
                      &worker_task);
    }

    // Zero-atomic-contention P/E-speed-weighted contiguous static partitioning over [0, total_items).
    // Ideal for uniform-row-cost bandwidth-bound GEMV / fused QKV / SwiGLU / Argmax where each
    // core streams one contiguous slice of weight rows without atomic cursor bounces.
    template <typename Fn>
    void parallel_for_static(std::size_t total_items,
                             std::size_t grain,
                             std::size_t requested_threads,
                             Fn&& fn) {
        if (total_items == 0) return;
        if (grain == 0) grain = 1;
        std::size_t active = requested_threads == 0
            ? workers_.size()
            : std::min(requested_threads, workers_.size());
        const std::size_t total_blocks = (total_items + grain - 1) / grain;
        active = std::min(active, total_blocks);
        if (active <= 1) {
            fn(0, total_items, 0);
            return;
        }

        double total_weight = 0.0;
        for (std::size_t i = 0; i < active; ++i) {
            total_weight += workers_[i].speed_weight;
        }
        if (total_weight <= 0.0) total_weight = static_cast<double>(active);

        // Precompute exact contiguous [b_i, e_i) ranges on stack (up to 64 workers, fallback dynamic)
        if (active > 64) {
            parallel_for(total_items, grain, active, std::forward<Fn>(fn));
            return;
        }
        std::size_t bounds[65];
        bounds[0] = 0;
        double cum_w = 0.0;
        for (std::size_t i = 0; i < active; ++i) {
            cum_w += workers_[i].speed_weight;
            if (i + 1 == active) {
                bounds[i + 1] = total_items;
            } else {
                std::size_t raw_blk = static_cast<std::size_t>(
                    (cum_w / total_weight) * static_cast<double>(total_blocks) + 0.5);
                std::size_t pos = std::min(raw_blk * grain, total_items);
                bounds[i + 1] = std::max(bounds[i], pos);
            }
        }

        auto worker_task = [&](std::size_t wid) {
            std::size_t b = bounds[wid];
            std::size_t e = bounds[wid + 1];
            if (b < e) fn(b, e, wid);
        };

        using Closure = decltype(worker_task);
        dispatch_team(active,
                      [](void* ctx, std::size_t wid) { (*static_cast<Closure*>(ctx))(wid); },
                      &worker_task);
    }

    // Simple per-worker invocation (e.g., for parallel argmax reduction across workers)
    template <typename Fn>
    void parallel_workers(std::size_t requested_threads, Fn&& fn) {
        std::size_t active = requested_threads == 0
            ? workers_.size()
            : std::min(requested_threads, workers_.size());
        if (active <= 1) {
            fn(0, 1);
            return;
        }
        auto task = [&](std::size_t wid) { fn(wid, active); };
        using Closure = decltype(task);
        dispatch_team(active,
                      [](void* ctx, std::size_t wid) { (*static_cast<Closure*>(ctx))(wid); },
                      &task);
    }

private:
    using TaskFn = void (*)(void*, std::size_t);

    struct WorkerMeta {
        std::uint32_t os_cpu_id = 0;
        std::uint32_t numa_node = 0;
        CoreKind kind = CoreKind::Performance;
        double speed_weight = 1.0;
    };

    void dispatch_team(std::size_t active_threads, TaskFn fn, void* ctx);
    void worker_loop(std::size_t worker_id);
    static void pin_current_thread(std::uint32_t os_cpu_id) noexcept;

    std::vector<WorkerMeta> workers_;
    std::vector<std::thread> threads_; // workers_[1..N-1]; worker 0 is caller thread

    // Lock-free generation barrier with spin-then-park (skips mutex+CV when parked_count_ == 0!)
    alignas(64) std::atomic<std::uint64_t> generation_{0};
    alignas(64) std::atomic<std::size_t> active_count_{0};
    alignas(64) std::atomic<std::size_t> completed_{0};
    alignas(64) std::atomic<std::size_t> parked_count_{0};
    alignas(64) std::atomic<bool> stop_{false};

    TaskFn current_fn_  = nullptr;
    void*  current_ctx_ = nullptr;

    std::mutex sleep_mtx_;
    std::condition_variable sleep_cv_;
};

} // namespace kai
