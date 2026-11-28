#include "kai/core/parallel.hpp"

#include <algorithm>
#include <chrono>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define KAI_CPU_PAUSE() _mm_pause()
#elif defined(__aarch64__)
#define KAI_CPU_PAUSE() asm volatile("yield" ::: "memory")
#else
#define KAI_CPU_PAUSE() std::this_thread::yield()
#endif

namespace kai {

void ThreadPool::pin_current_thread(std::uint32_t os_cpu_id) noexcept {
#if defined(_WIN32)
    if (os_cpu_id < 64) {
        SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR{1} << os_cpu_id));
    }
#elif defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (os_cpu_id < CPU_SETSIZE) {
        CPU_SET(os_cpu_id, &set);
        pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &set);
    }
#else
    (void)os_cpu_id;
#endif
}

ThreadPool::ThreadPool(const HardwareProfile& hw) {
    workers_.reserve(hw.cores.size());
    for (const auto& c : hw.cores) {
        workers_.push_back(WorkerMeta{c.os_cpu_id, c.numa_node, c.kind, c.speed_weight});
    }
    if (workers_.empty()) {
        workers_.push_back(WorkerMeta{0, 0, CoreKind::Performance, 1.0});
    }

    // Sort P-cores first (highest speed_weight first), then by NUMA node & CPU id.
    // This guarantees that partial-thread ops (e.g. decode GEMV or small layers)
    // automatically run on the fastest P-cores!
    std::stable_sort(workers_.begin(), workers_.end(), [](const WorkerMeta& a, const WorkerMeta& b) {
        if (a.kind != b.kind) return a.kind == CoreKind::Performance;
        if (a.speed_weight != b.speed_weight) return a.speed_weight > b.speed_weight;
        if (a.numa_node != b.numa_node) return a.numa_node < b.numa_node;
        return a.os_cpu_id < b.os_cpu_id;
    });

    // Pin caller thread (worker 0) to the fastest physical P-core so Windows never
    // schedules worker 0 onto an SMT hyperthread sibling of workers 1..N-1!
    pin_current_thread(workers_[0].os_cpu_id);

    // Spawn worker threads 1 .. N-1 (worker 0 runs inline on the calling thread)
    threads_.reserve(workers_.size() > 1 ? workers_.size() - 1 : 0);
    for (std::size_t i = 1; i < workers_.size(); ++i) {
        threads_.emplace_back([this, i]() { worker_loop(i); });
    }
}

ThreadPool::~ThreadPool() {
    stop_.store(true, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(sleep_mtx_);
        generation_.fetch_add(1, std::memory_order_release);
    }
    sleep_cv_.notify_all();
    for (auto& t : threads_) {
        if (t.joinable()) t.join();
    }
}

void ThreadPool::dispatch_team(std::size_t active_threads, TaskFn fn, void* ctx) {
    current_fn_  = fn;
    current_ctx_ = ctx;
    active_count_.store(active_threads, std::memory_order_relaxed);
    completed_.store(0, std::memory_order_relaxed);

    // Lock-free wakeup fast path: only touch sleep_mtx_ / notify_all() if a worker actually parked!
    generation_.fetch_add(1, std::memory_order_seq_cst);
    if (parked_count_.load(std::memory_order_seq_cst) > 0) {
        {
            std::lock_guard<std::mutex> lk(sleep_mtx_);
        }
        sleep_cv_.notify_all();
    }

    // Execute worker 0 inline on caller thread
    fn(ctx, 0);

    // Wait for workers 1 .. active_threads-1 to finish
    const std::size_t need = active_threads - 1;
    while (completed_.load(std::memory_order_acquire) < need) {
        KAI_CPU_PAUSE();
    }
    current_fn_  = nullptr;
    current_ctx_ = nullptr;
}

void ThreadPool::worker_loop(std::size_t worker_id) {
    pin_current_thread(workers_[worker_id].os_cpu_id);

    std::uint64_t seen_gen = 0;
    constexpr int kSpinIterations = 12000;

    while (true) {
        // Fast spin-wait keeps workers hot across layers & consecutive decoded tokens
        bool woke = false;
        for (int s = 0; s < kSpinIterations; ++s) {
            if (generation_.load(std::memory_order_acquire) != seen_gen) {
                woke = true;
                break;
            }
            KAI_CPU_PAUSE();
        }

        if (!woke) {
            parked_count_.fetch_add(1, std::memory_order_seq_cst);
            std::unique_lock<std::mutex> lk(sleep_mtx_);
            sleep_cv_.wait(lk, [&]() {
                return generation_.load(std::memory_order_acquire) != seen_gen ||
                       stop_.load(std::memory_order_acquire);
            });
            parked_count_.fetch_sub(1, std::memory_order_relaxed);
        }

        if (stop_.load(std::memory_order_acquire)) return;

        seen_gen = generation_.load(std::memory_order_acquire);
        std::size_t active = active_count_.load(std::memory_order_relaxed);
        if (worker_id < active) {
            current_fn_(current_ctx_, worker_id);
            completed_.fetch_add(1, std::memory_order_release);
        }
    }
}

} // namespace kai
