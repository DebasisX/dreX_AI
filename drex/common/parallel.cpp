#include "drex/common/parallel.hpp"

#include <algorithm>
#include <chrono>
#include <mutex>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

namespace drex {
namespace {

struct DrexPowerThrottlingState {
    DWORD Version;
    DWORD ControlMask;
    DWORD StateMask;
};

using FnSetProcessInformation = BOOL (WINAPI*)(HANDLE, int, LPVOID, DWORD);
using FnSetThreadInformation  = BOOL (WINAPI*)(HANDLE, int, LPVOID, DWORD);

inline void disable_win_power_throttling_process() noexcept {
    static std::once_flag once;
    std::call_once(once, []() noexcept {
        HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
        if (!k32) return;
        auto fn = reinterpret_cast<FnSetProcessInformation>(
            GetProcAddress(k32, "SetProcessInformation"));
        if (!fn) return;
        DrexPowerThrottlingState st{1u, 1u | 4u, 0u}; // EXECUTION_SPEED | IGNORE_TIMER_RESOLUTION = 0 (disable EcoQoS)
        fn(GetCurrentProcess(), 4 /* ProcessPowerThrottling */, &st, sizeof(st));
    });
}

inline void disable_win_power_throttling_thread() noexcept {
    HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
    if (!k32) return;
    auto fn = reinterpret_cast<FnSetThreadInformation>(
        GetProcAddress(k32, "SetThreadInformation"));
    if (!fn) return;
    DrexPowerThrottlingState st{1u, 1u, 0u}; // THREAD_POWER_THROTTLING_EXECUTION_SPEED = 0 (high QoS)
    fn(GetCurrentThread(), 3 /* ThreadPowerThrottling */, &st, sizeof(st));
}

} // namespace
} // namespace drex
#elif defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define DREX_CPU_PAUSE() _mm_pause()
#elif defined(__aarch64__)
#define DREX_CPU_PAUSE() asm volatile("yield" ::: "memory")
#else
#define DREX_CPU_PAUSE() std::this_thread::yield()
#endif

namespace drex {

namespace {
// One step of a wait. After about 20 us it offers the core to other programs now and then: the thread waited for may need
// this very core, and would otherwise get it only when the time slice of the waiting thread ends (15 ms and more).
inline void wait_step(std::uint32_t& steps) noexcept {
    if (++steps > 512 && (steps & 63u) == 0) {
#if defined(_WIN32)
        SwitchToThread();
#elif defined(__linux__)
        sched_yield();
#else
        std::this_thread::yield();
#endif
    } else {
        DREX_CPU_PAUSE();
    }
}
} // namespace

#if defined(__linux__)
namespace {
// CPUs this process may use, read before the first thread is pinned
const cpu_set_t& process_cpus() noexcept {
    static const cpu_set_t set = [] { cpu_set_t s; CPU_ZERO(&s); (void)sched_getaffinity(0, sizeof(s), &s); return s; }();
    return set;
}
} // namespace
#endif

thread_local std::uint64_t tls_pinned_pool_id = 0;

void ThreadPool::unpin_current_thread() noexcept {
#if defined(__linux__)
    if (CPU_COUNT(&process_cpus()) > 0) (void)sched_setaffinity(0, sizeof(cpu_set_t), &process_cpus());
#endif
    tls_pinned_pool_id = 0;
}

void ThreadPool::pin_current_thread(std::uint32_t os_cpu_id, std::uint16_t processor_group) noexcept {
#if defined(_WIN32)
    disable_win_power_throttling_thread();
    GROUP_AFFINITY ga{};
    ga.Group = processor_group;
    ga.Mask  = (KAFFINITY{1} << (os_cpu_id % 64u));
    if (!SetThreadGroupAffinity(GetCurrentThread(), &ga, nullptr) && os_cpu_id < 64u) {
        SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR{1} << os_cpu_id));
    }
#elif defined(__linux__)
    (void)processor_group;
    auto bind_set = [](std::size_t sz, const cpu_set_t* set) noexcept {
#  if defined(__ANDROID__)
        sched_setaffinity(0, sz, set);
#  else
        pthread_setaffinity_np(pthread_self(), sz, set);
#  endif
    };
    if (os_cpu_id < CPU_SETSIZE) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(os_cpu_id, &set);
        bind_set(sizeof(cpu_set_t), &set);
    } else {
        std::size_t alloc_sz = CPU_ALLOC_SIZE(os_cpu_id + 1);
        cpu_set_t* set = CPU_ALLOC(os_cpu_id + 1);
        if (set) {
            CPU_ZERO_S(alloc_sz, set);
            CPU_SET_S(os_cpu_id, alloc_sz, set);
            bind_set(alloc_sz, set);
            CPU_FREE(set);
        }
    }
#else
    (void)os_cpu_id;
    (void)processor_group;
#endif
}

ThreadPool::ThreadPool(const HardwareProfile& hw)
    : no_sleep_(hw.no_sleep),
      numa_aware_(hw.numa_aware),
      numa_nodes_(std::max<std::size_t>(1, hw.numa_nodes)) {
    set_steal_subchunks(hw.threadpool.steal_subchunks);
#if defined(_WIN32)
    disable_win_power_throttling_process();
#endif
    static std::atomic<std::uint64_t> next_pool_id{1};
    pool_id_ = next_pool_id.fetch_add(1, std::memory_order_relaxed);
#if defined(__ANDROID__)
    no_sleep_ = false;
#endif
    workers_.reserve(hw.cores.size());
    for (const auto& c : hw.cores) {
        double w = c.speed_weight;
        if (c.kind == CoreKind::Efficiency && hw.e_to_p_ratio > 0.0) {
            w = hw.e_to_p_ratio;
        }
        workers_.push_back(WorkerMeta{c.os_cpu_id, c.numa_node, c.kind, w, c.processor_group});
    }
    if (workers_.empty()) {
        workers_.push_back(WorkerMeta{0, 0, CoreKind::Performance, 1.0, 0});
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

    if (hw.optimal_gemm_threads > 0 && hw.optimal_gemm_threads < workers_.size()) {
        workers_.resize(hw.optimal_gemm_threads);
    } else if constexpr (cfg::kThreads > 0) {
        if (cfg::kThreads < workers_.size()) {
            workers_.resize(cfg::kThreads);
        }
    }

#if defined(__linux__)
    (void)process_cpus();
#endif
    // Pin caller thread (worker 0) to the fastest physical P-core so Windows never
    // schedules worker 0 onto an SMT hyperthread sibling of workers 1..N-1!
    pin_current_thread(workers_[0].os_cpu_id, workers_[0].processor_group);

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

void ThreadPool::dispatch_team(std::size_t active_threads, TaskFn fn, void* ctx, bool everyone) {
    if (active_threads <= 1) {
        fn(ctx, 0);
        return;
    }
    if (tls_pinned_pool_id != pool_id_ && !workers_.empty()) {
        pin_current_thread(workers_[0].os_cpu_id, workers_[0].processor_group);
        tls_pinned_pool_id = pool_id_;
    }

    const std::uint64_t next_gen = generation_.load(std::memory_order_relaxed) + 1;
    DispatchSlot& slot = slots_[next_gen & (kDispatchSlots - 1)];
    slot.fn             = fn;
    slot.ctx            = ctx;
    slot.active_threads.store(active_threads, std::memory_order_relaxed);
    slot.completed.store(0, std::memory_order_relaxed);
    slot.state.store(next_gen << 16, std::memory_order_release);

    // Lock-free wakeup fast path: only touch sleep_mtx_ / notify_all() if a worker actually parked!
    generation_.store(next_gen, std::memory_order_seq_cst);
    if (parked_count_.load(std::memory_order_seq_cst) > 0) {
        {
            std::lock_guard<std::mutex> lk(sleep_mtx_);
        }
        sleep_cv_.notify_all();
    }

    // Execute worker 0 inline on caller thread
    fn(ctx, 0);

    // Nothing is left to claim: wait for the workers that are still busy, not for those that never came
    const std::size_t need = everyone ? active_threads - 1
                                      : static_cast<std::size_t>(slot.state.fetch_or(kClosed, std::memory_order_acq_rel) & kJoined);
    for (std::uint32_t steps = 0; slot.completed.load(std::memory_order_acquire) < need;) wait_step(steps);
}

void ThreadPool::set_accel_yield(bool yield) noexcept {
    if (!no_sleep_ || workers_.size() <= 1) return;
    if (!yield) {
        accel_yield_.store(false, std::memory_order_seq_cst);
        if (parked_count_.load(std::memory_order_seq_cst) > 0) {
            {
                std::lock_guard<std::mutex> lk(sleep_mtx_);
            }
            sleep_cv_.notify_all();
        }
    } else {
        accel_yield_.store(true, std::memory_order_seq_cst);
    }
}

void ThreadPool::worker_loop(std::size_t worker_id) {
    pin_current_thread(workers_[worker_id].os_cpu_id, workers_[worker_id].processor_group);

    std::uint64_t seen_gen = 0;
    constexpr auto kIdleBeforePark = std::chrono::milliseconds(200);
#if defined(__ANDROID__)
    constexpr int kSpinIterations = 40000;
#else
    constexpr int kSpinIterations = 12000;
#endif

    while (true) {
        bool woke = false;
        if (no_sleep_) {
            // Always-Active Mode: keep spinning between operators and tokens, so that a dispatch finds
            // every worker awake. Park only while a UMA GPU needs the power budget, or after a pause far
            // longer than any gap inside a generation: an idle engine must not heat the machine.
            auto idle_since = std::chrono::steady_clock::now();
            std::uint32_t spins = 0, steps = 0;
            bool idle = false;
            while (!stop_.load(std::memory_order_acquire)) {
                if ((++spins & 0xFFFu) == 0) idle = std::chrono::steady_clock::now() - idle_since > kIdleBeforePark;
                if (generation_.load(std::memory_order_acquire) != seen_gen) {
                    woke = true;
                    break;
                }
                if (idle || accel_yield_.load(std::memory_order_acquire)) {
                    parked_count_.fetch_add(1, std::memory_order_seq_cst);
                    {
                        std::unique_lock<std::mutex> lk(sleep_mtx_);
                        sleep_cv_.wait(lk, [&]() {
                            return generation_.load(std::memory_order_acquire) != seen_gen ||
                                   (!idle && !accel_yield_.load(std::memory_order_acquire)) ||
                                   stop_.load(std::memory_order_acquire);
                        });
                    }
                    parked_count_.fetch_sub(1, std::memory_order_relaxed);
                    if (generation_.load(std::memory_order_acquire) != seen_gen) {
                        woke = true;
                        break;
                    }
                    continue;
                }
                wait_step(steps);
            }
            if (stop_.load(std::memory_order_acquire)) return;
        } else {
            // Hybrid spin-then-park fallback when DREX_NO_SLEEP=0
            std::uint32_t steps = 0;
            for (int s = 0; s < kSpinIterations; ++s) {
                if (generation_.load(std::memory_order_acquire) != seen_gen) {
                    woke = true;
                    break;
                }
                wait_step(steps);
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
        }

        if (stop_.load(std::memory_order_acquire)) return;

        const std::uint64_t cur_gen = generation_.load(std::memory_order_acquire);
        seen_gen = cur_gen;
        DispatchSlot& slot = slots_[cur_gen & (kDispatchSlots - 1)];
        std::uint64_t state = slot.state.load(std::memory_order_acquire);
        bool joined = false;
        while (!joined && (state >> 16) == cur_gen && !(state & kClosed) &&
               worker_id < slot.active_threads.load(std::memory_order_relaxed))
            joined = slot.state.compare_exchange_weak(state, state + 1, std::memory_order_acq_rel, std::memory_order_acquire);
        if (joined) {
            slot.fn(slot.ctx, worker_id);
            slot.completed.fetch_add(1, std::memory_order_release);
        }
    }
}

} // namespace drex
