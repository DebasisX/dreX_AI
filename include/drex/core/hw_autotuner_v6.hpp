#pragma once

// ============================================================================
// DREX v6 Universal Profile-Guided Autotuner stages (drex_probe Schema v6)
//
//   Stage 1  Memory hierarchy & thread pool : barrier latency, single-core BW,
//            steal sub-chunks, GEMV grain, NUMA remote/local, E/P bandwidth ratio
//   Stage 2  Per-dtype CPU microkernel policies : dual-stride (L1d-way aliased &
//            unaliased) GEMV NR x unroll x prefetch hint sweep, direct-BF16
//            activations, SwiGLU stream order, GEMV threads, GEMM MR/MC, VNNI-4
//            K tile, empirical raw -> VNNI-4 repack crossover M
//   Stage 3  Attention & KV cache : FlashGQA B_c, split-KV trigger / max splits,
//            prefill tile, measured attention GFLOP/s @ hd {64,128,256}, CPU
//            prefill chunk sweet spot
//   Stage 4  Deep per-accelerator autotuner : real upload / KV export cost,
//            sustained thermal derate, per-dtype kernel-variant & GEMV->GEMM
//            cutoff sweeps (through apply_tuned_profile), FlashAttention-2
//            GFLOP/s @ hd {64,128,256}, prefill chunk, NPU chunk_m & compile cost
//   Stage 5  Quantized (DP4A + VNNI) contention entries & multi-GPU P2P
//
// Every stage is coarse-to-fine pruned and time-guarded; every decision keeps
// the analytical default unless a candidate wins by a margin (>= 3 % unless
// noted), so a noisy probe never makes a host slower than an unprobed one.
// ============================================================================

#include "drex/core/gemm.hpp"
#include "drex/core/hw_profile.hpp"
#include "drex/core/kernels.hpp"
#include "drex/core/parallel.hpp"
#include "drex/core/planner.hpp"
#include "drex/core/quant_weights.hpp"
#include "drex/core/types.hpp"
#include "drex/hal/backend.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <future>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace drex::autotune_v6 {

// ----------------------------------------------------------------------------
// Options & shared helpers
// ----------------------------------------------------------------------------
struct V6Options {
    bool quick       = false;
    bool exhaustive  = false;
    bool mobile      = false;
    bool thermal     = true;
    bool verbose     = false;
    std::vector<std::string> dtypes;   // empty = all

    bool want(const std::string& key) const {
        if (dtypes.empty()) return true;
        return std::find(dtypes.begin(), dtypes.end(), key) != dtypes.end();
    }
    int reps() const noexcept { return quick ? 2 : (exhaustive ? 5 : 3); }
};

constexpr double kWinMargin = 1.03;   // a candidate must beat the incumbent by 3 %

using Clock = std::chrono::steady_clock;

inline double seconds_since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

// Best-of-N wall time (seconds) of `fn` after one warm-up call.
template <typename Fn>
inline double best_time(Fn&& fn, int reps) {
    fn();
    double best = 1e30;
    for (int i = 0; i < std::max(1, reps); ++i) {
        const auto t0 = Clock::now();
        fn();
        const double s = seconds_since(t0);
        if (s > 0.0 && s < best) best = s;
    }
    return best;
}

template <typename Fn>
inline double median_time(Fn&& fn, int reps) {
    std::vector<double> samples(std::max(3, reps));
    fn();
    for (double& sample : samples) {
        const auto t0 = Clock::now();
        fn();
        sample = seconds_since(t0);
    }
    std::sort(samples.begin(), samples.end());
    const auto mid = samples.size() / 2;
    return (samples[mid] + samples[(samples.size() - 1) / 2]) * 0.5;
}

// Cold working-set size: >= 2.5x L3 so streams come from DRAM, bounded to keep the probe fast
inline std::size_t cold_bytes(const HardwareProfile& hw, const V6Options& o) {
    const std::size_t lo = o.mobile ? (24ull << 20) : (48ull << 20);
    const std::size_t hi = o.mobile ? (64ull << 20) : (o.exhaustive ? (512ull << 20) : (192ull << 20));
    const std::size_t want = (std::max<std::size_t>(hw.l3_bytes, 4ull << 20) * 5) / 2;
    return std::clamp(want, lo, hi);
}

inline std::size_t round_up(std::size_t v, std::size_t m) { return ((v + m - 1) / m) * m; }

// Synthetic weight with valid block scales for every supported format (pack when requested)
inline QuantLinearWeight make_weight(WeightFormat fmt, std::size_t rows, std::size_t cols,
                                     std::vector<aligned_vector<std::uint8_t>>& arena, ThreadPool* tp) {
    auto push = [&](aligned_vector<std::uint8_t>&& v) -> const std::uint8_t* {
        arena.push_back(std::move(v));
        return arena.back().data();
    };
    switch (fmt) {
        case WeightFormat::F32: {
            aligned_vector<std::uint8_t> raw(rows * cols * sizeof(float));
            float* fp = reinterpret_cast<float*>(raw.data());
            std::fill(fp, fp + rows * cols, 0.02f);
            return QuantLinearWeight(fmt, push(std::move(raw)), rows, cols);
        }
        case WeightFormat::F16: {
            aligned_vector<std::uint8_t> raw(rows * cols * sizeof(std::uint16_t));
            std::uint16_t* hp = reinterpret_cast<std::uint16_t*>(raw.data());
            std::fill(hp, hp + rows * cols, std::uint16_t{0x2520});   // ~0.0205 in IEEE fp16
            return QuantLinearWeight(fmt, push(std::move(raw)), rows, cols);
        }
        case WeightFormat::BF16:
        case WeightFormat::BF16_VNNI2: {
            aligned_vector<std::uint8_t> raw(rows * cols * sizeof(bf16));
            bf16* bp = reinterpret_cast<bf16*>(raw.data());
            std::fill(bp, bp + rows * cols, bf16::from_float(0.02f));
            QuantLinearWeight base(WeightFormat::BF16, push(std::move(raw)), rows, cols);
            if (fmt == WeightFormat::BF16) return base;
            return convert_and_pack_weight(base, fmt, true, arena, tp);
        }
        case WeightFormat::Q8_VNNI4:
            return convert_and_pack_weight(make_weight(WeightFormat::GGUF_Q8_0, rows, cols, arena, tp), fmt, true, arena, tp);
        case WeightFormat::Q4_VNNI4:
            return convert_and_pack_weight(make_weight(WeightFormat::GGUF_Q4_0, rows, cols, arena, tp), fmt, true, arena, tp);
        default: break;
    }
    std::size_t be = 32, bb = 34;
    switch (fmt) {
        case WeightFormat::GGUF_Q8_0: be = 32;  bb = 34;  break;
        case WeightFormat::GGUF_Q4_0: be = 32;  bb = 18;  break;
        case WeightFormat::GGUF_Q5_0: be = 32;  bb = 22;  break;
        case WeightFormat::GGUF_Q4_K: be = 256; bb = 144; break;
        case WeightFormat::GGUF_Q5_K: be = 256; bb = 176; break;
        case WeightFormat::GGUF_Q6_K: be = 256; bb = 210; break;
        default: return QuantLinearWeight{};
    }
    const std::size_t nb = cols / be;
    aligned_vector<std::uint8_t> raw(rows * nb * bb, 0);
    for (std::size_t r = 0; r < rows * nb; ++r) {
        std::uint8_t* p = raw.data() + r * bb;
        if (fmt == WeightFormat::GGUF_Q6_K) { p[208] = 0x66u; p[209] = 0x2Eu; }
        else {
            p[0] = 0x66u; p[1] = 0x2Eu;
            if (fmt == WeightFormat::GGUF_Q4_K || fmt == WeightFormat::GGUF_Q5_K) p[4] = 0x11u;
        }
    }
    return QuantLinearWeight(fmt, push(std::move(raw)), rows, cols);
}

inline std::size_t block_elems(WeightFormat f) {
    switch (f) {
        case WeightFormat::GGUF_Q4_K: case WeightFormat::GGUF_Q5_K: case WeightFormat::GGUF_Q6_K: return 256;
        case WeightFormat::F32: case WeightFormat::F16: case WeightFormat::BF16: return 1;
        default: return 32;
    }
}

// Multi-threaded streaming read (GB/s) of `bytes` at `p` with `nt` pool workers
inline double stream_read_gbps(ThreadPool& pool, std::size_t nt, const std::uint8_t* p, std::size_t bytes, int reps) {
    constexpr std::size_t kBlk = 64 * 1024;
    const std::size_t nblk = bytes / kBlk;
    if (nblk == 0) return 0.0;
    static std::atomic<std::uint64_t> sink{0};
    auto run = [&] {
        pool.parallel_for_static(nblk, 1, nt, [&](std::size_t b0, std::size_t b1, std::size_t) {
            std::uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            const std::uint64_t* w = reinterpret_cast<const std::uint64_t*>(p + b0 * kBlk);
            const std::size_t n = (b1 - b0) * kBlk / 8;
            for (std::size_t i = 0; i + 4 <= n; i += 4) { a0 += w[i]; a1 += w[i + 1]; a2 += w[i + 2]; a3 += w[i + 3]; }
            sink.fetch_add(a0 + a1 + a2 + a3, std::memory_order_relaxed);
        });
    };
    const double s = best_time(run, reps);
    return s < 1e29 ? static_cast<double>(nblk * kBlk) / s / 1e9 : 0.0;
}

// Decode GEMV (M = 1) bandwidth (GB/s) for a weight through the real linear_quant path
inline double gemv_gbps(const RuntimePlanner& pl, ThreadPool& pool, const QuantLinearWeight& w,
                        double bpe, int reps) {
    const std::size_t N = w.rows, K = w.cols;
    aligned_vector<bf16> a(K, bf16::from_float(0.01f)), c(N);
    mdspan2d<const bf16> av(a.data(), 1, K);
    mdspan2d<bf16> cv(c.data(), 1, N);
    const double s = best_time([&] { ops::linear_quant_bf16_out(cv, av, w, nullptr, pl, pool); }, reps);
    return s < 1e29 ? static_cast<double>(N) * static_cast<double>(K) * bpe / s / 1e9 : 0.0;
}

inline double gemv_gbps_cold(const RuntimePlanner& pl, ThreadPool& pool,
                             const std::array<QuantLinearWeight, 2>& slabs, int reps) {
    const auto N = slabs[0].rows, K = slabs[0].cols;
    aligned_vector<bf16> a(K, bf16::from_float(0.01f)), c(N);
    mdspan2d<const bf16> av(a.data(), 1, K);
    mdspan2d<bf16> cv(c.data(), 1, N);
    std::size_t next = 0;
    const double s = median_time([&] {
        ops::linear_quant_bf16_out(cv, av, slabs[next], nullptr, pl, pool);
        next ^= 1;
    }, reps);
    return s > 0.0 ? static_cast<double>(N) * K * 2.0 / s / 1e9 : 0.0;
}

// GEMM GFLOP/s at M rows through the real linear_quant path
inline double gemm_gflops(const RuntimePlanner& pl, ThreadPool& pool, const QuantLinearWeight& w,
                          std::size_t M, int reps) {
    const std::size_t N = w.rows, K = w.cols;
    aligned_vector<bf16> a(M * K, bf16::from_float(0.01f)), c(M * N);
    mdspan2d<const bf16> av(a.data(), M, K);
    mdspan2d<bf16> cv(c.data(), M, N);
    const double s = best_time([&] { ops::linear_quant_bf16_out(cv, av, w, nullptr, pl, pool); }, reps);
    return s < 1e29 ? 2.0 * static_cast<double>(M * N * K) / s / 1e9 : 0.0;
}

// ----------------------------------------------------------------------------
// Stage 1: Memory hierarchy & thread-pool probe
// ----------------------------------------------------------------------------
inline void stage1_threadpool(HardwareProfile& hw, ThreadPool& pool, const V6Options& o) {
    const auto t_stage = Clock::now();
    auto& tp = hw.threadpool;
    const std::size_t nt = std::max<std::size_t>(1, pool.num_workers());

    // 1a. Fork/join barrier latency: empty static dispatches across every worker
    {
        const int n_disp = o.quick ? 40 : 200;
        auto run = [&] {
            for (int i = 0; i < n_disp; ++i) {
                pool.parallel_for_static(nt, 1, nt, [](std::size_t, std::size_t, std::size_t) {});
            }
        };
        const double s = best_time(run, 3);
        tp.barrier_latency_us = nt > 1 ? (s * 1e6 / n_disp) : 0.0;
    }

    // 1b. Single-core & all-core cold streaming bandwidth
    const std::size_t cbytes = cold_bytes(hw, o);
    std::unique_ptr<std::uint8_t[]> buf(new std::uint8_t[cbytes]);
    pool.parallel_for_static(cbytes / 4096, 16, nt, [&](std::size_t b0, std::size_t b1, std::size_t) {
        std::memset(buf.get() + b0 * 4096, 1, (b1 - b0) * 4096);   // first touch spread across workers
    });
    tp.single_core_gbps = stream_read_gbps(pool, 1, buf.get(), std::min<std::size_t>(cbytes, 64ull << 20), o.reps());
    const double all_gbps = stream_read_gbps(pool, nt, buf.get(), cbytes, o.reps());

    // 1c. Owner sub-chunks for static-first work stealing (decode GEMV dispatch shape)
    {
        std::vector<aligned_vector<std::uint8_t>> arena;
        const std::size_t K = 2048;
        const std::size_t N = round_up(std::max<std::size_t>(4096, cbytes / 2 / (K / 32 * 18)), 256);
        QuantLinearWeight w = make_weight(WeightFormat::GGUF_Q4_0, N, K, arena, &pool);
        RuntimePlanner pl(hw);
        const std::size_t def = tp.steal_subchunks ? tp.steal_subchunks : 4;
        pool.set_steal_subchunks(def);
        double best = gemv_gbps(pl, pool, w, 0.5625, o.reps());
        std::size_t best_s = def;
        for (std::size_t s : {std::size_t{1}, std::size_t{2}, std::size_t{4}, std::size_t{8}}) {
            if (s == def) continue;
            pool.set_steal_subchunks(s);
            const double g = gemv_gbps(pl, pool, w, 0.5625, o.reps());
            if (g > best * kWinMargin) { best = g; best_s = s; }
        }
        tp.steal_subchunks = best_s;
        pool.set_steal_subchunks(best_s);
    }

    // 1d. GEMV grain rows (F16 / plan.min_grain users): analytic (0) vs {16, 32, 64}
    if (!o.quick) {
        std::vector<aligned_vector<std::uint8_t>> arena;
        const std::size_t K = 1536;
        const std::size_t N = round_up(std::max<std::size_t>(4096, cbytes / 2 / (K * 2)), 64);
        QuantLinearWeight w = make_weight(WeightFormat::F16, N, K, arena, &pool);
        HardwareProfile trial = hw;
        trial.threadpool.gemv_grain_rows = 0;
        double best = gemv_gbps(RuntimePlanner(trial), pool, w, 2.0, o.reps());
        std::size_t best_g = 0;
        for (std::size_t g : {std::size_t{16}, std::size_t{32}, std::size_t{64}}) {
            trial.threadpool.gemv_grain_rows = g;
            const double v = gemv_gbps(RuntimePlanner(trial), pool, w, 2.0, o.reps());
            if (v > best * kWinMargin) { best = v; best_g = g; }
        }
        tp.gemv_grain_rows = best_g;
    }

    // 1e. NUMA remote / local bandwidth ratio (first-touch on node 1, read from node 0)
    if (hw.numa_nodes > 1 && !o.quick) {
        auto node_pool = [&](std::uint32_t node) -> std::unique_ptr<ThreadPool> {
            HardwareProfile sp = hw;
            sp.cores.clear();
            for (const auto& c : hw.cores) if (c.numa_node == node) sp.cores.push_back(c);
            if (sp.cores.empty()) return nullptr;
            sp.physical_cores = sp.cores.size();
            sp.no_sleep = false;
            return std::make_unique<ThreadPool>(sp);
        };
        auto p0 = node_pool(0), p1 = node_pool(1);
        if (p0 && p1) {
            const std::size_t bytes = std::min<std::size_t>(cbytes, 256ull << 20);
            std::unique_ptr<std::uint8_t[]> remote(new std::uint8_t[bytes]);
            std::unique_ptr<std::uint8_t[]> local(new std::uint8_t[bytes]);
            const std::size_t pg = bytes / 4096;
            p1->parallel_for_static(pg, 16, 0, [&](std::size_t b0, std::size_t b1, std::size_t) {
                std::memset(remote.get() + b0 * 4096, 2, (b1 - b0) * 4096);
            });
            p0->parallel_for_static(pg, 16, 0, [&](std::size_t b0, std::size_t b1, std::size_t) {
                std::memset(local.get() + b0 * 4096, 3, (b1 - b0) * 4096);
            });
            const double r = stream_read_gbps(*p0, p0->num_workers(), remote.get(), bytes, o.reps());
            const double l = stream_read_gbps(*p0, p0->num_workers(), local.get(), bytes, o.reps());
            if (l > 0.0 && r > 0.0) hw.numa_remote_bw_ratio = std::clamp(r / l, 0.05, 1.0);
        }
    }

    // 1f. Hybrid CPUs: single-core streaming bandwidth E vs P (compute ratio is measured by the legacy stage)
    if (hw.e_core_count > 0 && hw.p_core_count > 0 && !o.quick) {
        auto core_bw = [&](CoreKind kind) -> double {
            for (const auto& c : hw.cores) {
                if (c.kind != kind) continue;
                HardwareProfile sp = hw;
                sp.cores = {c};
                sp.physical_cores = 1;
                sp.no_sleep = false;
                ThreadPool one(sp);
                return stream_read_gbps(one, 1, buf.get(), std::min<std::size_t>(cbytes, 64ull << 20), o.reps());
            }
            return 0.0;
        };
        const double pbw = core_bw(CoreKind::Performance);
        const double ebw = core_bw(CoreKind::Efficiency);
        if (pbw > 0.0 && ebw > 0.0) hw.e_to_p_bw_ratio = std::clamp(ebw / pbw, 0.1, 1.5);
    }

    tp.no_sleep = hw.no_sleep;
    tp.tuned = true;
    if (o.verbose) {
        std::cout << std::fixed << std::setprecision(2)
                  << "  [Stage 1] barrier=" << tp.barrier_latency_us << " us, 1-core BW=" << tp.single_core_gbps
                  << " GB/s, all-core BW=" << all_gbps << " GB/s, steal_subchunks=" << tp.steal_subchunks
                  << ", gemv_grain=" << tp.gemv_grain_rows;
        if (hw.numa_nodes > 1) std::cout << ", numa_remote/local=" << hw.numa_remote_bw_ratio;
        if (hw.e_core_count > 0) std::cout << ", E/P BW=" << hw.e_to_p_bw_ratio;
        std::cout << " (" << seconds_since(t_stage) << " s)\n";
    }
}

// ----------------------------------------------------------------------------
// Stage 2: Per-dtype CPU microkernel policies
// ----------------------------------------------------------------------------
struct CpuPolicyTable {
    std::array<CpuDtypeKernelPolicy, kNumWeightFormats> pol{};
    std::array<bool, kNumWeightFormats> has{};
    std::array<double, kNumWeightFormats> dec_gbps{};          // unaliased decode GB/s (0 = not measured)
    std::array<double, kNumWeightFormats> dec_gbps_aliased{};  // aliased decode GB/s

    void set(WeightFormat f, const CpuDtypeKernelPolicy& p) {
        pol[static_cast<std::size_t>(f)] = p;
        has[static_cast<std::size_t>(f)] = true;
    }
    const CpuDtypeKernelPolicy* get(WeightFormat f) const {
        return has[static_cast<std::size_t>(f)] ? &pol[static_cast<std::size_t>(f)] : nullptr;
    }
};

inline RuntimePlanner planner_with(const HardwareProfile& hw, WeightFormat f, const CpuDtypeKernelPolicy& p) {
    RuntimePlanner pl(hw);
    pl.set_policy(f, p);
    return pl;
}

// Dual-stride GEMV sweep for F16 (NR x unroll x hint x distance x direct-BF16) and BF16 (NR x distance)
inline void sweep_dense_gemv(HardwareProfile& hw, ThreadPool& pool, const V6Options& o,
                             WeightFormat fmt, CpuDtypeKernelPolicy& pol, CpuPolicyTable& tab) {
    const std::size_t way = std::max<std::size_t>(1024, hw.l1d_way_bytes);
    const std::size_t K_alias = std::max<std::size_t>(512, way / 2);
    const std::size_t K_unalias = round_up(way * 3 / 4, 64);
    const std::size_t cb = std::max<std::size_t>(48ull << 20, hw.l3_bytes * 5 / 2);
    std::vector<aligned_vector<std::uint8_t>> arena;
    auto make_slabs = [&](std::size_t K) {
        arena.clear();
        const auto rows = round_up((cb + K * 2 - 1) / (K * 2), 64);
        return std::array<QuantLinearWeight, 2>{make_weight(fmt, rows, K, arena, &pool),
                                                make_weight(fmt, rows, K, arena, &pool)};
    };
    auto slabs = make_slabs(K_unalias);
    const int reps = o.reps();
    pol.tuned = true;
    auto score = [&](const CpuDtypeKernelPolicy& p) {
        return gemv_gbps_cold(planner_with(hw, fmt, p), pool, slabs, reps);
    };

    std::vector<std::size_t> nrs = (fmt == WeightFormat::F16)
        ? std::vector<std::size_t>{1, 2, 4, 8}
        : std::vector<std::size_t>{1, 4, 8};
    std::vector<std::size_t> unrolls = (fmt == WeightFormat::F16) ? std::vector<std::size_t>{4, 8} : std::vector<std::size_t>{pol.gemv_k_unroll};

    // Start from hardware prefetch even when the probe was built with a previous profile.
    pol.gemv_threads = 0;
    pol.gemv_prefetch_hint = PrefetchHint::None;
    pol.gemv_prefetch_bytes = 0;
    double best = score(pol);
    for (std::size_t nr : nrs) {
        for (std::size_t u : unrolls) {
            CpuDtypeKernelPolicy c = pol;
            c.gemv_nr = nr;
            c.gemv_k_unroll = u;
            if (c.gemv_nr == pol.gemv_nr && c.gemv_k_unroll == pol.gemv_k_unroll) continue;
            const double g = score(c);
            if (g > best * kWinMargin) { best = g; pol = c; }
        }
    }
    // Sweep prefetch on the winning NR / unroll for the active stride.
    auto sweep_prefetch = [&](bool aliased, double& incumbent) {
        std::vector<std::size_t> dists = o.exhaustive ? std::vector<std::size_t>{128, 256, 512, 1024}
                                       : (o.quick ? std::vector<std::size_t>{256} : std::vector<std::size_t>{256, 512});
        std::vector<PrefetchHint> hints = (fmt == WeightFormat::F16)
            ? std::vector<PrefetchHint>{PrefetchHint::T0, PrefetchHint::NTA}
            : std::vector<PrefetchHint>{PrefetchHint::T0};
        const CpuDtypeKernelPolicy base = pol;
        for (PrefetchHint h : hints) {
            for (std::size_t d : dists) {
                CpuDtypeKernelPolicy c = base;
                if (aliased) {
                    c.gemv_prefetch_hint_aliased = h;
                    c.gemv_prefetch_bytes_aliased = d;
                } else {
                    c.gemv_prefetch_hint = h;
                    c.gemv_prefetch_bytes = d;
                }
                const double g = score(c);
                if (g > incumbent * kWinMargin) { incumbent = g; pol = c; }
            }
        }
    };
    sweep_prefetch(false, best);
    // (3) F16: consume BF16 activations directly (skip the FP32 widen pass)
    if (fmt == WeightFormat::F16) {
        CpuDtypeKernelPolicy c = pol;
        c.direct_bf16_act = !pol.direct_bf16_act;
        const double g = score(c);
        if (g > best * kWinMargin) { best = g; pol = c; }
    }
    tab.dec_gbps[static_cast<std::size_t>(fmt)] = best;

    // (4) Aliased stride: measure NR with hardware prefetch alone, then tune software prefetch
    {
        slabs = make_slabs(K_alias);
        pol.gemv_nr_aliased = 1;
        pol.gemv_prefetch_hint_aliased = PrefetchHint::None;
        pol.gemv_prefetch_bytes_aliased = 0;
        double best_a = score(pol);
        if (fmt == WeightFormat::F16) {
            const auto nt = pool.num_workers();
            std::vector<std::size_t> teams = {nt, nt / 2};
            if (hw.p_core_count && hw.p_core_count < nt) teams.push_back(hw.p_core_count);
            if (o.exhaustive) teams.push_back(nt * 3 / 4);
            for (auto threads : teams) {
                if (threads == 0) continue;
                auto candidate = pol;
                candidate.gemv_threads = threads;
                const double g = score(candidate);
                if (g > best_a * kWinMargin) { best_a = g; pol = candidate; }
            }
        }
        for (std::size_t nr : nrs) {
            if (nr == 1) continue;
            CpuDtypeKernelPolicy c = pol;
            c.gemv_nr_aliased = nr;
            const double g = score(c);
            if (g > best_a * kWinMargin) { best_a = g; pol.gemv_nr_aliased = nr; }
        }
        sweep_prefetch(true, best_a);
        tab.dec_gbps_aliased[static_cast<std::size_t>(fmt)] = best_a;
        arena.clear();
    }

    // (5) F16 SwiGLU stream order (contiguous gate-then-up vs interleaved chunks)
    if (fmt == WeightFormat::F16 && !o.quick) {
        const std::size_t N = round_up(cb / 2 / (K_unalias * 2), 64);
        QuantLinearWeight wg = make_weight(fmt, N, K_unalias, arena, &pool);
        QuantLinearWeight wu = make_weight(fmt, N, K_unalias, arena, &pool);
        aligned_vector<bf16> a(K_unalias, bf16::from_float(0.01f)), out(N);
        mdspan2d<const bf16> av(a.data(), 1, K_unalias);
        mdspan2d<bf16> ov(out.data(), 1, N);
        auto t_of = [&](bool contiguous) {
            CpuDtypeKernelPolicy c = pol;
            c.swiglu_contiguous = contiguous;
            RuntimePlanner pl = planner_with(hw, fmt, c);
            return best_time([&] { ops::fused_gate_up_swiglu_quant_bf16(ov, av, wg, wu, pl, pool); }, reps);
        };
        const double t_inc = t_of(pol.swiglu_contiguous);
        const double t_alt = t_of(!pol.swiglu_contiguous);
        if (t_alt * kWinMargin < t_inc) pol.swiglu_contiguous = !pol.swiglu_contiguous;
    }
}

// GEMV thread-count cap per dtype (0 = planner default)
inline void sweep_gemv_threads(HardwareProfile& hw, ThreadPool& pool, const V6Options& o,
                               WeightFormat fmt, double bpe, CpuDtypeKernelPolicy& pol, CpuPolicyTable& tab) {
    const std::size_t be = block_elems(fmt);
    const std::size_t K = round_up(1536, std::max<std::size_t>(be, 64)) == 1536 ? 1536 : 2048;
    const std::size_t cb = cold_bytes(hw, o);
    std::vector<aligned_vector<std::uint8_t>> arena;
    const std::size_t N = round_up(std::max<std::size_t>(2048, static_cast<std::size_t>(static_cast<double>(cb) / (K * bpe))), 256);
    QuantLinearWeight w = make_weight(fmt, N, K, arena, &pool);
    if (!w.ptr) return;
    const int reps = o.reps();
    double best = gemv_gbps(planner_with(hw, fmt, pol), pool, w, bpe, reps);
    const std::size_t nt = std::max<std::size_t>(1, pool.num_workers());
    std::vector<std::size_t> cands;
    if (hw.p_core_count > 0 && hw.p_core_count < nt) cands.push_back(hw.p_core_count);
    if (nt >= 4) cands.push_back(nt / 2);
    if (nt >= 8 && o.exhaustive) cands.push_back((nt * 3) / 4);
    for (std::size_t t : cands) {
        CpuDtypeKernelPolicy c = pol;
        c.gemv_threads = t;
        const double g = gemv_gbps(planner_with(hw, fmt, c), pool, w, bpe, reps);
        if (g > best * kWinMargin) { best = g; pol.gemv_threads = t; }
    }
    if (tab.dec_gbps[static_cast<std::size_t>(fmt)] <= 0.0) tab.dec_gbps[static_cast<std::size_t>(fmt)] = best;
}

// F16 GEMM: MR x MC
inline void sweep_f16_gemm(HardwareProfile& hw, ThreadPool& pool, const V6Options& o, CpuDtypeKernelPolicy& pol) {
    std::vector<aligned_vector<std::uint8_t>> arena;
    const std::size_t M = o.mobile ? 64 : 128, N = 2048, K = 2048;
    QuantLinearWeight w = make_weight(WeightFormat::F16, N, K, arena, &pool);
    const int reps = o.reps();
    double best = gemm_gflops(planner_with(hw, WeightFormat::F16, pol), pool, w, M, reps);
    std::vector<std::size_t> mrs = {4, 6};
#if defined(__AVX512F__)
    mrs.push_back(8);
#endif
    std::vector<std::size_t> mcs = o.quick ? std::vector<std::size_t>{48} : std::vector<std::size_t>{24, 48, 96};
    const CpuDtypeKernelPolicy base = pol;
    for (std::size_t mr : mrs) {
        for (std::size_t mc : mcs) {
            if (mr == base.gemm_mr && mc == base.gemm_mc) continue;
            CpuDtypeKernelPolicy c = base;
            c.gemm_mr = mr;
            c.gemm_mc = std::max(mr, (mc / mr) * mr);
            const double g = gemm_gflops(planner_with(hw, WeightFormat::F16, c), pool, w, M, reps);
            if (g > best * kWinMargin) { best = g; pol.gemm_mr = c.gemm_mr; pol.gemm_mc = c.gemm_mc; }
        }
    }
}

// Q8/Q4 VNNI-4: K tile (kb_blocks) x M tile
inline void sweep_vnni4_gemm(HardwareProfile& hw, ThreadPool& pool, const V6Options& o,
                             WeightFormat fmt, CpuDtypeKernelPolicy& pol) {
    std::vector<aligned_vector<std::uint8_t>> arena;
    const std::size_t M = o.mobile ? 96 : 256, N = 1024, K = 4096;   // nbk = 128 > 80 -> K-tiled panels
    QuantLinearWeight w = make_weight(fmt, N, K, arena, &pool);
    if (!w.ptr) return;
    const int reps = o.reps();
    double best = gemm_gflops(planner_with(hw, fmt, pol), pool, w, M, reps);
    const CpuDtypeKernelPolicy base = pol;
    for (std::size_t kb : {std::size_t{32}, std::size_t{48}, std::size_t{64}, std::size_t{96}}) {
        if (kb == base.gemm_kb_blocks) continue;
        CpuDtypeKernelPolicy c = base;
        c.gemm_kb_blocks = kb;
        const double g = gemm_gflops(planner_with(hw, fmt, c), pool, w, M, reps);
        if (g > best * kWinMargin) { best = g; pol.gemm_kb_blocks = kb; }
    }
    if (!o.quick) {
        const CpuDtypeKernelPolicy b2 = pol;
        for (std::size_t mc : {std::size_t{48}, std::size_t{96}, std::size_t{192}}) {
            CpuDtypeKernelPolicy c = b2;
            c.gemm_mc = mc;
            const double g = gemm_gflops(planner_with(hw, fmt, c), pool, w, M, reps);
            if (g > best * kWinMargin) { best = g; pol.gemm_mc = mc; }
        }
    }
}

// Empirical raw -> VNNI-4 repack crossover: smallest M from which packed wins at every larger probed M
inline std::size_t sweep_vnni_crossover(HardwareProfile& hw, ThreadPool& pool, const V6Options& o, WeightFormat raw_fmt) {
    const WeightFormat packed_fmt = vnni_packed_format_for(raw_fmt);
    if (!hw.pack_vnni || packed_fmt == WeightFormat::Empty) return 0;
    std::vector<aligned_vector<std::uint8_t>> arena;
    // Cold (DRAM-resident) weights: at small M the raw 4/8-bit stream (fewer bytes) competes with the
    // packed layout's faster integer math exactly as it does in real decode / short prefill
    const std::size_t K = 2048;
    const double raw_bpe = raw_fmt == WeightFormat::GGUF_Q8_0 ? 1.0625 : 0.5625;
    const std::size_t N = round_up(std::max<std::size_t>(2048, static_cast<std::size_t>(
        static_cast<double>(cold_bytes(hw, o)) / 2.0 / (static_cast<double>(K) * raw_bpe))), 256);
    QuantLinearWeight raw = make_weight(raw_fmt, N, K, arena, &pool);
    if (!raw.ptr) return 0;
    QuantLinearWeight packed = convert_and_pack_weight(raw, packed_fmt, true, arena, &pool);
    if (!packed.ptr || packed.format != packed_fmt) return 0;
    RuntimePlanner pl(hw);   // no VNNI resolve hook: raw stays raw
    const int reps = 2;
    std::vector<std::size_t> ms = o.quick ? std::vector<std::size_t>{1, 4, 16} : std::vector<std::size_t>{1, 2, 4, 8, 16, 32};
    std::vector<bool> wins;
    for (std::size_t M : ms) {
        const double g_raw = gemm_gflops(pl, pool, raw, M, reps);
        const double g_pk  = gemm_gflops(pl, pool, packed, M, reps);
        wins.push_back(g_pk >= g_raw * kWinMargin);
    }
    std::size_t min_m = 0;
    for (std::size_t i = ms.size(); i-- > 0;) {
        if (!wins[i]) break;
        min_m = ms[i];
    }
    return min_m;
}

struct DtypeSpecV6 { const char* name; WeightFormat fmt; double bpe; };

inline const std::vector<DtypeSpecV6>& cpu_dtype_specs() {
    static const std::vector<DtypeSpecV6> s = {
        {"f32",        WeightFormat::F32,        4.0000},
        {"f16",        WeightFormat::F16,        2.0000},
        {"bf16",       WeightFormat::BF16,       2.0000},
        {"bf16_vnni2", WeightFormat::BF16_VNNI2, 2.0000},
        {"q8_0",       WeightFormat::GGUF_Q8_0,  1.0625},
        {"q8_vnni4",   WeightFormat::Q8_VNNI4,   1.1250},
        {"q5_0",       WeightFormat::GGUF_Q5_0,  0.6875},
        {"q4_0",       WeightFormat::GGUF_Q4_0,  0.5625},
        {"q4_vnni4",   WeightFormat::Q4_VNNI4,   0.7500},
        {"q4_k",       WeightFormat::GGUF_Q4_K,  0.5625},
        {"q5_k",       WeightFormat::GGUF_Q5_K,  0.6875},
        {"q6_k",       WeightFormat::GGUF_Q6_K,  0.8203},
    };
    return s;
}

inline CpuPolicyTable stage2_cpu_policies(HardwareProfile& hw, ThreadPool& pool, const V6Options& o) {
    CpuPolicyTable tab;
    for (const auto& sp : cpu_dtype_specs()) {
        if (!o.want(sp.name)) continue;
        const auto t0 = Clock::now();
        CpuDtypeKernelPolicy pol = hw.default_cpu_policy(sp.name);
        pol.tuned = true;
        // Every dtype starts from the measured legacy GEMM blocking so tuned == untuned unless a sweep wins
        if (pol.gemm_mr == 0) pol.gemm_mr = hw.gemm_mr;
        if (pol.gemm_nr == 0) pol.gemm_nr = hw.gemm_nr;
        switch (sp.fmt) {
            case WeightFormat::F16:
                sweep_dense_gemv(hw, pool, o, sp.fmt, pol, tab);
                sweep_f16_gemm(hw, pool, o, pol);
                break;
            case WeightFormat::BF16:
                sweep_dense_gemv(hw, pool, o, sp.fmt, pol, tab);
                pol.gemm_mr = hw.gemm_mr; pol.gemm_nr = hw.gemm_nr; pol.gemm_mc = hw.tile_mc;
                pol.vnni_pack_min_m = 0;
                break;
            case WeightFormat::Q8_VNNI4:
            case WeightFormat::Q4_VNNI4:
                sweep_gemv_threads(hw, pool, o, sp.fmt, sp.bpe, pol, tab);
                sweep_vnni4_gemm(hw, pool, o, sp.fmt, pol);
                break;
            case WeightFormat::GGUF_Q8_0:
            case WeightFormat::GGUF_Q4_0:
            case WeightFormat::GGUF_Q4_K:
                sweep_gemv_threads(hw, pool, o, sp.fmt, sp.bpe, pol, tab);
                pol.vnni_pack_min_m = sweep_vnni_crossover(hw, pool, o, sp.fmt);
                break;
            default:
                if (!o.quick) sweep_gemv_threads(hw, pool, o, sp.fmt, sp.bpe, pol, tab);
                break;
        }
        tab.set(sp.fmt, pol);
        if (o.verbose) {
            std::cout << "  [Stage 2] " << std::left << std::setw(11) << sp.name << std::right
                      << " tuned in " << std::fixed << std::setprecision(2) << seconds_since(t0) << " s\n";
        }
    }
    return tab;
}

// ----------------------------------------------------------------------------
// Stage 3: Attention & KV cache
// ----------------------------------------------------------------------------
struct AttnBench {
    std::size_t heads = 16, kv_heads = 4, hd = 128, max_seq = 4096;
    aligned_vector<bf16> q, k, v, out;
    AttnBench(std::size_t h, std::size_t kvh, std::size_t d, std::size_t ms)
        : heads(h), kv_heads(kvh), hd(d), max_seq(ms),
          q(ms * h * d, bf16::from_float(0.01f)), k(kvh * ms * d, bf16::from_float(0.02f)),
          v(kvh * ms * d, bf16::from_float(0.03f)), out(ms * h * d) {}

    double run(const RuntimePlanner& pl, ThreadPool& pool, std::size_t seq_q, std::size_t past, int reps) {
        mdspan2d<bf16> o(out.data(), seq_q, heads * hd);
        mdspan2d<const bf16> qv(q.data(), seq_q, heads * hd);
        mdspan3d<const bf16> kv(k.data(), kv_heads, max_seq, hd);
        mdspan3d<const bf16> vv(v.data(), kv_heads, max_seq, hd);
        return best_time([&] { ops::flash_gqa_bf16(o, qv, kv, vv, past, heads, kv_heads, hd, pl, pool); }, reps);
    }
    double causal_flops(std::size_t seq) const {
        return 4.0 * static_cast<double>(hd) * static_cast<double>(heads) * static_cast<double>(seq) * static_cast<double>(seq + 1) * 0.5;
    }
};

inline void stage3_attention(HardwareProfile& hw, ThreadPool& pool, const V6Options& o) {
    const auto t_stage = Clock::now();
    auto& at = hw.attention;
    const int reps = std::max(3, o.reps());
    AttnBench b(16, 4, 128, o.exhaustive ? 8192 : 4096);
    HardwareProfile trial = hw;

    // 3a. Decode KV tile B_c in {16, 32, 64}
    std::vector<std::size_t> pasts = o.quick ? std::vector<std::size_t>{512, 2048}
                                   : std::vector<std::size_t>{256, 1024, 2048};
    if (o.exhaustive) pasts.push_back(4096);
    auto decode_cost = [&](const HardwareProfile& h) {
        RuntimePlanner pl(h);
        double t = 0.0;
        for (std::size_t p : pasts) t += b.run(pl, pool, 1, p, reps);
        return t;
    };
    {
        double best = decode_cost(trial);
        std::size_t best_t = trial.attention.cpu_tile_bc;
        for (std::size_t t : {std::size_t{16}, std::size_t{32}, std::size_t{64}}) {
            if (t == best_t) continue;
            HardwareProfile h = trial;
            h.attention.cpu_tile_bc = t;
            const double c = decode_cost(h);
            if (c * kWinMargin < best) { best = c; best_t = t; }
        }
        at.cpu_tile_bc = trial.attention.cpu_tile_bc = best_t;
    }

    // 3b. Split-KV trigger: smallest decode length from which split always wins. Split-KV only engages
    // when heads <= workers (spare cores), so the bench uses that regime (MQA, heads = workers).
    if (pool.num_workers() > 1) {
        const std::size_t sh = std::min<std::size_t>(pool.num_workers(), 8);
        AttnBench bs(sh, 1, 128, b.max_seq);
        std::vector<std::size_t> lens = o.quick ? std::vector<std::size_t>{128, 256, 512, 1024}
                                     : std::vector<std::size_t>{64, 128, 192, 256, 384, 512, 768, 1024, 1536};
        HardwareProfile hs = trial, hn = trial;
        hs.attention.split_kv_min_len = 64;
        hn.attention.split_kv_min_len = std::size_t{1} << 30;
        RuntimePlanner ps(hs), pn(hn);
        std::vector<int> verdict;   // +1 split wins, -1 split loses, 0 within noise
        for (std::size_t L : lens) {
            const double ts = bs.run(ps, pool, 1, L - 1, reps);
            const double tn = bs.run(pn, pool, 1, L - 1, reps);
            verdict.push_back(ts * kWinMargin < tn ? 1 : (tn * kWinMargin < ts ? -1 : 0));
        }
        std::size_t min_len = trial.attention.split_kv_min_len;   // inconclusive -> keep the default
        if (std::all_of(verdict.begin(), verdict.end(), [](int v) { return v < 0; })) {
            min_len = std::size_t{1} << 20;                        // measured: never split on this host
        } else if (verdict.back() > 0) {
            min_len = lens.back();
            for (std::size_t i = lens.size(); i-- > 0;) {
                if (verdict[i] <= 0) break;
                min_len = lens[i];
            }
        }
        at.split_kv_min_len = trial.attention.split_kv_min_len = min_len;

        // 3c. Max splits at long context
        if (!o.quick && min_len < (std::size_t{1} << 20)) {
            const std::size_t L = bs.max_seq / 2;
            auto& b = bs;
            double best = b.run(RuntimePlanner(trial), pool, 1, L, reps);
            std::size_t best_s = trial.attention.split_kv_max_splits;
            for (std::size_t s : {std::size_t{4}, std::size_t{8}, std::size_t{16}, std::size_t{32}}) {
                if (s == best_s) continue;
                HardwareProfile h = trial;
                h.attention.split_kv_max_splits = s;
                const double t = b.run(RuntimePlanner(h), pool, 1, L, reps);
                if (t * kWinMargin < best) { best = t; best_s = s; }
            }
            at.split_kv_max_splits = trial.attention.split_kv_max_splits = best_s;
        }
    }

    // 3d. Prefill tile for the AVX-512 4-query fast paths (hd 64 & 128); 0 keeps the legacy per-hd tile
    const std::size_t pre_seq = o.quick ? 256 : 512;
    AttnBench b64(16, 4, 64, pre_seq);
    AttnBench b128(16, 4, 128, pre_seq);
    if (!o.quick) {
        auto pre_cost = [&](const HardwareProfile& h) {
            RuntimePlanner pl(h);
            return b64.run(pl, pool, pre_seq, 0, reps) + b128.run(pl, pool, pre_seq, 0, reps);
        };
        double best = pre_cost(trial);
        std::size_t best_t = 0;
        for (std::size_t t : {std::size_t{16}, std::size_t{32}, std::size_t{64}}) {
            HardwareProfile h = trial;
            h.attention.cpu_prefill_tile_bc = t;
            const double c = pre_cost(h);
            if (c * kWinMargin < best) { best = c; best_t = t; }
        }
        at.cpu_prefill_tile_bc = trial.attention.cpu_prefill_tile_bc = best_t;
    }

    // 3e. Measured causal-prefill attention throughput per head_dim (feeds the hetero placement solver)
    {
        RuntimePlanner pl(trial);
        AttnBench b256(8, 2, 256, pre_seq);
        const double t64  = b64.run(pl, pool, pre_seq, 0, reps);
        const double t128 = b128.run(pl, pool, pre_seq, 0, reps);
        const double t256 = b256.run(pl, pool, pre_seq, 0, reps);
        at.cpu_attn_gflops_hd64  = t64  < 1e29 ? b64.causal_flops(pre_seq)  / t64  / 1e9 : 0.0;
        at.cpu_attn_gflops_hd128 = t128 < 1e29 ? b128.causal_flops(pre_seq) / t128 / 1e9 : 0.0;
        at.cpu_attn_gflops_hd256 = t256 < 1e29 ? b256.causal_flops(pre_seq) / t256 / 1e9 : 0.0;
    }

    // 3f. CPU prefill chunk: FFN (gate/up SwiGLU + down) over 1024 tokens in chunks; best tokens/s
    if (!o.quick) {
        const std::size_t H = o.mobile ? 896 : 1536, I = o.mobile ? 4864 : 8960, T = 1024;
        std::vector<aligned_vector<std::uint8_t>> arena;
        WeightFormat f = hw.pack_vnni ? WeightFormat::Q4_VNNI4 : WeightFormat::GGUF_Q4_0;
        QuantLinearWeight wg = make_weight(f, I, H, arena, &pool);
        QuantLinearWeight wu = make_weight(f, I, H, arena, &pool);
        QuantLinearWeight wd = make_weight(f, H, I, arena, &pool);
        aligned_vector<bf16> x(T * H, bf16::from_float(0.01f)), mid(T * I), y(T * H);
        RuntimePlanner pl(trial);
        auto run_chunked = [&](std::size_t c) {
            return best_time([&] {
                for (std::size_t off = 0; off < T; off += c) {
                    const std::size_t m = std::min(c, T - off);
                    mdspan2d<const bf16> xv(x.data() + off * H, m, H);
                    mdspan2d<bf16> mv(mid.data() + off * I, m, I);
                    ops::fused_gate_up_swiglu_quant_bf16(mv, xv, wg, wu, pl, pool);
                    mdspan2d<const bf16> mcv(mid.data() + off * I, m, I);
                    mdspan2d<bf16> yv(y.data() + off * H, m, H);
                    ops::linear_quant_bf16_out(yv, mcv, wd, nullptr, pl, pool);
                }
            }, 2);
        };
        const std::size_t analytic = hw.analytic_prefill_chunk(I * 4);
        double best = run_chunked(analytic);
        std::size_t best_c = 0;   // 0 = keep the analytical L3 model
        for (std::size_t c : {std::size_t{128}, std::size_t{256}, std::size_t{512}, std::size_t{1024}}) {
            if (c == analytic) continue;
            const double t = run_chunked(c);
            if (t * kWinMargin < best) { best = t; best_c = c; }
        }
        at.cpu_prefill_chunk = best_c;
    }

    at.tuned = true;
    if (o.verbose) {
        std::cout << std::fixed << std::setprecision(1)
                  << "  [Stage 3] B_c=" << at.cpu_tile_bc << ", prefill B_c=" << at.cpu_prefill_tile_bc
                  << ", split_kv_min=" << at.split_kv_min_len << ", max_splits=" << at.split_kv_max_splits
                  << ", prefill_chunk=" << at.cpu_prefill_chunk
                  << " | attn GF/s hd64=" << at.cpu_attn_gflops_hd64 << " hd128=" << at.cpu_attn_gflops_hd128
                  << " hd256=" << at.cpu_attn_gflops_hd256 << " (" << std::setprecision(2) << seconds_since(t_stage) << " s)\n";
    }
}

// ----------------------------------------------------------------------------
// Stage 4: Deep per-accelerator autotuner (generic, through the IComputeBackend surface)
// ----------------------------------------------------------------------------
struct AccelDtypeResult {
    WeightFormat         fmt = WeightFormat::Empty;
    GpuDtypeKernelPolicy pol;
    double               decode_s  = 1e30;   // best measured M=1 GEMV time (8192 x 2048)
    double               prefill_s = 1e30;   // best measured prefill time (2048 x 2048, M = 128/256)
};
struct AccelDeepResult {
    hal::AcceleratorProfile       prof;
    std::vector<AccelDtypeResult> dtype_policies;
};

// Time (s) of one linear op on the accelerator for an already-uploaded shard
inline double accel_linear_time(hal::IComputeBackend* b, const QuantLinearWeight& w, const hal::DeviceBuffer& shard,
                                std::size_t M, int reps) {
    aligned_vector<bf16> x(M * w.cols, bf16::from_float(0.01f)), y(M * w.rows);
    hal::LinearOpDesc d;
    d.input_x = x.data(); d.output_y = y.data(); d.weight = &w;
    d.M = M; d.N_total = w.rows; d.K = w.cols; d.row_begin = 0; d.row_count = w.rows;
    auto once = [&]() -> bool {
        auto t = b->launch_linear_async(d, &shard);
        return t && b->wait(*t);
    };
    if (!once()) return 1e30;
    double best = 1e30;
    for (int i = 0; i < std::max(1, reps); ++i) {
        const auto t0 = Clock::now();
        if (!once()) return 1e30;
        const double s = seconds_since(t0);
        if (s > 0.0 && s < best) best = s;
    }
    return best;
}

inline std::vector<WeightFormat> accel_dtypes(const hal::DeepProfileOptions& d, const V6Options& o) {
    if (!d.dtypes.empty()) return d.dtypes;
    std::vector<WeightFormat> out;
    for (const auto& sp : cpu_dtype_specs()) {
        if (sp.fmt == WeightFormat::F32 || sp.fmt == WeightFormat::BF16_VNNI2 ||
            sp.fmt == WeightFormat::Q8_VNNI4 || sp.fmt == WeightFormat::Q4_VNNI4) continue;   // CPU-only layouts
        if (o.want(sp.name)) out.push_back(sp.fmt);
    }
    return out;
}

inline AccelDeepResult stage4_deep_accel(hal::IComputeBackend* b, const hal::AcceleratorProfile& base,
                                         const V6Options& o, double cpu_peak_gflops) {
    AccelDeepResult r;
    r.prof = base;
    auto& p = r.prof;
    hal::DeepProfileOptions dopt;
    dopt.quick = o.quick;
    dopt.exhaustive = o.exhaustive;
    dopt.thermal = o.thermal;
    dopt.thermal_seconds = o.exhaustive ? 5.0 : 2.0;
    const int reps = o.reps();
    const auto t_stage = Clock::now();

    // 4a. Backend-native deep measurements (real staging H2D / D2H, cache flush, VTCM, ...)
    (void)b->profile_device_deep(dopt, p);

    // 4c. KV export (device -> host) cost model
    // (h2d / d2h_bw_gbps stay as the backend measured them: 0 means UMA zero-copy, not "unknown")
    if (auto kv = b->bench_kv_sync_overhead(reps)) {
        p.kv_export_fixed_us = kv->first;
        p.kv_export_bw_gbps  = kv->second;
    }

    // 4d. Sustained thermal derate (burst vs last quarter of the sustained window)
    if (o.thermal && b->device_class() == hal::DeviceClass::GPU) {
        std::vector<double> samples;
        const auto t0 = Clock::now();
        while (seconds_since(t0) < dopt.thermal_seconds) {
            auto g = b->bench_compute_gflops(512, 2048, 2048, 2);
            if (!g || *g <= 0.0) break;
            samples.push_back(*g);
        }
        if (samples.size() >= 4) {
            const double burst = *std::max_element(samples.begin(), samples.begin() + std::max<std::size_t>(1, samples.size() / 4));
            double tail = 0.0;
            const std::size_t q = samples.size() - samples.size() / 4;
            for (std::size_t i = q; i < samples.size(); ++i) tail += samples[i];
            tail /= static_cast<double>(samples.size() - q);
            if (burst > 0.0) p.sustained_thermal_derate = std::clamp(tail / burst, 0.4, 1.0);
        }
    }

    // 4e. Per-dtype kernel variants, GEMV split-K / subgroup / image2d, GEMV->GEMM cutoff
    hal::TunedAccelConfig cfg = b->has_tuned_profile() ? b->tuned_profile() : hal::TunedAccelConfig{};
    cfg.profile = p;
    cfg.has_profile = true;
    for (WeightFormat f : accel_dtypes(dopt, o)) {
        std::vector<aligned_vector<std::uint8_t>> arena;
        const std::size_t K = 2048;
        QuantLinearWeight w_dec = make_weight(f, o.quick ? 4096 : 8192, K, arena, nullptr);
        QuantLinearWeight w_pre = make_weight(f, 2048, K, arena, nullptr);
        if (!w_dec.ptr) continue;
        auto sh_dec = b->upload_weight_shard(w_dec, 0, w_dec.rows);
        if (!sh_dec) continue;
        auto sh_pre = b->upload_weight_shard(w_pre, 0, w_pre.rows);
        GpuDtypeKernelPolicy& pol = cfg.policy(f);
        // Backends consult a per-format policy only while its tuned flag is set.
        pol.tuned = true;
        pol.best_backend = hal::backend_kind_name(b->kind());
        auto apply = [&] { (void)b->apply_tuned_profile(cfg); };
        auto t_dec = [&](std::size_t M) { apply(); return accel_linear_time(b, w_dec, *sh_dec, M, reps); };
        auto t_pre = [&](std::size_t M) { apply(); return sh_pre ? accel_linear_time(b, w_pre, *sh_pre, M, reps) : 1e30; };

        AccelDtypeResult res;
        res.fmt = f;
        // decode variants
        {
            double best = t_dec(1);
            const std::string inc = pol.decode_variant;
            for (const auto& v : b->kernel_variants(f, true)) {
                if (v == inc) continue;
                const std::string keep = pol.decode_variant;
                pol.decode_variant = v;
                const double t = t_dec(1);
                if (t * kWinMargin < best) best = t; else pol.decode_variant = keep;
            }
            for (std::size_t sk : {std::size_t{1}, std::size_t{2}, std::size_t{4}, std::size_t{8}}) {
                if (sk == pol.gemv_split_k) continue;
                const std::size_t keep = pol.gemv_split_k;
                pol.gemv_split_k = sk;
                const double t = t_dec(1);
                if (t * kWinMargin < best) best = t; else pol.gemv_split_k = keep;
            }
            for (int flag = 0; flag < 2; ++flag) {
                bool& field = flag == 0 ? pol.use_subgroup_red : pol.use_image2d;
                field = !field;
                const double t = t_dec(1);
                if (t * kWinMargin < best) best = t; else field = !field;
            }
            res.decode_s = best;
        }
        // prefill variants
        if (sh_pre) {
            const std::size_t PM = o.quick ? 128 : 256;
            double best = t_pre(PM);
            const std::string inc = pol.prefill_variant;
            for (const auto& v : b->kernel_variants(f, false)) {
                if (v == inc) continue;
                const std::string keep = pol.prefill_variant;
                pol.prefill_variant = v;
                const double t = t_pre(PM);
                if (t * kWinMargin < best) best = t; else pol.prefill_variant = keep;
            }
            res.prefill_s = best;
            // GEMV -> GEMM crossover: largest M in {1,2,4,8} for which the GEMV path still wins
            std::size_t max_m = 1;
            for (std::size_t M : {std::size_t{2}, std::size_t{4}, std::size_t{8}}) {
                pol.gemv_max_m = M;          const double tg = t_pre(M);
                pol.gemv_max_m = M - 1;      const double tm = t_pre(M);
                if (tg <= tm) max_m = M; else break;
            }
            pol.gemv_max_m = max_m;
        }
        res.pol = pol;
        r.dtype_policies.push_back(res);
        if (sh_pre) b->free_buffer(*sh_pre);
        b->free_buffer(*sh_dec);
    }
    (void)b->apply_tuned_profile(cfg);

    // 4f. FlashAttention-2 throughput @ hd {64, 128, 256}
    if (b->device_class() == hal::DeviceClass::GPU) {
        const std::size_t seq = o.quick ? 256 : 512;
        if (auto g = b->bench_flash_gqa_gflops(64,  seq, reps)) p.flash_attn_gflops_hd64  = *g;
        if (auto g = b->bench_flash_gqa_gflops(128, seq, reps)) p.flash_attn_gflops_hd128 = *g;
        if (auto g = b->bench_flash_gqa_gflops(256, seq, reps)) p.flash_attn_gflops_hd256 = *g;
    }

    // 4g. Prefill chunk (GPU: smallest M reaching 95 % of peak) / NPU chunk_m, compile latency, min M
    {
        std::vector<std::size_t> ms = b->device_class() == hal::DeviceClass::NPU
            ? std::vector<std::size_t>{32, 64, 128, 256}
            : std::vector<std::size_t>{128, 256, 512, 1024};
        std::vector<double> gf;
        double first_call_s = 0.0, steady_s = 0.0;
        for (std::size_t M : ms) {
            const auto t0 = Clock::now();
            auto g0 = b->bench_compute_gflops(M, 1024, 1024, 1);   // first call at a new shape (includes compile)
            const double first = seconds_since(t0);
            const auto t1 = Clock::now();
            auto g = b->bench_compute_gflops(M, 1024, 1024, reps);
            const double steady = seconds_since(t1) / std::max(1, reps);
            gf.push_back(g ? *g : (g0 ? *g0 : 0.0));
            if (M == ms.front()) { first_call_s = first; steady_s = steady; }
        }
        const double peak = gf.empty() ? 0.0 : *std::max_element(gf.begin(), gf.end());
        std::size_t chunk = 0;
        for (std::size_t i = 0; i < ms.size(); ++i) if (peak > 0.0 && gf[i] >= 0.95 * peak) { chunk = ms[i]; break; }
        if (b->device_class() == hal::DeviceClass::NPU) {
            if (chunk > 0) p.npu_chunk_m = chunk;
            p.npu_compile_latency_ms = std::max(0.0, (first_call_s - steady_s) * 1e3);
            // smallest M where the NPU beats the CPU compute ceiling
            for (std::size_t i = 0; i < ms.size(); ++i) {
                if (gf[i] > cpu_peak_gflops) { p.npu_min_m = ms[i]; break; }
            }
        } else if (chunk > 0) {
            p.gpu_prefill_chunk_tok = chunk;
        }
    }

    p.deep_profiled = true;
    if (o.verbose) {
        std::cout << std::fixed << std::setprecision(1)
                  << "  [Stage 4] " << b->caps().name << ": H2D=" << p.h2d_bw_gbps << " GB/s, D2H=" << p.d2h_bw_gbps
                  << " GB/s, KV export=" << p.kv_export_fixed_us << " us + " << p.kv_export_bw_gbps << " GB/s"
                  << ", derate=" << std::setprecision(2) << p.effective_derate()
                  << ", FA2 GF/s hd64/128/256=" << std::setprecision(1) << p.flash_attn_gflops_hd64 << "/"
                  << p.flash_attn_gflops_hd128 << "/" << p.flash_attn_gflops_hd256
                  << ", chunk=" << (b->device_class() == hal::DeviceClass::NPU ? p.npu_chunk_m : p.gpu_prefill_chunk_tok)
                  << " (" << std::setprecision(2) << seconds_since(t_stage) << " s)\n";
    }
    return r;
}

// ----------------------------------------------------------------------------
// Stage 5: Quantized contention entries & multi-GPU P2P
// ----------------------------------------------------------------------------
inline void stage5_quant_contention(HardwareProfile& hw, hal::IComputeBackend* gpu, hal::IComputeBackend* npu,
                                    const V6Options& o) {
    if (!gpu && !npu) return;
    std::unique_ptr<ThreadPool> pool = std::make_unique<ThreadPool>(hw);
    RuntimePlanner pl(hw);
    std::vector<aligned_vector<std::uint8_t>> arena;
    const WeightFormat cpu_fmt = hw.pack_vnni ? WeightFormat::Q4_VNNI4 : WeightFormat::GGUF_Q4_0;
    QuantLinearWeight w_pre = make_weight(cpu_fmt, 1024, 1024, arena, pool.get());
    QuantLinearWeight w_dec = make_weight(WeightFormat::GGUF_Q4_0, round_up(cold_bytes(hw, o) / 2 / (2048 / 32 * 18), 256), 2048, arena, pool.get());
    const int reps = o.quick ? 2 : 3;
    auto cpu_q_gflops = [&] { return gemm_gflops(pl, *pool, w_pre, 64, reps); };
    auto cpu_q_gbps   = [&] { return gemv_gbps(pl, *pool, w_dec, 0.5625, reps); };
    auto acc_q_gops = [&](hal::IComputeBackend* b) -> double {
        if (!b) return 0.0;
        auto r = b->bench_quant_prefill_gflops(WeightFormat::GGUF_Q4_0, 256, 1024, 1024, reps);
        if (r && *r > 0.0) return *r;
        auto c = b->bench_compute_gflops(64, 1024, 1024, reps);
        return c ? *c : 0.0;
    };
    auto acc_bw = [&](hal::IComputeBackend* b) -> double {
        if (!b) return 0.0;
        auto r = b->bench_bandwidth_gbps(4096, 1536, reps);
        return r ? *r : 0.0;
    };

    auto measure = [&](std::uint8_t mask) {
        hal::ContentionEntry ce;
        ce.subset_mask = mask;
        ce.quantized = true;
        const bool use_c = mask & hal::kMaskCPU, use_g = (mask & hal::kMaskGPU) && gpu, use_n = (mask & hal::kMaskNPU) && npu;
        std::future<double> fg, fn;
        if (use_g) fg = std::async(std::launch::async, [&] { return acc_q_gops(gpu); });
        if (use_n) fn = std::async(std::launch::async, [&] { return acc_q_gops(npu); });
        if (use_c) ce.cpu_eff_gflops = cpu_q_gflops();
        if (use_g) ce.gpu_eff_gflops = fg.get();
        if (use_n) ce.npu_eff_gflops = fn.get();
        ce.aggregate_gflops = ce.cpu_eff_gflops + ce.gpu_eff_gflops + ce.npu_eff_gflops;
        if (use_g) fg = std::async(std::launch::async, [&] { return acc_bw(gpu); });
        if (use_n) fn = std::async(std::launch::async, [&] { return acc_bw(npu); });
        if (use_c) ce.cpu_eff_bw_gbps = cpu_q_gbps();
        if (use_g) ce.gpu_eff_bw_gbps = fg.get();
        if (use_n) ce.npu_eff_bw_gbps = fn.get();
        ce.aggregate_bw_gbps = ce.cpu_eff_bw_gbps + ce.gpu_eff_bw_gbps + ce.npu_eff_bw_gbps;
        hw.contention_matrix.push_back(ce);
        if (o.verbose) {
            std::cout << std::fixed << std::setprecision(1) << "  [Stage 5] Quantized contention [" << hal::hw_mask_name(mask)
                      << "]: CPU=" << ce.cpu_eff_gflops << " GOP/s (" << ce.cpu_eff_bw_gbps << " GB/s) + GPU="
                      << ce.gpu_eff_gflops << " (" << ce.gpu_eff_bw_gbps << ") + NPU=" << ce.npu_eff_gflops
                      << " (" << ce.npu_eff_bw_gbps << ") -> Agg=" << ce.aggregate_gflops << " | " << ce.aggregate_bw_gbps << "\n";
        }
    };
    // Isolated baselines of the same quantized workload: the planner divides each concurrent
    // entry by its singleton to get a pure contention ratio (independent of kernel shape).
    measure(hal::kMaskCPU);
    if (gpu) measure(hal::kMaskGPU);
    if (npu) measure(hal::kMaskNPU);
    if (gpu) measure(hal::kMaskCPU | hal::kMaskGPU);
    if (npu) measure(hal::kMaskCPU | hal::kMaskNPU);
    if (gpu && npu) {
        measure(hal::kMaskGPU | hal::kMaskNPU);
        measure(hal::kMaskAll);
    }
}

// Host-staged peer bandwidth between GPU i and GPU i+1 (download from one, upload to the next)
inline void stage5_multi_gpu_p2p(HardwareProfile& hw) {
    std::vector<hal::AcceleratorProfile*> gpus;
    for (auto& a : hw.accelerators) {
        if (a.caps.available && a.caps.device_class == hal::DeviceClass::GPU) gpus.push_back(&a);
    }
    if (gpus.size() < 2) return;
    for (std::size_t i = 0; i + 1 < gpus.size(); ++i) {
        const double d2h = gpus[i]->kv_export_bw_gbps > 0.0 ? gpus[i]->kv_export_bw_gbps : gpus[i]->d2h_bw_gbps;
        const double h2d = gpus[i + 1]->h2d_bw_gbps;
        if (d2h > 0.0 && h2d > 0.0) gpus[i]->p2p_bw_gbps = 1.0 / (1.0 / d2h + 1.0 / h2d);
    }
}

// ----------------------------------------------------------------------------
// Per-dtype kernel policy report
// ----------------------------------------------------------------------------
inline void print_policy_report(const HardwareProfile& hw) {
    std::cout << "\n==================== PER-DTYPE KERNEL POLICIES (Schema v" << kProfileSchemaVersion
              << ") ====================\n";
    std::cout << std::left << std::setw(11) << "Dtype" << std::setw(7) << "Tuned" << std::setw(10) << "GEMV NR"
              << std::setw(8) << "Unroll" << std::setw(22) << "Prefetch/aliased" << std::setw(8) << "Thr"
              << std::setw(10) << "MRxNR" << std::setw(6) << "MC" << std::setw(5) << "KB" << std::setw(9) << "PackM"
              << std::setw(7) << "BF16a" << std::setw(12) << "Dec GB/s" << "GPU (dec/pre/maxM)\n";
    std::cout << std::string(128, '-') << "\n";
    for (const auto& de : hw.dtype_rooflines) {
        const auto& c = de.cpu;
        std::ostringstream nr, pf, mrnr, pk, gpu, bw;
        nr << c.gemv_nr << "/" << c.gemv_nr_aliased << "a";
        pf << prefetch_hint_name(c.gemv_prefetch_hint) << ":" << c.gemv_prefetch_bytes;
        if (de.cpu_decode_gbps_aliased > 0.0)
            pf << "/" << prefetch_hint_name(c.gemv_prefetch_hint_aliased) << ":" << c.gemv_prefetch_bytes_aliased;
        mrnr << c.gemm_mr << "x" << c.gemm_nr;
        pk << (c.vnni_pack_min_m == 0 ? std::string("never") : (">=" + std::to_string(c.vnni_pack_min_m)));
        bw << std::fixed << std::setprecision(1) << de.cpu_decode_gbps;
        if (de.cpu_decode_gbps_aliased > 0.0) bw << "/" << de.cpu_decode_gbps_aliased << "a";
        if (de.gpu.tuned) {
            gpu << de.gpu.best_backend << " " << (de.gpu.decode_variant.empty() ? "-" : de.gpu.decode_variant) << "/"
                << (de.gpu.prefill_variant.empty() ? "-" : de.gpu.prefill_variant) << "/" << de.gpu.gemv_max_m;
        } else {
            gpu << "--";
        }
        std::cout << std::left << std::setw(11) << de.dtype << std::setw(7) << (c.tuned ? "yes" : "no")
                  << std::setw(10) << nr.str() << std::setw(8) << c.gemv_k_unroll << std::setw(22) << pf.str()
                  << std::setw(8) << (c.gemv_threads ? std::to_string(c.gemv_threads) : std::string("auto"))
                  << std::setw(10) << mrnr.str() << std::setw(6) << c.gemm_mc << std::setw(5) << c.gemm_kb_blocks
                  << std::setw(9) << pk.str() << std::setw(7) << (c.direct_bf16_act ? "yes" : "no")
                  << std::setw(12) << bw.str() << gpu.str() << "\n";
    }
    const auto& a = hw.attention;
    const auto& t = hw.threadpool;
    std::cout << "\n  Attention : B_c=" << a.cpu_tile_bc << " prefill_B_c=" << (a.cpu_prefill_tile_bc ? std::to_string(a.cpu_prefill_tile_bc) : std::string("legacy"))
              << " split_kv_min=" << a.split_kv_min_len << " max_splits=" << a.split_kv_max_splits
              << " prefill_chunk=" << (a.cpu_prefill_chunk ? std::to_string(a.cpu_prefill_chunk) : std::string("analytic"))
              << std::fixed << std::setprecision(1)
              << " | CPU attn GF/s " << a.cpu_attn_gflops_hd64 << "/" << a.cpu_attn_gflops_hd128 << "/" << a.cpu_attn_gflops_hd256
              << " | GPU attn GF/s " << a.gpu_attn_gflops_hd64 << "/" << a.gpu_attn_gflops_hd128 << "/" << a.gpu_attn_gflops_hd256
              << " | KV sync " << a.gpu_kv_sync_fixed_us << " us + " << a.gpu_kv_sync_bw_gbps << " GB/s\n";
    std::cout << "  ThreadPool: barrier=" << std::setprecision(2) << t.barrier_latency_us << " us, 1-core BW=" << t.single_core_gbps
              << " GB/s, steal_subchunks=" << t.steal_subchunks << ", gemv_grain="
              << (t.gemv_grain_rows ? std::to_string(t.gemv_grain_rows) : std::string("auto"))
              << ", L1d " << hw.l1d_ways << "-way (" << hw.l1d_way_bytes << " B/way), L2 " << hw.l2_ways << "-way\n";
}

} // namespace drex::autotune_v6
