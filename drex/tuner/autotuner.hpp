#pragma once

#include "drex/kernels/cpu/gemm.hpp"
#include "drex/profiler/hw_profile.hpp"
#include "drex/profiler/probes/cpu_peak.hpp"
#include "drex/tuner/autotuner_rooflines.hpp"
#include "drex/kernels/cpu/microkernels.hpp"
#include "drex/kernels/cpu/pack_b.hpp"
#include "drex/common/parallel.hpp"
#include "drex/planner/planner.hpp"
#include "drex/kernels/cpu/quant_weights.hpp"
#include "drex/common/types.hpp"
#include "drex/hal/backend.hpp"
#include "drex/planner/hetero_planner.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <future>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace drex {

struct AutotuneOptions {
    bool quick          = false;
    bool exhaustive     = false; // Wider sweeps, 5 s thermal window, 512 MB cold buffers
    bool mobile_dims    = false; // Smaller tensor dims & fewer iters for mobile thermal/RAM limits
    bool verbose_stdout = false; // Print stage logs & roofline tables to std::cout
    bool thermal        = true;  // Sustained accelerator thermal-derate window (--no-thermal disables)
    std::vector<std::string> dtypes; // Restrict per-dtype policy sweeps (empty = all)
    std::function<void(int pct, const std::string& status)> on_progress;
};

struct AutotuneResult {
    double best_gemm_gflops = 0.0;
    double best_gemv_gbps   = 0.0;
};

namespace autotune_detail {

inline double bench_gemm_config(const HardwareProfile& hw, ThreadPool& pool,
                                std::size_t M, std::size_t N, std::size_t K,
                                const aligned_vector<bf16>& A,
                                const aligned_vector<bf16>& W,
                                aligned_vector<bf16>& C,
                                int iters) {
    RuntimePlanner planner(hw);
    mdspan2d<const bf16> a_v(A.data(), M, K);
    mdspan2d<const bf16> w_v(W.data(), N, K);
    mdspan2d<bf16>       c_v(C.data(), M, N);

    ops::linear_bf16_out(c_v, a_v, w_v, nullptr, planner, pool);

    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        ops::linear_bf16_out(c_v, a_v, w_v, nullptr, planner, pool);
    }
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(std::max(1, iters));
    double flops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
    return sec > 0.0 ? (flops / sec) / 1e9 : 0.0;
}

inline double bench_gemv_config(const HardwareProfile& hw, ThreadPool& pool,
                                std::size_t N, std::size_t K,
                                const aligned_vector<bf16>& A,
                                const aligned_vector<bf16>& W,
                                aligned_vector<bf16>& C,
                                int iters) {
    RuntimePlanner planner(hw);
    mdspan2d<const bf16> a_v(A.data(), 1, K);
    mdspan2d<const bf16> w_v(W.data(), N, K);
    mdspan2d<bf16>       c_v(C.data(), 1, N);

    ops::linear_bf16_out(c_v, a_v, w_v, nullptr, planner, pool);

    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        ops::linear_bf16_out(c_v, a_v, w_v, nullptr, planner, pool);
    }
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(std::max(1, iters));
    double bytes = static_cast<double>(N * K * sizeof(bf16));
    return sec > 0.0 ? (bytes / sec) / 1e9 : 0.0;
}

inline double bench_packed_gemv(const HardwareProfile& hw, ThreadPool& pool,
                                std::size_t N, std::size_t K,
                                const aligned_vector<bf16>& A,
                                const QuantLinearWeight& W_packed,
                                aligned_vector<bf16>& C,
                                int iters) {
    RuntimePlanner planner(hw);
    mdspan2d<const bf16> a_v(A.data(), 1, K);
    mdspan2d<bf16>       c_v(C.data(), 1, N);

    ops::linear_quant_bf16_out(c_v, a_v, W_packed, nullptr, planner, pool);

    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        ops::linear_quant_bf16_out(c_v, a_v, W_packed, nullptr, planner, pool);
    }
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(std::max(1, iters));
    double bytes = static_cast<double>(N * K * sizeof(bf16));
    return sec > 0.0 ? (bytes / sec) / 1e9 : 0.0;
}

template <std::size_t UNROLL>
inline double bench_gemm_unroll(std::size_t M, std::size_t N, std::size_t K,
                                const aligned_vector<float>& A_f32,
                                const aligned_vector<bf16>& W,
                                aligned_vector<float>& C_f32,
                                std::size_t pf_elems,
                                int iters) {
    for (std::size_t m = 0; m < M; m += 4) {
        for (std::size_t n = 0; n < N; n += 4) {
            micro::gemm_nt_micro_f32_bf16<4, 4, UNROLL>(
                C_f32.data() + m * N + n, N, A_f32.data() + m * K, K, W.data() + n * K, K, K, false, pf_elems);
        }
    }
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
        for (std::size_t m = 0; m < M; m += 4) {
            for (std::size_t n = 0; n < N; n += 4) {
                micro::gemm_nt_micro_f32_bf16<4, 4, UNROLL>(
                    C_f32.data() + m * N + n, N, A_f32.data() + m * K, K, W.data() + n * K, K, K, false, pf_elems);
            }
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(std::max(1, iters));
    double flops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
    return sec > 0.0 ? (flops / sec) / 1e9 : 0.0;
}

inline double bench_quant_gemm(const HardwareProfile& hw, ThreadPool& pool,
                               std::size_t M, std::size_t N, std::size_t K,
                               const aligned_vector<bf16>& A,
                               const QuantLinearWeight& W,
                               aligned_vector<bf16>& C,
                               int iters) {
    RuntimePlanner planner(hw);
    mdspan2d<const bf16> a_v(A.data(), M, K);
    mdspan2d<bf16>       c_v(C.data(), M, N);
    ops::linear_quant_bf16_out(c_v, a_v, W, nullptr, planner, pool);
    double best_sec = 1e30;
    const int n_reps = std::max(1, iters);
    for (int i = 0; i < n_reps; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        ops::linear_quant_bf16_out(c_v, a_v, W, nullptr, planner, pool);
        auto t1 = std::chrono::steady_clock::now();
        double s = std::chrono::duration<double>(t1 - t0).count();
        if (s > 0.0 && s < best_sec) best_sec = s;
    }
    double flops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
    return (best_sec < 1e29 && best_sec > 0.0) ? (flops / best_sec) / 1e9 : 0.0;
}

inline double bench_accel_quant_gops(hal::IComputeBackend* b, WeightFormat fmt,
                                     std::size_t QM, std::size_t QN, std::size_t QK, int reps) {
    std::size_t blk_e = 32, blk_b = 34;
    if (fmt == WeightFormat::GGUF_Q4_0)      { blk_e = 32;  blk_b = 18; }
    else if (fmt == WeightFormat::GGUF_Q5_0) { blk_e = 32;  blk_b = 22; }
    else if (fmt == WeightFormat::GGUF_Q4_K) { blk_e = 256; blk_b = 144; }
    else if (fmt == WeightFormat::GGUF_Q5_K) { blk_e = 256; blk_b = 176; }
    else if (fmt == WeightFormat::GGUF_Q6_K) { blk_e = 256; blk_b = 210; }
    const std::size_t nb = QK / blk_e;
    aligned_vector<std::uint8_t> raw(QN * nb * blk_b, 0);
    for (std::size_t r = 0; r < QN; ++r) {
        for (std::size_t bi = 0; bi < nb; ++bi) {
            std::uint8_t* blk = raw.data() + (r * nb + bi) * blk_b;
            if (fmt == WeightFormat::GGUF_Q6_K) {
                blk[208] = 0x66u; blk[209] = 0x2Eu;
            } else {
                blk[0] = 0x66u; blk[1] = 0x2Eu;
                if (fmt == WeightFormat::GGUF_Q4_K || fmt == WeightFormat::GGUF_Q5_K) blk[4] = 0x11u;
            }
        }
    }
    aligned_vector<bf16> qX(QM * QK, bf16::from_float(0.01f));
    aligned_vector<bf16> qY(QM * QN);
    QuantLinearWeight qW(fmt, raw.data(), QN, QK);
    auto shard = b->upload_weight_shard(qW, 0, QN);
    if (!shard) return 0.0;

    hal::LinearOpDesc d;
    d.input_x = qX.data(); d.output_y = qY.data(); d.weight = &qW;
    d.M = QM; d.N_total = QN; d.K = QK; d.row_begin = 0; d.row_count = QN;

    auto wt = b->launch_linear_async(d, &(*shard));
    if (!wt || !b->wait(*wt)) { b->free_buffer(*shard); return 0.0; }

    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < std::max(1, reps); ++it) {
        auto t = b->launch_linear_async(d, &(*shard));
        if (!t || !b->wait(*t)) { b->free_buffer(*shard); return 0.0; }
    }
    auto t1 = std::chrono::steady_clock::now();
    b->free_buffer(*shard);
    double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(std::max(1, reps));
    return sec > 0.0 ? (2.0 * static_cast<double>(QM) * static_cast<double>(QN) * static_cast<double>(QK) / sec) / 1e9 : 0.0;
}

inline QuantLinearWeight make_bench_weight(
    WeightFormat fmt, std::size_t rows, std::size_t cols,
    std::vector<aligned_vector<std::uint8_t>>& arena, ThreadPool* tp)
{
    // One synthetic-weight factory for every format (incl. F16) shared with the v6 stages
    return autotune_v6::make_weight(fmt, rows, cols, arena, tp);
}

inline void print_roofline_tables(const HardwareProfile& hw) {
    std::cout << "\n==================== PER-DTYPE ROOFLINE & EFFICIENCY ====================\n";
    std::cout << std::left
              << std::setw(12) << "Dtype"
              << std::setw(7)  << "B/wt"
              << std::setw(24) << "CPU Prefill (Roof | %)"
              << std::setw(17) << "CPU Dec BW (%)"
              << std::setw(24) << "GPU Prefill (Roof | %)"
              << std::setw(17) << "GPU Dec BW (%)" << "\n";
    std::cout << std::string(101, '-') << "\n";
    for (const auto& de : hw.dtype_rooflines) {
        auto fmt_pair = [](double act, double roof, double pct, const char* unit) {
            std::ostringstream os;
            if (act <= 0.0) return std::string("-- (CPU/N/A)");
            os << std::fixed << std::setprecision(1) << act;
            if (roof > 0.0) {
                os << " / " << std::setprecision(0) << roof << " (" << std::setprecision(0) << pct << "%)";
            } else {
                os << " " << unit;
            }
            return os.str();
        };
        auto fmt_bw = [](double bw, double pct) {
            if (bw <= 0.0) return std::string("--");
            std::ostringstream os;
            os << std::fixed << std::setprecision(1) << bw << " GB/s (" << std::setprecision(0) << pct << "%)";
            return os.str();
        };
        std::cout << std::left
                  << std::setw(12) << de.dtype
                  << std::setw(7)  << std::fixed << std::setprecision(2) << de.bytes_per_elem
                  << std::setw(24) << fmt_pair(de.cpu_prefill_gflops, de.cpu_roofline_gflops, de.cpu_prefill_eff_pct, "GF/s")
                  << std::setw(17) << fmt_bw(de.cpu_decode_gbps, de.cpu_decode_eff_pct)
                  << std::setw(24) << fmt_pair(de.gpu_prefill_gflops, de.gpu_roofline_gflops, de.gpu_prefill_eff_pct, "GF/s")
                  << std::setw(17) << fmt_bw(de.gpu_decode_gbps, de.gpu_decode_eff_pct) << "\n";
    }

    std::cout << "\n==================== HARDWARE SUBSET ROOFLINES (`--hw-*`) ====================\n";
    for (const auto& se : hw.subset_rooflines) {
        std::cout << "  --hw " << std::left << std::setw(9) << se.label
                  << " | Peak Compute: " << std::setw(8) << std::fixed << std::setprecision(1) << se.peak_gflops << " GF/s"
                  << " | Peak BW: " << std::setw(6) << se.mem_bw_gbps << " GB/s"
                  << " | " << se.recommended_mode << "\n";
    }
    std::cout << std::endl;
}

} // namespace autotune_detail

inline AutotuneResult run_hardware_autotune(HardwareProfile& hw, const AutotuneOptions& opts = {}) {
    AutotuneResult res{};
    auto emit = [&](int pct, const std::string& msg) {
        if (opts.on_progress) opts.on_progress(pct, msg);
    };

    if (opts.mobile_dims) hw.no_sleep = false;
    auto pool_ptr = std::make_unique<ThreadPool>(hw);

    const std::size_t M = opts.mobile_dims ? 48 : 64;
    const std::size_t N = opts.mobile_dims ? 896 : 1536;
    const std::size_t K = opts.mobile_dims ? 896 : 1536;
    aligned_vector<bf16> A(M * K, bf16::from_float(0.01f));
    aligned_vector<bf16> W(N * K, bf16::from_float(0.02f));
    aligned_vector<bf16> C(M * N);

    // 1. Autotune GEMM microkernel (MR x NR)
    emit(18, "Autotuning GEMM microkernel shapes (MR x NR)...");
    struct MrNr { std::size_t mr, nr; };
    std::vector<MrNr> candidates = {{4, 3}, {4, 4}, {6, 4}, {4, 6}};
    double best_gflops = 0.0;
    const int gemm_iters = opts.quick ? 2 : (opts.mobile_dims ? 3 : 5);
    for (auto [mr, nr] : candidates) {
        HardwareProfile trial = hw;
        trial.gemm_mr = mr;
        trial.gemm_nr = nr;
        double gf = autotune_detail::bench_gemm_config(trial, *pool_ptr, M, N, K, A, W, C, gemm_iters);
        if (opts.verbose_stdout) {
            std::cout << "  GEMM microkernel " << mr << "x" << nr << " -> " << gf << " GFLOP/s\n";
        }
        if (gf > best_gflops) {
            best_gflops = gf;
            hw.gemm_mr = mr;
            hw.gemm_nr = nr;
        }
    }

    // 2. Autotune K-unroll factor (1, 2, 4)
    emit(32, "Sweeping K-loop unroll factors (1x, 2x, 4x)...");
    {
        constexpr std::size_t UM = 16, UN = 64;
        const std::size_t UK = K;
        aligned_vector<float> A_u(UM * UK, 0.01f);
        aligned_vector<bf16>  W_u(UN * UK, bf16::from_float(0.02f));
        aligned_vector<float> C_u(UM * UN);
        const int u_iters = opts.quick ? 2 : (opts.mobile_dims ? 3 : 6);
        double gf1 = autotune_detail::bench_gemm_unroll<1>(UM, UN, UK, A_u, W_u, C_u, hw.prefetch_distance_bytes / 2, u_iters);
        double gf2 = autotune_detail::bench_gemm_unroll<2>(UM, UN, UK, A_u, W_u, C_u, hw.prefetch_distance_bytes / 2, u_iters);
        double gf4 = autotune_detail::bench_gemm_unroll<4>(UM, UN, UK, A_u, W_u, C_u, hw.prefetch_distance_bytes / 2, u_iters);
        hw.k_unroll = 2;
        double best_u = gf2;
        if (gf1 > best_u) { best_u = gf1; hw.k_unroll = 1; }
        if (gf4 > best_u) { best_u = gf4; hw.k_unroll = 4; }
        if (opts.verbose_stdout) {
            std::cout << "  K-unroll sweep     : u1=" << gf1 << " u2=" << gf2 << " u4=" << gf4
                      << " GFLOP/s -> selected u=" << hw.k_unroll << "\n";
        }
    }

    // 3. Autotune cache blocking (MC, KC)
    emit(46, "Tuning L1/L2 cache blocking tiles (MC x KC)...");
    std::vector<std::size_t> kc_cands = opts.quick
        ? std::vector<std::size_t>{256, 512}
        : std::vector<std::size_t>{128, 256, 512};
    for (auto kc : kc_cands) {
        for (auto mc : {std::size_t{32}, std::size_t{64}}) {
            HardwareProfile trial = hw;
            trial.tile_kc = kc;
            trial.tile_mc = mc;
            double gf = autotune_detail::bench_gemm_config(trial, *pool_ptr, M, N, K, A, W, C, gemm_iters);
            if (gf > best_gflops) {
                best_gflops = gf;
                hw.tile_kc = kc;
                hw.tile_mc = mc;
            }
        }
    }

    // 4. Hybrid P/E core individual throughput probing
    emit(58, "Benchmarking Prime/P vs Efficiency core speed ratio...");
    if (hw.e_core_count > 0 && !opts.quick) {
        pool_ptr.reset(); // Release spin threads before isolated core probe
        auto bench_single_core = [&](const CoreInfo& ci) -> double {
            HardwareProfile sp = hw;
            sp.cores = {ci};
            sp.physical_cores = 1;
            sp.optimal_gemm_threads = 1;
            sp.no_sleep = false;
            ThreadPool single_pool(sp);
            return autotune_detail::bench_gemm_config(sp, single_pool, 32, 512, opts.mobile_dims ? 896 : 1024, A, W, C, 3);
        };
        const CoreInfo* p_core = nullptr;
        const CoreInfo* e_core = nullptr;
        for (const auto& ci : hw.cores) {
            if (ci.kind == CoreKind::Performance && !p_core) p_core = &ci;
            if (ci.kind == CoreKind::Efficiency  && !e_core) e_core = &ci;
        }
        if (p_core && e_core) {
            hw.p_core_gflops = bench_single_core(*p_core);
            hw.e_core_gflops = bench_single_core(*e_core);
            if (hw.p_core_gflops > 0.0 && hw.e_core_gflops > 0.0) {
                hw.e_to_p_ratio = std::clamp(hw.e_core_gflops / hw.p_core_gflops, 0.15, 1.0);
                for (auto& ci : hw.cores) {
                    if (ci.kind == CoreKind::Efficiency) ci.speed_weight = hw.e_to_p_ratio;
                }
            }
            if (opts.verbose_stdout) {
                std::cout << "  Hybrid P/E ratio   : P=" << hw.p_core_gflops << " vs E=" << hw.e_core_gflops
                          << " GFLOP/s -> e_to_p_ratio=" << hw.e_to_p_ratio << "\n";
            }
        }
    } else {
        hw.p_core_gflops = best_gflops / static_cast<double>(std::max<std::size_t>(1, hw.physical_cores));
    }
    if (!pool_ptr) pool_ptr = std::make_unique<ThreadPool>(hw);

    // 5. Cold-DRAM GEMV (decode) NR unroll, prefetch distance, Pack-B & thread count sweep
    emit(72, "Measuring DRAM bandwidth & optimal decode threads...");
    const std::size_t min_dram_bytes = opts.mobile_dims ? (32ull * 1024 * 1024) : (64ull * 1024 * 1024);
    const std::size_t n_gemv = ((min_dram_bytes / (K * sizeof(bf16))) + 63) & ~std::size_t(63);
    aligned_vector<bf16> A1(K, bf16::from_float(0.01f));
    aligned_vector<bf16> W_big(n_gemv * K, bf16::from_float(0.02f));
    aligned_vector<bf16> C1(n_gemv);

    double best_bw = 0.0;
    const int gemv_iters = opts.mobile_dims ? 3 : 2;
    const std::size_t min_nt = opts.mobile_dims
        ? 1
        : std::min(hw.physical_cores, std::max<std::size_t>(4, hw.p_core_count > 0 ? hw.p_core_count : hw.physical_cores));
    std::vector<std::size_t> nt_candidates;
    for (std::size_t nt = hw.physical_cores; nt >= min_nt; --nt) {
        if (nt == hw.physical_cores || nt == hw.p_core_count || nt == min_nt || (nt <= 2) || (nt % 2 == 0)) {
            nt_candidates.push_back(nt);
        }
        if (nt == 0) break;
    }
    if (nt_candidates.empty()) nt_candidates.push_back(hw.physical_cores);
    for (std::size_t nr : {std::size_t{4}, std::size_t{8}}) {
        for (std::size_t nt : nt_candidates) {
            HardwareProfile trial = hw;
            trial.gemv_nr = nr;
            trial.optimal_gemv_threads = nt;
            double bw = autotune_detail::bench_gemv_config(trial, *pool_ptr, n_gemv, K, A1, W_big, C1, gemv_iters);
            const bool same_nr_fewer_threads = (hw.gemv_nr == nr && nt < hw.optimal_gemv_threads);
            const double threshold = same_nr_fewer_threads ? best_bw * 1.03 : best_bw;
            if (bw > threshold) {
                best_bw = bw;
                hw.gemv_nr = nr;
                hw.optimal_gemv_threads = nt;
            }
        }
    }

    std::vector<std::size_t> pf_cands = opts.quick
        ? std::vector<std::size_t>{128, 256}
        : std::vector<std::size_t>{0, 128, 256, 512};
    for (std::size_t pf : pf_cands) {
        HardwareProfile trial = hw;
        trial.prefetch_distance_bytes = pf;
        double bw = autotune_detail::bench_gemv_config(trial, *pool_ptr, n_gemv, K, A1, W_big, C1, gemv_iters);
        if (bw > best_bw) {
            best_bw = bw;
            hw.prefetch_distance_bytes = pf;
        }
    }

    emit(84, "Evaluating Pack-B & VNNI microkernels...");
    {
        std::vector<aligned_vector<std::uint8_t>> arena;
        QuantLinearWeight w_unpacked(mdspan2d<const bf16>(W_big.data(), n_gemv, K));
        QuantLinearWeight w_packed = convert_and_pack_weight(w_unpacked, WeightFormat::BF16, true, arena, pool_ptr.get(), hw.gemv_nr);
        double packed_bw = autotune_detail::bench_packed_gemv(hw, *pool_ptr, n_gemv, K, A1, w_packed, C1, gemv_iters);
        hw.pack_b = (packed_bw > best_bw * 1.03);
        if (opts.verbose_stdout) {
            std::cout << "  GEMV bandwidth     : unpacked=" << best_bw << " GB/s, pack_b=" << packed_bw
                      << " GB/s -> pack_b=" << (hw.pack_b ? "true" : "false") << "\n";
        }
        if (packed_bw > best_bw) best_bw = packed_bw;
    }

    // What the memory delivers, from bare read loops over more data than the caches hold. The matrix above fits partly into a
    // large last-level cache: its rate ranks the kernels, but it is not the bandwidth of the memory.
    double dram_bw = best_bw;
    if (probes::cpu_peak_supported()) {
        double read = 0.0;
        for (const auto& p : probes::measure_memory_peaks(hw, *pool_ptr))
            if (p.level == "dram" && p.op == "read") read = std::max(read, p.gbps.median);
        if (read > 0.0) dram_bw = read;
        if (opts.verbose_stdout) std::cout << "  Memory (DRAM read) : " << dram_bw << " GB/s\n";
    }
    hw.mem_bw_gbps = dram_bw;
    if (hw.numa_nodes > 1) {
        HardwareProfile local_trial = hw;
        local_trial.optimal_gemv_threads = std::max<std::size_t>(1, hw.physical_cores / hw.numa_nodes);
        hw.local_mem_bw_gbps = autotune_detail::bench_gemv_config(local_trial, *pool_ptr, n_gemv, K, A1, W_big, C1, gemv_iters);
    } else {
        hw.local_mem_bw_gbps = dram_bw;
    }
    hw.optimal_gemm_threads = hw.physical_cores;

    // 6. VNNI-2 (BF16) & VNNI-4 (Q8 & Q4 broadcast-A) GEMM sweep
    double gf_bf16 = 0.0, gf_v2 = 0.0, gf_q8rm = 0.0, gf_v4 = 0.0, gf_q4rm = 0.0, gf_q4v4 = 0.0;
    {
        const std::size_t VM = opts.mobile_dims ? 32 : 64;
        const std::size_t VN = opts.mobile_dims ? 896 : 1024;
        const std::size_t VK = opts.mobile_dims ? 896 : 1024;
        aligned_vector<bf16> VA(VM * VK, bf16::from_float(0.01f));
        aligned_vector<bf16> VW(VN * VK, bf16::from_float(0.02f));
        aligned_vector<bf16> VC(VM * VN);
        std::vector<aligned_vector<std::uint8_t>> arena;
        QuantLinearWeight w_raw(mdspan2d<const bf16>(VW.data(), VN, VK));
        QuantLinearWeight w_vnni2   = convert_and_pack_weight(w_raw, WeightFormat::BF16_VNNI2, true,  arena, pool_ptr.get());
        QuantLinearWeight w_q8      = convert_and_pack_weight(w_raw, WeightFormat::GGUF_Q8_0,  false, arena, pool_ptr.get());
        QuantLinearWeight w_vnni4   = convert_and_pack_weight(w_q8,  WeightFormat::Q8_VNNI4,   true,  arena, pool_ptr.get());
        QuantLinearWeight w_q4      = convert_and_pack_weight(w_raw, WeightFormat::GGUF_Q4_0,  false, arena, pool_ptr.get());
        QuantLinearWeight w_q4vnni4 = convert_and_pack_weight(w_q4,  WeightFormat::Q4_VNNI4,   true,  arena, pool_ptr.get());

        const int viters = (opts.quick || opts.mobile_dims) ? 3 : 6;
        gf_bf16 = autotune_detail::bench_quant_gemm(hw, *pool_ptr, VM, VN, VK, VA, w_raw,     VC, viters);
        gf_v2   = autotune_detail::bench_quant_gemm(hw, *pool_ptr, VM, VN, VK, VA, w_vnni2,   VC, viters);
        gf_q8rm = autotune_detail::bench_quant_gemm(hw, *pool_ptr, VM, VN, VK, VA, w_q8,      VC, viters);
        gf_v4   = autotune_detail::bench_quant_gemm(hw, *pool_ptr, VM, VN, VK, VA, w_vnni4,   VC, viters);
        gf_q4rm = autotune_detail::bench_quant_gemm(hw, *pool_ptr, VM, VN, VK, VA, w_q4,      VC, viters);
        gf_q4v4 = autotune_detail::bench_quant_gemm(hw, *pool_ptr, VM, VN, VK, VA, w_q4vnni4, VC, viters);
        hw.pack_vnni = (gf_v2 > gf_bf16 * 1.02) || (gf_v4 > gf_q8rm * 1.02) || (gf_q4v4 > gf_q4rm * 1.02);
        if (opts.verbose_stdout) {
            std::cout << "  VNNI-2 BF16 GEMM   : unpacked=" << gf_bf16 << " GFLOP/s, vnni2=" << gf_v2 << " GFLOP/s\n";
            std::cout << "  VNNI-4 Q8 GEMM     : row_major=" << gf_q8rm << " GFLOP/s, vnni4=" << gf_v4 << " GFLOP/s\n";
            std::cout << "  VNNI-4 Q4 GEMM     : row_major=" << gf_q4rm << " GFLOP/s, vnni4=" << gf_q4v4
                      << " GFLOP/s -> pack_vnni=" << (hw.pack_vnni ? "true" : "false") << "\n";
        }
    }

    hw.peak_gflops = std::max({best_gflops, gf_bf16, gf_v2});
    hw.vnni_peak_gflops = std::max({hw.peak_gflops, gf_q8rm, gf_v4, gf_q4v4});
    hw.compute_roofline_metrics();

    // ---- Schema v6 Stages 1-3: thread pool, per-dtype CPU microkernel policies, attention ----
    autotune_v6::V6Options v6o;
    v6o.quick      = opts.quick;
    v6o.exhaustive = opts.exhaustive && !opts.quick;
    v6o.mobile     = opts.mobile_dims;
    v6o.thermal    = opts.thermal;
    v6o.verbose    = opts.verbose_stdout;
    v6o.dtypes     = opts.dtypes;
    hw.optimal_gemm_threads = hw.physical_cores;
    emit(85, "Stage 1: barrier latency, streaming bandwidth & work-stealing granularity...");
    if (opts.verbose_stdout) std::cout << "\n[v6 Stage 1] Memory hierarchy & thread-pool probe...\n";
    autotune_v6::stage1_threadpool(hw, *pool_ptr, v6o);
    emit(85, "Stage 2: per-dtype CPU microkernel policies (dual-stride GEMV, GEMM tiles, VNNI crossover)...");
    if (opts.verbose_stdout) std::cout << "[v6 Stage 2] Per-dtype CPU microkernel autotuner...\n";
    const autotune_v6::CpuPolicyTable cpu_tab = autotune_v6::stage2_cpu_policies(hw, *pool_ptr, v6o);
    emit(86, "Stage 3: FlashGQA tiles, split-KV thresholds & prefill chunk...");
    if (opts.verbose_stdout) std::cout << "[v6 Stage 3] Attention & KV-cache autotuner...\n";
    autotune_v6::stage3_attention(hw, *pool_ptr, v6o);

    // 7. Heterogeneous GPU & NPU Discovery + Quant Profiling + Contention Matrix
    pool_ptr.reset(); // Release CPU spin threads before isolated GPU/NPU probing
    emit(87, "Probing GPU & NPU accelerators...");
    if (opts.verbose_stdout) {
        std::cout << "\n[7/7] Probing Heterogeneous GPU / NPU Accelerators & Contention Matrix...\n";
    }
    auto& reg = hal::BackendRegistry::instance();
    reg.discover_all();
    hw.accelerators.clear();
    hw.contention_matrix.clear();
    hw.dtype_rooflines.clear();
    hw.subset_rooflines.clear();

    hal::IComputeBackend* best_gpu = nullptr;
    hal::AcceleratorProfile best_gpu_prof{};
    std::vector<std::pair<hal::IComputeBackend*, std::vector<autotune_v6::AccelDtypeResult>>> accel_dtype_results;
    hal::IComputeBackend* best_npu = nullptr;
    hal::AcceleratorProfile best_npu_prof{};
    int best_gpu_tier = -1;
    double best_gpu_score = -1.0;
    const int q_reps = (opts.quick || opts.mobile_dims) ? 2 : 3;

    for (auto* b : reg.available_backends()) {
        if (opts.verbose_stdout) {
            std::cout << "  Probing [" << hal::device_class_name(b->device_class())
                      << " / " << hal::backend_kind_name(b->kind()) << "] "
                      << b->caps().name << "..." << std::flush;
        }
        auto ap = b->profile_device();
        if (ap) {
            // v6 Stage 4: deep per-accelerator autotuning (real transfers, thermal, variants, FA2, chunking)
            if (opts.verbose_stdout) std::cout << "\n";
            auto deep = autotune_v6::stage4_deep_accel(b, *ap, v6o, std::max(hw.peak_gflops, hw.vnni_peak_gflops));
            *ap = deep.prof;
            accel_dtype_results.emplace_back(b, std::move(deep.dtype_policies));
            if (b->device_class() == hal::DeviceClass::GPU) {
                const std::size_t qm = opts.mobile_dims ? 64 : 256;
                double q8_gops = autotune_detail::bench_accel_quant_gops(b, WeightFormat::GGUF_Q8_0, qm, 1024, 1024, q_reps);
                double q4_gops = autotune_detail::bench_accel_quant_gops(b, WeightFormat::GGUF_Q4_0, qm, 1024, 1024, q_reps);
                if (q8_gops > 0.0) ap->peak_int8_gops = q8_gops;
                if (q4_gops > 0.0) ap->peak_int4_gops = q4_gops;
                const double bws = std::max(1.0, ap->mem_bw_gbps);
                ap->ridge_ai_q8 = ap->peak_int8_gops / bws;
                ap->ridge_ai_q4 = ap->peak_int4_gops / bws;

                int tier = hal::gpu_backend_tier(ap->caps);
                double score = std::max({ap->peak_fp16_gflops, ap->peak_fp32_gflops, ap->peak_int4_gops})
                             + ap->mem_bw_gbps * 5.0;
                if (!best_gpu || tier > best_gpu_tier || (tier == best_gpu_tier && score > best_gpu_score)) {
                    best_gpu       = b;
                    best_gpu_tier  = tier;
                    best_gpu_score = score;
                    best_gpu_prof  = *ap;
                }
            } else if (b->device_class() == hal::DeviceClass::NPU) {
                if (!best_npu || ap->peak_int8_gops > best_npu_prof.peak_int8_gops) {
                    best_npu      = b;
                    best_npu_prof = *ap;
                }
            }
            if (opts.verbose_stdout) {
                std::cout << " Peak=" << std::max({ap->peak_fp32_gflops, ap->peak_fp16_gflops, ap->peak_bf16_gflops}) << " GF/s"
                          << ", Q8=" << ap->peak_int8_gops << " GOPS"
                          << ", Q4=" << ap->peak_int4_gops << " GOPS"
                          << ", BW=" << ap->mem_bw_gbps << " GB/s"
                          << ", launch=" << ap->launch_latency_us << " us"
                          << (ap->use_image2d ? " [image2d]" : "") << "\n";
            }
            hw.accelerators.push_back(std::move(*ap));
        } else if (opts.verbose_stdout) {
            std::cout << " skipped (" << ap.error().message << ")\n";
        }
    }
    if (best_gpu) reg.set_preferred_backend(hal::DeviceClass::GPU, best_gpu->kind());
    if (best_npu) reg.set_preferred_backend(hal::DeviceClass::NPU, best_npu->kind());
    for (const auto& c : reg.all_caps()) {
        if (c.available) continue;
        if (c.name.find("not detected") != std::string::npos) continue;
        hal::AcceleratorProfile info;
        info.caps = c;
        hw.accelerators.push_back(std::move(info));
    }

    // Stage 4: Simultaneous Multi-Device Contention Matrix (CPU+GPU, CPU+NPU, GPU+NPU, All)
    if (best_gpu || best_npu) {
        emit(90, "Measuring simultaneous CPU + GPU + NPU contention...");
        ThreadPool contention_pool(hw);
        const std::size_t CM = 64;
        const std::size_t CN = opts.mobile_dims ? 896 : 1024;
        const std::size_t CK = opts.mobile_dims ? 896 : 1024;
        aligned_vector<bf16> cA(CM * CK, bf16::from_float(0.01f));
        aligned_vector<bf16> cW(CN * CK, bf16::from_float(0.02f));
        aligned_vector<bf16> cC(CM * CN);
        const int c_comp_reps = (opts.quick || opts.mobile_dims) ? 3 : 6;
        const int c_bw_reps   = (opts.quick || opts.mobile_dims) ? 2 : 4;

        auto bench_gpu_comp = [&]() -> double {
            if (!best_gpu) return 0.0;
            auto r = best_gpu->bench_compute_gflops(CM, CN, CK, c_comp_reps);
            return r ? *r : 0.0;
        };
        auto bench_gpu_bw = [&]() -> double {
            if (!best_gpu) return 0.0;
            auto r = best_gpu->bench_bandwidth_gbps(4096, 1536, c_bw_reps);
            return r ? *r : 0.0;
        };
        auto bench_npu_comp = [&]() -> double {
            if (!best_npu) return 0.0;
            auto r = best_npu->bench_compute_gflops(64, 512, 512, 2);
            return r ? *r : 0.0;
        };
        auto bench_npu_bw = [&]() -> double {
            if (!best_npu) return 0.0;
            auto r = best_npu->bench_bandwidth_gbps(2048, 1024, 2);
            return r ? *r : 0.0;
        };

        if (best_gpu) {
            hal::ContentionEntry ce;
            ce.subset_mask = hal::kMaskCPU | hal::kMaskGPU;
            auto fg = std::async(std::launch::async, bench_gpu_comp);
            ce.cpu_eff_gflops   = autotune_detail::bench_gemm_config(hw, contention_pool, CM, CN, CK, cA, cW, cC, c_comp_reps);
            ce.gpu_eff_gflops   = fg.get();
            ce.aggregate_gflops = ce.cpu_eff_gflops + ce.gpu_eff_gflops;

            auto fgb = std::async(std::launch::async, bench_gpu_bw);
            ce.cpu_eff_bw_gbps   = autotune_detail::bench_gemv_config(hw, contention_pool, n_gemv, K, A1, W_big, C1, c_bw_reps);
            ce.gpu_eff_bw_gbps   = fgb.get();
            ce.aggregate_bw_gbps = ce.cpu_eff_bw_gbps + ce.gpu_eff_bw_gbps;
            hw.contention_matrix.push_back(ce);

            if (opts.verbose_stdout) {
                std::cout << "  Stage 4 Contention [CPU+GPU]:"
                          << " CPU=" << ce.cpu_eff_gflops << " GF/s (" << ce.cpu_eff_bw_gbps << " GB/s)"
                          << " + GPU=" << ce.gpu_eff_gflops << " GF/s (" << ce.gpu_eff_bw_gbps << " GB/s)"
                          << " -> Agg=" << ce.aggregate_gflops << " GF/s | " << ce.aggregate_bw_gbps << " GB/s\n";
            }
        }
        if (best_npu) {
            hal::ContentionEntry ce;
            ce.subset_mask = hal::kMaskCPU | hal::kMaskNPU;
            auto fn = std::async(std::launch::async, bench_npu_comp);
            ce.cpu_eff_gflops   = autotune_detail::bench_gemm_config(hw, contention_pool, CM, CN, CK, cA, cW, cC, 2);
            ce.npu_eff_gflops   = fn.get();
            ce.aggregate_gflops = ce.cpu_eff_gflops + ce.npu_eff_gflops;

            auto fnb = std::async(std::launch::async, bench_npu_bw);
            ce.cpu_eff_bw_gbps   = autotune_detail::bench_gemv_config(hw, contention_pool, n_gemv, K, A1, W_big, C1, 2);
            ce.npu_eff_bw_gbps   = fnb.get();
            ce.aggregate_bw_gbps = ce.cpu_eff_bw_gbps + ce.npu_eff_bw_gbps;
            hw.contention_matrix.push_back(ce);

            if (best_gpu) {
                hal::ContentionEntry ce_gn;
                ce_gn.subset_mask = hal::kMaskGPU | hal::kMaskNPU;
                auto fg1 = std::async(std::launch::async, bench_gpu_comp);
                auto fn1 = std::async(std::launch::async, bench_npu_comp);
                ce_gn.gpu_eff_gflops   = fg1.get();
                ce_gn.npu_eff_gflops   = fn1.get();
                ce_gn.aggregate_gflops = ce_gn.gpu_eff_gflops + ce_gn.npu_eff_gflops;

                auto fgb1 = std::async(std::launch::async, bench_gpu_bw);
                auto fnb1 = std::async(std::launch::async, bench_npu_bw);
                ce_gn.gpu_eff_bw_gbps   = fgb1.get();
                ce_gn.npu_eff_bw_gbps   = fnb1.get();
                ce_gn.aggregate_bw_gbps = ce_gn.gpu_eff_bw_gbps + ce_gn.npu_eff_bw_gbps;
                hw.contention_matrix.push_back(ce_gn);

                hal::ContentionEntry ce_all;
                ce_all.subset_mask = hal::kMaskAll;
                auto fg2 = std::async(std::launch::async, bench_gpu_comp);
                auto fn2 = std::async(std::launch::async, bench_npu_comp);
                ce_all.cpu_eff_gflops   = autotune_detail::bench_gemm_config(hw, contention_pool, CM, CN, CK, cA, cW, cC, 2);
                ce_all.gpu_eff_gflops   = fg2.get();
                ce_all.npu_eff_gflops   = fn2.get();
                ce_all.aggregate_gflops = ce_all.cpu_eff_gflops + ce_all.gpu_eff_gflops + ce_all.npu_eff_gflops;

                auto fgb2 = std::async(std::launch::async, bench_gpu_bw);
                auto fnb2 = std::async(std::launch::async, bench_npu_bw);
                ce_all.cpu_eff_bw_gbps   = autotune_detail::bench_gemv_config(hw, contention_pool, n_gemv, K, A1, W_big, C1, 2);
                ce_all.gpu_eff_bw_gbps   = fgb2.get();
                ce_all.npu_eff_bw_gbps   = fnb2.get();
                ce_all.aggregate_bw_gbps = ce_all.cpu_eff_bw_gbps + ce_all.gpu_eff_bw_gbps + ce_all.npu_eff_bw_gbps;
                hw.contention_matrix.push_back(ce_all);
            }
        }
    }

    // v6 Stage 5: quantized (DP4A + VNNI) contention entries & multi-GPU peer bandwidth
    if (best_gpu || best_npu) {
        emit(91, "Stage 5: quantized multi-device contention...");
        autotune_v6::stage5_quant_contention(hw, best_gpu, best_npu, v6o);
    }
    autotune_v6::stage5_multi_gpu_p2p(hw);
    if (best_gpu) {
        hw.attention.gpu_attn_gflops_hd64  = best_gpu_prof.flash_attn_gflops_hd64;
        hw.attention.gpu_attn_gflops_hd128 = best_gpu_prof.flash_attn_gflops_hd128;
        hw.attention.gpu_attn_gflops_hd256 = best_gpu_prof.flash_attn_gflops_hd256;
        hw.attention.gpu_kv_sync_fixed_us  = best_gpu_prof.kv_export_fixed_us;
        hw.attention.gpu_kv_sync_bw_gbps   = best_gpu_prof.kv_export_bw_gbps;
    }

    if (opts.verbose_stdout && hw.accelerators.empty()) {
        std::cout << "  No active GPU/NPU accelerators found; using CPU Peak Mode.\n";
    }

    // 8. Exhaustive Per-Dtype Roofline & Achieved Efficiency Sweep + HW Subset Guide
    emit(93, "Sweeping per-dtype rooflines & optimal execution subsets...");
    if (opts.verbose_stdout) {
        std::cout << "\n[8/8] Sweeping All Supported Dtypes vs. Hardware Roofline...\n";
    }

    struct DtypeProbeSpec {
        const char*  name;
        WeightFormat fmt;
        double       bpe;
        bool         is_int;
        bool         is_q4;
    };
    const DtypeProbeSpec specs[] = {
        {"f32",        WeightFormat::F32,        4.0000, false, false},
        {"f16",        WeightFormat::F16,        2.0000, false, false},
        {"bf16",       WeightFormat::BF16,       2.0000, false, false},
        {"bf16_vnni2", WeightFormat::BF16_VNNI2, 2.0000, false, false},
        {"q8_0",       WeightFormat::GGUF_Q8_0,  1.0625, true,  false},
        {"q8_vnni4",   WeightFormat::Q8_VNNI4,   1.1250, true,  false},
        {"q5_0",       WeightFormat::GGUF_Q5_0,  0.6875, true,  false},
        {"q4_0",       WeightFormat::GGUF_Q4_0,  0.5625, true,  true},
        {"q4_vnni4",   WeightFormat::Q4_VNNI4,   0.7500, true,  true},
        {"q4_k",       WeightFormat::GGUF_Q4_K,  0.5625, true,  true},
        {"q5_k",       WeightFormat::GGUF_Q5_K,  0.6875, true,  false},
        {"q6_k",       WeightFormat::GGUF_Q6_K,  0.8203, true,  false},
    };

    const std::size_t DM = opts.mobile_dims ? 48 : 128;
    const std::size_t DK_PRE = opts.mobile_dims ? 1024 : 2048;
    constexpr std::size_t DK = 1024;
    const std::size_t target_pre_bytes = std::clamp<std::size_t>(
        2 * std::max<std::size_t>(4ull * 1024 * 1024, hw.l3_bytes),
        opts.mobile_dims ? (8ull * 1024 * 1024) : (16ull * 1024 * 1024),
        opts.mobile_dims ? (16ull * 1024 * 1024) : (32ull * 1024 * 1024));
    const std::size_t min_cold = opts.mobile_dims ? (16ull * 1024 * 1024) : (32ull * 1024 * 1024);
    const std::size_t max_cold = opts.mobile_dims ? (32ull * 1024 * 1024) : (96ull * 1024 * 1024);
    const std::size_t target_cold_bytes = std::max<std::size_t>(
        min_cold,
        std::min<std::size_t>(max_cold, 2 * std::max<std::size_t>(4ull * 1024 * 1024, hw.l3_bytes)));

    aligned_vector<bf16> dA_pre(DM * DK_PRE, bf16::from_float(0.01f));
    aligned_vector<bf16> dA_dec(DK, bf16::from_float(0.01f));
    aligned_vector<bf16> dC_pre(DM * 16384);
    std::vector<aligned_vector<std::uint8_t>> d_arena;

    auto cpu_pool = std::make_unique<ThreadPool>(hw);
    RuntimePlanner cpu_planner(hw);
    for (const auto& sp : specs) {
        if (const auto* p = cpu_tab.get(sp.fmt)) cpu_planner.set_policy(sp.fmt, *p);   // measure tuned kernels
    }
    const int d_reps = (opts.quick || opts.mobile_dims) ? 3 : 6;

    for (const auto& sp : specs) {
        d_arena.clear();
        HardwareProfile::DtypeRooflineEntry entry;
        entry.dtype          = sp.name;
        entry.bytes_per_elem = sp.bpe;

        std::size_t dn_cpu_pre = static_cast<std::size_t>(
            static_cast<double>(target_pre_bytes) / (static_cast<double>(DK_PRE) * sp.bpe));
        dn_cpu_pre = std::clamp<std::size_t>(((dn_cpu_pre + 255) / 256) * 256,
                                             opts.mobile_dims ? 1024 : 2048, 16384);
        QuantLinearWeight w_pre = autotune_detail::make_bench_weight(sp.fmt, dn_cpu_pre, DK_PRE, d_arena, cpu_pool.get());
        {
            mdspan2d<const bf16> a_v(dA_pre.data(), DM, DK_PRE);
            mdspan2d<bf16>       c_v(dC_pre.data(), DM, dn_cpu_pre);
            ops::linear_quant_bf16_out(c_v, a_v, w_pre, nullptr, cpu_planner, *cpu_pool);
            ops::linear_quant_bf16_out(c_v, a_v, w_pre, nullptr, cpu_planner, *cpu_pool);
            auto t0 = std::chrono::steady_clock::now();
            int reps_done = 0;
            double total_sec = 0.0;
            while (reps_done < 64 && (reps_done < d_reps || total_sec < 0.25)) {
                ops::linear_quant_bf16_out(c_v, a_v, w_pre, nullptr, cpu_planner, *cpu_pool);
                ++reps_done;
                total_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            }
            entry.cpu_prefill_gflops = total_sec > 0.0
                ? (2.0 * DM * dn_cpu_pre * DK_PRE * static_cast<double>(reps_done) / total_sec) / 1e9
                : 0.0;
        }

        std::size_t n_dec_rows = static_cast<std::size_t>(
            static_cast<double>(target_cold_bytes) / (static_cast<double>(DK) * sp.bpe));
        const std::size_t max_dec_rows = opts.mobile_dims ? 32768 : 131072;
        n_dec_rows = std::clamp<std::size_t>(((n_dec_rows + 255) / 256) * 256, 4096, max_dec_rows);
        aligned_vector<bf16> dC_dec(n_dec_rows);
        QuantLinearWeight w_dec = autotune_detail::make_bench_weight(sp.fmt, n_dec_rows, DK, d_arena, cpu_pool.get());
        {
            mdspan2d<const bf16> a_v(dA_dec.data(), 1, DK);
            mdspan2d<bf16>       c_v(dC_dec.data(), 1, n_dec_rows);
            ops::linear_quant_bf16_out(c_v, a_v, w_dec, nullptr, cpu_planner, *cpu_pool);
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < d_reps; ++r) {
                ops::linear_quant_bf16_out(c_v, a_v, w_dec, nullptr, cpu_planner, *cpu_pool);
            }
            auto t1 = std::chrono::steady_clock::now();
            double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(d_reps);
            double bytes = static_cast<double>(n_dec_rows) * static_cast<double>(DK) * sp.bpe;
            entry.cpu_decode_gbps = sec > 0.0 ? (bytes / sec) / 1e9 : 0.0;
        }

        const double ai_cpu = (2.0 * DM * dn_cpu_pre * DK_PRE) /
            (static_cast<double>(DM * DK_PRE * 2) + static_cast<double>(dn_cpu_pre * DK_PRE) * sp.bpe + static_cast<double>(DM * dn_cpu_pre * 2));
        const double cpu_ceil = sp.is_int ? std::max(hw.peak_gflops, hw.vnni_peak_gflops) : hw.peak_gflops;
        entry.cpu_roofline_gflops = std::min(cpu_ceil, ai_cpu * std::max(1.0, hw.mem_bw_gbps));
        entry.cpu_prefill_eff_pct = entry.cpu_roofline_gflops > 0.0
            ? std::min(125.0, 100.0 * entry.cpu_prefill_gflops / entry.cpu_roofline_gflops) : 0.0;
        entry.cpu_decode_eff_pct = hw.mem_bw_gbps > 0.0
            ? std::min(125.0, 100.0 * entry.cpu_decode_gbps / hw.mem_bw_gbps) : 0.0;

        // Schema v6: measured per-dtype CPU kernel policy (or the analytical default when filtered out)
        entry.cpu = cpu_tab.get(sp.fmt) ? *cpu_tab.get(sp.fmt) : hw.default_cpu_policy(sp.name);
        entry.cpu_decode_gbps_aliased = cpu_tab.dec_gbps_aliased[static_cast<std::size_t>(sp.fmt)];

        hw.dtype_rooflines.push_back(entry);
    }
    cpu_pool.reset(); // Release CPU spin threads before GPU per-dtype sweep

    if (best_gpu) {
        const std::size_t GM_PRE = opts.mobile_dims ? 64   : 512;
        const std::size_t GN_PRE = opts.mobile_dims ? 1024 : 2048;
        const std::size_t GK_PRE = opts.mobile_dims ? 1024 : 2048;
        const std::size_t GN_DEC = opts.mobile_dims ? 4096 : 8192;
        aligned_vector<bf16> gA_pre(GM_PRE * GK_PRE, bf16::from_float(0.01f));
        aligned_vector<bf16> gC_pre(GM_PRE * GN_PRE);
        aligned_vector<bf16> gA_dec(DK, bf16::from_float(0.01f));
        aligned_vector<bf16> gC_dec(GN_DEC);

        for (std::size_t idx = 0; idx < sizeof(specs) / sizeof(specs[0]); ++idx) {
            const auto& sp = specs[idx];
            auto& entry = hw.dtype_rooflines[idx];
            if (sp.fmt == WeightFormat::F32 || sp.fmt == WeightFormat::BF16_VNNI2 ||
                sp.fmt == WeightFormat::Q8_VNNI4 || sp.fmt == WeightFormat::Q4_VNNI4) {
                continue;
            }
            if (sp.fmt == WeightFormat::BF16) {
                if (auto r = best_gpu->bench_compute_gflops(GM_PRE, GN_PRE, GK_PRE, d_reps)) {
                    entry.gpu_prefill_gflops = *r;
                }
                if (auto r = best_gpu->bench_bandwidth_gbps(GN_DEC, DK, d_reps)) {
                    entry.gpu_decode_gbps = *r;
                }
            } else {
                if (auto r = best_gpu->bench_quant_prefill_gflops(sp.fmt, GM_PRE, GN_PRE, GK_PRE, d_reps)) {
                    entry.gpu_prefill_gflops = *r;
                } else {
                    d_arena.clear();
                    QuantLinearWeight w_pre = autotune_detail::make_bench_weight(sp.fmt, GN_PRE, GK_PRE, d_arena, nullptr);
                    if (auto shard = best_gpu->upload_weight_shard(w_pre, 0, GN_PRE)) {
                        hal::LinearOpDesc gd;
                        gd.input_x = gA_pre.data(); gd.output_y = gC_pre.data(); gd.weight = &w_pre;
                        gd.M = GM_PRE; gd.N_total = GN_PRE; gd.K = GK_PRE; gd.row_begin = 0; gd.row_count = GN_PRE;
                        if (auto wt = best_gpu->launch_linear_async(gd, &(*shard)); wt && best_gpu->wait(*wt)) {
                            double best_sec = 1e30;
                            bool ok = true;
                            for (int rr = 0; rr < d_reps; ++rr) {
                                auto t0 = std::chrono::steady_clock::now();
                                auto tk = best_gpu->launch_linear_async(gd, &(*shard));
                                if (!tk || !best_gpu->wait(*tk)) { ok = false; break; }
                                auto t1 = std::chrono::steady_clock::now();
                                double s = std::chrono::duration<double>(t1 - t0).count();
                                if (s > 0.0 && s < best_sec) best_sec = s;
                            }
                            if (ok && best_sec < 1e29 && best_sec > 0.0) {
                                const double ovh_sec = std::min(
                                    best_sec * 0.35,
                                    (best_gpu_prof.launch_latency_us + best_gpu_prof.sync_latency_us) * 1e-6);
                                const double eff_sec = std::max(1e-9, best_sec - ovh_sec);
                                entry.gpu_prefill_gflops = (2.0 * GM_PRE * GN_PRE * GK_PRE / eff_sec) / 1e9;
                            }
                        }
                        best_gpu->free_buffer(*shard);
                    }
                }

                d_arena.clear();
                QuantLinearWeight w_dec = autotune_detail::make_bench_weight(sp.fmt, GN_DEC, DK, d_arena, nullptr);
                if (auto shard = best_gpu->upload_weight_shard(w_dec, 0, GN_DEC)) {
                    hal::LinearOpDesc gd;
                    gd.input_x = gA_dec.data(); gd.output_y = gC_dec.data(); gd.weight = &w_dec;
                    gd.M = 1; gd.N_total = GN_DEC; gd.K = DK; gd.row_begin = 0; gd.row_count = GN_DEC;
                    if (auto wt = best_gpu->launch_linear_async(gd, &(*shard)); wt && best_gpu->wait(*wt)) {
                        auto t0 = std::chrono::steady_clock::now();
                        bool ok = true;
                        for (int r = 0; r < d_reps; ++r) {
                            auto tk = best_gpu->launch_linear_async(gd, &(*shard));
                            if (!tk || !best_gpu->wait(*tk)) { ok = false; break; }
                        }
                        auto t1 = std::chrono::steady_clock::now();
                        double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(d_reps);
                        if (ok && sec > 0.0) {
                            double bytes = static_cast<double>(GN_DEC) * static_cast<double>(DK) * sp.bpe;
                            entry.gpu_decode_gbps = (bytes / sec) / 1e9;
                        }
                    }
                    best_gpu->free_buffer(*shard);
                }
            }

            const double ai_gpu = (2.0 * GM_PRE * GN_PRE * GK_PRE) /
                (static_cast<double>(GM_PRE * GK_PRE * 2) + static_cast<double>(GN_PRE * GK_PRE) * sp.bpe + static_cast<double>(GM_PRE * GN_PRE * 2));
            const double gpu_bf16_peak = std::max({best_gpu_prof.peak_fp32_gflops, best_gpu_prof.peak_fp16_gflops, best_gpu_prof.peak_bf16_gflops});
            const double gpu_ceil = sp.is_q4
                ? (best_gpu_prof.peak_int4_gops > 0.0 ? std::max(best_gpu_prof.peak_int4_gops, entry.gpu_prefill_gflops) : gpu_bf16_peak)
                : (sp.is_int
                    ? (best_gpu_prof.peak_int8_gops > 0.0 ? std::max(best_gpu_prof.peak_int8_gops, entry.gpu_prefill_gflops) : gpu_bf16_peak)
                    : gpu_bf16_peak);
            entry.gpu_roofline_gflops = std::min(gpu_ceil, ai_gpu * std::max(1.0, best_gpu_prof.mem_bw_gbps));
            entry.gpu_prefill_eff_pct = entry.gpu_roofline_gflops > 0.0
                ? std::min(125.0, 100.0 * entry.gpu_prefill_gflops / entry.gpu_roofline_gflops) : 0.0;
            entry.gpu_decode_eff_pct = best_gpu_prof.mem_bw_gbps > 0.0
                ? std::min(125.0, 100.0 * entry.gpu_decode_gbps / best_gpu_prof.mem_bw_gbps) : 0.0;
        }
    }

    // Schema v6: per-dtype GPU backend selection with a resident-engine bonus (a model stays on the
    // primary GPU API unless another API is >= 15 % faster for that dtype on both decode and prefill)
    for (std::size_t di = 0; di < hw.dtype_rooflines.size() && di < sizeof(specs) / sizeof(specs[0]); ++di) {
        auto& entry = hw.dtype_rooflines[di];
        const WeightFormat f = specs[di].fmt;
        const autotune_v6::AccelDtypeResult* primary = nullptr;
        const autotune_v6::AccelDtypeResult* best = nullptr;
        for (const auto& [b, results] : accel_dtype_results) {
            if (b->device_class() != hal::DeviceClass::GPU) continue;
            for (const auto& r : results) {
                if (r.fmt != f) continue;
                if (b == best_gpu) primary = &r;
                if (!best || r.decode_s + r.prefill_s < best->decode_s + best->prefill_s) best = &r;
            }
        }
        const autotune_v6::AccelDtypeResult* pick = primary;
        if (best && (!primary || (best->decode_s * 1.15 < primary->decode_s && best->prefill_s * 1.15 < primary->prefill_s))) {
            pick = best;
        }
        if (pick) entry.gpu = pick->pol;
    }

    // Hardware subset ceiling summary (`--hw-*` flags)
    {
        const double cpu_gf = std::max(hw.peak_gflops, hw.vnni_peak_gflops);
        const double cpu_bw = hw.mem_bw_gbps;
        const double gpu_gf = best_gpu ? std::max({best_gpu_prof.peak_fp32_gflops, best_gpu_prof.peak_fp16_gflops, best_gpu_prof.peak_bf16_gflops}) : 0.0;
        const double gpu_bw = best_gpu ? best_gpu_prof.mem_bw_gbps : 0.0;
        const double npu_gf = best_npu ? std::max(best_npu_prof.peak_int8_gops, best_npu_prof.peak_fp16_gflops) : 0.0;
        const double npu_bw = best_npu ? best_npu_prof.mem_bw_gbps : 0.0;

        for (std::uint8_t m = 1; m <= 7; ++m) {
            if ((m & hal::kMaskGPU) && !best_gpu) continue;
            if ((m & hal::kMaskNPU) && !best_npu) continue;
            HardwareProfile::SubsetRooflineEntry se;
            se.subset_mask = m;
            se.label = hal::hw_mask_name(m);
            const hal::ContentionEntry* ce = nullptr;
            for (const auto& c : hw.contention_matrix) {
                if (c.subset_mask == m && !c.quantized) { ce = &c; break; }
            }
            if (ce && ce->aggregate_gflops > 0.0) {
                se.peak_gflops = ce->aggregate_gflops;
                se.mem_bw_gbps = ce->aggregate_bw_gbps;
            } else {
                if (m & hal::kMaskCPU) { se.peak_gflops += cpu_gf; se.mem_bw_gbps += cpu_bw; }
                if (m & hal::kMaskGPU) { se.peak_gflops += gpu_gf; se.mem_bw_gbps += gpu_bw; }
                if (m & hal::kMaskNPU) { se.peak_gflops += npu_gf; se.mem_bw_gbps += npu_bw; }
            }
            if (m == hal::kMaskCPU) {
                se.recommended_mode = "CPU Peak (" + std::string(isa_name(hw.best_isa)) + ")";
            } else if (m == hal::kMaskGPU) {
                se.recommended_mode = (best_gpu->kind() == hal::BackendKind::CUDA)
                    ? std::string("GPU-Resident CUDA Graph / Kernels")
                    : (std::string("GPU-Resident Kernels (") + hal::backend_kind_name(best_gpu->kind()) + ")");
            } else if (m == hal::kMaskNPU) {
                se.recommended_mode = "NPU Offload (CPU fallback if overflow)";
            } else if ((m & hal::kMaskGPU) && (m & hal::kMaskNPU) && (m & hal::kMaskCPU)) {
                se.recommended_mode = "Tiered GPU -> NPU -> CPU Auto";
            } else if ((m & hal::kMaskGPU) && (m & hal::kMaskCPU)) {
                se.recommended_mode = "GPU-Resident (models <= VRAM) / CPU+GPU Spill";
            } else {
                se.recommended_mode = "Tiered Multi-Device Auto";
            }
            hw.subset_rooflines.push_back(std::move(se));
        }
    }

    emit(97, "Recording rooflines per physical device...");
    autotune_v7::run_rooflines(hw, reg.available_backends(), v6o);

    // Schema v6 fingerprint (CPU + OS kernel + primary GPU driver) for stale-profile detection
    hw.profile_schema_version = kProfileSchemaVersion;
    hw.fingerprint = ProfileFingerprint::capture_host(hw.cpu_model, isa_name(hw.best_isa));
    if (best_gpu) {
        hw.fingerprint.primary_gpu_name   = best_gpu->caps().name;
        hw.fingerprint.primary_gpu_driver = best_gpu->caps().driver_ver;
    }

    if (opts.verbose_stdout) {
        autotune_detail::print_roofline_tables(hw);
        autotune_v6::print_policy_report(hw);
    }

    // Apply user env overrides LAST so compiled header & JSON honor user configuration!
    hw.apply_env_overrides();

    res.best_gemm_gflops = best_gflops;
    res.best_gemv_gbps   = best_bw;
    return res;
}

} // namespace drex
