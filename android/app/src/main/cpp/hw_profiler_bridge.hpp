#pragma once

#include "kai/core/gemm.hpp"
#include "kai/core/hw_profile.hpp"
#include "kai/core/microkernels.hpp"
#include "kai/core/parallel.hpp"
#include "kai/core/planner.hpp"
#include "kai/core/quant_weights.hpp"
#include "kai/core/types.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>
#include <vector>

namespace drex {

namespace detail {

inline double bench_gemm_cfg(const kai::HardwareProfile& hw, kai::ThreadPool& pool,
                             std::size_t M, std::size_t N, std::size_t K,
                             const kai::aligned_vector<kai::bf16>& A,
                             const kai::aligned_vector<kai::bf16>& W,
                             kai::aligned_vector<kai::bf16>& C,
                             int iters = 3) {
    kai::RuntimePlanner planner(hw);
    kai::mdspan2d<const kai::bf16> a_v(A.data(), M, K);
    kai::mdspan2d<const kai::bf16> w_v(W.data(), N, K);
    kai::mdspan2d<kai::bf16>       c_v(C.data(), M, N);

    kai::ops::linear_bf16_out(c_v, a_v, w_v, nullptr, planner, pool);

    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        kai::ops::linear_bf16_out(c_v, a_v, w_v, nullptr, planner, pool);
    }
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(iters);
    double flops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
    return sec > 0.0 ? (flops / sec) / 1e9 : 0.0;
}

inline double bench_gemv_cfg(const kai::HardwareProfile& hw, kai::ThreadPool& pool,
                             std::size_t N, std::size_t K,
                             const kai::aligned_vector<kai::bf16>& A,
                             const kai::aligned_vector<kai::bf16>& W,
                             kai::aligned_vector<kai::bf16>& C,
                             int iters = 3) {
    kai::RuntimePlanner planner(hw);
    kai::mdspan2d<const kai::bf16> a_v(A.data(), 1, K);
    kai::mdspan2d<const kai::bf16> w_v(W.data(), N, K);
    kai::mdspan2d<kai::bf16>       c_v(C.data(), 1, N);

    kai::ops::linear_bf16_out(c_v, a_v, w_v, nullptr, planner, pool);

    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        kai::ops::linear_bf16_out(c_v, a_v, w_v, nullptr, planner, pool);
    }
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(iters);
    double bytes = static_cast<double>(N * K * sizeof(kai::bf16));
    return sec > 0.0 ? (bytes / sec) / 1e9 : 0.0;
}

inline double bench_packed_gemv_cfg(const kai::HardwareProfile& hw, kai::ThreadPool& pool,
                                    std::size_t N, std::size_t K,
                                    const kai::aligned_vector<kai::bf16>& A,
                                    const kai::QuantLinearWeight& W_packed,
                                    kai::aligned_vector<kai::bf16>& C,
                                    int iters = 3) {
    kai::RuntimePlanner planner(hw);
    kai::mdspan2d<const kai::bf16> a_v(A.data(), 1, K);
    kai::mdspan2d<kai::bf16>       c_v(C.data(), 1, N);

    kai::ops::linear_quant_bf16_out(c_v, a_v, W_packed, nullptr, planner, pool);

    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        kai::ops::linear_quant_bf16_out(c_v, a_v, W_packed, nullptr, planner, pool);
    }
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(iters);
    double bytes = static_cast<double>(N * K * sizeof(kai::bf16));
    return sec > 0.0 ? (bytes / sec) / 1e9 : 0.0;
}

template <std::size_t UNROLL>
inline double bench_gemm_unroll_cfg(std::size_t M, std::size_t N, std::size_t K,
                                    const kai::aligned_vector<float>& A_f32,
                                    const kai::aligned_vector<kai::bf16>& W,
                                    kai::aligned_vector<float>& C_f32,
                                    std::size_t pf_elems,
                                    int iters = 4) {
    for (std::size_t m = 0; m < M; m += 4) {
        for (std::size_t n = 0; n < N; n += 4) {
            kai::micro::gemm_nt_micro_f32_bf16<4, 4, UNROLL>(
                C_f32.data() + m * N + n, N, A_f32.data() + m * K, K, W.data() + n * K, K, K, false, pf_elems);
        }
    }
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
        for (std::size_t m = 0; m < M; m += 4) {
            for (std::size_t n = 0; n < N; n += 4) {
                kai::micro::gemm_nt_micro_f32_bf16<4, 4, UNROLL>(
                    C_f32.data() + m * N + n, N, A_f32.data() + m * K, K, W.data() + n * K, K, K, false, pf_elems);
            }
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(iters);
    double flops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
    return sec > 0.0 ? (flops / sec) / 1e9 : 0.0;
}

inline double bench_quant_gemm_cfg(const kai::HardwareProfile& hw, kai::ThreadPool& pool,
                                   std::size_t M, std::size_t N, std::size_t K,
                                   const kai::aligned_vector<kai::bf16>& A,
                                   const kai::QuantLinearWeight& W,
                                   kai::aligned_vector<kai::bf16>& C,
                                   int iters = 3) {
    kai::RuntimePlanner planner(hw);
    kai::mdspan2d<const kai::bf16> a_v(A.data(), M, K);
    kai::mdspan2d<kai::bf16>       c_v(C.data(), M, N);
    kai::ops::linear_quant_bf16_out(c_v, a_v, W, nullptr, planner, pool);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        kai::ops::linear_quant_bf16_out(c_v, a_v, W, nullptr, planner, pool);
    }
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(iters);
    double flops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
    return sec > 0.0 ? (flops / sec) / 1e9 : 0.0;
}

} // namespace detail

inline std::string run_device_profiler(
    const std::filesystem::path& out_json,
    const std::function<void(int, const std::string&)>& on_progress)
{
    auto emit = [&](int pct, const std::string& msg) {
        if (on_progress) on_progress(pct, msg);
    };

    emit(5, "Probing ARMv9/NEON CPU topology, caches & ISA...");
    kai::HardwareProfile hw = kai::HardwareProfile::probe_live();
    hw.no_sleep = true;
    kai::ThreadPool pool(hw);

    // Representative Qwen2.5-0.5B dimensions (hidden=896)
    constexpr std::size_t M = 48, N = 896, K = 896;
    kai::aligned_vector<kai::bf16> A(M * K, kai::bf16::from_float(0.01f));
    kai::aligned_vector<kai::bf16> W(N * K, kai::bf16::from_float(0.02f));
    kai::aligned_vector<kai::bf16> C(M * N);

    // 1. Autotune GEMM microkernel (MR x NR)
    emit(18, "Autotuning GEMM microkernel shapes (MR x NR)...");
    struct MrNr { std::size_t mr, nr; };
    std::vector<MrNr> candidates = {{4, 3}, {4, 4}, {6, 4}, {4, 6}};
    double best_gflops = 0.0;
    for (auto [mr, nr] : candidates) {
        kai::HardwareProfile trial = hw;
        trial.gemm_mr = mr;
        trial.gemm_nr = nr;
        double gf = detail::bench_gemm_cfg(trial, pool, M, N, K, A, W, C, 3);
        if (gf > best_gflops) {
            best_gflops = gf;
            hw.gemm_mr = mr;
            hw.gemm_nr = nr;
        }
    }

    // 2. Autotune K-unroll factor (1, 2, 4)
    emit(32, "Sweeping K-loop unroll factors (1x, 2x, 4x)...");
    {
        constexpr std::size_t UM = 16, UN = 64, UK = 896;
        kai::aligned_vector<float> A_u(UM * UK, 0.01f);
        kai::aligned_vector<kai::bf16> W_u(UN * UK, kai::bf16::from_float(0.02f));
        kai::aligned_vector<float> C_u(UM * UN);
        double gf1 = detail::bench_gemm_unroll_cfg<1>(UM, UN, UK, A_u, W_u, C_u, hw.prefetch_distance_bytes / 2, 3);
        double gf2 = detail::bench_gemm_unroll_cfg<2>(UM, UN, UK, A_u, W_u, C_u, hw.prefetch_distance_bytes / 2, 3);
        double gf4 = detail::bench_gemm_unroll_cfg<4>(UM, UN, UK, A_u, W_u, C_u, hw.prefetch_distance_bytes / 2, 3);
        hw.k_unroll = 2;
        double best_u = gf2;
        if (gf1 > best_u) { best_u = gf1; hw.k_unroll = 1; }
        if (gf4 > best_u) { best_u = gf4; hw.k_unroll = 4; }
    }

    // 3. Autotune cache blocking (MC, KC)
    emit(46, "Tuning L1/L2 cache blocking tiles (MC x KC)...");
    for (std::size_t kc : {std::size_t{128}, std::size_t{256}, std::size_t{512}}) {
        for (std::size_t mc : {std::size_t{32}, std::size_t{64}}) {
            kai::HardwareProfile trial = hw;
            trial.tile_kc = kc;
            trial.tile_mc = mc;
            double gf = detail::bench_gemm_cfg(trial, pool, M, N, K, A, W, C, 3);
            if (gf > best_gflops) {
                best_gflops = gf;
                hw.tile_kc = kc;
                hw.tile_mc = mc;
            }
        }
    }

    // 4. Hybrid P/E core individual throughput probing
    emit(58, "Benchmarking Prime/P vs Efficiency core speed ratio...");
    if (hw.e_core_count > 0) {
        auto bench_single = [&](const kai::CoreInfo& ci) -> double {
            kai::HardwareProfile sp = hw;
            sp.cores = {ci};
            sp.physical_cores = 1;
            sp.optimal_gemm_threads = 1;
            sp.no_sleep = false;
            kai::ThreadPool single_pool(sp);
            return detail::bench_gemm_cfg(sp, single_pool, 32, 512, 896, A, W, C, 3);
        };
        const kai::CoreInfo* p_core = nullptr;
        const kai::CoreInfo* e_core = nullptr;
        for (const auto& ci : hw.cores) {
            if (ci.kind == kai::CoreKind::Performance && !p_core) p_core = &ci;
            if (ci.kind == kai::CoreKind::Efficiency  && !e_core) e_core = &ci;
        }
        if (p_core && e_core) {
            hw.p_core_gflops = bench_single(*p_core);
            hw.e_core_gflops = bench_single(*e_core);
            if (hw.p_core_gflops > 0.0 && hw.e_core_gflops > 0.0) {
                hw.e_to_p_ratio = std::clamp(hw.e_core_gflops / hw.p_core_gflops, 0.15, 1.0);
                for (auto& ci : hw.cores) {
                    if (ci.kind == kai::CoreKind::Efficiency) ci.speed_weight = hw.e_to_p_ratio;
                }
            }
        }
    } else {
        hw.p_core_gflops = best_gflops / static_cast<double>(std::max<std::size_t>(1, hw.physical_cores));
    }

    // 5. Cold-DRAM GEMV (decode) NR unroll, prefetch, Pack-B & thread count sweep
    emit(72, "Measuring DRAM bandwidth & optimal decode threads...");
    const std::size_t dram_bytes = 32ull * 1024 * 1024;
    const std::size_t n_gemv = ((dram_bytes / (K * sizeof(kai::bf16))) + 63) & ~std::size_t(63);
    kai::aligned_vector<kai::bf16> A1(K, kai::bf16::from_float(0.01f));
    kai::aligned_vector<kai::bf16> W_big(n_gemv * K, kai::bf16::from_float(0.02f));
    kai::aligned_vector<kai::bf16> C1(n_gemv);

    double best_bw = 0.0;
    for (std::size_t nr : {std::size_t{4}, std::size_t{8}}) {
        for (std::size_t nt = 1; nt <= hw.physical_cores; ++nt) {
            if (nt > 2 && nt < hw.physical_cores && (nt % 2 != 0)) continue;
            kai::HardwareProfile trial = hw;
            trial.gemv_nr = nr;
            trial.optimal_gemv_threads = nt;
            double bw = detail::bench_gemv_cfg(trial, pool, n_gemv, K, A1, W_big, C1, 3);
            if (bw > best_bw) {
                best_bw = bw;
                hw.gemv_nr = nr;
                hw.optimal_gemv_threads = nt;
            }
        }
    }

    for (std::size_t pf : {std::size_t{0}, std::size_t{128}, std::size_t{256}, std::size_t{512}}) {
        kai::HardwareProfile trial = hw;
        trial.prefetch_distance_bytes = pf;
        double bw = detail::bench_gemv_cfg(trial, pool, n_gemv, K, A1, W_big, C1, 3);
        if (bw > best_bw) {
            best_bw = bw;
            hw.prefetch_distance_bytes = pf;
        }
    }

    emit(84, "Evaluating Pack-B & VNNI-4 Q8 microkernels...");
    {
        std::vector<kai::aligned_vector<std::uint8_t>> arena;
        kai::QuantLinearWeight w_unpacked(kai::mdspan2d<const kai::bf16>(W_big.data(), n_gemv, K));
        kai::QuantLinearWeight w_packed = kai::convert_and_pack_weight(
            w_unpacked, kai::WeightFormat::BF16, true, arena, &pool, hw.gemv_nr);
        double packed_bw = detail::bench_packed_gemv_cfg(hw, pool, n_gemv, K, A1, w_packed, C1, 3);
        hw.pack_b = (packed_bw > best_bw * 1.02);
        if (packed_bw > best_bw) best_bw = packed_bw;
    }

    hw.mem_bw_gbps = best_bw;
    hw.local_mem_bw_gbps = best_bw;
    hw.optimal_gemm_threads = hw.physical_cores;

    // 6. VNNI-2 & VNNI-4 Q8 GEMM sweep
    double gf_bf16 = 0.0, gf_v2 = 0.0, gf_q8rm = 0.0, gf_v4 = 0.0;
    {
        constexpr std::size_t VM = 32, VN = 896, VK = 896;
        kai::aligned_vector<kai::bf16> VA(VM * VK, kai::bf16::from_float(0.01f));
        kai::aligned_vector<kai::bf16> VW(VN * VK, kai::bf16::from_float(0.02f));
        kai::aligned_vector<kai::bf16> VC(VM * VN);
        std::vector<kai::aligned_vector<std::uint8_t>> arena;
        kai::QuantLinearWeight w_raw(kai::mdspan2d<const kai::bf16>(VW.data(), VN, VK));
        kai::QuantLinearWeight w_vnni2 = kai::convert_and_pack_weight(w_raw, kai::WeightFormat::BF16_VNNI2, true, arena, &pool);
        kai::QuantLinearWeight w_q8    = kai::convert_and_pack_weight(w_raw, kai::WeightFormat::GGUF_Q8_0, false, arena, &pool);
        kai::QuantLinearWeight w_vnni4 = kai::convert_and_pack_weight(w_q8,  kai::WeightFormat::Q8_VNNI4, true, arena, &pool);

        gf_bf16 = detail::bench_quant_gemm_cfg(hw, pool, VM, VN, VK, VA, w_raw, VC, 2);
        gf_v2   = detail::bench_quant_gemm_cfg(hw, pool, VM, VN, VK, VA, w_vnni2, VC, 2);
        gf_q8rm = detail::bench_quant_gemm_cfg(hw, pool, VM, VN, VK, VA, w_q8, VC, 2);
        gf_v4   = detail::bench_quant_gemm_cfg(hw, pool, VM, VN, VK, VA, w_vnni4, VC, 2);
        hw.pack_vnni = (gf_v2 > gf_bf16 * 1.02) || (gf_v4 > gf_q8rm * 1.02);
    }

    hw.peak_gflops = std::max({best_gflops, gf_bf16, gf_v2});
    hw.vnni_peak_gflops = std::max({hw.peak_gflops, gf_q8rm, gf_v4});
    hw.compute_roofline_metrics();

    emit(95, "Saving tuned hardware profile...");
    if (out_json.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(out_json.parent_path(), ec);
    }
    (void)hw.save_json(out_json);

    std::ifstream ifs(out_json);
    std::ostringstream ss;
    if (ifs) ss << ifs.rdbuf();
    emit(100, "Peak performance profile complete!");
    return ss.str();
}

} // namespace drex
