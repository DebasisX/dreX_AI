#pragma once

#include "drex/core/gemm.hpp"
#include "drex/core/hw_profile.hpp"
#include "drex/core/microkernels.hpp"
#include "drex/core/parallel.hpp"
#include "drex/core/planner.hpp"
#include "drex/core/quant_weights.hpp"
#include "drex/core/types.hpp"
#include "drex/hal/backend.hpp"
#include "drex/hal/hetero_planner.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <sstream>
#include <string>
#include <vector>

namespace drex {

namespace detail {

inline double bench_gemm_cfg(const drex::HardwareProfile& hw, drex::ThreadPool& pool,
                             std::size_t M, std::size_t N, std::size_t K,
                             const drex::aligned_vector<drex::bf16>& A,
                             const drex::aligned_vector<drex::bf16>& W,
                             drex::aligned_vector<drex::bf16>& C,
                             int iters = 3) {
    drex::RuntimePlanner planner(hw);
    drex::mdspan2d<const drex::bf16> a_v(A.data(), M, K);
    drex::mdspan2d<const drex::bf16> w_v(W.data(), N, K);
    drex::mdspan2d<drex::bf16>       c_v(C.data(), M, N);

    drex::ops::linear_bf16_out(c_v, a_v, w_v, nullptr, planner, pool);

    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        drex::ops::linear_bf16_out(c_v, a_v, w_v, nullptr, planner, pool);
    }
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(iters);
    double flops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
    return sec > 0.0 ? (flops / sec) / 1e9 : 0.0;
}

inline double bench_gemv_cfg(const drex::HardwareProfile& hw, drex::ThreadPool& pool,
                             std::size_t N, std::size_t K,
                             const drex::aligned_vector<drex::bf16>& A,
                             const drex::aligned_vector<drex::bf16>& W,
                             drex::aligned_vector<drex::bf16>& C,
                             int iters = 3) {
    drex::RuntimePlanner planner(hw);
    drex::mdspan2d<const drex::bf16> a_v(A.data(), 1, K);
    drex::mdspan2d<const drex::bf16> w_v(W.data(), N, K);
    drex::mdspan2d<drex::bf16>       c_v(C.data(), 1, N);

    drex::ops::linear_bf16_out(c_v, a_v, w_v, nullptr, planner, pool);

    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        drex::ops::linear_bf16_out(c_v, a_v, w_v, nullptr, planner, pool);
    }
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(iters);
    double bytes = static_cast<double>(N * K * sizeof(drex::bf16));
    return sec > 0.0 ? (bytes / sec) / 1e9 : 0.0;
}

inline double bench_packed_gemv_cfg(const drex::HardwareProfile& hw, drex::ThreadPool& pool,
                                    std::size_t N, std::size_t K,
                                    const drex::aligned_vector<drex::bf16>& A,
                                    const drex::QuantLinearWeight& W_packed,
                                    drex::aligned_vector<drex::bf16>& C,
                                    int iters = 3) {
    drex::RuntimePlanner planner(hw);
    drex::mdspan2d<const drex::bf16> a_v(A.data(), 1, K);
    drex::mdspan2d<drex::bf16>       c_v(C.data(), 1, N);

    drex::ops::linear_quant_bf16_out(c_v, a_v, W_packed, nullptr, planner, pool);

    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        drex::ops::linear_quant_bf16_out(c_v, a_v, W_packed, nullptr, planner, pool);
    }
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(iters);
    double bytes = static_cast<double>(N * K * sizeof(drex::bf16));
    return sec > 0.0 ? (bytes / sec) / 1e9 : 0.0;
}

template <std::size_t UNROLL>
inline double bench_gemm_unroll_cfg(std::size_t M, std::size_t N, std::size_t K,
                                    const drex::aligned_vector<float>& A_f32,
                                    const drex::aligned_vector<drex::bf16>& W,
                                    drex::aligned_vector<float>& C_f32,
                                    std::size_t pf_elems,
                                    int iters = 4) {
    for (std::size_t m = 0; m < M; m += 4) {
        for (std::size_t n = 0; n < N; n += 4) {
            drex::micro::gemm_nt_micro_f32_bf16<4, 4, UNROLL>(
                C_f32.data() + m * N + n, N, A_f32.data() + m * K, K, W.data() + n * K, K, K, false, pf_elems);
        }
    }
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
        for (std::size_t m = 0; m < M; m += 4) {
            for (std::size_t n = 0; n < N; n += 4) {
                drex::micro::gemm_nt_micro_f32_bf16<4, 4, UNROLL>(
                    C_f32.data() + m * N + n, N, A_f32.data() + m * K, K, W.data() + n * K, K, K, false, pf_elems);
            }
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(iters);
    double flops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
    return sec > 0.0 ? (flops / sec) / 1e9 : 0.0;
}

inline double bench_quant_gemm_cfg(const drex::HardwareProfile& hw, drex::ThreadPool& pool,
                                   std::size_t M, std::size_t N, std::size_t K,
                                   const drex::aligned_vector<drex::bf16>& A,
                                   const drex::QuantLinearWeight& W,
                                   drex::aligned_vector<drex::bf16>& C,
                                   int iters = 3) {
    drex::RuntimePlanner planner(hw);
    drex::mdspan2d<const drex::bf16> a_v(A.data(), M, K);
    drex::mdspan2d<drex::bf16>       c_v(C.data(), M, N);
    drex::ops::linear_quant_bf16_out(c_v, a_v, W, nullptr, planner, pool);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        drex::ops::linear_quant_bf16_out(c_v, a_v, W, nullptr, planner, pool);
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
    drex::HardwareProfile hw = drex::HardwareProfile::probe_live();
    hw.no_sleep = false;
    drex::ThreadPool pool(hw);

    // Representative Qwen2.5-0.5B dimensions (hidden=896)
    constexpr std::size_t M = 48, N = 896, K = 896;
    drex::aligned_vector<drex::bf16> A(M * K, drex::bf16::from_float(0.01f));
    drex::aligned_vector<drex::bf16> W(N * K, drex::bf16::from_float(0.02f));
    drex::aligned_vector<drex::bf16> C(M * N);

    // 1. Autotune GEMM microkernel (MR x NR)
    emit(18, "Autotuning GEMM microkernel shapes (MR x NR)...");
    struct MrNr { std::size_t mr, nr; };
    std::vector<MrNr> candidates = {{4, 3}, {4, 4}, {6, 4}, {4, 6}};
    double best_gflops = 0.0;
    for (auto [mr, nr] : candidates) {
        drex::HardwareProfile trial = hw;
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
        drex::aligned_vector<float> A_u(UM * UK, 0.01f);
        drex::aligned_vector<drex::bf16> W_u(UN * UK, drex::bf16::from_float(0.02f));
        drex::aligned_vector<float> C_u(UM * UN);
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
            drex::HardwareProfile trial = hw;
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
        auto bench_single = [&](const drex::CoreInfo& ci) -> double {
            drex::HardwareProfile sp = hw;
            sp.cores = {ci};
            sp.physical_cores = 1;
            sp.optimal_gemm_threads = 1;
            sp.no_sleep = false;
            drex::ThreadPool single_pool(sp);
            return detail::bench_gemm_cfg(sp, single_pool, 32, 512, 896, A, W, C, 3);
        };
        const drex::CoreInfo* p_core = nullptr;
        const drex::CoreInfo* e_core = nullptr;
        for (const auto& ci : hw.cores) {
            if (ci.kind == drex::CoreKind::Performance && !p_core) p_core = &ci;
            if (ci.kind == drex::CoreKind::Efficiency  && !e_core) e_core = &ci;
        }
        if (p_core && e_core) {
            hw.p_core_gflops = bench_single(*p_core);
            hw.e_core_gflops = bench_single(*e_core);
            if (hw.p_core_gflops > 0.0 && hw.e_core_gflops > 0.0) {
                hw.e_to_p_ratio = std::clamp(hw.e_core_gflops / hw.p_core_gflops, 0.15, 1.0);
                for (auto& ci : hw.cores) {
                    if (ci.kind == drex::CoreKind::Efficiency) ci.speed_weight = hw.e_to_p_ratio;
                }
            }
        }
    } else {
        hw.p_core_gflops = best_gflops / static_cast<double>(std::max<std::size_t>(1, hw.physical_cores));
    }

    // 5. Cold-DRAM GEMV (decode) NR unroll, prefetch, Pack-B & thread count sweep
    emit(72, "Measuring DRAM bandwidth & optimal decode threads...");
    const std::size_t dram_bytes = 32ull * 1024 * 1024;
    const std::size_t n_gemv = ((dram_bytes / (K * sizeof(drex::bf16))) + 63) & ~std::size_t(63);
    drex::aligned_vector<drex::bf16> A1(K, drex::bf16::from_float(0.01f));
    drex::aligned_vector<drex::bf16> W_big(n_gemv * K, drex::bf16::from_float(0.02f));
    drex::aligned_vector<drex::bf16> C1(n_gemv);

    double best_bw = 0.0;
    for (std::size_t nr : {std::size_t{4}, std::size_t{8}}) {
        for (std::size_t nt = 1; nt <= hw.physical_cores; ++nt) {
            if (nt > 2 && nt < hw.physical_cores && (nt % 2 != 0)) continue;
            drex::HardwareProfile trial = hw;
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
        drex::HardwareProfile trial = hw;
        trial.prefetch_distance_bytes = pf;
        double bw = detail::bench_gemv_cfg(trial, pool, n_gemv, K, A1, W_big, C1, 3);
        if (bw > best_bw) {
            best_bw = bw;
            hw.prefetch_distance_bytes = pf;
        }
    }

    emit(84, "Evaluating Pack-B & VNNI-4 Q8 microkernels...");
    {
        std::vector<drex::aligned_vector<std::uint8_t>> arena;
        drex::QuantLinearWeight w_unpacked(drex::mdspan2d<const drex::bf16>(W_big.data(), n_gemv, K));
        drex::QuantLinearWeight w_packed = drex::convert_and_pack_weight(
            w_unpacked, drex::WeightFormat::BF16, true, arena, &pool, hw.gemv_nr);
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
        drex::aligned_vector<drex::bf16> VA(VM * VK, drex::bf16::from_float(0.01f));
        drex::aligned_vector<drex::bf16> VW(VN * VK, drex::bf16::from_float(0.02f));
        drex::aligned_vector<drex::bf16> VC(VM * VN);
        std::vector<drex::aligned_vector<std::uint8_t>> arena;
        drex::QuantLinearWeight w_raw(drex::mdspan2d<const drex::bf16>(VW.data(), VN, VK));
        drex::QuantLinearWeight w_vnni2 = drex::convert_and_pack_weight(w_raw, drex::WeightFormat::BF16_VNNI2, true, arena, &pool);
        drex::QuantLinearWeight w_q8    = drex::convert_and_pack_weight(w_raw, drex::WeightFormat::GGUF_Q8_0, false, arena, &pool);
        drex::QuantLinearWeight w_vnni4 = drex::convert_and_pack_weight(w_q8,  drex::WeightFormat::Q8_VNNI4, true, arena, &pool);

        gf_bf16 = detail::bench_quant_gemm_cfg(hw, pool, VM, VN, VK, VA, w_raw, VC, 2);
        gf_v2   = detail::bench_quant_gemm_cfg(hw, pool, VM, VN, VK, VA, w_vnni2, VC, 2);
        gf_q8rm = detail::bench_quant_gemm_cfg(hw, pool, VM, VN, VK, VA, w_q8, VC, 2);
        gf_v4   = detail::bench_quant_gemm_cfg(hw, pool, VM, VN, VK, VA, w_vnni4, VC, 2);
        hw.pack_vnni = (gf_v2 > gf_bf16 * 1.02) || (gf_v4 > gf_q8rm * 1.02);
    }

    hw.peak_gflops = std::max({best_gflops, gf_bf16, gf_v2});
    hw.vnni_peak_gflops = std::max({hw.peak_gflops, gf_q8rm, gf_v4});
    hw.compute_roofline_metrics();

    // 7. DREX v4.0 Heterogeneous Accelerator Discovery, Autotuning & Contention Matrix
    // Benchmarks ALL available GPU backends (OpenCL + Vulkan) & NPU, and selects the FASTEST one!
    emit(88, "Probing GPU (OpenCL + Vulkan) & NPU (Hexagon HTP)...");
    hw.accelerators.clear();
    hw.contention_matrix.clear();
    auto& reg = drex::hal::BackendRegistry::instance();
    reg.discover_all();

    drex::hal::IComputeBackend* fastest_gpu = nullptr;
    double best_gpu_score = -1.0;

    for (auto* b : reg.available_backends()) {
        auto prof_res = b->profile_device();
        if (prof_res) {
            if (b->device_class() == drex::hal::DeviceClass::GPU) {
                double score = prof_res->peak_fp16_gflops + prof_res->mem_bw_gbps * 10.0;
                if (score > best_gpu_score) {
                    best_gpu_score = score;
                    fastest_gpu    = b;
                }
            }
            hw.accelerators.push_back(std::move(*prof_res));
        }
    }
    if (fastest_gpu) {
        reg.set_preferred_backend(drex::hal::DeviceClass::GPU, fastest_gpu->kind());
    }
    // Also record detected-but-inactive accelerators (e.g., Hexagon NPU awaiting QNN SDK libs)
    for (const auto& c : reg.all_caps()) {
        if (c.available) continue;
        if (c.name.find("not detected") != std::string::npos) continue;
        drex::hal::AcceleratorProfile info;
        info.caps = c;
        hw.accelerators.push_back(std::move(info));
    }

    // Measure concurrent CPU + Fastest-GPU contention on compute & cold-DRAM bandwidth (critical on UMA!)
    if (fastest_gpu && fastest_gpu->is_available()) {
        emit(92, "Measuring CPU + GPU concurrent contention & UMA bandwidth...");
        drex::hal::ContentionEntry ce;
        ce.subset_mask = drex::hal::kMaskCPU | drex::hal::kMaskGPU;

        auto fut_gpu_gf = std::async(std::launch::async, [&]() {
            auto r = fastest_gpu->bench_compute_gflops(64, 896, 896, 3);
            return r ? *r : 0.0;
        });
        double cpu_gf = detail::bench_gemm_cfg(hw, pool, M, N, K, A, W, C, 3);
        double gpu_gf = fut_gpu_gf.get();
        ce.cpu_eff_gflops   = cpu_gf;
        ce.gpu_eff_gflops   = gpu_gf;
        ce.aggregate_gflops = cpu_gf + gpu_gf;

        auto fut_gpu_bw = std::async(std::launch::async, [&]() {
            auto r = fastest_gpu->bench_bandwidth_gbps(4096, 2048, 3);
            return r ? *r : 0.0;
        });
        double cpu_bw = detail::bench_gemv_cfg(hw, pool, n_gemv, K, A1, W_big, C1, 3);
        double gpu_bw = fut_gpu_bw.get();
        ce.cpu_eff_bw_gbps   = cpu_bw;
        ce.gpu_eff_bw_gbps   = gpu_bw;
        ce.aggregate_bw_gbps = cpu_bw + gpu_bw;

        hw.contention_matrix.push_back(ce);
    }

    emit(95, "Saving tuned v4 heterogeneous hardware profile...");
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
