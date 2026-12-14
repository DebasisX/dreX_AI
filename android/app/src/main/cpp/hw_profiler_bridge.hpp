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
    // Benchmarks ALL available GPU backends (OpenCL + Vulkan) & NPU (Hexagon HTP), selects the FASTEST one!
    emit(86, "Probing GPU (OpenCL + Vulkan) & NPU (Hexagon HTP)...");
    hw.accelerators.clear();
    hw.contention_matrix.clear();
    hw.dtype_rooflines.clear();
    hw.subset_rooflines.clear();
    auto& reg = drex::hal::BackendRegistry::instance();
    reg.discover_all();

    auto bench_accel_quant_gops = [](drex::hal::IComputeBackend* b, drex::WeightFormat fmt,
                                     std::size_t QM, std::size_t QN, std::size_t QK, int reps) -> double {
        std::size_t blk_e = 32, blk_b = 34;
        if (fmt == drex::WeightFormat::GGUF_Q4_0)      { blk_e = 32;  blk_b = 18; }
        else if (fmt == drex::WeightFormat::GGUF_Q5_0) { blk_e = 32;  blk_b = 22; }
        else if (fmt == drex::WeightFormat::GGUF_Q4_K) { blk_e = 256; blk_b = 144; }
        else if (fmt == drex::WeightFormat::GGUF_Q6_K) { blk_e = 256; blk_b = 210; }
        const std::size_t nb = QK / blk_e;
        drex::aligned_vector<std::uint8_t> raw(QN * nb * blk_b, 0);
        for (std::size_t r = 0; r < QN; ++r) {
            for (std::size_t bi = 0; bi < nb; ++bi) {
                std::uint8_t* blk = raw.data() + (r * nb + bi) * blk_b;
                if (fmt == drex::WeightFormat::GGUF_Q6_K) {
                    blk[208] = 0x66u; blk[209] = 0x2Eu;
                } else {
                    blk[0] = 0x66u; blk[1] = 0x2Eu;
                    if (fmt == drex::WeightFormat::GGUF_Q4_K) blk[4] = 0x11u;
                }
            }
        }
        drex::aligned_vector<drex::bf16> qX(QM * QK, drex::bf16::from_float(0.01f));
        drex::aligned_vector<drex::bf16> qY(QM * QN);
        drex::QuantLinearWeight qW(fmt, raw.data(), QN, QK);
        auto shard = b->upload_weight_shard(qW, 0, QN);
        if (!shard) return 0.0;

        drex::hal::LinearOpDesc d;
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
    };

    drex::hal::IComputeBackend* fastest_gpu = nullptr;
    drex::hal::AcceleratorProfile best_gpu_prof{};
    double best_gpu_score = -1.0;

    drex::hal::IComputeBackend* best_npu = nullptr;
    drex::hal::AcceleratorProfile best_npu_prof{};

    for (auto* b : reg.available_backends()) {
        auto prof_res = b->profile_device();
        if (prof_res) {
            if (b->device_class() == drex::hal::DeviceClass::GPU) {
                double q8_gops = bench_accel_quant_gops(b, drex::WeightFormat::GGUF_Q8_0, 64, 1024, 1024, 2);
                double q4_gops = bench_accel_quant_gops(b, drex::WeightFormat::GGUF_Q4_0, 64, 1024, 1024, 2);
                if (q8_gops > 0.0) prof_res->peak_int8_gops = q8_gops;
                if (q4_gops > 0.0) prof_res->peak_int4_gops = q4_gops;
                const double bws = std::max(1.0, prof_res->mem_bw_gbps);
                prof_res->ridge_ai_q8 = prof_res->peak_int8_gops / bws;
                prof_res->ridge_ai_q4 = prof_res->peak_int4_gops / bws;

                double score = std::max(prof_res->peak_fp16_gflops, prof_res->peak_fp32_gflops) + prof_res->mem_bw_gbps * 5.0;
                if (score > best_gpu_score) {
                    best_gpu_score = score;
                    fastest_gpu    = b;
                    best_gpu_prof  = *prof_res;
                }
            } else if (b->device_class() == drex::hal::DeviceClass::NPU) {
                if (!best_npu || prof_res->peak_int8_gops > best_npu_prof.peak_int8_gops) {
                    best_npu      = b;
                    best_npu_prof = *prof_res;
                }
            }
            hw.accelerators.push_back(std::move(*prof_res));
        }
    }
    if (fastest_gpu) {
        reg.set_preferred_backend(drex::hal::DeviceClass::GPU, fastest_gpu->kind());
    }
    if (best_npu) {
        reg.set_preferred_backend(drex::hal::DeviceClass::NPU, best_npu->kind());
    }
    // Also record detected-but-inactive accelerators
    for (const auto& c : reg.all_caps()) {
        if (c.available) continue;
        if (c.name.find("not detected") != std::string::npos) continue;
        drex::hal::AcceleratorProfile info;
        info.caps = c;
        hw.accelerators.push_back(std::move(info));
    }

    // Measure concurrent multi-device contention on compute & cold-DRAM bandwidth (critical on UMA!)
    if (fastest_gpu && fastest_gpu->is_available()) {
        emit(90, "Measuring CPU + GPU (+ NPU) concurrent UMA contention...");
        {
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
                auto r = fastest_gpu->bench_bandwidth_gbps(4096, 1536, 2);
                return r ? *r : 0.0;
            });
            double cpu_bw = detail::bench_gemv_cfg(hw, pool, n_gemv, K, A1, W_big, C1, 2);
            double gpu_bw = fut_gpu_bw.get();
            ce.cpu_eff_bw_gbps   = cpu_bw;
            ce.gpu_eff_bw_gbps   = gpu_bw;
            ce.aggregate_bw_gbps = cpu_bw + gpu_bw;

            hw.contention_matrix.push_back(ce);
        }
    }

    if (best_npu && best_npu->is_available()) {
        {
            drex::hal::ContentionEntry ce;
            ce.subset_mask = drex::hal::kMaskCPU | drex::hal::kMaskNPU;

            auto fut_npu_gf = std::async(std::launch::async, [&]() {
                auto r = best_npu->bench_compute_gflops(64, 512, 512, 2);
                return r ? *r : 0.0;
            });
            double cpu_gf = detail::bench_gemm_cfg(hw, pool, M, N, K, A, W, C, 2);
            double npu_gf = fut_npu_gf.get();
            ce.cpu_eff_gflops   = cpu_gf;
            ce.npu_eff_gflops   = npu_gf;
            ce.aggregate_gflops = cpu_gf + npu_gf;

            auto fut_npu_bw = std::async(std::launch::async, [&]() {
                auto r = best_npu->bench_bandwidth_gbps(2048, 1024, 2);
                return r ? *r : 0.0;
            });
            double cpu_bw = detail::bench_gemv_cfg(hw, pool, n_gemv, K, A1, W_big, C1, 2);
            double npu_bw = fut_npu_bw.get();
            ce.cpu_eff_bw_gbps   = cpu_bw;
            ce.npu_eff_bw_gbps   = npu_bw;
            ce.aggregate_bw_gbps = cpu_bw + npu_bw;

            hw.contention_matrix.push_back(ce);
        }

        if (fastest_gpu && fastest_gpu->is_available()) {
            drex::hal::ContentionEntry ce_gpu_npu;
            ce_gpu_npu.subset_mask = drex::hal::kMaskGPU | drex::hal::kMaskNPU;
            auto fg1 = std::async(std::launch::async, [&]() { auto r = fastest_gpu->bench_compute_gflops(64, 896, 896, 2); return r ? *r : 0.0; });
            auto fn1 = std::async(std::launch::async, [&]() { auto r = best_npu->bench_compute_gflops(64, 512, 512, 2); return r ? *r : 0.0; });
            ce_gpu_npu.gpu_eff_gflops   = fg1.get();
            ce_gpu_npu.npu_eff_gflops   = fn1.get();
            ce_gpu_npu.aggregate_gflops = ce_gpu_npu.gpu_eff_gflops + ce_gpu_npu.npu_eff_gflops;

            auto fgb1 = std::async(std::launch::async, [&]() { auto r = fastest_gpu->bench_bandwidth_gbps(4096, 1536, 2); return r ? *r : 0.0; });
            auto fnb1 = std::async(std::launch::async, [&]() { auto r = best_npu->bench_bandwidth_gbps(2048, 1024, 2); return r ? *r : 0.0; });
            ce_gpu_npu.gpu_eff_bw_gbps   = fgb1.get();
            ce_gpu_npu.npu_eff_bw_gbps   = fnb1.get();
            ce_gpu_npu.aggregate_bw_gbps = ce_gpu_npu.gpu_eff_bw_gbps + ce_gpu_npu.npu_eff_bw_gbps;
            hw.contention_matrix.push_back(ce_gpu_npu);

            drex::hal::ContentionEntry ce_all;
            ce_all.subset_mask = drex::hal::kMaskAll;
            auto fg2 = std::async(std::launch::async, [&]() { auto r = fastest_gpu->bench_compute_gflops(64, 896, 896, 2); return r ? *r : 0.0; });
            auto fn2 = std::async(std::launch::async, [&]() { auto r = best_npu->bench_compute_gflops(64, 512, 512, 2); return r ? *r : 0.0; });
            ce_all.cpu_eff_gflops   = detail::bench_gemm_cfg(hw, pool, M, N, K, A, W, C, 2);
            ce_all.gpu_eff_gflops   = fg2.get();
            ce_all.npu_eff_gflops   = fn2.get();
            ce_all.aggregate_gflops = ce_all.cpu_eff_gflops + ce_all.gpu_eff_gflops + ce_all.npu_eff_gflops;

            auto fgb2 = std::async(std::launch::async, [&]() { auto r = fastest_gpu->bench_bandwidth_gbps(4096, 1536, 2); return r ? *r : 0.0; });
            auto fnb2 = std::async(std::launch::async, [&]() { auto r = best_npu->bench_bandwidth_gbps(2048, 1024, 2); return r ? *r : 0.0; });
            ce_all.cpu_eff_bw_gbps   = detail::bench_gemv_cfg(hw, pool, n_gemv, K, A1, W_big, C1, 2);
            ce_all.gpu_eff_bw_gbps   = fgb2.get();
            ce_all.npu_eff_bw_gbps   = fnb2.get();
            ce_all.aggregate_bw_gbps = ce_all.cpu_eff_bw_gbps + ce_all.gpu_eff_bw_gbps + ce_all.npu_eff_bw_gbps;
            hw.contention_matrix.push_back(ce_all);
        }
    }

    // 8. Per-Dtype Roofline & Efficiency Sweep + Hardware Subset Selection Guide
    emit(93, "Sweeping per-dtype rooflines & optimal execution subsets...");
    {
        struct DtypeProbeSpec {
            const char* name;
            drex::WeightFormat fmt;
            double bpe;
            bool is_int;
            bool is_q4;
        };
        const DtypeProbeSpec specs[] = {
            {"f32",        drex::WeightFormat::F32,        4.0000, false, false},
            {"bf16",       drex::WeightFormat::BF16,       2.0000, false, false},
            {"bf16_vnni2", drex::WeightFormat::BF16_VNNI2, 2.0000, false, false},
            {"q8_0",       drex::WeightFormat::GGUF_Q8_0,  1.0625, true,  false},
            {"q8_vnni4",   drex::WeightFormat::Q8_VNNI4,   1.1250, true,  false},
            {"q5_0",       drex::WeightFormat::GGUF_Q5_0,  0.6875, true,  false},
            {"q4_0",       drex::WeightFormat::GGUF_Q4_0,  0.5625, true,  true},
            {"q4_k",       drex::WeightFormat::GGUF_Q4_K,  0.5625, true,  true},
            {"q5_k",       drex::WeightFormat::GGUF_Q5_K,  0.6875, true,  false},
            {"q6_k",       drex::WeightFormat::GGUF_Q6_K,  0.8203, true,  false},
        };

        constexpr std::size_t DM = 48, DN = 1024, DK = 1024;
        const std::size_t target_cold_bytes = std::max<std::size_t>(
            16ull * 1024 * 1024,
            std::min<std::size_t>(32ull * 1024 * 1024, 2 * std::max<std::size_t>(4ull * 1024 * 1024, hw.l3_bytes)));

        drex::aligned_vector<drex::bf16> dA_pre(DM * DK, drex::bf16::from_float(0.01f));
        drex::aligned_vector<drex::bf16> dA_dec(DK, drex::bf16::from_float(0.01f));
        drex::aligned_vector<drex::bf16> dC_pre(DM * DN);

        std::vector<drex::aligned_vector<std::uint8_t>> d_arena;
        auto make_bench_weight = [&](const DtypeProbeSpec& sp, std::size_t rows, std::size_t cols, drex::ThreadPool* tp) -> drex::QuantLinearWeight {
            if (sp.fmt == drex::WeightFormat::F32) {
                drex::aligned_vector<std::uint8_t> raw(rows * cols * sizeof(float));
                float* fp = reinterpret_cast<float*>(raw.data());
                std::fill(fp, fp + rows * cols, 0.02f);
                const std::uint8_t* ptr = raw.data();
                d_arena.push_back(std::move(raw));
                return drex::QuantLinearWeight(drex::WeightFormat::F32, ptr, rows, cols);
            }
            if (sp.fmt == drex::WeightFormat::BF16 || sp.fmt == drex::WeightFormat::BF16_VNNI2) {
                drex::aligned_vector<std::uint8_t> raw(rows * cols * sizeof(drex::bf16));
                drex::bf16* bp = reinterpret_cast<drex::bf16*>(raw.data());
                std::fill(bp, bp + rows * cols, drex::bf16::from_float(0.02f));
                const std::uint8_t* ptr = raw.data();
                d_arena.push_back(std::move(raw));
                drex::QuantLinearWeight base(drex::WeightFormat::BF16, ptr, rows, cols);
                if (sp.fmt == drex::WeightFormat::BF16) return base;
                return drex::convert_and_pack_weight(base, drex::WeightFormat::BF16_VNNI2, true, d_arena, tp);
            }
            if (sp.fmt == drex::WeightFormat::GGUF_Q8_0 || sp.fmt == drex::WeightFormat::Q8_VNNI4) {
                const std::size_t nb = cols / 32;
                drex::aligned_vector<std::uint8_t> raw(rows * nb * 34, 0);
                for (std::size_t r = 0; r < rows; ++r) {
                    for (std::size_t bi = 0; bi < nb; ++bi) {
                        std::uint8_t* bp = raw.data() + (r * nb + bi) * 34;
                        bp[0] = 0x66u; bp[1] = 0x2Eu;
                    }
                }
                const std::uint8_t* ptr = raw.data();
                d_arena.push_back(std::move(raw));
                drex::QuantLinearWeight base(drex::WeightFormat::GGUF_Q8_0, ptr, rows, cols);
                if (sp.fmt == drex::WeightFormat::GGUF_Q8_0) return base;
                return drex::convert_and_pack_weight(base, drex::WeightFormat::Q8_VNNI4, true, d_arena, tp);
            }
            std::size_t blk_elems = 32, blk_bytes = 18;
            if (sp.fmt == drex::WeightFormat::GGUF_Q5_0)      { blk_elems = 32;  blk_bytes = 22; }
            else if (sp.fmt == drex::WeightFormat::GGUF_Q4_K) { blk_elems = 256; blk_bytes = 144; }
            else if (sp.fmt == drex::WeightFormat::GGUF_Q5_K) { blk_elems = 256; blk_bytes = 176; }
            else if (sp.fmt == drex::WeightFormat::GGUF_Q6_K) { blk_elems = 256; blk_bytes = 210; }
            const std::size_t nb = cols / blk_elems;
            drex::aligned_vector<std::uint8_t> raw(rows * nb * blk_bytes, 0);
            for (std::size_t r = 0; r < rows; ++r) {
                for (std::size_t bi = 0; bi < nb; ++bi) {
                    std::uint8_t* bp = raw.data() + (r * nb + bi) * blk_bytes;
                    if (sp.fmt == drex::WeightFormat::GGUF_Q6_K) {
                        bp[208] = 0x66u; bp[209] = 0x2Eu;
                    } else {
                        bp[0] = 0x66u; bp[1] = 0x2Eu;
                        if (sp.fmt == drex::WeightFormat::GGUF_Q4_K || sp.fmt == drex::WeightFormat::GGUF_Q5_K) {
                            bp[4] = 0x11u;
                        }
                    }
                }
            }
            const std::uint8_t* ptr = raw.data();
            d_arena.push_back(std::move(raw));
            return drex::QuantLinearWeight(sp.fmt, ptr, rows, cols);
        };

        drex::RuntimePlanner cpu_planner(hw);
        constexpr int d_reps = 2;

        for (const auto& sp : specs) {
            d_arena.clear();
            drex::HardwareProfile::DtypeRooflineEntry entry;
            entry.dtype          = sp.name;
            entry.bytes_per_elem = sp.bpe;

            drex::QuantLinearWeight w_pre = make_bench_weight(sp, DN, DK, &pool);
            {
                drex::mdspan2d<const drex::bf16> a_v(dA_pre.data(), DM, DK);
                drex::mdspan2d<drex::bf16>       c_v(dC_pre.data(), DM, DN);
                drex::ops::linear_quant_bf16_out(c_v, a_v, w_pre, nullptr, cpu_planner, pool);
                auto t0 = std::chrono::steady_clock::now();
                for (int r = 0; r < d_reps; ++r) {
                    drex::ops::linear_quant_bf16_out(c_v, a_v, w_pre, nullptr, cpu_planner, pool);
                }
                auto t1 = std::chrono::steady_clock::now();
                double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(d_reps);
                entry.cpu_prefill_gflops = sec > 0.0 ? (2.0 * DM * DN * DK / sec) / 1e9 : 0.0;
            }

            std::size_t n_dec_rows = static_cast<std::size_t>(
                static_cast<double>(target_cold_bytes) / (static_cast<double>(DK) * sp.bpe));
            n_dec_rows = std::clamp<std::size_t>(((n_dec_rows + 255) / 256) * 256, 4096, 65536);
            drex::aligned_vector<drex::bf16> dC_dec(n_dec_rows);
            drex::QuantLinearWeight w_dec = make_bench_weight(sp, n_dec_rows, DK, &pool);
            {
                drex::mdspan2d<const drex::bf16> a_v(dA_dec.data(), 1, DK);
                drex::mdspan2d<drex::bf16>       c_v(dC_dec.data(), 1, n_dec_rows);
                drex::ops::linear_quant_bf16_out(c_v, a_v, w_dec, nullptr, cpu_planner, pool);
                auto t0 = std::chrono::steady_clock::now();
                for (int r = 0; r < d_reps; ++r) {
                    drex::ops::linear_quant_bf16_out(c_v, a_v, w_dec, nullptr, cpu_planner, pool);
                }
                auto t1 = std::chrono::steady_clock::now();
                double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(d_reps);
                double bytes = static_cast<double>(n_dec_rows) * static_cast<double>(DK) * sp.bpe;
                entry.cpu_decode_gbps = sec > 0.0 ? (bytes / sec) / 1e9 : 0.0;
            }

            const double ai_cpu = (2.0 * DM * DN * DK) /
                (static_cast<double>(DM * DK * 2) + static_cast<double>(DN * DK) * sp.bpe + static_cast<double>(DM * DN * 2));
            const double cpu_ceil = sp.is_int ? std::max(hw.peak_gflops, hw.vnni_peak_gflops) : hw.peak_gflops;
            entry.cpu_roofline_gflops = std::min(cpu_ceil, ai_cpu * std::max(1.0, hw.mem_bw_gbps));
            entry.cpu_prefill_eff_pct = entry.cpu_roofline_gflops > 0.0
                ? std::min(125.0, 100.0 * entry.cpu_prefill_gflops / entry.cpu_roofline_gflops) : 0.0;
            entry.cpu_decode_eff_pct = hw.mem_bw_gbps > 0.0
                ? std::min(125.0, 100.0 * entry.cpu_decode_gbps / hw.mem_bw_gbps) : 0.0;

            hw.dtype_rooflines.push_back(entry);
        }

        if (fastest_gpu && fastest_gpu->is_available()) {
            constexpr std::size_t GM_PRE = 128, GN_PRE = 1024, GK_PRE = 1024;
            constexpr std::size_t GN_DEC = 4096;
            drex::aligned_vector<drex::bf16> gA_pre(GM_PRE * GK_PRE, drex::bf16::from_float(0.01f));
            drex::aligned_vector<drex::bf16> gC_pre(GM_PRE * GN_PRE);
            drex::aligned_vector<drex::bf16> gA_dec(DK, drex::bf16::from_float(0.01f));
            drex::aligned_vector<drex::bf16> gC_dec(GN_DEC);

            for (std::size_t idx = 0; idx < sizeof(specs) / sizeof(specs[0]); ++idx) {
                const auto& sp = specs[idx];
                auto& entry = hw.dtype_rooflines[idx];
                if (sp.fmt == drex::WeightFormat::F32 || sp.fmt == drex::WeightFormat::BF16_VNNI2 ||
                    sp.fmt == drex::WeightFormat::Q8_VNNI4) {
                    continue;
                }
                if (sp.fmt == drex::WeightFormat::BF16) {
                    if (auto r = fastest_gpu->bench_compute_gflops(GM_PRE, GN_PRE, GK_PRE, d_reps)) {
                        entry.gpu_prefill_gflops = *r;
                    }
                    if (auto r = fastest_gpu->bench_bandwidth_gbps(GN_DEC, DK, d_reps)) {
                        entry.gpu_decode_gbps = *r;
                    }
                } else {
                    d_arena.clear();
                    drex::QuantLinearWeight w_pre = make_bench_weight(sp, GN_PRE, GK_PRE, nullptr);
                    if (auto shard = fastest_gpu->upload_weight_shard(w_pre, 0, GN_PRE)) {
                        drex::hal::LinearOpDesc gd;
                        gd.input_x = gA_pre.data(); gd.output_y = gC_pre.data(); gd.weight = &w_pre;
                        gd.M = GM_PRE; gd.N_total = GN_PRE; gd.K = GK_PRE; gd.row_begin = 0; gd.row_count = GN_PRE;
                        if (auto wt = fastest_gpu->launch_linear_async(gd, &(*shard)); wt && fastest_gpu->wait(*wt)) {
                            auto t0 = std::chrono::steady_clock::now();
                            bool ok = true;
                            for (int r = 0; r < d_reps; ++r) {
                                auto tk = fastest_gpu->launch_linear_async(gd, &(*shard));
                                if (!tk || !fastest_gpu->wait(*tk)) { ok = false; break; }
                            }
                            auto t1 = std::chrono::steady_clock::now();
                            double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(d_reps);
                            if (ok && sec > 0.0) {
                                entry.gpu_prefill_gflops = (2.0 * GM_PRE * GN_PRE * GK_PRE / sec) / 1e9;
                            }
                        }
                        fastest_gpu->free_buffer(*shard);
                    }

                    d_arena.clear();
                    drex::QuantLinearWeight w_dec = make_bench_weight(sp, GN_DEC, DK, nullptr);
                    if (auto shard = fastest_gpu->upload_weight_shard(w_dec, 0, GN_DEC)) {
                        drex::hal::LinearOpDesc gd;
                        gd.input_x = gA_dec.data(); gd.output_y = gC_dec.data(); gd.weight = &w_dec;
                        gd.M = 1; gd.N_total = GN_DEC; gd.K = DK; gd.row_begin = 0; gd.row_count = GN_DEC;
                        if (auto wt = fastest_gpu->launch_linear_async(gd, &(*shard)); wt && fastest_gpu->wait(*wt)) {
                            auto t0 = std::chrono::steady_clock::now();
                            bool ok = true;
                            for (int r = 0; r < d_reps; ++r) {
                                auto tk = fastest_gpu->launch_linear_async(gd, &(*shard));
                                if (!tk || !fastest_gpu->wait(*tk)) { ok = false; break; }
                            }
                            auto t1 = std::chrono::steady_clock::now();
                            double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(d_reps);
                            if (ok && sec > 0.0) {
                                double bytes = static_cast<double>(GN_DEC) * static_cast<double>(DK) * sp.bpe;
                                entry.gpu_decode_gbps = (bytes / sec) / 1e9;
                            }
                        }
                        fastest_gpu->free_buffer(*shard);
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

        if (best_npu && best_npu->is_available()) {
            const double npu_gf = std::max(best_npu_prof.peak_int8_gops, best_npu_prof.peak_fp16_gflops);
            for (auto& entry : hw.dtype_rooflines) {
                if (entry.dtype == "bf16" || entry.dtype == "q8_0" || entry.dtype == "q4_0" ||
                    entry.dtype == "q4_k" || entry.dtype == "q5_0" || entry.dtype == "q6_k") {
                    entry.npu_prefill_gflops = npu_gf;
                }
            }
        }

        const double cpu_gf = std::max(hw.peak_gflops, hw.vnni_peak_gflops);
        const double cpu_bw = hw.mem_bw_gbps;
        const double gpu_gf = fastest_gpu ? std::max({best_gpu_prof.peak_fp32_gflops, best_gpu_prof.peak_fp16_gflops, best_gpu_prof.peak_bf16_gflops}) : 0.0;
        const double gpu_bw = fastest_gpu ? best_gpu_prof.mem_bw_gbps : 0.0;
        const double npu_gf = best_npu ? std::max(best_npu_prof.peak_int8_gops, best_npu_prof.peak_fp16_gflops) : 0.0;
        const double npu_bw = best_npu ? best_npu_prof.mem_bw_gbps : 0.0;

        for (std::uint8_t m = 1; m <= 7; ++m) {
            if ((m & drex::hal::kMaskGPU) && !fastest_gpu) continue;
            if ((m & drex::hal::kMaskNPU) && !best_npu) continue;
            drex::HardwareProfile::SubsetRooflineEntry se;
            se.subset_mask = m;
            se.label = drex::hal::hw_mask_name(m);
            const drex::hal::ContentionEntry* ce = nullptr;
            for (const auto& c : hw.contention_matrix) {
                if (c.subset_mask == m) { ce = &c; break; }
            }
            if (ce && ce->aggregate_gflops > 0.0) {
                se.peak_gflops = ce->aggregate_gflops;
                se.mem_bw_gbps = ce->aggregate_bw_gbps;
            } else {
                if (m & drex::hal::kMaskCPU) { se.peak_gflops += cpu_gf; se.mem_bw_gbps += cpu_bw; }
                if (m & drex::hal::kMaskGPU) { se.peak_gflops += gpu_gf; se.mem_bw_gbps += gpu_bw; }
                if (m & drex::hal::kMaskNPU) { se.peak_gflops += npu_gf; se.mem_bw_gbps += npu_bw; }
            }
            if (m == drex::hal::kMaskCPU) {
                se.recommended_mode = "CPU Peak (" + std::string(drex::isa_name(hw.best_isa)) + ")";
            } else if (m == drex::hal::kMaskGPU) {
                se.recommended_mode = "Full GPU Offload (GPU-Resident if fits)";
            } else if (m == drex::hal::kMaskNPU) {
                se.recommended_mode = "Full NPU Offload (Hexagon HTP)";
            } else if (m == drex::hal::kMaskAll) {
                se.recommended_mode = "Tiered GPU -> NPU -> CPU Auto";
            } else if ((m & drex::hal::kMaskGPU) && (m & drex::hal::kMaskCPU)) {
                se.recommended_mode = "GPU-Resident / CPU+GPU Spill";
            } else {
                se.recommended_mode = "Tiered Multi-Device Auto";
            }
            hw.subset_rooflines.push_back(std::move(se));
        }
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
