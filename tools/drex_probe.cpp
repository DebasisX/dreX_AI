#include "drex/core/amx_kernels.hpp"
#include "drex/core/gemm.hpp"
#include "drex/core/hw_profile.hpp"
#include "drex/core/microkernels.hpp"
#include "drex/core/pack_b.hpp"
#include "drex/core/parallel.hpp"
#include "drex/core/planner.hpp"
#include "drex/core/quant_weights.hpp"
#include "drex/core/types.hpp"
#include "drex/hal/backend.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace drex;

namespace {

double bench_gemm_config(const HardwareProfile& hw, ThreadPool& pool,
                         std::size_t M, std::size_t N, std::size_t K,
                         const aligned_vector<bf16>& A,
                         const aligned_vector<bf16>& W,
                         aligned_vector<bf16>& C,
                         int iters = 4) {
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
    double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(iters);
    double flops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
    return (flops / sec) / 1e9;
}

double bench_gemv_config(const HardwareProfile& hw, ThreadPool& pool,
                         std::size_t N, std::size_t K,
                         const aligned_vector<bf16>& A,
                         const aligned_vector<bf16>& W,
                         aligned_vector<bf16>& C,
                         int iters = 4) {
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
    double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(iters);
    double bytes = static_cast<double>(N * K * sizeof(bf16));
    return (bytes / sec) / 1e9;
}

double bench_packed_gemv(const HardwareProfile& hw, ThreadPool& pool,
                         std::size_t N, std::size_t K,
                         const aligned_vector<bf16>& A,
                         const QuantLinearWeight& W_packed,
                         aligned_vector<bf16>& C,
                         int iters = 4) {
    RuntimePlanner planner(hw);
    mdspan2d<const bf16> a_v(A.data(), 1, K);
    mdspan2d<bf16>       c_v(C.data(), 1, N);

    ops::linear_quant_bf16_out(c_v, a_v, W_packed, nullptr, planner, pool);

    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        ops::linear_quant_bf16_out(c_v, a_v, W_packed, nullptr, planner, pool);
    }
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(iters);
    double bytes = static_cast<double>(N * K * sizeof(bf16));
    return (bytes / sec) / 1e9;
}

template <std::size_t UNROLL>
double bench_gemm_unroll(std::size_t M, std::size_t N, std::size_t K,
                         const aligned_vector<float>& A_f32,
                         const aligned_vector<bf16>& W,
                         aligned_vector<float>& C_f32,
                         std::size_t pf_elems,
                         int iters = 6) {
    // Benchmark raw 4x4 microkernel over [M=16, N=64, K=1536] for crisp unroll comparison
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
    double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(iters);
    double flops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
    return (flops / sec) / 1e9;
}

double bench_quant_gemm(const HardwareProfile& hw, ThreadPool& pool,
                        std::size_t M, std::size_t N, std::size_t K,
                        const aligned_vector<bf16>& A,
                        const QuantLinearWeight& W,
                        aligned_vector<bf16>& C,
                        int iters = 3) {
    RuntimePlanner planner(hw);
    mdspan2d<const bf16> a_v(A.data(), M, K);
    mdspan2d<bf16>       c_v(C.data(), M, N);
    ops::linear_quant_bf16_out(c_v, a_v, W, nullptr, planner, pool);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        ops::linear_quant_bf16_out(c_v, a_v, W, nullptr, planner, pool);
    }
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(iters);
    double flops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
    return (flops / sec) / 1e9;
}

} // namespace

int main(int argc, char** argv) {
    std::string out_path    = "drex_hw_profile.json";
    std::string header_path;
    bool quick = false;
    for (int i = 1; i < argc; ++i) {
        if ((std::strcmp(argv[i], "--output") == 0 || std::strcmp(argv[i], "-o") == 0) && i + 1 < argc) {
            out_path = argv[++i];
        } else if (std::strcmp(argv[i], "--emit-header") == 0 && i + 1 < argc) {
            header_path = argv[++i];
        } else if (std::strcmp(argv[i], "--quick") == 0) {
            quick = true;
        }
    }

    HardwareProfile hw = HardwareProfile::probe_live();
    std::cout << "=== DREX v3 Hardware Probe & Compile-Time Microkernel Autotuner ===\n";
    std::cout << "CPU       : " << hw.cpu_model << " (" << hw.cpu_vendor
              << (hw.is_amd ? (std::string(", AMD Zen ") + std::to_string(hw.amd_zen_gen)) : "") << ")\n";
    std::cout << "Best ISA  : " << isa_name(hw.best_isa);
    if (hw.has_neon || hw.has_sve) {
        std::cout << " | NEON=" << hw.has_neon
                  << " DotProd=" << hw.has_neon_dotprod
                  << " I8MM=" << hw.has_neon_i8mm
                  << " BF16=" << hw.has_neon_bf16
                  << " SVE=" << hw.has_sve
                  << " SVE2=" << hw.has_sve2;
        if (hw.sve_vl_bits > 0) std::cout << " VL=" << hw.sve_vl_bits << "b";
        std::cout << "\n";
    } else {
        std::cout << " | AVX2=" << hw.has_avx2
                  << " AVX-VNNI=" << hw.has_avx_vnni
                  << " AVX512F=" << hw.has_avx512f
                  << " AVX512-VNNI=" << hw.has_avx512_vnni
                  << " AVX512-BF16=" << hw.has_avx512_bf16
                  << " AMX=" << (hw.has_amx_bf16 && amx::os_amx_available()) << "\n";
    }
    std::cout << "Cores     : " << hw.physical_cores << " physical (" << hw.p_core_count
              << "P / " << hw.e_core_count << "E), " << hw.logical_cores << " logical, "
              << hw.numa_nodes << " NUMA node(s)\n";
    std::cout << "Caches    : L1d=" << (hw.l1d_bytes / 1024) << "KB, L2="
              << (hw.l2_bytes / 1024) << "KB, L3=" << (hw.l3_bytes / 1024) << "KB\n";

    auto pool_ptr = std::make_unique<ThreadPool>(hw);

    // Representative Qwen2.5-1.5B shapes
    constexpr std::size_t M = 64, N = 1536, K = 1536;
    aligned_vector<bf16> A(M * K, bf16::from_float(0.01f));
    aligned_vector<bf16> W(N * K, bf16::from_float(0.02f));
    aligned_vector<bf16> C(M * N);

    // 1. Autotune GEMM microkernel (MR x NR)
    struct MrNr { std::size_t mr, nr; };
    std::vector<MrNr> candidates = {{4, 3}, {4, 4}, {6, 4}, {4, 6}};
    double best_gflops = 0.0;
    const int gemm_iters = quick ? 2 : 5;
    for (auto [mr, nr] : candidates) {
        HardwareProfile trial = hw;
        trial.gemm_mr = mr;
        trial.gemm_nr = nr;
        double gf = bench_gemm_config(trial, *pool_ptr, M, N, K, A, W, C, gemm_iters);
        std::cout << "  GEMM microkernel " << mr << "x" << nr << " -> " << gf << " GFLOP/s\n";
        if (gf > best_gflops) {
            best_gflops = gf;
            hw.gemm_mr = mr;
            hw.gemm_nr = nr;
        }
    }

    // 2. Autotune K-unroll factor (1, 2, 4)
    {
        constexpr std::size_t UM = 16, UN = 64, UK = 1536;
        aligned_vector<float> A_u(UM * UK, 0.01f);
        aligned_vector<bf16>  W_u(UN * UK, bf16::from_float(0.02f));
        aligned_vector<float> C_u(UM * UN);
        double gf1 = bench_gemm_unroll<1>(UM, UN, UK, A_u, W_u, C_u, hw.prefetch_distance_bytes / 2, quick ? 2 : 6);
        double gf2 = bench_gemm_unroll<2>(UM, UN, UK, A_u, W_u, C_u, hw.prefetch_distance_bytes / 2, quick ? 2 : 6);
        double gf4 = bench_gemm_unroll<4>(UM, UN, UK, A_u, W_u, C_u, hw.prefetch_distance_bytes / 2, quick ? 2 : 6);
        hw.k_unroll = 2;
        double best_u = gf2;
        if (gf1 > best_u) { best_u = gf1; hw.k_unroll = 1; }
        if (gf4 > best_u) { best_u = gf4; hw.k_unroll = 4; }
        std::cout << "  K-unroll sweep     : u1=" << gf1 << " u2=" << gf2 << " u4=" << gf4
                  << " GFLOP/s -> selected u=" << hw.k_unroll << "\n";
    }

    // 3. Autotune cache blocking (MC, KC)
    std::vector<std::size_t> kc_cands = quick ? std::vector<std::size_t>{256, 512} : std::vector<std::size_t>{128, 256, 512};
    std::vector<std::size_t> mc_cands = {32, 64};
    for (auto kc : kc_cands) {
        for (auto mc : mc_cands) {
            HardwareProfile trial = hw;
            trial.tile_kc = kc;
            trial.tile_mc = mc;
            double gf = bench_gemm_config(trial, *pool_ptr, M, N, K, A, W, C, gemm_iters);
            if (gf > best_gflops) {
                best_gflops = gf;
                hw.tile_kc = kc;
                hw.tile_mc = mc;
            }
        }
    }

    // 4. Hybrid P/E core individual throughput probing -> exact e_to_p_ratio!
    if (hw.e_core_count > 0 && !quick) {
        pool_ptr.reset(); // Stop spin-threads before isolated P/E core measurement
        auto bench_single_core = [&](const CoreInfo& ci) -> double {
            HardwareProfile sp = hw;
            sp.cores = {ci};
            sp.physical_cores = 1;
            sp.optimal_gemm_threads = 1;
            sp.no_sleep = false;
            ThreadPool single_pool(sp);
            return bench_gemm_config(sp, single_pool, 32, 512, 1024, A, W, C, 3);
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
            std::cout << "  Hybrid P/E ratio   : P=" << hw.p_core_gflops << " vs E=" << hw.e_core_gflops
                      << " GFLOP/s -> e_to_p_ratio=" << hw.e_to_p_ratio << "\n";
        }
    } else {
        hw.p_core_gflops = best_gflops / static_cast<double>(std::max<std::size_t>(1, hw.physical_cores));
    }
    if (!pool_ptr) {
        pool_ptr = std::make_unique<ThreadPool>(hw);
    }

    // 5. Cold-DRAM GEMV (decode) NR unroll, prefetch distance, Pack-B & thread count sweep
    const std::size_t min_dram_bytes = 64ull * 1024 * 1024;
    const std::size_t n_gemv = ((min_dram_bytes / (K * sizeof(bf16))) + 63) & ~std::size_t(63);
    aligned_vector<bf16> A1(K, bf16::from_float(0.01f));
    aligned_vector<bf16> W_big(n_gemv * K, bf16::from_float(0.02f));
    aligned_vector<bf16> C1(n_gemv);

    double best_bw = 0.0;
    const int gemv_iters = 2;
    const std::size_t min_nt = std::min(
        hw.physical_cores,
        std::max<std::size_t>(4, hw.p_core_count > 0 ? hw.p_core_count : hw.physical_cores));
    std::vector<std::size_t> nt_candidates;
    for (std::size_t nt = hw.physical_cores; nt >= min_nt; --nt) {
        if (nt == hw.physical_cores || nt == hw.p_core_count || nt == min_nt || (nt % 2 == 0)) {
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
            double bw = bench_gemv_config(trial, *pool_ptr, n_gemv, K, A1, W_big, C1, gemv_iters);
            const bool same_nr_fewer_threads = (hw.gemv_nr == nr && nt < hw.optimal_gemv_threads);
            const double threshold = same_nr_fewer_threads ? best_bw * 1.03 : best_bw;
            if (bw > threshold) {
                best_bw = bw;
                hw.gemv_nr = nr;
                hw.optimal_gemv_threads = nt;
            }
        }
    }

    // Sweep prefetch distance (0, 128, 256, 512 bytes)
    std::vector<std::size_t> pf_cands = quick
        ? std::vector<std::size_t>{128, 256}
        : std::vector<std::size_t>{0, 128, 256, 512};
    for (std::size_t pf : pf_cands) {
        HardwareProfile trial = hw;
        trial.prefetch_distance_bytes = pf;
        double bw = bench_gemv_config(trial, *pool_ptr, n_gemv, K, A1, W_big, C1, gemv_iters);
        if (bw > best_bw) {
            best_bw = bw;
            hw.prefetch_distance_bytes = pf;
        }
    }

    // Compare unpacked zero-copy vs NR-interleaved Pack-B
    {
        std::vector<aligned_vector<std::uint8_t>> arena;
        QuantLinearWeight w_unpacked(mdspan2d<const bf16>(W_big.data(), n_gemv, K));
        QuantLinearWeight w_packed = convert_and_pack_weight(w_unpacked, WeightFormat::BF16, true, arena, pool_ptr.get(), hw.gemv_nr);
        double packed_bw = bench_packed_gemv(hw, *pool_ptr, n_gemv, K, A1, w_packed, C1, gemv_iters);
        hw.pack_b = (packed_bw > best_bw * 1.03);
        std::cout << "  GEMV bandwidth     : unpacked=" << best_bw << " GB/s, pack_b=" << packed_bw
                  << " GB/s -> pack_b=" << (hw.pack_b ? "true" : "false") << "\n";
        if (packed_bw > best_bw) best_bw = packed_bw;
    }

    hw.mem_bw_gbps = best_bw;
    if (hw.numa_nodes > 1) {
        HardwareProfile local_trial = hw;
        local_trial.optimal_gemv_threads = std::max<std::size_t>(1, hw.physical_cores / hw.numa_nodes);
        hw.local_mem_bw_gbps = bench_gemv_config(local_trial, *pool_ptr, n_gemv, K, A1, W_big, C1, gemv_iters);
    } else {
        hw.local_mem_bw_gbps = best_bw;
    }
    hw.optimal_gemm_threads = hw.physical_cores;

    // 6. VNNI-2 (BF16) & VNNI-4 (Q8 broadcast-A) GEMM sweep (`M=32, N=1024, K=1024`)
    double gf_bf16 = 0.0, gf_v2 = 0.0, gf_q8rm = 0.0, gf_v4 = 0.0;
    {
        constexpr std::size_t VM = 32, VN = 1024, VK = 1024;
        aligned_vector<bf16> VA(VM * VK, bf16::from_float(0.01f));
        aligned_vector<bf16> VW(VN * VK, bf16::from_float(0.02f));
        aligned_vector<bf16> VC(VM * VN);
        std::vector<aligned_vector<std::uint8_t>> arena;
        QuantLinearWeight w_raw(mdspan2d<const bf16>(VW.data(), VN, VK));
        QuantLinearWeight w_vnni2 = convert_and_pack_weight(w_raw, WeightFormat::BF16_VNNI2, true, arena, pool_ptr.get());
        QuantLinearWeight w_q8    = convert_and_pack_weight(w_raw, WeightFormat::GGUF_Q8_0,  false, arena, pool_ptr.get());
        QuantLinearWeight w_vnni4 = convert_and_pack_weight(w_q8,  WeightFormat::Q8_VNNI4,   true, arena, pool_ptr.get());

        const int viters = quick ? 2 : 4;
        gf_bf16  = bench_quant_gemm(hw, *pool_ptr, VM, VN, VK, VA, w_raw,   VC, viters);
        gf_v2    = bench_quant_gemm(hw, *pool_ptr, VM, VN, VK, VA, w_vnni2, VC, viters);
        gf_q8rm  = bench_quant_gemm(hw, *pool_ptr, VM, VN, VK, VA, w_q8,    VC, viters);
        gf_v4    = bench_quant_gemm(hw, *pool_ptr, VM, VN, VK, VA, w_vnni4, VC, viters);
        hw.pack_vnni = (gf_v2 > gf_bf16 * 1.02) || (gf_v4 > gf_q8rm * 1.02);
        std::cout << "  VNNI-2 BF16 GEMM   : unpacked=" << gf_bf16 << " GFLOP/s, vnni2=" << gf_v2 << " GFLOP/s\n";
        std::cout << "  VNNI-4 Q8 GEMM     : row_major=" << gf_q8rm << " GFLOP/s, vnni4=" << gf_v4
                  << " GFLOP/s -> pack_vnni=" << (hw.pack_vnni ? "true" : "false") << "\n";
    }

    hw.peak_gflops = std::max({best_gflops, gf_bf16, gf_v2});
    hw.vnni_peak_gflops = std::max({hw.peak_gflops, gf_q8rm, gf_v4});
    hw.compute_roofline_metrics();

    // 7. DREX v4.0 Heterogeneous GPU & NPU Discovery + Live Q8_0/Q4_0 Profiling + Stage 4 Contention Matrix!
    pool_ptr.reset(); // Release CPU spin threads before isolated GPU probing
    {
        std::cout << "\n[7/7] Probing Heterogeneous GPU / NPU Accelerators & Contention Matrix...\n";
        auto& reg = hal::BackendRegistry::instance();
        reg.discover_all();
        auto avail = reg.available_backends();
        hw.accelerators.clear();
        hw.contention_matrix.clear();

        // Helper: measure real cached-shard GPU GOPS for a quantized format (Q8_0 or Q4_0)
        auto bench_gpu_quant_gops = [](hal::IComputeBackend* b, WeightFormat fmt,
                                       std::size_t QM, std::size_t QN, std::size_t QK, int reps) -> double {
            const std::size_t nb = (QK + 31) / 32;
            const std::size_t blk_b = (fmt == WeightFormat::GGUF_Q8_0) ? 34 : 18;
            std::vector<std::uint8_t> raw(QN * nb * blk_b, 0);
            for (std::size_t r = 0; r < QN; ++r) {
                for (std::size_t bi = 0; bi < nb; ++bi) {
                    std::uint8_t* blk = raw.data() + (r * nb + bi) * blk_b;
                    blk[0] = 0x66u; blk[1] = 0x2Eu; // fp16 scale ~= 0.1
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

            // Warmup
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

        hal::IComputeBackend* best_gpu = nullptr;
        hal::AcceleratorProfile best_gpu_prof{};
        hal::IComputeBackend* best_npu = nullptr;
        hal::AcceleratorProfile best_npu_prof{};
        int best_gpu_tier = -1;
        double best_gpu_score = 0.0;
        const int q_reps = quick ? 2 : 3;

        for (auto* b : avail) {
            std::cout << "  Probing [" << hal::device_class_name(b->device_class())
                      << " / " << hal::backend_kind_name(b->kind()) << "] "
                      << b->caps().name << "..." << std::flush;
            auto ap = b->profile_device();
            if (ap) {
                if (b->device_class() == hal::DeviceClass::GPU) {
                    // Measure true empirical Q8_0 and Q4_0 GPU throughput (no guesswork!)
                    double q8_gops = bench_gpu_quant_gops(b, WeightFormat::GGUF_Q8_0, 64, 1024, 1024, q_reps);
                    double q4_gops = bench_gpu_quant_gops(b, WeightFormat::GGUF_Q4_0, 64, 1024, 1024, q_reps);
                    if (q8_gops > 0.0) ap->peak_int8_gops = q8_gops;
                    if (q4_gops > 0.0) ap->peak_int4_gops = q4_gops;
                    const double bws = std::max(1.0, ap->mem_bw_gbps);
                    ap->ridge_ai_q8 = ap->peak_int8_gops / bws;
                    ap->ridge_ai_q4 = ap->peak_int4_gops / bws;

                    int tier = (b->kind() == hal::BackendKind::CUDA) ? 2 : (!ap->caps.is_uma ? 1 : 0);
                    double score = ap->peak_fp32_gflops + ap->mem_bw_gbps * 5.0;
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
                std::cout << " Peak=" << std::max({ap->peak_fp32_gflops, ap->peak_fp16_gflops, ap->peak_bf16_gflops}) << " GF/s"
                          << ", Q8=" << ap->peak_int8_gops << " GOPS"
                          << ", Q4=" << ap->peak_int4_gops << " GOPS"
                          << ", BW=" << ap->mem_bw_gbps << " GB/s"
                          << ", launch=" << ap->launch_latency_us << " us"
                          << (ap->use_image2d ? " [image2d]" : "") << "\n";
                hw.accelerators.push_back(std::move(*ap));
            } else {
                std::cout << " skipped (" << ap.error().message << ")\n";
            }
        }

        // Stage 4: Measure real concurrent CPU + GPU contention (shared TDP & shared DRAM bus!)
        if (best_gpu) {
            ThreadPool contention_pool(hw);
            constexpr std::size_t CM = 64, CN = 1024, CK = 1024;
            aligned_vector<bf16> cA(CM * CK, bf16::from_float(0.01f));
            aligned_vector<bf16> cW(CN * CK, bf16::from_float(0.02f));
            aligned_vector<bf16> cC(CM * CN);

            double cpu_conc_gf = 0.0, gpu_conc_gf = 0.0;
            std::atomic<int> ready_comp{0};
            std::thread gpu_comp_thr([&]() {
                ready_comp.fetch_add(1, std::memory_order_release);
                while (ready_comp.load(std::memory_order_acquire) < 2) {}
                auto r = best_gpu->bench_compute_gflops(CM, CN, CK, quick ? 3 : 6);
                if (r) gpu_conc_gf = *r;
            });
            ready_comp.fetch_add(1, std::memory_order_release);
            while (ready_comp.load(std::memory_order_acquire) < 2) {}
            cpu_conc_gf = bench_gemm_config(hw, contention_pool, CM, CN, CK, cA, cW, cC, quick ? 3 : 6);
            gpu_comp_thr.join();

            double cpu_conc_bw = 0.0, gpu_conc_bw = 0.0;
            std::atomic<int> ready_bw{0};
            std::thread gpu_bw_thr([&]() {
                ready_bw.fetch_add(1, std::memory_order_release);
                while (ready_bw.load(std::memory_order_acquire) < 2) {}
                auto r = best_gpu->bench_bandwidth_gbps(4096, 1536, quick ? 2 : 4);
                if (r) gpu_conc_bw = *r;
            });
            ready_bw.fetch_add(1, std::memory_order_release);
            while (ready_bw.load(std::memory_order_acquire) < 2) {}
            cpu_conc_bw = bench_gemv_config(hw, contention_pool, n_gemv, K, A1, W_big, C1, quick ? 2 : 4);
            gpu_bw_thr.join();

            hal::ContentionEntry ce;
            ce.subset_mask       = hal::kMaskCPU | hal::kMaskGPU;
            ce.cpu_eff_gflops    = cpu_conc_gf;
            ce.gpu_eff_gflops    = gpu_conc_gf;
            ce.aggregate_gflops  = cpu_conc_gf + gpu_conc_gf;
            ce.cpu_eff_bw_gbps   = cpu_conc_bw;
            ce.gpu_eff_bw_gbps   = gpu_conc_bw;
            ce.aggregate_bw_gbps = cpu_conc_bw + gpu_conc_bw;
            hw.contention_matrix.push_back(ce);

            std::cout << "  Stage 4 Contention [CPU+GPU]:"
                      << " CPU=" << cpu_conc_gf << " GF/s (" << cpu_conc_bw << " GB/s)"
                      << " + GPU=" << gpu_conc_gf << " GF/s (" << gpu_conc_bw << " GB/s)"
                      << " -> Agg=" << ce.aggregate_gflops << " GF/s | " << ce.aggregate_bw_gbps << " GB/s\n";
        }

        if (hw.accelerators.empty()) {
            std::cout << "  No active GPU/NPU accelerators found; using CPU Peak Mode.\n";
        }

        // 8. Exhaustive Per-Dtype Roofline & Achieved Efficiency Sweep + HW Subset Guide
        std::cout << "\n[8/8] Sweeping All Supported Dtypes vs. Hardware Roofline...\n";
        hw.dtype_rooflines.clear();
        hw.subset_rooflines.clear();

        struct DtypeProbeSpec {
            const char* name;
            WeightFormat fmt;
            double bpe;
            bool is_int;
            bool is_q4;
        };
        const DtypeProbeSpec specs[] = {
            {"f32",        WeightFormat::F32,        4.0000, false, false},
            {"bf16",       WeightFormat::BF16,       2.0000, false, false},
            {"bf16_vnni2", WeightFormat::BF16_VNNI2, 2.0000, false, false},
            {"q8_0",       WeightFormat::GGUF_Q8_0,  1.0625, true,  false},
            {"q8_vnni4",   WeightFormat::Q8_VNNI4,   1.1250, true,  false},
            {"q5_0",       WeightFormat::GGUF_Q5_0,  0.6875, true,  false},
            {"q4_0",       WeightFormat::GGUF_Q4_0,  0.5625, true,  true},
            {"q4_k",       WeightFormat::GGUF_Q4_K,  0.5625, true,  true},
            {"q5_k",       WeightFormat::GGUF_Q5_K,  0.6875, true,  false},
            {"q6_k",       WeightFormat::GGUF_Q6_K,  0.8203, true,  false},
        };

        constexpr std::size_t DM = 64, DN = 1024, DK = 1024;
        const std::size_t target_cold_bytes = std::max<std::size_t>(
            32ull * 1024 * 1024,
            std::min<std::size_t>(96ull * 1024 * 1024, 2 * std::max<std::size_t>(4ull * 1024 * 1024, hw.l3_bytes)));

        aligned_vector<bf16> dA_pre(DM * DK, bf16::from_float(0.01f));
        aligned_vector<bf16> dA_dec(DK, bf16::from_float(0.01f));
        aligned_vector<bf16> dC_pre(DM * DN);

        std::vector<aligned_vector<std::uint8_t>> d_arena;
        auto make_bench_weight = [&](const DtypeProbeSpec& sp, std::size_t rows, std::size_t cols, ThreadPool* tp) -> QuantLinearWeight {
            if (sp.fmt == WeightFormat::F32) {
                aligned_vector<std::uint8_t> raw(rows * cols * sizeof(float));
                float* fp = reinterpret_cast<float*>(raw.data());
                std::fill(fp, fp + rows * cols, 0.02f);
                const std::uint8_t* ptr = raw.data();
                d_arena.push_back(std::move(raw));
                return QuantLinearWeight(WeightFormat::F32, ptr, rows, cols);
            }
            if (sp.fmt == WeightFormat::BF16 || sp.fmt == WeightFormat::BF16_VNNI2) {
                aligned_vector<std::uint8_t> raw(rows * cols * sizeof(bf16));
                bf16* bp = reinterpret_cast<bf16*>(raw.data());
                std::fill(bp, bp + rows * cols, bf16::from_float(0.02f));
                const std::uint8_t* ptr = raw.data();
                d_arena.push_back(std::move(raw));
                QuantLinearWeight base(WeightFormat::BF16, ptr, rows, cols);
                if (sp.fmt == WeightFormat::BF16) return base;
                return convert_and_pack_weight(base, WeightFormat::BF16_VNNI2, true, d_arena, tp);
            }
            if (sp.fmt == WeightFormat::GGUF_Q8_0 || sp.fmt == WeightFormat::Q8_VNNI4) {
                const std::size_t nb = cols / 32;
                aligned_vector<std::uint8_t> raw(rows * nb * 34, 0);
                for (std::size_t r = 0; r < rows; ++r) {
                    for (std::size_t bi = 0; bi < nb; ++bi) {
                        std::uint8_t* bp = raw.data() + (r * nb + bi) * 34;
                        bp[0] = 0x66u; bp[1] = 0x2Eu;
                    }
                }
                const std::uint8_t* ptr = raw.data();
                d_arena.push_back(std::move(raw));
                QuantLinearWeight base(WeightFormat::GGUF_Q8_0, ptr, rows, cols);
                if (sp.fmt == WeightFormat::GGUF_Q8_0) return base;
                return convert_and_pack_weight(base, WeightFormat::Q8_VNNI4, true, d_arena, tp);
            }
            // Q4_0, Q5_0, Q4_K, Q5_K, Q6_K raw superblock synthesis (zero dequant/BF16 overhead)
            std::size_t blk_elems = 32, blk_bytes = 18;
            if (sp.fmt == WeightFormat::GGUF_Q5_0)      { blk_elems = 32;  blk_bytes = 22; }
            else if (sp.fmt == WeightFormat::GGUF_Q4_K) { blk_elems = 256; blk_bytes = 144; }
            else if (sp.fmt == WeightFormat::GGUF_Q5_K) { blk_elems = 256; blk_bytes = 176; }
            else if (sp.fmt == WeightFormat::GGUF_Q6_K) { blk_elems = 256; blk_bytes = 210; }
            const std::size_t nb = cols / blk_elems;
            aligned_vector<std::uint8_t> raw(rows * nb * blk_bytes, 0);
            for (std::size_t r = 0; r < rows; ++r) {
                for (std::size_t bi = 0; bi < nb; ++bi) {
                    std::uint8_t* bp = raw.data() + (r * nb + bi) * blk_bytes;
                    if (sp.fmt == WeightFormat::GGUF_Q6_K) {
                        bp[208] = 0x66u; bp[209] = 0x2Eu;
                    } else {
                        bp[0] = 0x66u; bp[1] = 0x2Eu;
                        if (sp.fmt == WeightFormat::GGUF_Q4_K || sp.fmt == WeightFormat::GGUF_Q5_K) {
                            bp[4] = 0x11u;
                        }
                    }
                }
            }
            const std::uint8_t* ptr = raw.data();
            d_arena.push_back(std::move(raw));
            return QuantLinearWeight(sp.fmt, ptr, rows, cols);
        };

        auto cpu_pool = std::make_unique<ThreadPool>(hw);
        RuntimePlanner cpu_planner(hw);
        const int d_reps = quick ? 2 : 3;

        for (const auto& sp : specs) {
            d_arena.clear();
            HardwareProfile::DtypeRooflineEntry entry;
            entry.dtype          = sp.name;
            entry.bytes_per_elem = sp.bpe;

            QuantLinearWeight w_pre = make_bench_weight(sp, DN, DK, cpu_pool.get());
            // Warmup & time CPU prefill
            {
                mdspan2d<const bf16> a_v(dA_pre.data(), DM, DK);
                mdspan2d<bf16>       c_v(dC_pre.data(), DM, DN);
                ops::linear_quant_bf16_out(c_v, a_v, w_pre, nullptr, cpu_planner, *cpu_pool);
                auto t0 = std::chrono::steady_clock::now();
                for (int r = 0; r < d_reps; ++r) {
                    ops::linear_quant_bf16_out(c_v, a_v, w_pre, nullptr, cpu_planner, *cpu_pool);
                }
                auto t1 = std::chrono::steady_clock::now();
                double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(d_reps);
                entry.cpu_prefill_gflops = sec > 0.0 ? (2.0 * DM * DN * DK / sec) / 1e9 : 0.0;
            }

            // Size cold-DRAM decode weight tensor > 2x L3 cache so bandwidth reflects true DRAM, not L3!
            std::size_t n_dec_rows = static_cast<std::size_t>(
                static_cast<double>(target_cold_bytes) / (static_cast<double>(DK) * sp.bpe));
            n_dec_rows = std::clamp<std::size_t>(((n_dec_rows + 255) / 256) * 256, 4096, 131072);
            aligned_vector<bf16> dC_dec(n_dec_rows);
            QuantLinearWeight w_dec = make_bench_weight(sp, n_dec_rows, DK, cpu_pool.get());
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
        cpu_pool.reset(); // Release CPU spin threads before GPU per-dtype sweep

        if (best_gpu) {
            constexpr std::size_t GM_PRE = 256, GN_PRE = 2048, GK_PRE = 2048;
            constexpr std::size_t GN_DEC = 8192;
            aligned_vector<bf16> gA_pre(GM_PRE * GK_PRE, bf16::from_float(0.01f));
            aligned_vector<bf16> gC_pre(GM_PRE * GN_PRE);
            aligned_vector<bf16> gA_dec(DK, bf16::from_float(0.01f));
            aligned_vector<bf16> gC_dec(GN_DEC);

            for (std::size_t idx = 0; idx < sizeof(specs) / sizeof(specs[0]); ++idx) {
                const auto& sp = specs[idx];
                auto& entry = hw.dtype_rooflines[idx];
                if (sp.fmt == WeightFormat::F32 || sp.fmt == WeightFormat::BF16_VNNI2 ||
                    sp.fmt == WeightFormat::Q8_VNNI4) {
                    continue;
                }
                if (sp.fmt == WeightFormat::BF16) {
                    // Use pure on-device GPU resident benchmarks for BF16 Tensor Core & VRAM ceilings
                    if (auto r = best_gpu->bench_compute_gflops(GM_PRE, GN_PRE, GK_PRE, d_reps)) {
                        entry.gpu_prefill_gflops = *r;
                    }
                    if (auto r = best_gpu->bench_bandwidth_gbps(GN_DEC, DK, d_reps)) {
                        entry.gpu_decode_gbps = *r;
                    }
                } else {
                    d_arena.clear();
                    QuantLinearWeight w_pre = make_bench_weight(sp, GN_PRE, GK_PRE, nullptr);
                    if (auto shard = best_gpu->upload_weight_shard(w_pre, 0, GN_PRE)) {
                        hal::LinearOpDesc gd;
                        gd.input_x = gA_pre.data(); gd.output_y = gC_pre.data(); gd.weight = &w_pre;
                        gd.M = GM_PRE; gd.N_total = GN_PRE; gd.K = GK_PRE; gd.row_begin = 0; gd.row_count = GN_PRE;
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
                                entry.gpu_prefill_gflops = (2.0 * GM_PRE * GN_PRE * GK_PRE / sec) / 1e9;
                            }
                        }
                        best_gpu->free_buffer(*shard);
                    }

                    d_arena.clear();
                    QuantLinearWeight w_dec = make_bench_weight(sp, GN_DEC, DK, nullptr);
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

        // Build hardware subset ceiling summary (`--hw-*` flags)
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
                    if (c.subset_mask == m) { ce = &c; break; }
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
                    se.recommended_mode = "GPU-Resident CUDA Graph / Kernels";
                } else if (m == hal::kMaskNPU) {
                    se.recommended_mode = "NPU Offload (CPU fallback if overflow)";
                } else if ((m & hal::kMaskGPU) && (m & hal::kMaskNPU) && (m & hal::kMaskCPU)) {
                    se.recommended_mode = "Tiered GPU -> NPU -> CPU Auto";
                } else if ((m & hal::kMaskGPU) && (m & hal::kMaskCPU)) {
                    se.recommended_mode = "GPU-Resident (models <= VRAM) / CPU+GPU Spill";
                } else {
                    se.recommended_mode = "Tiered Multi-Device";
                }
                hw.subset_rooflines.push_back(std::move(se));
            }
        }

        // Print crisp Per-Dtype Roofline & Achieved Efficiency Table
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

    // Apply user env overrides LAST so compiled header & JSON honor user configuration!
    hw.apply_env_overrides();

    std::cout << "\nSelected Optimal Config:\n";
    std::cout << "  GEMM microkernel : " << hw.gemm_mr << "x" << hw.gemm_nr
              << " (unroll=" << hw.k_unroll << ", " << best_gflops << " GFLOP/s)\n";
    std::cout << "  Cache tiles      : MC=" << hw.tile_mc << ", NC=" << hw.tile_nc
              << ", KC=" << hw.tile_kc << ", prefetch=" << hw.prefetch_distance_bytes << "B\n";
    std::cout << "  GEMV decode      : NR=" << hw.gemv_nr << ", threads=" << hw.optimal_gemv_threads
              << ", pack_b=" << (hw.pack_b ? "1" : "0") << ", pack_vnni=" << (hw.pack_vnni ? "1" : "0")
              << " (" << best_bw << " GB/s)\n";
    std::cout << "  Roofline Ridge   : tier=" << machine_tier_name(hw.machine_tier)
              << ", FP/BF16=" << hw.peak_gflops << " GF/s, VNNI=" << hw.vnni_peak_gflops
              << " GF/s, BW=" << hw.mem_bw_gbps << " GB/s (local=" << hw.local_mem_bw_gbps << " GB/s)\n"
              << "                     ridge_AI(BF16)=" << hw.ridge_ai_bf16 << " F/B (batch>=" << hw.ridge_batch_bf16
              << "), ridge_AI(Q8)=" << hw.ridge_ai_q8 << " F/B (batch>=" << hw.ridge_batch_q8 << ")\n";
    std::cout << "  Runtime defaults : dtype=" << hw.target_dtype << ", no_sleep=" << (hw.no_sleep ? "1" : "0")
              << ", numa=" << (hw.numa_aware ? "1" : "0") << " (nodes=" << hw.numa_nodes << ")"
              << ", pe_ratio=" << hw.e_to_p_ratio << ", batch=" << hw.batch_size << "\n";

    auto st = hw.save_json(out_path);
    if (!st) {
        std::cerr << "Error saving profile: " << st.error().message << "\n";
        return 1;
    }
    std::cout << "Saved hardware profile to: " << out_path << "\n";

    if (!header_path.empty()) {
        auto hst = hw.emit_compiled_header(header_path);
        if (!hst) {
            std::cerr << "Error writing compiled header: " << hst.error().message << "\n";
            return 1;
        }
        std::cout << "Generated compile-time config header: " << header_path << "\n";
        std::filesystem::path accel_hdr = std::filesystem::path(header_path).parent_path() / "drex_compiled_accel_config.hpp";
        if (auto ahst = hw.emit_compiled_accel_header(accel_hdr)) {
            std::cout << "Generated heterogeneous accel header: " << accel_hdr.string() << "\n";
        }
    }
    return 0;
}
