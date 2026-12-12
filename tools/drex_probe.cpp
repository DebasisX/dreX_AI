#include "drex/core/amx_kernels.hpp"
#include "drex/core/gemm.hpp"
#include "drex/core/hw_profile.hpp"
#include "drex/core/microkernels.hpp"
#include "drex/core/pack_b.hpp"
#include "drex/core/parallel.hpp"
#include "drex/core/planner.hpp"
#include "drex/core/quant_weights.hpp"
#include "drex/core/types.hpp"

#include <chrono>
#include <cstring>
#include <iostream>
#include <string>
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

    ThreadPool pool(hw);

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
        double gf = bench_gemm_config(trial, pool, M, N, K, A, W, C, gemm_iters);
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
            double gf = bench_gemm_config(trial, pool, M, N, K, A, W, C, gemm_iters);
            if (gf > best_gflops) {
                best_gflops = gf;
                hw.tile_kc = kc;
                hw.tile_mc = mc;
            }
        }
    }

    // 4. Hybrid P/E core individual throughput probing -> exact e_to_p_ratio!
    if (hw.e_core_count > 0 && !quick) {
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

    // 5. Cold-DRAM GEMV (decode) NR unroll, prefetch distance, Pack-B & thread count sweep
    const std::size_t min_dram_bytes = quick
        ? (64ull * 1024 * 1024)
        : std::max<std::size_t>(128ull * 1024 * 1024, hw.l3_bytes * 8);
    const std::size_t n_gemv = ((min_dram_bytes / (K * sizeof(bf16))) + 63) & ~std::size_t(63);
    aligned_vector<bf16> A1(K, bf16::from_float(0.01f));
    aligned_vector<bf16> W_big(n_gemv * K, bf16::from_float(0.02f));
    aligned_vector<bf16> C1(n_gemv);

    double best_bw = 0.0;
    const int gemv_iters = quick ? 2 : 5;
    for (std::size_t nr : {std::size_t{4}, std::size_t{8}}) {
        for (std::size_t nt = 1; nt <= hw.physical_cores; ++nt) {
            if (nt > 2 && nt < hw.physical_cores && (nt % 2 != 0)) continue;
            HardwareProfile trial = hw;
            trial.gemv_nr = nr;
            trial.optimal_gemv_threads = nt;
            double bw = bench_gemv_config(trial, pool, n_gemv, K, A1, W_big, C1, gemv_iters);
            if (bw > best_bw) {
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
        double bw = bench_gemv_config(trial, pool, n_gemv, K, A1, W_big, C1, gemv_iters);
        if (bw > best_bw) {
            best_bw = bw;
            hw.prefetch_distance_bytes = pf;
        }
    }

    // Compare unpacked zero-copy vs NR-interleaved Pack-B
    {
        std::vector<aligned_vector<std::uint8_t>> arena;
        QuantLinearWeight w_unpacked(mdspan2d<const bf16>(W_big.data(), n_gemv, K));
        QuantLinearWeight w_packed = convert_and_pack_weight(w_unpacked, WeightFormat::BF16, true, arena, &pool, hw.gemv_nr);
        double packed_bw = bench_packed_gemv(hw, pool, n_gemv, K, A1, w_packed, C1, gemv_iters);
        hw.pack_b = (packed_bw > best_bw * 1.03);
        std::cout << "  GEMV bandwidth     : unpacked=" << best_bw << " GB/s, pack_b=" << packed_bw
                  << " GB/s -> pack_b=" << (hw.pack_b ? "true" : "false") << "\n";
        if (packed_bw > best_bw) best_bw = packed_bw;
    }

    hw.mem_bw_gbps = best_bw;
    if (hw.numa_nodes > 1) {
        HardwareProfile local_trial = hw;
        local_trial.optimal_gemv_threads = std::max<std::size_t>(1, hw.physical_cores / hw.numa_nodes);
        hw.local_mem_bw_gbps = bench_gemv_config(local_trial, pool, n_gemv, K, A1, W_big, C1, gemv_iters);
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
        QuantLinearWeight w_vnni2 = convert_and_pack_weight(w_raw, WeightFormat::BF16_VNNI2, true, arena, &pool);
        QuantLinearWeight w_q8    = convert_and_pack_weight(w_raw, WeightFormat::GGUF_Q8_0,  false, arena, &pool);
        QuantLinearWeight w_vnni4 = convert_and_pack_weight(w_q8,  WeightFormat::Q8_VNNI4,   true, arena, &pool);

        const int viters = quick ? 2 : 4;
        gf_bf16  = bench_quant_gemm(hw, pool, VM, VN, VK, VA, w_raw,   VC, viters);
        gf_v2    = bench_quant_gemm(hw, pool, VM, VN, VK, VA, w_vnni2, VC, viters);
        gf_q8rm  = bench_quant_gemm(hw, pool, VM, VN, VK, VA, w_q8,    VC, viters);
        gf_v4    = bench_quant_gemm(hw, pool, VM, VN, VK, VA, w_vnni4, VC, viters);
        hw.pack_vnni = (gf_v2 > gf_bf16 * 1.02) || (gf_v4 > gf_q8rm * 1.02);
        std::cout << "  VNNI-2 BF16 GEMM   : unpacked=" << gf_bf16 << " GFLOP/s, vnni2=" << gf_v2 << " GFLOP/s\n";
        std::cout << "  VNNI-4 Q8 GEMM     : row_major=" << gf_q8rm << " GFLOP/s, vnni4=" << gf_v4
                  << " GFLOP/s -> pack_vnni=" << (hw.pack_vnni ? "true" : "false") << "\n";
    }

    hw.peak_gflops = std::max({best_gflops, gf_bf16, gf_v2});
    hw.vnni_peak_gflops = std::max({hw.peak_gflops, gf_q8rm, gf_v4});
    hw.compute_roofline_metrics();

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
    }
    return 0;
}
