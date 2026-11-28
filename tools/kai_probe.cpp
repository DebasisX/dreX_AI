#include "kai/core/gemm.hpp"
#include "kai/core/hw_profile.hpp"
#include "kai/core/microkernels.hpp"
#include "kai/core/parallel.hpp"
#include "kai/core/planner.hpp"
#include "kai/core/types.hpp"

#include <chrono>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using namespace kai;

namespace {

double bench_gemm_config(HardwareProfile hw, ThreadPool& pool,
                         std::size_t M, std::size_t N, std::size_t K,
                         const aligned_vector<bf16>& A,
                         const aligned_vector<bf16>& W,
                         aligned_vector<bf16>& C,
                         int iters = 5) {
    RuntimePlanner planner(hw);
    mdspan2d<const bf16> a_v(A.data(), M, K);
    mdspan2d<const bf16> w_v(W.data(), N, K);
    mdspan2d<bf16>       c_v(C.data(), M, N);

    // Warmup
    ops::linear_bf16_out(c_v, a_v, w_v, nullptr, planner, pool);

    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        ops::linear_bf16_out(c_v, a_v, w_v, nullptr, planner, pool);
    }
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(iters);
    double flops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
    return (flops / sec) / 1e9; // GFLOP/s
}

double bench_gemv_config(HardwareProfile hw, ThreadPool& pool,
                         std::size_t N, std::size_t K,
                         const aligned_vector<bf16>& A,
                         const aligned_vector<bf16>& W,
                         aligned_vector<bf16>& C,
                         int iters = 15) {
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
    return (bytes / sec) / 1e9; // GB/s effective weight bandwidth
}

} // namespace

int main(int argc, char** argv) {
    std::string out_path = "kai_hw_profile.json";
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--output") == 0 || std::strcmp(argv[i], "-o") == 0) {
            out_path = argv[i + 1];
        }
    }

    HardwareProfile hw = HardwareProfile::probe_live();
    std::cout << "=== KAI v3 Hardware Probe & Microkernel Autotuner ===\n";
    std::cout << "CPU       : " << hw.cpu_model << " (" << hw.cpu_vendor << ")\n";
    std::cout << "Best ISA  : " << isa_name(hw.best_isa) << "\n";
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
    for (auto [mr, nr] : candidates) {
        HardwareProfile trial = hw;
        trial.gemm_mr = mr;
        trial.gemm_nr = nr;
        double gf = bench_gemm_config(trial, pool, M, N, K, A, W, C);
        std::cout << "  GEMM microkernel " << mr << "x" << nr << " -> " << gf << " GFLOP/s\n";
        if (gf > best_gflops) {
            best_gflops = gf;
            hw.gemm_mr = mr;
            hw.gemm_nr = nr;
        }
    }

    // 2. Autotune cache blocking (MC, KC)
    std::vector<std::size_t> kc_cands = {128, 256, 512};
    std::vector<std::size_t> mc_cands = {32, 64};
    for (auto kc : kc_cands) {
        for (auto mc : mc_cands) {
            HardwareProfile trial = hw;
            trial.tile_kc = kc;
            trial.tile_mc = mc;
            double gf = bench_gemm_config(trial, pool, M, N, K, A, W, C);
            if (gf > best_gflops) {
                best_gflops = gf;
                hw.tile_kc = kc;
                hw.tile_mc = mc;
            }
        }
    }
    hw.p_core_gflops = best_gflops / static_cast<double>(std::max<std::size_t>(1, hw.physical_cores));

    // 3. Autotune GEMV (decode) NR unroll & optimal thread count for true cold-DRAM bandwidth.
    // Size W_big >= max(128 MB, 8 * L3) so weights stream from physical RAM rather than L3 cache!
    const std::size_t min_dram_bytes = std::max<std::size_t>(128ull * 1024 * 1024, hw.l3_bytes * 8);
    const std::size_t n_gemv = ((min_dram_bytes / (K * sizeof(bf16))) + 63) & ~std::size_t(63);
    aligned_vector<bf16> A1(K, bf16::from_float(0.01f));
    aligned_vector<bf16> W_big(n_gemv * K, bf16::from_float(0.02f));
    aligned_vector<bf16> C1(n_gemv);

    double best_bw = 0.0;
    for (std::size_t nr : {std::size_t{4}, std::size_t{8}}) {
        for (std::size_t nt = 1; nt <= hw.physical_cores; ++nt) {
            if (nt > 2 && nt < hw.physical_cores && (nt % 2 != 0)) continue;
            HardwareProfile trial = hw;
            trial.gemv_nr = nr;
            trial.optimal_gemv_threads = nt;
            double bw = bench_gemv_config(trial, pool, n_gemv, K, A1, W_big, C1, 5);
            if (bw > best_bw) {
                best_bw = bw;
                hw.gemv_nr = nr;
                hw.optimal_gemv_threads = nt;
            }
        }
    }
    hw.mem_bw_gbps = best_bw;
    hw.optimal_gemm_threads = hw.physical_cores;

    std::cout << "\nSelected Optimal Config:\n";
    std::cout << "  GEMM microkernel : " << hw.gemm_mr << "x" << hw.gemm_nr
              << " (" << best_gflops << " GFLOP/s)\n";
    std::cout << "  Cache tiles      : MC=" << hw.tile_mc << ", NC=" << hw.tile_nc
              << ", KC=" << hw.tile_kc << "\n";
    std::cout << "  GEMV decode      : NR=" << hw.gemv_nr << ", threads=" << hw.optimal_gemv_threads
              << " (" << best_bw << " GB/s)\n";

    auto st = hw.save_json(out_path);
    if (!st) {
        std::cerr << "Error saving profile: " << st.error().message << "\n";
        return 1;
    }
    std::cout << "Saved hardware profile to: " << out_path << "\n";
    return 0;
}
