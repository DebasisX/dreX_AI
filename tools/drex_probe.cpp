#include "drex/core/amx_kernels.hpp"
#include "drex/core/hw_autotuner.hpp"
#include "drex/core/hw_profile.hpp"

#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>

using namespace drex;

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
    std::cout << "=== DREX v4.1 Hardware Probe & Compile-Time Microkernel Autotuner ===\n";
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

    AutotuneOptions opts;
    opts.quick          = quick;
    opts.mobile_dims    = false;
    opts.verbose_stdout = true;
    const AutotuneResult res = run_hardware_autotune(hw, opts);

    std::cout << "\nSelected Optimal Config:\n";
    std::cout << "  GEMM microkernel : " << hw.gemm_mr << "x" << hw.gemm_nr
              << " (unroll=" << hw.k_unroll << ", " << res.best_gemm_gflops << " GFLOP/s)\n";
    std::cout << "  Cache tiles      : MC=" << hw.tile_mc << ", NC=" << hw.tile_nc
              << ", KC=" << hw.tile_kc << ", prefetch=" << hw.prefetch_distance_bytes << "B\n";
    std::cout << "  GEMV decode      : NR=" << hw.gemv_nr << ", threads=" << hw.optimal_gemv_threads
              << ", pack_b=" << (hw.pack_b ? "1" : "0") << ", pack_vnni=" << (hw.pack_vnni ? "1" : "0")
              << " (" << res.best_gemv_gbps << " GB/s)\n";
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
