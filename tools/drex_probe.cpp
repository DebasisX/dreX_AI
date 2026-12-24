#include "drex/kernels/cpu/amx_kernels.hpp"
#include "drex/tuner/autotuner.hpp"
#include "drex/profiler/hw_profile.hpp"

#include <cctype>
#include <chrono>
#include <cstring>
#include <iomanip>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using namespace drex;

namespace {

void print_usage() {
    std::cout <<
        "Usage: drex_probe [options]\n"
        "  -o, --output <path>      Profile JSON to write (default: drex_hw_profile.json)\n"
        "      --emit-header <path> Also emit drex_compiled_config.hpp (+ drex_compiled_accel_config.hpp beside it)\n"
        "      --quick              Fast probe (~10-15 s): coarse sweeps, no thermal window\n"
        "      --deep, --exhaustive Wide sweeps: 512 MB cold buffers, 5 s thermal window (several minutes)\n"
        "      --dtypes <csv>       Only tune these dtypes' kernel policies (e.g. f16,q4_0,q8_0)\n"
        "      --no-thermal         Skip the sustained accelerator thermal-derate window\n"
        "      --verify-only        Load the existing profile, check its fingerprint and re-validate\n"
        "                           tuned decode policies against the analytical defaults (no rewrite)\n"
        "  -h, --help               Show this help\n";
}

std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out;
    std::string cur;
    for (char c : s) {
        if (c == ',') { if (!cur.empty()) out.push_back(cur); cur.clear(); }
        else if (!std::isspace(static_cast<unsigned char>(c))) cur.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

// --verify-only: fingerprint check + quick decode re-validation of tuned policies (exit 0 ok, 2 stale, 3 regressed)
int verify_profile(const std::string& path) {
    auto loaded = HardwareProfile::load_json(path);
    if (!loaded) {
        std::cerr << "verify: cannot load " << path << ": " << loaded.error().message << "\n";
        return 1;
    }
    HardwareProfile hw = *loaded;
    HardwareProfile live = HardwareProfile::probe_live();
    ProfileFingerprint live_fp = ProfileFingerprint::capture_host(live.cpu_model, isa_name(live.best_isa));
    auto& reg = hal::BackendRegistry::instance();
    reg.discover_all();
    for (auto* b : reg.available_backends()) {
        if (b->device_class() == hal::DeviceClass::GPU) {
            live_fp.primary_gpu_name   = b->caps().name;
            live_fp.primary_gpu_driver = b->caps().driver_ver;
            break;
        }
    }
    std::cout << "Profile   : " << path << " (schema v" << hw.profile_schema_version << ", probed "
              << (hw.fingerprint.probed_timestamp.empty() ? std::string("unknown") : hw.fingerprint.probed_timestamp) << ")\n";
    const std::string why = hw.fingerprint.stale_reason(live_fp);
    if (!why.empty()) {
        std::cout << "STALE     : " << why << "\n          -> re-run drex_probe to re-tune this machine.\n";
        return 2;
    }
    std::cout << "Fingerprint matches the live host.\n";

    ThreadPool pool(hw);
    autotune_v6::V6Options o;
    o.quick = true;
    int regressions = 0;
    for (const char* key : {"f16", "bf16", "q8_0", "q4_0", "q4_k"}) {
        const auto* de = hw.find_dtype(key);
        if (!de || !de->cpu.tuned) continue;
        WeightFormat f = WeightFormat::Empty;
        double bpe = 2.0;
        for (const auto& sp : autotune_v6::cpu_dtype_specs()) if (sp.name == std::string(key)) { f = sp.fmt; bpe = sp.bpe; }
        std::vector<aligned_vector<std::uint8_t>> arena;
        const std::size_t K = 2048;
        const std::size_t N = autotune_v6::round_up(static_cast<std::size_t>(static_cast<double>(autotune_v6::cold_bytes(hw, o)) / (K * bpe)), 256);
        QuantLinearWeight w = autotune_v6::make_weight(f, N, K, arena, &pool);
        if (!w.ptr) continue;
        const double tuned = autotune_v6::gemv_gbps(autotune_v6::planner_with(hw, f, de->cpu), pool, w, bpe, 3);
        CpuDtypeKernelPolicy def = hw.default_cpu_policy(key);
        def.tuned = true;   // force the analytical values through the policy path
        const double base = autotune_v6::gemv_gbps(autotune_v6::planner_with(hw, f, def), pool, w, bpe, 3);
        const bool ok = tuned >= base * 0.97;
        regressions += ok ? 0 : 1;
        std::cout << "  " << std::left << std::setw(6) << key << " decode: tuned=" << std::fixed << std::setprecision(1) << tuned
                  << " GB/s vs analytic=" << base << " GB/s -> " << (ok ? "OK" : "REGRESSED") << "\n";
    }
    if (regressions > 0) {
        std::cout << regressions << " tuned policy(ies) no longer win on this host; re-run drex_probe.\n";
        return 3;
    }
    std::cout << "Profile verified.\n";
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    std::string out_path    = "drex_hw_profile.json";
    std::string header_path;
    bool quick = false, exhaustive = false, thermal = true, verify_only = false;
    std::vector<std::string> dtypes;
    for (int i = 1; i < argc; ++i) {
        if ((std::strcmp(argv[i], "--output") == 0 || std::strcmp(argv[i], "-o") == 0) && i + 1 < argc) {
            out_path = argv[++i];
        } else if (std::strcmp(argv[i], "--emit-header") == 0 && i + 1 < argc) {
            header_path = argv[++i];
        } else if (std::strcmp(argv[i], "--quick") == 0) {
            quick = true;
        } else if (std::strcmp(argv[i], "--exhaustive") == 0 || std::strcmp(argv[i], "--deep") == 0) {
            exhaustive = true;
        } else if (std::strcmp(argv[i], "--dtypes") == 0 && i + 1 < argc) {
            dtypes = split_csv(argv[++i]);
        } else if (std::strcmp(argv[i], "--no-thermal") == 0) {
            thermal = false;
        } else if (std::strcmp(argv[i], "--verify-only") == 0) {
            verify_only = true;
        } else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            print_usage();
            return 0;
        } else {
            std::cerr << "Unknown option: " << argv[i] << "\n";
            print_usage();
            return 1;
        }
    }
    if (verify_only) return verify_profile(out_path);
    if (quick && exhaustive) exhaustive = false;
    {   // a wrong path must not show up after minutes of measuring
        std::error_code ec;
        const auto dir = std::filesystem::path(out_path).parent_path();
        if (!dir.empty()) std::filesystem::create_directories(dir, ec);
        const bool existed = std::filesystem::exists(out_path, ec);
        const bool ok = static_cast<bool>(std::ofstream(out_path, std::ios::binary | std::ios::app));
        if (ok && !existed) std::filesystem::remove(out_path, ec);
        if (!ok) { std::cerr << "Cannot write " << out_path << "\n"; return 1; }
    }
    const auto t_start = std::chrono::steady_clock::now();

    HardwareProfile hw = HardwareProfile::probe_live();
    std::cout << "=== DREX Hardware Probe & Universal Profile-Guided Autotuner (schema v" << kProfileSchemaVersion << ", "
              << (quick ? "quick" : (exhaustive ? "exhaustive" : "default")) << " mode) ===\n";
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
    std::cout << "Caches    : L1d=" << (hw.l1d_bytes / 1024) << "KB (" << hw.l1d_ways << "-way, "
              << hw.l1d_way_bytes << " B/way), L2=" << (hw.l2_bytes / 1024) << "KB (" << hw.l2_ways
              << "-way), L3=" << (hw.l3_bytes / 1024) << "KB\n";

    AutotuneOptions opts;
    opts.quick          = quick;
    opts.exhaustive     = exhaustive;
    opts.mobile_dims    = false;
    opts.verbose_stdout = true;
    opts.thermal        = thermal && !quick;
    opts.dtypes         = dtypes;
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
    std::cout << "Saved hardware profile to: " << out_path << " (probe took " << std::fixed << std::setprecision(1)
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count() << " s)\n";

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
