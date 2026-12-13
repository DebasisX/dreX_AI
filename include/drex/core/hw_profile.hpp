#pragma once

#include "drex/core/compiled_config.hpp"
#include "drex/core/status.hpp"
#include "drex/hal/device.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace drex {

using cfg::MachineTier;
using cfg::machine_tier_name;

enum class CoreKind : std::uint8_t {
    Performance = 0, // P-core (or uniform core on non-hybrid CPUs)
    Efficiency  = 1, // E-core
};

enum class IsaLevel : std::uint8_t {
    Scalar       = 0,
    NEON         = 1,
    NEON_DotProd = 2,
    NEON_I8MM    = 3,
    SVE          = 4,
    SVE2         = 5,
    AVX2_FMA     = 10,
    AVX2_VNNI    = 11,
    AVX512F      = 12,
    AVX512_VNNI  = 13,
    AVX512_BF16  = 14,
    AMX_INT8     = 15,
    AMX_BF16     = 16,
};

inline const char* isa_name(IsaLevel isa) noexcept {
    switch (isa) {
        case IsaLevel::AMX_BF16:     return "amx_bf16";
        case IsaLevel::AMX_INT8:     return "amx_int8";
        case IsaLevel::AVX512_BF16:  return "avx512_bf16";
        case IsaLevel::AVX512_VNNI:  return "avx512_vnni";
        case IsaLevel::AVX512F:      return "avx512f";
        case IsaLevel::AVX2_VNNI:    return "avx2_vnni";
        case IsaLevel::AVX2_FMA:     return "avx2_fma";
        case IsaLevel::SVE2:         return "sve2";
        case IsaLevel::SVE:          return "sve";
        case IsaLevel::NEON_I8MM:    return "neon_i8mm";
        case IsaLevel::NEON_DotProd: return "neon_dotprod";
        case IsaLevel::NEON:         return "neon";
        default:                     return "scalar";
    }
}

inline IsaLevel parse_isa_name(const std::string& s) noexcept {
    if (s == "amx_bf16" || s == "amx")     return IsaLevel::AMX_BF16;
    if (s == "amx_int8")                   return IsaLevel::AMX_INT8;
    if (s == "avx512_bf16")                return IsaLevel::AVX512_BF16;
    if (s == "avx512_vnni")                return IsaLevel::AVX512_VNNI;
    if (s == "avx512f" || s == "avx512")   return IsaLevel::AVX512F;
    if (s == "avx2_vnni" || s == "avx_vnni") return IsaLevel::AVX2_VNNI;
    if (s == "avx2_fma" || s == "avx2")    return IsaLevel::AVX2_FMA;
    if (s == "sve2")                       return IsaLevel::SVE2;
    if (s == "sve")                        return IsaLevel::SVE;
    if (s == "neon_i8mm" || s == "i8mm")   return IsaLevel::NEON_I8MM;
    if (s == "neon_dotprod" || s == "dotprod") return IsaLevel::NEON_DotProd;
    if (s == "neon")                       return IsaLevel::NEON;
    return IsaLevel::Scalar;
}

struct CoreInfo {
    std::uint32_t os_cpu_id = 0;    // Logical OS CPU index (first SMT sibling of physical core)
    std::uint32_t numa_node = 0;
    CoreKind kind = CoreKind::Performance;
    double speed_weight = 1.0;      // Relative throughput weight (e.g. 1.0 for P-core, 0.55 for E-core)
    std::uint16_t processor_group = 0;
};

// ============================================================================
// Autotuned Hardware Profile (produced by drex_probe / probe_hardware.py)
// Replaces the old static planner completely!
// ============================================================================
struct HardwareProfile {
    std::string cpu_vendor = "Unknown";
    std::string cpu_model  = "Unknown";
    IsaLevel best_isa      = IsaLevel::Scalar;
    bool has_avx2          = false;
    bool has_fma           = false;
    bool has_avx_vnni      = false;
    bool has_avx512f       = false;
    bool has_avx512_bf16   = false;
    bool has_avx512_vnni   = false;
    bool has_amx_tile      = false;
    bool has_amx_bf16      = false;
    bool has_amx_int8      = false;
    bool has_neon          = false;
    bool has_neon_dotprod  = false;
    bool has_neon_i8mm     = false;
    bool has_neon_bf16     = false;
    bool has_sve           = false;
    bool has_sve2          = false;
    bool has_sve_bf16      = false;
    bool has_sve_i8mm      = false;
    std::size_t sve_vl_bits = 0;
    bool is_amd            = false;
    std::size_t amd_zen_gen = 0; // 0 = N/A, 1..5 = Zen1..Zen5

    std::size_t physical_cores = 1;
    std::size_t logical_cores  = 1;
    std::size_t p_core_count   = 1;
    std::size_t e_core_count   = 0;
    std::size_t numa_nodes     = 1;
    std::size_t ram_mb         = 0;

    // Per-core (L1d, L2) and shared (L3) cache sizes in bytes
    std::size_t l1d_bytes = 32 * 1024;
    std::size_t l2_bytes  = 512 * 1024;
    std::size_t l3_bytes  = 8 * 1024 * 1024;
    std::size_t cache_line_bytes = 64;

    // Autotuned microkernel shapes, unrolling, B-packing & cache blocking tiles
    std::size_t gemm_mr  = 4;    // Microkernel M-register rows
    std::size_t gemm_nr  = 4;    // Microkernel N-register cols
    std::size_t gemv_nr  = 4;    // GEMV N-unroll rows of W processed simultaneously
    std::size_t k_unroll = 2;    // K-loop unroll factor (1, 2, 4)

    std::size_t tile_mc = 64;   // L2/L3 M-blocking
    std::size_t tile_nc = 256;  // L3 N-blocking
    std::size_t tile_kc = 256;  // L1/L2 K-blocking

    std::size_t prefetch_distance_bytes = 256;
    bool        pack_b       = false; // NR-interleaved Weight Packing (Pack B)
    bool        pack_vnni    = false; // VNNI-2 (BF16 paired) / VNNI-4 (INT8 quad) packing
    bool        no_sleep     = true;  // Keep worker threads always active (zero sleep/wake latency)
    bool        numa_aware   = false; // Multi-socket NUMA-sharded weights, KV cache & local-first stealing
    std::string target_dtype = "auto"; // "auto", "bf16", "f32", "f16", "q8_0", "q4_0"
    std::size_t batch_size   = 1;     // Default compile-time / runtime batch size

    // Measured performance & Roofline Ridge-Point characteristics
    double p_core_gflops     = 0.0;
    double e_core_gflops     = 0.0;
    double e_to_p_ratio      = 0.6;   // Relative throughput of E-core vs P-core
    double mem_bw_gbps       = 0.0;   // Aggregate DRAM bandwidth across all NUMA nodes
    double local_mem_bw_gbps = 0.0;   // Single-socket / local DRAM bandwidth
    double peak_gflops       = 0.0;   // Sustained BF16/FP32 GEMM GFLOP/s
    double vnni_peak_gflops  = 0.0;   // Sustained INT8/Q8 VNNI GEMM GFLOP/s
    double ridge_ai_bf16     = 8.0;   // Peak GFLOP/s / DRAM GB/s (FLOP/byte)
    double ridge_ai_q8       = 16.0;  // VNNI GFLOP/s / DRAM GB/s (FLOP/byte)
    std::size_t ridge_batch_bf16 = 8; // Min M / batch_size to saturate compute in BF16 (2B/wt)
    std::size_t ridge_batch_q8   = 8; // Min M / batch_size to saturate compute in Q8 (1B/wt)
    MachineTier machine_tier     = MachineTier::MidRange;
    std::size_t optimal_gemv_threads = 0; // 0 = auto (all physical cores)
    std::size_t optimal_gemm_threads = 0;

    std::vector<CoreInfo> cores;

    // Empirical per-dtype & per-HW-subset Roofline records (populated by drex_probe / profile.bat)
    struct DtypeRooflineEntry {
        std::string dtype;               // f32, bf16, bf16_vnni2, q8_0, q8_vnni4, q5_0, q4_0, q4_k, q5_k, q6_k
        double bytes_per_elem      = 2.0;
        double cpu_prefill_gflops  = 0.0;
        double cpu_roofline_gflops = 0.0;
        double cpu_prefill_eff_pct = 0.0;
        double cpu_decode_gbps     = 0.0;
        double cpu_decode_eff_pct  = 0.0;
        double gpu_prefill_gflops  = 0.0;
        double gpu_roofline_gflops = 0.0;
        double gpu_prefill_eff_pct = 0.0;
        double gpu_decode_gbps     = 0.0;
        double gpu_decode_eff_pct  = 0.0;
        double npu_prefill_gflops  = 0.0;
    };

    struct SubsetRooflineEntry {
        std::uint8_t subset_mask   = 1;   // Bitmask 1..7 (CPU=1, GPU=2, NPU=4)
        std::string  label;               // "cpu", "gpu", "npu", "cpu+gpu", "all"
        double       peak_gflops   = 0.0;
        double       mem_bw_gbps   = 0.0;
        std::string  recommended_mode;
    };

    // DREX v4.0+ Heterogeneous Accelerators (GPU / NPU), Concurrent Contention & Per-Dtype Rooflines
    std::uint32_t profile_schema_version = 5;
    std::vector<hal::AcceleratorProfile> accelerators;
    std::vector<hal::ContentionEntry>    contention_matrix;
    std::vector<DtypeRooflineEntry>      dtype_rooflines;
    std::vector<SubsetRooflineEntry>     subset_rooflines;

    // Live OS/CPUID probe fallback (if no drex_hw_profile.json is provided)
    static HardwareProfile probe_live();

    // Load from JSON profile generated by scripts/probe_hardware.py or drex_probe
    static Result<HardwareProfile> load_json(const std::filesystem::path& path);

    // Save to JSON profile
    Status save_json(const std::filesystem::path& path) const;

    // Emit compile-time constexpr configuration header (`drex_compiled_config.hpp`)
    Status emit_compiled_header(const std::filesystem::path& header_path) const;

    // Emit compile-time heterogeneous accelerator header (`drex_compiled_accel_config.hpp`)
    Status emit_compiled_accel_header(const std::filesystem::path& header_path) const;

    // Apply environment variable overrides (DREX_DTYPE, DREX_PACK_B, DREX_MR, DREX_NR,
    // DREX_UNROLL, DREX_PREFETCH_DIST, DREX_PE_RATIO, DREX_NO_SLEEP, DREX_THREADS, DREX_BATCH_SIZE)
    void apply_env_overrides() noexcept;

    // Compute analytical cache-blocking tiles from L1d / L2 / L3 sizes
    void derive_cache_tiles_from_hierarchy() noexcept;

    // Derive Roofline ridge-point AI, saturation batch size, and machine tier
    void compute_roofline_metrics() noexcept;
};

} // namespace drex
