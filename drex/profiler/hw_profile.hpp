#pragma once

#include "drex/profiler/compiled_config.hpp"
#include "drex/profiler/profile_records.hpp"
#include "drex/common/status.hpp"
#include "drex/common/weight_format.hpp"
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

// The instruction set this engine was compiled for (best_isa is what the CPU has). Decides the kernels that are not chosen at run time.
const char* compiled_isa() noexcept;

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


// ============================================================================
// Profile schema: v6 = per-dtype kernel policies, v7 = plus physical devices and measured ceilings.
// Older files still load; what they lack stays empty (= unknown).
// ============================================================================
inline constexpr std::uint32_t kProfileSchemaVersion = 7;

// Software prefetch locality hint used by streaming GEMV microkernels
enum class PrefetchHint : std::uint8_t {
    None = 0, // no software prefetch (rely on HW streamers)
    T0   = 1, // prefetch into all cache levels (_MM_HINT_T0 / PLDL1KEEP)
    NTA  = 2, // non-temporal prefetch (_MM_HINT_NTA / PLDL1STRM) — bypasses L2/L3 pollution
};

inline const char* prefetch_hint_name(PrefetchHint h) noexcept {
    switch (h) {
        case PrefetchHint::T0:  return "t0";
        case PrefetchHint::NTA: return "nta";
        default:                return "none";
    }
}

inline PrefetchHint parse_prefetch_hint(const std::string& s) noexcept {
    if (s == "t0" || s == "T0")   return PrefetchHint::T0;
    if (s == "nta" || s == "NTA") return PrefetchHint::NTA;
    return PrefetchHint::None;
}

// Per-dtype CPU microkernel policy (empirically selected by drex_probe Stage 2)
struct CpuDtypeKernelPolicy {
    bool         tuned               = false; // true once measured (false = analytical default)
    // GEMV (M = 1, memory bound)
    std::size_t  gemv_nr             = 4;     // rows of W streamed simultaneously {1, 2, 4, 8}
    std::size_t  gemv_nr_aliased     = 4;     // NR used when row_bytes % l1d_way_bytes == 0 (L1d set aliasing)
    std::size_t  gemv_k_unroll       = 4;     // K-loop vector unroll {1, 2, 4, 8}
    std::size_t  gemv_prefetch_bytes = 256;   // software prefetch distance {0, 128, 256, 512}
    PrefetchHint gemv_prefetch_hint  = PrefetchHint::T0;
    std::size_t  gemv_prefetch_bytes_aliased = gemv_prefetch_bytes;
    PrefetchHint gemv_prefetch_hint_aliased  = gemv_prefetch_hint;
    std::size_t  gemv_threads        = 0;     // 0 = planner decides (barrier-latency model)
    // GEMM (M > 1, compute bound)
    std::size_t  gemm_mr             = 4;     // register-tile rows
    std::size_t  gemm_nr             = 4;     // register-tile cols
    std::size_t  gemm_mc             = 64;    // L2-resident M tile (rows of A)
    std::size_t  gemm_kb_blocks      = 0;     // L1d K-tile in 32-elem blocks for VNNI4 panels (0 = no K tiling)
    std::size_t  vnni_pack_min_m     = 0;     // 0 = never pack, 1 = always, N = pack when M >= N
    bool         swiglu_contiguous   = true;  // fused SwiGLU: stream all gate rows then all up rows (vs interleaved)
    bool         direct_bf16_act     = false; // consume BF16 activations directly (skip FP32 widening)
    std::size_t  gemv_k_unroll_aliased = 0;   // K unroll on L1d-aliased strides (0 = same as gemv_k_unroll)

    std::size_t k_unroll_for(bool aliased) const noexcept {
        return aliased && gemv_k_unroll_aliased > 0 ? gemv_k_unroll_aliased : gemv_k_unroll;
    }
    bool operator==(const CpuDtypeKernelPolicy&) const = default;
};


// Attention & KV-cache autotuning results (drex_probe Stage 3 / Stage 4)
struct AttentionProfile {
    bool        tuned                  = false;
    std::size_t cpu_tile_bc            = 32;   // FlashGQA KV tile {16, 32, 64} (decode / generic path)
    std::size_t cpu_prefill_tile_bc    = 0;    // AVX-512 4-query prefill KV tile {16, 32, 64}; 0 = legacy (64 @ hd64, else 32)
    std::size_t split_kv_min_len       = 256;  // decode Split-KV FlashDecoding trigger (KV length)
    std::size_t split_kv_max_splits    = 16;
    std::size_t cpu_prefill_chunk      = 0;    // 0 = analytical L3 model
    double      cpu_attn_gflops_hd64   = 0.0;
    double      cpu_attn_gflops_hd128  = 0.0;
    double      cpu_attn_gflops_hd256  = 0.0;
    double      gpu_attn_gflops_hd64   = 0.0;
    double      gpu_attn_gflops_hd128  = 0.0;
    double      gpu_attn_gflops_hd256  = 0.0;
    double      gpu_kv_sync_fixed_us   = 0.0;  // fixed cost of exporting KV from GPU to host (0 = unmeasured)
    double      gpu_kv_sync_bw_gbps    = 0.0;  // GPU->host KV export bandwidth (0 = unmeasured)

    // Interpolated attention throughput for an arbitrary head_dim (0 if unmeasured)
    double cpu_attn_gflops(std::size_t head_dim) const noexcept { return interp(head_dim, cpu_attn_gflops_hd64, cpu_attn_gflops_hd128, cpu_attn_gflops_hd256); }
    double gpu_attn_gflops(std::size_t head_dim) const noexcept { return interp(head_dim, gpu_attn_gflops_hd64, gpu_attn_gflops_hd128, gpu_attn_gflops_hd256); }

private:
    static double interp(std::size_t hd, double g64, double g128, double g256) noexcept {
        auto pick = [](double a, double b) { return a > 0.0 ? a : b; };
        if (hd <= 64)  return pick(g64, pick(g128, g256));
        if (hd <= 128) {
            if (g64 > 0.0 && g128 > 0.0) {
                const double t = (static_cast<double>(hd) - 64.0) / 64.0;
                return g64 + t * (g128 - g64);
            }
            return pick(g128, pick(g64, g256));
        }
        if (hd <= 256) {
            if (g128 > 0.0 && g256 > 0.0) {
                const double t = (static_cast<double>(hd) - 128.0) / 128.0;
                return g128 + t * (g256 - g128);
            }
            return pick(g256, pick(g128, g64));
        }
        return pick(g256, pick(g128, g64));
    }
};

// Thread-pool behaviour measured by drex_probe Stage 1
struct ThreadPoolProfile {
    bool        tuned              = false;
    bool        no_sleep           = true;
    std::size_t steal_subchunks    = 4;    // owner sub-chunks per worker slot in parallel_for_static {1, 2, 4, 8}
    std::size_t gemv_grain_rows    = 0;    // 0 = planner default (2 * NR)
    double      barrier_latency_us = 0.0;  // fork/join cost of one empty parallel dispatch (0 = unmeasured)
    double      single_core_gbps   = 0.0;  // one core streaming an L2/L3-resident GEMV (0 = unmeasured)
};

// Hardware / driver / OS ABI fingerprint used to detect stale profiles
struct ProfileFingerprint {
    std::string cpu_model;
    std::string isa_name;
    std::string primary_gpu_name;
    std::string primary_gpu_driver;
    std::string kernel_abi_version;
    std::string probed_timestamp;   // ISO-8601 UTC

    bool empty() const noexcept { return cpu_model.empty() && isa_name.empty() && kernel_abi_version.empty(); }

    // Fingerprint of the running host (CPU model, ISA, OS kernel / build). GPU fields are
    // filled by the caller once accelerator backends are discovered.
    static ProfileFingerprint capture_host(const std::string& cpu_model, const std::string& isa);

    // Returns a human-readable reason when `live` differs from this (probed) fingerprint,
    // or an empty string when the profile is still valid. Empty GPU fields on either side
    // are ignored (GPU not yet discovered / CPU-only host).
    std::string stale_reason(const ProfileFingerprint& live) const;
    bool is_stale_against_live(const ProfileFingerprint& live) const { return !stale_reason(live).empty(); }
};

struct CoreInfo {
    std::uint32_t os_cpu_id = 0;    // Logical OS CPU index (first SMT sibling of physical core)
    std::uint32_t numa_node = 0;
    CoreKind kind = CoreKind::Performance;
    double speed_weight = 1.0;      // Relative throughput weight (e.g. 1.0 for P-core, 0.55 for E-core)
    std::uint16_t processor_group = 0;
};

// ============================================================================
// Autotuned Hardware Profile (produced by drex_probe)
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

    // Schema v6: exact cache associativity & NUMA topology
    std::size_t l1d_ways       = 0;    // 0 = unknown (analytical fallback = 8 / 12)
    std::size_t l1d_way_bytes  = 4096; // l1d_bytes / l1d_ways: row strides that are multiples alias L1d sets
    std::size_t l2_ways        = 0;
    double      numa_remote_bw_ratio = 1.0; // remote-node / local-node DRAM bandwidth (1.0 on single socket)
    double      e_to_p_bw_ratio      = 1.0; // E-core / P-core streaming bandwidth ratio on hybrid CPUs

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
    std::size_t user_thread_limit    = 0; // DREX_THREADS (0 = not set). Binds tuned strategies too; never saved.
    std::size_t max_tuned_threads() const noexcept {
        const std::size_t cores = physical_cores > 0 ? physical_cores : 1;
        return user_thread_limit > 0 && user_thread_limit < cores ? user_thread_limit : cores;
    }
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
        double cpu_decode_gbps_aliased = 0.0; // GEMV BW on L1d-way-aliased row strides (K = 2048 / 8192)

        // Schema v6: first-class per-dtype kernel policies
        CpuDtypeKernelPolicy cpu;
        GpuDtypeKernelPolicy gpu;
    };

    struct SubsetRooflineEntry {
        std::uint8_t subset_mask   = 1;   // Bitmask 1..7 (CPU=1, GPU=2, NPU=4)
        std::string  label;               // "cpu", "gpu", "npu", "cpu+gpu", "all"
        double       peak_gflops   = 0.0;
        double       mem_bw_gbps   = 0.0;
        std::string  recommended_mode;
    };

    // Heterogeneous Accelerators (GPU / NPU), Concurrent Contention & Per-Dtype Rooflines
    std::uint32_t profile_schema_version = kProfileSchemaVersion;
    ProfileFingerprint fingerprint;
    AttentionProfile   attention;
    ThreadPoolProfile  threadpool;
    std::vector<hal::AcceleratorProfile> accelerators;
    std::vector<hal::ContentionEntry>    contention_matrix;
    std::vector<DtypeRooflineEntry>      dtype_rooflines;
    std::vector<SubsetRooflineEntry>     subset_rooflines;
    std::vector<PhysicalDevice>          physical_devices; // schema v7
    std::vector<CeilingRecord>           ceilings;         // schema v7

    // Best sequential read rate any recorded sample reached (0 = not recorded)
    double best_read_gbps(const std::string& backend, const std::string& level) const noexcept {
        double best = 0.0;
        for (const auto& c : ceilings)
            if (c.supported && c.backend == backend && c.kind == "memory" && c.level == level && c.pattern == "sequential")
                best = std::max(best, c.value.burst);
        return best;
    }

    // Lookup helpers (nullptr when the dtype was never profiled)
    const DtypeRooflineEntry* find_dtype(const std::string& key) const noexcept {
        for (const auto& d : dtype_rooflines) if (d.dtype == key) return &d;
        return nullptr;
    }
    DtypeRooflineEntry* find_dtype(const std::string& key) noexcept {
        for (auto& d : dtype_rooflines) if (d.dtype == key) return &d;
        return nullptr;
    }
    DtypeRooflineEntry& ensure_dtype(const std::string& key, double bytes_per_elem = 2.0) {
        if (auto* d = find_dtype(key)) return *d;
        DtypeRooflineEntry e;
        e.dtype = key;
        e.bytes_per_elem = bytes_per_elem;
        e.cpu = default_cpu_policy(key);
        dtype_rooflines.push_back(std::move(e));
        return dtype_rooflines.back();
    }

    // Analytical (un-probed) CPU policy for a dtype derived from ISA + cache hierarchy.
    // Reproduces the pre-v6 kernel behaviour exactly so that a missing profile is never slower.
    CpuDtypeKernelPolicy default_cpu_policy(const std::string& dtype) const noexcept;

    // Effective CPU policy for a dtype: probed entry if tuned, else analytical default.
    CpuDtypeKernelPolicy cpu_policy(const std::string& dtype) const noexcept {
        if (const auto* d = find_dtype(dtype); d && d->cpu.tuned) return d->cpu;
        return default_cpu_policy(dtype);
    }

    // True when a row stride lands every row on the same L1d set group
    bool is_l1d_way_aliased(std::size_t row_bytes) const noexcept {
        return l1d_way_bytes >= 1024 && row_bytes >= l1d_way_bytes && (row_bytes % l1d_way_bytes) == 0;
    }

    // Analytical CPU prefill chunk (tokens) keeping the per-chunk activation working set L3-resident
    std::size_t analytic_prefill_chunk(std::size_t bytes_per_tok) const noexcept;

    // Live OS/CPUID probe fallback (if no drex_hw_profile.json is provided)
    static HardwareProfile probe_live();
    // Cheap CPU-side fingerprint of the running host (CPUID / cpuinfo + OS kernel; no benchmarks)
    static ProfileFingerprint live_fingerprint();

    // Load from JSON profile generated by drex_probe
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
