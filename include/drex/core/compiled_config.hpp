#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

// Schema v6 AOT per-dtype CPU kernel policy record (defined before the generated
// header is included so `drex_compiled_config.hpp` can emit a constexpr table of them).
namespace drex::cfg {
struct CompiledCpuDtypePolicy {
    const char* dtype;
    std::size_t gemv_nr;
    std::size_t gemv_nr_aliased;
    std::size_t gemv_k_unroll;
    std::size_t gemv_prefetch_bytes;
    int         gemv_prefetch_hint;   // 0 = none, 1 = T0, 2 = NTA
    std::size_t gemm_mr;
    std::size_t gemm_nr;
    std::size_t gemm_mc;
    std::size_t gemm_kb_blocks;
    std::size_t vnni_pack_min_m;
    bool        swiglu_contiguous;
    bool        direct_bf16_act;
    // Trailing defaults also accept headers emitted by earlier v6 probes.
    std::size_t gemv_prefetch_bytes_aliased = gemv_prefetch_bytes;
    int         gemv_prefetch_hint_aliased  = gemv_prefetch_hint;
    std::size_t gemv_threads = 0;
    std::size_t gemv_k_unroll_aliased = 0; // 0 = same as gemv_k_unroll
};
} // namespace drex::cfg

// ============================================================================
// DREX v3 Compile-Time Profile-Guided Configuration
//
// When `drex_probe` runs before compilation, CMake adds `${CMAKE_BINARY_DIR}/generated`
// to the include search path so `drex_compiled_config.hpp` is included below with
// exact hardware-profiled & user-tuned `constexpr` constants:
//   - Zero runtime branches in hot GEMM / GEMV / Pack-B inner loops
//   - Constant-folded MR, NR, GEMV_NR, K_UNROLL, PREFETCH_BYTES, PACK_B, NO_SLEEP
//   - Fixed P:E ratio and target precision path baked directly into machine code
// ============================================================================

#if defined(__has_include)
#  if __has_include("drex_compiled_config.hpp")
#    include "drex_compiled_config.hpp"
#  endif
#  if __has_include("drex_compiled_accel_config.hpp")
#    include "drex_compiled_accel_config.hpp"
#  endif
#endif

#ifndef DREX_COMPILED_PROFILE_PRESENT
#define DREX_COMPILED_PROFILE_PRESENT 0

namespace drex::cfg {

enum class CompiledDtype : int {
    Auto       = 0,
    BF16       = 1,
    F32        = 2,
    F16        = 3,
    Q8_0       = 4,
    Q4_0       = 5,
    BF16_VNNI2 = 6,
    Q8_VNNI4   = 7,
    Q4_VNNI4   = 8,
};

inline constexpr bool        kHasCompiledProfile = false;
inline constexpr std::size_t kMr                 = 4;
inline constexpr std::size_t kNr                 = 4;
inline constexpr std::size_t kGemvNr             = 4;
inline constexpr std::size_t kUnroll             = 2;
inline constexpr std::size_t kPrefetchBytes      = 256;
inline constexpr std::size_t kMc                 = 64;
inline constexpr std::size_t kNc                 = 256;
inline constexpr std::size_t kKc                 = 256;
inline constexpr bool        kPackB              = false;
inline constexpr bool        kPackVnni           = false;
inline constexpr bool        kNoSleep            = true;
inline constexpr bool        kNumaAware          = false;
inline constexpr std::size_t kThreads            = 0;   // 0 = all probed physical cores
inline constexpr std::size_t kPeRatioPct         = 60;  // E-core speed weight in % (0.60)
inline constexpr bool        kIsAmd              = false;
inline constexpr std::size_t kAmdZenGen          = 0;
inline constexpr CompiledDtype kTargetDtype      = CompiledDtype::Auto;
inline constexpr const char* kTargetDtypeName    = "auto";
inline constexpr std::size_t kDefaultBatchSize   = 1;
inline constexpr const char* kCompiledIsaName    = "auto";

} // namespace drex::cfg
#endif

#ifndef DREX_COMPILED_ROOFLINE_PRESENT
#define DREX_COMPILED_ROOFLINE_PRESENT 0
namespace drex::cfg {

enum class MachineTier : int {
    LowEnd        = 0,
    MidRange      = 1,
    HighEndServer = 2,
};

inline constexpr std::size_t kNumaNodes          = 1;
inline constexpr std::size_t kPeakGflopsX10      = 0;
inline constexpr std::size_t kVnniPeakGflopsX10  = 0;
inline constexpr std::size_t kMemBwGbpsX10       = 0;
inline constexpr std::size_t kRidgeAiBf16X100    = 800;
inline constexpr std::size_t kRidgeAiQ8X100      = 1600;
inline constexpr std::size_t kRidgeBatchBf16     = 8;
inline constexpr std::size_t kRidgeBatchQ8       = 8;
inline constexpr MachineTier kMachineTier        = MachineTier::MidRange;
inline constexpr const char* kMachineTierName    = "mid_range";

} // namespace drex::cfg
#endif

#ifndef DREX_COMPILED_ARM_PRESENT
#define DREX_COMPILED_ARM_PRESENT 0
namespace drex::cfg {

inline constexpr bool        kHasSve     = false;
inline constexpr bool        kHasSve2    = false;
inline constexpr std::size_t kSveVlBits  = 0;

} // namespace drex::cfg
#endif

#ifndef DREX_COMPILED_ACCEL_PRESENT
#define DREX_COMPILED_ACCEL_PRESENT 0
namespace drex::cfg {

inline constexpr bool         kHasCompiledAccel        = false;
inline constexpr bool         kHasGpuBackend           = false;
inline constexpr bool         kHasNpuBackend           = false;
inline constexpr bool         kIsUmaZeroCopy           = false;
inline constexpr std::size_t  kGpuTileM                = 32;
inline constexpr std::size_t  kGpuTileN               = 64;
inline constexpr std::size_t  kGpuTileK               = 32;
inline constexpr std::size_t  kGpuWgX                 = 16;
inline constexpr std::size_t  kGpuWgY                 = 16;
inline constexpr std::size_t  kGpuSplitK              = 4;
inline constexpr bool         kGpuUseImage2d          = false;
inline constexpr std::size_t  kNpuChunkM              = 128;
inline constexpr std::size_t  kNpuVtcmKb              = 0;
inline constexpr std::uint8_t kDecodeOptimalMask      = 1; // kMaskCPU
inline constexpr std::uint8_t kPrefillOptimalMask     = 1; // kMaskCPU

} // namespace drex::cfg
#endif

#ifndef DREX_COMPILED_ACCEL_V41_PRESENT
#define DREX_COMPILED_ACCEL_V41_PRESENT 0
namespace drex::cfg {

inline constexpr const char*  kPreferredGpuBackendName = "cpu";
inline constexpr std::size_t  kGpuVramMb               = 0;
inline constexpr bool         kGpuResidentPreferred    = false;
inline constexpr bool         kGpuHasTensorCores       = false;
inline constexpr bool         kGpuHasGraphExec         = false;

} // namespace drex::cfg
#endif

#ifndef DREX_COMPILED_V6_PRESENT
#define DREX_COMPILED_V6_PRESENT 0
namespace drex::cfg {

inline constexpr bool                          kHasCompiledV6          = false;
inline constexpr std::size_t                   kCompiledCpuPolicyCount = 0;
inline constexpr const CompiledCpuDtypePolicy* kCompiledCpuPolicies    = nullptr;
inline constexpr std::size_t                   kCpuTileBc              = 32;
inline constexpr std::size_t                   kCpuPrefillTileBc       = 0;   // 0 = legacy per-head_dim tile
inline constexpr std::size_t                   kSplitKvMinLen          = 256;
inline constexpr std::size_t                   kSplitKvMaxSplits       = 16;
inline constexpr std::size_t                   kCpuPrefillChunk        = 0;   // 0 = analytical L3 model
inline constexpr std::size_t                   kStealSubchunks         = 4;
inline constexpr std::size_t                   kGemvGrainRows          = 0;   // 0 = analytical grain
inline constexpr std::size_t                   kL1dWayBytes            = 4096;

} // namespace drex::cfg
#endif

#ifndef DREX_COMPILED_ACCEL_V6_PRESENT
#define DREX_COMPILED_ACCEL_V6_PRESENT 0
namespace drex::cfg {

inline constexpr std::size_t kGpuGemvMaxM          = 4;
inline constexpr bool        kGpuUseSubgroupRed    = false;
inline constexpr std::size_t kGpuKvSyncFixedUsX10  = 0;
inline constexpr std::size_t kGpuKvSyncBwGbpsX10   = 0;

} // namespace drex::cfg
#endif

namespace drex::cfg {

// AOT per-dtype CPU policy lookup (nullptr when no compiled v6 profile is present)
inline const CompiledCpuDtypePolicy* compiled_cpu_policy(const char* dtype) noexcept {
    if (!dtype || !kCompiledCpuPolicies) return nullptr;
    for (std::size_t i = 0; i < kCompiledCpuPolicyCount; ++i) {
        if (std::strcmp(kCompiledCpuPolicies[i].dtype, dtype) == 0) return &kCompiledCpuPolicies[i];
    }
    return nullptr;
}

inline const char* machine_tier_name(MachineTier t) noexcept {
    switch (t) {
        case MachineTier::LowEnd:        return "low_end";
        case MachineTier::HighEndServer: return "high_end_server";
        default:                         return "mid_range";
    }
}

inline std::string compiled_config_json() {
    auto dec1 = [](std::size_t x10) {
        return std::to_string(x10 / 10) + "." + std::to_string(x10 % 10);
    };
    auto dec2 = [](std::size_t x100) {
        std::size_t rem = x100 % 100;
        return std::to_string(x100 / 100) + "." + (rem < 10 ? "0" : "") + std::to_string(rem);
    };
    std::string j = "{";
    j += "\"compiled_profile\":" + std::string(kHasCompiledProfile ? "true" : "false") + ",";
    j += "\"mr\":" + std::to_string(kMr) + ",";
    j += "\"nr\":" + std::to_string(kNr) + ",";
    j += "\"gemv_nr\":" + std::to_string(kGemvNr) + ",";
    j += "\"unroll\":" + std::to_string(kUnroll) + ",";
    j += "\"prefetch_bytes\":" + std::to_string(kPrefetchBytes) + ",";
    j += "\"mc\":" + std::to_string(kMc) + ",";
    j += "\"nc\":" + std::to_string(kNc) + ",";
    j += "\"kc\":" + std::to_string(kKc) + ",";
    j += "\"pack_b\":" + std::string(kPackB ? "true" : "false") + ",";
    j += "\"pack_vnni\":" + std::string(kPackVnni ? "true" : "false") + ",";
    j += "\"no_sleep\":" + std::string(kNoSleep ? "true" : "false") + ",";
    j += "\"numa_aware\":" + std::string(kNumaAware ? "true" : "false") + ",";
    j += "\"numa_nodes\":" + std::to_string(kNumaNodes) + ",";
    j += "\"threads\":" + std::to_string(kThreads) + ",";
    j += "\"pe_ratio_pct\":" + std::to_string(kPeRatioPct) + ",";
    j += "\"is_amd\":" + std::string(kIsAmd ? "true" : "false") + ",";
    j += "\"amd_zen_gen\":" + std::to_string(kAmdZenGen) + ",";
    j += "\"dtype\":\"" + std::string(kTargetDtypeName) + "\",";
    j += "\"batch_size\":" + std::to_string(kDefaultBatchSize) + ",";
    j += "\"isa\":\"" + std::string(kCompiledIsaName) + "\",";
    j += "\"has_sve\":" + std::string(kHasSve ? "true" : "false") + ",";
    j += "\"has_sve2\":" + std::string(kHasSve2 ? "true" : "false") + ",";
    j += "\"sve_vl_bits\":" + std::to_string(kSveVlBits) + ",";
    j += "\"peak_gflops\":" + dec1(kPeakGflopsX10) + ",";
    j += "\"vnni_peak_gflops\":" + dec1(kVnniPeakGflopsX10) + ",";
    j += "\"mem_bw_gbps\":" + dec1(kMemBwGbpsX10) + ",";
    j += "\"ridge_ai_bf16\":" + dec2(kRidgeAiBf16X100) + ",";
    j += "\"ridge_ai_q8\":" + dec2(kRidgeAiQ8X100) + ",";
    j += "\"ridge_batch_bf16\":" + std::to_string(kRidgeBatchBf16) + ",";
    j += "\"ridge_batch_q8\":" + std::to_string(kRidgeBatchQ8) + ",";
    j += "\"machine_tier\":\"" + std::string(kMachineTierName) + "\",";
    j += "\"gpu_resident_preferred\":" + std::string(kGpuResidentPreferred ? "true" : "false") + ",";
    j += "\"preferred_gpu_backend\":\"" + std::string(kPreferredGpuBackendName) + "\",";
    j += "\"gpu_vram_mb\":" + std::to_string(kGpuVramMb) + ",";
    j += "\"decode_optimal_mask\":" + std::to_string(kDecodeOptimalMask) + ",";
    j += "\"prefill_optimal_mask\":" + std::to_string(kPrefillOptimalMask) + ",";
    j += "\"compiled_v6\":" + std::string(kHasCompiledV6 ? "true" : "false") + ",";
    j += "\"cpu_tile_bc\":" + std::to_string(kCpuTileBc) + ",";
    j += "\"cpu_prefill_tile_bc\":" + std::to_string(kCpuPrefillTileBc) + ",";
    j += "\"gemv_grain_rows\":" + std::to_string(kGemvGrainRows) + ",";
    j += "\"split_kv_min_len\":" + std::to_string(kSplitKvMinLen) + ",";
    j += "\"steal_subchunks\":" + std::to_string(kStealSubchunks) + ",";
    j += "\"compiled_dtype_policies\":" + std::to_string(kCompiledCpuPolicyCount);
    j += "}";
    return j;
}

} // namespace drex::cfg
