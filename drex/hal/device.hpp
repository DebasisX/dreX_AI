#pragma once

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <array>
#include <sstream>
#include <string>
#include <vector>

#include "drex/common/weight_format.hpp"

namespace drex {

// Per-dtype accelerator kernel policy (drex_probe Stage 4)
struct GpuDtypeKernelPolicy {
    bool        tuned            = false;
    std::string best_backend     = "";       // backend_kind_name() of fastest API for this dtype ("" = global primary)
    std::string prefill_variant  = "";       // e.g. "dp4a", "fp16", "fp32", "tile64x64", "tile32x64", "tile64x128", "wmma"
    std::string decode_variant   = "";       // e.g. "gemv1row", "gemv4row", "gemv8row", "splitk"
    std::size_t gemv_max_m       = 4;        // largest M still served by the GEMV path {1, 2, 4, 8}
    std::size_t gemv_split_k     = 1;        // split-K factor for decode GEMV {1, 2, 4, 8}
    bool        use_image2d      = false;
    bool        use_subgroup_red = false;
};

} // namespace drex

namespace drex::hal {

// ============================================================================
// DREX v4.0 Hardware Abstraction Layer (HAL) — Device & Accelerator Taxonomy
// Zero external SDK dependencies; all GPU/NPU backends load via dlopen/LoadLibrary.
// ============================================================================

enum class DeviceClass : std::uint8_t {
    CPU = 0,
    GPU = 1,
    NPU = 2,
};

enum class BackendKind : std::uint8_t {
    CPU        = 0,
    OpenCL     = 1, // Adreno 830, Mali, Intel Arc, AMD/NVIDIA OpenCL
    CUDA       = 2, // NVIDIA Driver API + NVRTC
    Vulkan     = 3, // Cross-platform Vulkan Compute
    Metal      = 4, // Apple Silicon
    QnnHtp     = 5, // Qualcomm Hexagon HTP NPU (Snapdragon 8 Elite v79 / 8 Gen3 v75)
    DirectML   = 6, // Windows Copilot+ NPU / GPU
    OpenVino   = 7, // Intel Core Ultra NPU / Data Center GPU Max
    Hailo      = 8, // Hailo-8 / Hailo-8L / Hailo-10H NPU (Raspberry Pi AI HAT+ & PCIe)
    ROCm       = 9, // AMD HIP + hipRTC + rocBLAS (MI250X / MI300X / MI325X / RDNA3-4)
};

enum class MemoryDomain : std::uint8_t {
    HostRAM         = 0, // Standard CPU host RAM
    DeviceLocalVRAM = 1, // Discrete PCIe GPU VRAM (separate address space)
    UnifiedZeroCopy = 2, // UMA shared physical RAM (Android AHardwareBuffer/ION, Apple Metal Shared)
    NpuTcm          = 3, // On-chip NPU SRAM / Qualcomm VTCM
};

inline const char* device_class_name(DeviceClass c) noexcept {
    switch (c) {
        case DeviceClass::CPU: return "cpu";
        case DeviceClass::GPU: return "gpu";
        case DeviceClass::NPU: return "npu";
        default:               return "unknown";
    }
}

inline const char* backend_kind_name(BackendKind k) noexcept {
    switch (k) {
        case BackendKind::CPU:      return "cpu";
        case BackendKind::OpenCL:   return "opencl";
        case BackendKind::CUDA:     return "cuda";
        case BackendKind::Vulkan:   return "vulkan";
        case BackendKind::Metal:    return "metal";
        case BackendKind::QnnHtp:   return "qnn_htp";
        case BackendKind::DirectML: return "directml";
        case BackendKind::OpenVino: return "openvino";
        case BackendKind::Hailo:    return "hailo";
        case BackendKind::ROCm:     return "rocm";
        default:                    return "unknown";
    }
}

// Case-insensitive match of a persisted backend name ("opencl", "OpenCL", ...) against a kind
inline bool backend_name_matches(const std::string& s, BackendKind k) noexcept {
    const char* n = backend_kind_name(k);
    std::size_t i = 0;
    for (; i < s.size() && n[i] != '\0'; ++i) {
        char c = s[i];
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        if (c != n[i]) return false;
    }
    return i == s.size() && n[i] == '\0';
}

inline BackendKind parse_backend_kind(const std::string& s) noexcept {
    if (s == "opencl")   return BackendKind::OpenCL;
    if (s == "cuda")     return BackendKind::CUDA;
    if (s == "vulkan")   return BackendKind::Vulkan;
    if (s == "metal")    return BackendKind::Metal;
    if (s == "qnn_htp")  return BackendKind::QnnHtp;
    if (s == "directml") return BackendKind::DirectML;
    if (s == "openvino") return BackendKind::OpenVino;
    if (s == "hailo")    return BackendKind::Hailo;
    if (s == "rocm" || s == "hip") return BackendKind::ROCm;
    return BackendKind::CPU;
}

inline const char* memory_domain_name(MemoryDomain m) noexcept {
    switch (m) {
        case MemoryDomain::HostRAM:         return "host_ram";
        case MemoryDomain::DeviceLocalVRAM: return "device_vram";
        case MemoryDomain::UnifiedZeroCopy: return "uma_zero_copy";
        case MemoryDomain::NpuTcm:          return "npu_tcm";
        default:                            return "unknown";
    }
}

// Bitmask helpers for subset S subseteq {CPU, GPU, NPU} (values 1..7)
inline constexpr std::uint8_t kMaskCPU = 1u << 0;
inline constexpr std::uint8_t kMaskGPU = 1u << 1;
inline constexpr std::uint8_t kMaskNPU = 1u << 2;
inline constexpr std::uint8_t kMaskAll = kMaskCPU | kMaskGPU | kMaskNPU;

inline std::string hw_mask_name(std::uint8_t mask) {
    mask &= kMaskAll;
    if (mask == 0) mask = kMaskCPU;
    if (mask == kMaskAll) return "all";
    std::string out;
    auto add = [&](const char* s) {
        if (!out.empty()) out += '+';
        out += s;
    };
    if (mask & kMaskCPU) add("cpu");
    if (mask & kMaskGPU) add("gpu");
    if (mask & kMaskNPU) add("npu");
    return out;
}

inline std::uint8_t parse_hw_mask(const std::string& spec) {
    if (spec.empty()) return kMaskAll;
    std::string low = spec;
    for (char& c : low) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (c == ',' || c == '|' || c == ' ') c = '+';
    }
    if (low == "all" || low == "auto") return kMaskAll;
    std::uint8_t mask = 0;
    std::stringstream ss(low);
    std::string tok;
    while (std::getline(ss, tok, '+')) {
        if (tok.empty()) continue;
        if (tok == "all" || tok == "auto") return kMaskAll;
        if (tok == "cpu") mask |= kMaskCPU;
        else if (tok == "gpu" || tok == "cuda" || tok == "rocm" || tok == "hip" || tok == "vulkan" || tok == "opencl" || tok == "metal") mask |= kMaskGPU;
        else if (tok == "npu" || tok == "qnn" || tok == "hailo" || tok == "directml" || tok == "openvino") mask |= kMaskNPU;
    }
    return mask != 0 ? mask : kMaskCPU;
}

struct AcceleratorCaps {
    DeviceClass  device_class  = DeviceClass::CPU;
    BackendKind  backend       = BackendKind::CPU;
    MemoryDomain memory_domain = MemoryDomain::HostRAM;

    std::uint32_t device_index = 0;
    std::string   name         = "Unknown";
    std::string   vendor       = "Unknown";
    std::string   driver_ver   = "";

    bool available             = false;
    bool is_uma                = false;
    bool supports_zero_copy    = false;
    bool supports_fp16         = false;
    bool supports_bf16         = false;
    bool supports_int8_dp4a    = false;
    bool supports_int4         = false;
    bool supports_image2d      = false; // Adreno texture-cache weight streaming
    bool supports_subgroups    = false;
    bool supports_tensor_cores = false;
    bool supports_graph_exec   = false; // CUDA Graphs / QNN Context Binary
    bool supports_p2p          = false; // NVLink / XGMI peer-to-peer memory access

    std::uint32_t compute_units       = 0;
    std::uint32_t max_clock_mhz       = 0;
    std::uint32_t warp_or_subgroup    = 32;
    std::size_t   global_mem_mb       = 0;
    std::size_t   local_sram_kb       = 0; // Shared mem / GPU local mem / NPU VTCM
    std::size_t   max_workgroup_size  = 256;
};

// Priority tier for selecting the primary DeviceClass::GPU backend:
//   4: NVIDIA CUDA (native cuBLAS/NVRTC + CUDA Graphs + IResidentTransformer)
//   3: AMD ROCm/HIP (native rocBLAS/hipRTC + IResidentTransformer)
//   2: Discrete GPU via native compute API (OpenCL / Vulkan / Metal on dedicated VRAM)
//   1: Integrated UMA GPU via native compute API (OpenCL / Vulkan / Metal; supports IResidentTransformer)
//   0: Per-op graph wrappers (OpenVINO / DirectML on GPU; lack IResidentTransformer & compile per-shape)
inline int gpu_backend_tier(const AcceleratorCaps& caps) noexcept {
    if (caps.backend == BackendKind::CUDA) return 4;
    if (caps.backend == BackendKind::ROCm) return 3;
    if (caps.backend == BackendKind::OpenVino || caps.backend == BackendKind::DirectML) return 0;
    return !caps.is_uma ? 2 : 1;
}

// Measured & autotuned per-accelerator performance metrics (persisted in drex_hw_profile.json v4)
struct AcceleratorProfile {
    AcceleratorCaps caps;

    // Measured latency & interconnect metrics
    double launch_latency_us   = 0.5;   // Empty kernel / graph dispatch round-trip (us)
    double sync_latency_us     = 0.5;   // Host-device synchronization overhead (us)
    double cache_flush_us      = 0.0;   // UMA cache clean/invalidate overhead (us)
    double h2d_bw_gbps         = 0.0;   // Host -> Device transfer bandwidth (GB/s; 0 if UMA zero-copy)
    double d2h_bw_gbps         = 0.0;   // Device -> Host transfer bandwidth (GB/s; 0 if UMA zero-copy)

    // Measured isolated compute & memory ceilings
    double peak_fp32_gflops    = 0.0;
    double peak_fp16_gflops    = 0.0;
    double peak_bf16_gflops    = 0.0;
    double peak_int8_gops      = 0.0;
    double peak_int4_gops      = 0.0;
    double mem_bw_gbps         = 0.0;   // Isolated cold-DRAM / VRAM bandwidth (GB/s)
    double thermal_derate      = 1.0;   // Sustained / Burst throughput ratio (0.4 .. 1.0)

    // Autotuned kernel parameters (baked into drex_compiled_accel_config.hpp)
    std::size_t tile_m         = 32;
    std::size_t tile_n         = 64;
    std::size_t tile_k         = 32;
    std::size_t wg_x           = 16;
    std::size_t wg_y           = 16;
    std::size_t gemv_split_k   = 4;
    std::size_t gemv_rows_wg   = 4;
    std::size_t npu_chunk_m    = 128;   // Fixed-shape NPU prefill chunk length
    bool        use_image2d    = false; // True if Adreno image2d_t beat global buffer

    // Derived roofline ridge points (FLOP/byte)
    double ridge_ai_fp16       = 16.0;
    double ridge_ai_q8         = 32.0;
    double ridge_ai_q4         = 64.0;

    // Schema v6: measured deep-profile metrics (0 = unmeasured -> analytical fallback)
    std::size_t gpu_prefill_chunk_tok   = 0;    // best resident prefill chunk length (tokens)
    double      kv_export_bw_gbps       = 0.0;  // device -> host KV-cache export bandwidth
    double      kv_export_fixed_us      = 0.0;  // fixed latency of one KV export (map + sync)
    double      sustained_thermal_derate = 0.0; // sustained/burst ratio over the long thermal window
    double      p2p_bw_gbps             = 0.0;  // peer-to-peer bandwidth to the next GPU (multi-GPU)
    double      npu_compile_latency_ms  = 0.0;  // graph compile / context-binary load time per shape
    std::size_t npu_min_m               = 0;    // smallest M where the NPU beats the CPU (0 = unmeasured)
    std::size_t gemv_max_m              = 4;    // GEMV -> GEMM crossover (largest M served by GEMV shaders)
    bool        use_subgroup_red        = false;// subgroup reductions beat shared-memory reductions
    double      flash_attn_gflops_hd64  = 0.0;  // measured FlashAttention-2 throughput per head_dim
    double      flash_attn_gflops_hd128 = 0.0;
    double      flash_attn_gflops_hd256 = 0.0;
    bool        deep_profiled           = false;// true when profile_device_deep() populated the fields above

    // Effective thermal derate: prefer the long-window sustained measurement when available
    double effective_derate() const noexcept {
        const double d = sustained_thermal_derate > 0.0 ? sustained_thermal_derate : thermal_derate;
        return d < 0.4 ? 0.4 : (d > 1.0 ? 1.0 : d);
    }
};

// Measured concurrent contention entry for active device subset mask (1..7)
struct ContentionEntry {
    std::uint8_t subset_mask      = 0; // Bitmask of kMaskCPU | kMaskGPU | kMaskNPU
    double cpu_eff_gflops         = 0.0;
    double gpu_eff_gflops         = 0.0;
    double npu_eff_gflops         = 0.0;
    double cpu_eff_bw_gbps        = 0.0;
    double gpu_eff_bw_gbps        = 0.0;
    double npu_eff_bw_gbps        = 0.0;
    double aggregate_gflops       = 0.0;
    double aggregate_bw_gbps      = 0.0;
    bool   quantized              = false; // true: Q4_0/Q8_0 (DP4A + VNNI) workload; false: dense BF16/FP16
};

// ============================================================================
// Schema v6: tuned per-backend configuration pushed into a backend at runtime by
// IComputeBackend::apply_tuned_profile() so probed shader / kernel choices persist
// across processes (instead of resetting to compiled-in defaults).
// ============================================================================
struct TunedAccelConfig {
    AcceleratorProfile profile;                                       // measured tiles / wg / image2d / chunk_m ...
    std::array<GpuDtypeKernelPolicy, kNumWeightFormats> dtype{};     // indexed by WeightFormat
    bool has_profile = false;

    const GpuDtypeKernelPolicy& policy(WeightFormat f) const noexcept {
        return dtype[static_cast<std::size_t>(f) < kNumWeightFormats ? static_cast<std::size_t>(f) : 0];
    }
    GpuDtypeKernelPolicy& policy(WeightFormat f) noexcept {
        return dtype[static_cast<std::size_t>(f) < kNumWeightFormats ? static_cast<std::size_t>(f) : 0];
    }
};

// Options for the deep accelerator autotuner (drex_probe Stage 4)
struct DeepProfileOptions {
    bool   quick            = false;
    bool   exhaustive       = false;
    bool   thermal          = true;
    double thermal_seconds  = 2.0;          // sustained window (5 s with --exhaustive)
    std::vector<WeightFormat> dtypes;       // empty = backend's natively supported dtypes
};

} // namespace drex::hal
