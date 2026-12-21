#pragma once

#include "drex/profiler/compiled_config.hpp"
#include "drex/profiler/hw_profile.hpp"
#include "drex/kernels/cpu/quant_weights.hpp"
#include "drex/hal/device.hpp"
#include "drex/planner/online_calibrator.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace drex::hal {

// ============================================================================
// Capacity-Tiered Model Placement Plan (GPU -> NPU -> CPU Roofline Cascade)
//
// Fills Tier 1 (fastest GPU VRAM) completely before spilling overflow layers
// to Tier 2 (NPU), and finally Tier 3 (CPU). Eliminates per-op host syncs when
// layers run natively resident on the accelerator.
// ============================================================================
enum class PlacementMode : std::uint8_t {
    CpuOnly             = 0,
    GpuResidentFull     = 1,
    TieredGpuNpuCpu     = 2,
    GpuPrefillCpuDecode = 3,
    NpuResidentFull     = 4,
};

inline bool is_cpu_packed_format(WeightFormat fmt) noexcept {
    return fmt == WeightFormat::Q8_VNNI4   || fmt == WeightFormat::Q4_VNNI4   ||
           fmt == WeightFormat::BF16_VNNI2 || fmt == WeightFormat::BF16_PACKED ||
           fmt == WeightFormat::F32_PACKED;
}

inline std::size_t weight_slice_bytes(const QuantLinearWeight& W, std::size_t row_count) noexcept {
    if (W.format == WeightFormat::BF16) return row_count * W.cols * sizeof(bf16);
    if (W.format == WeightFormat::F32)  return row_count * W.cols * sizeof(float);
    return row_count * W.row_bytes();
}

struct ModelMemoryFootprint {
    std::vector<std::size_t> layer_weight_bytes;
    std::size_t kv_bytes_per_layer         = 0;
    std::size_t lm_head_bytes              = 0;
    std::size_t activation_workspace_bytes = 0;
    std::size_t hidden_size                = 0;
    std::size_t intermediate_size          = 0;
    std::size_t vocab_size                 = 0;
    std::size_t max_seq_len                = 0;
    std::size_t head_dim                   = 0;   // 0 = unknown (attention throughput interpolated at hd=128)
    std::size_t num_heads                  = 0;
    WeightFormat primary_weight_fmt        = WeightFormat::BF16;
    bool        all_layers_gpu_supported   = true;
    bool        lm_head_gpu_supported      = true;
};

struct ModelPlacementPlan {
    PlacementMode mode                 = PlacementMode::CpuOnly;
    std::size_t   num_layers           = 0;
    std::size_t   gpu_layers           = 0;
    std::size_t   npu_layers           = 0;
    std::size_t   cpu_layers           = 0;
    std::size_t   prefill_gpu_min_seq  = 0;
    bool          lm_head_on_gpu       = false;
    std::size_t   gpu_budget_bytes     = 0;
    std::size_t   gpu_used_bytes       = 0;
    std::size_t   npu_budget_bytes     = 0;
    std::size_t   npu_used_bytes       = 0;
    double        predicted_decode_ms  = 0.0;
    double        predicted_prefill_ms = 0.0;
    BackendKind   gpu_backend          = BackendKind::CPU;
    BackendKind   npu_backend          = BackendKind::CPU;

    // GpuPrefillCpuDecode cost model terms (us), kept so the online calibrator can re-solve
    // the GPU-prefill crossover live: T_gpu(M) = c + M*s_gpu + M^2*a_gpu vs T_cpu(M) = M*s_cpu + M^2*a_cpu
    double        prefill_c_gpu_us     = 0.0;
    double        prefill_s_cpu_us     = 0.0;
    double        prefill_s_gpu_us     = 0.0;
    double        prefill_a_cpu_us     = 0.0;
    double        prefill_a_gpu_us     = 0.0;
    double        prefill_kv_fixed_us  = 0.0;  // part of c_gpu: one GPU -> host KV export
    double        prefill_kv_us_per_tok = 0.0; // part of s_gpu: exported KV bytes per token
};

// ============================================================================
// HeterogeneousOpPlan — Exact per-device N-row sharding & execution plan
// produced by the O(1) Transfer-Aware Roofline Makespan Solver.
// ============================================================================
struct GpuDeviceSlice {
    BackendKind   backend      = BackendKind::CPU;
    std::uint32_t device_index = 0;
    std::size_t   row_begin    = 0;
    std::size_t   row_count    = 0;
    double        alpha        = 0.0;
};

struct HeterogeneousOpPlan {
    std::uint8_t active_mask   = kMaskCPU; // Bitmask of active devices in S
    bool         compute_bound = false;

    // Disjoint N-row ranges: [row_begin, row_begin + row_count)
    std::size_t  cpu_begin     = 0;
    std::size_t  cpu_rows      = 0;
    std::size_t  gpu_begin     = 0;
    std::size_t  gpu_rows      = 0;
    std::size_t  npu_begin     = 0;
    std::size_t  npu_rows      = 0;

    // Multi-GPU Tensor-Parallel sub-ranges (subset of [gpu_begin .. gpu_begin + gpu_rows))
    std::vector<GpuDeviceSlice> gpu_slices;

    // Fractional split ratios (sum to 1.0)
    double       alpha_cpu     = 1.0;
    double       alpha_gpu     = 0.0;
    double       alpha_npu     = 0.0;

    // Per-device predicted finish time (us) and roofline regime, for closed-loop calibration
    std::array<double, 3> dev_pred_us{0.0, 0.0, 0.0};
    std::array<bool, 3>   dev_compute_bound{false, false, false};

    // Predicted makespan & CPU-only baseline (microseconds) for telemetry & adaptation
    double       predicted_us  = 0.0;
    double       cpu_only_us   = 0.0;
    double       speedup_est   = 1.0;

    BackendKind  gpu_backend   = BackendKind::CPU;
    BackendKind  npu_backend   = BackendKind::CPU;

    bool uses_gpu() const noexcept { return gpu_rows > 0 && (active_mask & kMaskGPU) != 0; }
    bool uses_npu() const noexcept { return npu_rows > 0 && (active_mask & kMaskNPU) != 0; }
    bool uses_cpu() const noexcept { return cpu_rows > 0 && (active_mask & kMaskCPU) != 0; }
};

// ============================================================================
// HeterogeneousPlanner — Transfer-Aware Multi-Device Roofline Solver
//
// Evaluates all 7 non-empty subsets S subseteq {CPU, GPU, NPU}:
//   T_d(alpha_d, S) = c_d + alpha_d * N * s_d
// where:
//   c_d = L_launch + L_sync + T_H2D(M, K)                  [fixed overhead, us]
//   s_d = max(2*M*K / P_eff(fmt, S), W_row / BW_eff(S))
//         + M * sizeof(out) / BW_D2H                       [per-row slope, us/row]
//
// Solves min_{alpha_d} max_{d in S} T_d(alpha_d, S) in O(1) closed form and
// selects the subset S* with minimum predicted makespan.
// Guarantees zero offload penalty on small tasks where CPU alone is faster!
// ============================================================================
class HeterogeneousPlanner {
public:
    explicit HeterogeneousPlanner(const HardwareProfile& hw) noexcept {
        configure(hw);
    }

    const HardwareProfile& hw() const noexcept { return hw_; }

    // ------------------------------------------------------------------------
    // Workload-specific end-to-end accelerator score (higher = better).
    //
    // Predicts the wall time of a reference workload for weights of `fmt`:
    //   decode : stream 1 GiB of weights once                (measured per-dtype GB/s)
    //   prefill: 512 tokens over the same weights            (measured per-dtype GF/s)
    //   attn   : 512^2 causal attention at the model head_dim (measured FA-2 GF/s)
    // Per-dtype numbers measured by drex_probe stage 4 are used when they were taken
    // on this backend; otherwise the device's measured peaks for the format's math
    // path (INT4 / INT8 / FP16 / FP32) and its sustained thermal derate.
    // ------------------------------------------------------------------------
    static double gpu_workload_score(const AcceleratorProfile& ap, const HardwareProfile& hw,
                                     WeightFormat fmt, std::size_t head_dim) noexcept {
        const double derate = ap.effective_derate();
        double bw = std::max(1.0, ap.mem_bw_gbps) * derate;
        double gf = std::max({1.0, ap.peak_fp16_gflops, ap.peak_bf16_gflops, ap.peak_fp32_gflops,
                              is_q4_quant(fmt) ? ap.peak_int4_gops : 0.0,
                              is_int_quant(fmt) ? ap.peak_int8_gops : 0.0}) * derate;
        if (const auto* dr = find_dtype_entry(hw, fmt)) {
            const bool measured_here = dr->gpu.tuned
                ? backend_name_matches(dr->gpu.best_backend, ap.caps.backend)
                : false;
            if (measured_here) {
                if (dr->gpu_decode_gbps > 0.0)    bw = dr->gpu_decode_gbps;
                if (dr->gpu_prefill_gflops > 0.0) gf = dr->gpu_prefill_gflops;
            }
        }
        double attn_gf = accel_attn_gflops(ap, head_dim);
        if (attn_gf <= 0.0) attn_gf = std::max({1.0, ap.peak_fp16_gflops, ap.peak_bf16_gflops, ap.peak_fp32_gflops}) * derate;
        const double w_bytes = 1024.0 * 1024.0 * 1024.0;
        const double w_elems = w_bytes / std::max(0.25, weight_bytes_per_elem(fmt));
        const double hd      = static_cast<double>(head_dim > 0 ? head_dim : 128);
        // Reference layer count for 1 GiB of weights (~24 layers of a 0.5-1B model)
        const double t_decode  = w_bytes / (bw * 1e9);
        const double t_prefill = (2.0 * w_elems * 512.0) / (gf * 1e9);
        const double t_attn    = (4.0 * 24.0 * 16.0 * hd * 512.0 * 512.0 * 0.5) / (attn_gf * 1e9);
        const double t_fixed   = (ap.launch_latency_us + ap.sync_latency_us) * 1e-6 * 24.0;
        return 1.0 / std::max(1e-9, t_decode + t_prefill + t_attn + t_fixed);
    }

    // Profiled dtype roofline entry used for `fmt` (canonical key + v5 fallbacks), or nullptr
    static const HardwareProfile::DtypeRooflineEntry* dtype_entry_for(const HardwareProfile& hw,
                                                                       WeightFormat fmt) noexcept {
        return find_dtype_entry(hw, fmt);
    }

    // Measured FlashAttention-2 throughput of an accelerator at head_dim (0 = unmeasured)
    static double accel_attn_gflops(const AcceleratorProfile& ap, std::size_t head_dim) noexcept {
        AttentionProfile tmp;
        tmp.gpu_attn_gflops_hd64  = ap.flash_attn_gflops_hd64;
        tmp.gpu_attn_gflops_hd128 = ap.flash_attn_gflops_hd128;
        tmp.gpu_attn_gflops_hd256 = ap.flash_attn_gflops_hd256;
        return tmp.gpu_attn_gflops(head_dim > 0 ? head_dim : 128);
    }

    // True when `a` should be preferred over `b` as the primary GPU for this workload.
    // Both deep-profiled: the measured score decides (the incumbent API keeps a 10 %
    // resident-engine bonus so a model does not thrash between two APIs on one GPU).
    // Otherwise the static tier (CUDA > ROCm > discrete > iGPU > DirectML/OpenVINO) decides,
    // with the score as tie-breaker.
    static bool gpu_better(const AcceleratorProfile& a, const AcceleratorProfile& b, const HardwareProfile& hw,
                           WeightFormat fmt, std::size_t head_dim) noexcept {
        const double sa = gpu_workload_score(a, hw, fmt, head_dim);
        const double sb = gpu_workload_score(b, hw, fmt, head_dim);
        if (a.deep_profiled && b.deep_profiled) return sa > sb * 1.10;
        const int ta = gpu_backend_tier(a.caps), tb = gpu_backend_tier(b.caps);
        if (ta != tb) return ta > tb;
        return sa > sb;
    }

    // Select the best GPU profile for a workload (nullptr when none is available)
    static const AcceleratorProfile* select_gpu(const HardwareProfile& hw, WeightFormat fmt, std::size_t head_dim,
                                                bool (*usable)(const AcceleratorProfile&, void*) = nullptr,
                                                void* ctx = nullptr) noexcept {
        const AcceleratorProfile* best = nullptr;
        const char* key = weight_format_profile_key(fmt);
        const HardwareProfile::DtypeRooflineEntry* dr = key[0] ? hw.find_dtype(key) : nullptr;
        // Probe-chosen per-dtype winner (already includes the resident-engine bonus)
        if (dr && dr->gpu.tuned && !dr->gpu.best_backend.empty()) {
            for (const auto& ap : hw.accelerators) {
                if (!ap.caps.available || ap.caps.device_class != DeviceClass::GPU) continue;
                if (usable && !usable(ap, ctx)) continue;
                if (backend_name_matches(dr->gpu.best_backend, ap.caps.backend)) return &ap;
            }
        }
        for (const auto& ap : hw.accelerators) {
            if (!ap.caps.available || ap.caps.device_class != DeviceClass::GPU) continue;
            if (usable && !usable(ap, ctx)) continue;
            if (!best || gpu_better(ap, *best, hw, fmt, head_dim)) best = &ap;
        }
        return best;
    }

    void configure(const HardwareProfile& hw) noexcept {
        hw_ = hw;
        has_gpu_ = false;
        has_npu_ = false;
        gpu_prof_ = AcceleratorProfile{};
        gpu_profs_.clear();
        npu_prof_ = AcceleratorProfile{};

        // Without a model yet, rank GPUs for the profile's target dtype
        WeightFormat ref_fmt = parse_weight_format(hw_.target_dtype);
        if (ref_fmt == WeightFormat::Empty) ref_fmt = WeightFormat::BF16;
        if (const auto* g = select_gpu(hw_, ref_fmt, 0)) {
            gpu_prof_ = *g;
            has_gpu_  = true;
        }
        for (const auto& ap : hw_.accelerators) {
            if (!ap.caps.available || ap.caps.device_class != DeviceClass::NPU) continue;
            if (!has_npu_ || npu_score(ap) > npu_score(npu_prof_)) {
                npu_prof_ = ap;
                has_npu_  = true;
            }
        }
        rebuild_gpu_group();
        calib_.reset();

        // O(1) VNNI repack crossover per raw format (profiled vnni_pack_min_m, analytic default otherwise)
        vnni_min_m_.fill(0);
        for (WeightFormat f : {WeightFormat::GGUF_Q8_0, WeightFormat::GGUF_Q4_0, WeightFormat::GGUF_Q4_K}) {
            vnni_min_m_[static_cast<std::size_t>(f)] = hw_.cpu_policy(weight_format_profile_key(f)).vnni_pack_min_m;
        }
        // Dense BF16 / F16 -> BF16_VNNI2 GEMM panels pay off from M >= 4 (blocked GEMM path)
        vnni_min_m_[static_cast<std::size_t>(WeightFormat::BF16)] = 4;
        vnni_min_m_[static_cast<std::size_t>(WeightFormat::F16)]  = 4;
    }

    // Re-select the primary GPU for a concrete model workload (format + head_dim).
    // Returns the chosen backend (BackendKind::CPU when no GPU is available).
    BackendKind select_gpu_for_workload(WeightFormat fmt, std::size_t head_dim,
                                        bool (*usable)(const AcceleratorProfile&, void*) = nullptr,
                                        void* ctx = nullptr) noexcept {
        const AcceleratorProfile* g = select_gpu(hw_, fmt, head_dim, usable, ctx);
        if (!g) return has_gpu_ ? gpu_prof_.caps.backend : BackendKind::CPU;
        gpu_prof_ = *g;
        has_gpu_  = true;
        rebuild_gpu_group();
        return gpu_prof_.caps.backend;
    }

    // Use exactly this GPU API for this planner instance (a fixed strategy names its backend).
    // False when the profile has no entry for it; the current choice is then kept.
    bool pin_gpu(BackendKind kind, std::uint32_t device_index) noexcept {
        for (const auto& ap : hw_.accelerators) {
            if (!ap.caps.available || ap.caps.device_class != DeviceClass::GPU) continue;
            if (ap.caps.backend != kind || ap.caps.device_index != device_index) continue;
            gpu_prof_ = ap;
            has_gpu_  = true;
            rebuild_gpu_group();
            return true;
        }
        return false;
    }

    bool has_gpu() const noexcept { return has_gpu_; }
    bool has_npu() const noexcept { return has_npu_; }
    std::size_t gpu_count() const noexcept { return gpu_profs_.size(); }
    const AcceleratorProfile& gpu_profile() const noexcept { return gpu_prof_; }
    const std::vector<AcceleratorProfile>& gpu_profiles() const noexcept { return gpu_profs_; }
    const AcceleratorProfile& npu_profile() const noexcept { return npu_prof_; }

    void set_allowed_mask(std::uint8_t mask) noexcept {
        mask &= kMaskAll;
        allowed_mask_ = (mask == 0) ? kMaskCPU : mask;
    }
    std::uint8_t allowed_mask() const noexcept { return allowed_mask_; }
    bool cpu_allowed() const noexcept { return (allowed_mask_ & kMaskCPU) != 0; }
    bool gpu_allowed() const noexcept { return has_gpu_ && ((allowed_mask_ & kMaskGPU) != 0); }
    bool npu_allowed() const noexcept { return has_npu_ && ((allowed_mask_ & kMaskNPU) != 0); }

    // ------------------------------------------------------------------------
    // Closed-loop runtime feedback (OnlineCalibrator). Separate compute and
    // bandwidth corrections per device; the cost model reads them on every plan.
    // ------------------------------------------------------------------------
    void record_timing(DeviceClass dev, double actual_us, double predicted_us, bool compute_bound) noexcept {
        calib_.record_linear(static_cast<int>(dev), compute_bound, actual_us, predicted_us);
    }
    // Legacy single-scale API: regime unknown -> correct both ceilings
    void record_timing(DeviceClass dev, double actual_us, double predicted_us) noexcept {
        calib_.record_linear(static_cast<int>(dev), true, actual_us, predicted_us);
        calib_.record_linear(static_cast<int>(dev), false, actual_us, predicted_us);
    }
    // Whole-phase feedback (resident GPU prefill vs CPU chunked prefill)
    void record_phase(DeviceClass dev, double actual_us, double predicted_us) noexcept {
        calib_.record(static_cast<int>(dev), OnlineCalibrator::Channel::Phase, actual_us, predicted_us);
    }

    double runtime_scale(DeviceClass dev) const noexcept { return calib_.combined_scale(static_cast<int>(dev)); }
    double compute_scale(DeviceClass dev) const noexcept { return calib_.compute_scale(static_cast<int>(dev)); }
    double bw_scale(DeviceClass dev)      const noexcept { return calib_.bw_scale(static_cast<int>(dev)); }
    const OnlineCalibrator& calibrator() const noexcept { return calib_; }
    OnlineCalibrator& calibrator() noexcept { return calib_; }
    std::string calibration_summary() const { return calib_.summary(); }

    // Predicted phase time (us) of a GpuPrefillCpuDecode prefill of `seq` new tokens after `past`
    // cached ones, on GPU or CPU. Causal attention over the new tokens costs a*(M^2 + 2*M*P).
    // `include_kv_export` = false excludes the deferred GPU -> host KV export (timed separately).
    double predict_prefill_us(const ModelPlacementPlan& p, DeviceClass dev, std::size_t seq,
                              std::size_t past = 0, bool include_kv_export = true) const noexcept {
        const double m  = static_cast<double>(seq);
        const double pp = static_cast<double>(past);
        const double sc = calib_.phase_scale(static_cast<int>(dev));
        const double attn = m * m + 2.0 * m * pp;
        if (dev == DeviceClass::GPU) {
            double c = p.prefill_c_gpu_us, sl = p.prefill_s_gpu_us;
            if (!include_kv_export) {
                c  = std::max(0.0, c - p.prefill_kv_fixed_us);
                sl = std::max(0.0, sl - p.prefill_kv_us_per_tok);
            }
            return (c + m * sl + attn * p.prefill_a_gpu_us) / sc;
        }
        return (m * p.prefill_s_cpu_us + attn * p.prefill_a_cpu_us) / sc;
    }

    // Live GPU-prefill crossover (tokens) under the current phase calibration.
    // Unchanged from the placement plan until either device has phase samples.
    std::size_t adapted_prefill_min_seq(const ModelPlacementPlan& p) const noexcept {
        if (p.mode != PlacementMode::GpuPrefillCpuDecode || p.prefill_s_cpu_us <= 0.0) return p.prefill_gpu_min_seq;
        if (calib_.samples(0, OnlineCalibrator::Channel::Phase) == 0 &&
            calib_.samples(1, OnlineCalibrator::Channel::Phase) == 0) return p.prefill_gpu_min_seq;
        const double sc = calib_.phase_scale(0), sg = calib_.phase_scale(1);
        return OnlineCalibrator::solve_prefill_crossover(
            p.prefill_c_gpu_us / sg, p.prefill_s_cpu_us / sc, p.prefill_s_gpu_us / sg,
            p.prefill_a_cpu_us / sc, p.prefill_a_gpu_us / sg, 1, prefill_seq_cap());
    }

    // Android / OS thermal headroom guard (0.0 = cool, 1.0 = throttling threshold).
    // Above 0.85 the accelerators' throughput is capped so CPU+GPU stay below the hard
    // throttle; dropping back below 0.85 lifts the cap again.
    void set_thermal_headroom(float headroom) noexcept {
        if (headroom < 0.0f) return;
        thermal_headroom_.store(std::clamp(headroom, 0.0f, 1.5f), std::memory_order_relaxed);
        double derate = 1.0;
        if (headroom > 0.85f) {
            derate = std::clamp(1.0 - (static_cast<double>(headroom) - 0.85) * 1.2, 0.45, 1.0);
        }
        calib_.set_thermal_cap(1, derate);
        calib_.set_thermal_cap(2, derate);
    }

    float thermal_headroom() const noexcept {
        return thermal_headroom_.load(std::memory_order_relaxed);
    }

    void reset_telemetry() noexcept {
        total_ops_.store(0, std::memory_order_relaxed);
        gpu_ops_.store(0, std::memory_order_relaxed);
        npu_ops_.store(0, std::memory_order_relaxed);
        total_rows_.store(0, std::memory_order_relaxed);
        gpu_rows_.store(0, std::memory_order_relaxed);
        npu_rows_.store(0, std::memory_order_relaxed);
    }

    void record_dispatch(const HeterogeneousOpPlan& p) const noexcept {
        const std::uint64_t rows = static_cast<std::uint64_t>(p.cpu_rows + p.gpu_rows + p.npu_rows);
        total_ops_.fetch_add(1, std::memory_order_relaxed);
        total_rows_.fetch_add(rows, std::memory_order_relaxed);
        if (p.uses_gpu()) {
            gpu_ops_.fetch_add(1, std::memory_order_relaxed);
            gpu_rows_.fetch_add(static_cast<std::uint64_t>(p.gpu_rows), std::memory_order_relaxed);
        }
        if (p.uses_npu()) {
            npu_ops_.fetch_add(1, std::memory_order_relaxed);
            npu_rows_.fetch_add(static_cast<std::uint64_t>(p.npu_rows), std::memory_order_relaxed);
        }
    }

    std::uint64_t total_ops()  const noexcept { return total_ops_.load(std::memory_order_relaxed); }
    std::uint64_t gpu_ops()    const noexcept { return gpu_ops_.load(std::memory_order_relaxed); }
    std::uint64_t npu_ops()    const noexcept { return npu_ops_.load(std::memory_order_relaxed); }
    std::uint64_t total_rows() const noexcept { return total_rows_.load(std::memory_order_relaxed); }
    std::uint64_t gpu_rows()   const noexcept { return gpu_rows_.load(std::memory_order_relaxed); }
    double gpu_row_pct() const noexcept {
        std::uint64_t tr = total_rows_.load(std::memory_order_relaxed);
        return tr > 0 ? (100.0 * static_cast<double>(gpu_rows_.load(std::memory_order_relaxed)) / static_cast<double>(tr)) : 0.0;
    }

    void record_forward_totals(std::uint64_t linear_ops, std::uint64_t rows) const noexcept {
        total_ops_.fetch_add(linear_ops, std::memory_order_relaxed);
        total_rows_.fetch_add(rows, std::memory_order_relaxed);
    }

    void record_resident_forward(std::uint64_t linear_ops, std::uint64_t rows) const noexcept {
        record_forward_totals(linear_ops, rows);
        gpu_ops_.fetch_add(linear_ops, std::memory_order_relaxed);
        gpu_rows_.fetch_add(rows, std::memory_order_relaxed);
    }

    // Capacity-Tiered Roofline Placement Solver: fill GPU first -> overflow to NPU -> overflow to CPU
    ModelPlacementPlan plan_model_placement(const ModelMemoryFootprint& fp,
                                            std::size_t free_gpu_bytes = 0,
                                            std::size_t free_npu_bytes = 0) const noexcept {
        ModelPlacementPlan plan;
        const std::size_t L = fp.layer_weight_bytes.size();
        plan.num_layers = L;
        plan.cpu_layers = L;

        if (L == 0 || !fp.all_layers_gpu_supported) return plan;

        const bool use_gpu_hw = gpu_allowed();
        const bool use_npu_hw = npu_allowed();
        const bool use_cpu_hw = cpu_allowed();

        const double cpu_bw_raw = std::max(1.0, hw_.mem_bw_gbps);
        const double cpu_gf_raw = std::max(1.0, std::max(hw_.peak_gflops, hw_.vnni_peak_gflops));
        const auto*  dr_fmt     = find_dtype_roofline(fp.primary_weight_fmt);

        // Include packed CPU VNNI roofline if pack_vnni is active for this format
        double cpu_prefill_gf = cpu_gf_raw;
        double cpu_decode_bw  = cpu_bw_raw;
        if (dr_fmt) {
            if (dr_fmt->cpu_prefill_gflops > 0.0) cpu_prefill_gf = std::max(hw_.peak_gflops, dr_fmt->cpu_prefill_gflops);
            if (dr_fmt->cpu_decode_gbps > 0.0)    cpu_decode_bw  = std::max(cpu_bw_raw * 0.5, dr_fmt->cpu_decode_gbps);
        }
        if (hw_.pack_vnni) {
            const char* vnni_key = nullptr;
            if (is_q4_quant(fp.primary_weight_fmt)) vnni_key = "q4_vnni4";
            else if (fp.primary_weight_fmt == WeightFormat::GGUF_Q8_0) vnni_key = "q8_vnni4";
            else if (fp.primary_weight_fmt == WeightFormat::BF16 || fp.primary_weight_fmt == WeightFormat::F16) vnni_key = "bf16_vnni2";
            if (vnni_key) {
                for (const auto& dr : hw_.dtype_rooflines) {
                    if (dr.dtype == vnni_key) {
                        if (dr.cpu_prefill_gflops > 0.0) cpu_prefill_gf = std::max(cpu_prefill_gf, dr.cpu_prefill_gflops);
                        if (dr.cpu_decode_gbps > 0.0 && cpu_packs_vnni(fp.primary_weight_fmt, 1)) {
                            const double raw_bpe = std::max(0.25, weight_bytes_per_elem(fp.primary_weight_fmt));
                            const double pk_bpe  = std::max(raw_bpe, dr.bytes_per_elem);
                            cpu_decode_bw = std::max(cpu_decode_bw, dr.cpu_decode_gbps * (raw_bpe / pk_bpe));
                        }
                        break;
                    }
                }
            }
        }

        std::size_t total_layer_bytes = 0;
        for (std::size_t b : fp.layer_weight_bytes) total_layer_bytes += b;
        const std::size_t total_model_bytes = fp.lm_head_bytes + total_layer_bytes;

        const double gpu_derate = use_gpu_hw ? std::clamp(gpu_prof_.thermal_derate, 0.4, 1.0) : 1.0;
        const double gpu_bw = use_gpu_hw ? std::max(1.0, gpu_prof_.mem_bw_gbps * gpu_derate) : 0.0;
        double gpu_gf = use_gpu_hw
            ? std::max({1.0, gpu_prof_.peak_fp16_gflops, gpu_prof_.peak_bf16_gflops, gpu_prof_.peak_fp32_gflops,
                        is_q4_quant(fp.primary_weight_fmt) ? gpu_prof_.peak_int4_gops : 0.0,
                        is_int_quant(fp.primary_weight_fmt) ? gpu_prof_.peak_int8_gops : 0.0})
            : 0.0;
        double gpu_dec_eff_bw = gpu_bw;
        const bool dtype_measured_on_gpu = use_gpu_hw && dr_fmt && dr_fmt->gpu.tuned &&
            backend_name_matches(dr_fmt->gpu.best_backend, gpu_prof_.caps.backend);
        if (use_gpu_hw && dr_fmt) {
            // Measured per-dtype ceiling on this backend replaces the theoretical peak outright
            if (dtype_measured_on_gpu && dr_fmt->gpu_prefill_gflops > 0.0) gpu_gf = dr_fmt->gpu_prefill_gflops * gpu_derate;
            else if (dr_fmt->gpu_prefill_gflops > 0.0) gpu_gf = std::max(gpu_gf, dr_fmt->gpu_prefill_gflops);
            if (dr_fmt->gpu_decode_gbps > 0.0)    gpu_dec_eff_bw = std::min(gpu_bw, std::max(gpu_bw * 0.5, dr_fmt->gpu_decode_gbps));
        }

        const bool gpu_wins_decode  = use_gpu_hw && (!use_cpu_hw || (gpu_dec_eff_bw > cpu_decode_bw * 1.08));
        // Attention throughput: measured FlashAttention-2 GF/s at the model's head_dim
        // (drex_probe stage 3 / 4); the GEMM peak is only a proxy for unprobed hosts.
        const std::size_t hd = fp.head_dim > 0 ? fp.head_dim : 128;
        double gpu_attn_meas = use_gpu_hw ? accel_attn_gflops(gpu_prof_, hd) : 0.0;
        if (use_gpu_hw && gpu_attn_meas <= 0.0) gpu_attn_meas = hw_.attention.gpu_attn_gflops(hd);
        const double cpu_attn_meas = hw_.attention.cpu_attn_gflops(hd);
        const double gpu_attn_gf  = use_gpu_hw
            ? (gpu_attn_meas > 0.0
                   ? gpu_attn_meas * gpu_derate
                   : std::max({1.0, gpu_prof_.peak_fp16_gflops, gpu_prof_.peak_bf16_gflops, gpu_prof_.peak_fp32_gflops}) * gpu_derate)
            : 0.0;
        const double cpu_attn_gf  = cpu_attn_meas > 0.0 ? cpu_attn_meas : std::max(1.0, hw_.peak_gflops);
        const bool   attn_measured = cpu_attn_meas > 0.0 && gpu_attn_meas > 0.0;
        const double bpe_model    = std::max(0.25, weight_bytes_per_elem(fp.primary_weight_fmt));
        const double lin_flops_per_tok = 2.0 * (static_cast<double>(total_layer_bytes) / bpe_model);
        const double attn_flops_per_tok2 = 2.0 * static_cast<double>(L) * static_cast<double>(fp.hidden_size);
        const double m_ref = static_cast<double>(
            std::min<std::size_t>(std::max<std::size_t>(fp.max_seq_len, 512), 2048));
        const double t_cpu_ref = (lin_flops_per_tok * m_ref) / cpu_prefill_gf
                               + (attn_flops_per_tok2 * m_ref * m_ref) / cpu_attn_gf;
        const double t_gpu_ref = (gpu_gf > 0.0 && gpu_attn_gf > 0.0)
            ? ((lin_flops_per_tok * m_ref) / gpu_gf + (attn_flops_per_tok2 * m_ref * m_ref) / gpu_attn_gf)
            : 1e30;
        const bool gpu_wins_prefill = use_gpu_hw &&
            (!use_cpu_hw || (gpu_gf > cpu_prefill_gf * 1.05) || (t_gpu_ref < t_cpu_ref * 0.98));
        const bool gpu_faster_than_cpu = use_gpu_hw && (!use_cpu_hw || gpu_wins_decode || gpu_wins_prefill);

        const double npu_bw = use_npu_hw ? std::max(1.0, npu_prof_.mem_bw_gbps) : 0.0;
        const double npu_gf = use_npu_hw ? std::max({1.0, npu_prof_.peak_int8_gops, npu_prof_.peak_fp16_gflops}) : 0.0;
        const bool npu_faster_than_cpu = use_npu_hw && (!use_cpu_hw || (npu_bw > cpu_decode_bw * 1.15) || (npu_gf > cpu_prefill_gf * 1.15));

        if (!gpu_faster_than_cpu && !npu_faster_than_cpu) {
            plan.predicted_decode_ms  = (static_cast<double>(total_model_bytes) / (cpu_bw_raw * 1e9)) * 1e3;
            plan.predicted_prefill_ms = plan.predicted_decode_ms;
            return plan;
        }

        if (use_gpu_hw) {
            plan.gpu_backend = gpu_prof_.caps.backend;
            std::size_t total_mb = 0;
            for (const auto& gp : gpu_profs_) total_mb += gp.caps.global_mem_mb;
            const std::size_t cap_bytes = (total_mb > 0 ? total_mb : gpu_prof_.caps.global_mem_mb) * 1024ull * 1024ull;
            plan.gpu_budget_bytes = (free_gpu_bytes > 0 && gpu_profs_.size() <= 1)
                ? (free_gpu_bytes * 85ull) / 100ull
                : (cap_bytes * 80ull) / 100ull;
        }
        if (use_npu_hw) {
            plan.npu_backend = npu_prof_.caps.backend;
            const std::size_t cap_bytes = npu_prof_.caps.global_mem_mb * 1024ull * 1024ull;
            plan.npu_budget_bytes = (free_npu_bytes > 0)
                ? (free_npu_bytes * 80ull) / 100ull
                : (cap_bytes * 80ull) / 100ull;
        }

        // Phase-Aware UMA Hybrid: when CPU wins memory-bound M=1 decode (cpu_decode_bw >= gpu_dec_eff_bw),
        // while GPU wins compute-bound prefill (gpu_gf > cpu_prefill_gf * 1.15) and all L layers + KV fit in GPU budget,
        // run long prefill (M >= prefill_gpu_min_seq) resident on GPU and decode (M=1) on CPU via zero-copy KV sync!
        if (use_cpu_hw && gpu_wins_prefill && !gpu_wins_decode && (!npu_faster_than_cpu || gpu_gf >= npu_gf)) {
            if (plan.gpu_budget_bytes > fp.activation_workspace_bytes) {
                std::size_t used = fp.activation_workspace_bytes;
                std::size_t fit  = 0;
                for (std::size_t i = 0; i < L; ++i) {
                    const std::size_t need = fp.layer_weight_bytes[i] + fp.kv_bytes_per_layer;
                    if (used + need > plan.gpu_budget_bytes) break;
                    used += need;
                    ++fit;
                }
                if (fit == L) {
                    // GPU prefill fixed cost: per-layer dispatch + one KV export (GPU -> host) before CPU decode.
                    // Per-token cost: the KV rows exported + hidden-state staging when not zero-copy.
                    const double kv_fixed_meas = gpu_prof_.kv_export_fixed_us > 0.0 ? gpu_prof_.kv_export_fixed_us
                                                                                     : hw_.attention.gpu_kv_sync_fixed_us;
                    const double kv_bw_meas    = gpu_prof_.kv_export_bw_gbps > 0.0 ? gpu_prof_.kv_export_bw_gbps
                                                                                   : hw_.attention.gpu_kv_sync_bw_gbps;
                    const bool   kv_measured   = kv_fixed_meas > 0.0 && kv_bw_meas > 0.0;
                    const double dispatch_us   = (gpu_prof_.launch_latency_us + gpu_prof_.sync_latency_us);
                    const double kv_tok_bytes  = (fp.max_seq_len > 0)
                        ? static_cast<double>(fp.kv_bytes_per_layer) * static_cast<double>(L) / static_cast<double>(fp.max_seq_len)
                        : 0.0;
                    const double stage_bw      = (gpu_prof_.caps.is_uma && gpu_prof_.caps.supports_zero_copy)
                        ? 0.0 : std::max(1.0, gpu_prof_.h2d_bw_gbps > 0.0 ? gpu_prof_.h2d_bw_gbps : kv_bw_meas);
                    const double hid_tok_us    = stage_bw > 0.0
                        ? (2.0 * static_cast<double>(fp.hidden_size) * 2.0) / (stage_bw * 1e3) : 0.0;
                    const double c_gpu_us = kv_measured
                        ? dispatch_us * static_cast<double>(L) + kv_fixed_meas
                        : dispatch_us + 2500.0; // unprobed: legacy fixed switch bias
                    const double s_cpu_us_per_tok = (lin_flops_per_tok / (cpu_prefill_gf * 1e9)) * 1e6;
                    const double s_gpu_us_per_tok = (lin_flops_per_tok / (gpu_gf * 1e9)) * 1e6
                        + (kv_measured ? kv_tok_bytes / (kv_bw_meas * 1e3) + hid_tok_us : 0.0);
                    const double a_cpu = (attn_flops_per_tok2 / (cpu_attn_gf * 1e9)) * 1e6;
                    const double a_gpu = (attn_flops_per_tok2 / (gpu_attn_gf * 1e9)) * 1e6;
                    plan.prefill_c_gpu_us = c_gpu_us;
                    plan.prefill_s_cpu_us = s_cpu_us_per_tok;
                    plan.prefill_s_gpu_us = s_gpu_us_per_tok;
                    plan.prefill_a_cpu_us = a_cpu;
                    plan.prefill_a_gpu_us = a_gpu;
                    plan.prefill_kv_fixed_us   = kv_measured ? kv_fixed_meas : 0.0;
                    plan.prefill_kv_us_per_tok = kv_measured ? kv_tok_bytes / (kv_bw_meas * 1e3) : 0.0;
                    std::size_t min_seq = 128;
                    if (kv_measured && attn_measured) {
                        // Exact crossover of the measured cost curves (no clamps)
                        min_seq = OnlineCalibrator::solve_prefill_crossover(
                            c_gpu_us, s_cpu_us_per_tok, s_gpu_us_per_tok, a_cpu, a_gpu, 1, prefill_seq_cap());
                    } else if (s_cpu_us_per_tok > s_gpu_us_per_tok * 1.05) {
                        const double raw_m = c_gpu_us / (s_cpu_us_per_tok - s_gpu_us_per_tok);
                        min_seq = static_cast<std::size_t>(std::clamp(std::llround(raw_m), 96LL, 384LL));
                    } else {
                        if (a_cpu > a_gpu * 1.05) {
                            const double da = a_cpu - a_gpu;
                            const double ds = std::max(0.0, s_gpu_us_per_tok - s_cpu_us_per_tok);
                            const double disc = ds * ds + 4.0 * da * c_gpu_us;
                            const double raw_m = (ds + std::sqrt(disc)) / (2.0 * da);
                            min_seq = static_cast<std::size_t>(std::clamp(std::llround(raw_m), 256LL, 512LL));
                        } else {
                            min_seq = 384;
                        }
                    }
                    if (min_seq > prefill_seq_cap()) {
                        // Measured curves never cross: the GPU cannot amortise its KV export -> CPU only
                        ModelPlacementPlan cpu_plan;
                        cpu_plan.num_layers = L;
                        cpu_plan.cpu_layers = L;
                        cpu_plan.predicted_decode_ms  = (static_cast<double>(total_model_bytes) / (cpu_decode_bw * 1e9)) * 1e3;
                        cpu_plan.predicted_prefill_ms = cpu_plan.predicted_decode_ms;
                        return cpu_plan;
                    }
                    plan.mode                = PlacementMode::GpuPrefillCpuDecode;
                    plan.gpu_layers          = L;
                    plan.cpu_layers          = L;
                    plan.lm_head_on_gpu      = false;
                    plan.gpu_used_bytes      = used;
                    plan.prefill_gpu_min_seq = min_seq;
                    plan.predicted_decode_ms = (static_cast<double>(total_model_bytes) / (cpu_decode_bw * 1e9)) * 1e3;
                    plan.predicted_prefill_ms = (lin_flops_per_tok * 45.0 / (gpu_gf * 1e9)) * 1e3;
                    return plan;
                }
            }
        }

        const bool prefer_npu_first = npu_faster_than_cpu &&
            (!gpu_faster_than_cpu || (npu_gf + npu_bw * 10.0) > (gpu_gf + gpu_bw * 10.0));

        auto fill_gpu = [&](std::size_t& next_layer, bool allow_lm_head) {
            if (!gpu_faster_than_cpu || plan.gpu_budget_bytes <= fp.activation_workspace_bytes) return;
            std::size_t used = fp.activation_workspace_bytes;
            while (next_layer < L) {
                const std::size_t need = fp.layer_weight_bytes[next_layer] + fp.kv_bytes_per_layer;
                if (used + need > plan.gpu_budget_bytes) break;
                used += need;
                ++plan.gpu_layers;
                ++next_layer;
            }
            if (allow_lm_head && fp.lm_head_gpu_supported && fp.lm_head_bytes > 0 &&
                next_layer == L && (used + fp.lm_head_bytes <= plan.gpu_budget_bytes)) {
                used += fp.lm_head_bytes;
                plan.lm_head_on_gpu = true;
            }
            plan.gpu_used_bytes = (plan.gpu_layers > 0) ? used : 0;
        };

        auto fill_npu = [&](std::size_t& next_layer) {
            if (!npu_faster_than_cpu || plan.npu_budget_bytes == 0) return;
            std::size_t used_npu = 0;
            while (next_layer < L) {
                const std::size_t need = fp.layer_weight_bytes[next_layer] + fp.kv_bytes_per_layer;
                if (used_npu + need > plan.npu_budget_bytes) break;
                used_npu += need;
                ++plan.npu_layers;
                ++next_layer;
            }
            plan.npu_used_bytes = used_npu;
        };

        std::size_t next_layer = 0;
        if (prefer_npu_first) {
            fill_npu(next_layer);
            if (next_layer < L) fill_gpu(next_layer, true);
        } else {
            fill_gpu(next_layer, true);
            if (next_layer < L) fill_npu(next_layer);
        }

        // Remaining overflow tail layers + any non-GPU lm_head stay on CPU
        plan.cpu_layers = L - plan.gpu_layers - plan.npu_layers;
        if (plan.gpu_layers == L && plan.lm_head_on_gpu) {
            plan.mode = PlacementMode::GpuResidentFull;
        } else if (plan.npu_layers == L && plan.gpu_layers == 0) {
            plan.mode = PlacementMode::NpuResidentFull;
        } else if (plan.gpu_layers > 0 || plan.npu_layers > 0) {
            plan.mode = PlacementMode::TieredGpuNpuCpu;
        } else {
            plan.mode = PlacementMode::CpuOnly;
        }

        // Roofline decode / prefill latency estimate
        std::size_t gpu_wt = plan.lm_head_on_gpu ? fp.lm_head_bytes : 0;
        std::size_t npu_wt = 0;
        if (prefer_npu_first) {
            for (std::size_t i = 0; i < plan.npu_layers; ++i) npu_wt += fp.layer_weight_bytes[i];
            for (std::size_t i = plan.npu_layers; i < plan.npu_layers + plan.gpu_layers; ++i) gpu_wt += fp.layer_weight_bytes[i];
        } else {
            for (std::size_t i = 0; i < plan.gpu_layers; ++i) gpu_wt += fp.layer_weight_bytes[i];
            for (std::size_t i = plan.gpu_layers; i < plan.gpu_layers + plan.npu_layers; ++i) npu_wt += fp.layer_weight_bytes[i];
        }
        std::size_t cpu_wt = plan.lm_head_on_gpu ? 0 : fp.lm_head_bytes;
        for (std::size_t i = plan.gpu_layers + plan.npu_layers; i < L; ++i) cpu_wt += fp.layer_weight_bytes[i];

        const double eff_npu_bw = (npu_bw > 0.0) ? npu_bw : cpu_bw_raw;
        const double t_gpu_dec_ms = (gpu_wt > 0 && gpu_bw > 0.0) ? (static_cast<double>(gpu_wt) / (gpu_bw * 1e9)) * 1e3 : 0.0;
        const double t_npu_dec_ms = (npu_wt > 0) ? (static_cast<double>(npu_wt) / (eff_npu_bw * 1e9)) * 1e3 : 0.0;
        const double t_cpu_dec_ms = (cpu_wt > 0) ? (static_cast<double>(cpu_wt) / (cpu_bw_raw * 1e9)) * 1e3 : 0.0;
        plan.predicted_decode_ms  = t_gpu_dec_ms + t_npu_dec_ms + t_cpu_dec_ms;

        const double gpu_pref_gf = (gpu_gf > 0.0) ? gpu_gf : cpu_prefill_gf;
        const double npu_pref_gf = (npu_gf > 0.0) ? npu_gf : cpu_prefill_gf;
        plan.predicted_prefill_ms = std::max(plan.predicted_decode_ms,
            (gpu_wt > 0 ? (static_cast<double>(gpu_wt) * 2.0 * 45.0 / (gpu_pref_gf * 1e9)) * 1e3 : 0.0)
            + (npu_wt > 0 ? (static_cast<double>(npu_wt) * 2.0 * 45.0 / (npu_pref_gf * 1e9)) * 1e3 : 0.0)
            + (cpu_wt > 0 ? (static_cast<double>(cpu_wt) * 2.0 * 45.0 / (cpu_prefill_gf * 1e9)) * 1e3 : 0.0));
        return plan;
    }

    // Main O(1) Heterogeneous Roofline Solver for Linear [M, K] x [N, K]^T -> [M, N]
    HeterogeneousOpPlan plan_linear(std::size_t M,
                                    std::size_t N,
                                    std::size_t K,
                                    WeightFormat fmt,
                                    bool allow_gpu = true,
                                    bool allow_npu = true,
                                    std::size_t row_align = 16) const noexcept {
        HeterogeneousOpPlan best;
        best.active_mask = kMaskCPU;
        best.cpu_begin   = 0;
        best.cpu_rows    = N;
        best.alpha_cpu   = 1.0;

        if (M == 0 || N == 0 || K == 0) return best;

        const bool cpu_packed_fmt = is_cpu_packed_format(fmt);
        const bool is_cuda_or_rocm =
            (gpu_prof_.caps.backend == BackendKind::CUDA || gpu_prof_.caps.backend == BackendKind::ROCm);
        const bool is_extra_gguf_gpu =
            (fmt == WeightFormat::GGUF_Q4_1 || fmt == WeightFormat::GGUF_Q5_1 ||
             fmt == WeightFormat::GGUF_Q2_K || fmt == WeightFormat::GGUF_Q3_K ||
             fmt == WeightFormat::GGUF_IQ4_NL || fmt == WeightFormat::GGUF_IQ4_XS);
        const bool gpu_only_cpu_fmt =
            (fmt == WeightFormat::F32 || fmt == WeightFormat::GGUF_IQ2_XXS ||
             fmt == WeightFormat::GGUF_IQ3_XXS || fmt == WeightFormat::ST_AWQ_INT4 ||
             fmt == WeightFormat::ST_GPTQ_INT4 || fmt == WeightFormat::ST_MXFP4);
        const bool gpu_unsupported =
            cpu_packed_fmt || gpu_only_cpu_fmt || (!is_cuda_or_rocm && is_extra_gguf_gpu);
        const bool use_cpu = cpu_allowed();
        const bool use_gpu = allow_gpu && gpu_allowed() && !gpu_unsupported;
        // NPU joins only from its measured M crossover (npu_min_m, 0 = unmeasured -> any M)
        const bool use_npu = allow_npu && npu_allowed() && !cpu_packed_fmt &&
                             (npu_prof_.npu_min_m == 0 || M >= npu_prof_.npu_min_m);

        const double bytes_per_wt = weight_bytes_per_elem(fmt);
        const double row_bytes    = static_cast<double>(K) * bytes_per_wt;
        const double in_bytes     = static_cast<double>(M) * static_cast<double>(K) * 2.0; // bf16
        const double out_row_b    = static_cast<double>(M) * 2.0;                         // bf16 per output row

        // Baseline CPU-only prediction (subset = {CPU})
        double cpu_c = 0.0, cpu_s = 0.0;
        bool cpu_cb = false;
        device_cost_terms(0, kMaskCPU, M, K, fmt, row_bytes, in_bytes, out_row_b, cpu_c, cpu_s, &cpu_cb);
        const double t_cpu_only = cpu_c + static_cast<double>(N) * cpu_s;
        best.cpu_only_us  = t_cpu_only;
        best.predicted_us = t_cpu_only;
        best.speedup_est  = 1.0;
        best.compute_bound = is_compute_bound_cpu(M, N, K, fmt);
        best.dev_pred_us[0]       = t_cpu_only;
        best.dev_compute_bound[0] = cpu_cb;

        // Per-device predicted finish time for the final row split (closed-loop calibration input)
        auto fill_dev_predictions = [&](HeterogeneousOpPlan& p) {
            p.dev_pred_us = {0.0, 0.0, 0.0};
            const std::size_t rows[3] = {p.cpu_rows, p.gpu_rows, p.npu_rows};
            for (int d = 0; d < 3; ++d) {
                if (rows[d] == 0 || (p.active_mask & (1u << d)) == 0) continue;
                double c = 0.0, sl = 0.0;
                bool cb = false;
                if (d == 1 && p.gpu_slices.size() > 1) {
                    // Multi-GPU: the slowest slice bounds the GPU group
                    double worst = 0.0;
                    for (std::size_t g = 0; g < p.gpu_slices.size() && g < gpu_profs_.size(); ++g) {
                        for (const auto& gp : gpu_profs_) {
                            if (gp.caps.device_index != p.gpu_slices[g].device_index) continue;
                            accel_cost_terms(gp, DeviceClass::GPU, p.active_mask, M, K, fmt,
                                             row_bytes, in_bytes, out_row_b, c, sl, &cb);
                            worst = std::max(worst, c + static_cast<double>(p.gpu_slices[g].row_count) * sl);
                        }
                    }
                    p.dev_pred_us[1] = worst;
                    p.dev_compute_bound[1] = cb;
                    continue;
                }
                device_cost_terms(d, p.active_mask, M, K, fmt, row_bytes, in_bytes, out_row_b, c, sl, &cb);
                p.dev_pred_us[d] = c + static_cast<double>(rows[d]) * sl;
                p.dev_compute_bound[d] = cb;
            }
        };

        if (!use_gpu && !use_npu) return best;

        const std::uint8_t eff_allowed =
            static_cast<std::uint8_t>((use_cpu ? kMaskCPU : 0) | (use_gpu ? kMaskGPU : 0) | (use_npu ? kMaskNPU : 0));

        // If CPU is enabled, require >= 5% speedup over CPU-only; if CPU is excluded, pick best accelerator subset directly
        double best_time = use_cpu ? t_cpu_only : 1e30;
        std::uint8_t best_mask = use_cpu ? kMaskCPU : 0;
        std::array<double, 3> best_alpha = use_cpu ? std::array<double, 3>{1.0, 0.0, 0.0} : std::array<double, 3>{0.0, 0.0, 0.0};

        for (std::uint8_t mask = 1; mask <= 7; ++mask) {
            if ((mask & ~eff_allowed) != 0) continue;
            if (use_cpu && mask == kMaskCPU) continue;

            std::array<double, 3> c{0.0, 0.0, 0.0};
            std::array<double, 3> s{0.0, 0.0, 0.0};
            std::uint8_t active = mask;

            // Iteratively drop any device whose fixed overhead c_d >= T*
            double t_star = 1e30;
            std::array<double, 3> alpha{0.0, 0.0, 0.0};
            bool valid = false;

            for (int iter = 0; iter < 3 && active != 0; ++iter) {
                double inv_s_sum = 0.0;
                double c_over_s_sum = 0.0;
                bool   cb[3] = {false, false, false};
                for (int d = 0; d < 3; ++d) {
                    if ((active & (1u << d)) == 0) continue;
                    device_cost_terms(d, active, M, K, fmt, row_bytes, in_bytes, out_row_b, c[d], s[d], &cb[d]);
                    if (s[d] <= 1e-12) s[d] = 1e-12;
                }
                // Conservation of UMA physical DRAM bandwidth across co-running devices:
                // per-device scaling cannot let aggregate effective BW exceed measured Stage 5 contention BW.
                if (gpu_prof_.caps.is_uma && (active & (active - 1u)) != 0) {
                    if (const ContentionEntry* ce = find_contention(active, is_int_quant(fmt));
                        ce && ce->aggregate_bw_gbps > 0.0) {
                        double uma_bw_sum = 0.0;
                        int n_uma_bw = 0;
                        for (int d = 0; d < 3; ++d) {
                            if ((active & (1u << d)) == 0 || cb[d]) continue;
                            if (d == 1 && !gpu_prof_.caps.is_uma) continue;
                            if (d == 2 && !npu_prof_.caps.is_uma) continue;
                            double rb = row_bytes;
                            if (d == 0 && cpu_packs_vnni(fmt, M) && M <= 1) {
                                const WeightFormat pk = vnni_packed_format_for(fmt);
                                if (pk != WeightFormat::Empty) rb = static_cast<double>(K) * weight_bytes_per_elem(pk);
                            }
                            uma_bw_sum += rb / (s[d] * 1e3);
                            ++n_uma_bw;
                        }
                        if (n_uma_bw > 1 && uma_bw_sum > ce->aggregate_bw_gbps) {
                            const double bw_scale = uma_bw_sum / ce->aggregate_bw_gbps;
                            for (int d = 0; d < 3; ++d) {
                                if ((active & (1u << d)) == 0 || cb[d]) continue;
                                if (d == 1 && !gpu_prof_.caps.is_uma) continue;
                                if (d == 2 && !npu_prof_.caps.is_uma) continue;
                                s[d] *= bw_scale;
                            }
                        }
                        if (M == 1 && use_cpu &&
                            (active & kMaskCPU) && (active & kMaskGPU) && !cb[0] && !cb[1] &&
                            ce->aggregate_bw_gbps <= hw_.mem_bw_gbps * 1.10) {
                            valid = false;
                            active = 0;
                            break;
                        }
                    }
                }
                for (int d = 0; d < 3; ++d) {
                    if ((active & (1u << d)) == 0) continue;
                    inv_s_sum    += 1.0 / s[d];
                    c_over_s_sum += c[d] / s[d];
                }
                if (inv_s_sum <= 0.0) break;

                t_star = (static_cast<double>(N) + c_over_s_sum) / inv_s_sum;
                bool dropped = false;
                for (int d = 0; d < 3; ++d) {
                    if ((active & (1u << d)) == 0) continue;
                    if (t_star <= c[d] + 1e-6) {
                        active &= static_cast<std::uint8_t>(~(1u << d));
                        dropped = true;
                    }
                }
                if (!dropped) {
                    double sum_a = 0.0;
                    for (int d = 0; d < 3; ++d) {
                        if ((active & (1u << d)) != 0) {
                            alpha[d] = std::max(0.0, (t_star - c[d]) / (static_cast<double>(N) * s[d]));
                            sum_a += alpha[d];
                        } else {
                            alpha[d] = 0.0;
                        }
                    }
                    if (sum_a > 0.0) {
                        for (int d = 0; d < 3; ++d) alpha[d] /= sum_a;
                        valid = true;
                    }
                    break;
                }
            }

            // When CPU is active, require >= 5% gain over CPU-only to switch away from CPU-only
            const double threshold = (use_cpu && best_mask == kMaskCPU) ? (t_cpu_only * 0.95) : best_time;
            if (valid && active != 0 && t_star < threshold) {
                best_time  = t_star;
                best_mask  = active;
                best_alpha = alpha;
            }
        }

        const std::size_t align = std::max<std::size_t>(1, row_align);
        auto round_rows = [&](double a) -> std::size_t {
            std::size_t raw = static_cast<std::size_t>(std::llround(a * static_cast<double>(N)));
            if (raw == 0) return 0;
            std::size_t snapped = ((raw + align / 2) / align) * align;
            if (snapped == 0 && raw > 0) snapped = std::min(N, align);
            return std::min(N, snapped);
        };

        // Multi-GPU Tensor-Parallel closed-form water-filling across G GPUs (+ optional CPU / NPU)
        if (use_gpu && gpu_profs_.size() > 1) {
            const std::size_t G = gpu_profs_.size();
            bool mg_won = false;
            double mg_best_t = best_time;
            std::vector<double> mg_alpha_gpu(G, 0.0);
            double mg_alpha_cpu = 0.0, mg_alpha_npu = 0.0;

            for (int inc_cpu = 0; inc_cpu <= (use_cpu ? 1 : 0); ++inc_cpu) {
                for (int inc_npu = 0; inc_npu <= (use_npu ? 1 : 0); ++inc_npu) {
                    std::vector<bool> g_on(G, true);
                    bool cpu_on = (inc_cpu != 0);
                    bool npu_on = (inc_npu != 0);
                    double t_star = 1e30;
                    std::vector<double> ag(G, 0.0);
                    double ac = 0.0, an = 0.0;
                    bool valid = false;

                    for (std::size_t it = 0; it < G + 4; ++it) {
                        std::uint8_t cur_mask = kMaskGPU;
                        if (cpu_on) cur_mask |= kMaskCPU;
                        if (npu_on) cur_mask |= kMaskNPU;

                        std::vector<double> cg(G, 0.0), sg(G, 1.0);
                        double cc = 0.0, sc = 1.0, cn = 0.0, sn = 1.0;
                        double inv_s_sum = 0.0, c_over_s_sum = 0.0;
                        for (std::size_t g = 0; g < G; ++g) {
                            if (!g_on[g]) continue;
                            accel_cost_terms(gpu_profs_[g], DeviceClass::GPU, cur_mask, M, K, fmt,
                                             row_bytes, in_bytes, out_row_b, cg[g], sg[g]);
                            if (sg[g] <= 1e-12) sg[g] = 1e-12;
                            inv_s_sum    += 1.0 / sg[g];
                            c_over_s_sum += cg[g] / sg[g];
                        }
                        if (cpu_on) {
                            device_cost_terms(0, cur_mask, M, K, fmt, row_bytes, in_bytes, out_row_b, cc, sc);
                            if (sc <= 1e-12) sc = 1e-12;
                            inv_s_sum += 1.0 / sc; c_over_s_sum += cc / sc;
                        }
                        if (npu_on) {
                            accel_cost_terms(npu_prof_, DeviceClass::NPU, cur_mask, M, K, fmt,
                                             row_bytes, in_bytes, out_row_b, cn, sn);
                            if (sn <= 1e-12) sn = 1e-12;
                            inv_s_sum += 1.0 / sn; c_over_s_sum += cn / sn;
                        }
                        if (inv_s_sum <= 0.0) break;

                        t_star = (static_cast<double>(N) + c_over_s_sum) / inv_s_sum;
                        bool dropped = false;
                        for (std::size_t g = 0; g < G; ++g) {
                            if (g_on[g] && t_star <= cg[g] + 1e-6) { g_on[g] = false; dropped = true; }
                        }
                        if (cpu_on && t_star <= cc + 1e-6) { cpu_on = false; dropped = true; }
                        if (npu_on && t_star <= cn + 1e-6) { npu_on = false; dropped = true; }
                        if (!dropped) {
                            double sum_a = 0.0;
                            for (std::size_t g = 0; g < G; ++g) {
                                ag[g] = g_on[g] ? std::max(0.0, (t_star - cg[g]) / (static_cast<double>(N) * sg[g])) : 0.0;
                                sum_a += ag[g];
                            }
                            ac = cpu_on ? std::max(0.0, (t_star - cc) / (static_cast<double>(N) * sc)) : 0.0;
                            an = npu_on ? std::max(0.0, (t_star - cn) / (static_cast<double>(N) * sn)) : 0.0;
                            sum_a += ac + an;
                            if (sum_a > 0.0) {
                                for (std::size_t g = 0; g < G; ++g) ag[g] /= sum_a;
                                ac /= sum_a; an /= sum_a;
                                valid = true;
                            }
                            break;
                        }
                    }

                    std::size_t active_gpus = 0;
                    for (std::size_t g = 0; g < G; ++g) if (g_on[g] && ag[g] > 0.0) ++active_gpus;
                    const double thr = (use_cpu && best_mask == kMaskCPU && !mg_won) ? (t_cpu_only * 0.95) : mg_best_t;
                    if (valid && active_gpus >= 2 && t_star < thr) {
                        mg_won       = true;
                        mg_best_t    = t_star;
                        mg_alpha_gpu = std::move(ag);
                        mg_alpha_cpu = ac;
                        mg_alpha_npu = an;
                    }
                }
            }

            if (mg_won) {
                std::size_t n_npu = round_rows(mg_alpha_npu);
                std::vector<std::size_t> ng(G, 0);
                std::size_t sum_g = 0;
                for (std::size_t g = 0; g < G; ++g) {
                    ng[g] = round_rows(mg_alpha_gpu[g]);
                    sum_g += ng[g];
                }
                while (n_npu + sum_g > N) {
                    std::size_t excess = (n_npu + sum_g) - N;
                    std::size_t max_i = 0;
                    for (std::size_t g = 1; g < G; ++g) if (ng[g] > ng[max_i]) max_i = g;
                    if (ng[max_i] > 0) {
                        std::size_t cut = std::min(excess, ng[max_i]);
                        ng[max_i] -= cut;
                        sum_g -= cut;
                    } else {
                        std::size_t cut = std::min(excess, n_npu);
                        n_npu -= cut;
                    }
                }
                std::size_t n_cpu = N - n_npu - sum_g;
                if (mg_alpha_cpu <= 0.0 && n_cpu > 0) {
                    std::size_t max_i = 0;
                    for (std::size_t g = 1; g < G; ++g) if (mg_alpha_gpu[g] > mg_alpha_gpu[max_i]) max_i = g;
                    ng[max_i] += n_cpu;
                    sum_g += n_cpu;
                    n_cpu = 0;
                }

                best.active_mask = 0;
                if (n_cpu > 0) best.active_mask |= kMaskCPU;
                if (sum_g > 0) best.active_mask |= kMaskGPU;
                if (n_npu > 0) best.active_mask |= kMaskNPU;

                best.npu_begin = 0;
                best.npu_rows  = n_npu;
                best.gpu_begin = n_npu;
                best.gpu_rows  = sum_g;
                best.cpu_begin = n_npu + sum_g;
                best.cpu_rows  = n_cpu;
                best.gpu_slices.clear();
                std::size_t cur = n_npu;
                for (std::size_t g = 0; g < G; ++g) {
                    if (ng[g] == 0) continue;
                    best.gpu_slices.push_back(GpuDeviceSlice{
                        gpu_profs_[g].caps.backend,
                        gpu_profs_[g].caps.device_index,
                        cur,
                        ng[g],
                        static_cast<double>(ng[g]) / static_cast<double>(N)});
                    cur += ng[g];
                }
                best.alpha_npu    = static_cast<double>(n_npu) / static_cast<double>(N);
                best.alpha_gpu    = static_cast<double>(sum_g) / static_cast<double>(N);
                best.alpha_cpu    = static_cast<double>(n_cpu) / static_cast<double>(N);
                best.predicted_us = mg_best_t;
                best.cpu_only_us  = t_cpu_only;
                best.speedup_est  = (mg_best_t > 1e-6) ? (t_cpu_only / mg_best_t) : 1.0;
                best.gpu_backend  = gpu_prof_.caps.backend;
                best.npu_backend  = npu_prof_.caps.backend;
                fill_dev_predictions(best);
                return best;
            }
        }

        if (best_mask == 0 || best_mask == kMaskCPU) return best;

        std::size_t n_npu = (best_mask & kMaskNPU) ? round_rows(best_alpha[2]) : 0;
        std::size_t n_gpu = (best_mask & kMaskGPU) ? round_rows(best_alpha[1]) : 0;
        if (n_npu + n_gpu > N) {
            if (n_gpu >= (n_npu + n_gpu - N)) n_gpu -= (n_npu + n_gpu - N);
            else { n_gpu = 0; n_npu = std::min(n_npu, N); }
        }
        std::size_t n_cpu = N - n_npu - n_gpu;

        // If CPU was not supposed to be active, assign remainder to GPU or NPU
        if ((best_mask & kMaskCPU) == 0 && n_cpu > 0) {
            if (n_gpu > 0)      { n_gpu += n_cpu; n_cpu = 0; }
            else if (n_npu > 0) { n_npu += n_cpu; n_cpu = 0; }
        }

        // Populate final disjoint row ranges: [NPU | GPU | CPU]
        best.active_mask = 0;
        if (n_cpu > 0) best.active_mask |= kMaskCPU;
        if (n_gpu > 0) best.active_mask |= kMaskGPU;
        if (n_npu > 0) best.active_mask |= kMaskNPU;

        best.npu_begin = 0;
        best.npu_rows  = n_npu;
        best.gpu_begin = n_npu;
        best.gpu_rows  = n_gpu;
        best.cpu_begin = n_npu + n_gpu;
        best.cpu_rows  = n_cpu;
        best.gpu_slices.clear();
        if (n_gpu > 0) {
            best.gpu_slices.push_back(GpuDeviceSlice{
                gpu_prof_.caps.backend, gpu_prof_.caps.device_index,
                n_npu, n_gpu, static_cast<double>(n_gpu) / static_cast<double>(N)});
        }

        best.alpha_npu = static_cast<double>(n_npu) / static_cast<double>(N);
        best.alpha_gpu = static_cast<double>(n_gpu) / static_cast<double>(N);
        best.alpha_cpu = static_cast<double>(n_cpu) / static_cast<double>(N);

        best.predicted_us = best_time;
        best.cpu_only_us  = t_cpu_only;
        best.speedup_est  = (best_time > 1e-6) ? (t_cpu_only / best_time) : 1.0;
        best.gpu_backend  = gpu_prof_.caps.backend;
        best.npu_backend  = npu_prof_.caps.backend;
        fill_dev_predictions(best);
        return best;
    }

private:
    static double weight_bytes_per_elem(WeightFormat fmt) noexcept {
        switch (fmt) {
            case WeightFormat::GGUF_IQ2_XXS: return 0.2578;
            case WeightFormat::GGUF_Q2_K:    return 0.3281;
            case WeightFormat::GGUF_IQ3_XXS: return 0.3828;
            case WeightFormat::GGUF_Q3_K:    return 0.4297;
            case WeightFormat::ST_AWQ_INT4:
            case WeightFormat::ST_GPTQ_INT4:
            case WeightFormat::ST_MXFP4:     return 0.52;
            case WeightFormat::GGUF_IQ4_XS:  return 0.5313;
            case WeightFormat::GGUF_Q4_0:
            case WeightFormat::GGUF_Q4_K:
            case WeightFormat::GGUF_IQ4_NL:  return 0.5625;
            case WeightFormat::GGUF_Q4_1:    return 0.625;
            case WeightFormat::GGUF_Q5_0:
            case WeightFormat::GGUF_Q5_K:    return 0.6875;
            case WeightFormat::GGUF_Q5_1:
            case WeightFormat::Q4_VNNI4:     return 0.75;
            case WeightFormat::GGUF_Q6_K:    return 0.8203;
            case WeightFormat::GGUF_Q8_0:
            case WeightFormat::Q8_VNNI4:
            case WeightFormat::INT8_SCALED:
            case WeightFormat::FP8_E4M3:     return 1.0625;
            case WeightFormat::F32:
            case WeightFormat::F32_PACKED:   return 4.0;
            default:                         return 2.0; // BF16 / F16
        }
    }

    static bool is_int_quant(WeightFormat fmt) noexcept {
        return fmt == WeightFormat::GGUF_Q8_0 || fmt == WeightFormat::Q8_VNNI4 ||
               fmt == WeightFormat::Q4_VNNI4  || fmt == WeightFormat::INT8_SCALED ||
               fmt == WeightFormat::GGUF_Q4_0 || fmt == WeightFormat::GGUF_Q4_1 ||
               fmt == WeightFormat::GGUF_Q5_0 || fmt == WeightFormat::GGUF_Q5_1 ||
               fmt == WeightFormat::GGUF_Q2_K || fmt == WeightFormat::GGUF_Q3_K ||
               fmt == WeightFormat::GGUF_Q4_K || fmt == WeightFormat::GGUF_Q5_K ||
               fmt == WeightFormat::GGUF_Q6_K || fmt == WeightFormat::GGUF_IQ4_NL ||
               fmt == WeightFormat::GGUF_IQ4_XS || fmt == WeightFormat::GGUF_IQ3_XXS ||
               fmt == WeightFormat::GGUF_IQ2_XXS || fmt == WeightFormat::ST_AWQ_INT4 ||
               fmt == WeightFormat::ST_GPTQ_INT4 || fmt == WeightFormat::ST_MXFP4;
    }

    static bool is_q4_quant(WeightFormat fmt) noexcept {
        return fmt == WeightFormat::GGUF_Q4_0 || fmt == WeightFormat::GGUF_Q4_K ||
               fmt == WeightFormat::Q4_VNNI4  || fmt == WeightFormat::GGUF_Q4_1 ||
               fmt == WeightFormat::GGUF_IQ4_NL || fmt == WeightFormat::GGUF_IQ4_XS ||
               fmt == WeightFormat::GGUF_Q2_K || fmt == WeightFormat::GGUF_Q3_K ||
               fmt == WeightFormat::GGUF_IQ3_XXS || fmt == WeightFormat::GGUF_IQ2_XXS ||
               fmt == WeightFormat::ST_AWQ_INT4 || fmt == WeightFormat::ST_GPTQ_INT4 ||
               fmt == WeightFormat::ST_MXFP4;
    }

    bool is_compute_bound_cpu(std::size_t M, std::size_t N, std::size_t K, WeightFormat fmt) const noexcept {
        const double wb = weight_bytes_per_elem(fmt);
        const double bytes = static_cast<double>(M) * K * 2.0 + static_cast<double>(N) * K * wb + static_cast<double>(M) * N * 2.0;
        const double flops = 2.0 * static_cast<double>(M) * N * K;
        const double ai    = flops / std::max(1.0, bytes);
        const double ridge = is_int_quant(fmt) ? std::max(1.0, hw_.ridge_ai_q8) : std::max(1.0, hw_.ridge_ai_bf16);
        return ai >= ridge;
    }

    // Profiled dtype entry for a format (canonical key: F16 -> "f16", Q4_VNNI4 -> "q4_vnni4").
    // A v5 profile without a dedicated entry falls back to the nearest measured family
    // (f16 -> bf16, q4_vnni4 -> q4_0, q8_vnni4 -> q8_0) so old profiles keep working.
    static const HardwareProfile::DtypeRooflineEntry* find_dtype_entry(const HardwareProfile& hw,
                                                                       WeightFormat fmt) noexcept {
        const char* key = weight_format_profile_key(fmt);
        if (!key[0]) return nullptr;
        if (const auto* d = hw.find_dtype(key)) return d;
        switch (fmt) {
            case WeightFormat::F16:      return hw.find_dtype("bf16");
            case WeightFormat::Q4_VNNI4: return hw.find_dtype("q4_0");
            case WeightFormat::Q8_VNNI4: return hw.find_dtype("q8_0");
            default:                     return nullptr;
        }
    }

    const HardwareProfile::DtypeRooflineEntry* find_dtype_roofline(WeightFormat fmt) const noexcept {
        return find_dtype_entry(hw_, fmt);
    }

    // Measured contention for a device subset. Quantized (DP4A + VNNI) and dense (FP16 / BF16)
    // workloads contend differently (integer pipes vs FP pipes, different BW mix), so the entry
    // matching the op's class is preferred; the other class is used only when it is all we have.
    const ContentionEntry* find_contention(std::uint8_t subset_mask, bool quantized) const noexcept {
        const ContentionEntry* other = nullptr;
        for (const auto& ce : hw_.contention_matrix) {
            if (ce.subset_mask != subset_mask) continue;
            if (ce.quantized == quantized) return &ce;
            if (!other) other = &ce;
        }
        return other;
    }

    static double npu_score(const AcceleratorProfile& ap) noexcept {
        return std::max({ap.peak_int8_gops, ap.peak_fp16_gflops, 0.0}) * ap.effective_derate();
    }

    // Upper bound for the live prefill crossover: the KV capacity of the model is unknown here,
    // so allow the full profiled CPU prefill window (or 8192 tokens).
    static constexpr std::size_t prefill_seq_cap() noexcept { return 8192; }

    void rebuild_gpu_group() noexcept {
        gpu_profs_.clear();
        if (!has_gpu_) return;
        const BackendKind win_kind = gpu_prof_.caps.backend;
        for (const auto& ap : hw_.accelerators) {
            if (ap.caps.available && ap.caps.device_class == DeviceClass::GPU && ap.caps.backend == win_kind) {
                gpu_profs_.push_back(ap);
            }
        }
        std::sort(gpu_profs_.begin(), gpu_profs_.end(),
                  [](const AcceleratorProfile& a, const AcceleratorProfile& b) {
                      return a.caps.device_index < b.caps.device_index;
                  });
    }

    // Concurrent-throughput ratio of device d inside `subset_mask` (1.0 = no contention).
    // Baseline: the same workload class measured alone (singleton subset entry) when the
    // probe recorded one, otherwise the device's isolated peak.
    double contention_ratio(int d, std::uint8_t subset_mask, bool quantized, bool bandwidth,
                            double isolated_peak) const noexcept {
        const ContentionEntry* ce = find_contention(subset_mask, quantized);
        if (!ce) return -1.0;
        auto pick = [&](const ContentionEntry& e) {
            if (bandwidth) return d == 0 ? e.cpu_eff_bw_gbps : (d == 1 ? e.gpu_eff_bw_gbps : e.npu_eff_bw_gbps);
            return d == 0 ? e.cpu_eff_gflops : (d == 1 ? e.gpu_eff_gflops : e.npu_eff_gflops);
        };
        const double eff = pick(*ce);
        if (eff <= 0.0) return -1.0;
        double base = isolated_peak;
        const std::uint8_t single = static_cast<std::uint8_t>(1u << d);
        if (subset_mask != single) {
            const ContentionEntry* solo = find_contention(single, ce->quantized);
            if (solo && solo->quantized == ce->quantized && pick(*solo) > 0.0) base = pick(*solo);
        }
        return std::clamp(eff / std::max(1e-9, base), 0.25, 1.0);
    }

    // Shared-memory-bus fallback when no contention entry was measured for this subset
    double uma_share(std::uint8_t active_mask) const noexcept {
        const int n_uma = ((active_mask & kMaskCPU) ? 1 : 0)
                        + (((active_mask & kMaskGPU) && gpu_prof_.caps.is_uma) ? 1 : 0)
                        + (((active_mask & kMaskNPU) && npu_prof_.caps.is_uma) ? 1 : 0);
        return n_uma > 1 ? 1.0 / (0.65 * static_cast<double>(n_uma) + 0.35) : 1.0;
    }

    // Compute fixed overhead c_d (us) and per-row slope s_d (us/row) for an arbitrary accelerator profile
    void accel_cost_terms(const AcceleratorProfile& ap,
                          DeviceClass dev_cls,
                          std::uint8_t active_mask,
                          std::size_t M,
                          std::size_t K,
                          WeightFormat fmt,
                          double row_bytes,
                          double in_bytes,
                          double out_row_b,
                          double& out_c_us,
                          double& out_s_us_per_row,
                          bool* out_compute_bound = nullptr) const noexcept {
        const int d = static_cast<int>(dev_cls);
        const auto* dr = find_dtype_roofline(fmt);
        const bool quant = is_int_quant(fmt);

        double peak_gf = 0.0;
        if (dr && d == 1 && dr->gpu_prefill_gflops > 0.0)       peak_gf = dr->gpu_prefill_gflops;
        else if (dr && d == 2 && dr->npu_prefill_gflops > 0.0)  peak_gf = dr->npu_prefill_gflops;
        else if (is_q4_quant(fmt) && ap.peak_int4_gops > 0.0)  peak_gf = ap.peak_int4_gops;
        else if (quant && ap.peak_int8_gops > 0.0)             peak_gf = ap.peak_int8_gops;
        else if (ap.peak_fp16_gflops > 0.0)                    peak_gf = ap.peak_fp16_gflops;
        else if (ap.peak_bf16_gflops > 0.0)                    peak_gf = ap.peak_bf16_gflops;
        else                                                   peak_gf = std::max(1.0, ap.peak_fp32_gflops);

        double bw_gbps = std::max(1.0, ap.mem_bw_gbps);
        if (dr && d == 1 && dr->gpu_decode_gbps > 0.0 &&
            (!dr->gpu.tuned || dr->gpu.best_backend.empty() ||
             backend_name_matches(dr->gpu.best_backend, ap.caps.backend))) {
            bw_gbps = dr->gpu_decode_gbps;
        }

        if (active_mask != (1u << d)) {
            const double base_gf = std::max(1.0, quant
                ? std::max(ap.peak_int8_gops, ap.peak_fp16_gflops > 0.0 ? ap.peak_fp16_gflops : ap.peak_fp32_gflops)
                : (ap.peak_fp16_gflops > 0.0 ? ap.peak_fp16_gflops : ap.peak_fp32_gflops));
            const double r_gf = contention_ratio(d, active_mask, quant, false, base_gf);
            const double r_bw = contention_ratio(d, active_mask, quant, true, std::max(1.0, ap.mem_bw_gbps));
            if (r_gf > 0.0) peak_gf *= r_gf;
            if (r_bw > 0.0)      bw_gbps *= r_bw;
            else if (ap.caps.is_uma) bw_gbps *= uma_share(active_mask);
        }

        const double derate = ap.effective_derate();
        peak_gf *= derate * calib_.compute_scale(d);
        bw_gbps *= derate * calib_.bw_scale(d);

        double h2d_us = 0.0;
        double d2h_us_per_row = 0.0;
        if (ap.caps.is_uma && ap.caps.supports_zero_copy) {
            h2d_us = ap.cache_flush_us;
            d2h_us_per_row = 0.0;
        } else {
            // Measured staging bandwidth; the KV-export bench is a measured D2H fallback.
            // Only a completely unprofiled device falls back to a PCIe 3.0 x16 estimate.
            const double d2h_meas = ap.d2h_bw_gbps > 0.0 ? ap.d2h_bw_gbps : ap.kv_export_bw_gbps;
            const double h2d_bw = std::max(1.0, ap.h2d_bw_gbps > 0.0 ? ap.h2d_bw_gbps : (d2h_meas > 0.0 ? d2h_meas : 12.0));
            const double d2h_bw = std::max(1.0, d2h_meas > 0.0 ? d2h_meas : h2d_bw);
            h2d_us         = (in_bytes / (h2d_bw * 1e9)) * 1e6;
            d2h_us_per_row = (out_row_b / (d2h_bw * 1e9)) * 1e6;
        }

        out_c_us = ap.launch_latency_us + ap.sync_latency_us + h2d_us;
        const double flops_per_row = 2.0 * static_cast<double>(M) * static_cast<double>(K);
        const double t_comp_us     = (flops_per_row / (peak_gf * 1e9)) * 1e6;
        const double t_mem_us      = (row_bytes / (bw_gbps * 1e9)) * 1e6;
        out_s_us_per_row           = std::max(t_comp_us, t_mem_us) + d2h_us_per_row;
        if (out_compute_bound) *out_compute_bound = t_comp_us >= t_mem_us;
    }

    // CPU uses the VNNI-packed kernels for this raw format at this M (profiled crossover)
    bool cpu_packs_vnni(WeightFormat fmt, std::size_t M) const noexcept {
        if (!hw_.pack_vnni) return false;
        const std::size_t min_m = vnni_min_m_[static_cast<std::size_t>(fmt)];
        return min_m > 0 && M >= min_m;
    }

    // Compute fixed overhead c_d (us) and per-row slope s_d (us/row) for device d in subset active_mask
    void device_cost_terms(int d,
                           std::uint8_t active_mask,
                           std::size_t M,
                           std::size_t K,
                           WeightFormat fmt,
                           double row_bytes,
                           double in_bytes,
                           double out_row_b,
                           double& out_c_us,
                           double& out_s_us_per_row,
                           bool* out_compute_bound = nullptr) const noexcept {
        if (d == 0) {
            const auto* dr = find_dtype_roofline(fmt);
            const bool quant = is_int_quant(fmt);

            double peak_gf = quant
                ? std::max(1.0, hw_.vnni_peak_gflops > 0.0 ? hw_.vnni_peak_gflops : hw_.peak_gflops)
                : std::max(1.0, hw_.peak_gflops);
            if (dr && dr->cpu_prefill_gflops > 0.0) peak_gf = dr->cpu_prefill_gflops;
            const WeightFormat packed = cpu_packs_vnni(fmt, M) ? vnni_packed_format_for(fmt) : WeightFormat::Empty;
            if (packed != WeightFormat::Empty) {
                if (const auto* dv = find_dtype_roofline(packed); dv && dv->cpu_prefill_gflops > 0.0) {
                    peak_gf = std::max(peak_gf, dv->cpu_prefill_gflops);
                }
            }

            double bw_gbps = std::max(1.0, hw_.mem_bw_gbps);
            double eff_row_bytes = row_bytes;
            if (dr) {
                // L1d-way-aliased row strides stream at the separately measured aliased GEMV rate
                const double dec = (hw_.is_l1d_way_aliased(static_cast<std::size_t>(row_bytes)) &&
                                    dr->cpu_decode_gbps_aliased > 0.0)
                    ? dr->cpu_decode_gbps_aliased : dr->cpu_decode_gbps;
                if (dec > 0.0) bw_gbps = std::max(bw_gbps * 0.5, dec);
            }
            if (packed != WeightFormat::Empty && M <= 1) {
                if (const auto* dv = find_dtype_roofline(packed); dv && dv->cpu_decode_gbps > 0.0) {
                    bw_gbps = std::max(bw_gbps, dv->cpu_decode_gbps);
                    eff_row_bytes = static_cast<double>(K) * weight_bytes_per_elem(packed);
                }
            }

            if (active_mask != kMaskCPU) {
                const double r_gf = contention_ratio(0, active_mask, quant, false, std::max(1.0, hw_.peak_gflops));
                const double r_bw = contention_ratio(0, active_mask, quant, true, std::max(1.0, hw_.mem_bw_gbps));
                if (r_gf > 0.0) peak_gf *= r_gf;
                if (r_bw > 0.0) bw_gbps *= r_bw;
                else            bw_gbps *= uma_share(active_mask);
            }

            peak_gf *= calib_.compute_scale(0);
            bw_gbps *= calib_.bw_scale(0);

            // Fixed cost: one thread-pool fork/join (measured barrier latency when probed)
            out_c_us = hw_.threadpool.barrier_latency_us > 0.0 ? hw_.threadpool.barrier_latency_us : 0.8;
            const double flops_per_row = 2.0 * static_cast<double>(M) * static_cast<double>(K);
            const double t_comp_us     = (flops_per_row / (peak_gf * 1e9)) * 1e6;
            const double t_mem_us      = (eff_row_bytes / (bw_gbps * 1e9)) * 1e6;
            out_s_us_per_row           = std::max(t_comp_us, t_mem_us);
            if (out_compute_bound) *out_compute_bound = t_comp_us >= t_mem_us;
            return;
        }

        const AcceleratorProfile& ap = (d == 1) ? gpu_prof_ : npu_prof_;
        accel_cost_terms(ap, static_cast<DeviceClass>(d), active_mask, M, K, fmt,
                         row_bytes, in_bytes, out_row_b, out_c_us, out_s_us_per_row, out_compute_bound);
    }

    HardwareProfile                 hw_;
    std::uint8_t                    allowed_mask_ = kMaskAll;
    bool                            has_gpu_ = false;
    bool                            has_npu_ = false;
    AcceleratorProfile              gpu_prof_;
    std::vector<AcceleratorProfile> gpu_profs_;
    AcceleratorProfile              npu_prof_;
    OnlineCalibrator                calib_;
    std::array<std::size_t, kNumWeightFormats> vnni_min_m_{};
    std::atomic<float> thermal_headroom_{0.0f};
    mutable std::atomic<std::uint64_t> total_ops_{0};
    mutable std::atomic<std::uint64_t> gpu_ops_{0};
    mutable std::atomic<std::uint64_t> npu_ops_{0};
    mutable std::atomic<std::uint64_t> total_rows_{0};
    mutable std::atomic<std::uint64_t> gpu_rows_{0};
    mutable std::atomic<std::uint64_t> npu_rows_{0};
};

} // namespace drex::hal
