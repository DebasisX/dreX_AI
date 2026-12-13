#pragma once

#include "drex/core/compiled_config.hpp"
#include "drex/core/hw_profile.hpp"
#include "drex/core/quant_weights.hpp"
#include "drex/hal/device.hpp"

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
    CpuOnly         = 0,
    GpuResidentFull = 1,
    TieredGpuNpuCpu = 2,
    PerOpHetero     = 3,
};

struct ModelMemoryFootprint {
    std::vector<std::size_t> layer_weight_bytes;
    std::size_t kv_bytes_per_layer         = 0;
    std::size_t lm_head_bytes              = 0;
    std::size_t activation_workspace_bytes = 0;
    std::size_t hidden_size                = 0;
    std::size_t intermediate_size          = 0;
    std::size_t vocab_size                 = 0;
    std::size_t max_seq_len                = 0;
    bool        all_layers_gpu_supported   = true;
    bool        lm_head_gpu_supported      = true;
};

struct ModelPlacementPlan {
    PlacementMode mode                 = PlacementMode::CpuOnly;
    std::size_t   num_layers           = 0;
    std::size_t   gpu_layers           = 0;
    std::size_t   npu_layers           = 0;
    std::size_t   cpu_layers           = 0;
    bool          lm_head_on_gpu       = false;
    std::size_t   gpu_budget_bytes     = 0;
    std::size_t   gpu_used_bytes       = 0;
    std::size_t   npu_budget_bytes     = 0;
    std::size_t   npu_used_bytes       = 0;
    double        predicted_decode_ms  = 0.0;
    double        predicted_prefill_ms = 0.0;
    BackendKind   gpu_backend          = BackendKind::CPU;
    BackendKind   npu_backend          = BackendKind::CPU;
};

// ============================================================================
// HeterogeneousOpPlan — Exact per-device N-row sharding & execution plan
// produced by the O(1) Transfer-Aware Roofline Makespan Solver.
// ============================================================================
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

    // Fractional split ratios (sum to 1.0)
    double       alpha_cpu     = 1.0;
    double       alpha_gpu     = 0.0;
    double       alpha_npu     = 0.0;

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

    void configure(const HardwareProfile& hw) noexcept {
        hw_ = hw;
        has_gpu_ = false;
        has_npu_ = false;
        gpu_prof_ = AcceleratorProfile{};
        npu_prof_ = AcceleratorProfile{};

        auto gpu_tier = [](const AcceleratorProfile& ap) noexcept -> int {
            if (ap.caps.backend == BackendKind::CUDA) return 2;
            if (!ap.caps.is_uma) return 1; // discrete GPU (Vulkan/OpenCL/DirectML)
            return 0;                       // integrated GPU (UMA)
        };
        int best_gpu_tier = -1;
        double best_gpu_score = -1.0;

        for (const auto& ap : hw_.accelerators) {
            if (!ap.caps.available) continue;
            if (ap.caps.device_class == DeviceClass::GPU) {
                int tier = gpu_tier(ap);
                double score = ap.peak_fp16_gflops + ap.mem_bw_gbps * 5.0;
                if (!has_gpu_ || tier > best_gpu_tier || (tier == best_gpu_tier && score > best_gpu_score)) {
                    gpu_prof_       = ap;
                    has_gpu_        = true;
                    best_gpu_tier   = tier;
                    best_gpu_score  = score;
                }
            } else if (ap.caps.device_class == DeviceClass::NPU) {
                if (!has_npu_ || ap.peak_int8_gops > npu_prof_.peak_int8_gops) {
                    npu_prof_ = ap;
                    has_npu_  = true;
                }
            }
        }

        // Reset thermal/jitter EMA factors to 1.0
        for (int i = 0; i < 3; ++i) {
            runtime_scale_[i].store(1.0, std::memory_order_relaxed);
        }
    }

    bool has_gpu() const noexcept { return has_gpu_; }
    bool has_npu() const noexcept { return has_npu_; }
    const AcceleratorProfile& gpu_profile() const noexcept { return gpu_prof_; }
    const AcceleratorProfile& npu_profile() const noexcept { return npu_prof_; }

    void set_allowed_mask(std::uint8_t mask) noexcept {
        mask &= kMaskAll;
        allowed_mask_ = (mask == 0) ? kMaskCPU : mask;
    }
    std::uint8_t allowed_mask() const noexcept { return allowed_mask_; }
    bool cpu_allowed() const noexcept { return (allowed_mask_ & kMaskCPU) != 0; }
    bool gpu_allowed() const noexcept { return has_gpu_ && ((allowed_mask_ & kMaskGPU) != 0); }
    bool npu_allowed() const noexcept { return has_npu_ && ((allowed_mask_ & kMaskNPU) != 0); }

    // Closed-loop runtime feedback: call after execution to adapt smoothly to thermal throttling
    void record_timing(DeviceClass dev, double actual_us, double predicted_us) noexcept {
        if (actual_us <= 1.0 || predicted_us <= 1.0) return;
        const int idx = static_cast<int>(dev);
        if (idx < 0 || idx >= 3) return;
        const double ratio = std::clamp(predicted_us / actual_us, 0.35, 1.50);
        const double prev  = runtime_scale_[idx].load(std::memory_order_relaxed);
        const double next  = 0.85 * prev + 0.15 * ratio;
        runtime_scale_[idx].store(std::clamp(next, 0.35, 1.50), std::memory_order_relaxed);
    }

    double runtime_scale(DeviceClass dev) const noexcept {
        const int idx = static_cast<int>(dev);
        return (idx >= 0 && idx < 3) ? runtime_scale_[idx].load(std::memory_order_relaxed) : 1.0;
    }

    // Android / OS thermal headroom guard (0.0 = cool, 1.0 = throttling threshold)
    void set_thermal_headroom(float headroom) noexcept {
        if (headroom <= 0.0f) return;
        thermal_headroom_.store(std::clamp(headroom, 0.0f, 1.5f), std::memory_order_relaxed);
        // If approaching thermal ceiling (> 0.85), gently derate GPU/NPU so CPU+GPU stay below hard throttle
        if (headroom > 0.85f) {
            double derate = std::clamp(1.0 - (static_cast<double>(headroom) - 0.85) * 1.2, 0.45, 1.0);
            runtime_scale_[1].store(std::min(runtime_scale_[1].load(std::memory_order_relaxed), derate), std::memory_order_relaxed);
            runtime_scale_[2].store(std::min(runtime_scale_[2].load(std::memory_order_relaxed), derate), std::memory_order_relaxed);
        }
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

    void record_resident_forward(std::uint64_t linear_ops, std::uint64_t rows) const noexcept {
        total_ops_.fetch_add(linear_ops, std::memory_order_relaxed);
        gpu_ops_.fetch_add(linear_ops, std::memory_order_relaxed);
        total_rows_.fetch_add(rows, std::memory_order_relaxed);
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

        const double cpu_bw = std::max(1.0, hw_.mem_bw_gbps);
        const double cpu_gf = std::max(1.0, std::max(hw_.peak_gflops, hw_.vnni_peak_gflops));

        std::size_t total_model_bytes = fp.lm_head_bytes;
        for (std::size_t b : fp.layer_weight_bytes) total_model_bytes += b;

        const double gpu_bw = use_gpu_hw ? std::max(1.0, gpu_prof_.mem_bw_gbps * std::clamp(gpu_prof_.thermal_derate, 0.4, 1.0)) : 0.0;
        const double gpu_gf = use_gpu_hw ? std::max({1.0, gpu_prof_.peak_fp16_gflops, gpu_prof_.peak_bf16_gflops, gpu_prof_.peak_fp32_gflops}) : 0.0;
        const bool gpu_faster_than_cpu = use_gpu_hw && (!use_cpu_hw || (gpu_bw > cpu_bw * 1.15) || (gpu_gf > cpu_gf * 1.15));

        if (!gpu_faster_than_cpu && !use_npu_hw) {
            plan.predicted_decode_ms  = (static_cast<double>(total_model_bytes) / (cpu_bw * 1e9)) * 1e3;
            plan.predicted_prefill_ms = plan.predicted_decode_ms;
            return plan;
        }

        if (use_gpu_hw) {
            plan.gpu_backend = gpu_prof_.caps.backend;
            const std::size_t cap_bytes = gpu_prof_.caps.global_mem_mb * 1024ull * 1024ull;
            plan.gpu_budget_bytes = (free_gpu_bytes > 0)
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

        // Tier 1: Fill GPU VRAM greedily (layers 0..k-1 + activation workspace + optional lm_head)
        std::size_t next_layer = 0;
        if (gpu_faster_than_cpu && plan.gpu_budget_bytes > fp.activation_workspace_bytes) {
            std::size_t used = fp.activation_workspace_bytes;
            while (next_layer < L) {
                const std::size_t need = fp.layer_weight_bytes[next_layer] + fp.kv_bytes_per_layer;
                if (used + need > plan.gpu_budget_bytes) break;
                used += need;
                ++plan.gpu_layers;
                ++next_layer;
            }
            if (fp.lm_head_gpu_supported && fp.lm_head_bytes > 0 &&
                next_layer == L && (used + fp.lm_head_bytes <= plan.gpu_budget_bytes)) {
                used += fp.lm_head_bytes;
                plan.lm_head_on_gpu = true;
            }
            if (plan.gpu_layers > 0) {
                plan.gpu_used_bytes = used;
            } else {
                plan.gpu_used_bytes = 0;
            }
        }

        // Tier 2: Overflow remaining layers into NPU if available
        if (next_layer < L && use_npu_hw && plan.npu_budget_bytes > 0) {
            std::size_t used_npu = 0;
            while (next_layer < L) {
                const std::size_t need = fp.layer_weight_bytes[next_layer] + fp.kv_bytes_per_layer;
                if (used_npu + need > plan.npu_budget_bytes) break;
                used_npu += need;
                ++plan.npu_layers;
                ++next_layer;
            }
            plan.npu_used_bytes = used_npu;
        }

        // Tier 3: Overflow tail layers + any non-GPU lm_head onto CPU
        plan.cpu_layers = L - plan.gpu_layers - plan.npu_layers;
        if (plan.gpu_layers == L && plan.lm_head_on_gpu) {
            plan.mode = PlacementMode::GpuResidentFull;
        } else if (plan.gpu_layers > 0 || plan.npu_layers > 0) {
            plan.mode = PlacementMode::TieredGpuNpuCpu;
        } else {
            plan.mode = PlacementMode::CpuOnly;
        }

        // Roofline decode / prefill latency estimate
        std::size_t gpu_wt = plan.lm_head_on_gpu ? fp.lm_head_bytes : 0;
        for (std::size_t i = 0; i < plan.gpu_layers; ++i) gpu_wt += fp.layer_weight_bytes[i];
        std::size_t npu_wt = 0;
        for (std::size_t i = plan.gpu_layers; i < plan.gpu_layers + plan.npu_layers; ++i) npu_wt += fp.layer_weight_bytes[i];
        std::size_t cpu_wt = plan.lm_head_on_gpu ? 0 : fp.lm_head_bytes;
        for (std::size_t i = plan.gpu_layers + plan.npu_layers; i < L; ++i) cpu_wt += fp.layer_weight_bytes[i];

        const double npu_bw = has_npu_ ? std::max(1.0, npu_prof_.mem_bw_gbps) : cpu_bw;
        const double t_gpu_dec_ms = (gpu_wt > 0 && gpu_bw > 0.0) ? (static_cast<double>(gpu_wt) / (gpu_bw * 1e9)) * 1e3 : 0.0;
        const double t_npu_dec_ms = (npu_wt > 0) ? (static_cast<double>(npu_wt) / (npu_bw * 1e9)) * 1e3 : 0.0;
        const double t_cpu_dec_ms = (cpu_wt > 0) ? (static_cast<double>(cpu_wt) / (cpu_bw * 1e9)) * 1e3 : 0.0;
        plan.predicted_decode_ms  = t_gpu_dec_ms + t_npu_dec_ms + t_cpu_dec_ms;

        // Rough 1-token vs prefill-45 ratio for compute estimate
        const double flops_per_wt_elem = (fp.hidden_size > 0) ? 90.0 : 90.0; // 2*M*elems (M=45)
        (void)flops_per_wt_elem;
        const double gpu_pref_gf = (gpu_gf > 0.0) ? gpu_gf : cpu_gf;
        plan.predicted_prefill_ms = std::max(plan.predicted_decode_ms,
            (gpu_wt > 0 ? (static_cast<double>(gpu_wt) * 2.0 * 45.0 / (gpu_pref_gf * 1e9)) * 1e3 : 0.0)
            + (cpu_wt > 0 ? (static_cast<double>(cpu_wt) * 2.0 * 45.0 / (cpu_gf * 1e9)) * 1e3 : 0.0));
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

        const bool cpu_packed_fmt = (fmt == WeightFormat::Q8_VNNI4 || fmt == WeightFormat::BF16_VNNI2 ||
                                     fmt == WeightFormat::BF16_PACKED || fmt == WeightFormat::F32_PACKED);
        const bool gpu_unsupported =
            cpu_packed_fmt ||
            (gpu_prof_.caps.backend == BackendKind::CUDA &&
             (fmt == WeightFormat::F32 || fmt == WeightFormat::GGUF_Q5_K));
        const bool use_cpu = cpu_allowed();
        const bool use_gpu = allow_gpu && gpu_allowed() && !gpu_unsupported;
        const bool use_npu = allow_npu && npu_allowed() && !cpu_packed_fmt;

        const double bytes_per_wt = weight_bytes_per_elem(fmt);
        const double row_bytes    = static_cast<double>(K) * bytes_per_wt;
        const double in_bytes     = static_cast<double>(M) * static_cast<double>(K) * 2.0; // bf16
        const double out_row_b    = static_cast<double>(M) * 2.0;                         // bf16 per output row

        // Baseline CPU-only prediction (subset = {CPU})
        double cpu_c = 0.0, cpu_s = 0.0;
        device_cost_terms(0, kMaskCPU, M, K, fmt, row_bytes, in_bytes, out_row_b, cpu_c, cpu_s);
        const double t_cpu_only = cpu_c + static_cast<double>(N) * cpu_s;
        best.cpu_only_us  = t_cpu_only;
        best.predicted_us = t_cpu_only;
        best.speedup_est  = 1.0;
        best.compute_bound = is_compute_bound_cpu(M, N, K, fmt);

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
                for (int d = 0; d < 3; ++d) {
                    if ((active & (1u << d)) == 0) continue;
                    device_cost_terms(d, active, M, K, fmt, row_bytes, in_bytes, out_row_b, c[d], s[d]);
                    if (s[d] <= 1e-12) s[d] = 1e-12;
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

        if (best_mask == 0 || best_mask == kMaskCPU) return best;

        // Quantize row counts to row_align multiples (preserving exact sum == N)
        const std::size_t align = std::max<std::size_t>(1, row_align);
        auto round_rows = [&](double a) -> std::size_t {
            std::size_t raw = static_cast<std::size_t>(std::llround(a * static_cast<double>(N)));
            if (raw == 0) return 0;
            std::size_t snapped = ((raw + align / 2) / align) * align;
            if (snapped == 0 && raw > 0) snapped = std::min(N, align);
            return std::min(N, snapped);
        };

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

        best.alpha_npu = static_cast<double>(n_npu) / static_cast<double>(N);
        best.alpha_gpu = static_cast<double>(n_gpu) / static_cast<double>(N);
        best.alpha_cpu = static_cast<double>(n_cpu) / static_cast<double>(N);

        best.predicted_us = best_time;
        best.cpu_only_us  = t_cpu_only;
        best.speedup_est  = (best_time > 1e-6) ? (t_cpu_only / best_time) : 1.0;
        best.gpu_backend  = gpu_prof_.caps.backend;
        best.npu_backend  = npu_prof_.caps.backend;
        return best;
    }

private:
    static double weight_bytes_per_elem(WeightFormat fmt) noexcept {
        switch (fmt) {
            case WeightFormat::GGUF_Q4_0:
            case WeightFormat::GGUF_Q4_K:   return 0.5625;
            case WeightFormat::GGUF_Q5_0:
            case WeightFormat::GGUF_Q5_K:   return 0.6875;
            case WeightFormat::GGUF_Q6_K:   return 0.8203;
            case WeightFormat::GGUF_Q8_0:
            case WeightFormat::Q8_VNNI4:
            case WeightFormat::INT8_SCALED:
            case WeightFormat::FP8_E4M3:    return 1.0625;
            case WeightFormat::F32:
            case WeightFormat::F32_PACKED:  return 4.0;
            default:                        return 2.0; // BF16 / F16
        }
    }

    static bool is_int_quant(WeightFormat fmt) noexcept {
        return fmt == WeightFormat::GGUF_Q8_0 || fmt == WeightFormat::Q8_VNNI4 ||
               fmt == WeightFormat::INT8_SCALED || fmt == WeightFormat::GGUF_Q4_0 ||
               fmt == WeightFormat::GGUF_Q5_0 || fmt == WeightFormat::GGUF_Q4_K ||
               fmt == WeightFormat::GGUF_Q5_K || fmt == WeightFormat::GGUF_Q6_K;
    }

    static bool is_q4_quant(WeightFormat fmt) noexcept {
        return fmt == WeightFormat::GGUF_Q4_0 || fmt == WeightFormat::GGUF_Q4_K;
    }

    bool is_compute_bound_cpu(std::size_t M, std::size_t N, std::size_t K, WeightFormat fmt) const noexcept {
        const double wb = weight_bytes_per_elem(fmt);
        const double bytes = static_cast<double>(M) * K * 2.0 + static_cast<double>(N) * K * wb + static_cast<double>(M) * N * 2.0;
        const double flops = 2.0 * static_cast<double>(M) * N * K;
        const double ai    = flops / std::max(1.0, bytes);
        const double ridge = is_int_quant(fmt) ? std::max(1.0, hw_.ridge_ai_q8) : std::max(1.0, hw_.ridge_ai_bf16);
        return ai >= ridge;
    }

    static const char* dtype_profile_key(WeightFormat fmt) noexcept {
        switch (fmt) {
            case WeightFormat::F32:
            case WeightFormat::F32_PACKED:  return "f32";
            case WeightFormat::BF16:
            case WeightFormat::BF16_PACKED:
            case WeightFormat::F16:         return "bf16";
            case WeightFormat::BF16_VNNI2:  return "bf16_vnni2";
            case WeightFormat::GGUF_Q8_0:
            case WeightFormat::INT8_SCALED:
            case WeightFormat::FP8_E4M3:    return "q8_0";
            case WeightFormat::Q8_VNNI4:    return "q8_vnni4";
            case WeightFormat::GGUF_Q5_0:   return "q5_0";
            case WeightFormat::GGUF_Q4_0:   return "q4_0";
            case WeightFormat::GGUF_Q4_K:   return "q4_k";
            case WeightFormat::GGUF_Q5_K:   return "q5_k";
            case WeightFormat::GGUF_Q6_K:   return "q6_k";
            default:                        return "";
        }
    }

    const HardwareProfile::DtypeRooflineEntry* find_dtype_roofline(WeightFormat fmt) const noexcept {
        const char* key = dtype_profile_key(fmt);
        if (!key[0]) return nullptr;
        for (const auto& dr : hw_.dtype_rooflines) {
            if (dr.dtype == key) return &dr;
        }
        return nullptr;
    }

    const ContentionEntry* find_contention(std::uint8_t subset_mask) const noexcept {
        for (const auto& ce : hw_.contention_matrix) {
            if (ce.subset_mask == subset_mask) return &ce;
        }
        return nullptr;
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
                           double& out_s_us_per_row) const noexcept {
        const double scale = runtime_scale(static_cast<DeviceClass>(d));
        const auto* ce = find_contention(active_mask);
        const auto* dr = find_dtype_roofline(fmt);

        if (d == 0) {
            // CPU
            double peak_gf = is_int_quant(fmt)
                ? std::max(1.0, hw_.vnni_peak_gflops > 0.0 ? hw_.vnni_peak_gflops : hw_.peak_gflops)
                : std::max(1.0, hw_.peak_gflops);
            if (dr && dr->cpu_prefill_gflops > 0.0) {
                peak_gf = dr->cpu_prefill_gflops;
            }
            double bw_gbps = std::max(1.0, hw_.mem_bw_gbps);
            if (dr && dr->cpu_decode_gbps > 0.0) {
                bw_gbps = std::max(bw_gbps * 0.5, dr->cpu_decode_gbps);
            }

            if (ce) {
                if (ce->cpu_eff_gflops > 0.0) {
                    const double ratio = ce->cpu_eff_gflops / std::max(1.0, hw_.peak_gflops);
                    peak_gf *= std::clamp(ratio, 0.25, 1.0);
                }
                if (ce->cpu_eff_bw_gbps > 0.0) bw_gbps = ce->cpu_eff_bw_gbps;
            } else if ((active_mask & (kMaskGPU | kMaskNPU)) != 0) {
                // Conservative UMA bandwidth contention model when contention matrix not yet profiled
                const bool uma_active = ((active_mask & kMaskGPU) && gpu_prof_.caps.is_uma) ||
                                        ((active_mask & kMaskNPU) && npu_prof_.caps.is_uma);
                if (uma_active) {
                    int n_uma = 1 + (((active_mask & kMaskGPU) && gpu_prof_.caps.is_uma) ? 1 : 0)
                                  + (((active_mask & kMaskNPU) && npu_prof_.caps.is_uma) ? 1 : 0);
                    bw_gbps /= (0.65 * static_cast<double>(n_uma) + 0.35);
                }
            }

            peak_gf *= scale;
            bw_gbps *= scale;

            // CPU barrier overhead (~0.8 us for multithreaded dispatch)
            out_c_us = 0.8;
            const double flops_per_row = 2.0 * static_cast<double>(M) * static_cast<double>(K);
            const double t_comp_us     = (flops_per_row / (peak_gf * 1e9)) * 1e6;
            const double t_mem_us      = (row_bytes / (bw_gbps * 1e9)) * 1e6;
            out_s_us_per_row           = std::max(t_comp_us, t_mem_us);
            return;
        }

        const AcceleratorProfile& ap = (d == 1) ? gpu_prof_ : npu_prof_;
        double peak_gf = 0.0;
        if (dr && d == 1 && dr->gpu_prefill_gflops > 0.0)       peak_gf = dr->gpu_prefill_gflops;
        else if (dr && d == 2 && dr->npu_prefill_gflops > 0.0)  peak_gf = dr->npu_prefill_gflops;
        else if (is_q4_quant(fmt) && ap.peak_int4_gops > 0.0)  peak_gf = ap.peak_int4_gops;
        else if (is_int_quant(fmt) && ap.peak_int8_gops > 0.0) peak_gf = ap.peak_int8_gops;
        else if (ap.peak_fp16_gflops > 0.0)                    peak_gf = ap.peak_fp16_gflops;
        else if (ap.peak_bf16_gflops > 0.0)                    peak_gf = ap.peak_bf16_gflops;
        else                                                   peak_gf = std::max(1.0, ap.peak_fp32_gflops);

        double bw_gbps = std::max(1.0, ap.mem_bw_gbps);
        if (dr && d == 1 && dr->gpu_decode_gbps > 0.0) {
            bw_gbps = dr->gpu_decode_gbps;
        }

        if (ce) {
            const double ce_gf = (d == 1) ? ce->gpu_eff_gflops : ce->npu_eff_gflops;
            const double ce_bw = (d == 1) ? ce->gpu_eff_bw_gbps : ce->npu_eff_bw_gbps;
            const double base_gf = std::max(1.0, ap.peak_fp16_gflops > 0.0 ? ap.peak_fp16_gflops : ap.peak_fp32_gflops);
            if (ce_gf > 0.0) peak_gf *= std::clamp(ce_gf / base_gf, 0.25, 1.0);
            if (ce_bw > 0.0) bw_gbps = ce_bw;
        } else if (ap.caps.is_uma && active_mask != (1u << d)) {
            int n_uma = ((active_mask & kMaskCPU) ? 1 : 0)
                      + (((active_mask & kMaskGPU) && gpu_prof_.caps.is_uma) ? 1 : 0)
                      + (((active_mask & kMaskNPU) && npu_prof_.caps.is_uma) ? 1 : 0);
            if (n_uma > 1) bw_gbps /= (0.65 * static_cast<double>(n_uma) + 0.35);
        }

        peak_gf *= std::clamp(ap.thermal_derate, 0.4, 1.0) * scale;
        bw_gbps *= std::clamp(ap.thermal_derate, 0.4, 1.0) * scale;

        // Fixed overhead: launch + sync + H2D (or UMA cache flush)
        double h2d_us = 0.0;
        double d2h_us_per_row = 0.0;
        if (ap.caps.is_uma && ap.caps.supports_zero_copy) {
            h2d_us = ap.cache_flush_us;
            d2h_us_per_row = 0.0;
        } else {
            const double h2d_bw = std::max(1.0, ap.h2d_bw_gbps > 0.0 ? ap.h2d_bw_gbps : 12.0);
            const double d2h_bw = std::max(1.0, ap.d2h_bw_gbps > 0.0 ? ap.d2h_bw_gbps : 12.0);
            h2d_us         = (in_bytes / (h2d_bw * 1e9)) * 1e6;
            d2h_us_per_row = (out_row_b / (d2h_bw * 1e9)) * 1e6;
        }

        out_c_us = ap.launch_latency_us + ap.sync_latency_us + h2d_us;
        const double flops_per_row = 2.0 * static_cast<double>(M) * static_cast<double>(K);
        const double t_comp_us     = (flops_per_row / (peak_gf * 1e9)) * 1e6;
        const double t_mem_us      = (row_bytes / (bw_gbps * 1e9)) * 1e6;
        out_s_us_per_row           = std::max(t_comp_us, t_mem_us) + d2h_us_per_row;
    }

    HardwareProfile    hw_;
    std::uint8_t       allowed_mask_ = kMaskAll;
    bool               has_gpu_ = false;
    bool               has_npu_ = false;
    AcceleratorProfile gpu_prof_;
    AcceleratorProfile npu_prof_;
    std::array<std::atomic<double>, 3> runtime_scale_{};
    std::atomic<float> thermal_headroom_{0.0f};
    mutable std::atomic<std::uint64_t> total_ops_{0};
    mutable std::atomic<std::uint64_t> gpu_ops_{0};
    mutable std::atomic<std::uint64_t> npu_ops_{0};
    mutable std::atomic<std::uint64_t> total_rows_{0};
    mutable std::atomic<std::uint64_t> gpu_rows_{0};
    mutable std::atomic<std::uint64_t> npu_rows_{0};
};

} // namespace drex::hal
