#pragma once

#include "drex/core/compiled_config.hpp"
#include "drex/core/hw_profile.hpp"

#include <algorithm>
#include <cstddef>

namespace drex {

struct OpPlan {
    std::size_t num_threads = 1;
    std::size_t mc = 64;
    std::size_t nc = 256;
    std::size_t kc = 256;
    std::size_t mr = 4;
    std::size_t nr = 4;
    std::size_t min_grain = 1;
    std::size_t prefetch_bytes = 256;
    bool compute_bound = false;
    cfg::MachineTier tier = cfg::kMachineTier;
};

// ============================================================================
// Dynamic Runtime Planner
// Uses the probed/autotuned HardwareProfile (drex_hw_profile.json) to compute
// optimal tile blocking, microkernel selection, and thread count for ANY
// operator shape (M, N, K) on the running hardware. Zero hardcoded models!
// ============================================================================
class RuntimePlanner {
public:
    explicit RuntimePlanner(HardwareProfile profile) noexcept
        : hw_(std::move(profile)) {}

    const HardwareProfile& hw() const noexcept { return hw_; }

    double ridge_ai_bf16() const noexcept {
        return hw_.ridge_ai_bf16 > 0.0
            ? hw_.ridge_ai_bf16
            : static_cast<double>(cfg::kRidgeAiBf16X100) / 100.0;
    }

    double ridge_ai_q8() const noexcept {
        return hw_.ridge_ai_q8 > 0.0
            ? hw_.ridge_ai_q8
            : static_cast<double>(cfg::kRidgeAiQ8X100) / 100.0;
    }

    bool is_compute_bound(std::size_t M, std::size_t N, std::size_t K,
                          bool is_quant_8_or_4 = false) const noexcept {
        if (M == 0 || N == 0 || K == 0) return false;
        const double w_bytes = is_quant_8_or_4 ? 1.0 : 2.0;
        const double bytes = static_cast<double>(M) * K * 2.0
                           + static_cast<double>(N) * K * w_bytes
                           + static_cast<double>(M) * N * 2.0;
        const double flops = 2.0 * static_cast<double>(M) * N * K;
        const double ai = flops / std::max(1.0, bytes);
        const double ridge = is_quant_8_or_4 ? ridge_ai_q8() : ridge_ai_bf16();
        return ai >= ridge;
    }

    OpPlan plan_gemm(std::size_t M, std::size_t N, std::size_t K) const noexcept {
        OpPlan p;
        p.tier = hw_.machine_tier;
        if constexpr (cfg::kHasCompiledProfile) {
            p.mr = cfg::kMr;
            p.nr = cfg::kNr;
            p.prefetch_bytes = cfg::kPrefetchBytes;
        } else {
            p.mr = hw_.gemm_mr;
            p.nr = hw_.gemm_nr;
            p.prefetch_bytes = hw_.prefetch_distance_bytes;
        }

        if (M == 1) {
            return plan_gemv(N, K);
        }

        // Clamp blocking tiles to problem dimensions and hardware cache limits
        constexpr std::size_t cfg_kc = cfg::kHasCompiledProfile ? cfg::kKc : 0;
        constexpr std::size_t cfg_mc = cfg::kHasCompiledProfile ? cfg::kMc : 0;
        constexpr std::size_t cfg_nc = cfg::kHasCompiledProfile ? cfg::kNc : 0;
        p.kc = std::min(K, cfg_kc ? cfg_kc : hw_.tile_kc);
        p.mc = std::min(M, cfg_mc ? cfg_mc : hw_.tile_mc);
        p.nc = std::min(N, cfg_nc ? cfg_nc : hw_.tile_nc);

        // Align NC to microkernel NR for clean vectorization
        if (p.nc >= p.nr) p.nc = (p.nc / p.nr) * p.nr;
        if (p.mc == 0) p.mc = M;
        if (p.nc == 0) p.nc = N;
        if (p.kc == 0) p.kc = K;

        p.compute_bound = is_compute_bound(M, N, K, false);

        // Compute total FLOPs = 2*M*N*K; avoid waking threads for tiny ops
        const double flops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
        std::size_t max_t = p.compute_bound
            ? (hw_.optimal_gemm_threads > 0 ? hw_.optimal_gemm_threads : hw_.physical_cores)
            : (hw_.optimal_gemv_threads > 0 ? hw_.optimal_gemv_threads : hw_.physical_cores);
        if (p.compute_bound && hw_.optimal_gemm_threads == 0 && hw_.physical_cores > max_t) {
            max_t = hw_.physical_cores;
        }
        // On HighEndServer / multi-socket systems, large GEMMs need all sockets for both BW & FLOPs unless user pinned DREX_THREADS
        if (hw_.optimal_gemm_threads == 0 && hw_.machine_tier == cfg::MachineTier::HighEndServer && (N * K * 2 > hw_.l3_bytes)) {
            max_t = std::max(max_t, hw_.physical_cores);
        }
        if (flops < 2e5) {
            p.num_threads = 1;
        } else {
            std::size_t n_blocks = (N + p.nr - 1) / p.nr;
            p.num_threads = std::clamp<std::size_t>(n_blocks, 1, max_t);
        }

        // Dynamic grain in N-rows (multiple of NR) scaled by Roofline regime & machine tier
        if (p.compute_bound && hw_.machine_tier != cfg::MachineTier::LowEnd) {
            p.min_grain = std::max<std::size_t>(p.nr, 8);
        } else {
            p.min_grain = std::max<std::size_t>(p.nr, 16);
        }
        return p;
    }

    OpPlan plan_gemv(std::size_t N, std::size_t K) const noexcept {
        return plan_gemv_bytes(N, K, K * 2);
    }

    // Byte-aware GEMV planner: preserves drex_probe's autotuned NR & prefetch distance while
    // scaling thread count accurately for small matrices and 4-bit/8-bit quantized rows.
    OpPlan plan_gemv_bytes(std::size_t N, std::size_t K, std::size_t row_bytes) const noexcept {
        OpPlan p;
        p.tier = hw_.machine_tier;
        p.compute_bound = false;
        p.mr = 1;
        if constexpr (cfg::kHasCompiledProfile) {
            p.nr = cfg::kGemvNr;
            p.kc = std::min(K, cfg::kKc);
            p.nc = std::min(N, cfg::kNc);
            p.prefetch_bytes = cfg::kPrefetchBytes;
        } else {
            p.nr = hw_.gemv_nr;
            p.kc = std::min(K, hw_.tile_kc);
            p.nc = std::min(N, hw_.tile_nc);
            p.prefetch_bytes = hw_.prefetch_distance_bytes;
        }
        p.mc = 1;

        std::size_t max_t = hw_.optimal_gemv_threads > 0 ? hw_.optimal_gemv_threads : hw_.physical_cores;
        if (hw_.optimal_gemv_threads == 0 && hw_.machine_tier == cfg::MachineTier::HighEndServer && (N * row_bytes > hw_.l3_bytes)) {
            max_t = std::max(max_t, hw_.physical_cores);
        }
        std::size_t bytes = N * row_bytes;
        if (bytes < 16 * 1024) {
            p.num_threads = 1;
        } else if (bytes < 48 * 1024) {
            p.num_threads = std::min<std::size_t>(2, std::max<std::size_t>(1, N / 16));
            p.num_threads = std::min(p.num_threads, max_t);
        } else {
            std::size_t useful = std::max<std::size_t>(1, N / 16);
            p.num_threads = std::clamp<std::size_t>(useful, 1, max_t);
        }
        p.min_grain = (hw_.machine_tier == cfg::MachineTier::HighEndServer && N >= 1024)
            ? std::max<std::size_t>(p.nr * 2, 32)
            : std::max<std::size_t>(p.nr * 2, 16);
        return p;
    }

    OpPlan plan_attention(std::size_t num_heads, std::size_t seq_len) const noexcept {
        OpPlan p;
        std::size_t max_t = hw_.optimal_gemm_threads > 0 ? hw_.optimal_gemm_threads : hw_.physical_cores;
        const std::size_t kv_ops = num_heads * std::max<std::size_t>(1, seq_len);
        if (kv_ops < 2048) {
            // Short-context decode fits in L1/L2 (~2 us); run inline on P-core 0 without barrier overhead!
            p.num_threads = 1;
        } else if (kv_ops < 8192) {
            p.num_threads = std::clamp<std::size_t>(num_heads, 1, std::min<std::size_t>(2, max_t));
        } else {
            p.num_threads = std::clamp<std::size_t>(num_heads, 1, max_t);
        }
        p.min_grain = std::max<std::size_t>(1, num_heads / std::max<std::size_t>(1, p.num_threads * 2));
        // Flash-attention K/V block size chosen to keep Q_tile + K_block + V_block in L1/L2
        p.kc = std::clamp<std::size_t>(hw_.l1d_bytes / 512, 32, 128);
        return p;
    }

    OpPlan plan_elementwise(std::size_t rows, std::size_t cols) const noexcept {
        OpPlan p;
        std::size_t max_t = hw_.physical_cores;
        if (rows <= 1 || rows * cols < 16384) {
            p.num_threads = 1;
        } else {
            p.num_threads = std::clamp<std::size_t>(rows, 1, max_t);
        }
        p.min_grain = 1;
        return p;
    }

    void set_hetero_hook(void* ctx, void (*fn)(void*, void*, void*, const void*, const float*, const RuntimePlanner&, void*)) noexcept {
        hetero_ctx_ = ctx;
        hetero_fn_  = fn;
    }
    void* hetero_ctx() const noexcept { return hetero_ctx_; }
    void (*hetero_fn() const noexcept)(void*, void*, void*, const void*, const float*, const RuntimePlanner&, void*) {
        return hetero_fn_;
    }

    using FlashGqaHookFn = bool (*)(void*, void*, const void*, const void*, const void*,
                                    std::size_t, std::size_t, std::size_t,
                                    std::size_t, std::size_t, std::size_t);
    void set_flash_gqa_hook(void* ctx, FlashGqaHookFn fn) noexcept {
        flash_gqa_ctx_ = ctx;
        flash_gqa_fn_  = fn;
    }
    void*          flash_gqa_ctx() const noexcept { return flash_gqa_ctx_; }
    FlashGqaHookFn flash_gqa_fn()  const noexcept { return flash_gqa_fn_; }

    void  set_hetero_planner_ptr(void* p) noexcept { hetero_planner_ptr_ = p; }
    void* hetero_planner_ptr() const noexcept { return hetero_planner_ptr_; }

    // Profile-guided CPU VNNI-4 weight resolver (used by fused QKV, fused SwiGLU, and linear ops)
    using CpuVnniResolveFn = const void* (*)(void* ctx, const void* weight, std::size_t M,
                                             const RuntimePlanner& planner, void* pool);
    void set_cpu_vnni_hook(void* ctx, CpuVnniResolveFn fn) noexcept {
        cpu_vnni_ctx_ = ctx;
        cpu_vnni_fn_  = fn;
    }
    const void* resolve_cpu_vnni(const void* weight, std::size_t M, void* pool) const noexcept {
        return cpu_vnni_fn_ ? cpu_vnni_fn_(cpu_vnni_ctx_, weight, M, *this, pool) : weight;
    }

    // Returns true when an op should execute via fused CPU kernels (QKV / Gate+Up+SwiGLU)
    // instead of splitting into separate multi-device dispatches.
    using PreferFusedCpuFn = bool (*)(void* ctx, std::size_t M, std::size_t N, std::size_t K, std::uint8_t fmt);
    void set_prefer_fused_cpu_hook(void* ctx, PreferFusedCpuFn fn) noexcept {
        prefer_fused_cpu_ctx_ = ctx;
        prefer_fused_cpu_fn_  = fn;
    }
    bool prefers_fused_cpu(std::size_t M, std::size_t N, std::size_t K, std::uint8_t fmt) const noexcept {
        if (hetero_fn_ == nullptr) return true;
        return prefer_fused_cpu_fn_ ? prefer_fused_cpu_fn_(prefer_fused_cpu_ctx_, M, N, K, fmt) : false;
    }

private:
    HardwareProfile hw_;
    void* hetero_ctx_ = nullptr;
    void (*hetero_fn_)(void*, void*, void*, const void*, const float*, const RuntimePlanner&, void*) = nullptr;
    void*          flash_gqa_ctx_ = nullptr;
    FlashGqaHookFn flash_gqa_fn_  = nullptr;
    void*          hetero_planner_ptr_ = nullptr;
    void*            cpu_vnni_ctx_ = nullptr;
    CpuVnniResolveFn cpu_vnni_fn_  = nullptr;
    void*            prefer_fused_cpu_ctx_ = nullptr;
    PreferFusedCpuFn prefer_fused_cpu_fn_  = nullptr;
};

} // namespace drex
