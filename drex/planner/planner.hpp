#pragma once

#include "drex/profiler/compiled_config.hpp"
#include "drex/profiler/hw_profile.hpp"
#include "drex/common/weight_format.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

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

    // ---- Schema v6 profile-driven kernel parameters ----
    WeightFormat fmt             = WeightFormat::Empty;
    std::size_t  k_unroll        = 4;     // GEMV K-loop vector unroll
    PrefetchHint prefetch_hint   = PrefetchHint::T0;
    bool         l1d_aliased     = false; // row stride is a multiple of the L1d way size
    std::size_t  kb_blocks       = 0;     // VNNI4 panel K-tile in 32-elem blocks (0 = no K tiling)
    std::size_t  panel_step      = 0;     // VNNI4 N-panel step (0 = kernel default)
    bool         swiglu_contiguous = true;
    bool         direct_bf16_act = false;
    // Attention
    std::size_t  attn_tile_bc        = 32;
    std::size_t  split_kv_min_len    = 256;
    std::size_t  split_kv_max_splits = 16;
};

class HeadScreen;

// ============================================================================
// Dynamic Runtime Planner
// Uses the probed/autotuned HardwareProfile (drex_hw_profile.json) to compute
// optimal tile blocking, microkernel selection, and thread count for ANY
// operator shape (M, N, K) on the running hardware. Zero hardcoded models!
// ============================================================================
class RuntimePlanner {
public:
    explicit RuntimePlanner(HardwareProfile profile) noexcept
        : hw_(std::move(profile)) {
        rebuild_policy_table();
    }

    const HardwareProfile& hw() const noexcept { return hw_; }

    // O(1) per-format CPU kernel policy (indexed table built once at construction; no string lookups)
    const CpuDtypeKernelPolicy& policy(WeightFormat fmt) const noexcept {
        const std::size_t i = static_cast<std::size_t>(fmt);
        return policy_[i < kNumWeightFormats ? i : 0];
    }

    // Re-derive the indexed policy table (call after mutating hw() through a copy, e.g. autotuning trials)
    void rebuild_policy_table() noexcept {
        for (std::size_t i = 0; i < kNumWeightFormats; ++i) {
            const char* key = weight_format_profile_key(static_cast<WeightFormat>(i));
            policy_[i] = hw_.cpu_policy(key[0] ? key : "bf16");
        }
    }

    // Override a single format's policy (used by drex_probe sweeps and parity tests)
    void set_policy(WeightFormat fmt, const CpuDtypeKernelPolicy& pol) noexcept {
        const std::size_t i = static_cast<std::size_t>(fmt);
        if (i < kNumWeightFormats) policy_[i] = pol;
    }

    // ------------------------------------------------------------------------
    // Per-shape policies installed from a validated strategy. They take precedence over the
    // per-format policy for exactly (fmt, N, K, single-token or batched). Install them only
    // between requests; lookups are O(1), allocation free, and skipped when none exist.
    // N and K are the values passed to plan_linear_for_format (fused QKV: summed N).
    // ------------------------------------------------------------------------
    static constexpr std::size_t kMaxShapePolicies = 48;

    // Returns false when the table is full (the per-format policy then stays in effect)
    bool set_shape_policy(WeightFormat fmt, std::size_t N, std::size_t K, bool single_token,
                          const CpuDtypeKernelPolicy& pol) noexcept {
        fmt = file_format(fmt);
        for (std::size_t probe = 0, i = shape_slot(fmt, N, K, single_token); probe < kShapeSlots;
             ++probe, i = (i + 1) % kShapeSlots) {
            ShapePolicy& s = shapes_[i];
            if (s.used && !s.matches(fmt, N, K, single_token)) continue;
            if (!s.used) {
                if (shape_count_ >= kMaxShapePolicies) return false;
                ++shape_count_;
            }
            s = ShapePolicy{true, single_token, fmt, N, K, pol};
            return true;
        }
        return false;
    }
    // Threads for work limited by arithmetic: linear layers of prompts and large batches, attention and
    // element-wise operators. 0 = every core. Slow cores can cost more in waiting, power and heat than they add.
    void set_prompt_threads(std::size_t n) noexcept { prompt_threads_ = n; }
    std::size_t prompt_threads() const noexcept { return prompt_threads_; }
    // Threads for the linear layers of single tokens, which wait for memory. 0 = every core. A few fast cores can saturate the
    // memory; more of them only add waiting and disturb the order in which it is read. A shape's own policy goes first.
    void set_token_threads(std::size_t n) noexcept { token_threads_ = n; }
    std::size_t token_threads() const noexcept { return token_threads_; }

    // Keep CPU kernels and packing, but never hand an operator to an accelerator
    void clear_accelerator_hooks() noexcept {
        set_hetero_hook(nullptr, nullptr);
        set_flash_gqa_hook(nullptr, nullptr);
        set_hetero_planner_ptr(nullptr);
        set_prefer_fused_cpu_hook(nullptr, nullptr);
    }

    void clear_shape_policies() noexcept { shapes_.fill({}); shape_count_ = 0; }
    std::size_t shape_policy_count() const noexcept { return shape_count_; }

    // Effective policy for one operator shape
    const CpuDtypeKernelPolicy& policy_for(WeightFormat fmt, std::size_t M, std::size_t N, std::size_t K) const noexcept {
        const CpuDtypeKernelPolicy* exact = shape_policy(fmt, M, N, K);
        return exact ? *exact : policy(fmt);
    }

    // The policy installed for exactly this shape, or nullptr
    const CpuDtypeKernelPolicy* shape_policy(WeightFormat fmt, std::size_t M, std::size_t N, std::size_t K) const noexcept {
        if (shape_count_ > 0) {
            fmt = file_format(fmt);
            const bool single = M <= 1;
            for (std::size_t probe = 0, i = shape_slot(fmt, N, K, single); probe < kShapeSlots;
                 ++probe, i = (i + 1) % kShapeSlots) {
                const ShapePolicy& s = shapes_[i];
                if (!s.used) break;
                if (s.matches(fmt, N, K, single)) return &s.policy;
            }
        }
        return nullptr;
    }

    // ------------------------------------------------------------------------
    // Profile-driven linear planner: applies the measured per-dtype policy for `fmt`
    // (alias-aware GEMV NR, K-unroll, prefetch distance & hint, GEMM MR/NR/MC/KB,
    // fused-SwiGLU layout, BF16 direct activations) and picks the thread count from the
    // measured fork/join barrier latency vs the predicted single-core time.
    // ------------------------------------------------------------------------
    // `row_bytes` is the weight row stride (drives L1d-way alias detection); `stream_row_bytes`
    // (default = row_bytes) is the bytes streamed per output element (e.g. gate+up for SwiGLU).
    OpPlan plan_linear_for_format(std::size_t M, std::size_t N, std::size_t K,
                                  WeightFormat fmt, std::size_t row_bytes,
                                  std::size_t stream_row_bytes = 0) const noexcept {
        const CpuDtypeKernelPolicy* exact = shape_policy(fmt, M, N, K);
        const CpuDtypeKernelPolicy& pol = exact ? *exact : policy(fmt);
        if (stream_row_bytes == 0) stream_row_bytes = row_bytes;
        OpPlan p = (M <= 1) ? plan_gemv_bytes(N, K, stream_row_bytes) : plan_gemm(M, N, K);
        p.fmt               = fmt;
        p.swiglu_contiguous = pol.swiglu_contiguous;
        p.direct_bf16_act   = pol.direct_bf16_act;
        p.l1d_aliased       = hw_.is_l1d_way_aliased(row_bytes);
        if (M <= 1) {
            // Untuned generic formats keep plan_gemv_bytes' NR / prefetch (compiled AOT or hw) exactly;
            // tuned policies and F16 (dedicated variant kernels) use the per-dtype policy.
            if (pol.tuned || fmt == WeightFormat::F16) {
                p.nr             = std::max<std::size_t>(1, p.l1d_aliased ? pol.gemv_nr_aliased : pol.gemv_nr);
                p.k_unroll       = std::max<std::size_t>(1, pol.k_unroll_for(p.l1d_aliased));
                const auto hint = p.l1d_aliased ? pol.gemv_prefetch_hint_aliased : pol.gemv_prefetch_hint;
                const auto bytes = p.l1d_aliased ? pol.gemv_prefetch_bytes_aliased : pol.gemv_prefetch_bytes;
                p.prefetch_bytes = hint == PrefetchHint::None ? 0 : bytes;
                p.prefetch_hint  = p.prefetch_bytes == 0 ? PrefetchHint::None : hint;
            } else {
                p.k_unroll       = std::max<std::size_t>(1, pol.gemv_k_unroll);
                p.prefetch_hint  = p.prefetch_bytes == 0 ? PrefetchHint::None : PrefetchHint::T0;
            }
            if (exact && pol.gemv_threads > 0) {
                // Measured on this very operator: overrides the bandwidth model in both directions
                p.num_threads = std::clamp<std::size_t>(std::min(N / 16, pol.gemv_threads), 1, hw_.max_tuned_threads());
            } else if (pol.gemv_threads > 0) {
                // A cold F16 sweep measures the team directly. The streaming model can
                // underestimate it when a single core cannot sustain its burst bandwidth.
                if (fmt == WeightFormat::F16 && p.l1d_aliased && N * stream_row_bytes > hw_.l3_bytes) {
                    const auto limit = hw_.optimal_gemv_threads ? hw_.optimal_gemv_threads : hw_.physical_cores;
                    p.num_threads = std::max<std::size_t>(1, std::min({N / 16, limit, pol.gemv_threads}));
                } else {
                    p.num_threads = std::min(p.num_threads, pol.gemv_threads);
                }
            }
            p.min_grain = gemv_grain(p.nr, N);
        } else {
            const bool vnni4 = (fmt == WeightFormat::Q8_VNNI4 || fmt == WeightFormat::Q4_VNNI4);
            // Untuned generic formats keep plan_gemm's blocking (compiled AOT or hw tiles) exactly;
            // tuned policies and formats with dedicated kernels (F16, VNNI-4) use the policy.
            if (pol.tuned || fmt == WeightFormat::F16 || vnni4) {
                p.mr = std::max<std::size_t>(1, pol.gemm_mr);
                p.nr = std::max<std::size_t>(1, pol.gemm_nr);
                if (pol.gemm_mc > 0) p.mc = std::min(M, pol.gemm_mc);
                else if (vnni4)      p.mc = 0;   // resolved below
            }
            p.kb_blocks = pol.gemm_kb_blocks;
            if (vnni4) {
                const std::size_t nbk = K / 32;
                if (p.mc == 0) p.mc = vnni_mc_tile(M, K);
                p.panel_step = (M >= 4 && nbk <= 80) ? 32 : 16;
            }
            if (p.mc == 0) p.mc = std::min(M, std::max<std::size_t>(1, hw_.tile_mc));
        }
        return p;
    }

    // Analytical L2-resident M tile for VNNI-4 panels (used when no gemm_mc was probed).
    // Keeps the active ActBlockQ8 slice L2-resident across all weight panels.
    std::size_t vnni_mc_tile(std::size_t M, std::size_t K) const noexcept {
        if (M <= 32) return M;
        const std::size_t nbk = K / 32;
        if (nbk > 80) return std::min<std::size_t>(M, 192); // K-tiled panels: M tile bounded by c_tile in L2
        constexpr std::size_t kActBlockBytes = 64;          // sizeof(pack::VnniActBlockQ8) (static_assert in quant_weights.hpp)
        const std::size_t row_q8_bytes = std::max<std::size_t>(64, nbk * kActBlockBytes);
        const std::size_t l2_budget = std::max<std::size_t>(128 * 1024, (hw_.l2_bytes * 4) / 10);
        std::size_t mc = l2_budget / row_q8_bytes;
#if defined(__AVX512F__)
        mc = std::clamp<std::size_t>((mc / 12) * 12, 36, 120);
#else
        mc = std::clamp<std::size_t>((mc / 8) * 8, 32, 128);
#endif
        return std::min(M, mc);
    }

    // Should a raw GGUF weight be repacked into its CPU VNNI-4/VNNI-2 layout for this M?
    bool should_pack_vnni(WeightFormat raw_fmt, std::size_t M) const noexcept {
        if (!hw_.pack_vnni) return false;
        const std::size_t min_m = policy(raw_fmt).vnni_pack_min_m;
        return min_m > 0 && M >= min_m;
    }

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
        if (p.compute_bound) max_t = prompt_team(max_t);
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
        if (token_threads_ > 0) max_t = std::min(max_t, token_threads_);
        const std::size_t bytes = N * row_bytes;
        const std::size_t useful = std::max<std::size_t>(1, N / 16);
        if (hw_.threadpool.barrier_latency_us > 0.0 && hw_.threadpool.single_core_gbps > 0.0) {
            // Measured model: T(n) = barrier(n > 1) + bytes / min(n * BW_core, BW_dram_if_cold)
            p.num_threads = threads_for_stream(static_cast<double>(bytes), std::min(useful, max_t));
        } else if (bytes < 16 * 1024) {
            p.num_threads = 1;
        } else if (bytes < 48 * 1024) {
            p.num_threads = std::min<std::size_t>(2, useful);
            p.num_threads = std::min(p.num_threads, max_t);
        } else {
            p.num_threads = std::clamp<std::size_t>(useful, 1, max_t);
        }
        p.min_grain = gemv_grain(p.nr, N);
        return p;
    }

    // Number of threads minimising fork/join barrier + streaming time for `bytes` of data
    std::size_t threads_for_stream(double bytes, std::size_t max_t) const noexcept {
        max_t = std::max<std::size_t>(1, max_t);
        const double bw1 = std::max(0.5, hw_.threadpool.single_core_gbps) * 1e3;   // bytes / us
        const double bw_all = std::max(1.0, hw_.mem_bw_gbps) * 1e3;
        const bool cold = bytes > static_cast<double>(hw_.l3_bytes);
        double best_t = bytes / bw1;
        std::size_t best_n = 1;
        for (std::size_t n = 2; n <= max_t; ++n) {
            double bw = bw1 * static_cast<double>(n);
            if (cold) bw = std::min(bw, bw_all);
            const double t = hw_.threadpool.barrier_latency_us + bytes / bw;
            if (t < best_t * 0.97) { best_t = t; best_n = n; }
        }
        return best_n;
    }

    std::size_t gemv_grain(std::size_t nr, std::size_t N) const noexcept {
        if (hw_.threadpool.gemv_grain_rows > 0) {
            const std::size_t g = hw_.threadpool.gemv_grain_rows;
            return std::max<std::size_t>(nr, (g / std::max<std::size_t>(1, nr)) * std::max<std::size_t>(1, nr));
        }
        return (hw_.machine_tier == cfg::MachineTier::HighEndServer && N >= 1024)
            ? std::max<std::size_t>(nr * 2, 32)
            : std::max<std::size_t>(nr * 2, 16);
    }

    // Round a probed KV tile to the supported {16, 32, 64} set
    static std::size_t snap_tile_bc(std::size_t t) noexcept {
        return t <= 16 ? 16 : (t <= 32 ? 32 : 64);
    }
    // Profiled FlashGQA KV tile (decode / generic / split-KV / paged / quant-KV paths)
    std::size_t attention_tile_bc() const noexcept { return snap_tile_bc(hw_.attention.cpu_tile_bc); }
    // Profiled KV tile for the AVX-512 4-query prefill fast paths (legacy: 64 at hd=64, 32 at hd=128/256)
    std::size_t attention_prefill_tile_bc(std::size_t head_dim) const noexcept {
        if (hw_.attention.cpu_prefill_tile_bc > 0) return snap_tile_bc(hw_.attention.cpu_prefill_tile_bc);
        return head_dim <= 64 ? 64 : 32;
    }

    OpPlan plan_attention(std::size_t num_heads, std::size_t seq_len, std::size_t head_dim = 0) const noexcept {
        OpPlan p;
        p.attn_tile_bc        = snap_tile_bc(hw_.attention.cpu_tile_bc);
        p.split_kv_min_len    = std::max<std::size_t>(64, hw_.attention.split_kv_min_len);
        p.split_kv_max_splits = std::clamp<std::size_t>(hw_.attention.split_kv_max_splits, 2, 64);
        std::size_t max_t = hw_.optimal_gemm_threads > 0 ? hw_.optimal_gemm_threads : hw_.physical_cores;
        max_t = prompt_team(max_t);
        const std::size_t kv_ops = num_heads * std::max<std::size_t>(1, seq_len);
        const double attn_gf = hw_.attention.cpu_attn_gflops(head_dim > 0 ? head_dim : 128);
        if (hw_.threadpool.barrier_latency_us > 0.0 && attn_gf > 0.0 && head_dim > 0) {
            // Measured model: per-core attention time (4 * hd FLOP per KV op) vs barrier cost
            const double per_core_gf = attn_gf / static_cast<double>(std::max<std::size_t>(1, hw_.physical_cores));
            const double t1_us = (4.0 * static_cast<double>(head_dim) * static_cast<double>(kv_ops)) / (per_core_gf * 1e3);
            const std::size_t lim = std::clamp<std::size_t>(num_heads, 1, max_t);
            std::size_t best_n = 1;
            double best_t = t1_us;
            for (std::size_t n = 2; n <= lim; ++n) {
                const double t = hw_.threadpool.barrier_latency_us + t1_us / static_cast<double>(n);
                if (t < best_t * 0.97) { best_t = t; best_n = n; }
            }
            p.num_threads = best_n;
        } else if (kv_ops < 2048) {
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
        const std::size_t max_t = prompt_team(std::max<std::size_t>(1, hw_.physical_cores));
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
    // `prepared`: every packed copy was built while the model loaded (PreparedWeights) and is always the one to use
    void set_cpu_vnni_hook(void* ctx, CpuVnniResolveFn fn, bool prepared = false) noexcept {
        cpu_vnni_ctx_ = ctx;
        cpu_vnni_fn_  = fn;
        cpu_weights_prepared_ = prepared;
    }
    bool cpu_weights_prepared() const noexcept { return cpu_weights_prepared_; }
    const void* resolve_cpu_vnni(const void* weight, std::size_t M, void* pool) const noexcept {
        return cpu_vnni_fn_ ? cpu_vnni_fn_(cpu_vnni_ctx_, weight, M, *this, pool) : weight;
    }

    // Greedy LM-head shortcut with an exact result (see HeadScreen); nullptr = evaluate every logit
    void        set_head_screen(HeadScreen* s) noexcept { head_screen_ = s; }
    HeadScreen* head_screen() const noexcept { return head_screen_; }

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
    std::size_t prompt_team(std::size_t max_t) const noexcept { return prompt_threads_ > 0 ? std::min(max_t, prompt_threads_) : max_t; }
    std::size_t prompt_threads_ = 0;
    std::size_t token_threads_  = 0;
    bool cpu_weights_prepared_ = false;
    struct ShapePolicy {
        bool         used         = false;
        bool         single_token = false;
        WeightFormat fmt          = WeightFormat::Empty;
        std::size_t  N            = 0;
        std::size_t  K            = 0;
        CpuDtypeKernelPolicy policy{};
        bool matches(WeightFormat f, std::size_t n, std::size_t k, bool single) const noexcept {
            return N == n && K == k && fmt == f && single_token == single;
        }
    };
    static constexpr std::size_t kShapeSlots = 64; // > kMaxShapePolicies, so every probe ends at a free slot
    static std::size_t shape_slot(WeightFormat fmt, std::size_t N, std::size_t K, bool single) noexcept {
        std::uint64_t h = static_cast<std::uint64_t>(N) * 0x9E3779B97F4A7C15ull;
        h ^= (static_cast<std::uint64_t>(K) + 0x7F4A7C15ull) * 0xBF58476D1CE4E5B9ull;
        h ^= (static_cast<std::uint64_t>(fmt) * 2 + (single ? 1 : 0)) * 0x94D049BB133111EBull;
        return static_cast<std::size_t>((h ^ (h >> 29)) >> 7) % kShapeSlots;
    }

    HardwareProfile hw_;
    std::array<CpuDtypeKernelPolicy, kNumWeightFormats> policy_{};
    std::array<ShapePolicy, kShapeSlots> shapes_{};
    std::size_t shape_count_ = 0;
    void* hetero_ctx_ = nullptr;
    void (*hetero_fn_)(void*, void*, void*, const void*, const float*, const RuntimePlanner&, void*) = nullptr;
    void*          flash_gqa_ctx_ = nullptr;
    FlashGqaHookFn flash_gqa_fn_  = nullptr;
    void*          hetero_planner_ptr_ = nullptr;
    HeadScreen*      head_screen_ = nullptr;
    void*            cpu_vnni_ctx_ = nullptr;
    CpuVnniResolveFn cpu_vnni_fn_  = nullptr;
    void*            prefer_fused_cpu_ctx_ = nullptr;
    PreferFusedCpuFn prefer_fused_cpu_fn_  = nullptr;
};

} // namespace drex
