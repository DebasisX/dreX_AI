#pragma once

#include "drex/common/parallel.hpp"
#include "drex/planner/planner.hpp"
#include "drex/kernels/cpu/quant_weights.hpp"
#include "drex/kernels/cpu/simd_ops.hpp"
#include "drex/common/types.hpp"

#include <cmath>
#include <cstddef>
#include <span>

namespace drex {

// ============================================================================
// Adaptive LayerNorm / RMSNorm Modulation (AdaLN-Zero & AdaLN-Continuous)
// Used by QwenImage21TransformerBlock (`img_mod`, `img_norm1`, `img_norm2`, `norm_out`):
//   1. params = Linear(SiLU(temb)) -> [6 * dim] -> (shift1, scale1, gate1, shift2, scale2, gate2)
//   2. Modulated Norm: out = Norm(x) * (1 + scale) + shift
//   3. Gated Residual: x += gate * delta
// ============================================================================
struct AdaModParams6 {
    aligned_vector<float> buf; // [6 * dim]: shift1, scale1, gate1, shift2, scale2, gate2
    std::size_t dim = 0;

    const float* shift1() const noexcept { return buf.data() + 0 * dim; }
    const float* scale1() const noexcept { return buf.data() + 1 * dim; }
    const float* gate1()  const noexcept { return buf.data() + 2 * dim; }
    const float* shift2() const noexcept { return buf.data() + 3 * dim; }
    const float* scale2() const noexcept { return buf.data() + 4 * dim; }
    const float* gate2()  const noexcept { return buf.data() + 5 * dim; }
};

inline void compute_ada_mod6(
    std::span<const bf16> temb,
    const QuantLinearWeight& mod_w,
    const float* mod_b,
    AdaModParams6& out,
    const RuntimePlanner& planner,
    ThreadPool& pool)
{
    const std::size_t tdim = temb.size();
    static thread_local aligned_vector<bf16> silu_t;
    if (silu_t.size() < tdim) silu_t.resize(tdim);
    for (std::size_t i = 0; i < tdim; ++i) {
        float x = temb[i].to_float();
        silu_t[i] = bf16::from_float(x / (1.0f + simd::fast_exp_scalar(-x)));
    }

    out.dim = mod_w.rows / 6;
    out.buf.resize(mod_w.rows);
    ops::linear_quant_f32_out(
        mdspan2d<float>(out.buf.data(), 1, mod_w.rows),
        mdspan2d<const bf16>(silu_t.data(), 1, tdim),
        mod_w, mod_b, planner, pool);
}

// Fused SIMD LayerNorm / RMSNorm + Scale/Shift Modulation:
//   If `use_rms == true` (RMSNorm): norm = x * rsqrt(mean(x^2) + eps) * (gamma ? gamma : 1)
//   Else (LayerNorm no-affine):     norm = (x - mean(x)) * rsqrt(var(x) + eps) * (gamma ? gamma : 1)
//   out[i] = norm[i] * (1.0f + scale[i]) + shift[i]
inline void modulate_norm_bf16(
    mdspan2d<bf16> out,
    mdspan2d<const bf16> x,
    const bf16* norm_weight, // optional [dim] affine weight (nullptr if elementwise_affine=False)
    const float* shift,      // [dim]
    const float* scale,      // [dim]
    float eps,
    bool use_rms,
    const RuntimePlanner& planner,
    ThreadPool& pool) noexcept
{
    const std::size_t M = x.extent(0);
    const std::size_t D = x.extent(1);
    if (M == 0 || D == 0) return;
    const OpPlan plan = planner.plan_elementwise(M, D);

    pool.parallel_for(M, 1, plan.num_threads, [&](std::size_t r0, std::size_t r1, std::size_t) {
        for (std::size_t r = r0; r < r1; ++r) {
            const bf16* xr = x.data_handle() + r * D;
            bf16*       orow = out.data_handle() + r * D;

            float mean = 0.0f;
            float inv_std = 1.0f;
            if (use_rms) {
                float sq = 0.0f;
                for (std::size_t i = 0; i < D; ++i) {
                    float v = xr[i].to_float();
                    sq += v * v;
                }
                inv_std = 1.0f / std::sqrt(sq / static_cast<float>(D) + eps);
            } else {
                // Two-pass LayerNorm prevents catastrophic cancellation for shifted activations
                float sum = 0.0f;
                for (std::size_t i = 0; i < D; ++i) sum += xr[i].to_float();
                mean = sum / static_cast<float>(D);
                float sq = 0.0f;
                for (std::size_t i = 0; i < D; ++i) {
                    float d = xr[i].to_float() - mean;
                    sq += d * d;
                }
                inv_std = 1.0f / std::sqrt(sq / static_cast<float>(D) + eps);
            }

            std::size_t i = 0;
#if defined(__AVX2__)
            __m256 v_mean = _mm256_set1_ps(mean);
            __m256 v_inv  = _mm256_set1_ps(inv_std);
            __m256 v_one  = _mm256_set1_ps(1.0f);
            for (; i + 8 <= D; i += 8) {
                __m256 xv = simd::widen_bf16_8(xr + i);
                __m256 nv = _mm256_mul_ps(_mm256_sub_ps(xv, v_mean), v_inv);
                if (norm_weight) nv = _mm256_mul_ps(nv, simd::widen_bf16_8(norm_weight + i));
                __m256 sc = _mm256_add_ps(v_one, _mm256_loadu_ps(scale + i));
                __m256 sh = _mm256_loadu_ps(shift + i);
                __m256 rv = _mm256_fmadd_ps(nv, sc, sh);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(orow + i), simd::f32_to_bf16_8(rv));
            }
#endif
            for (; i < D; ++i) {
                float nv = (xr[i].to_float() - mean) * inv_std;
                if (norm_weight) nv *= norm_weight[i].to_float();
                orow[i] = bf16::from_float(nv * (1.0f + scale[i]) + shift[i]);
            }
        }
    });
}

// Fused SIMD Gated Residual Add: dst[r, i] += gate[i] * delta[r, i]
inline void gated_residual_add_bf16(
    mdspan2d<bf16> dst,
    mdspan2d<const bf16> delta,
    const float* gate, // [D]
    const RuntimePlanner& planner,
    ThreadPool& pool) noexcept
{
    const std::size_t M = dst.extent(0);
    const std::size_t D = dst.extent(1);
    if (M == 0) return;
    const OpPlan plan = planner.plan_elementwise(M, D);

    pool.parallel_for(M, 1, plan.num_threads, [&](std::size_t r0, std::size_t r1, std::size_t) {
        for (std::size_t r = r0; r < r1; ++r) {
            bf16*       dr = dst.data_handle() + r * D;
            const bf16* sr = delta.data_handle() + r * D;
            std::size_t i = 0;
#if defined(__AVX2__)
            for (; i + 8 <= D; i += 8) {
                __m256 dv = simd::widen_bf16_8(dr + i);
                __m256 sv = simd::widen_bf16_8(sr + i);
                __m256 gv = _mm256_loadu_ps(gate + i);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dr + i),
                                 simd::f32_to_bf16_8(_mm256_fmadd_ps(gv, sv, dv)));
            }
#endif
            for (; i < D; ++i) {
                dr[i] = bf16::from_float(dr[i].to_float() + gate[i] * sr[i].to_float());
            }
        }
    });
}

} // namespace drex
