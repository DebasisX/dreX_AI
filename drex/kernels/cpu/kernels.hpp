#pragma once

#include "drex/common/parallel.hpp"
#include "drex/planner/planner.hpp"
#include "drex/kernels/cpu/simd_ops.hpp"
#include "drex/kernels/cpu/tile/tile_attention.hpp"
#include "drex/common/types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace drex::ops {

// ============================================================================
// SIMD RMSNorm: out[i] = x[i] * rsqrt(mean(x^2) + eps) * (zero_centered ? (1 + gamma[i]) : gamma[i])
// ============================================================================
inline void rms_norm_row_bf16(
    std::span<const bf16> x,
    std::span<const bf16> gamma,
    std::span<bf16> out,
    float eps,
    bool zero_centered = false) noexcept
{
    const std::size_t n = x.size();
    const bf16* xp = x.data();
    const bf16* gp = gamma.data();
    bf16*       op = out.data();

    float sum_sq = 0.0f;
    std::size_t i = 0;
#if defined(__AVX512F__)
    __m512 acc = _mm512_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        __m512 v = simd::widen_bf16_16(xp + i);
        acc = _mm512_fmadd_ps(v, v, acc);
    }
    sum_sq = simd::hsum_avx512(acc);
#elif defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        __m256 v = simd::widen_bf16_8(xp + i);
        acc = _mm256_fmadd_ps(v, v, acc);
    }
    sum_sq = simd::hsum_avx2(acc);
#elif defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (; i + 4 <= n; i += 4) {
        float32x4_t v = simd::widen_bf16_4(xp + i);
        acc = vfmaq_f32(acc, v, v);
    }
    sum_sq = simd::hsum_neon(acc);
#endif
    for (; i < n; ++i) {
        float v = xp[i].to_float();
        sum_sq += v * v;
    }

    if (n == 0) return;
    const float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(n) + eps);
    const float g_bias  = zero_centered ? 1.0f : 0.0f;

    i = 0;
#if defined(__AVX512F__)
    __m512 scale = _mm512_set1_ps(inv_rms);
    __m512 bias  = _mm512_set1_ps(g_bias);
    for (; i + 16 <= n; i += 16) {
        __m512 xv = simd::widen_bf16_16(xp + i);
        __m512 gv = _mm512_add_ps(simd::widen_bf16_16(gp + i), bias);
        __m512 rv = _mm512_mul_ps(_mm512_mul_ps(xv, scale), gv);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(op + i), simd::f32_to_bf16_16(rv));
    }
#elif defined(__AVX2__)
    __m256 scale = _mm256_set1_ps(inv_rms);
    __m256 bias  = _mm256_set1_ps(g_bias);
    for (; i + 8 <= n; i += 8) {
        __m256 xv = simd::widen_bf16_8(xp + i);
        __m256 gv = _mm256_add_ps(simd::widen_bf16_8(gp + i), bias);
        __m256 rv = _mm256_mul_ps(_mm256_mul_ps(xv, scale), gv);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(op + i), simd::f32_to_bf16_8(rv));
    }
#elif defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t scale = vdupq_n_f32(inv_rms);
    float32x4_t bias  = vdupq_n_f32(g_bias);
    for (; i + 4 <= n; i += 4) {
        float32x4_t xv = simd::widen_bf16_4(xp + i);
        float32x4_t gv = vaddq_f32(simd::widen_bf16_4(gp + i), bias);
        float32x4_t rv = vmulq_f32(vmulq_f32(xv, scale), gv);
        vst1_u16(reinterpret_cast<std::uint16_t*>(op + i), simd::f32_to_bf16_4(rv));
    }
#endif
    for (; i < n; ++i) {
        op[i] = bf16::from_float(xp[i].to_float() * inv_rms * (gp[i].to_float() + g_bias));
    }
}

// ============================================================================
// Fused Residual Add + RMSNorm:
//   residual[i] += delta[i]
//   norm_out[i]  = rms_norm(residual[i]) * (zero_centered ? (1 + gamma[i]) : gamma[i])
// ============================================================================
inline void fused_residual_rms_norm_row_bf16(
    std::span<bf16> residual,
    std::span<const bf16> delta,
    std::span<const bf16> gamma,
    std::span<bf16> norm_out,
    float eps,
    bool zero_centered = false) noexcept
{
    const std::size_t n = residual.size();
    bf16*       rp = residual.data();
    const bf16* dp = delta.data();
    const bf16* gp = gamma.data();
    bf16*       op = norm_out.data();

    float sum_sq = 0.0f;
    std::size_t i = 0;
#if defined(__AVX512F__)
    __m512 acc = _mm512_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        __m512 sum = _mm512_add_ps(simd::widen_bf16_16(rp + i), simd::widen_bf16_16(dp + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(rp + i), simd::f32_to_bf16_16(sum));
        acc = _mm512_fmadd_ps(sum, sum, acc);
    }
    sum_sq = simd::hsum_avx512(acc);
#elif defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        __m256 sum = _mm256_add_ps(simd::widen_bf16_8(rp + i), simd::widen_bf16_8(dp + i));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(rp + i), simd::f32_to_bf16_8(sum));
        acc = _mm256_fmadd_ps(sum, sum, acc);
    }
    sum_sq = simd::hsum_avx2(acc);
#elif defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (; i + 4 <= n; i += 4) {
        float32x4_t sum = vaddq_f32(simd::widen_bf16_4(rp + i), simd::widen_bf16_4(dp + i));
        vst1_u16(reinterpret_cast<std::uint16_t*>(rp + i), simd::f32_to_bf16_4(sum));
        acc = vfmaq_f32(acc, sum, sum);
    }
    sum_sq = simd::hsum_neon(acc);
#endif
    for (; i < n; ++i) {
        float s = rp[i].to_float() + dp[i].to_float();
        rp[i] = bf16::from_float(s);
        sum_sq += s * s;
    }

    if (n == 0) return;
    const float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(n) + eps);
    const float g_bias  = zero_centered ? 1.0f : 0.0f;

    i = 0;
#if defined(__AVX512F__)
    __m512 scale = _mm512_set1_ps(inv_rms);
    __m512 bias  = _mm512_set1_ps(g_bias);
    for (; i + 16 <= n; i += 16) {
        __m512 gv = _mm512_add_ps(simd::widen_bf16_16(gp + i), bias);
        __m512 rv = _mm512_mul_ps(_mm512_mul_ps(simd::widen_bf16_16(rp + i), scale), gv);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(op + i), simd::f32_to_bf16_16(rv));
    }
#elif defined(__AVX2__)
    __m256 scale = _mm256_set1_ps(inv_rms);
    __m256 bias  = _mm256_set1_ps(g_bias);
    for (; i + 8 <= n; i += 8) {
        __m256 gv = _mm256_add_ps(simd::widen_bf16_8(gp + i), bias);
        __m256 rv = _mm256_mul_ps(_mm256_mul_ps(simd::widen_bf16_8(rp + i), scale), gv);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(op + i), simd::f32_to_bf16_8(rv));
    }
#elif defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t scale = vdupq_n_f32(inv_rms);
    float32x4_t bias  = vdupq_n_f32(g_bias);
    for (; i + 4 <= n; i += 4) {
        float32x4_t gv = vaddq_f32(simd::widen_bf16_4(gp + i), bias);
        float32x4_t rv = vmulq_f32(vmulq_f32(simd::widen_bf16_4(rp + i), scale), gv);
        vst1_u16(reinterpret_cast<std::uint16_t*>(op + i), simd::f32_to_bf16_4(rv));
    }
#endif
    for (; i < n; ++i) {
        op[i] = bf16::from_float(rp[i].to_float() * inv_rms * (gp[i].to_float() + g_bias));
    }
}

inline void residual_add_bf16(mdspan2d<bf16> dst, mdspan2d<const bf16> src,
                              const RuntimePlanner& planner, ThreadPool& pool) noexcept {
    const std::size_t M = dst.extent(0);
    const std::size_t D = dst.extent(1);
    const OpPlan plan = planner.plan_elementwise(M, D);
    bf16* dp = dst.data_handle();
    const bf16* sp = src.data_handle();

    pool.parallel_for(M, 1, plan.num_threads, [=](std::size_t r0, std::size_t r1, std::size_t) {
        for (std::size_t r = r0; r < r1; ++r) {
            bf16* dr = dp + r * D;
            const bf16* sr = sp + r * D;
            std::size_t i = 0;
#if defined(__AVX512F__)
            for (; i + 16 <= D; i += 16) {
                __m512 sum = _mm512_add_ps(simd::widen_bf16_16(dr + i), simd::widen_bf16_16(sr + i));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dr + i), simd::f32_to_bf16_16(sum));
            }
#elif defined(__AVX2__)
            for (; i + 8 <= D; i += 8) {
                __m256 sum = _mm256_add_ps(simd::widen_bf16_8(dr + i), simd::widen_bf16_8(sr + i));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dr + i), simd::f32_to_bf16_8(sum));
            }
#elif defined(__ARM_NEON) || defined(__aarch64__)
            for (; i + 4 <= D; i += 4) {
                float32x4_t sum = vaddq_f32(simd::widen_bf16_4(dr + i), simd::widen_bf16_4(sr + i));
                vst1_u16(reinterpret_cast<std::uint16_t*>(dr + i), simd::f32_to_bf16_4(sum));
            }
#endif
            for (; i < D; ++i) dr[i] = bf16::from_float(dr[i].to_float() + sr[i].to_float());
        }
    });
}

// ============================================================================
// SIMD GELU (PyTorch Tanh Approximation):
//   gelu(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
// Uses fast SIMD tanh(u) = 1 - 2 / (1 + exp(2*u)) with u clamped to [-10, 10]
// ============================================================================
inline void gelu_tanh_inplace_bf16(std::span<bf16> data) noexcept {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff       = 0.044715f;
    const std::size_t n = data.size();
    bf16* p = data.data();
    std::size_t i = 0;

#if defined(__AVX512F__)
    const __m512 c_one   = _mm512_set1_ps(1.0f);
    const __m512 c_s2pi  = _mm512_set1_ps(kSqrt2OverPi);
    const __m512 c_coeff = _mm512_set1_ps(kCoeff);
    const __m512 c_min   = _mm512_set1_ps(-10.0f);
    const __m512 c_max   = _mm512_set1_ps(10.0f);
    for (; i + 16 <= n; i += 16) {
        __m512 x  = simd::widen_bf16_16(p + i);
        __m512 x3 = _mm512_mul_ps(_mm512_mul_ps(x, x), x);
        __m512 u  = _mm512_mul_ps(c_s2pi, _mm512_fmadd_ps(c_coeff, x3, x));
        u = _mm512_min_ps(c_max, _mm512_max_ps(c_min, u));
        // 0.5 * x * (1 + tanh(u)) = x / (1 + exp(-2*u))
        __m512 neg2u = _mm512_mul_ps(_mm512_set1_ps(-2.0f), u);
        __m512 den   = _mm512_add_ps(c_one, simd::fast_exp_avx512(neg2u));
        __m512 out   = _mm512_div_ps(x, den);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + i), simd::f32_to_bf16_16(out));
    }
#elif defined(__AVX2__)
    const __m256 c_one   = _mm256_set1_ps(1.0f);
    const __m256 c_s2pi  = _mm256_set1_ps(kSqrt2OverPi);
    const __m256 c_coeff = _mm256_set1_ps(kCoeff);
    const __m256 c_min   = _mm256_set1_ps(-10.0f);
    const __m256 c_max   = _mm256_set1_ps(10.0f);
    const __m256 c_neg2  = _mm256_set1_ps(-2.0f);
    for (; i + 8 <= n; i += 8) {
        __m256 x  = simd::widen_bf16_8(p + i);
        __m256 x3 = _mm256_mul_ps(_mm256_mul_ps(x, x), x);
        __m256 u  = _mm256_mul_ps(c_s2pi, _mm256_fmadd_ps(c_coeff, x3, x));
        u = _mm256_min_ps(c_max, _mm256_max_ps(c_min, u));
        __m256 den = _mm256_add_ps(c_one, simd::fast_exp_avx2(_mm256_mul_ps(c_neg2, u)));
        __m256 out = _mm256_div_ps(x, den);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p + i), simd::f32_to_bf16_8(out));
    }
#elif defined(__ARM_NEON) || defined(__aarch64__)
    const float32x4_t c_one   = vdupq_n_f32(1.0f);
    const float32x4_t c_s2pi  = vdupq_n_f32(kSqrt2OverPi);
    const float32x4_t c_coeff = vdupq_n_f32(kCoeff);
    const float32x4_t c_min   = vdupq_n_f32(-10.0f);
    const float32x4_t c_max   = vdupq_n_f32(10.0f);
    const float32x4_t c_neg2  = vdupq_n_f32(-2.0f);
    for (; i + 4 <= n; i += 4) {
        float32x4_t x  = simd::widen_bf16_4(p + i);
        float32x4_t x3 = vmulq_f32(vmulq_f32(x, x), x);
        float32x4_t u  = vmulq_f32(c_s2pi, vfmaq_f32(x, c_coeff, x3));
        u = vminq_f32(c_max, vmaxq_f32(c_min, u));
        float32x4_t den = vaddq_f32(c_one, simd::fast_exp_neon(vmulq_f32(c_neg2, u)));
        float32x4_t out = vdivq_f32(x, den);
        vst1_u16(reinterpret_cast<std::uint16_t*>(p + i), simd::f32_to_bf16_4(out));
    }
#endif
    for (; i < n; ++i) {
        float x = p[i].to_float();
        float u = kSqrt2OverPi * (x + kCoeff * x * x * x);
        u = std::clamp(u, -10.0f, 10.0f);
        float out = x / (1.0f + simd::fast_exp_scalar(-2.0f * u));
        p[i] = bf16::from_float(out);
    }
}

inline void gelu_tanh_bf16(mdspan2d<bf16> mat, const RuntimePlanner& planner, ThreadPool& pool) noexcept {
    const std::size_t M = mat.extent(0);
    const std::size_t D = mat.extent(1);
    const OpPlan plan = planner.plan_elementwise(M, D);
    pool.parallel_for(M, 1, plan.num_threads, [&](std::size_t r0, std::size_t r1, std::size_t) {
        for (std::size_t r = r0; r < r1; ++r) {
            gelu_tanh_inplace_bf16(row_span(mat, r));
        }
    });
}

// ============================================================================
// Half-Split RoPE (Qwen2 / Llama-HF / Phi style):
//   x[i]        = x[i] * cos[i] - x[i + half] * sin[i]
//   x[i + half] = x[i + half] * cos[i] + x[i] * sin[i]
// ============================================================================
inline void apply_rope_half_split_bf16(
    std::span<bf16> head,
    std::span<const float> cos_row,
    std::span<const float> sin_row) noexcept
{
    const std::size_t half = head.size() / 2;
    bf16* hp = head.data();
    const float* cp = cos_row.data();
    const float* sp = sin_row.data();

    std::size_t i = 0;
#if defined(__AVX512F__)
    for (; i + 16 <= half; i += 16) {
        __m512 x0 = simd::widen_bf16_16(hp + i);
        __m512 x1 = simd::widen_bf16_16(hp + i + half);
        __m512 cv = _mm512_loadu_ps(cp + i);
        __m512 sv = _mm512_loadu_ps(sp + i);
        __m512 r0 = _mm512_fmsub_ps(x0, cv, _mm512_mul_ps(x1, sv));
        __m512 r1 = _mm512_fmadd_ps(x0, sv, _mm512_mul_ps(x1, cv));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(hp + i),        simd::f32_to_bf16_16(r0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(hp + i + half), simd::f32_to_bf16_16(r1));
    }
#elif defined(__AVX2__)
    for (; i + 8 <= half; i += 8) {
        __m256 x0 = simd::widen_bf16_8(hp + i);
        __m256 x1 = simd::widen_bf16_8(hp + i + half);
        __m256 cv = _mm256_loadu_ps(cp + i);
        __m256 sv = _mm256_loadu_ps(sp + i);
        __m256 r0 = _mm256_fmsub_ps(x0, cv, _mm256_mul_ps(x1, sv));
        __m256 r1 = _mm256_fmadd_ps(x0, sv, _mm256_mul_ps(x1, cv));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(hp + i),        simd::f32_to_bf16_8(r0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(hp + i + half), simd::f32_to_bf16_8(r1));
    }
#elif defined(__ARM_NEON) || defined(__aarch64__)
    for (; i + 4 <= half; i += 4) {
        float32x4_t x0 = simd::widen_bf16_4(hp + i);
        float32x4_t x1 = simd::widen_bf16_4(hp + i + half);
        float32x4_t cv = vld1q_f32(cp + i);
        float32x4_t sv = vld1q_f32(sp + i);
        float32x4_t r0 = vfmsq_f32(vmulq_f32(x0, cv), x1, sv);
        float32x4_t r1 = vfmaq_f32(vmulq_f32(x1, cv), x0, sv);
        vst1_u16(reinterpret_cast<std::uint16_t*>(hp + i),        simd::f32_to_bf16_4(r0));
        vst1_u16(reinterpret_cast<std::uint16_t*>(hp + i + half), simd::f32_to_bf16_4(r1));
    }
#endif
    for (; i < half; ++i) {
        float x0 = hp[i].to_float();
        float x1 = hp[i + half].to_float();
        float c  = cp[i];
        float s  = sp[i];
        hp[i]        = bf16::from_float(x0 * c - x1 * s);
        hp[i + half] = bf16::from_float(x1 * c + x0 * s);
    }
}

// ============================================================================
// Interleaved RoPE (GGUF LLAMA_ROPE_TYPE_NORM: Llama / Mistral / DeepSeek):
//   x[2i]     = x[2i] * cos[i] - x[2i + 1] * sin[i]
//   x[2i + 1] = x[2i + 1] * cos[i] + x[2i] * sin[i]
// ============================================================================
inline void apply_rope_interleaved_bf16(
    std::span<bf16> head,
    std::span<const float> cos_row,
    std::span<const float> sin_row) noexcept
{
    const std::size_t half = head.size() / 2;
    bf16* hp = head.data();
    const float* cp = cos_row.data();
    const float* sp = sin_row.data();

    std::size_t i = 0;
#if defined(__AVX2__)
    const __m256i mask_hi = _mm256_set1_epi32(static_cast<int>(0xFFFF0000u));
    for (; i + 8 <= half; i += 8) {
        __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hp + 2 * i));
        __m256  x0  = _mm256_castsi256_ps(_mm256_slli_epi32(raw, 16));
        __m256  x1  = _mm256_castsi256_ps(_mm256_and_si256(raw, mask_hi));
        __m256  cv  = _mm256_loadu_ps(cp + i);
        __m256  sv  = _mm256_loadu_ps(sp + i);
        __m256  r0  = _mm256_fmsub_ps(x0, cv, _mm256_mul_ps(x1, sv));
        __m256  r1  = _mm256_fmadd_ps(x0, sv, _mm256_mul_ps(x1, cv));
        __m128i b0  = simd::f32_to_bf16_8(r0);
        __m128i b1  = simd::f32_to_bf16_8(r1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(hp + 2 * i),     _mm_unpacklo_epi16(b0, b1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(hp + 2 * i + 8), _mm_unpackhi_epi16(b0, b1));
    }
#elif defined(__ARM_NEON) || defined(__aarch64__)
    for (; i + 4 <= half; i += 4) {
        uint16x4x2_t pair = vld2_u16(reinterpret_cast<const std::uint16_t*>(hp + 2 * i));
        float32x4_t x0 = vreinterpretq_f32_u32(vshll_n_u16(pair.val[0], 16));
        float32x4_t x1 = vreinterpretq_f32_u32(vshll_n_u16(pair.val[1], 16));
        float32x4_t cv = vld1q_f32(cp + i);
        float32x4_t sv = vld1q_f32(sp + i);
        float32x4_t r0 = vfmsq_f32(vmulq_f32(x0, cv), x1, sv);
        float32x4_t r1 = vfmaq_f32(vmulq_f32(x1, cv), x0, sv);
        uint16x4x2_t out_p;
        out_p.val[0] = simd::f32_to_bf16_4(r0);
        out_p.val[1] = simd::f32_to_bf16_4(r1);
        vst2_u16(reinterpret_cast<std::uint16_t*>(hp + 2 * i), out_p);
    }
#endif
    for (; i < half; ++i) {
        float x0 = hp[2 * i].to_float();
        float x1 = hp[2 * i + 1].to_float();
        float c  = cp[i];
        float s  = sp[i];
        hp[2 * i]     = bf16::from_float(x0 * c - x1 * s);
        hp[2 * i + 1] = bf16::from_float(x1 * c + x0 * s);
    }
}

// ============================================================================
// SIMD Dot Product (FP32 x BF16), Scale & AXPY (AVX-512 / AVX2 / ARM64 NEON)
// Used by Block-Tiled FlashAttention-2 GQA
// ============================================================================
inline float dot_f32_bf16(const float* __restrict a, const bf16* __restrict b, std::size_t n) noexcept {
    std::size_t i = 0;
    float sum = 0.0f;
#if defined(__AVX512F__)
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    for (; i + 32 <= n; i += 32) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i),      simd::widen_bf16_16(b + i),      acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), simd::widen_bf16_16(b + i + 16), acc1);
    }
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), simd::widen_bf16_16(b + i), acc0);
    }
    sum = simd::hsum_avx512(_mm512_add_ps(acc0, acc1));
#elif defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),     simd::widen_bf16_8(b + i),     acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), simd::widen_bf16_8(b + i + 8), acc1);
    }
    for (; i + 8 <= n; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), simd::widen_bf16_8(b + i), acc0);
    }
    sum = simd::hsum_avx2(_mm256_add_ps(acc0, acc1));
#elif defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (; i + 8 <= n; i += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i),     simd::widen_bf16_4(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), simd::widen_bf16_4(b + i + 4));
    }
    for (; i + 4 <= n; i += 4) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), simd::widen_bf16_4(b + i));
    }
    sum = simd::hsum_neon(vaddq_f32(acc0, acc1));
#endif
    for (; i < n; ++i) sum += a[i] * b[i].to_float();
    return sum;
}

inline void scale_f32(float* __restrict acc, float s, std::size_t n) noexcept {
    std::size_t i = 0;
#if defined(__AVX512F__)
    __m512 sv = _mm512_set1_ps(s);
    for (; i + 16 <= n; i += 16) _mm512_storeu_ps(acc + i, _mm512_mul_ps(_mm512_loadu_ps(acc + i), sv));
#elif defined(__AVX2__)
    __m256 sv = _mm256_set1_ps(s);
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(acc + i, _mm256_mul_ps(_mm256_loadu_ps(acc + i), sv));
#elif defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t sv = vdupq_n_f32(s);
    for (; i + 4 <= n; i += 4) vst1q_f32(acc + i, vmulq_f32(vld1q_f32(acc + i), sv));
#endif
    for (; i < n; ++i) acc[i] *= s;
}

inline void axpy_f32_bf16(float* __restrict acc, float weight, const bf16* __restrict v, std::size_t n) noexcept {
    std::size_t i = 0;
#if defined(__AVX512F__)
    __m512 wv = _mm512_set1_ps(weight);
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(acc + i, _mm512_fmadd_ps(wv, simd::widen_bf16_16(v + i), _mm512_loadu_ps(acc + i)));
    }
#elif defined(__AVX2__)
    __m256 wv = _mm256_set1_ps(weight);
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(acc + i, _mm256_fmadd_ps(wv, simd::widen_bf16_8(v + i), _mm256_loadu_ps(acc + i)));
    }
#elif defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t wv = vdupq_n_f32(weight);
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(acc + i, vfmaq_f32(vld1q_f32(acc + i), wv, simd::widen_bf16_4(v + i)));
    }
#endif
    for (; i < n; ++i) acc[i] += weight * v[i].to_float();
}

inline void axpy_rescale_f32_bf16(float* __restrict acc, float rescale,
                                  float weight, const bf16* __restrict v, std::size_t n) noexcept {
    std::size_t i = 0;
#if defined(__AVX512F__)
    __m512 rv = _mm512_set1_ps(rescale);
    __m512 wv = _mm512_set1_ps(weight);
    for (; i + 16 <= n; i += 16) {
        __m512 cur = _mm512_mul_ps(_mm512_loadu_ps(acc + i), rv);
        _mm512_storeu_ps(acc + i, _mm512_fmadd_ps(wv, simd::widen_bf16_16(v + i), cur));
    }
#elif defined(__AVX2__)
    __m256 rv = _mm256_set1_ps(rescale);
    __m256 wv = _mm256_set1_ps(weight);
    for (; i + 8 <= n; i += 8) {
        __m256 cur = _mm256_mul_ps(_mm256_loadu_ps(acc + i), rv);
        _mm256_storeu_ps(acc + i, _mm256_fmadd_ps(wv, simd::widen_bf16_8(v + i), cur));
    }
#elif defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t rv = vdupq_n_f32(rescale);
    float32x4_t wv = vdupq_n_f32(weight);
    for (; i + 4 <= n; i += 4) {
        float32x4_t cur = vmulq_f32(vld1q_f32(acc + i), rv);
        vst1q_f32(acc + i, vfmaq_f32(cur, wv, simd::widen_bf16_4(v + i)));
    }
#endif
    for (; i < n; ++i) acc[i] = acc[i] * rescale + weight * v[i].to_float();
}

// ============================================================================
// FlashAttention-2 Block-Tiled Online-Softmax GQA (Zero SxS Matrix Allocation!)
//   - Tiles KV sequence into blocks of B_c = 32 tokens.
//   - Rescales output accumulator ONCE per 32 tokens (32x fewer rescales!).
//   - Vectorized SIMD exp() over each tile (AVX-512 / AVX2 / ARM64 NEON).
//   Q       : [seq_q, num_heads * head_dim] BF16
//   K_cache : [num_kv_heads, max_seq, head_dim] BF16 (read-only up to past_len + seq_q)
//   V_cache : [num_kv_heads, max_seq, head_dim] BF16
//   Out     : [seq_q, num_heads * head_dim] BF16
// ============================================================================
namespace kv_detail {

inline float exp_tile_probs(const float* scores, float* probs, std::size_t tile_len, float m_new) noexcept {
    float l_tile = 0.0f;
    std::size_t j = 0;
#if defined(__AVX512F__)
    __m512 vm = _mm512_set1_ps(m_new);
    for (; j + 16 <= tile_len; j += 16) {
        __m512 p = simd::fast_exp_avx512(_mm512_sub_ps(_mm512_loadu_ps(scores + j), vm));
        _mm512_storeu_ps(probs + j, p);
        l_tile += simd::hsum_avx512(p);
    }
#elif defined(__AVX2__)
    __m256 vm = _mm256_set1_ps(m_new);
    for (; j + 8 <= tile_len; j += 8) {
        __m256 p = simd::fast_exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(scores + j), vm));
        _mm256_storeu_ps(probs + j, p);
        l_tile += simd::hsum_avx2(p);
    }
#elif defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t vm = vdupq_n_f32(m_new);
    for (; j + 4 <= tile_len; j += 4) {
        float32x4_t p = simd::fast_exp_neon(vsubq_f32(vld1q_f32(scores + j), vm));
        vst1q_f32(probs + j, p);
        l_tile += simd::hsum_neon(p);
    }
#endif
    for (; j < tile_len; ++j) {
        float p = simd::fast_exp_scalar(scores[j] - m_new);
        probs[j] = p;
        l_tile += p;
    }
    return l_tile;
}

inline float dot_f32_quant_kv(const float* __restrict q, const std::uint8_t* __restrict k_row,
                              float k_scale, std::size_t head_dim, int kv_mode) noexcept
{
    if (k_scale == 0.0f) return 0.0f;
    float s = 0.0f;
    if (kv_mode == 1) { // INT8
        const auto* kp = reinterpret_cast<const std::int8_t*>(k_row);
        for (std::size_t d = 0; d < head_dim; ++d) s += q[d] * static_cast<float>(kp[d]);
    } else if (kv_mode == 2) { // FP8_E4M3
        for (std::size_t d = 0; d < head_dim; ++d) s += q[d] * simd::fp8_e4m3_to_f32(k_row[d]);
    } else { // Q4_0
        for (std::size_t d = 0; d < head_dim; d += 2) {
            std::uint8_t b = k_row[d / 2];
            s += q[d] * static_cast<float>(static_cast<int>(b & 0x0Fu) - 8);
            if (d + 1 < head_dim) {
                s += q[d + 1] * static_cast<float>(static_cast<int>(b >> 4) - 8);
            }
        }
    }
    return s * k_scale;
}

inline void axpy_f32_quant_kv(float* __restrict acc, float weight, const std::uint8_t* __restrict v_row,
                              float v_scale, std::size_t head_dim, int kv_mode) noexcept
{
    const float ws = weight * v_scale;
    if (ws == 0.0f) return;
    if (kv_mode == 1) { // INT8
        const auto* vp = reinterpret_cast<const std::int8_t*>(v_row);
        for (std::size_t d = 0; d < head_dim; ++d) acc[d] += ws * static_cast<float>(vp[d]);
    } else if (kv_mode == 2) { // FP8_E4M3
        for (std::size_t d = 0; d < head_dim; ++d) acc[d] += ws * simd::fp8_e4m3_to_f32(v_row[d]);
    } else { // Q4_0
        for (std::size_t d = 0; d < head_dim; d += 2) {
            std::uint8_t b = v_row[d / 2];
            acc[d] += ws * static_cast<float>(static_cast<int>(b & 0x0Fu) - 8);
            if (d + 1 < head_dim) {
                acc[d + 1] += ws * static_cast<float>(static_cast<int>(b >> 4) - 8);
            }
        }
    }
}

// One row of a quantized cache as floats. Assigns, instead of adding to a cleared row: with that, inlined in a loop, Microsoft's compiler
// returned wrong rows.
inline void decode_quant_kv_row(float* out, const std::uint8_t* row, float scale, std::size_t head_dim, int kv_mode) noexcept {
    if (kv_mode == 1) { // INT8
        for (std::size_t d = 0; d < head_dim; ++d) out[d] = scale * static_cast<float>(static_cast<std::int8_t>(row[d]));
    } else if (kv_mode == 2) { // FP8_E4M3
        for (std::size_t d = 0; d < head_dim; ++d) out[d] = scale * simd::fp8_e4m3_to_f32(row[d]);
    } else { // Q4_0: low half first
        for (std::size_t d = 0; d < head_dim; ++d) out[d] = scale * static_cast<float>(static_cast<int>(d % 2 == 0 ? row[d / 2] & 0x0Fu : row[d / 2] >> 4) - 8);
    }
}

} // namespace kv_detail

inline void flash_gqa_bf16(
    mdspan2d<bf16> Out,
    mdspan2d<const bf16> Q,
    mdspan3d<const bf16> K_cache,
    mdspan3d<const bf16> V_cache,
    std::size_t past_len,
    std::size_t num_heads,
    std::size_t num_kv_heads,
    std::size_t head_dim,
    const RuntimePlanner& planner,
    ThreadPool& pool,
    std::size_t sliding_window = 0,
    float logit_softcap = 0.0f,
    float scale_override = 0.0f)
{
    constexpr std::size_t kMaxTileBc = 64;                     // stack arrays sized for the largest probed tile
    const std::size_t kTileBc = planner.attention_tile_bc();    // profiled B_c in {16, 32, 64} (default 32)
    const std::size_t seq_q = Q.extent(0);
    const std::size_t max_seq = K_cache.extent(1);
    if (seq_q == 0 || num_heads == 0 || num_kv_heads == 0 || head_dim == 0 || max_seq == 0) return;

    // Optional GPU FlashAttention-2 offload for standard dense attention
    if (sliding_window == 0 && logit_softcap <= 0.0f && scale_override <= 0.0f) {
        if (auto fn = planner.flash_gqa_fn(); fn != nullptr && head_dim <= 256) {
            if (fn(planner.flash_gqa_ctx(),
                   Out.data_handle(), Q.data_handle(), K_cache.data_handle(), V_cache.data_handle(),
                   seq_q, past_len, max_seq, num_heads, num_kv_heads, head_dim)) {
                return;
            }
        }
    }

    const std::size_t kv_group = num_heads / num_kv_heads;
    const float scale = (scale_override > 0.0f) ? scale_override : (1.0f / std::sqrt(static_cast<float>(head_dim)));
    const bf16* q_base = Q.data_handle();
    const bf16* k_base = K_cache.data_handle();
    const bf16* v_base = V_cache.data_handle();
    bf16* o_base = Out.data_handle();

    // Prompts: two matrix products with the tile kernels. A few queries: one pass over the keys, one over the values.
    if (past_len + seq_q <= max_seq) {
        const tile::AttentionJob job{q_base, o_base, seq_q, past_len, num_heads, num_kv_heads, head_dim, sliding_window, scale, logit_softcap};
        const auto rows = [=](bool values, std::size_t kvh, std::size_t t, std::size_t, bf16*) { return (values ? v_base : k_base) + (kvh * max_seq + t) * head_dim; };
        const std::size_t threads = planner.plan_attention(num_heads * seq_q, past_len + seq_q).num_threads;
        if (tile::attention(job, rows, pool, threads) ||
            tile::attention_rows({&job, 1}, [&](std::size_t, auto... at) { return rows(at...); }, pool, threads)) return;
    }

    // CPU Split-KV FlashDecoding: partition active KV window across threads when single-token decode has spare cores!
    const std::size_t kv_len_dec = std::min(past_len + 1, max_seq);
    const std::size_t win_start_dec = (sliding_window > 0 && kv_len_dec > sliding_window) ? (kv_len_dec - sliding_window) : 0;
    const std::size_t win_len_dec = kv_len_dec - win_start_dec;
    const std::size_t nthr = std::max<std::size_t>(1, pool.num_workers());
    const OpPlan split_plan = planner.plan_attention(num_heads, win_len_dec, head_dim);
    if (seq_q == 1 && win_len_dec >= split_plan.split_kv_min_len && nthr > 1 && num_heads <= nthr) {
        const std::size_t n_splits = std::min<std::size_t>(
            std::max<std::size_t>(2, (nthr + num_heads - 1) / std::max<std::size_t>(1, num_heads) * 2),
            std::min<std::size_t>(split_plan.split_kv_max_splits, win_len_dec / 64));
        if (n_splits >= 2) {
            static thread_local std::vector<float> split_o, split_m, split_l;
            if (split_o.size() < num_heads * n_splits * head_dim) split_o.resize(num_heads * n_splits * head_dim);
            if (split_m.size() < num_heads * n_splits)            split_m.resize(num_heads * n_splits);
            if (split_l.size() < num_heads * n_splits)            split_l.resize(num_heads * n_splits);

            const std::size_t total_splits = num_heads * n_splits;
            const std::size_t chunk_sz = (win_len_dec + n_splits - 1) / n_splits;
            float* sp_o = split_o.data();
            float* sp_m = split_m.data();
            float* sp_l = split_l.data();

            pool.parallel_for(total_splits, 1, std::min(nthr, total_splits),
                [=](std::size_t w0, std::size_t w1, std::size_t) {
                    static thread_local aligned_vector<float> q_f32;
                    if (q_f32.size() < head_dim) q_f32.resize(head_dim);
                    alignas(64) float scores[kMaxTileBc];
                    alignas(64) float probs[kMaxTileBc];
                    for (std::size_t wi = w0; wi < w1; ++wi) {
                        const std::size_t h   = wi / n_splits;
                        const std::size_t si  = wi % n_splits;
                        const std::size_t kvh = h / kv_group;
                        const std::size_t t_beg = win_start_dec + si * chunk_sz;
                        const std::size_t t_end = std::min(kv_len_dec, t_beg + chunk_sz);
                        float* out_acc = sp_o + wi * head_dim;
                        std::fill(out_acc, out_acc + head_dim, 0.0f);
                        if (t_beg >= t_end) {
                            sp_m[wi] = -std::numeric_limits<float>::max();
                            sp_l[wi] = 0.0f;
                            continue;
                        }
                        simd::bf16_to_f32_row(q_base + h * head_dim, q_f32.data(), head_dim);
                        const bf16* kh_base = k_base + kvh * max_seq * head_dim;
                        const bf16* vh_base = v_base + kvh * max_seq * head_dim;
                        float m_max = -std::numeric_limits<float>::max();
                        float l_sum = 0.0f;
                        for (std::size_t t0 = t_beg; t0 < t_end; t0 += kTileBc) {
                            const std::size_t tile_len = std::min(kTileBc, t_end - t0);
                            float m_tile = -std::numeric_limits<float>::max();
                            for (std::size_t j = 0; j < tile_len; ++j) {
                                float s = dot_f32_bf16(q_f32.data(), kh_base + (t0 + j) * head_dim, head_dim) * scale;
                                if (logit_softcap > 0.0f) s = logit_softcap * std::tanh(s / logit_softcap);
                                scores[j] = s;
                                if (s > m_tile) m_tile = s;
                            }
                            const float m_new = std::max(m_max, m_tile);
                            if (l_sum > 0.0f) {
                                const float rescale = simd::fast_exp_scalar(m_max - m_new);
                                l_sum *= rescale;
                                scale_f32(out_acc, rescale, head_dim);
                            }
                            m_max = m_new;
                            l_sum += kv_detail::exp_tile_probs(scores, probs, tile_len, m_new);
                            for (std::size_t jj = 0; jj < tile_len; ++jj) {
                                axpy_f32_bf16(out_acc, probs[jj], vh_base + (t0 + jj) * head_dim, head_dim);
                            }
                        }
                        sp_m[wi] = m_max;
                        sp_l[wi] = l_sum;
                    }
                });

            pool.parallel_for(num_heads, 1, std::min(nthr, num_heads),
                [=](std::size_t h0, std::size_t h1, std::size_t) {
                    static thread_local aligned_vector<float> acc;
                    if (acc.size() < head_dim) acc.resize(head_dim);
                    for (std::size_t h = h0; h < h1; ++h) {
                        const std::size_t base_s = h * n_splits;
                        float m_glob = -std::numeric_limits<float>::max();
                        for (std::size_t si = 0; si < n_splits; ++si) {
                            if (sp_l[base_s + si] > 0.0f) m_glob = std::max(m_glob, sp_m[base_s + si]);
                        }
                        std::fill(acc.begin(), acc.begin() + head_dim, 0.0f);
                        float l_glob = 0.0f;
                        for (std::size_t si = 0; si < n_splits; ++si) {
                            const float l_s = sp_l[base_s + si];
                            if (l_s <= 0.0f) continue;
                            const float w = simd::fast_exp_scalar(sp_m[base_s + si] - m_glob);
                            l_glob += w * l_s;
                            const float* src = sp_o + (base_s + si) * head_dim;
                            for (std::size_t d = 0; d < head_dim; ++d) acc[d] += w * src[d];
                        }
                        const float inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
                        scale_f32(acc.data(), inv_l, head_dim);
                        simd::f32_to_bf16_row(acc.data(), o_base + h * head_dim, head_dim);
                    }
                });
            return;
        }
    }

#if defined(__AVX512F__)
    // Fast 4-way vectorized reduction of four __m512 dot accumulators into 4 scaled FP32 scores
    auto reduce4_avx512 = [](__m512 d0, __m512 d1, __m512 d2, __m512 d3, float sc, float out4[4]) noexcept {
        __m256 s0 = _mm256_add_ps(_mm512_castps512_ps256(d0), _mm512_extractf32x8_ps(d0, 1));
        __m256 s1 = _mm256_add_ps(_mm512_castps512_ps256(d1), _mm512_extractf32x8_ps(d1, 1));
        __m256 s2 = _mm256_add_ps(_mm512_castps512_ps256(d2), _mm512_extractf32x8_ps(d2, 1));
        __m256 s3 = _mm256_add_ps(_mm512_castps512_ps256(d3), _mm512_extractf32x8_ps(d3, 1));
        __m128 t0 = _mm_add_ps(_mm256_castps256_ps128(s0), _mm256_extractf128_ps(s0, 1));
        __m128 t1 = _mm_add_ps(_mm256_castps256_ps128(s1), _mm256_extractf128_ps(s1, 1));
        __m128 t2 = _mm_add_ps(_mm256_castps256_ps128(s2), _mm256_extractf128_ps(s2, 1));
        __m128 t3 = _mm_add_ps(_mm256_castps256_ps128(s3), _mm256_extractf128_ps(s3, 1));
        _MM_TRANSPOSE4_PS(t0, t1, t2, t3);
        __m128 sum = _mm_mul_ps(_mm_add_ps(_mm_add_ps(t0, t1), _mm_add_ps(t2, t3)), _mm_set1_ps(sc));
        _mm_storeu_ps(out4, sum);
    };

    // 4-query x GQA-group register-blocked AVX-512 Flash-GQA prefill fast path (head_dim == 64):
    // unpacks each K[t] and V[t] BF16 tile ONCE into L1d for ALL (4 queries x kv_group heads)
    // and uses a vectorized 4-way transpose-sum for QK^T (4x fewer horizontal reductions!).
    if (seq_q >= 8 && head_dim == 64 && sliding_window == 0 && logit_softcap <= 0.0f && past_len + seq_q <= max_seq) {
        constexpr std::size_t kMaxAvxTileBc = 64;
        const std::size_t kAvxTileBc = planner.attention_prefill_tile_bc(64);   // profiled (legacy 64)
        constexpr std::size_t kMaxGqaGrp = 8;
        const std::size_t q_blocks = (seq_q + 3) / 4;
        const std::size_t h_chunks = (kv_group + kMaxGqaGrp - 1) / kMaxGqaGrp;
        const std::size_t total_blocks = num_kv_heads * h_chunks * q_blocks;
        const OpPlan plan = planner.plan_attention(num_heads * seq_q, past_len + seq_q);
        const std::size_t q_stride = num_heads * 64;

        auto unpack_bf16_tile64 = [](const bf16* src, float* dst, std::size_t rows) noexcept {
            for (std::size_t j = 0; j < rows; ++j) {
                const std::uint16_t* u = reinterpret_cast<const std::uint16_t*>(src + j * 64);
                float* d = dst + j * 64;
                _mm512_store_ps(d +  0, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(u +  0))), 16)));
                _mm512_store_ps(d + 16, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(u + 16))), 16)));
                _mm512_store_ps(d + 32, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(u + 32))), 16)));
                _mm512_store_ps(d + 48, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(u + 48))), 16)));
            }
        };

        pool.parallel_for(total_blocks, 1, plan.num_threads,
            [=](std::size_t b0, std::size_t b1, std::size_t) {
                alignas(64) float kv_tile[kMaxAvxTileBc * 64];
                alignas(64) float q_buf[kMaxGqaGrp][4][64];
                alignas(64) float acc_buf[kMaxGqaGrp][4][64];
                alignas(64) float scores[4][kMaxAvxTileBc];
                alignas(64) float probs[kMaxGqaGrp][4][kMaxAvxTileBc];
                float m_max[kMaxGqaGrp][4];
                float l_sum[kMaxGqaGrp][4];
                float rescale[kMaxGqaGrp][4];
                alignas(64) float out_tmp[64];

                for (std::size_t bi = b0; bi < b1; ++bi) {
                    const std::size_t qb  = bi % q_blocks;
                    const std::size_t hc  = (bi / q_blocks) % h_chunks;
                    const std::size_t kvh = bi / (q_blocks * h_chunks);
                    const std::size_t qi0 = qb * 4;
                    const std::size_t nq  = std::min<std::size_t>(4, seq_q - qi0);
                    const std::size_t g0  = hc * kMaxGqaGrp;
                    const std::size_t ng  = std::min<std::size_t>(kMaxGqaGrp, kv_group - g0);
                    const std::size_t h0  = kvh * kv_group + g0;
                    const bf16* kh_base   = k_base + kvh * max_seq * 64;
                    const bf16* vh_base   = v_base + kvh * max_seq * 64;

                    if (nq == 4) {
                        for (std::size_t g = 0; g < ng; ++g) {
                            const std::size_t h = h0 + g;
                            for (std::size_t r = 0; r < 4; ++r) {
                                simd::bf16_to_f32_row(q_base + (qi0 + r) * q_stride + h * 64, q_buf[g][r], 64);
                                m_max[g][r] = -std::numeric_limits<float>::max();
                                l_sum[g][r] = 0.0f;
                            }
                            std::memset(acc_buf[g], 0, sizeof(acc_buf[g]));
                        }
                        const std::size_t kv_len_max = past_len + qi0 + 4;

                        for (std::size_t t0 = 0; t0 < kv_len_max; t0 += kAvxTileBc) {
                            const std::size_t tile_len = std::min(kAvxTileBc, kv_len_max - t0);
                            const bool full_causal = (t0 + tile_len <= past_len + qi0 + 1);
                            std::size_t len_r[4];
                            for (std::size_t r = 0; r < 4; ++r) {
                                const std::size_t kv_r = past_len + qi0 + r + 1;
                                len_r[r] = (kv_r > t0) ? std::min(tile_len, kv_r - t0) : 0;
                            }

                            // 1. Unpack K tile ONCE into L1d for all ng heads x 4 queries!
                            unpack_bf16_tile64(kh_base + t0 * 64, kv_tile, tile_len);

                            for (std::size_t g = 0; g < ng; ++g) {
                                __m512 q00 = _mm512_load_ps(q_buf[g][0] +  0), q01 = _mm512_load_ps(q_buf[g][0] + 16), q02 = _mm512_load_ps(q_buf[g][0] + 32), q03 = _mm512_load_ps(q_buf[g][0] + 48);
                                __m512 q10 = _mm512_load_ps(q_buf[g][1] +  0), q11 = _mm512_load_ps(q_buf[g][1] + 16), q12 = _mm512_load_ps(q_buf[g][1] + 32), q13 = _mm512_load_ps(q_buf[g][1] + 48);
                                __m512 q20 = _mm512_load_ps(q_buf[g][2] +  0), q21 = _mm512_load_ps(q_buf[g][2] + 16), q22 = _mm512_load_ps(q_buf[g][2] + 32), q23 = _mm512_load_ps(q_buf[g][2] + 48);
                                __m512 q30 = _mm512_load_ps(q_buf[g][3] +  0), q31 = _mm512_load_ps(q_buf[g][3] + 16), q32 = _mm512_load_ps(q_buf[g][3] + 32), q33 = _mm512_load_ps(q_buf[g][3] + 48);

                                for (std::size_t j = 0; j < tile_len; ++j) {
                                    const float* kr = kv_tile + j * 64;
                                    __m512 k0 = _mm512_load_ps(kr +  0), k1 = _mm512_load_ps(kr + 16);
                                    __m512 k2 = _mm512_load_ps(kr + 32), k3 = _mm512_load_ps(kr + 48);
                                    __m512 d0 = _mm512_fmadd_ps(q03, k3, _mm512_fmadd_ps(q02, k2, _mm512_fmadd_ps(q01, k1, _mm512_mul_ps(q00, k0))));
                                    __m512 d1 = _mm512_fmadd_ps(q13, k3, _mm512_fmadd_ps(q12, k2, _mm512_fmadd_ps(q11, k1, _mm512_mul_ps(q10, k0))));
                                    __m512 d2 = _mm512_fmadd_ps(q23, k3, _mm512_fmadd_ps(q22, k2, _mm512_fmadd_ps(q21, k1, _mm512_mul_ps(q20, k0))));
                                    __m512 d3 = _mm512_fmadd_ps(q33, k3, _mm512_fmadd_ps(q32, k2, _mm512_fmadd_ps(q31, k1, _mm512_mul_ps(q30, k0))));
                                    alignas(16) float s4[4];
                                    reduce4_avx512(d0, d1, d2, d3, scale, s4);
                                    scores[0][j] = s4[0]; scores[1][j] = s4[1]; scores[2][j] = s4[2]; scores[3][j] = s4[3];
                                }
                                for (std::size_t r = 0; r < 4; ++r) {
                                    rescale[g][r] = 1.0f;
                                    if (len_r[r] == 0) continue;
                                    float mt = -std::numeric_limits<float>::max();
                                    for (std::size_t j = 0; j < len_r[r]; ++j) {
                                        if (scores[r][j] > mt) mt = scores[r][j];
                                    }
                                    const float mn = std::max(m_max[g][r], mt);
                                    if (l_sum[g][r] > 0.0f) {
                                        rescale[g][r] = simd::fast_exp_scalar(m_max[g][r] - mn);
                                        l_sum[g][r] *= rescale[g][r];
                                    }
                                    m_max[g][r] = mn;
                                    l_sum[g][r] += kv_detail::exp_tile_probs(scores[r], probs[g][r], len_r[r], mn);
                                }
                            }

                            // 2. Unpack V tile ONCE into the same L1d buffer for all ng heads x 4 queries!
                            unpack_bf16_tile64(vh_base + t0 * 64, kv_tile, tile_len);

                            for (std::size_t g = 0; g < ng; ++g) {
                                __m512 a00 = _mm512_load_ps(acc_buf[g][0] +  0), a01 = _mm512_load_ps(acc_buf[g][0] + 16), a02 = _mm512_load_ps(acc_buf[g][0] + 32), a03 = _mm512_load_ps(acc_buf[g][0] + 48);
                                __m512 a10 = _mm512_load_ps(acc_buf[g][1] +  0), a11 = _mm512_load_ps(acc_buf[g][1] + 16), a12 = _mm512_load_ps(acc_buf[g][1] + 32), a13 = _mm512_load_ps(acc_buf[g][1] + 48);
                                __m512 a20 = _mm512_load_ps(acc_buf[g][2] +  0), a21 = _mm512_load_ps(acc_buf[g][2] + 16), a22 = _mm512_load_ps(acc_buf[g][2] + 32), a23 = _mm512_load_ps(acc_buf[g][2] + 48);
                                __m512 a30 = _mm512_load_ps(acc_buf[g][3] +  0), a31 = _mm512_load_ps(acc_buf[g][3] + 16), a32 = _mm512_load_ps(acc_buf[g][3] + 32), a33 = _mm512_load_ps(acc_buf[g][3] + 48);

                                if (rescale[g][0] != 1.0f) { __m512 s = _mm512_set1_ps(rescale[g][0]); a00 = _mm512_mul_ps(a00, s); a01 = _mm512_mul_ps(a01, s); a02 = _mm512_mul_ps(a02, s); a03 = _mm512_mul_ps(a03, s); }
                                if (rescale[g][1] != 1.0f) { __m512 s = _mm512_set1_ps(rescale[g][1]); a10 = _mm512_mul_ps(a10, s); a11 = _mm512_mul_ps(a11, s); a12 = _mm512_mul_ps(a12, s); a13 = _mm512_mul_ps(a13, s); }
                                if (rescale[g][2] != 1.0f) { __m512 s = _mm512_set1_ps(rescale[g][2]); a20 = _mm512_mul_ps(a20, s); a21 = _mm512_mul_ps(a21, s); a22 = _mm512_mul_ps(a22, s); a23 = _mm512_mul_ps(a23, s); }
                                if (rescale[g][3] != 1.0f) { __m512 s = _mm512_set1_ps(rescale[g][3]); a30 = _mm512_mul_ps(a30, s); a31 = _mm512_mul_ps(a31, s); a32 = _mm512_mul_ps(a32, s); a33 = _mm512_mul_ps(a33, s); }

                                if (full_causal) {
                                    for (std::size_t jj = 0; jj < tile_len; ++jj) {
                                        const float* vr = kv_tile + jj * 64;
                                        __m512 v0 = _mm512_load_ps(vr +  0), v1 = _mm512_load_ps(vr + 16);
                                        __m512 v2 = _mm512_load_ps(vr + 32), v3 = _mm512_load_ps(vr + 48);
                                        __m512 p0 = _mm512_set1_ps(probs[g][0][jj]);
                                        __m512 p1 = _mm512_set1_ps(probs[g][1][jj]);
                                        __m512 p2 = _mm512_set1_ps(probs[g][2][jj]);
                                        __m512 p3 = _mm512_set1_ps(probs[g][3][jj]);
                                        a00 = _mm512_fmadd_ps(p0, v0, a00); a01 = _mm512_fmadd_ps(p0, v1, a01); a02 = _mm512_fmadd_ps(p0, v2, a02); a03 = _mm512_fmadd_ps(p0, v3, a03);
                                        a10 = _mm512_fmadd_ps(p1, v0, a10); a11 = _mm512_fmadd_ps(p1, v1, a11); a12 = _mm512_fmadd_ps(p1, v2, a12); a13 = _mm512_fmadd_ps(p1, v3, a13);
                                        a20 = _mm512_fmadd_ps(p2, v0, a20); a21 = _mm512_fmadd_ps(p2, v1, a21); a22 = _mm512_fmadd_ps(p2, v2, a22); a23 = _mm512_fmadd_ps(p2, v3, a23);
                                        a30 = _mm512_fmadd_ps(p3, v0, a30); a31 = _mm512_fmadd_ps(p3, v1, a31); a32 = _mm512_fmadd_ps(p3, v2, a32); a33 = _mm512_fmadd_ps(p3, v3, a33);
                                    }
                                } else {
                                    for (std::size_t jj = 0; jj < tile_len; ++jj) {
                                        const float* vr = kv_tile + jj * 64;
                                        __m512 v0 = _mm512_load_ps(vr +  0), v1 = _mm512_load_ps(vr + 16);
                                        __m512 v2 = _mm512_load_ps(vr + 32), v3 = _mm512_load_ps(vr + 48);
                                        if (jj < len_r[0]) { __m512 p = _mm512_set1_ps(probs[g][0][jj]); a00 = _mm512_fmadd_ps(p, v0, a00); a01 = _mm512_fmadd_ps(p, v1, a01); a02 = _mm512_fmadd_ps(p, v2, a02); a03 = _mm512_fmadd_ps(p, v3, a03); }
                                        if (jj < len_r[1]) { __m512 p = _mm512_set1_ps(probs[g][1][jj]); a10 = _mm512_fmadd_ps(p, v0, a10); a11 = _mm512_fmadd_ps(p, v1, a11); a12 = _mm512_fmadd_ps(p, v2, a12); a13 = _mm512_fmadd_ps(p, v3, a13); }
                                        if (jj < len_r[2]) { __m512 p = _mm512_set1_ps(probs[g][2][jj]); a20 = _mm512_fmadd_ps(p, v0, a20); a21 = _mm512_fmadd_ps(p, v1, a21); a22 = _mm512_fmadd_ps(p, v2, a22); a23 = _mm512_fmadd_ps(p, v3, a23); }
                                        if (jj < len_r[3]) { __m512 p = _mm512_set1_ps(probs[g][3][jj]); a30 = _mm512_fmadd_ps(p, v0, a30); a31 = _mm512_fmadd_ps(p, v1, a31); a32 = _mm512_fmadd_ps(p, v2, a32); a33 = _mm512_fmadd_ps(p, v3, a33); }
                                    }
                                }

                                _mm512_store_ps(acc_buf[g][0] +  0, a00); _mm512_store_ps(acc_buf[g][0] + 16, a01); _mm512_store_ps(acc_buf[g][0] + 32, a02); _mm512_store_ps(acc_buf[g][0] + 48, a03);
                                _mm512_store_ps(acc_buf[g][1] +  0, a10); _mm512_store_ps(acc_buf[g][1] + 16, a11); _mm512_store_ps(acc_buf[g][1] + 32, a12); _mm512_store_ps(acc_buf[g][1] + 48, a13);
                                _mm512_store_ps(acc_buf[g][2] +  0, a20); _mm512_store_ps(acc_buf[g][2] + 16, a21); _mm512_store_ps(acc_buf[g][2] + 32, a22); _mm512_store_ps(acc_buf[g][2] + 48, a23);
                                _mm512_store_ps(acc_buf[g][3] +  0, a30); _mm512_store_ps(acc_buf[g][3] + 16, a31); _mm512_store_ps(acc_buf[g][3] + 32, a32); _mm512_store_ps(acc_buf[g][3] + 48, a33);
                            }
                        }

                        for (std::size_t g = 0; g < ng; ++g) {
                            const std::size_t h = h0 + g;
                            for (std::size_t r = 0; r < 4; ++r) {
                                const float inv_l = (l_sum[g][r] > 0.0f) ? (1.0f / l_sum[g][r]) : 0.0f;
                                scale_f32(acc_buf[g][r], inv_l, 64);
                                simd::f32_to_bf16_row(acc_buf[g][r], o_base + (qi0 + r) * q_stride + h * 64, 64);
                            }
                        }
                    } else {
                        for (std::size_t g = 0; g < ng; ++g) {
                            const std::size_t h = h0 + g;
                            for (std::size_t r = 0; r < nq; ++r) {
                                const std::size_t qi = qi0 + r;
                                const std::size_t kv_len = past_len + qi + 1;
                                simd::bf16_to_f32_row(q_base + qi * q_stride + h * 64, q_buf[0][0], 64);
                                std::fill(out_tmp, out_tmp + 64, 0.0f);
                                float mm = -std::numeric_limits<float>::max();
                                float ls = 0.0f;
                                for (std::size_t t0 = 0; t0 < kv_len; t0 += kAvxTileBc) {
                                    const std::size_t tile_len = std::min(kAvxTileBc, kv_len - t0);
                                    float m_tile = -std::numeric_limits<float>::max();
                                    for (std::size_t j = 0; j < tile_len; ++j) {
                                        float s = dot_f32_bf16(q_buf[0][0], kh_base + (t0 + j) * 64, 64) * scale;
                                        scores[0][j] = s;
                                        if (s > m_tile) m_tile = s;
                                    }
                                    const float m_new = std::max(mm, m_tile);
                                    if (ls > 0.0f) {
                                        const float rs = simd::fast_exp_scalar(mm - m_new);
                                        ls *= rs;
                                        scale_f32(out_tmp, rs, 64);
                                    }
                                    mm = m_new;
                                    ls += kv_detail::exp_tile_probs(scores[0], probs[0][0], tile_len, m_new);
                                    for (std::size_t jj = 0; jj < tile_len; ++jj) {
                                        axpy_f32_bf16(out_tmp, probs[0][0][jj], vh_base + (t0 + jj) * 64, 64);
                                    }
                                }
                                const float inv_l = (ls > 0.0f) ? (1.0f / ls) : 0.0f;
                                scale_f32(out_tmp, inv_l, 64);
                                simd::f32_to_bf16_row(out_tmp, o_base + qi * q_stride + h * 64, 64);
                            }
                        }
                    }
                }
            });
        return;
    }

    // Generalized 4-query x GQA-group AVX-512 Flash-GQA prefill (head_dim == 128 or 256, optional sliding window):
    // unpacks K/V BF16 tiles once into L1d (32*256*4B = 32KB) and computes 4 queries simultaneously.
    if (seq_q >= 4 && (head_dim == 128 || head_dim == 256) && logit_softcap <= 0.0f && past_len + seq_q <= max_seq) {
        constexpr std::size_t kMaxAvxTileBc = 64;
        const std::size_t kAvxTileBc = planner.attention_prefill_tile_bc(head_dim);   // profiled (legacy 32)
        constexpr std::size_t kMaxGqaGrp = 8;
        const std::size_t q_blocks = (seq_q + 3) / 4;
        const std::size_t h_chunks = (kv_group + kMaxGqaGrp - 1) / kMaxGqaGrp;
        const std::size_t total_blocks = num_kv_heads * h_chunks * q_blocks;
        const OpPlan plan = planner.plan_attention(num_heads * seq_q, past_len + seq_q);
        const std::size_t q_stride = num_heads * head_dim;

        pool.parallel_for(total_blocks, 1, plan.num_threads,
            [=](std::size_t b0, std::size_t b1, std::size_t) {
                static thread_local aligned_vector<float> kv_tile_vec, q_buf_vec, acc_buf_vec;
                if (kv_tile_vec.size() < kAvxTileBc * head_dim) kv_tile_vec.resize(kAvxTileBc * head_dim);
                if (q_buf_vec.size()   < kMaxGqaGrp * 4 * head_dim) q_buf_vec.resize(kMaxGqaGrp * 4 * head_dim);
                if (acc_buf_vec.size() < kMaxGqaGrp * 4 * head_dim) acc_buf_vec.resize(kMaxGqaGrp * 4 * head_dim);
                float* kv_tile = kv_tile_vec.data();
                float* q_buf   = q_buf_vec.data();
                float* acc_buf = acc_buf_vec.data();
                alignas(64) float scores[4][kMaxAvxTileBc];
                alignas(64) float probs[kMaxGqaGrp][4][kMaxAvxTileBc];
                float m_max[kMaxGqaGrp][4];
                float l_sum[kMaxGqaGrp][4];
                float rescale[kMaxGqaGrp][4];
                std::size_t j_lo_arr[4]{}, j_hi_arr[4]{};

                for (std::size_t bi = b0; bi < b1; ++bi) {
                    const std::size_t qb  = bi % q_blocks;
                    const std::size_t hc  = (bi / q_blocks) % h_chunks;
                    const std::size_t kvh = bi / (q_blocks * h_chunks);
                    const std::size_t qi0 = qb * 4;
                    const std::size_t nq  = std::min<std::size_t>(4, seq_q - qi0);
                    const std::size_t g0  = hc * kMaxGqaGrp;
                    const std::size_t ng  = std::min<std::size_t>(kMaxGqaGrp, kv_group - g0);
                    const std::size_t h0  = kvh * kv_group + g0;
                    const bf16* kh_base   = k_base + kvh * max_seq * head_dim;
                    const bf16* vh_base   = v_base + kvh * max_seq * head_dim;

                    std::size_t kv_len_r[4]{}, kv_beg_r[4]{};
                    for (std::size_t r = 0; r < nq; ++r) {
                        kv_len_r[r] = past_len + qi0 + r + 1;
                        kv_beg_r[r] = (sliding_window > 0 && kv_len_r[r] > sliding_window)
                            ? (kv_len_r[r] - sliding_window) : 0;
                    }
                    const std::size_t t_min = kv_beg_r[0];
                    const std::size_t t_max = kv_len_r[nq - 1];

                    for (std::size_t g = 0; g < ng; ++g) {
                        const std::size_t h = h0 + g;
                        for (std::size_t r = 0; r < nq; ++r) {
                            simd::bf16_to_f32_row(
                                q_base + (qi0 + r) * q_stride + h * head_dim,
                                q_buf + (g * 4 + r) * head_dim, head_dim);
                            m_max[g][r] = -std::numeric_limits<float>::max();
                            l_sum[g][r] = 0.0f;
                        }
                        std::memset(acc_buf + g * 4 * head_dim, 0, nq * head_dim * sizeof(float));
                    }

                    for (std::size_t t0 = t_min; t0 < t_max; t0 += kAvxTileBc) {
                        const std::size_t tile_len = std::min(kAvxTileBc, t_max - t0);
                        bool all_full = (nq == 4);
                        for (std::size_t r = 0; r < nq; ++r) {
                            j_lo_arr[r] = (kv_beg_r[r] > t0) ? std::min(tile_len, kv_beg_r[r] - t0) : 0;
                            j_hi_arr[r] = (kv_len_r[r] > t0) ? std::min(tile_len, kv_len_r[r] - t0) : 0;
                            if (j_lo_arr[r] != 0 || j_hi_arr[r] != tile_len) all_full = false;
                        }

                        // 1. Unpack K tile ONCE into L1d for all ng heads x nq queries
                        for (std::size_t j = 0; j < tile_len; ++j) {
                            simd::bf16_to_f32_row(kh_base + (t0 + j) * head_dim, kv_tile + j * head_dim, head_dim);
                        }

                        for (std::size_t g = 0; g < ng; ++g) {
                            const float* qr0 = q_buf + (g * 4 + 0) * head_dim;
                            const float* qr1 = q_buf + (g * 4 + 1) * head_dim;
                            const float* qr2 = q_buf + (g * 4 + 2) * head_dim;
                            const float* qr3 = q_buf + (g * 4 + 3) * head_dim;

                            if (nq == 4) {
                                for (std::size_t j = 0; j < tile_len; ++j) {
                                    const float* kr = kv_tile + j * head_dim;
                                    __m512 d0 = _mm512_setzero_ps(), d1 = _mm512_setzero_ps();
                                    __m512 d2 = _mm512_setzero_ps(), d3 = _mm512_setzero_ps();
                                    for (std::size_t d = 0; d < head_dim; d += 64) {
                                        __m512 k0 = _mm512_load_ps(kr + d +  0), k1 = _mm512_load_ps(kr + d + 16);
                                        __m512 k2 = _mm512_load_ps(kr + d + 32), k3 = _mm512_load_ps(kr + d + 48);
                                        d0 = _mm512_fmadd_ps(_mm512_load_ps(qr0 + d +  0), k0, d0);
                                        d0 = _mm512_fmadd_ps(_mm512_load_ps(qr0 + d + 16), k1, d0);
                                        d0 = _mm512_fmadd_ps(_mm512_load_ps(qr0 + d + 32), k2, d0);
                                        d0 = _mm512_fmadd_ps(_mm512_load_ps(qr0 + d + 48), k3, d0);
                                        d1 = _mm512_fmadd_ps(_mm512_load_ps(qr1 + d +  0), k0, d1);
                                        d1 = _mm512_fmadd_ps(_mm512_load_ps(qr1 + d + 16), k1, d1);
                                        d1 = _mm512_fmadd_ps(_mm512_load_ps(qr1 + d + 32), k2, d1);
                                        d1 = _mm512_fmadd_ps(_mm512_load_ps(qr1 + d + 48), k3, d1);
                                        d2 = _mm512_fmadd_ps(_mm512_load_ps(qr2 + d +  0), k0, d2);
                                        d2 = _mm512_fmadd_ps(_mm512_load_ps(qr2 + d + 16), k1, d2);
                                        d2 = _mm512_fmadd_ps(_mm512_load_ps(qr2 + d + 32), k2, d2);
                                        d2 = _mm512_fmadd_ps(_mm512_load_ps(qr2 + d + 48), k3, d2);
                                        d3 = _mm512_fmadd_ps(_mm512_load_ps(qr3 + d +  0), k0, d3);
                                        d3 = _mm512_fmadd_ps(_mm512_load_ps(qr3 + d + 16), k1, d3);
                                        d3 = _mm512_fmadd_ps(_mm512_load_ps(qr3 + d + 32), k2, d3);
                                        d3 = _mm512_fmadd_ps(_mm512_load_ps(qr3 + d + 48), k3, d3);
                                    }
                                    alignas(16) float s4[4];
                                    reduce4_avx512(d0, d1, d2, d3, scale, s4);
                                    scores[0][j] = s4[0]; scores[1][j] = s4[1];
                                    scores[2][j] = s4[2]; scores[3][j] = s4[3];
                                }
                            } else {
                                for (std::size_t r = 0; r < nq; ++r) {
                                    const float* qr = q_buf + (g * 4 + r) * head_dim;
                                    for (std::size_t j = j_lo_arr[r]; j < j_hi_arr[r]; ++j) {
                                        const float* kr = kv_tile + j * head_dim;
                                        __m512 dacc = _mm512_setzero_ps();
                                        for (std::size_t d = 0; d < head_dim; d += 16) {
                                            dacc = _mm512_fmadd_ps(_mm512_load_ps(qr + d), _mm512_load_ps(kr + d), dacc);
                                        }
                                        scores[r][j] = simd::hsum_avx512(dacc) * scale;
                                    }
                                }
                            }

                            for (std::size_t r = 0; r < nq; ++r) {
                                const std::size_t jlo = j_lo_arr[r];
                                const std::size_t jhi = j_hi_arr[r];
                                rescale[g][r] = 1.0f;
                                if (jlo >= jhi) continue;
                                float mt = -std::numeric_limits<float>::max();
                                for (std::size_t j = jlo; j < jhi; ++j) {
                                    if (scores[r][j] > mt) mt = scores[r][j];
                                }
                                const float mn = std::max(m_max[g][r], mt);
                                if (l_sum[g][r] > 0.0f) {
                                    rescale[g][r] = simd::fast_exp_scalar(m_max[g][r] - mn);
                                    l_sum[g][r] *= rescale[g][r];
                                }
                                m_max[g][r] = mn;
                                l_sum[g][r] += kv_detail::exp_tile_probs(scores[r] + jlo, probs[g][r] + jlo, jhi - jlo, mn);
                            }
                        }

                        // 2. Unpack V tile ONCE into L1d for all ng heads x nq queries
                        for (std::size_t j = 0; j < tile_len; ++j) {
                            simd::bf16_to_f32_row(vh_base + (t0 + j) * head_dim, kv_tile + j * head_dim, head_dim);
                        }

                        for (std::size_t g = 0; g < ng; ++g) {
                            float* ag = acc_buf + g * 4 * head_dim;
                            if (all_full) {
                                float* ac0 = ag + 0 * head_dim; float* ac1 = ag + 1 * head_dim;
                                float* ac2 = ag + 2 * head_dim; float* ac3 = ag + 3 * head_dim;
                                __m512 rs0 = _mm512_set1_ps(rescale[g][0]), rs1 = _mm512_set1_ps(rescale[g][1]);
                                __m512 rs2 = _mm512_set1_ps(rescale[g][2]), rs3 = _mm512_set1_ps(rescale[g][3]);
                                for (std::size_t d = 0; d < head_dim; d += 64) {
                                    __m512 a00 = _mm512_mul_ps(_mm512_load_ps(ac0 + d +  0), rs0), a01 = _mm512_mul_ps(_mm512_load_ps(ac0 + d + 16), rs0), a02 = _mm512_mul_ps(_mm512_load_ps(ac0 + d + 32), rs0), a03 = _mm512_mul_ps(_mm512_load_ps(ac0 + d + 48), rs0);
                                    __m512 a10 = _mm512_mul_ps(_mm512_load_ps(ac1 + d +  0), rs1), a11 = _mm512_mul_ps(_mm512_load_ps(ac1 + d + 16), rs1), a12 = _mm512_mul_ps(_mm512_load_ps(ac1 + d + 32), rs1), a13 = _mm512_mul_ps(_mm512_load_ps(ac1 + d + 48), rs1);
                                    __m512 a20 = _mm512_mul_ps(_mm512_load_ps(ac2 + d +  0), rs2), a21 = _mm512_mul_ps(_mm512_load_ps(ac2 + d + 16), rs2), a22 = _mm512_mul_ps(_mm512_load_ps(ac2 + d + 32), rs2), a23 = _mm512_mul_ps(_mm512_load_ps(ac2 + d + 48), rs2);
                                    __m512 a30 = _mm512_mul_ps(_mm512_load_ps(ac3 + d +  0), rs3), a31 = _mm512_mul_ps(_mm512_load_ps(ac3 + d + 16), rs3), a32 = _mm512_mul_ps(_mm512_load_ps(ac3 + d + 32), rs3), a33 = _mm512_mul_ps(_mm512_load_ps(ac3 + d + 48), rs3);
                                    for (std::size_t jj = 0; jj < tile_len; ++jj) {
                                        const float* vr = kv_tile + jj * head_dim + d;
                                        __m512 v0 = _mm512_load_ps(vr +  0), v1 = _mm512_load_ps(vr + 16);
                                        __m512 v2 = _mm512_load_ps(vr + 32), v3 = _mm512_load_ps(vr + 48);
                                        __m512 p0 = _mm512_set1_ps(probs[g][0][jj]);
                                        __m512 p1 = _mm512_set1_ps(probs[g][1][jj]);
                                        __m512 p2 = _mm512_set1_ps(probs[g][2][jj]);
                                        __m512 p3 = _mm512_set1_ps(probs[g][3][jj]);
                                        a00 = _mm512_fmadd_ps(p0, v0, a00); a01 = _mm512_fmadd_ps(p0, v1, a01); a02 = _mm512_fmadd_ps(p0, v2, a02); a03 = _mm512_fmadd_ps(p0, v3, a03);
                                        a10 = _mm512_fmadd_ps(p1, v0, a10); a11 = _mm512_fmadd_ps(p1, v1, a11); a12 = _mm512_fmadd_ps(p1, v2, a12); a13 = _mm512_fmadd_ps(p1, v3, a13);
                                        a20 = _mm512_fmadd_ps(p2, v0, a20); a21 = _mm512_fmadd_ps(p2, v1, a21); a22 = _mm512_fmadd_ps(p2, v2, a22); a23 = _mm512_fmadd_ps(p2, v3, a23);
                                        a30 = _mm512_fmadd_ps(p3, v0, a30); a31 = _mm512_fmadd_ps(p3, v1, a31); a32 = _mm512_fmadd_ps(p3, v2, a32); a33 = _mm512_fmadd_ps(p3, v3, a33);
                                    }
                                    _mm512_store_ps(ac0 + d +  0, a00); _mm512_store_ps(ac0 + d + 16, a01); _mm512_store_ps(ac0 + d + 32, a02); _mm512_store_ps(ac0 + d + 48, a03);
                                    _mm512_store_ps(ac1 + d +  0, a10); _mm512_store_ps(ac1 + d + 16, a11); _mm512_store_ps(ac1 + d + 32, a12); _mm512_store_ps(ac1 + d + 48, a13);
                                    _mm512_store_ps(ac2 + d +  0, a20); _mm512_store_ps(ac2 + d + 16, a21); _mm512_store_ps(ac2 + d + 32, a22); _mm512_store_ps(ac2 + d + 48, a23);
                                    _mm512_store_ps(ac3 + d +  0, a30); _mm512_store_ps(ac3 + d + 16, a31); _mm512_store_ps(ac3 + d + 32, a32); _mm512_store_ps(ac3 + d + 48, a33);
                                }
                            } else {
                                for (std::size_t r = 0; r < nq; ++r) {
                                    const std::size_t jlo = j_lo_arr[r];
                                    const std::size_t jhi = j_hi_arr[r];
                                    if (jlo >= jhi) continue;
                                    float* acr = ag + r * head_dim;
                                    if (rescale[g][r] != 1.0f) scale_f32(acr, rescale[g][r], head_dim);
                                    for (std::size_t jj = jlo; jj < jhi; ++jj) {
                                        const __m512 pv = _mm512_set1_ps(probs[g][r][jj]);
                                        const float* vr = kv_tile + jj * head_dim;
                                        for (std::size_t d = 0; d < head_dim; d += 16) {
                                            _mm512_store_ps(acr + d, _mm512_fmadd_ps(pv, _mm512_load_ps(vr + d), _mm512_load_ps(acr + d)));
                                        }
                                    }
                                }
                            }
                        }
                    }

                    for (std::size_t g = 0; g < ng; ++g) {
                        const std::size_t h = h0 + g;
                        for (std::size_t r = 0; r < nq; ++r) {
                            const float inv_l = (l_sum[g][r] > 0.0f) ? (1.0f / l_sum[g][r]) : 0.0f;
                            float* acr = acc_buf + (g * 4 + r) * head_dim;
                            scale_f32(acr, inv_l, head_dim);
                            simd::f32_to_bf16_row(acr, o_base + (qi0 + r) * q_stride + h * head_dim, head_dim);
                        }
                    }
                }
            });
        return;
    }
#endif

    const std::size_t total_work = num_heads * seq_q;
    const OpPlan plan = planner.plan_attention(total_work, past_len + seq_q);

    pool.parallel_for(total_work, 1, plan.num_threads,
        [=](std::size_t w0, std::size_t w1, std::size_t) {
            static thread_local aligned_vector<float> q_f32;
            static thread_local aligned_vector<float> acc;
            if (q_f32.size() < head_dim) q_f32.resize(head_dim);
            if (acc.size()   < head_dim) acc.resize(head_dim);

            alignas(64) float scores[kMaxTileBc];
            alignas(64) float probs[kMaxTileBc];

            for (std::size_t wi = w0; wi < w1; ++wi) {
                const std::size_t h   = wi / seq_q;
                const std::size_t qi  = wi % seq_q;
                const std::size_t kvh = h / kv_group;
                const std::size_t kv_len = std::min(past_len + qi + 1, max_seq); // causal mask clamped to max_seq!
                const std::size_t t_start = (sliding_window > 0 && kv_len > sliding_window) ? (kv_len - sliding_window) : 0;

                const bf16* q_row = q_base + qi * (num_heads * head_dim) + h * head_dim;
                simd::bf16_to_f32_row(q_row, q_f32.data(), head_dim);

                std::fill(acc.begin(), acc.begin() + head_dim, 0.0f);
                float m_max = -std::numeric_limits<float>::max();
                float l_sum = 0.0f;

                const bf16* kh_base = k_base + kvh * max_seq * head_dim;
                const bf16* vh_base = v_base + kvh * max_seq * head_dim;

                for (std::size_t t0 = t_start; t0 < kv_len; t0 += kTileBc) {
                    const std::size_t tile_len = std::min(kTileBc, kv_len - t0);

                    float m_tile = -std::numeric_limits<float>::max();
                    for (std::size_t j = 0; j < tile_len; ++j) {
                        const std::size_t t = t0 + j;
                        if (t + 2 < kv_len) simd::prefetch_t0(kh_base + (t + 2) * head_dim);
                        float s = dot_f32_bf16(q_f32.data(), kh_base + t * head_dim, head_dim) * scale;
                        if (logit_softcap > 0.0f) s = logit_softcap * std::tanh(s / logit_softcap);
                        scores[j] = s;
                        if (s > m_tile) m_tile = s;
                    }

                    const float m_new = std::max(m_max, m_tile);
                    if (l_sum > 0.0f) {
                        const float rescale = simd::fast_exp_scalar(m_max - m_new);
                        l_sum *= rescale;
                        scale_f32(acc.data(), rescale, head_dim);
                    }
                    m_max = m_new;
                    l_sum += kv_detail::exp_tile_probs(scores, probs, tile_len, m_new);

                    for (std::size_t jj = 0; jj < tile_len; ++jj) {
                        const std::size_t t = t0 + jj;
                        if (t + 2 < kv_len) simd::prefetch_t0(vh_base + (t + 2) * head_dim);
                        axpy_f32_bf16(acc.data(), probs[jj], vh_base + t * head_dim, head_dim);
                    }
                }

                const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
                scale_f32(acc.data(), inv_l, head_dim);

                bf16* o_row = o_base + qi * (num_heads * head_dim) + h * head_dim;
                simd::f32_to_bf16_row(acc.data(), o_row, head_dim);
            }
        });
}

// Quantized KV-Cache FlashAttention-2 (`kv_mode`: 1 = INT8, 2 = FP8_E4M3, 3 = Q4_0)
inline void flash_gqa_quant_kv(
    mdspan2d<bf16> Out,
    mdspan2d<const bf16> Q,
    const std::uint8_t* k_q_layer,
    const std::uint8_t* v_q_layer,
    const float* k_scales,
    const float* v_scales,
    std::size_t q_row_bytes,
    int kv_mode,
    std::size_t max_seq,
    std::size_t past_len,
    std::size_t num_heads,
    std::size_t num_kv_heads,
    std::size_t head_dim,
    const RuntimePlanner& planner,
    ThreadPool& pool,
    std::size_t sliding_window = 0,
    float logit_softcap = 0.0f,
    float scale_override = 0.0f)
{
    constexpr std::size_t kMaxTileBc = 64;                     // stack arrays sized for the largest probed tile
    const std::size_t kTileBc = planner.attention_tile_bc();    // profiled B_c in {16, 32, 64} (default 32)
    const std::size_t seq_q = Q.extent(0);
    if (seq_q == 0 || num_heads == 0 || num_kv_heads == 0 || head_dim == 0 || max_seq == 0) return;
    const std::size_t kv_group = num_heads / num_kv_heads;
    const float scale = (scale_override > 0.0f) ? scale_override : (1.0f / std::sqrt(static_cast<float>(head_dim)));
    const std::size_t total_work = num_heads * seq_q;
    const OpPlan plan = planner.plan_attention(total_work, past_len + seq_q);

    const bf16* q_base = Q.data_handle();
    bf16* o_base = Out.data_handle();

    const auto decode = [=](bool values, std::size_t kvh, std::size_t at, std::size_t n, bf16* stage) -> const bf16* {
        float row[1024];
        for (std::size_t i = 0; i < n; ++i) {
            const std::size_t slot = kvh * max_seq + at + i;
            kv_detail::decode_quant_kv_row(row, (values ? v_q_layer : k_q_layer) + slot * q_row_bytes, (values ? v_scales : k_scales)[slot], head_dim, kv_mode);
            simd::f32_to_bf16_row(row, stage + i * head_dim, head_dim);
        }
        return stage;
    };
    if (past_len + seq_q <= max_seq && head_dim <= 1024) {
        const tile::AttentionJob job{q_base, o_base, seq_q, past_len, num_heads, num_kv_heads, head_dim, sliding_window, scale, logit_softcap};
        if (tile::attention(job, decode, pool, plan.num_threads) ||
            tile::attention_rows({&job, 1}, [&](std::size_t, auto... at) { return decode(at...); }, pool, plan.num_threads)) return;
    }

    pool.parallel_for(total_work, 1, plan.num_threads,
        [=](std::size_t w0, std::size_t w1, std::size_t) {
            static thread_local aligned_vector<float> q_f32;
            static thread_local aligned_vector<float> acc;
            if (q_f32.size() < head_dim) q_f32.resize(head_dim);
            if (acc.size()   < head_dim) acc.resize(head_dim);
            alignas(64) float scores[kMaxTileBc];
            alignas(64) float probs[kMaxTileBc];

            for (std::size_t wi = w0; wi < w1; ++wi) {
                const std::size_t h   = wi / seq_q;
                const std::size_t qi  = wi % seq_q;
                const std::size_t kvh = h / kv_group;
                const std::size_t kv_len = std::min(past_len + qi + 1, max_seq);
                const std::size_t t_start = (sliding_window > 0 && kv_len > sliding_window) ? (kv_len - sliding_window) : 0;

                simd::bf16_to_f32_row(q_base + qi * (num_heads * head_dim) + h * head_dim, q_f32.data(), head_dim);
                std::fill(acc.begin(), acc.begin() + head_dim, 0.0f);
                float m_max = -std::numeric_limits<float>::max();
                float l_sum = 0.0f;

                const std::uint8_t* kh_q = k_q_layer + kvh * max_seq * q_row_bytes;
                const std::uint8_t* vh_q = v_q_layer + kvh * max_seq * q_row_bytes;
                const float* kh_s = k_scales + kvh * max_seq;
                const float* vh_s = v_scales + kvh * max_seq;

                for (std::size_t t0 = t_start; t0 < kv_len; t0 += kTileBc) {
                    const std::size_t tile_len = std::min(kTileBc, kv_len - t0);
                    float m_tile = -std::numeric_limits<float>::max();
                    for (std::size_t j = 0; j < tile_len; ++j) {
                        const std::size_t t = t0 + j;
                        float s = kv_detail::dot_f32_quant_kv(
                            q_f32.data(), kh_q + t * q_row_bytes, kh_s[t], head_dim, kv_mode) * scale;
                        if (logit_softcap > 0.0f) s = logit_softcap * std::tanh(s / logit_softcap);
                        scores[j] = s;
                        if (s > m_tile) m_tile = s;
                    }
                    const float m_new = std::max(m_max, m_tile);
                    if (l_sum > 0.0f) {
                        const float rescale = simd::fast_exp_scalar(m_max - m_new);
                        l_sum *= rescale;
                        scale_f32(acc.data(), rescale, head_dim);
                    }
                    m_max = m_new;
                    l_sum += kv_detail::exp_tile_probs(scores, probs, tile_len, m_new);
                    for (std::size_t jj = 0; jj < tile_len; ++jj) {
                        const std::size_t t = t0 + jj;
                        kv_detail::axpy_f32_quant_kv(
                            acc.data(), probs[jj], vh_q + t * q_row_bytes, vh_s[t], head_dim, kv_mode);
                    }
                }
                const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
                scale_f32(acc.data(), inv_l, head_dim);
                simd::f32_to_bf16_row(acc.data(), o_base + qi * (num_heads * head_dim) + h * head_dim, head_dim);
            }
        });
}

// True PagedAttention Flash-GQA reading disjoint physical KV blocks via block_tables
inline void flash_gqa_paged_bf16(
    mdspan2d<bf16> Out,
    mdspan2d<const bf16> Q,
    const bf16* k_pool,
    const bf16* v_pool,
    std::size_t layer_idx,
    std::size_t num_layers,
    std::size_t block_size,
    std::span<const std::size_t> seq_lens,
    std::span<const std::size_t> past_lens,
    std::span<const std::uint32_t> block_tables,
    std::size_t max_blocks_per_seq,
    std::size_t num_heads,
    std::size_t num_kv_heads,
    std::size_t head_dim,
    const RuntimePlanner& planner,
    ThreadPool& pool,
    std::size_t sliding_window = 0,
    float logit_softcap = 0.0f,
    float scale_override = 0.0f)
{
    constexpr std::size_t kMaxTileBc = 64;                     // stack arrays sized for the largest probed tile
    const std::size_t kTileBc = planner.attention_tile_bc();    // profiled B_c in {16, 32, 64} (default 32)
    const std::size_t B = seq_lens.size();
    const std::size_t total_tok = Q.extent(0);
    if (B == 0 || total_tok == 0 || block_size == 0 || num_heads == 0 || num_kv_heads == 0 || head_dim == 0 || max_blocks_per_seq == 0) return;

    const std::size_t kv_group = num_heads / num_kv_heads;
    const float scale = (scale_override > 0.0f) ? scale_override : (1.0f / std::sqrt(static_cast<float>(head_dim)));
    const bf16* q_base = Q.data_handle();
    bf16* o_base = Out.data_handle();
    const std::size_t head_block_stride = block_size * head_dim;
    const auto slot_of = [=](const std::uint32_t* seq_bt, const bf16* pool_p, std::size_t kvh, std::size_t pos) -> const bf16* {
        const std::size_t blk = seq_bt[pos / block_size];
        return pool_p + ((blk * num_layers + layer_idx) * num_kv_heads + kvh) * head_block_stride + pos % block_size * head_dim;
    };

    const auto rows_of = [=](const std::uint32_t* bt, bool values, std::size_t kvh, std::size_t t, std::size_t n, bf16* stage) -> const bf16* {
        const bf16* p = values ? v_pool : k_pool;
        if (t % block_size + n <= block_size) return slot_of(bt, p, kvh, t);
        for (std::size_t i = 0; i < n; ++i) std::copy_n(slot_of(bt, p, kvh, t + i), head_dim, stage + i * head_dim);
        return stage;
    };

    // Sequences with a few queries are computed together
    std::vector<tile::AttentionJob> few;
    std::vector<const std::uint32_t*> few_tables;
    std::size_t few_work = 0, few_len = 0;
    // Rows left for the row kernels: sequence, position in it, and row in Q and Out
    std::vector<std::size_t> tok_b, tok_qi, tok_row;
    std::size_t off = 0;
    std::size_t max_kv_len = 1;
    for (std::size_t b = 0; b < B; ++b) {
        if (seq_lens[b] > 0) {
            max_kv_len = std::max(max_kv_len, past_lens[b] + seq_lens[b]);
        }
        const std::uint32_t* bt = block_tables.data() + b * max_blocks_per_seq;
        const std::size_t kv_len = past_lens[b] + seq_lens[b], width = num_heads * head_dim;
        if (seq_lens[b] > 0 && kv_len <= max_blocks_per_seq * block_size && off + seq_lens[b] <= total_tok) {
            const tile::AttentionJob job{q_base + off * width, o_base + off * width, seq_lens[b], past_lens[b], num_heads, num_kv_heads, head_dim, sliding_window, scale, logit_softcap};
            const bool done = tile::attention(job, [&](auto... at) { return rows_of(bt, at...); }, pool, planner.plan_attention(num_heads * seq_lens[b], kv_len).num_threads);
            if (done || tile::has_attention_rows()) {
                if (!done) {
                    few.push_back(job);
                    few_tables.push_back(bt);
                    few_work += num_heads * seq_lens[b];
                    few_len = std::max(few_len, kv_len);
                }
                off += seq_lens[b];
                continue;
            }
        }
        for (std::size_t q = 0; q < seq_lens[b] && off < total_tok; ++q, ++off) {
            tok_b.push_back(b);
            tok_qi.push_back(q);
            tok_row.push_back(off);
        }
    }

    if (!few.empty())
        (void)tile::attention_rows(few, [&](std::size_t job, auto... at) { return rows_of(few_tables[job], at...); }, pool, planner.plan_attention(few_work, few_len).num_threads);

    const std::size_t num_rows = tok_row.size(), total_work = num_heads * num_rows;
    if (num_rows == 0) return;
    const std::size_t* row_ptr = tok_row.data();
    const std::size_t* tb_ptr  = tok_b.data();
    const std::size_t* tqi_ptr = tok_qi.data();
    const std::size_t* pl_ptr  = past_lens.data();
    const std::uint32_t* bt_ptr = block_tables.data();

    pool.parallel_for(total_work, 1, planner.plan_attention(total_work, max_kv_len).num_threads,
        [=](std::size_t w0, std::size_t w1, std::size_t) {
            static thread_local aligned_vector<float> q_f32;
            static thread_local aligned_vector<float> acc;
            if (q_f32.size() < head_dim) q_f32.resize(head_dim);
            if (acc.size()   < head_dim) acc.resize(head_dim);
            alignas(64) float scores[kMaxTileBc];
            alignas(64) float probs[kMaxTileBc];

            for (std::size_t wi = w0; wi < w1; ++wi) {
                const std::size_t h   = wi / num_rows;
                const std::size_t gt  = row_ptr[wi % num_rows];
                const std::size_t b   = tb_ptr[wi % num_rows];
                const std::size_t qi  = tqi_ptr[wi % num_rows];
                const std::size_t kvh = h / kv_group;
                const std::size_t max_blk_kv = max_blocks_per_seq * block_size;
                const std::size_t kv_len = std::min(pl_ptr[b] + qi + 1, max_blk_kv);
                const std::size_t t_start = (sliding_window > 0 && kv_len > sliding_window) ? (kv_len - sliding_window) : 0;
                const std::uint32_t* seq_bt = bt_ptr + b * max_blocks_per_seq;

                simd::bf16_to_f32_row(q_base + gt * (num_heads * head_dim) + h * head_dim, q_f32.data(), head_dim);
                std::fill(acc.begin(), acc.begin() + head_dim, 0.0f);
                float m_max = -std::numeric_limits<float>::max();
                float l_sum = 0.0f;

                const auto slot_ptr = [&](const bf16* pool_p, std::size_t pos) { return slot_of(seq_bt, pool_p, kvh, pos); };

                for (std::size_t t0 = t_start; t0 < kv_len; t0 += kTileBc) {
                    const std::size_t tile_len = std::min(kTileBc, kv_len - t0);
                    float m_tile = -std::numeric_limits<float>::max();
                    for (std::size_t j = 0; j < tile_len; ++j) {
                        const bf16* k_row = slot_ptr(k_pool, t0 + j);
                        float s = dot_f32_bf16(q_f32.data(), k_row, head_dim) * scale;
                        if (logit_softcap > 0.0f) s = logit_softcap * std::tanh(s / logit_softcap);
                        scores[j] = s;
                        if (s > m_tile) m_tile = s;
                    }
                    const float m_new = std::max(m_max, m_tile);
                    if (l_sum > 0.0f) {
                        const float rescale = simd::fast_exp_scalar(m_max - m_new);
                        l_sum *= rescale;
                        scale_f32(acc.data(), rescale, head_dim);
                    }
                    m_max = m_new;
                    l_sum += kv_detail::exp_tile_probs(scores, probs, tile_len, m_new);
                    for (std::size_t jj = 0; jj < tile_len; ++jj) {
                        axpy_f32_bf16(acc.data(), probs[jj], slot_ptr(v_pool, t0 + jj), head_dim);
                    }
                }
                const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
                scale_f32(acc.data(), inv_l, head_dim);
                simd::f32_to_bf16_row(acc.data(), o_base + gt * (num_heads * head_dim) + h * head_dim, head_dim);
            }
        });
}

} // namespace drex::ops
