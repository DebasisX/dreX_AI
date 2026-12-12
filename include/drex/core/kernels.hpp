#pragma once

#include "drex/core/parallel.hpp"
#include "drex/core/planner.hpp"
#include "drex/core/simd_ops.hpp"
#include "drex/core/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>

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
#endif
    for (; i < n; ++i) {
        float v = xp[i].to_float();
        sum_sq += v * v;
    }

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
#endif
    for (; i < n; ++i) {
        float s = rp[i].to_float() + dp[i].to_float();
        rp[i] = bf16::from_float(s);
        sum_sq += s * s;
    }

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
    const __m512 c_half  = _mm512_set1_ps(0.5f);
    const __m512 c_one   = _mm512_set1_ps(1.0f);
    const __m512 c_two   = _mm512_set1_ps(2.0f);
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
        (void)c_half; (void)c_two;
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
// SIMD Dot Product (FP32 x BF16) & Scaled AXPY (acc += alpha * BF16)
// Used by Online-Softmax Flash-GQA
// ============================================================================
inline float dot_f32_bf16(const float* __restrict a, const bf16* __restrict b, std::size_t n) noexcept {
    std::size_t i = 0;
    float sum = 0.0f;
#if defined(__AVX512F__)
    __m512 acc = _mm512_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), simd::widen_bf16_16(b + i), acc);
    }
    sum = simd::hsum_avx512(acc);
#elif defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), simd::widen_bf16_8(b + i), acc);
    }
    sum = simd::hsum_avx2(acc);
#endif
    for (; i < n; ++i) sum += a[i] * b[i].to_float();
    return sum;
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
#endif
    for (; i < n; ++i) acc[i] = acc[i] * rescale + weight * v[i].to_float();
}

// ============================================================================
// Online-Softmax Flash-GQA Attention (Zero SxS score matrix allocation!)
//   Q       : [seq_q, num_heads * head_dim] BF16
//   K_cache : [num_kv_heads, max_seq, head_dim] BF16 (read-only up to past_len + seq_q)
//   V_cache : [num_kv_heads, max_seq, head_dim] BF16
//   Out     : [seq_q, num_heads * head_dim] BF16
// ============================================================================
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
    ThreadPool& pool) noexcept
{
    const std::size_t seq_q = Q.extent(0);
    const std::size_t kv_group = num_heads / num_kv_heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const std::size_t total_work = num_heads * seq_q;
    const OpPlan plan = planner.plan_attention(total_work, past_len + seq_q);

    const bf16* q_base = Q.data_handle();
    const bf16* k_base = K_cache.data_handle();
    const bf16* v_base = V_cache.data_handle();
    const std::size_t max_seq = K_cache.extent(1);
    bf16* o_base = Out.data_handle();

    pool.parallel_for(total_work, 1, plan.num_threads,
        [=](std::size_t w0, std::size_t w1, std::size_t) {
            static thread_local aligned_vector<float> q_f32;
            static thread_local aligned_vector<float> acc;
            if (q_f32.size() < head_dim) q_f32.resize(head_dim);
            if (acc.size()   < head_dim) acc.resize(head_dim);

            for (std::size_t wi = w0; wi < w1; ++wi) {
                const std::size_t h   = wi / seq_q;
                const std::size_t qi  = wi % seq_q;
                const std::size_t kvh = h / kv_group;
                const std::size_t kv_len = past_len + qi + 1; // causal mask!

                const bf16* q_row = q_base + qi * (num_heads * head_dim) + h * head_dim;
                simd::bf16_to_f32_row(q_row, q_f32.data(), head_dim);

                std::fill(acc.begin(), acc.begin() + head_dim, 0.0f);
                float m_max = -std::numeric_limits<float>::max();
                float l_sum = 0.0f;

                const bf16* kh_base = k_base + kvh * max_seq * head_dim;
                const bf16* vh_base = v_base + kvh * max_seq * head_dim;

                for (std::size_t t = 0; t < kv_len; ++t) {
                    if (t + 2 < kv_len) {
                        simd::prefetch_t0(kh_base + (t + 2) * head_dim);
                        simd::prefetch_t0(vh_base + (t + 2) * head_dim);
                    }
                    float score = dot_f32_bf16(q_f32.data(), kh_base + t * head_dim, head_dim) * scale;
                    float m_new = std::max(m_max, score);
                    float rescale = (l_sum > 0.0f) ? simd::fast_exp_scalar(m_max - m_new) : 0.0f;
                    float p = simd::fast_exp_scalar(score - m_new);
                    l_sum = l_sum * rescale + p;
                    axpy_rescale_f32_bf16(acc.data(), rescale, p, vh_base + t * head_dim, head_dim);
                    m_max = m_new;
                }

                const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
                for (std::size_t d = 0; d < head_dim; ++d) acc[d] *= inv_l;

                bf16* o_row = o_base + qi * (num_heads * head_dim) + h * head_dim;
                simd::f32_to_bf16_row(acc.data(), o_row, head_dim);
            }
        });
}

} // namespace drex::ops
