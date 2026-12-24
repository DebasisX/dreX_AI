#pragma once

#include "drex/kernels/cpu/microkernels.hpp"
#include "drex/common/parallel.hpp"
#include "drex/planner/planner.hpp"
#include "drex/kernels/cpu/simd_ops.hpp"
#include "drex/common/types.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <limits>
#include <span>

// DREX_NOINLINE: one compiled body shared by every caller. GCC's `noipa` also forbids per-call-site clones
// (constant-propagated / specialised copies), which -ffast-math could otherwise round differently.
#ifndef DREX_NOINLINE
#  if defined(_MSC_VER) && !defined(__clang__)
#    define DREX_NOINLINE __declspec(noinline)
#  elif defined(__clang__)
#    define DREX_NOINLINE __attribute__((noinline))
#  else
#    define DREX_NOINLINE __attribute__((noinline, noipa))
#  endif
#endif

namespace drex::ops {

namespace detail {
// Tiny reusable thread-local FP32 scratch for widened A micro-panels (stays in L1/L2)
inline aligned_vector<float>& tls_a_scratch(std::size_t min_size) {
    static thread_local aligned_vector<float> buf;
    if (buf.size() < min_size) buf.resize(min_size);
    return buf;
}
inline aligned_vector<float>& tls_c_scratch(std::size_t min_size) {
    static thread_local aligned_vector<float> buf;
    if (buf.size() < min_size) buf.resize(min_size);
    return buf;
}
// BF16 GEMMs never split K (see "Batch-invariant BF16 dot products" in microkernels.hpp): each output is reduced
// over the whole K exactly like the GEMV does. Rows per widened A panel are capped so the panel stays ~1 MiB.
inline std::size_t bf16_gemm_mc(std::size_t plan_mc, std::size_t K) noexcept {
    const std::size_t cap = std::max<std::size_t>(6, (std::size_t{1} << 18) / std::max<std::size_t>(K, 1));
    return std::max<std::size_t>(1, std::min(plan_mc, cap));
}
} // namespace detail

// ============================================================================
// Cache-Blocked, P/E-Dynamic Parallel Linear: C[M, N] = A[M, K] * W[N, K]^T + bias[N]
//   - Zero copies of W (reads BF16 directly from mmap'd safetensors!)
//   - Works for both Prefill (M > 1) and Decode (M = 1)
//   - Optional FP32 output OR direct BF16 output
// ============================================================================
inline void linear_f32_out(
    mdspan2d<float> C,
    mdspan2d<const bf16> A,
    mdspan2d<const bf16> W,
    const float* bias, // nullptr if no bias
    const RuntimePlanner& planner,
    ThreadPool& pool)
{
    const std::size_t M = A.extent(0);
    const std::size_t K = A.extent(1);
    const std::size_t N = W.extent(0);
    if (M == 0 || N == 0) return;
    if (K == 0) {
        for (std::size_t m = 0; m < M; ++m) {
            float* crow = C.data_handle() + m * N;
            for (std::size_t n = 0; n < N; ++n) crow[n] = bias ? bias[n] : 0.0f;
        }
        return;
    }
    // Per-dtype BF16 policy (profiled NR / prefetch / threads, alias-aware) for decode; GEMM blocking otherwise
    const OpPlan plan = (M == 1)
        ? planner.plan_linear_for_format(1, N, K, WeightFormat::BF16, K * sizeof(bf16))
        : planner.plan_gemm(M, N, K);
    const std::size_t prefetch_elems = plan.prefetch_bytes / sizeof(bf16);

    if (M == 1) {
        // Widen single activation vector ONCE (shared read-only in L1/L2 across all workers)
        auto& a_f32 = detail::tls_a_scratch(K);
        simd::bf16_to_f32_row(A.data_handle(), a_f32.data(), K);
        const float* a_ptr = a_f32.data();
        const bf16*  w_base = W.data_handle();
        float*       c_base = C.data_handle();

        pool.parallel_for_static(N, plan.nr, plan.num_threads,
            [=](std::size_t n0, std::size_t n1, std::size_t) {
                std::size_t n = n0;
                if (plan.nr >= 8) {
                    for (; n + 8 <= n1; n += 8) {
                        micro::gemv_nt_micro_f32_bf16<8>(
                            c_base + n, a_ptr, w_base + n * K, K, K,
                            bias ? bias + n : nullptr, false, prefetch_elems);
                    }
                }
                for (; n + 4 <= n1; n += 4) {
                    micro::gemv_nt_micro_f32_bf16<4>(
                        c_base + n, a_ptr, w_base + n * K, K, K,
                        bias ? bias + n : nullptr, false, prefetch_elems);
                }
                for (; n < n1; ++n) {
                    micro::gemv_nt_micro_f32_bf16<1>(
                        c_base + n, a_ptr, w_base + n * K, K, K,
                        bias ? bias + n : nullptr, false, prefetch_elems);
                }
            });
        return;
    }

    // Prefill GEMM: parallelize dynamically across N-blocks (P/E weighted!)
    const bf16* a_base = A.data_handle();
    const bf16* w_base = W.data_handle();
    float*      c_base = C.data_handle();

    pool.parallel_for(N, plan.min_grain, plan.num_threads,
        [=](std::size_t n0, std::size_t n1, std::size_t) {
            const std::size_t MC = detail::bf16_gemm_mc(plan.mc, K);
            const std::size_t KC = K;  // never split K: batch-invariant reduction order
            auto& a_panel = detail::tls_a_scratch(MC * KC);

            for (std::size_t m0 = 0; m0 < M; m0 += MC) {
                const std::size_t mb = std::min(MC, M - m0);
                for (std::size_t k0 = 0; k0 < K; k0 += KC) {
                    const std::size_t kb = std::min(KC, K - k0);
                    // Widen A[m0..m0+mb, k0..k0+kb] once into L1/L2 panel
                    for (std::size_t i = 0; i < mb; ++i) {
                        simd::bf16_to_f32_row(a_base + (m0 + i) * K + k0, a_panel.data() + i * kb, kb);
                    }
                    micro::dispatch_gemm_nt_tile(
                        c_base + m0 * N + n0, N,
                        a_panel.data(), kb,
                        w_base + n0 * K + k0, K,
                        mb, n1 - n0, kb,
                        plan.mr, plan.nr,
                        (k0 > 0), prefetch_elems);
                }
                if (bias) {
                    for (std::size_t i = 0; i < mb; ++i) {
                        float* crow = c_base + (m0 + i) * N;
                        for (std::size_t n = n0; n < n1; ++n) crow[n] += bias[n];
                    }
                }
            }
        });
}

// ============================================================================
// Direct BF16-output Linear (avoids full FP32 intermediate matrix allocation!)
// Computes FP32 tiles in L1/L2 scratch and converts to BF16 in-register/cache.
// ============================================================================
inline void linear_bf16_out(
    mdspan2d<bf16> C,
    mdspan2d<const bf16> A,
    mdspan2d<const bf16> W,
    const float* bias,
    const RuntimePlanner& planner,
    ThreadPool& pool)
{
    const std::size_t M = A.extent(0);
    const std::size_t K = A.extent(1);
    const std::size_t N = W.extent(0);
    if (M == 0 || N == 0) return;
    if (K == 0) {
        for (std::size_t m = 0; m < M; ++m) {
            bf16* crow = C.data_handle() + m * N;
            for (std::size_t n = 0; n < N; ++n) crow[n] = bias ? bf16::from_float(bias[n]) : bf16{0};
        }
        return;
    }
    // Per-dtype BF16 policy (profiled NR / prefetch / threads, alias-aware) for decode; GEMM blocking otherwise
    const OpPlan plan = (M == 1)
        ? planner.plan_linear_for_format(1, N, K, WeightFormat::BF16, K * sizeof(bf16))
        : planner.plan_gemm(M, N, K);
    const std::size_t prefetch_elems = plan.prefetch_bytes / sizeof(bf16);

    if (M == 1) {
        auto& a_f32 = detail::tls_a_scratch(K);
        simd::bf16_to_f32_row(A.data_handle(), a_f32.data(), K);
        const float* a_ptr = a_f32.data();
        const bf16*  w_base = W.data_handle();
        bf16*        c_base = C.data_handle();

        pool.parallel_for_static(N, plan.nr, plan.num_threads,
            [=](std::size_t n0, std::size_t n1, std::size_t) {
                alignas(64) float tmp[8];
                std::size_t n = n0;
                if (plan.nr >= 8) {
                    for (; n + 8 <= n1; n += 8) {
                        micro::gemv_nt_micro_f32_bf16<8>(
                            tmp, a_ptr, w_base + n * K, K, K,
                            bias ? bias + n : nullptr, false, prefetch_elems);
                        simd::f32_to_bf16_row(tmp, c_base + n, 8);
                    }
                }
                for (; n + 4 <= n1; n += 4) {
                    micro::gemv_nt_micro_f32_bf16<4>(
                        tmp, a_ptr, w_base + n * K, K, K,
                        bias ? bias + n : nullptr, false, prefetch_elems);
                    for (std::size_t j = 0; j < 4; ++j) c_base[n + j] = bf16::from_float(tmp[j]);
                }
                for (; n < n1; ++n) {
                    micro::gemv_nt_micro_f32_bf16<1>(
                        tmp, a_ptr, w_base + n * K, K, K,
                        bias ? bias + n : nullptr, false, prefetch_elems);
                    c_base[n] = bf16::from_float(tmp[0]);
                }
            });
        return;
    }

    const bf16* a_base = A.data_handle();
    const bf16* w_base = W.data_handle();
    bf16*       c_base = C.data_handle();

    pool.parallel_for(N, plan.min_grain, plan.num_threads,
        [=](std::size_t n0, std::size_t n1, std::size_t) {
            const std::size_t nb = n1 - n0;
            const std::size_t MC = detail::bf16_gemm_mc(plan.mc, K);
            const std::size_t KC = K;  // never split K: batch-invariant reduction order
            auto& a_panel = detail::tls_a_scratch(MC * KC);
            auto& c_tile  = detail::tls_c_scratch(MC * nb);

            for (std::size_t m0 = 0; m0 < M; m0 += MC) {
                const std::size_t mb = std::min(MC, M - m0);
                for (std::size_t k0 = 0; k0 < K; k0 += KC) {
                    const std::size_t kb = std::min(KC, K - k0);
                    for (std::size_t i = 0; i < mb; ++i) {
                        simd::bf16_to_f32_row(a_base + (m0 + i) * K + k0, a_panel.data() + i * kb, kb);
                    }
                    micro::dispatch_gemm_nt_tile(
                        c_tile.data(), nb,
                        a_panel.data(), kb,
                        w_base + n0 * K + k0, K,
                        mb, nb, kb,
                        plan.mr, plan.nr,
                        (k0 > 0), prefetch_elems);
                }
                for (std::size_t i = 0; i < mb; ++i) {
                    float* crow = c_tile.data() + i * nb;
                    if (bias) {
                        for (std::size_t j = 0; j < nb; ++j) crow[j] += bias[n0 + j];
                    }
                    simd::f32_to_bf16_row(crow, c_base + (m0 + i) * N + n0, nb);
                }
            }
        });
}

// Kept out of line on purpose, and every element (including a ragged tail) goes through the same vector code: the
// library is built with -ffast-math, and callers pass different lengths (8 / 4 / 1 per GEMV micro-tile at batch size
// 1, whole rows at batch size > 1). A scalar tail or call-site-specific inlining would round the same element
// differently, so greedy decode would depend on batch composition.
DREX_NOINLINE inline void apply_swiglu_f32_to_bf16(
    const float* __restrict g, const float* __restrict u,
    bf16* __restrict dst, std::size_t len) noexcept
{
    std::size_t i = 0;
#if defined(__AVX512F__)
    const __m512 one  = _mm512_set1_ps(1.0f);
    const __m512 zero = _mm512_setzero_ps();
    auto step = [&](__m512 gx, __m512 ux) {
        __m512 num = _mm512_mul_ps(gx, ux);
        __m512 den = _mm512_add_ps(one, simd::fast_exp_avx512(_mm512_sub_ps(zero, gx)));
        return simd::f32_to_bf16_16(_mm512_div_ps(num, den));
    };
    for (; i + 16 <= len; i += 16) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), step(_mm512_loadu_ps(g + i), _mm512_loadu_ps(u + i)));
    }
    if (i < len) {
        const __mmask16 mk = static_cast<__mmask16>((1u << (len - i)) - 1u);
        alignas(32) bf16 ot[16];
        _mm256_store_si256(reinterpret_cast<__m256i*>(ot), step(_mm512_maskz_loadu_ps(mk, g + i), _mm512_maskz_loadu_ps(mk, u + i)));
        for (std::size_t j = 0; j < len - i; ++j) dst[i + j] = ot[j];
    }
#elif defined(__AVX2__)
    const __m256 one  = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    auto step = [&](__m256 gx, __m256 ux) {
        __m256 num = _mm256_mul_ps(gx, ux);
        __m256 den = _mm256_add_ps(one, simd::fast_exp_avx2(_mm256_sub_ps(zero, gx)));
        return simd::f32_to_bf16_8(_mm256_div_ps(num, den));
    };
    for (; i + 8 <= len; i += 8) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), step(_mm256_loadu_ps(g + i), _mm256_loadu_ps(u + i)));
    }
    if (i < len) {
        alignas(32) float gt[8] = {}, ut[8] = {};
        alignas(16) bf16 ot[8];
        for (std::size_t j = 0; j < len - i; ++j) { gt[j] = g[i + j]; ut[j] = u[i + j]; }
        _mm_store_si128(reinterpret_cast<__m128i*>(ot), step(_mm256_load_ps(gt), _mm256_load_ps(ut)));
        for (std::size_t j = 0; j < len - i; ++j) dst[i + j] = ot[j];
    }
#elif defined(__ARM_NEON) || defined(__aarch64__)
    const float32x4_t one  = vdupq_n_f32(1.0f);
    const float32x4_t zero = vdupq_n_f32(0.0f);
    auto step = [&](float32x4_t gx, float32x4_t ux) {
        float32x4_t num = vmulq_f32(gx, ux);
        float32x4_t den = vaddq_f32(one, simd::fast_exp_neon(vsubq_f32(zero, gx)));
        return simd::f32_to_bf16_4(vdivq_f32(num, den));
    };
    for (; i + 4 <= len; i += 4) {
        vst1_u16(reinterpret_cast<std::uint16_t*>(dst + i), step(vld1q_f32(g + i), vld1q_f32(u + i)));
    }
    if (i < len) {
        float gt[4] = {}, ut[4] = {};
        std::uint16_t ot[4];
        for (std::size_t j = 0; j < len - i; ++j) { gt[j] = g[i + j]; ut[j] = u[i + j]; }
        vst1_u16(ot, step(vld1q_f32(gt), vld1q_f32(ut)));
        for (std::size_t j = 0; j < len - i; ++j) std::memcpy(&dst[i + j], &ot[j], sizeof(std::uint16_t));
    }
#else
    for (; i < len; ++i) {
        float x = g[i];
        float y = u[i];
        float val = (x * y) / (1.0f + simd::fast_exp_scalar(-x));
        dst[i] = bf16::from_float(val);
    }
#endif
}

DREX_NOINLINE inline void apply_geglu_f32_to_bf16(
    const float* __restrict g, const float* __restrict u,
    bf16* __restrict dst, std::size_t len) noexcept
{
    constexpr float kSqrt2OverPi = 0.7978845608f;
    constexpr float kCoeff       = 0.044715f;
    std::size_t i = 0;
#if defined(__AVX512F__)
    const __m512 one   = _mm512_set1_ps(1.0f);
    const __m512 c0    = _mm512_set1_ps(-2.0f * kSqrt2OverPi);
    const __m512 c1    = _mm512_set1_ps(kCoeff);
    const __m512 c_min = _mm512_set1_ps(-40.0f);
    const __m512 c_max = _mm512_set1_ps(40.0f);
    auto step = [&](__m512 gx, __m512 ux) {
        __m512 x2  = _mm512_mul_ps(gx, gx);
        __m512 m2z = _mm512_mul_ps(c0, _mm512_mul_ps(gx, _mm512_fmadd_ps(c1, x2, one)));
        m2z        = _mm512_min_ps(c_max, _mm512_max_ps(c_min, m2z));
        __m512 num = _mm512_mul_ps(gx, ux);
        __m512 den = _mm512_add_ps(one, simd::fast_exp_avx512(m2z));
        return simd::f32_to_bf16_16(_mm512_div_ps(num, den));
    };
    for (; i + 16 <= len; i += 16) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), step(_mm512_loadu_ps(g + i), _mm512_loadu_ps(u + i)));
    }
    if (i < len) {
        const __mmask16 mk = static_cast<__mmask16>((1u << (len - i)) - 1u);
        alignas(32) bf16 ot[16];
        _mm256_store_si256(reinterpret_cast<__m256i*>(ot), step(_mm512_maskz_loadu_ps(mk, g + i), _mm512_maskz_loadu_ps(mk, u + i)));
        for (std::size_t j = 0; j < len - i; ++j) dst[i + j] = ot[j];
    }
#elif defined(__AVX2__)
    const __m256 one   = _mm256_set1_ps(1.0f);
    const __m256 c0    = _mm256_set1_ps(-2.0f * kSqrt2OverPi);
    const __m256 c1    = _mm256_set1_ps(kCoeff);
    const __m256 c_min = _mm256_set1_ps(-40.0f);
    const __m256 c_max = _mm256_set1_ps(40.0f);
    auto step = [&](__m256 gx, __m256 ux) {
        __m256 x2  = _mm256_mul_ps(gx, gx);
        __m256 m2z = _mm256_mul_ps(c0, _mm256_mul_ps(gx, _mm256_add_ps(one, _mm256_mul_ps(c1, x2))));
        m2z        = _mm256_min_ps(c_max, _mm256_max_ps(c_min, m2z));
        __m256 num = _mm256_mul_ps(gx, ux);
        __m256 den = _mm256_add_ps(one, simd::fast_exp_avx2(m2z));
        return simd::f32_to_bf16_8(_mm256_div_ps(num, den));
    };
    for (; i + 8 <= len; i += 8) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), step(_mm256_loadu_ps(g + i), _mm256_loadu_ps(u + i)));
    }
    if (i < len) {
        alignas(32) float gt[8] = {}, ut[8] = {};
        alignas(16) bf16 ot[8];
        for (std::size_t j = 0; j < len - i; ++j) { gt[j] = g[i + j]; ut[j] = u[i + j]; }
        _mm_store_si128(reinterpret_cast<__m128i*>(ot), step(_mm256_load_ps(gt), _mm256_load_ps(ut)));
        for (std::size_t j = 0; j < len - i; ++j) dst[i + j] = ot[j];
    }
#elif defined(__ARM_NEON) || defined(__aarch64__)
    const float32x4_t one   = vdupq_n_f32(1.0f);
    const float32x4_t c0    = vdupq_n_f32(-2.0f * kSqrt2OverPi);
    const float32x4_t c1    = vdupq_n_f32(kCoeff);
    const float32x4_t c_min = vdupq_n_f32(-40.0f);
    const float32x4_t c_max = vdupq_n_f32(40.0f);
    auto step = [&](float32x4_t gx, float32x4_t ux) {
        float32x4_t x2  = vmulq_f32(gx, gx);
        float32x4_t m2z = vmulq_f32(c0, vmulq_f32(gx, vfmaq_f32(one, c1, x2)));
        m2z             = vminq_f32(c_max, vmaxq_f32(c_min, m2z));
        float32x4_t num = vmulq_f32(gx, ux);
        float32x4_t den = vaddq_f32(one, simd::fast_exp_neon(m2z));
        return simd::f32_to_bf16_4(vdivq_f32(num, den));
    };
    for (; i + 4 <= len; i += 4) {
        vst1_u16(reinterpret_cast<std::uint16_t*>(dst + i), step(vld1q_f32(g + i), vld1q_f32(u + i)));
    }
    if (i < len) {
        float gt[4] = {}, ut[4] = {};
        std::uint16_t ot[4];
        for (std::size_t j = 0; j < len - i; ++j) { gt[j] = g[i + j]; ut[j] = u[i + j]; }
        vst1_u16(ot, step(vld1q_f32(gt), vld1q_f32(ut)));
        for (std::size_t j = 0; j < len - i; ++j) std::memcpy(&dst[i + j], &ot[j], sizeof(std::uint16_t));
    }
#else
    for (; i < len; ++i) {
        float x   = g[i];
        float m2z = std::min(40.0f, std::max(-40.0f, -2.0f * kSqrt2OverPi * x * (1.0f + kCoeff * x * x)));
        dst[i]    = bf16::from_float((x * u[i]) / (1.0f + simd::fast_exp_scalar(m2z)));
    }
#endif
}

// ============================================================================
// Fused Gate + Up + SwiGLU: out[M, N] = silu(A * W_gate^T) * (A * W_up^T)
// Computes both projections in-tile and immediately fuses SwiGLU while hot in L1!
// Zero full [M, intermediate] FP32 buffers allocated!
// ============================================================================
inline void fused_gate_up_swiglu_bf16(
    mdspan2d<bf16> out,
    mdspan2d<const bf16> A,
    mdspan2d<const bf16> W_gate,
    mdspan2d<const bf16> W_up,
    const RuntimePlanner& planner,
    ThreadPool& pool,
    bool use_geglu = false)
{
    const std::size_t M = A.extent(0);
    const std::size_t K = A.extent(1);
    const std::size_t N = W_gate.extent(0);
    if (M == 0 || N == 0) return;
    if (K == 0) {
        std::fill_n(out.data_handle(), M * N, bf16{0});
        return;
    }
    const OpPlan plan = (M == 1)
        ? planner.plan_linear_for_format(1, N, K, WeightFormat::BF16, K * sizeof(bf16), 2 * K * sizeof(bf16))
        : planner.plan_gemm(M, N, K);
    const std::size_t prefetch_elems = plan.prefetch_bytes / sizeof(bf16);

    auto apply_swiglu_row = use_geglu ? apply_geglu_f32_to_bf16 : apply_swiglu_f32_to_bf16;

    if (M == 1) {
        auto& a_f32 = detail::tls_a_scratch(K);
        simd::bf16_to_f32_row(A.data_handle(), a_f32.data(), K);
        const float* a_ptr = a_f32.data();
        const bf16* wg = W_gate.data_handle();
        const bf16* wu = W_up.data_handle();
        bf16* o_base   = out.data_handle();

        pool.parallel_for_static(N, plan.nr, plan.num_threads,
            [=](std::size_t n0, std::size_t n1, std::size_t) {
                alignas(64) float g_tmp[8], u_tmp[8];
                std::size_t n = n0;
                if (plan.nr >= 8) {
                    for (; n + 8 <= n1; n += 8) {
                        micro::gemv_nt_micro_f32_bf16<8>(g_tmp, a_ptr, wg + n * K, K, K, nullptr, false, prefetch_elems);
                        micro::gemv_nt_micro_f32_bf16<8>(u_tmp, a_ptr, wu + n * K, K, K, nullptr, false, prefetch_elems);
                        apply_swiglu_row(g_tmp, u_tmp, o_base + n, 8);
                    }
                }
                for (; n + 4 <= n1; n += 4) {
                    micro::gemv_nt_micro_f32_bf16<4>(g_tmp, a_ptr, wg + n * K, K, K, nullptr, false, prefetch_elems);
                    micro::gemv_nt_micro_f32_bf16<4>(u_tmp, a_ptr, wu + n * K, K, K, nullptr, false, prefetch_elems);
                    apply_swiglu_row(g_tmp, u_tmp, o_base + n, 4);
                }
                for (; n < n1; ++n) {
                    micro::gemv_nt_micro_f32_bf16<1>(g_tmp, a_ptr, wg + n * K, K, K, nullptr, false, prefetch_elems);
                    micro::gemv_nt_micro_f32_bf16<1>(u_tmp, a_ptr, wu + n * K, K, K, nullptr, false, prefetch_elems);
                    apply_swiglu_row(g_tmp, u_tmp, o_base + n, 1);
                }
            });
        return;
    }

    const bf16* a_base = A.data_handle();
    const bf16* wg = W_gate.data_handle();
    const bf16* wu = W_up.data_handle();
    bf16* o_base   = out.data_handle();

    pool.parallel_for(N, plan.min_grain, plan.num_threads,
        [=](std::size_t n0, std::size_t n1, std::size_t) {
            const std::size_t nb = n1 - n0;
            const std::size_t MC = detail::bf16_gemm_mc(plan.mc, K);
            const std::size_t KC = K;  // never split K: batch-invariant reduction order
            auto& a_panel = detail::tls_a_scratch(MC * KC);
            auto& c_both  = detail::tls_c_scratch(2 * MC * nb);
            float* g_tile = c_both.data();
            float* u_tile = c_both.data() + MC * nb;

            for (std::size_t m0 = 0; m0 < M; m0 += MC) {
                const std::size_t mb = std::min(MC, M - m0);
                for (std::size_t k0 = 0; k0 < K; k0 += KC) {
                    const std::size_t kb = std::min(KC, K - k0);
                    for (std::size_t i = 0; i < mb; ++i) {
                        simd::bf16_to_f32_row(a_base + (m0 + i) * K + k0, a_panel.data() + i * kb, kb);
                    }
                    micro::dispatch_gemm_nt_tile(g_tile, nb, a_panel.data(), kb, wg + n0 * K + k0, K,
                                                 mb, nb, kb, plan.mr, plan.nr, (k0 > 0), prefetch_elems);
                    micro::dispatch_gemm_nt_tile(u_tile, nb, a_panel.data(), kb, wu + n0 * K + k0, K,
                                                 mb, nb, kb, plan.mr, plan.nr, (k0 > 0), prefetch_elems);
                }
                for (std::size_t i = 0; i < mb; ++i) {
                    apply_swiglu_row(g_tile + i * nb, u_tile + i * nb, o_base + (m0 + i) * N + n0, nb);
                }
            }
        });
}

// Largest value of a range and its index. A worker can take over a lower range after a higher one, so results are merged
// with the tie rule instead of in the order of the work: the lowest index wins, whatever the threads did.
struct alignas(64) ArgmaxBest {
    float val = -std::numeric_limits<float>::max();
    std::size_t idx = 0;
    void merge(float v, std::size_t i) noexcept { if (v > val || (v == val && i < idx)) { val = v; idx = i; } }
};
struct ArgmaxRange : ArgmaxBest { // the best of one range, merged into the worker's when the range ends
    explicit ArgmaxRange(ArgmaxBest& worker) noexcept : into(worker) {}
    ~ArgmaxRange() { into.merge(val, idx); }
    ArgmaxRange(const ArgmaxRange&) = delete;
    ArgmaxRange& operator=(const ArgmaxRange&) = delete;
    ArgmaxBest& into;
};

// ============================================================================
// Fused LM-Head Argmax (decode M=1): zero logits buffer write, zero copies!
// Directly streams W_lm_head[vocab, hidden] from mmap and reduces max in parallel.
// ============================================================================
inline std::size_t linear_argmax_bf16(
    std::span<const bf16> hidden_row,
    mdspan2d<const bf16> W_vocab,
    const RuntimePlanner& planner,
    ThreadPool& pool)
{
    const std::size_t V = W_vocab.extent(0);
    const std::size_t K = W_vocab.extent(1);
    if (V == 0) return 0;
    const OpPlan plan = planner.plan_linear_for_format(1, V, K, WeightFormat::BF16, K * sizeof(bf16));
    const std::size_t prefetch_elems = plan.prefetch_bytes / sizeof(bf16);

    auto& a_f32 = detail::tls_a_scratch(K);
    simd::bf16_to_f32_row(hidden_row.data(), a_f32.data(), K);
    const float* a_ptr  = a_f32.data();
    const bf16*  w_base = W_vocab.data_handle();

    const std::size_t nw = std::max<std::size_t>(1, pool.num_workers());
    ArgmaxBest stack_bests[64];
    static thread_local std::vector<ArgmaxBest> heap_bests;
    ArgmaxBest* bests = stack_bests;
    if (nw > 64) {
        heap_bests.assign(nw, ArgmaxBest{});
        bests = heap_bests.data();
    }

    pool.parallel_for_static(V, plan.nr, plan.num_threads,
        [&](std::size_t n0, std::size_t n1, std::size_t wid) {
            ArgmaxRange lb(bests[wid]);
            alignas(64) float tmp[8];
            std::size_t n = n0;
            if (plan.nr >= 8) {
                for (; n + 8 <= n1; n += 8) {
                    micro::gemv_nt_micro_f32_bf16<8>(tmp, a_ptr, w_base + n * K, K, K, nullptr, false, prefetch_elems);
                    for (std::size_t j = 0; j < 8; ++j) {
                        if (tmp[j] > lb.val) { lb.val = tmp[j]; lb.idx = n + j; }
                    }
                }
            }
            for (; n + 4 <= n1; n += 4) {
                micro::gemv_nt_micro_f32_bf16<4>(tmp, a_ptr, w_base + n * K, K, K, nullptr, false, prefetch_elems);
                for (std::size_t j = 0; j < 4; ++j) {
                    if (tmp[j] > lb.val) { lb.val = tmp[j]; lb.idx = n + j; }
                }
            }
            for (; n < n1; ++n) {
                micro::gemv_nt_micro_f32_bf16<1>(tmp, a_ptr, w_base + n * K, K, K, nullptr, false, prefetch_elems);
                if (tmp[0] > lb.val) { lb.val = tmp[0]; lb.idx = n; }
            }
        });

    ArgmaxBest global_best;
    for (std::size_t w = 0; w < nw; ++w) global_best.merge(bests[w].val, bests[w].idx);
    return global_best.idx;
}

} // namespace drex::ops
