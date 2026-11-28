#pragma once

#include "kai/core/simd_ops.hpp"
#include "kai/core/types.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace kai::micro {

// ============================================================================
// ZERO-COPY A * W^T Microkernels
//
// A_panel : [MR, K] FP32 (widened once into tiny L1 thread-local scratch)
// W       : [NR, K] BF16 (read DIRECTLY from mmap'd safetensors! ZERO copy!)
// C       : [MR, NR] FP32 (row stride ldc)
//
// Because HuggingFace safetensors store linear weights as [out_features, in_features],
// computing dot products along K streams W 100% sequentially in memory with:
//   - Zero load-time transpose
//   - Zero load-time packing copy
//   - Optimal hardware prefetcher friendliness + explicit software prefetch
//   - Register-blocked MR x NR accumulators (12 YMM on AVX2, 24 ZMM on AVX-512)
// ============================================================================

template <std::size_t MR, std::size_t NR>
inline void gemm_nt_micro_f32_bf16(
    float* __restrict c_ptr, std::size_t ldc,
    const float* __restrict a_panel, std::size_t lda,
    const bf16* __restrict w_ptr, std::size_t ldw,
    std::size_t K, bool accumulate, std::size_t prefetch_elems = 128) noexcept
{
#if defined(__AVX512F__)
    __m512 acc[MR][NR];
    for (std::size_t m = 0; m < MR; ++m)
        for (std::size_t n = 0; n < NR; ++n)
            acc[m][n] = _mm512_setzero_ps();

    std::size_t k = 0;
    for (; k + 16 <= K; k += 16) {
        if (prefetch_elems > 0 && k + prefetch_elems < K) {
            for (std::size_t n = 0; n < NR; ++n)
                simd::prefetch_t0(w_ptr + n * ldw + k + prefetch_elems);
        }
        __m512 wv[NR];
        for (std::size_t n = 0; n < NR; ++n) {
            wv[n] = simd::widen_bf16_16(w_ptr + n * ldw + k);
        }
        for (std::size_t m = 0; m < MR; ++m) {
            __m512 av = _mm512_loadu_ps(a_panel + m * lda + k);
            for (std::size_t n = 0; n < NR; ++n) {
                acc[m][n] = _mm512_fmadd_ps(av, wv[n], acc[m][n]);
            }
        }
    }

    for (std::size_t m = 0; m < MR; ++m) {
        for (std::size_t n = 0; n < NR; ++n) {
            float sum = simd::hsum_avx512(acc[m][n]);
            for (std::size_t kt = k; kt < K; ++kt) {
                sum += a_panel[m * lda + kt] * w_ptr[n * ldw + kt].to_float();
            }
            if (accumulate) c_ptr[m * ldc + n] += sum;
            else            c_ptr[m * ldc + n]  = sum;
        }
    }

#elif defined(__AVX2__)
    __m256 acc[MR][NR];
    for (std::size_t m = 0; m < MR; ++m)
        for (std::size_t n = 0; n < NR; ++n)
            acc[m][n] = _mm256_setzero_ps();

    std::size_t k = 0;
    for (; k + 8 <= K; k += 8) {
        if (prefetch_elems > 0 && k + prefetch_elems < K) {
            for (std::size_t n = 0; n < NR; ++n)
                simd::prefetch_t0(w_ptr + n * ldw + k + prefetch_elems);
        }
        __m256 wv[NR];
        for (std::size_t n = 0; n < NR; ++n) {
            wv[n] = simd::widen_bf16_8(w_ptr + n * ldw + k);
        }
        for (std::size_t m = 0; m < MR; ++m) {
            __m256 av = _mm256_loadu_ps(a_panel + m * lda + k);
            for (std::size_t n = 0; n < NR; ++n) {
                acc[m][n] = _mm256_fmadd_ps(av, wv[n], acc[m][n]);
            }
        }
    }

    for (std::size_t m = 0; m < MR; ++m) {
        for (std::size_t n = 0; n < NR; ++n) {
            float sum = simd::hsum_avx2(acc[m][n]);
            for (std::size_t kt = k; kt < K; ++kt) {
                sum += a_panel[m * lda + kt] * w_ptr[n * ldw + kt].to_float();
            }
            if (accumulate) c_ptr[m * ldc + n] += sum;
            else            c_ptr[m * ldc + n]  = sum;
        }
    }

#else
    for (std::size_t m = 0; m < MR; ++m) {
        for (std::size_t n = 0; n < NR; ++n) {
            float sum = 0.0f;
            const float* ar = a_panel + m * lda;
            const bf16*  wr = w_ptr + n * ldw;
            for (std::size_t k = 0; k < K; ++k) {
                sum += ar[k] * wr[k].to_float();
            }
            if (accumulate) c_ptr[m * ldc + n] += sum;
            else            c_ptr[m * ldc + n]  = sum;
        }
    }
#endif
}

// ============================================================================
// High-bandwidth GEMV (M = 1) Microkernel: out[0..NR-1] = dot(a[K], W[0..NR-1, K])
// Unrolls K by 2x to saturate dual FMA ports and hide L2/DRAM latency.
// ============================================================================
template <std::size_t NR>
inline void gemv_nt_micro_f32_bf16(
    float* __restrict out,
    const float* __restrict a_vec,
    const bf16* __restrict w_ptr, std::size_t ldw,
    std::size_t K, const float* __restrict bias, bool accumulate,
    std::size_t prefetch_elems = 128) noexcept
{
#if defined(__AVX512F__)
    __m512 acc0[NR];
    __m512 acc1[NR];
    for (std::size_t n = 0; n < NR; ++n) {
        acc0[n] = _mm512_setzero_ps();
        acc1[n] = _mm512_setzero_ps();
    }

    std::size_t k = 0;
    for (; k + 32 <= K; k += 32) {
        if (prefetch_elems > 0 && k + prefetch_elems < K) {
            for (std::size_t n = 0; n < NR; ++n)
                simd::prefetch_t0(w_ptr + n * ldw + k + prefetch_elems);
        }
        __m512 a0 = _mm512_loadu_ps(a_vec + k);
        __m512 a1 = _mm512_loadu_ps(a_vec + k + 16);
        for (std::size_t n = 0; n < NR; ++n) {
            const bf16* wr = w_ptr + n * ldw + k;
            acc0[n] = _mm512_fmadd_ps(a0, simd::widen_bf16_16(wr),      acc0[n]);
            acc1[n] = _mm512_fmadd_ps(a1, simd::widen_bf16_16(wr + 16), acc1[n]);
        }
    }
    for (; k + 16 <= K; k += 16) {
        __m512 a0 = _mm512_loadu_ps(a_vec + k);
        for (std::size_t n = 0; n < NR; ++n) {
            acc0[n] = _mm512_fmadd_ps(a0, simd::widen_bf16_16(w_ptr + n * ldw + k), acc0[n]);
        }
    }
    for (std::size_t n = 0; n < NR; ++n) {
        float sum = simd::hsum_avx512(_mm512_add_ps(acc0[n], acc1[n]));
        for (std::size_t kt = k; kt < K; ++kt) {
            sum += a_vec[kt] * w_ptr[n * ldw + kt].to_float();
        }
        if (accumulate) out[n] += sum;
        else            out[n]  = bias ? (sum + bias[n]) : sum;
    }

#elif defined(__AVX2__)
    __m256 acc0[NR];
    __m256 acc1[NR];
    for (std::size_t n = 0; n < NR; ++n) {
        acc0[n] = _mm256_setzero_ps();
        acc1[n] = _mm256_setzero_ps();
    }

    std::size_t k = 0;
    for (; k + 16 <= K; k += 16) {
        if (prefetch_elems > 0 && k + prefetch_elems < K) {
            for (std::size_t n = 0; n < NR; ++n)
                simd::prefetch_t0(w_ptr + n * ldw + k + prefetch_elems);
        }
        __m256 a0 = _mm256_loadu_ps(a_vec + k);
        __m256 a1 = _mm256_loadu_ps(a_vec + k + 8);
        for (std::size_t n = 0; n < NR; ++n) {
            const bf16* wr = w_ptr + n * ldw + k;
            acc0[n] = _mm256_fmadd_ps(a0, simd::widen_bf16_8(wr),     acc0[n]);
            acc1[n] = _mm256_fmadd_ps(a1, simd::widen_bf16_8(wr + 8), acc1[n]);
        }
    }
    for (; k + 8 <= K; k += 8) {
        __m256 a0 = _mm256_loadu_ps(a_vec + k);
        for (std::size_t n = 0; n < NR; ++n) {
            acc0[n] = _mm256_fmadd_ps(a0, simd::widen_bf16_8(w_ptr + n * ldw + k), acc0[n]);
        }
    }
    for (std::size_t n = 0; n < NR; ++n) {
        float sum = simd::hsum_avx2(_mm256_add_ps(acc0[n], acc1[n]));
        for (std::size_t kt = k; kt < K; ++kt) {
            sum += a_vec[kt] * w_ptr[n * ldw + kt].to_float();
        }
        if (accumulate) out[n] += sum;
        else            out[n]  = bias ? (sum + bias[n]) : sum;
    }

#else
    for (std::size_t n = 0; n < NR; ++n) {
        float sum = 0.0f;
        const bf16* wr = w_ptr + n * ldw;
        for (std::size_t k = 0; k < K; ++k) sum += a_vec[k] * wr[k].to_float();
        if (accumulate) out[n] += sum;
        else            out[n]  = bias ? (sum + bias[n]) : sum;
    }
#endif
}

// ============================================================================
// Runtime-dispatched MR x NR microkernel selector (driven by kai_probe log!)
// ============================================================================
inline void dispatch_gemm_nt_tile(
    float* __restrict c_tile, std::size_t ldc,
    const float* __restrict a_panel, std::size_t lda,
    const bf16* __restrict w_tile, std::size_t ldw,
    std::size_t M, std::size_t N, std::size_t K,
    std::size_t mr_cfg, std::size_t nr_cfg,
    bool accumulate, std::size_t prefetch_elems) noexcept
{
    std::size_t m = 0;
    const std::size_t mr = (mr_cfg >= 6) ? 6 : 4;
    const std::size_t nr = (nr_cfg >= 6) ? 6 : (nr_cfg >= 4 ? 4 : 3);

    auto run_row_strip = [&](auto mr_tag, std::size_t m_idx) {
        constexpr std::size_t MR_C = decltype(mr_tag)::value;
        std::size_t n = 0;
        if (nr == 6) {
            for (; n + 6 <= N; n += 6) {
                gemm_nt_micro_f32_bf16<MR_C, 6>(
                    c_tile + m_idx * ldc + n, ldc,
                    a_panel + m_idx * lda, lda,
                    w_tile + n * ldw, ldw, K, accumulate, prefetch_elems);
            }
        }
        if (nr >= 4) {
            for (; n + 4 <= N; n += 4) {
                gemm_nt_micro_f32_bf16<MR_C, 4>(
                    c_tile + m_idx * ldc + n, ldc,
                    a_panel + m_idx * lda, lda,
                    w_tile + n * ldw, ldw, K, accumulate, prefetch_elems);
            }
        }
        for (; n + 3 <= N; n += 3) {
            gemm_nt_micro_f32_bf16<MR_C, 3>(
                c_tile + m_idx * ldc + n, ldc,
                a_panel + m_idx * lda, lda,
                w_tile + n * ldw, ldw, K, accumulate, prefetch_elems);
        }
        for (; n < N; ++n) {
            gemm_nt_micro_f32_bf16<MR_C, 1>(
                c_tile + m_idx * ldc + n, ldc,
                a_panel + m_idx * lda, lda,
                w_tile + n * ldw, ldw, K, accumulate, prefetch_elems);
        }
    };

    if (mr == 6) {
        for (; m + 6 <= M; m += 6) run_row_strip(std::integral_constant<std::size_t, 6>{}, m);
    }
    for (; m + 4 <= M; m += 4) run_row_strip(std::integral_constant<std::size_t, 4>{}, m);
    for (; m + 2 <= M; m += 2) run_row_strip(std::integral_constant<std::size_t, 2>{}, m);
    for (; m < M; ++m)         run_row_strip(std::integral_constant<std::size_t, 1>{}, m);
}

// ============================================================================
// Optional INT8 AVX-VNNI / AVX2 dot-product microkernel (for future quantized models)
// ============================================================================
inline std::int32_t dot_u8s8_vnni(const std::uint8_t* a, const std::int8_t* b, std::size_t K) noexcept {
    std::size_t k = 0;
    std::int32_t sum = 0;
#if defined(__AVX2__)
    __m256i acc = _mm256_setzero_si256();
#if !defined(__AVXVNNI__) && !defined(__AVX512VNNI__)
    const __m256i ones = _mm256_set1_epi16(1);
#endif
    for (; k + 32 <= K; k += 32) {
        __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + k));
        __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + k));
#if defined(__AVXVNNI__) || defined(__AVX512VNNI__)
        acc = _mm256_dpbusd_epi32(acc, va, vb);
#else
        __m256i prod = _mm256_maddubs_epi16(va, vb);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(prod, ones));
#endif
    }
    alignas(32) std::int32_t tmp[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), acc);
    for (int i = 0; i < 8; ++i) sum += tmp[i];
#endif
    for (; k < K; ++k) sum += static_cast<std::int32_t>(a[k]) * static_cast<std::int32_t>(b[k]);
    return sum;
}

} // namespace kai::micro
