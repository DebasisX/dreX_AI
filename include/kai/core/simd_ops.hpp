#pragma once

#include "kai/core/types.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <immintrin.h>
#endif

namespace kai::simd {

// ============================================================================
// Portable Fast Exp (degree-5 Taylor polynomial on reduced range r in [-ln2/2, ln2/2])
// ============================================================================
inline float fast_exp_scalar(float x) noexcept {
    if (x < -87.3f) return 0.0f;
    if (x > 88.7f)  return 3.4028234e38f;
    constexpr float INV_LN2 = 1.4426950408889634f;
    constexpr float LN2_HI  = 0.693359375f;
    constexpr float LN2_LO  = -2.12194440e-4f;
    float fx = std::floor(x * INV_LN2 + 0.5f);
    int n = static_cast<int>(fx);
    float r = (x - fx * LN2_HI) - fx * LN2_LO;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * 0.008333334f))));
    std::uint32_t pow2n = static_cast<std::uint32_t>(n + 127) << 23;
    return p * std::bit_cast<float>(pow2n);
}

#if defined(__AVX512F__)
inline __m512 widen_bf16_16(const bf16* ptr) noexcept {
    __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr));
    __m512i u32 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(raw), 16);
    return _mm512_castsi512_ps(u32);
}

inline __m256i f32_to_bf16_16(__m512 v) noexcept {
#if defined(__AVX512BF16__)
    return reinterpret_cast<__m256i>(_mm512_cvtneps_pbh(v));
#else
    __m512i bits = _mm512_castps_si512(v);
    __m512i lsb  = _mm512_and_si512(_mm512_srli_epi32(bits, 16), _mm512_set1_epi32(1));
    __m512i rnd  = _mm512_add_epi32(_mm512_add_epi32(bits, lsb), _mm512_set1_epi32(0x7FFF));
    __m512i bf   = _mm512_srli_epi32(rnd, 16);
    __mmask16 nan_mask = _mm512_cmp_ps_mask(v, v, _CMP_UNORD_Q);
    bf = _mm512_mask_blend_epi32(nan_mask, bf, _mm512_set1_epi32(0x7FC0));
    return _mm512_cvtepi32_epi16(bf);
#endif
}

inline __m512 fast_exp_avx512(__m512 x) noexcept {
    x = _mm512_max_ps(x, _mm512_set1_ps(-87.3f));
    x = _mm512_min_ps(x, _mm512_set1_ps(88.7f));
    const __m512 inv_ln2 = _mm512_set1_ps(1.4426950408889634f);
    const __m512 ln2_hi  = _mm512_set1_ps(0.693359375f);
    const __m512 ln2_lo  = _mm512_set1_ps(-2.12194440e-4f);
    __m512 fx = _mm512_roundscale_ps(_mm512_mul_ps(x, inv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r  = _mm512_fnmadd_ps(fx, ln2_hi, x);
    r         = _mm512_fnmadd_ps(fx, ln2_lo, r);
    __m512 p  = _mm512_set1_ps(0.008333334f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.041666668f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.16666667f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    return _mm512_scalef_ps(p, fx);
}

inline float hsum_avx512(__m512 v) noexcept {
    return _mm512_reduce_add_ps(v);
}
#endif

#if defined(__AVX2__)
inline __m256 widen_bf16_8(const bf16* ptr) noexcept {
    __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr));
    __m256i u32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16);
    return _mm256_castsi256_ps(u32);
}

inline __m128i f32_to_bf16_8(__m256 v) noexcept {
    __m256i bits = _mm256_castps_si256(v);
    __m256i lsb  = _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1));
    __m256i rnd  = _mm256_add_epi32(_mm256_add_epi32(bits, lsb), _mm256_set1_epi32(0x7FFF));
    __m256i bf32 = _mm256_srli_epi32(rnd, 16);
    __m128i lo   = _mm256_castsi256_si128(bf32);
    __m128i hi   = _mm256_extracti128_si256(bf32, 1);
    return _mm_packus_epi32(lo, hi);
}

inline __m256 fast_exp_avx2(__m256 x) noexcept {
    x = _mm256_max_ps(x, _mm256_set1_ps(-87.3f));
    x = _mm256_min_ps(x, _mm256_set1_ps(88.7f));
    const __m256 inv_ln2 = _mm256_set1_ps(1.4426950408889634f);
    const __m256 ln2_hi  = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo  = _mm256_set1_ps(-2.12194440e-4f);
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, inv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r  = _mm256_fnmadd_ps(fx, ln2_hi, x);
    r         = _mm256_fnmadd_ps(fx, ln2_lo, r);
    __m256 p  = _mm256_set1_ps(0.008333334f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.041666668f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.16666667f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    __m256i n    = _mm256_cvtps_epi32(fx);
    __m256i pow2 = _mm256_slli_epi32(_mm256_add_epi32(n, _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(pow2));
}

inline float hsum_avx2(__m256 v) noexcept {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 s  = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, sh);
    sh = _mm_movehl_ps(sh, s);
    s = _mm_add_ss(s, sh);
    return _mm_cvtss_f32(s);
}
#endif

// ============================================================================
// Bulk conversion helpers (BF16 <-> FP32)
// ============================================================================
inline void bf16_to_f32_row(const bf16* __restrict src, float* __restrict dst, std::size_t n) noexcept {
    std::size_t i = 0;
#if defined(__AVX512F__)
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(dst + i, widen_bf16_16(src + i));
    }
#elif defined(__AVX2__)
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i, widen_bf16_8(src + i));
    }
#endif
    for (; i < n; ++i) dst[i] = src[i].to_float();
}

inline void f32_to_bf16_row(const float* __restrict src, bf16* __restrict dst, std::size_t n) noexcept {
    std::size_t i = 0;
#if defined(__AVX512F__)
    for (; i + 16 <= n; i += 16) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), f32_to_bf16_16(_mm512_loadu_ps(src + i)));
    }
#elif defined(__AVX2__)
    for (; i + 8 <= n; i += 8) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), f32_to_bf16_8(_mm256_loadu_ps(src + i)));
    }
#endif
    for (; i < n; ++i) dst[i] = bf16::from_float(src[i]);
}

inline void prefetch_t0(const void* p) noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    _mm_prefetch(static_cast<const char*>(p), _MM_HINT_T0);
#else
    (void)p;
#endif
}

} // namespace kai::simd
