#pragma once

#include "drex/common/types.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#  if defined(__ARM_FEATURE_SVE)
#    include <arm_sve.h>
#  endif
#endif

namespace drex::simd {

// ============================================================================
// Portable Fast Exp (degree-5 Taylor polynomial on reduced range r in [-ln2/2, ln2/2])
// ============================================================================
inline float fast_exp_scalar(float x) noexcept {
    if (x < -87.3f) return 0.0f;
    if (x > 88.37626f) return 3.4028234e38f;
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
    return (__m256i)(_mm512_cvtneps_pbh(v));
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
    __m256  nanm = _mm256_cmp_ps(v, v, _CMP_UNORD_Q);
    bf32         = _mm256_blendv_epi8(bf32, _mm256_set1_epi32(0x7FC0), _mm256_castps_si256(nanm));
    __m128i lo   = _mm256_castsi256_si128(bf32);
    __m128i hi   = _mm256_extracti128_si256(bf32, 1);
    return _mm_packus_epi32(lo, hi);
}

inline __m256 fast_exp_avx2(__m256 x) noexcept {
    x = _mm256_max_ps(x, _mm256_set1_ps(-87.3f));
    x = _mm256_min_ps(x, _mm256_set1_ps(88.37626f));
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

#if defined(__ARM_NEON) || defined(__aarch64__)
inline float32x4_t widen_bf16_4(const bf16* ptr) noexcept {
    uint16x4_t raw = vld1_u16(reinterpret_cast<const std::uint16_t*>(ptr));
    uint32x4_t u32 = vshll_n_u16(raw, 16);
    return vreinterpretq_f32_u32(u32);
}

inline uint16x4_t f32_to_bf16_4(float32x4_t v) noexcept {
#if defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
    return vreinterpret_u16_bf16(vcvt_bf16_f32(v));
#else
    uint32x4_t bits  = vreinterpretq_u32_f32(v);
    uint32x4_t lsb   = vandq_u32(vshrq_n_u32(bits, 16), vdupq_n_u32(1));
    uint32x4_t rnd   = vaddq_u32(vaddq_u32(bits, lsb), vdupq_n_u32(0x7FFF));
    uint32x4_t nan_m = vmvnq_u32(vceqq_f32(v, v));
    uint32x4_t bf    = vbslq_u32(nan_m, vdupq_n_u32(0x7FC0), vshrq_n_u32(rnd, 16));
    return vmovn_u32(bf);
#endif
}

inline float32x4_t fast_exp_neon(float32x4_t x) noexcept {
    x = vmaxq_f32(x, vdupq_n_f32(-87.3f));
    x = vminq_f32(x, vdupq_n_f32(88.37626f));
    const float32x4_t inv_ln2 = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2_hi  = vdupq_n_f32(0.693359375f);
    const float32x4_t ln2_lo  = vdupq_n_f32(-2.12194440e-4f);
    float32x4_t fx = vrndnq_f32(vmulq_f32(x, inv_ln2));
    float32x4_t r  = vfmsq_f32(x, fx, ln2_hi);
    r              = vfmsq_f32(r, fx, ln2_lo);
    float32x4_t p  = vdupq_n_f32(0.008333334f);
    p = vfmaq_f32(vdupq_n_f32(0.041666668f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.16666667f),  p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f),         p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f),         p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f),         p, r);
    int32x4_t n    = vcvtq_s32_f32(fx);
    int32x4_t pow2 = vshlq_n_s32(vaddq_s32(n, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(pow2));
}

inline float hsum_neon(float32x4_t v) noexcept {
#if defined(__aarch64__)
    return vaddvq_f32(v);
#else
    float32x2_t r = vadd_f32(vget_low_f32(v), vget_high_f32(v));
    r = vpadd_f32(r, r);
    return vget_lane_f32(r, 0);
#endif
}
#endif

#if defined(__ARM_FEATURE_SVE)
inline svfloat32_t widen_bf16_sve(svbool_t pg, const bf16* ptr) noexcept {
    svuint32_t u32 = svld1uh_u32(pg, reinterpret_cast<const std::uint16_t*>(ptr));
    return svreinterpret_f32_u32(svlsl_n_u32_x(pg, u32, 16));
}

inline svuint32_t f32_to_bf16_u32_sve(svbool_t pg, svfloat32_t v) noexcept {
    svuint32_t bits = svreinterpret_u32_f32(v);
    svuint32_t lsb  = svand_n_u32_x(pg, svlsr_n_u32_x(pg, bits, 16), 1u);
    svuint32_t rnd  = svadd_u32_x(pg, svadd_u32_x(pg, bits, lsb), svdup_n_u32(0x7FFFu));
    svuint32_t bf   = svlsr_n_u32_x(pg, rnd, 16);
    svbool_t nan_p  = svcmpne_f32(pg, v, v);
    return svsel_u32(nan_p, svdup_n_u32(0x7FC0u), bf);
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
#elif defined(__ARM_FEATURE_SVE)
    const std::size_t vl = svcntw();
    for (; i < n; i += vl) {
        svbool_t pg = svwhilelt_b32(i, n);
        svst1_f32(pg, dst + i, widen_bf16_sve(pg, src + i));
    }
    return;
#elif defined(__ARM_NEON) || defined(__aarch64__)
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(dst + i, widen_bf16_4(src + i));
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
#elif defined(__ARM_FEATURE_SVE)
    const std::size_t vl = svcntw();
    for (; i < n; i += vl) {
        svbool_t pg = svwhilelt_b32(i, n);
        svfloat32_t v = svld1_f32(pg, src + i);
        svst1h_u32(pg, reinterpret_cast<std::uint16_t*>(dst + i), f32_to_bf16_u32_sve(pg, v));
    }
    return;
#elif defined(__ARM_NEON) || defined(__aarch64__)
    for (; i + 4 <= n; i += 4) {
        vst1_u16(reinterpret_cast<std::uint16_t*>(dst + i), f32_to_bf16_4(vld1q_f32(src + i)));
    }
#endif
    for (; i < n; ++i) dst[i] = bf16::from_float(src[i]);
}

inline void prefetch_t0(const void* p) noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    _mm_prefetch(static_cast<const char*>(p), _MM_HINT_T0);
#elif defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(p, 0, 3);
#else
    (void)p;
#endif
}

inline void prefetch_nta(const void* p) noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    _mm_prefetch(static_cast<const char*>(p), _MM_HINT_NTA);
#elif defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(p, 0, 0);
#else
    (void)p;
#endif
}

// Compile-time prefetch hint dispatch: 0 = none, 1 = T0 (all levels), 2 = NTA (streaming)
template <int HINT>
inline void prefetch_hint(const void* p) noexcept {
    if constexpr (HINT == 1) prefetch_t0(p);
    else if constexpr (HINT == 2) prefetch_nta(p);
    else (void)p;
}

// Lookup table for all 256 FP8 E4M3FN values -> exact FP32 (fits in 1 KB L1)
inline const std::array<float, 256>& fp8_e4m3_lut() noexcept {
    static const std::array<float, 256> lut = []() {
        std::array<float, 256> t{};
        for (int b = 0; b < 256; ++b) {
            const std::uint32_t sign = (b & 0x80) ? 0x80000000u : 0u;
            const int exp  = (b >> 3) & 0x0F;
            const int mant = b & 0x07;
            float val = 0.0f;
            if (exp == 0) {
                val = static_cast<float>(mant) * (1.0f / 512.0f);
                if (sign) val = -val;
            } else if (exp == 15 && mant == 7) {
                val = 0.0f; // E4M3FN NaN -> clamp to 0 for safe FMA
            } else {
                const std::uint32_t f32_exp  = static_cast<std::uint32_t>(exp + 120);
                const std::uint32_t f32_mant = static_cast<std::uint32_t>(mant) << 20;
                val = std::bit_cast<float>(sign | (f32_exp << 23) | f32_mant);
            }
            t[static_cast<std::size_t>(b)] = val;
        }
        return t;
    }();
    return lut;
}

inline float fp8_e4m3_to_f32(std::uint8_t b) noexcept {
    return fp8_e4m3_lut()[b];
}

} // namespace drex::simd
