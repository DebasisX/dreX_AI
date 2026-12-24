#pragma once

#include "drex/kernels/cpu/amx_kernels.hpp"
#include "drex/kernels/cpu/microkernels.hpp"  // DREX_NOINLINE
#include "drex/profiler/compiled_config.hpp"
#include "drex/common/parallel.hpp"
#include "drex/kernels/cpu/simd_ops.hpp"
#include "drex/common/types.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace drex::pack {

// ============================================================================
// NR-Interleaved Weight Packing (`Pack B`) for Maximum Bandwidth & L1 Locality
//
// Unpacked HuggingFace weights store W[N, K] as separate rows of stride K bytes.
// When NR = 4 or 8 rows are needed simultaneously by a microkernel, jumping across
// NR separate 4KB-page/L2 streams causes TLB misses and hardware prefetcher splits.
//
// `Pack B` reorganizes W[N, K] into contiguous NR-wide column panels along K:
//   panel_idx = n / NR   (panels of size NR; tail panel pads inactive lanes with 0)
//   Layout of panel p (covering rows [p*NR .. p*NR + NR)):
//     [K / K_BLK] or linear [K][NR] elements contiguous in memory!
//
// Benefits:
//   - 1 single contiguous memory stream per panel (zero TLB/stream splits!)
//   - AVX-512 / AVX2 broadcasts or shuffles directly from sequential cache lines
//   - Compile-time K_UNROLL and PREFETCH_ELEMS baked via template parameters!
// ============================================================================

inline std::size_t packed_b_bytes_bf16(std::size_t N, std::size_t K, std::size_t NR) noexcept {
    std::size_t panels = (N + NR - 1) / NR;
    return panels * K * NR * sizeof(bf16);
}

inline std::size_t packed_b_bytes_f32(std::size_t N, std::size_t K, std::size_t NR) noexcept {
    std::size_t panels = (N + NR - 1) / NR;
    return panels * K * NR * sizeof(float);
}

// Interleave row-major W[N, K] into packed panels `[panels, K, NR]` (BF16).
inline void pack_b_bf16(
    const bf16* __restrict src_w,
    std::size_t N, std::size_t K, std::size_t NR,
    bf16* __restrict dst_packed,
    ThreadPool* pool = nullptr) noexcept
{
    const std::size_t panels = (N + NR - 1) / NR;
    const std::size_t panel_elems = K * NR;

    auto pack_panel = [&](std::size_t p) {
        const std::size_t n0 = p * NR;
        const std::size_t valid_n = std::min(NR, N - n0);
        bf16* dst = dst_packed + p * panel_elems;
        for (std::size_t k = 0; k < K; ++k) {
            bf16* out = dst + k * NR;
            for (std::size_t r = 0; r < valid_n; ++r) {
                out[r] = src_w[(n0 + r) * K + k];
            }
            for (std::size_t r = valid_n; r < NR; ++r) {
                out[r] = bf16{};
            }
        }
    };

    if (pool && N * K >= 65536) {
        pool->parallel_for_static(panels, 1, pool->num_workers(), [&](std::size_t p0, std::size_t p1, std::size_t) {
            for (std::size_t p = p0; p < p1; ++p) pack_panel(p);
        });
    } else {
        for (std::size_t p = 0; p < panels; ++p) pack_panel(p);
    }
}

inline void pack_b_f32(
    const float* __restrict src_w,
    std::size_t N, std::size_t K, std::size_t NR,
    float* __restrict dst_packed,
    ThreadPool* pool = nullptr) noexcept
{
    const std::size_t panels = (N + NR - 1) / NR;
    const std::size_t panel_elems = K * NR;

    auto pack_panel = [&](std::size_t p) {
        const std::size_t n0 = p * NR;
        const std::size_t valid_n = std::min(NR, N - n0);
        float* dst = dst_packed + p * panel_elems;
        for (std::size_t k = 0; k < K; ++k) {
            float* out = dst + k * NR;
            for (std::size_t r = 0; r < valid_n; ++r) {
                out[r] = src_w[(n0 + r) * K + k];
            }
            for (std::size_t r = valid_n; r < NR; ++r) {
                out[r] = 0.0f;
            }
        }
    };

    if (pool && N * K >= 32768) {
        pool->parallel_for_static(panels, 1, pool->num_workers(), [&](std::size_t p0, std::size_t p1, std::size_t) {
            for (std::size_t p = p0; p < p1; ++p) pack_panel(p);
        });
    } else {
        for (std::size_t p = 0; p < panels; ++p) pack_panel(p);
    }
}

inline std::vector<float>& detail_packed_scratch(std::size_t n) {
    static thread_local std::vector<float> buf;
    if (buf.size() < n) buf.resize(n);
    return buf;
}

// True when gemm_bf16_vnni2_panel will run every row through AMX (see eval_bf16_vnni2_rows).
inline bool vnni2_amx_rows_ok(std::size_t nr, std::size_t K, const bf16* a_bf16) noexcept {
#if defined(__AMX_TILE__) && defined(__AMX_BF16__)
    return nr == 16 && a_bf16 != nullptr && (K % 32) == 0 && amx::os_amx_available();
#else
    (void)nr; (void)K; (void)a_bf16;
    return false;
#endif
}

// ============================================================================
// Packed-B Vector-Matrix / Matrix-Matrix Microkernels (M = 1..MR, width NR)
// B panel layout: `b_panel[k * NR + n]` -> sequential unit-stride along N for each k!
// Processes 16 k-steps (AVX-512) or 8 k-steps (AVX2) or linear FMA per step.
// Compile-time PREFETCH_ELEMS and K_UNROLL eliminated branches in hot loops.
// ============================================================================
template <std::size_t NR, std::size_t K_UNROLL = cfg::kUnroll, std::size_t PREFETCH_BYTES = cfg::kPrefetchBytes>
inline void gemv_packed_bf16_micro(
    float* __restrict out,
    const float* __restrict a_vec,
    const bf16* __restrict b_panel,
    std::size_t K,
    const float* __restrict bias) noexcept
{
    constexpr std::size_t kPfElems = PREFETCH_BYTES / sizeof(bf16);

#if defined(__AVX512F__)
    if constexpr (NR == 16) {
        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        std::size_t k = 0;
        if constexpr (K_UNROLL >= 2) {
            for (; k + 2 <= K; k += 2) {
                if constexpr (kPfElems > 0) {
                    if (k * 16 + kPfElems < K * 16) simd::prefetch_t0(b_panel + k * 16 + kPfElems);
                }
                __m512 a0 = _mm512_set1_ps(a_vec[k]);
                __m512 a1 = _mm512_set1_ps(a_vec[k + 1]);
                __m512 w0 = simd::widen_bf16_16(b_panel + k * 16);
                __m512 w1 = simd::widen_bf16_16(b_panel + (k + 1) * 16);
                acc0 = _mm512_fmadd_ps(a0, w0, acc0);
                acc1 = _mm512_fmadd_ps(a1, w1, acc1);
            }
        }
        for (; k < K; ++k) {
            acc0 = _mm512_fmadd_ps(_mm512_set1_ps(a_vec[k]), simd::widen_bf16_16(b_panel + k * 16), acc0);
        }
        __m512 sum = _mm512_add_ps(acc0, acc1);
        if (bias) sum = _mm512_add_ps(sum, _mm512_loadu_ps(bias));
        _mm512_storeu_ps(out, sum);
        return;
    }
#endif

#if defined(__AVX2__)
    if constexpr (NR == 8) {
        // One accumulator, K in order: the per-output reduction of gemm_packed_bf16_panel's 4-row kernel.
        __m256 sum = _mm256_setzero_ps();
        for (std::size_t k = 0; k < K; ++k) {
            if constexpr (kPfElems > 0) {
                if ((k & 7) == 0 && k * 8 + kPfElems < K * 8) simd::prefetch_t0(b_panel + k * 8 + kPfElems);
            }
            sum = _mm256_fmadd_ps(_mm256_set1_ps(a_vec[k]), simd::widen_bf16_8(b_panel + k * 8), sum);
        }
        if (bias) sum = _mm256_add_ps(sum, _mm256_loadu_ps(bias));
        _mm256_storeu_ps(out, sum);
        return;
    }
    if constexpr (NR == 4) {
        auto load_bf16_4 = [](const bf16* p) noexcept -> __m128 {
            __m128i v16 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
            return _mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu16_epi32(v16), 16));
        };
        __m128 sum = _mm_setzero_ps();  // same per-output reduction as the 4-row panel kernel
        for (std::size_t k = 0; k < K; ++k) {
            if constexpr (kPfElems > 0) {
                if ((k & 15) == 0 && k * 4 + kPfElems < K * 4) simd::prefetch_t0(b_panel + k * 4 + kPfElems);
            }
            sum = _mm_fmadd_ps(_mm_set1_ps(a_vec[k]), load_bf16_4(b_panel + k * 4), sum);
        }
        if (bias) sum = _mm_add_ps(sum, _mm_loadu_ps(bias));
        _mm_storeu_ps(out, sum);
        return;
    }
#elif defined(__ARM_FEATURE_SVE)
    const std::size_t vl = svcntw();
    for (std::size_t r0 = 0; r0 < NR; r0 += vl) {
        svbool_t pg = svwhilelt_b32(r0, NR);
        svfloat32_t acc0 = svdup_n_f32(0.0f), acc1 = svdup_n_f32(0.0f);
        std::size_t k = 0;
        if constexpr (K_UNROLL >= 2) {
            for (; k + 2 <= K; k += 2) {
                if constexpr (kPfElems > 0) {
                    if (k * NR + kPfElems < K * NR) simd::prefetch_t0(b_panel + k * NR + kPfElems);
                }
                acc0 = svmla_f32_m(pg, acc0, svdup_n_f32(a_vec[k]),     simd::widen_bf16_sve(pg, b_panel + k * NR + r0));
                acc1 = svmla_f32_m(pg, acc1, svdup_n_f32(a_vec[k + 1]), simd::widen_bf16_sve(pg, b_panel + (k + 1) * NR + r0));
            }
        }
        for (; k < K; ++k) {
            acc0 = svmla_f32_m(pg, acc0, svdup_n_f32(a_vec[k]), simd::widen_bf16_sve(pg, b_panel + k * NR + r0));
        }
        svfloat32_t sum = svadd_f32_x(pg, acc0, acc1);
        if (bias) sum = svadd_f32_m(pg, sum, svld1_f32(pg, bias + r0));
        svst1_f32(pg, out + r0, sum);
    }
    return;
#elif defined(__ARM_NEON) || defined(__aarch64__)
    if constexpr (NR == 8) {
        float32x4_t acc00 = vdupq_n_f32(0.0f), acc01 = vdupq_n_f32(0.0f);
        float32x4_t acc10 = vdupq_n_f32(0.0f), acc11 = vdupq_n_f32(0.0f);
        std::size_t k = 0;
        for (; k + 2 <= K; k += 2) {
            if constexpr (kPfElems > 0) {
                if (k * 8 + kPfElems < K * 8) simd::prefetch_t0(b_panel + k * 8 + kPfElems);
            }
            float32x4_t a0 = vdupq_n_f32(a_vec[k]);
            float32x4_t a1 = vdupq_n_f32(a_vec[k + 1]);
            acc00 = vfmaq_f32(acc00, a0, simd::widen_bf16_4(b_panel + k * 8));
            acc01 = vfmaq_f32(acc01, a0, simd::widen_bf16_4(b_panel + k * 8 + 4));
            acc10 = vfmaq_f32(acc10, a1, simd::widen_bf16_4(b_panel + (k + 1) * 8));
            acc11 = vfmaq_f32(acc11, a1, simd::widen_bf16_4(b_panel + (k + 1) * 8 + 4));
        }
        for (; k < K; ++k) {
            float32x4_t a0 = vdupq_n_f32(a_vec[k]);
            acc00 = vfmaq_f32(acc00, a0, simd::widen_bf16_4(b_panel + k * 8));
            acc01 = vfmaq_f32(acc01, a0, simd::widen_bf16_4(b_panel + k * 8 + 4));
        }
        float32x4_t s0 = vaddq_f32(acc00, acc10), s1 = vaddq_f32(acc01, acc11);
        if (bias) { s0 = vaddq_f32(s0, vld1q_f32(bias)); s1 = vaddq_f32(s1, vld1q_f32(bias + 4)); }
        vst1q_f32(out, s0); vst1q_f32(out + 4, s1);
        return;
    }
    if constexpr (NR == 4) {
        float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
        std::size_t k = 0;
        for (; k + 2 <= K; k += 2) {
            acc0 = vfmaq_f32(acc0, vdupq_n_f32(a_vec[k]),     simd::widen_bf16_4(b_panel + k * 4));
            acc1 = vfmaq_f32(acc1, vdupq_n_f32(a_vec[k + 1]), simd::widen_bf16_4(b_panel + (k + 1) * 4));
        }
        for (; k < K; ++k) acc0 = vfmaq_f32(acc0, vdupq_n_f32(a_vec[k]), simd::widen_bf16_4(b_panel + k * 4));
        float32x4_t sum = vaddq_f32(acc0, acc1);
        if (bias) sum = vaddq_f32(sum, vld1q_f32(bias));
        vst1q_f32(out, sum);
        return;
    }
#endif

    float acc[NR]{};
    for (std::size_t k = 0; k < K; ++k) {
        const float av = a_vec[k];
        const bf16* bp = b_panel + k * NR;
        for (std::size_t r = 0; r < NR; ++r) acc[r] += av * bp[r].to_float();
    }
    for (std::size_t r = 0; r < NR; ++r) {
        out[r] = acc[r] + (bias ? bias[r] : 0.0f);
    }
}

template <std::size_t NR, std::size_t K_UNROLL = cfg::kUnroll, std::size_t PREFETCH_BYTES = cfg::kPrefetchBytes>
inline void gemm_packed_bf16_panel(
    float* __restrict c_panel, std::size_t ldc,
    const float* __restrict a_ptr, std::size_t lda,
    const bf16* __restrict b_panel,
    std::size_t M, std::size_t valid_n, std::size_t K,
    const float* __restrict bias) noexcept
{
    constexpr std::size_t kPfElems = PREFETCH_BYTES / sizeof(bf16);
    std::size_t m = 0;

#if defined(__AVX2__)
    if constexpr (NR == 8) {
        for (; m + 4 <= M; m += 4) {
            __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
            const float* a0 = a_ptr + (m + 0) * lda;
            const float* a1 = a_ptr + (m + 1) * lda;
            const float* a2 = a_ptr + (m + 2) * lda;
            const float* a3 = a_ptr + (m + 3) * lda;
            for (std::size_t k = 0; k < K; ++k) {
                if constexpr (kPfElems > 0) {
                    if ((k & 7) == 0 && k * 8 + kPfElems < K * 8) simd::prefetch_t0(b_panel + k * 8 + kPfElems);
                }
                __m256 w = simd::widen_bf16_8(b_panel + k * 8);
                acc0 = _mm256_fmadd_ps(_mm256_set1_ps(a0[k]), w, acc0);
                acc1 = _mm256_fmadd_ps(_mm256_set1_ps(a1[k]), w, acc1);
                acc2 = _mm256_fmadd_ps(_mm256_set1_ps(a2[k]), w, acc2);
                acc3 = _mm256_fmadd_ps(_mm256_set1_ps(a3[k]), w, acc3);
            }
            alignas(32) float tmp[4][8];
            _mm256_store_ps(tmp[0], acc0); _mm256_store_ps(tmp[1], acc1);
            _mm256_store_ps(tmp[2], acc2); _mm256_store_ps(tmp[3], acc3);
            for (std::size_t i = 0; i < 4; ++i) {
                float* crow = c_panel + (m + i) * ldc;
                for (std::size_t r = 0; r < valid_n; ++r) crow[r] = tmp[i][r] + (bias ? bias[r] : 0.0f);
            }
        }
    } else if constexpr (NR == 4) {
        auto load_bf16_4 = [](const bf16* p) noexcept -> __m128 {
            __m128i v16 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
            return _mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu16_epi32(v16), 16));
        };
        for (; m + 4 <= M; m += 4) {
            __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps();
            __m128 acc2 = _mm_setzero_ps(), acc3 = _mm_setzero_ps();
            const float* a0 = a_ptr + (m + 0) * lda;
            const float* a1 = a_ptr + (m + 1) * lda;
            const float* a2 = a_ptr + (m + 2) * lda;
            const float* a3 = a_ptr + (m + 3) * lda;
            for (std::size_t k = 0; k < K; ++k) {
                if constexpr (kPfElems > 0) {
                    if ((k & 15) == 0 && k * 4 + kPfElems < K * 4) simd::prefetch_t0(b_panel + k * 4 + kPfElems);
                }
                __m128 w = load_bf16_4(b_panel + k * 4);
                acc0 = _mm_fmadd_ps(_mm_set1_ps(a0[k]), w, acc0);
                acc1 = _mm_fmadd_ps(_mm_set1_ps(a1[k]), w, acc1);
                acc2 = _mm_fmadd_ps(_mm_set1_ps(a2[k]), w, acc2);
                acc3 = _mm_fmadd_ps(_mm_set1_ps(a3[k]), w, acc3);
            }
            alignas(16) float tmp[4][4];
            _mm_store_ps(tmp[0], acc0); _mm_store_ps(tmp[1], acc1);
            _mm_store_ps(tmp[2], acc2); _mm_store_ps(tmp[3], acc3);
            for (std::size_t i = 0; i < 4; ++i) {
                float* crow = c_panel + (m + i) * ldc;
                for (std::size_t r = 0; r < valid_n; ++r) crow[r] = tmp[i][r] + (bias ? bias[r] : 0.0f);
            }
        }
    }
#endif

    for (; m < M; ++m) {
        alignas(64) float tmp[16]{};
        gemv_packed_bf16_micro<NR, K_UNROLL, PREFETCH_BYTES>(tmp, a_ptr + m * lda, b_panel, K, nullptr);
        float* crow = c_panel + m * ldc;
        for (std::size_t r = 0; r < valid_n; ++r) crow[r] = tmp[r] + (bias ? bias[r] : 0.0f);
    }
}

template <std::size_t NR, std::size_t K_UNROLL = cfg::kUnroll, std::size_t PREFETCH_BYTES = cfg::kPrefetchBytes>
inline void gemv_packed_f32_micro(
    float* __restrict out,
    const float* __restrict a_vec,
    const float* __restrict b_panel,
    std::size_t K,
    const float* __restrict bias) noexcept
{
    constexpr std::size_t kPfElems = PREFETCH_BYTES / sizeof(float);
#if defined(__AVX2__)
    if constexpr (NR == 8) {
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        std::size_t k = 0;
        for (; k + 2 <= K; k += 2) {
            if constexpr (kPfElems > 0) {
                if (k * 8 + kPfElems < K * 8) simd::prefetch_t0(b_panel + k * 8 + kPfElems);
            }
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(a_vec[k]),     _mm256_loadu_ps(b_panel + k * 8),      acc0);
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(a_vec[k + 1]), _mm256_loadu_ps(b_panel + (k + 1) * 8), acc1);
        }
        for (; k < K; ++k) {
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(a_vec[k]), _mm256_loadu_ps(b_panel + k * 8), acc0);
        }
        __m256 sum = _mm256_add_ps(acc0, acc1);
        if (bias) sum = _mm256_add_ps(sum, _mm256_loadu_ps(bias));
        _mm256_storeu_ps(out, sum);
        return;
    }
    if constexpr (NR == 4) {
        __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps();
        std::size_t k = 0;
        for (; k + 2 <= K; k += 2) {
            if constexpr (kPfElems > 0) {
                if (k * 4 + kPfElems < K * 4) simd::prefetch_t0(b_panel + k * 4 + kPfElems);
            }
            acc0 = _mm_fmadd_ps(_mm_set1_ps(a_vec[k]),     _mm_loadu_ps(b_panel + k * 4),      acc0);
            acc1 = _mm_fmadd_ps(_mm_set1_ps(a_vec[k + 1]), _mm_loadu_ps(b_panel + (k + 1) * 4), acc1);
        }
        for (; k < K; ++k) {
            acc0 = _mm_fmadd_ps(_mm_set1_ps(a_vec[k]), _mm_loadu_ps(b_panel + k * 4), acc0);
        }
        __m128 sum = _mm_add_ps(acc0, acc1);
        if (bias) sum = _mm_add_ps(sum, _mm_loadu_ps(bias));
        _mm_storeu_ps(out, sum);
        return;
    }
#elif defined(__ARM_FEATURE_SVE)
    const std::size_t vl = svcntw();
    for (std::size_t r0 = 0; r0 < NR; r0 += vl) {
        svbool_t pg = svwhilelt_b32(r0, NR);
        svfloat32_t acc0 = svdup_n_f32(0.0f), acc1 = svdup_n_f32(0.0f);
        std::size_t k = 0;
        for (; k + 2 <= K; k += 2) {
            acc0 = svmla_f32_m(pg, acc0, svdup_n_f32(a_vec[k]),     svld1_f32(pg, b_panel + k * NR + r0));
            acc1 = svmla_f32_m(pg, acc1, svdup_n_f32(a_vec[k + 1]), svld1_f32(pg, b_panel + (k + 1) * NR + r0));
        }
        for (; k < K; ++k) {
            acc0 = svmla_f32_m(pg, acc0, svdup_n_f32(a_vec[k]), svld1_f32(pg, b_panel + k * NR + r0));
        }
        svfloat32_t sum = svadd_f32_x(pg, acc0, acc1);
        if (bias) sum = svadd_f32_m(pg, sum, svld1_f32(pg, bias + r0));
        svst1_f32(pg, out + r0, sum);
    }
    return;
#elif defined(__ARM_NEON) || defined(__aarch64__)
    if constexpr (NR == 8) {
        float32x4_t acc00 = vdupq_n_f32(0.0f), acc01 = vdupq_n_f32(0.0f);
        float32x4_t acc10 = vdupq_n_f32(0.0f), acc11 = vdupq_n_f32(0.0f);
        std::size_t k = 0;
        for (; k + 2 <= K; k += 2) {
            float32x4_t a0 = vdupq_n_f32(a_vec[k]);
            float32x4_t a1 = vdupq_n_f32(a_vec[k + 1]);
            acc00 = vfmaq_f32(acc00, a0, vld1q_f32(b_panel + k * 8));
            acc01 = vfmaq_f32(acc01, a0, vld1q_f32(b_panel + k * 8 + 4));
            acc10 = vfmaq_f32(acc10, a1, vld1q_f32(b_panel + (k + 1) * 8));
            acc11 = vfmaq_f32(acc11, a1, vld1q_f32(b_panel + (k + 1) * 8 + 4));
        }
        for (; k < K; ++k) {
            float32x4_t a0 = vdupq_n_f32(a_vec[k]);
            acc00 = vfmaq_f32(acc00, a0, vld1q_f32(b_panel + k * 8));
            acc01 = vfmaq_f32(acc01, a0, vld1q_f32(b_panel + k * 8 + 4));
        }
        float32x4_t s0 = vaddq_f32(acc00, acc10), s1 = vaddq_f32(acc01, acc11);
        if (bias) { s0 = vaddq_f32(s0, vld1q_f32(bias)); s1 = vaddq_f32(s1, vld1q_f32(bias + 4)); }
        vst1q_f32(out, s0); vst1q_f32(out + 4, s1);
        return;
    }
    if constexpr (NR == 4) {
        float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
        std::size_t k = 0;
        for (; k + 2 <= K; k += 2) {
            acc0 = vfmaq_f32(acc0, vdupq_n_f32(a_vec[k]),     vld1q_f32(b_panel + k * 4));
            acc1 = vfmaq_f32(acc1, vdupq_n_f32(a_vec[k + 1]), vld1q_f32(b_panel + (k + 1) * 4));
        }
        for (; k < K; ++k) acc0 = vfmaq_f32(acc0, vdupq_n_f32(a_vec[k]), vld1q_f32(b_panel + k * 4));
        float32x4_t sum = vaddq_f32(acc0, acc1);
        if (bias) sum = vaddq_f32(sum, vld1q_f32(bias));
        vst1q_f32(out, sum);
        return;
    }
#endif
    float acc[NR]{};
    for (std::size_t k = 0; k < K; ++k) {
        const float av = a_vec[k];
        const float* bp = b_panel + k * NR;
        for (std::size_t r = 0; r < NR; ++r) acc[r] += av * bp[r];
    }
    for (std::size_t r = 0; r < NR; ++r) out[r] = acc[r] + (bias ? bias[r] : 0.0f);
}

// Compute out rows [n0, n1) into `c_slice` (where col 0 of `c_slice` corresponds to row `n0`).
inline void eval_packed_bf16_rows(
    float* __restrict c_slice, std::size_t ldc,
    const float* __restrict a_ptr, std::size_t M, std::size_t K,
    const bf16* __restrict packed_b, std::size_t pack_nr,
    const float* __restrict bias_full,
    std::size_t n0, std::size_t n1) noexcept
{
    const std::size_t nr = (pack_nr == 16 || pack_nr == 8 || pack_nr == 4) ? pack_nr : 4;
    const std::size_t panel_elems = K * nr;
    std::size_t n = n0;
    while (n < n1) {
        const std::size_t p   = n / nr;
        const std::size_t off = n % nr;
        const std::size_t valid_n = std::min(nr - off, n1 - n);
        const std::size_t col = n - n0;
        const bf16* b_panel = packed_b + p * panel_elems;
        const float* bptr   = bias_full ? (bias_full + n) : nullptr;

        if (off == 0 && valid_n == nr && M == 1) {
            alignas(64) float tmp[16];
            if (nr == 16)     gemv_packed_bf16_micro<16>(tmp, a_ptr, b_panel, K, bptr);
            else if (nr == 8) gemv_packed_bf16_micro<8>(tmp, a_ptr, b_panel, K, bptr);
            else              gemv_packed_bf16_micro<4>(tmp, a_ptr, b_panel, K, bptr);
            std::memcpy(c_slice + col, tmp, nr * sizeof(float));
        } else if (off == 0) {
            if (nr == 16)     gemm_packed_bf16_panel<16>(c_slice + col, ldc, a_ptr, K, b_panel, M, valid_n, K, bptr);
            else if (nr == 8) gemm_packed_bf16_panel<8>(c_slice + col, ldc, a_ptr, K, b_panel, M, valid_n, K, bptr);
            else              gemm_packed_bf16_panel<4>(c_slice + col, ldc, a_ptr, K, b_panel, M, valid_n, K, bptr);
        } else {
            // Range starts inside a panel: run the same panel kernel on the whole panel, keep the needed columns,
            // so a column's value never depends on how the thread ranges were cut.
            auto& full = detail_packed_scratch(M * nr);
            if (nr == 16)     gemm_packed_bf16_panel<16>(full.data(), nr, a_ptr, K, b_panel, M, nr, K, nullptr);
            else if (nr == 8) gemm_packed_bf16_panel<8>(full.data(), nr, a_ptr, K, b_panel, M, nr, K, nullptr);
            else              gemm_packed_bf16_panel<4>(full.data(), nr, a_ptr, K, b_panel, M, nr, K, nullptr);
            for (std::size_t m = 0; m < M; ++m)
                for (std::size_t r = 0; r < valid_n; ++r)
                    c_slice[m * ldc + col + r] = full[m * nr + off + r] + (bptr ? bptr[r] : 0.0f);
        }
        n += valid_n;
    }
}

inline void eval_packed_f32_rows(
    float* __restrict c_slice, std::size_t ldc,
    const float* __restrict a_ptr, std::size_t M, std::size_t K,
    const float* __restrict packed_b, std::size_t pack_nr,
    const float* __restrict bias_full,
    std::size_t n0, std::size_t n1) noexcept
{
    const std::size_t nr = (pack_nr == 16 || pack_nr == 8 || pack_nr == 4) ? pack_nr : 4;
    const std::size_t panel_elems = K * nr;
    std::size_t n = n0;
    while (n < n1) {
        const std::size_t p   = n / nr;
        const std::size_t off = n % nr;
        const std::size_t valid_n = std::min(nr - off, n1 - n);
        const std::size_t col = n - n0;
        const float* b_panel = packed_b + p * panel_elems;
        const float* bptr    = bias_full ? (bias_full + n) : nullptr;

        if (off == 0 && valid_n == nr) {
            for (std::size_t m = 0; m < M; ++m) {
                alignas(64) float tmp[16];
                if (nr == 16)     gemv_packed_f32_micro<16>(tmp, a_ptr + m * K, b_panel, K, bptr);
                else if (nr == 8) gemv_packed_f32_micro<8>(tmp, a_ptr + m * K, b_panel, K, bptr);
                else              gemv_packed_f32_micro<4>(tmp, a_ptr + m * K, b_panel, K, bptr);
                std::memcpy(c_slice + m * ldc + col, tmp, nr * sizeof(float));
            }
        } else {
            for (std::size_t m = 0; m < M; ++m) {
                for (std::size_t r = 0; r < valid_n; ++r) {
                    float sum = 0.0f;
                    const float* ar = a_ptr + m * K;
                    for (std::size_t k = 0; k < K; ++k) sum += ar[k] * b_panel[k * nr + off + r];
                    c_slice[m * ldc + col + r] = sum + (bptr ? bptr[r] : 0.0f);
                }
            }
        }
        n += valid_n;
    }
}

// ============================================================================
// Shared Quantized Activation Block for VNNI-4 (`Q8_0`, `Q4_0`, `Q8_VNNI4`)
// ============================================================================
using VnniActBlockQ8 = tile::ActBlockQ8;

// ============================================================================
// VNNI-2 Weight Packing (`BF16_VNNI2`)
//
// Layout: `[panels = ceil(N / NR), k_pairs = (K + 1) / 2, NR, 2]` (bf16)
// Within each 2-K slice `kp`, column `r` stores `[W(n0+r, 2*kp), W(n0+r, 2*kp+1)]`.
// Benefits:
//   - Matches Intel AMX `_tile_dpbf16ps` (NR=16, 64B per k_pair) 1:1 with zero repack!
//   - Matches AVX-512 BF16 `_mm512_dpbf16_ps` (NR=16) broadcast-pair 1:1!
//   - On AVX-512F / AVX2 without AVX-512 BF16, ONE 512b/256b load unpacks TWO
//     contiguous K-slices in registers (`slli_epi32 16` + `and_epi32 0xFFFF0000`),
//     halving load instructions and TLB/cache streams across NR=16 (or NR=8) outputs!
// ============================================================================

inline std::size_t packed_b_bytes_bf16_vnni2(std::size_t N, std::size_t K, std::size_t NR) noexcept {
    const std::size_t panels  = (N + NR - 1) / NR;
    const std::size_t k_pairs = (K + 1) / 2;
    return panels * k_pairs * NR * 2 * sizeof(bf16);
}

inline void pack_b_bf16_vnni2(
    const bf16* __restrict src_w,
    std::size_t N, std::size_t K, std::size_t NR,
    bf16* __restrict dst_packed,
    ThreadPool* pool = nullptr) noexcept
{
    const std::size_t panels      = (N + NR - 1) / NR;
    const std::size_t k_pairs     = (K + 1) / 2;
    const std::size_t panel_elems = k_pairs * NR * 2;

    auto pack_panel = [&](std::size_t p) {
        const std::size_t n0 = p * NR;
        const std::size_t valid_n = std::min(NR, N - n0);
        bf16* dst = dst_packed + p * panel_elems;
        for (std::size_t kp = 0; kp < k_pairs; ++kp) {
            const std::size_t k0 = kp * 2;
            const std::size_t k1 = k0 + 1;
            const bool has_k1 = (k1 < K);
            bf16* out = dst + kp * (NR * 2);
            for (std::size_t r = 0; r < valid_n; ++r) {
                const bf16* wrow = src_w + (n0 + r) * K;
                out[2 * r]     = wrow[k0];
                out[2 * r + 1] = has_k1 ? wrow[k1] : bf16{};
            }
            for (std::size_t r = valid_n; r < NR; ++r) {
                out[2 * r]     = bf16{};
                out[2 * r + 1] = bf16{};
            }
        }
    };

    if (pool && N * K >= 65536) {
        pool->parallel_for_static(panels, 1, pool->num_workers(), [&](std::size_t p0, std::size_t p1, std::size_t) {
            for (std::size_t p = p0; p < p1; ++p) pack_panel(p);
        });
    } else {
        for (std::size_t p = 0; p < panels; ++p) pack_panel(p);
    }
}

template <std::size_t NR, std::size_t K_UNROLL = cfg::kUnroll, std::size_t PREFETCH_BYTES = cfg::kPrefetchBytes>
inline void gemv_bf16_vnni2_micro(
    float* __restrict out,
    const float* __restrict a_vec,
    const bf16* __restrict b_panel,
    std::size_t K,
    const float* __restrict bias) noexcept
{
    constexpr std::size_t kPfElems = PREFETCH_BYTES / sizeof(bf16);

#if defined(__AVX512F__)
    // Every variant below reduces each output with ONE accumulator over k = 0..K-1 in order (pairs for dpbf16, then
    // the odd tail): exactly the per-row reduction of gemm_bf16_vnni2_panel, so batched and single-sequence decode
    // produce identical logits.
    if constexpr (NR == 16) {
        __m512 sum = _mm512_setzero_ps();
        std::size_t k = 0;
#  if defined(__AVX512BF16__)
        for (; k + 2 <= K; k += 2) {
            const std::size_t kp = k / 2;
            if constexpr (kPfElems > 0) {
                if ((kp & 3) == 0 && kp * 32 + kPfElems < ((K + 1) / 2) * 32) simd::prefetch_t0(b_panel + kp * 32 + kPfElems);
            }
            __m512bh b0 = (__m512bh)(_mm512_loadu_si512(b_panel + kp * 32));
            std::uint32_t ap0 = (static_cast<std::uint32_t>(bf16::from_float(a_vec[k + 0]).bits)) |
                                (static_cast<std::uint32_t>(bf16::from_float(a_vec[k + 1]).bits) << 16);
            sum = _mm512_dpbf16_ps(sum, (__m512bh)(_mm512_set1_epi32(static_cast<int>(ap0))), b0);
        }
#  else
        const __m512i mask_hi = _mm512_set1_epi32(static_cast<int>(0xFFFF0000u));
        for (; k + 2 <= K; k += 2) {
            const std::size_t kp = k / 2;
            if constexpr (kPfElems > 0) {
                if ((kp & 3) == 0 && kp * 32 + kPfElems < ((K + 1) / 2) * 32) simd::prefetch_t0(b_panel + kp * 32 + kPfElems);
            }
            __m512i v = _mm512_loadu_si512(b_panel + kp * 32);
            sum = _mm512_fmadd_ps(_mm512_set1_ps(a_vec[k + 0]), _mm512_castsi512_ps(_mm512_slli_epi32(v, 16)), sum);
            sum = _mm512_fmadd_ps(_mm512_set1_ps(a_vec[k + 1]), _mm512_castsi512_ps(_mm512_and_epi32(v, mask_hi)), sum);
        }
#  endif
        if (k < K) {
            __m512i v = _mm512_loadu_si512(b_panel + (k / 2) * 32);
            sum = _mm512_fmadd_ps(_mm512_set1_ps(a_vec[k]), _mm512_castsi512_ps(_mm512_slli_epi32(v, 16)), sum);
        }
        if (bias) sum = _mm512_add_ps(sum, _mm512_loadu_ps(bias));
        _mm512_storeu_ps(out, sum);
        return;
    }
#endif

#if defined(__AVX2__)
    if constexpr (NR == 8) {
        const __m256i mask_hi = _mm256_set1_epi32(static_cast<int>(0xFFFF0000u));
        __m256 sum = _mm256_setzero_ps();
        std::size_t k = 0;
        for (; k + 2 <= K; k += 2) {
            const std::size_t kp = k / 2;
            if constexpr (kPfElems > 0) {
                if ((kp & 7) == 0 && kp * 16 + kPfElems < ((K + 1) / 2) * 16) simd::prefetch_t0(b_panel + kp * 16 + kPfElems);
            }
            __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_panel + kp * 16));
            sum = _mm256_fmadd_ps(_mm256_set1_ps(a_vec[k + 0]), _mm256_castsi256_ps(_mm256_slli_epi32(v, 16)), sum);
            sum = _mm256_fmadd_ps(_mm256_set1_ps(a_vec[k + 1]), _mm256_castsi256_ps(_mm256_and_si256(v, mask_hi)), sum);
        }
        if (k < K) {
            __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_panel + (k / 2) * 16));
            sum = _mm256_fmadd_ps(_mm256_set1_ps(a_vec[k]), _mm256_castsi256_ps(_mm256_slli_epi32(v, 16)), sum);
        }
        if (bias) sum = _mm256_add_ps(sum, _mm256_loadu_ps(bias));
        _mm256_storeu_ps(out, sum);
        return;
    }
#elif defined(__ARM_FEATURE_SVE)
    {
        const std::size_t vl = svcntw();
        const std::uint32_t* bp32 = reinterpret_cast<const std::uint32_t*>(b_panel);
        for (std::size_t r0 = 0; r0 < NR; r0 += vl) {
            svbool_t pg = svwhilelt_b32(r0, NR);
            svfloat32_t acc = svdup_n_f32(0.0f);
            std::size_t k = 0;
            for (; k + 2 <= K; k += 2) {
                const std::size_t kp = k / 2;
                if constexpr (kPfElems > 0) {
                    if (kp * NR * 2 + kPfElems < ((K + 1) / 2) * NR * 2)
                        simd::prefetch_t0(b_panel + kp * NR * 2 + kPfElems);
                }
                svuint32_t v0 = svld1_u32(pg, bp32 + kp * NR + r0);
                acc = svmla_f32_m(pg, acc, svdup_n_f32(a_vec[k + 0]), svreinterpret_f32_u32(svlsl_n_u32_x(pg, v0, 16)));
                acc = svmla_f32_m(pg, acc, svdup_n_f32(a_vec[k + 1]), svreinterpret_f32_u32(svand_n_u32_x(pg, v0, 0xFFFF0000u)));
            }
            if (k < K) {
                svuint32_t v0 = svld1_u32(pg, bp32 + (k / 2) * NR + r0);
                acc = svmla_f32_m(pg, acc, svdup_n_f32(a_vec[k]), svreinterpret_f32_u32(svlsl_n_u32_x(pg, v0, 16)));
            }
            if (bias) acc = svadd_f32_m(pg, acc, svld1_f32(pg, bias + r0));
            svst1_f32(pg, out + r0, acc);
        }
        return;
    }
#elif defined(__ARM_NEON) || defined(__aarch64__)
    {
        const std::uint32_t* bp32 = reinterpret_cast<const std::uint32_t*>(b_panel);
        const uint32x4_t mask_hi = vdupq_n_u32(0xFFFF0000u);
        for (std::size_t r0 = 0; r0 < NR; r0 += 4) {
            float32x4_t acc = vdupq_n_f32(0.0f);
            std::size_t k = 0;
            for (; k + 2 <= K; k += 2) {
                const std::size_t kp = k / 2;
                uint32x4_t v0 = vld1q_u32(bp32 + kp * NR + r0);
                acc = vfmaq_f32(acc, vdupq_n_f32(a_vec[k + 0]), vreinterpretq_f32_u32(vshlq_n_u32(v0, 16)));
                acc = vfmaq_f32(acc, vdupq_n_f32(a_vec[k + 1]), vreinterpretq_f32_u32(vandq_u32(v0, mask_hi)));
            }
            if (k < K) {
                uint32x4_t v0 = vld1q_u32(bp32 + (k / 2) * NR + r0);
                acc = vfmaq_f32(acc, vdupq_n_f32(a_vec[k]), vreinterpretq_f32_u32(vshlq_n_u32(v0, 16)));
            }
            if (bias) acc = vaddq_f32(acc, vld1q_f32(bias + r0));
            vst1q_f32(out + r0, acc);
        }
        return;
    }
#endif

    float acc[NR]{};
    const std::size_t k_pairs = (K + 1) / 2;
    for (std::size_t kp = 0; kp < k_pairs; ++kp) {
        const std::size_t k0 = kp * 2;
        const std::size_t k1 = k0 + 1;
        const bf16* bp = b_panel + kp * (NR * 2);
        const float av0 = a_vec[k0];
        const float av1 = (k1 < K) ? a_vec[k1] : 0.0f;
        for (std::size_t r = 0; r < NR; ++r) {
            acc[r] += av0 * bp[2 * r].to_float() + ((k1 < K) ? (av1 * bp[2 * r + 1].to_float()) : 0.0f);
        }
    }
    for (std::size_t r = 0; r < NR; ++r) out[r] = acc[r] + (bias ? bias[r] : 0.0f);
}

template <std::size_t NR, std::size_t K_UNROLL = cfg::kUnroll, std::size_t PREFETCH_BYTES = cfg::kPrefetchBytes>
inline void gemm_bf16_vnni2_panel(
    float* __restrict c_panel, std::size_t ldc,
    const float* __restrict a_ptr, std::size_t lda,
    const bf16* __restrict a_bf16, std::size_t lda_bf16,
    const bf16* __restrict b_panel,
    std::size_t M, std::size_t valid_n, std::size_t K,
    const float* __restrict bias) noexcept
{
    constexpr std::size_t kPfElems = PREFETCH_BYTES / sizeof(bf16);
    std::size_t m = 0;

#if defined(__AMX_TILE__) && defined(__AMX_BF16__)
    if constexpr (NR == 16) {
        if (a_bf16 != nullptr && (K % 32) == 0 && amx::os_amx_available()) {
            alignas(64) float tile_c[16 * 16];
            bool ok = true;
            for (; m < M; m += 16) {
                const std::size_t rows = std::min<std::size_t>(16, M - m);
                if (!amx::gemm_bf16_16x16_tile(tile_c, 16, a_bf16 + m * lda_bf16, lda_bf16, b_panel, rows, 16, K, false)) {
                    ok = false;
                    break;
                }
                for (std::size_t i = 0; i < rows; ++i) {
                    float* crow = c_panel + (m + i) * ldc;
                    for (std::size_t r = 0; r < valid_n; ++r)
                        crow[r] = tile_c[i * 16 + r] + (bias ? bias[r] : 0.0f);
                }
            }
            if (ok) return;
        }
    }
#else
    (void)a_bf16; (void)lda_bf16;
#endif

#if defined(__AVX512F__)
    if constexpr (NR == 16) {
        for (; m + 4 <= M; m += 4) {
            __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
            __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
            const float* a0 = a_ptr + (m + 0) * lda;
            const float* a1 = a_ptr + (m + 1) * lda;
            const float* a2 = a_ptr + (m + 2) * lda;
            const float* a3 = a_ptr + (m + 3) * lda;
#  if defined(__AVX512BF16__)
            std::size_t k = 0;
            for (; k + 2 <= K; k += 2) {
                const std::size_t kp = k / 2;
                if constexpr (kPfElems > 0) {
                    if ((kp & 3) == 0 && kp * 32 + kPfElems < ((K + 1) / 2) * 32)
                        simd::prefetch_t0(b_panel + kp * 32 + kPfElems);
                }
                __m512bh b0 = (__m512bh)(_mm512_loadu_si512(b_panel + kp * 32));
                auto p32 = [](float x0, float x1) noexcept -> int {
                    return static_cast<int>(static_cast<std::uint32_t>(bf16::from_float(x0).bits) |
                                            (static_cast<std::uint32_t>(bf16::from_float(x1).bits) << 16));
                };
                acc0 = _mm512_dpbf16_ps(acc0, (__m512bh)(_mm512_set1_epi32(p32(a0[k], a0[k + 1]))), b0);
                acc1 = _mm512_dpbf16_ps(acc1, (__m512bh)(_mm512_set1_epi32(p32(a1[k], a1[k + 1]))), b0);
                acc2 = _mm512_dpbf16_ps(acc2, (__m512bh)(_mm512_set1_epi32(p32(a2[k], a2[k + 1]))), b0);
                acc3 = _mm512_dpbf16_ps(acc3, (__m512bh)(_mm512_set1_epi32(p32(a3[k], a3[k + 1]))), b0);
            }
            if (k < K) {
                __m512 w0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_loadu_si512(b_panel + (k / 2) * 32), 16));
                acc0 = _mm512_fmadd_ps(_mm512_set1_ps(a0[k]), w0, acc0);
                acc1 = _mm512_fmadd_ps(_mm512_set1_ps(a1[k]), w0, acc1);
                acc2 = _mm512_fmadd_ps(_mm512_set1_ps(a2[k]), w0, acc2);
                acc3 = _mm512_fmadd_ps(_mm512_set1_ps(a3[k]), w0, acc3);
            }
#  else
            const __m512i mask_hi = _mm512_set1_epi32(static_cast<int>(0xFFFF0000u));
            std::size_t k = 0;
            for (; k + 2 <= K; k += 2) {
                const std::size_t kp = k / 2;
                if constexpr (kPfElems > 0) {
                    if ((kp & 3) == 0 && kp * 32 + kPfElems < ((K + 1) / 2) * 32)
                        simd::prefetch_t0(b_panel + kp * 32 + kPfElems);
                }
                __m512i v = _mm512_loadu_si512(b_panel + kp * 32);
                __m512 w0 = _mm512_castsi512_ps(_mm512_slli_epi32(v, 16));
                __m512 w1 = _mm512_castsi512_ps(_mm512_and_epi32(v, mask_hi));
                acc0 = _mm512_fmadd_ps(_mm512_set1_ps(a0[k]), w0, acc0);
                acc1 = _mm512_fmadd_ps(_mm512_set1_ps(a1[k]), w0, acc1);
                acc2 = _mm512_fmadd_ps(_mm512_set1_ps(a2[k]), w0, acc2);
                acc3 = _mm512_fmadd_ps(_mm512_set1_ps(a3[k]), w0, acc3);
                acc0 = _mm512_fmadd_ps(_mm512_set1_ps(a0[k + 1]), w1, acc0);
                acc1 = _mm512_fmadd_ps(_mm512_set1_ps(a1[k + 1]), w1, acc1);
                acc2 = _mm512_fmadd_ps(_mm512_set1_ps(a2[k + 1]), w1, acc2);
                acc3 = _mm512_fmadd_ps(_mm512_set1_ps(a3[k + 1]), w1, acc3);
            }
            if (k < K) {
                __m512 w0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_loadu_si512(b_panel + (k / 2) * 32), 16));
                acc0 = _mm512_fmadd_ps(_mm512_set1_ps(a0[k]), w0, acc0);
                acc1 = _mm512_fmadd_ps(_mm512_set1_ps(a1[k]), w0, acc1);
                acc2 = _mm512_fmadd_ps(_mm512_set1_ps(a2[k]), w0, acc2);
                acc3 = _mm512_fmadd_ps(_mm512_set1_ps(a3[k]), w0, acc3);
            }
#  endif
            alignas(64) float tmp[4][16];
            _mm512_store_ps(tmp[0], acc0); _mm512_store_ps(tmp[1], acc1);
            _mm512_store_ps(tmp[2], acc2); _mm512_store_ps(tmp[3], acc3);
            for (std::size_t i = 0; i < 4; ++i) {
                float* crow = c_panel + (m + i) * ldc;
                for (std::size_t r = 0; r < valid_n; ++r) crow[r] = tmp[i][r] + (bias ? bias[r] : 0.0f);
            }
        }
    }
#endif

#if defined(__AVX2__)
    if constexpr (NR == 8) {
        const __m256i mask_hi = _mm256_set1_epi32(static_cast<int>(0xFFFF0000u));
        for (; m + 4 <= M; m += 4) {
            __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
            const float* a0 = a_ptr + (m + 0) * lda;
            const float* a1 = a_ptr + (m + 1) * lda;
            const float* a2 = a_ptr + (m + 2) * lda;
            const float* a3 = a_ptr + (m + 3) * lda;
            std::size_t k = 0;
            for (; k + 2 <= K; k += 2) {
                const std::size_t kp = k / 2;
                if constexpr (kPfElems > 0) {
                    if ((kp & 7) == 0 && kp * 16 + kPfElems < ((K + 1) / 2) * 16)
                        simd::prefetch_t0(b_panel + kp * 16 + kPfElems);
                }
                __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_panel + kp * 16));
                __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(v, 16));
                __m256 w1 = _mm256_castsi256_ps(_mm256_and_si256(v, mask_hi));
                acc0 = _mm256_fmadd_ps(_mm256_set1_ps(a0[k]), w0, acc0);
                acc1 = _mm256_fmadd_ps(_mm256_set1_ps(a1[k]), w0, acc1);
                acc2 = _mm256_fmadd_ps(_mm256_set1_ps(a2[k]), w0, acc2);
                acc3 = _mm256_fmadd_ps(_mm256_set1_ps(a3[k]), w0, acc3);
                acc0 = _mm256_fmadd_ps(_mm256_set1_ps(a0[k + 1]), w1, acc0);
                acc1 = _mm256_fmadd_ps(_mm256_set1_ps(a1[k + 1]), w1, acc1);
                acc2 = _mm256_fmadd_ps(_mm256_set1_ps(a2[k + 1]), w1, acc2);
                acc3 = _mm256_fmadd_ps(_mm256_set1_ps(a3[k + 1]), w1, acc3);
            }
            if (k < K) {
                __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_panel + (k / 2) * 16)), 16));
                acc0 = _mm256_fmadd_ps(_mm256_set1_ps(a0[k]), w0, acc0);
                acc1 = _mm256_fmadd_ps(_mm256_set1_ps(a1[k]), w0, acc1);
                acc2 = _mm256_fmadd_ps(_mm256_set1_ps(a2[k]), w0, acc2);
                acc3 = _mm256_fmadd_ps(_mm256_set1_ps(a3[k]), w0, acc3);
            }
            alignas(32) float tmp[4][8];
            _mm256_store_ps(tmp[0], acc0); _mm256_store_ps(tmp[1], acc1);
            _mm256_store_ps(tmp[2], acc2); _mm256_store_ps(tmp[3], acc3);
            for (std::size_t i = 0; i < 4; ++i) {
                float* crow = c_panel + (m + i) * ldc;
                for (std::size_t r = 0; r < valid_n; ++r) crow[r] = tmp[i][r] + (bias ? bias[r] : 0.0f);
            }
        }
    }
#elif defined(__ARM_FEATURE_SVE)
    {
        const std::size_t vl = svcntw();
        const std::uint32_t* bp32 = reinterpret_cast<const std::uint32_t*>(b_panel);
        for (; m + 4 <= M; m += 4) {
            const float* a0 = a_ptr + (m + 0) * lda;
            const float* a1 = a_ptr + (m + 1) * lda;
            const float* a2 = a_ptr + (m + 2) * lda;
            const float* a3 = a_ptr + (m + 3) * lda;
            for (std::size_t r0 = 0; r0 < valid_n; r0 += vl) {
                svbool_t pg = svwhilelt_b32(r0, valid_n);
                svfloat32_t acc0 = svdup_n_f32(0.0f), acc1 = svdup_n_f32(0.0f);
                svfloat32_t acc2 = svdup_n_f32(0.0f), acc3 = svdup_n_f32(0.0f);
                std::size_t k = 0;
                for (; k + 2 <= K; k += 2) {
                    const std::size_t kp = k / 2;
                    svuint32_t v = svld1_u32(pg, bp32 + kp * NR + r0);
                    svfloat32_t w0 = svreinterpret_f32_u32(svlsl_n_u32_x(pg, v, 16));
                    svfloat32_t w1 = svreinterpret_f32_u32(svand_n_u32_x(pg, v, 0xFFFF0000u));
                    acc0 = svmla_f32_m(pg, acc0, svdup_n_f32(a0[k]),     w0);
                    acc1 = svmla_f32_m(pg, acc1, svdup_n_f32(a1[k]),     w0);
                    acc2 = svmla_f32_m(pg, acc2, svdup_n_f32(a2[k]),     w0);
                    acc3 = svmla_f32_m(pg, acc3, svdup_n_f32(a3[k]),     w0);
                    acc0 = svmla_f32_m(pg, acc0, svdup_n_f32(a0[k + 1]), w1);
                    acc1 = svmla_f32_m(pg, acc1, svdup_n_f32(a1[k + 1]), w1);
                    acc2 = svmla_f32_m(pg, acc2, svdup_n_f32(a2[k + 1]), w1);
                    acc3 = svmla_f32_m(pg, acc3, svdup_n_f32(a3[k + 1]), w1);
                }
                if (k < K) {
                    svfloat32_t w0 = svreinterpret_f32_u32(svlsl_n_u32_x(pg, svld1_u32(pg, bp32 + (k / 2) * NR + r0), 16));
                    acc0 = svmla_f32_m(pg, acc0, svdup_n_f32(a0[k]), w0);
                    acc1 = svmla_f32_m(pg, acc1, svdup_n_f32(a1[k]), w0);
                    acc2 = svmla_f32_m(pg, acc2, svdup_n_f32(a2[k]), w0);
                    acc3 = svmla_f32_m(pg, acc3, svdup_n_f32(a3[k]), w0);
                }
                if (bias) {
                    svfloat32_t bv = svld1_f32(pg, bias + r0);
                    acc0 = svadd_f32_m(pg, acc0, bv); acc1 = svadd_f32_m(pg, acc1, bv);
                    acc2 = svadd_f32_m(pg, acc2, bv); acc3 = svadd_f32_m(pg, acc3, bv);
                }
                svst1_f32(pg, c_panel + (m + 0) * ldc + r0, acc0);
                svst1_f32(pg, c_panel + (m + 1) * ldc + r0, acc1);
                svst1_f32(pg, c_panel + (m + 2) * ldc + r0, acc2);
                svst1_f32(pg, c_panel + (m + 3) * ldc + r0, acc3);
            }
        }
    }
#elif defined(__ARM_NEON) || defined(__aarch64__)
    {
        const std::uint32_t* bp32 = reinterpret_cast<const std::uint32_t*>(b_panel);
        const uint32x4_t mask_hi = vdupq_n_u32(0xFFFF0000u);
        for (; m + 4 <= M; m += 4) {
            const float* a0 = a_ptr + (m + 0) * lda;
            const float* a1 = a_ptr + (m + 1) * lda;
            const float* a2 = a_ptr + (m + 2) * lda;
            const float* a3 = a_ptr + (m + 3) * lda;
            alignas(16) float tmp[4][16]{};
            for (std::size_t r0 = 0; r0 < NR; r0 += 4) {
                float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
                float32x4_t acc2 = vdupq_n_f32(0.0f), acc3 = vdupq_n_f32(0.0f);
                std::size_t k = 0;
                for (; k + 2 <= K; k += 2) {
                    const std::size_t kp = k / 2;
                    uint32x4_t v = vld1q_u32(bp32 + kp * NR + r0);
                    float32x4_t w0 = vreinterpretq_f32_u32(vshlq_n_u32(v, 16));
                    float32x4_t w1 = vreinterpretq_f32_u32(vandq_u32(v, mask_hi));
                    acc0 = vfmaq_f32(acc0, vdupq_n_f32(a0[k]),     w0);
                    acc1 = vfmaq_f32(acc1, vdupq_n_f32(a1[k]),     w0);
                    acc2 = vfmaq_f32(acc2, vdupq_n_f32(a2[k]),     w0);
                    acc3 = vfmaq_f32(acc3, vdupq_n_f32(a3[k]),     w0);
                    acc0 = vfmaq_f32(acc0, vdupq_n_f32(a0[k + 1]), w1);
                    acc1 = vfmaq_f32(acc1, vdupq_n_f32(a1[k + 1]), w1);
                    acc2 = vfmaq_f32(acc2, vdupq_n_f32(a2[k + 1]), w1);
                    acc3 = vfmaq_f32(acc3, vdupq_n_f32(a3[k + 1]), w1);
                }
                if (k < K) {
                    float32x4_t w0 = vreinterpretq_f32_u32(vshlq_n_u32(vld1q_u32(bp32 + (k / 2) * NR + r0), 16));
                    acc0 = vfmaq_f32(acc0, vdupq_n_f32(a0[k]), w0);
                    acc1 = vfmaq_f32(acc1, vdupq_n_f32(a1[k]), w0);
                    acc2 = vfmaq_f32(acc2, vdupq_n_f32(a2[k]), w0);
                    acc3 = vfmaq_f32(acc3, vdupq_n_f32(a3[k]), w0);
                }
                vst1q_f32(tmp[0] + r0, acc0); vst1q_f32(tmp[1] + r0, acc1);
                vst1q_f32(tmp[2] + r0, acc2); vst1q_f32(tmp[3] + r0, acc3);
            }
            for (std::size_t i = 0; i < 4; ++i) {
                float* crow = c_panel + (m + i) * ldc;
                for (std::size_t r = 0; r < valid_n; ++r) crow[r] = tmp[i][r] + (bias ? bias[r] : 0.0f);
            }
        }
    }
#endif

    for (; m < M; ++m) {
        alignas(64) float tmp[16]{};
        gemv_bf16_vnni2_micro<NR, K_UNROLL, PREFETCH_BYTES>(tmp, a_ptr + m * lda, b_panel, K, nullptr);
        float* crow = c_panel + m * ldc;
        for (std::size_t r = 0; r < valid_n; ++r) crow[r] = tmp[r] + (bias ? bias[r] : 0.0f);
    }
}

inline void eval_bf16_vnni2_rows(
    float* __restrict c_slice, std::size_t ldc,
    const float* __restrict a_ptr, std::size_t M, std::size_t K,
    const bf16* __restrict packed_b, std::size_t pack_nr,
    const float* __restrict bias_full,
    std::size_t n0, std::size_t n1,
    const bf16* __restrict a_bf16 = nullptr, std::size_t lda_bf16 = 0) noexcept
{
    const tile::AmxRelease release_on_exit;
    const std::size_t nr = (pack_nr == 16 || pack_nr == 8) ? pack_nr : 8;
    const std::size_t k_pairs = (K + 1) / 2;
    const std::size_t panel_elems = k_pairs * nr * 2;
    // With AMX, gemm_bf16_vnni2_panel sends EVERY row (any M, including decode's M = 1) through the AMX tile, whose
    // per-element result does not depend on how many rows share the tile; never mix it with the AVX-512 GEMV.
    [[maybe_unused]] const bool amx_rows = vnni2_amx_rows_ok(nr, K, a_bf16);
    auto panel = [&](float* c, std::size_t ld, const bf16* bp, std::size_t vn, const float* bias) {
        if (nr == 16) gemm_bf16_vnni2_panel<16>(c, ld, a_ptr, K, a_bf16, lda_bf16, bp, M, vn, K, bias);
        else          gemm_bf16_vnni2_panel<8>(c, ld, a_ptr, K, a_bf16, lda_bf16, bp, M, vn, K, bias);
    };
#if defined(__AVX2__) && !defined(__AVX512F__)
    const bool gemv = nr == 8;   // the 16-wide one is AVX-512 code; its fallback adds in another order than the panel kernel
#else
    const bool gemv = !amx_rows;
#endif
    std::size_t n = n0;
    while (n < n1) {
        const std::size_t p       = n / nr;
        const std::size_t off     = n % nr;
        const std::size_t valid_n = std::min(nr - off, n1 - n);
        const std::size_t col     = n - n0;
        const bf16* b_panel = packed_b + p * panel_elems;
        const float* bptr   = bias_full ? (bias_full + n) : nullptr;

        if (off == 0 && valid_n == nr && M == 1 && gemv) {
            alignas(64) float tmp[16];
            if (nr == 16) gemv_bf16_vnni2_micro<16>(tmp, a_ptr, b_panel, K, bptr);
            else          gemv_bf16_vnni2_micro<8>(tmp, a_ptr, b_panel, K, bptr);
            std::memcpy(c_slice + col, tmp, nr * sizeof(float));
        } else if (off == 0) {
            panel(c_slice + col, ldc, b_panel, valid_n, bptr);
        } else {
            // Range starts inside a panel: same panel kernel on the whole panel, keep the needed columns.
            auto& full = detail_packed_scratch(M * nr);
            panel(full.data(), nr, b_panel, nr, nullptr);
            for (std::size_t m = 0; m < M; ++m)
                for (std::size_t r = 0; r < valid_n; ++r)
                    c_slice[m * ldc + col + r] = full[m * nr + off + r] + (bptr ? bptr[r] : 0.0f);
        }
        n += valid_n;
    }
}

// ============================================================================
// VNNI-4 Quantized Weight Packing (`Q8_VNNI4`, 32-element block quantized)
//
// Organizes GGUF Q8_0 rows into NR-wide column panels (`NR = 16` or `8`):
//   panels = ceil(N / NR), nb = K / 32
//   Each block `b` in panel `p` stores sequentially:
//     1) `float scales[NR]`      (FP32 scales d_w[0..NR-1], 0 for tail lanes)
//     2) `uint8_t qs_u8[8][NR][4]` (8 quad-K slices; each lane `r` has 4 adjacent
//        bytes `uint8(w_s8[k..k+3] + 128)` contiguous in 1 x 32-bit word!)
//
// Benefits:
//   - Broadcast-A `vpdpbusd` (`_mm512_dpbusd_epi32` / `_mm256_dpbusd_epi32`):
//     1 load of `w_u8` (`64B` / `32B`) + broadcast of `a[m].qs[4q..4q+3]` computes
//     4 K-steps x 16 (or 8) outputs in a SINGLE instruction with zero horizontal reductions!
//   - Works on AVX-512 VNNI, AVX-VNNI, AVX2 (exact signed fallback), and scalar!
// ============================================================================

inline std::size_t q8_vnni4_block_bytes(std::size_t NR) noexcept {
    return NR * sizeof(float) + 32 * NR; // 16->576B, 8->288B
}

inline std::size_t packed_b_bytes_q8_vnni4(std::size_t N, std::size_t K, std::size_t NR) noexcept {
    const std::size_t panels = (N + NR - 1) / NR;
    const std::size_t nb     = K / 32;
    return panels * nb * q8_vnni4_block_bytes(NR);
}

template <typename Fp16ToF32Fn>
inline void pack_b_q8_vnni4_from_q8_0(
    const std::uint8_t* __restrict src_q8_0,
    std::size_t N, std::size_t K, std::size_t NR,
    std::uint8_t* __restrict dst_packed,
    Fp16ToF32Fn fp16_to_f32_fn,
    ThreadPool* pool = nullptr) noexcept
{
    const std::size_t panels      = (N + NR - 1) / NR;
    const std::size_t nb          = K / 32;
    const std::size_t src_stride  = nb * 34;
    const std::size_t blk_bytes   = q8_vnni4_block_bytes(NR);
    const std::size_t panel_bytes = nb * blk_bytes;

    auto pack_panel = [&](std::size_t p) {
        const std::size_t n0 = p * NR;
        const std::size_t valid_n = std::min(NR, N - n0);
        std::uint8_t* pdst = dst_packed + p * panel_bytes;
        for (std::size_t b = 0; b < nb; ++b) {
            std::uint8_t* bdst = pdst + b * blk_bytes;
            float* scales = reinterpret_cast<float*>(bdst);
            std::uint8_t* qs = bdst + NR * sizeof(float);
            for (std::size_t r = 0; r < valid_n; ++r) {
                const std::uint8_t* sb = src_q8_0 + (n0 + r) * src_stride + b * 34;
                std::uint16_t dh = 0;
                std::memcpy(&dh, sb, 2);
                scales[r] = fp16_to_f32_fn(dh);
                const std::int8_t* sq = reinterpret_cast<const std::int8_t*>(sb + 2);
                for (std::size_t q = 0; q < 8; ++q) {
                    std::uint8_t* dq = qs + q * (NR * 4) + r * 4;
                    for (std::size_t j = 0; j < 4; ++j) {
                        dq[j] = static_cast<std::uint8_t>(static_cast<int>(sq[q * 4 + j]) + 128);
                    }
                }
            }
            for (std::size_t r = valid_n; r < NR; ++r) {
                scales[r] = 0.0f;
                for (std::size_t q = 0; q < 8; ++q) {
                    std::memset(qs + q * (NR * 4) + r * 4, 128, 4);
                }
            }
        }
    };

    if (pool && N * K >= 32768) {
        pool->parallel_for_static(panels, 1, pool->num_workers(), [&](std::size_t p0, std::size_t p1, std::size_t) {
            for (std::size_t p = p0; p < p1; ++p) pack_panel(p);
        });
    } else {
        for (std::size_t p = 0; p < panels; ++p) pack_panel(p);
    }
}

// Portable fallback, out of line: under -ffast-math an inlined copy could be contracted / reassociated differently in
// each caller (the M = 1 GEMV vs the panel kernel's row tail), so the same row would round differently per batch size.
template <std::size_t NR>
DREX_NOINLINE void gemv_q8_vnni4_scalar(float* __restrict out, const VnniActBlockQ8* __restrict a_q8,
                         const std::uint8_t* __restrict b_panel, std::size_t nb,
                         const float* __restrict bias) noexcept
{
    const std::size_t blk_bytes = q8_vnni4_block_bytes(NR);
    float acc[NR]{};
    for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* bp = b_panel + b * blk_bytes;
        const float* scales = reinterpret_cast<const float*>(bp);
        const std::uint8_t* qs = bp + NR * sizeof(float);
        std::int32_t isum[NR]{};
        for (std::size_t q = 0; q < 8; ++q) {
            const std::uint8_t* qb = qs + q * (NR * 4);
            for (std::size_t r = 0; r < NR; ++r) {
                for (std::size_t j = 0; j < 4; ++j) {
                    isum[r] += (static_cast<int>(qb[r * 4 + j]) - 128) * static_cast<int>(a_q8[b].qs[q * 4 + j]);
                }
            }
        }
        for (std::size_t r = 0; r < NR; ++r) {
            acc[r] += scales[r] * a_q8[b].d * static_cast<float>(isum[r]);
        }
    }
    for (std::size_t r = 0; r < NR; ++r) out[r] = acc[r] + (bias ? bias[r] : 0.0f);
}

template <std::size_t NR, std::size_t PREFETCH_BYTES = cfg::kPrefetchBytes>
inline void gemv_q8_vnni4_micro(
    float* __restrict out,
    const VnniActBlockQ8* __restrict a_q8,
    const std::uint8_t* __restrict b_panel,
    std::size_t nb,
    const float* __restrict bias) noexcept
{
    const std::size_t blk_bytes = q8_vnni4_block_bytes(NR);

#if defined(__AVX512VNNI__)
    if constexpr (NR == 16) {
        __m512 acc = _mm512_setzero_ps();
        for (std::size_t b = 0; b < nb; ++b) {
            const std::uint8_t* bp = b_panel + b * blk_bytes;
            if constexpr (PREFETCH_BYTES > 0) {
                if (b + 1 < nb) simd::prefetch_t0(bp + blk_bytes);
            }
            const float* scales = reinterpret_cast<const float*>(bp);
            const std::uint8_t* qs = bp + 16 * sizeof(float);
            __m512i iacc = _mm512_setzero_si512();
            const std::int32_t* aq32 = reinterpret_cast<const std::int32_t*>(a_q8[b].qs);
            for (int q = 0; q < 8; ++q) {
                __m512i w_u8 = _mm512_loadu_si512(qs + q * 64);
                __m512i a_s8 = _mm512_set1_epi32(aq32[q]);
                iacc = _mm512_dpbusd_epi32(iacc, w_u8, a_s8);
            }
            __m512 dw   = _mm512_loadu_ps(scales);
            __m512 term = _mm512_fmsub_ps(_mm512_cvtepi32_ps(iacc), _mm512_set1_ps(a_q8[b].d),
                                          _mm512_set1_ps(a_q8[b].d_sum128));
            acc = _mm512_fmadd_ps(dw, term, acc);
        }
        if (bias) acc = _mm512_add_ps(acc, _mm512_loadu_ps(bias));
        _mm512_storeu_ps(out, acc);
        return;
    }
#endif

#if (defined(__AVX512VNNI__) && defined(__AVX512VL__)) || defined(__AVXVNNI__)
    if constexpr (NR == 8) {
        __m256 acc = _mm256_setzero_ps();
        for (std::size_t b = 0; b < nb; ++b) {
            const std::uint8_t* bp = b_panel + b * blk_bytes;
            if constexpr (PREFETCH_BYTES > 0) {
                if (b + 1 < nb) simd::prefetch_t0(bp + blk_bytes);
            }
            const float* scales = reinterpret_cast<const float*>(bp);
            const std::uint8_t* qs = bp + 8 * sizeof(float);
            __m256i iacc = _mm256_setzero_si256();
            const std::int32_t* aq32 = reinterpret_cast<const std::int32_t*>(a_q8[b].qs);
            for (int q = 0; q < 8; ++q) {
                __m256i w_u8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + q * 32));
                __m256i a_s8 = _mm256_set1_epi32(aq32[q]);
                iacc = _mm256_dpbusd_epi32(iacc, w_u8, a_s8);
            }
            __m256 dw   = _mm256_loadu_ps(scales);
            __m256 term = _mm256_fmsub_ps(_mm256_cvtepi32_ps(iacc), _mm256_set1_ps(a_q8[b].d),
                                          _mm256_set1_ps(a_q8[b].d_sum128));
            acc = _mm256_fmadd_ps(dw, term, acc);
        }
        if (bias) acc = _mm256_add_ps(acc, _mm256_loadu_ps(bias));
        _mm256_storeu_ps(out, acc);
        return;
    }
#elif defined(__ARM_FEATURE_SVE)
    {
        const std::size_t vl = svcntw();
        const svint8_t xor80 = svdup_n_s8(static_cast<std::int8_t>(-128));
        for (std::size_t r0 = 0; r0 < NR; r0 += vl) {
            svbool_t pg32 = svwhilelt_b32(r0, NR);
            svbool_t pg8  = svwhilelt_b8(r0 * 4, NR * 4);
            svfloat32_t acc = svdup_n_f32(0.0f);
            for (std::size_t b = 0; b < nb; ++b) {
                const std::uint8_t* bp = b_panel + b * blk_bytes;
                if constexpr (PREFETCH_BYTES > 0) {
                    if (b + 1 < nb) simd::prefetch_t0(bp + blk_bytes);
                }
                const float* scales = reinterpret_cast<const float*>(bp);
                const std::uint8_t* qs = bp + NR * sizeof(float);
                svint32_t iacc = svdup_n_s32(0);
                const std::int32_t* aq32 = reinterpret_cast<const std::int32_t*>(a_q8[b].qs);
                for (int q = 0; q < 8; ++q) {
                    const std::uint8_t* wptr = qs + q * (NR * 4) + r0 * 4;
#  if defined(__ARM_FEATURE_SVE_MATMUL_INT8)
                    svuint8_t wu8 = svld1_u8(pg8, wptr);
                    svint8_t  as8 = svreinterpret_s8_s32(svdup_n_s32(aq32[q]));
                    iacc = svusdot_s32(iacc, wu8, as8);
#  else
                    svint8_t ws8 = sveor_s8_x(pg8, svreinterpret_s8_u8(svld1_u8(pg8, wptr)), xor80);
                    svint8_t as8 = svreinterpret_s8_s32(svdup_n_s32(aq32[q]));
                    iacc = svdot_s32(iacc, ws8, as8);
#  endif
                }
                svfloat32_t dw = svld1_f32(pg32, scales + r0);
                svfloat32_t term = svmul_f32_x(pg32, svcvt_f32_s32_x(pg32, iacc), svdup_n_f32(a_q8[b].d));
#  if defined(__ARM_FEATURE_SVE_MATMUL_INT8)
                term = svsub_f32_x(pg32, term, svdup_n_f32(a_q8[b].d_sum128));
#  endif
                acc = svmla_f32_m(pg32, acc, dw, term);
            }
            if (bias) acc = svadd_f32_m(pg32, acc, svld1_f32(pg32, bias + r0));
            svst1_f32(pg32, out + r0, acc);
        }
        return;
    }
#elif defined(__ARM_NEON) || defined(__aarch64__)
#  if defined(__ARM_FEATURE_MATMUL_INT8) || defined(__ARM_FEATURE_DOTPROD)
    {
        const int8x16_t xor80 = vdupq_n_s8(static_cast<std::int8_t>(-128));
        for (std::size_t r0 = 0; r0 < NR; r0 += 4) {
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (std::size_t b = 0; b < nb; ++b) {
                const std::uint8_t* bp = b_panel + b * blk_bytes;
                if constexpr (PREFETCH_BYTES > 0) {
                    if (b + 1 < nb) simd::prefetch_t0(bp + blk_bytes);
                }
                const float* scales = reinterpret_cast<const float*>(bp);
                const std::uint8_t* qs = bp + NR * sizeof(float);
                int32x4_t iacc = vdupq_n_s32(0);
                const std::int32_t* aq32 = reinterpret_cast<const std::int32_t*>(a_q8[b].qs);
                for (int q = 0; q < 8; ++q) {
                    const std::uint8_t* wptr = qs + q * (NR * 4) + r0 * 4;
#    if defined(__ARM_FEATURE_MATMUL_INT8)
                    uint8x16_t wu8 = vld1q_u8(wptr);
                    int8x16_t  as8 = vreinterpretq_s8_s32(vdupq_n_s32(aq32[q]));
                    iacc = vusdotq_s32(iacc, wu8, as8);
#    else
                    int8x16_t ws8 = veorq_s8(vreinterpretq_s8_u8(vld1q_u8(wptr)), xor80);
                    int8x16_t as8 = vreinterpretq_s8_s32(vdupq_n_s32(aq32[q]));
                    iacc = vdotq_s32(iacc, ws8, as8);
#    endif
                }
                float32x4_t dw = vld1q_f32(scales + r0);
                float32x4_t term = vmulq_n_f32(vcvtq_f32_s32(iacc), a_q8[b].d);
#    if defined(__ARM_FEATURE_MATMUL_INT8)
                term = vsubq_f32(term, vdupq_n_f32(a_q8[b].d_sum128));
#    endif
                acc = vfmaq_f32(acc, dw, term);
            }
            if (bias) acc = vaddq_f32(acc, vld1q_f32(bias + r0));
            vst1q_f32(out + r0, acc);
        }
        return;
    }
#  endif
#endif

    gemv_q8_vnni4_scalar<NR>(out, a_q8, b_panel, nb, bias);
}

// Default L1d K-tile (in 32-element blocks) for VNNI-4 panels when no probed `kb_blocks` is given.
inline constexpr std::size_t kDefaultQ8Vnni4KbBlocks = 48; // ~27.6 KB of a 16-wide Q8 panel (48 KB L1d)
inline constexpr std::size_t kDefaultQ4Vnni4KbBlocks = 64; // ~24 KB of a 16-wide Q4 panel

template <std::size_t NR, std::size_t PREFETCH_BYTES = cfg::kPrefetchBytes>
inline void gemm_q8_vnni4_panel(
    float* __restrict c_panel, std::size_t ldc,
    const VnniActBlockQ8* __restrict a_q8,
    const std::uint8_t* __restrict b_panel,
    std::size_t M, std::size_t valid_n, std::size_t nb,
    const float* __restrict bias,
    std::size_t kb_blocks = 0) noexcept
{
    const std::size_t blk_bytes = q8_vnni4_block_bytes(NR);
    (void)blk_bytes;
    std::size_t m = 0;

#if defined(__AVX512VNNI__)
    if constexpr (NR == 16) {
        const __m512 vbias = (bias && valid_n == 16) ? _mm512_loadu_ps(bias) : _mm512_setzero_ps();

        // L1d-resident K-tiling for wide K (e.g. Gemma 3 FFN K=6912 where b_panel > 48KB L1d):
        // keeps 48 blocks (~27.6KB) of b_panel hot in L1d across all MR=12 / MR=4 M-sweeps.
        const std::size_t kKb = kb_blocks > 0 ? kb_blocks : kDefaultQ8Vnni4KbBlocks;
        if (nb > 80 && nb > kKb && M >= 16 && valid_n == 16) {
            const std::size_t m_bulk = (M / 4) * 4;
            for (std::size_t b0 = 0; b0 < nb; b0 += kKb) {
                const std::size_t b1 = std::min(nb, b0 + kKb);
                const bool first_k = (b0 == 0);
                const bool last_k  = (b1 == nb);
                std::size_t mk = 0;
                for (; mk + 12 <= m_bulk; mk += 12) {
                    __m512 acc0  = first_k ? _mm512_setzero_ps() : _mm512_loadu_ps(c_panel + (mk +  0) * ldc);
                    __m512 acc1  = first_k ? _mm512_setzero_ps() : _mm512_loadu_ps(c_panel + (mk +  1) * ldc);
                    __m512 acc2  = first_k ? _mm512_setzero_ps() : _mm512_loadu_ps(c_panel + (mk +  2) * ldc);
                    __m512 acc3  = first_k ? _mm512_setzero_ps() : _mm512_loadu_ps(c_panel + (mk +  3) * ldc);
                    __m512 acc4  = first_k ? _mm512_setzero_ps() : _mm512_loadu_ps(c_panel + (mk +  4) * ldc);
                    __m512 acc5  = first_k ? _mm512_setzero_ps() : _mm512_loadu_ps(c_panel + (mk +  5) * ldc);
                    __m512 acc6  = first_k ? _mm512_setzero_ps() : _mm512_loadu_ps(c_panel + (mk +  6) * ldc);
                    __m512 acc7  = first_k ? _mm512_setzero_ps() : _mm512_loadu_ps(c_panel + (mk +  7) * ldc);
                    __m512 acc8  = first_k ? _mm512_setzero_ps() : _mm512_loadu_ps(c_panel + (mk +  8) * ldc);
                    __m512 acc9  = first_k ? _mm512_setzero_ps() : _mm512_loadu_ps(c_panel + (mk +  9) * ldc);
                    __m512 acc10 = first_k ? _mm512_setzero_ps() : _mm512_loadu_ps(c_panel + (mk + 10) * ldc);
                    __m512 acc11 = first_k ? _mm512_setzero_ps() : _mm512_loadu_ps(c_panel + (mk + 11) * ldc);
                    const VnniActBlockQ8* a0  = a_q8 + (mk +  0) * nb; const VnniActBlockQ8* a1  = a_q8 + (mk +  1) * nb;
                    const VnniActBlockQ8* a2  = a_q8 + (mk +  2) * nb; const VnniActBlockQ8* a3  = a_q8 + (mk +  3) * nb;
                    const VnniActBlockQ8* a4  = a_q8 + (mk +  4) * nb; const VnniActBlockQ8* a5  = a_q8 + (mk +  5) * nb;
                    const VnniActBlockQ8* a6  = a_q8 + (mk +  6) * nb; const VnniActBlockQ8* a7  = a_q8 + (mk +  7) * nb;
                    const VnniActBlockQ8* a8  = a_q8 + (mk +  8) * nb; const VnniActBlockQ8* a9  = a_q8 + (mk +  9) * nb;
                    const VnniActBlockQ8* a10 = a_q8 + (mk + 10) * nb; const VnniActBlockQ8* a11 = a_q8 + (mk + 11) * nb;

                    for (std::size_t b = b0; b < b1; ++b) {
                        const std::uint8_t* bp = b_panel + b * blk_bytes;
                        if constexpr (PREFETCH_BYTES > 0) {
                            if (b + 2 < b1) simd::prefetch_t0(bp + 2 * blk_bytes);
                        }
                        const float* scales = reinterpret_cast<const float*>(bp);
                        const std::uint8_t* qs = bp + 16 * sizeof(float);
                        const std::int32_t* q0  = reinterpret_cast<const std::int32_t*>(a0[b].qs);
                        const std::int32_t* q1  = reinterpret_cast<const std::int32_t*>(a1[b].qs);
                        const std::int32_t* q2  = reinterpret_cast<const std::int32_t*>(a2[b].qs);
                        const std::int32_t* q3  = reinterpret_cast<const std::int32_t*>(a3[b].qs);
                        const std::int32_t* q4  = reinterpret_cast<const std::int32_t*>(a4[b].qs);
                        const std::int32_t* q5  = reinterpret_cast<const std::int32_t*>(a5[b].qs);
                        const std::int32_t* q6  = reinterpret_cast<const std::int32_t*>(a6[b].qs);
                        const std::int32_t* q7  = reinterpret_cast<const std::int32_t*>(a7[b].qs);
                        const std::int32_t* q8  = reinterpret_cast<const std::int32_t*>(a8[b].qs);
                        const std::int32_t* q9  = reinterpret_cast<const std::int32_t*>(a9[b].qs);
                        const std::int32_t* q10 = reinterpret_cast<const std::int32_t*>(a10[b].qs);
                        const std::int32_t* q11 = reinterpret_cast<const std::int32_t*>(a11[b].qs);

                        __m512i i0  = _mm512_setzero_si512(), i1  = _mm512_setzero_si512(), i2  = _mm512_setzero_si512();
                        __m512i i3  = _mm512_setzero_si512(), i4  = _mm512_setzero_si512(), i5  = _mm512_setzero_si512();
                        __m512i i6  = _mm512_setzero_si512(), i7  = _mm512_setzero_si512(), i8  = _mm512_setzero_si512();
                        __m512i i9  = _mm512_setzero_si512(), i10 = _mm512_setzero_si512(), i11 = _mm512_setzero_si512();
                        for (int q = 0; q < 8; ++q) {
                            __m512i w_u8 = _mm512_loadu_si512(qs + q * 64);
                            i0  = _mm512_dpbusd_epi32(i0,  w_u8, _mm512_set1_epi32(q0[q]));
                            i1  = _mm512_dpbusd_epi32(i1,  w_u8, _mm512_set1_epi32(q1[q]));
                            i2  = _mm512_dpbusd_epi32(i2,  w_u8, _mm512_set1_epi32(q2[q]));
                            i3  = _mm512_dpbusd_epi32(i3,  w_u8, _mm512_set1_epi32(q3[q]));
                            i4  = _mm512_dpbusd_epi32(i4,  w_u8, _mm512_set1_epi32(q4[q]));
                            i5  = _mm512_dpbusd_epi32(i5,  w_u8, _mm512_set1_epi32(q5[q]));
                            i6  = _mm512_dpbusd_epi32(i6,  w_u8, _mm512_set1_epi32(q6[q]));
                            i7  = _mm512_dpbusd_epi32(i7,  w_u8, _mm512_set1_epi32(q7[q]));
                            i8  = _mm512_dpbusd_epi32(i8,  w_u8, _mm512_set1_epi32(q8[q]));
                            i9  = _mm512_dpbusd_epi32(i9,  w_u8, _mm512_set1_epi32(q9[q]));
                            i10 = _mm512_dpbusd_epi32(i10, w_u8, _mm512_set1_epi32(q10[q]));
                            i11 = _mm512_dpbusd_epi32(i11, w_u8, _mm512_set1_epi32(q11[q]));
                        }
                        __m512 dw = _mm512_loadu_ps(scales);
                        acc0  = _mm512_fmadd_ps(dw, _mm512_fmsub_ps(_mm512_cvtepi32_ps(i0), _mm512_set1_ps(a0[b].d), _mm512_set1_ps(a0[b].d_sum128)),  acc0);
                        acc1  = _mm512_fmadd_ps(dw, _mm512_fmsub_ps(_mm512_cvtepi32_ps(i1), _mm512_set1_ps(a1[b].d), _mm512_set1_ps(a1[b].d_sum128)),  acc1);
                        acc2  = _mm512_fmadd_ps(dw, _mm512_fmsub_ps(_mm512_cvtepi32_ps(i2), _mm512_set1_ps(a2[b].d), _mm512_set1_ps(a2[b].d_sum128)),  acc2);
                        acc3  = _mm512_fmadd_ps(dw, _mm512_fmsub_ps(_mm512_cvtepi32_ps(i3), _mm512_set1_ps(a3[b].d), _mm512_set1_ps(a3[b].d_sum128)),  acc3);
                        acc4  = _mm512_fmadd_ps(dw, _mm512_fmsub_ps(_mm512_cvtepi32_ps(i4), _mm512_set1_ps(a4[b].d), _mm512_set1_ps(a4[b].d_sum128)),  acc4);
                        acc5  = _mm512_fmadd_ps(dw, _mm512_fmsub_ps(_mm512_cvtepi32_ps(i5), _mm512_set1_ps(a5[b].d), _mm512_set1_ps(a5[b].d_sum128)),  acc5);
                        acc6  = _mm512_fmadd_ps(dw, _mm512_fmsub_ps(_mm512_cvtepi32_ps(i6), _mm512_set1_ps(a6[b].d), _mm512_set1_ps(a6[b].d_sum128)),  acc6);
                        acc7  = _mm512_fmadd_ps(dw, _mm512_fmsub_ps(_mm512_cvtepi32_ps(i7), _mm512_set1_ps(a7[b].d), _mm512_set1_ps(a7[b].d_sum128)),  acc7);
                        acc8  = _mm512_fmadd_ps(dw, _mm512_fmsub_ps(_mm512_cvtepi32_ps(i8), _mm512_set1_ps(a8[b].d), _mm512_set1_ps(a8[b].d_sum128)),  acc8);
                        acc9  = _mm512_fmadd_ps(dw, _mm512_fmsub_ps(_mm512_cvtepi32_ps(i9), _mm512_set1_ps(a9[b].d), _mm512_set1_ps(a9[b].d_sum128)),  acc9);
                        acc10 = _mm512_fmadd_ps(dw, _mm512_fmsub_ps(_mm512_cvtepi32_ps(i10), _mm512_set1_ps(a10[b].d), _mm512_set1_ps(a10[b].d_sum128)), acc10);
                        acc11 = _mm512_fmadd_ps(dw, _mm512_fmsub_ps(_mm512_cvtepi32_ps(i11), _mm512_set1_ps(a11[b].d), _mm512_set1_ps(a11[b].d_sum128)), acc11);
                    }
                    if (last_k && bias) {
                        acc0  = _mm512_add_ps(acc0,  vbias); acc1  = _mm512_add_ps(acc1,  vbias); acc2  = _mm512_add_ps(acc2,  vbias);
                        acc3  = _mm512_add_ps(acc3,  vbias); acc4  = _mm512_add_ps(acc4,  vbias); acc5  = _mm512_add_ps(acc5,  vbias);
                        acc6  = _mm512_add_ps(acc6,  vbias); acc7  = _mm512_add_ps(acc7,  vbias); acc8  = _mm512_add_ps(acc8,  vbias);
                        acc9  = _mm512_add_ps(acc9,  vbias); acc10 = _mm512_add_ps(acc10, vbias); acc11 = _mm512_add_ps(acc11, vbias);
                    }
                    _mm512_storeu_ps(c_panel + (mk +  0) * ldc, acc0);  _mm512_storeu_ps(c_panel + (mk +  1) * ldc, acc1);
                    _mm512_storeu_ps(c_panel + (mk +  2) * ldc, acc2);  _mm512_storeu_ps(c_panel + (mk +  3) * ldc, acc3);
                    _mm512_storeu_ps(c_panel + (mk +  4) * ldc, acc4);  _mm512_storeu_ps(c_panel + (mk +  5) * ldc, acc5);
                    _mm512_storeu_ps(c_panel + (mk +  6) * ldc, acc6);  _mm512_storeu_ps(c_panel + (mk +  7) * ldc, acc7);
                    _mm512_storeu_ps(c_panel + (mk +  8) * ldc, acc8);  _mm512_storeu_ps(c_panel + (mk +  9) * ldc, acc9);
                    _mm512_storeu_ps(c_panel + (mk + 10) * ldc, acc10); _mm512_storeu_ps(c_panel + (mk + 11) * ldc, acc11);
                }
                for (; mk + 4 <= m_bulk; mk += 4) {
                    __m512 acc0 = first_k ? _mm512_setzero_ps() : _mm512_loadu_ps(c_panel + (mk + 0) * ldc);
                    __m512 acc1 = first_k ? _mm512_setzero_ps() : _mm512_loadu_ps(c_panel + (mk + 1) * ldc);
                    __m512 acc2 = first_k ? _mm512_setzero_ps() : _mm512_loadu_ps(c_panel + (mk + 2) * ldc);
                    __m512 acc3 = first_k ? _mm512_setzero_ps() : _mm512_loadu_ps(c_panel + (mk + 3) * ldc);
                    const VnniActBlockQ8* a0 = a_q8 + (mk + 0) * nb; const VnniActBlockQ8* a1 = a_q8 + (mk + 1) * nb;
                    const VnniActBlockQ8* a2 = a_q8 + (mk + 2) * nb; const VnniActBlockQ8* a3 = a_q8 + (mk + 3) * nb;
                    for (std::size_t b = b0; b < b1; ++b) {
                        const std::uint8_t* bp = b_panel + b * blk_bytes;
                        const float* scales = reinterpret_cast<const float*>(bp);
                        const std::uint8_t* qs = bp + 16 * sizeof(float);
                        const std::int32_t* q0 = reinterpret_cast<const std::int32_t*>(a0[b].qs);
                        const std::int32_t* q1 = reinterpret_cast<const std::int32_t*>(a1[b].qs);
                        const std::int32_t* q2 = reinterpret_cast<const std::int32_t*>(a2[b].qs);
                        const std::int32_t* q3 = reinterpret_cast<const std::int32_t*>(a3[b].qs);
                        __m512i i0 = _mm512_setzero_si512(), i1 = _mm512_setzero_si512();
                        __m512i i2 = _mm512_setzero_si512(), i3 = _mm512_setzero_si512();
                        for (int q = 0; q < 8; ++q) {
                            __m512i w_u8 = _mm512_loadu_si512(qs + q * 64);
                            i0 = _mm512_dpbusd_epi32(i0, w_u8, _mm512_set1_epi32(q0[q]));
                            i1 = _mm512_dpbusd_epi32(i1, w_u8, _mm512_set1_epi32(q1[q]));
                            i2 = _mm512_dpbusd_epi32(i2, w_u8, _mm512_set1_epi32(q2[q]));
                            i3 = _mm512_dpbusd_epi32(i3, w_u8, _mm512_set1_epi32(q3[q]));
                        }
                        __m512 dw = _mm512_loadu_ps(scales);
                        acc0 = _mm512_fmadd_ps(dw, _mm512_fmsub_ps(_mm512_cvtepi32_ps(i0), _mm512_set1_ps(a0[b].d), _mm512_set1_ps(a0[b].d_sum128)), acc0);
                        acc1 = _mm512_fmadd_ps(dw, _mm512_fmsub_ps(_mm512_cvtepi32_ps(i1), _mm512_set1_ps(a1[b].d), _mm512_set1_ps(a1[b].d_sum128)), acc1);
                        acc2 = _mm512_fmadd_ps(dw, _mm512_fmsub_ps(_mm512_cvtepi32_ps(i2), _mm512_set1_ps(a2[b].d), _mm512_set1_ps(a2[b].d_sum128)), acc2);
                        acc3 = _mm512_fmadd_ps(dw, _mm512_fmsub_ps(_mm512_cvtepi32_ps(i3), _mm512_set1_ps(a3[b].d), _mm512_set1_ps(a3[b].d_sum128)), acc3);
                    }
                    if (last_k && bias) {
                        acc0 = _mm512_add_ps(acc0, vbias); acc1 = _mm512_add_ps(acc1, vbias);
                        acc2 = _mm512_add_ps(acc2, vbias); acc3 = _mm512_add_ps(acc3, vbias);
                    }
                    _mm512_storeu_ps(c_panel + (mk + 0) * ldc, acc0); _mm512_storeu_ps(c_panel + (mk + 1) * ldc, acc1);
                    _mm512_storeu_ps(c_panel + (mk + 2) * ldc, acc2); _mm512_storeu_ps(c_panel + (mk + 3) * ldc, acc3);
                }
            }
            m = m_bulk;
        }

        for (; m + 12 <= M; m += 12) {
            __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps(), acc2  = _mm512_setzero_ps();
            __m512 acc3 = _mm512_setzero_ps(), acc4 = _mm512_setzero_ps(), acc5  = _mm512_setzero_ps();
            __m512 acc6 = _mm512_setzero_ps(), acc7 = _mm512_setzero_ps(), acc8  = _mm512_setzero_ps();
            __m512 acc9 = _mm512_setzero_ps(), acc10 = _mm512_setzero_ps(), acc11 = _mm512_setzero_ps();
            const VnniActBlockQ8* a0  = a_q8 + (m +  0) * nb; const VnniActBlockQ8* a1  = a_q8 + (m +  1) * nb;
            const VnniActBlockQ8* a2  = a_q8 + (m +  2) * nb; const VnniActBlockQ8* a3  = a_q8 + (m +  3) * nb;
            const VnniActBlockQ8* a4  = a_q8 + (m +  4) * nb; const VnniActBlockQ8* a5  = a_q8 + (m +  5) * nb;
            const VnniActBlockQ8* a6  = a_q8 + (m +  6) * nb; const VnniActBlockQ8* a7  = a_q8 + (m +  7) * nb;
            const VnniActBlockQ8* a8  = a_q8 + (m +  8) * nb; const VnniActBlockQ8* a9  = a_q8 + (m +  9) * nb;
            const VnniActBlockQ8* a10 = a_q8 + (m + 10) * nb; const VnniActBlockQ8* a11 = a_q8 + (m + 11) * nb;

            for (std::size_t b = 0; b < nb; ++b) {
                const std::uint8_t* bp = b_panel + b * blk_bytes;
                if constexpr (PREFETCH_BYTES > 0) {
                    if (b + 2 < nb) simd::prefetch_t0(bp + 2 * blk_bytes);
                }
                const float* scales = reinterpret_cast<const float*>(bp);
                const std::uint8_t* qs = bp + 16 * sizeof(float);
                const std::int32_t* q0  = reinterpret_cast<const std::int32_t*>(a0[b].qs);
                const std::int32_t* q1  = reinterpret_cast<const std::int32_t*>(a1[b].qs);
                const std::int32_t* q2  = reinterpret_cast<const std::int32_t*>(a2[b].qs);
                const std::int32_t* q3  = reinterpret_cast<const std::int32_t*>(a3[b].qs);
                const std::int32_t* q4  = reinterpret_cast<const std::int32_t*>(a4[b].qs);
                const std::int32_t* q5  = reinterpret_cast<const std::int32_t*>(a5[b].qs);
                const std::int32_t* q6  = reinterpret_cast<const std::int32_t*>(a6[b].qs);
                const std::int32_t* q7  = reinterpret_cast<const std::int32_t*>(a7[b].qs);
                const std::int32_t* q8  = reinterpret_cast<const std::int32_t*>(a8[b].qs);
                const std::int32_t* q9  = reinterpret_cast<const std::int32_t*>(a9[b].qs);
                const std::int32_t* q10 = reinterpret_cast<const std::int32_t*>(a10[b].qs);
                const std::int32_t* q11 = reinterpret_cast<const std::int32_t*>(a11[b].qs);

                __m512i i0  = _mm512_setzero_si512(), i1  = _mm512_setzero_si512(), i2  = _mm512_setzero_si512();
                __m512i i3  = _mm512_setzero_si512(), i4  = _mm512_setzero_si512(), i5  = _mm512_setzero_si512();
                __m512i i6  = _mm512_setzero_si512(), i7  = _mm512_setzero_si512(), i8  = _mm512_setzero_si512();
                __m512i i9  = _mm512_setzero_si512(), i10 = _mm512_setzero_si512(), i11 = _mm512_setzero_si512();
                for (int q = 0; q < 8; ++q) {
                    __m512i w_u8 = _mm512_loadu_si512(qs + q * 64);
                    i0  = _mm512_dpbusd_epi32(i0,  w_u8, _mm512_set1_epi32(q0[q]));
                    i1  = _mm512_dpbusd_epi32(i1,  w_u8, _mm512_set1_epi32(q1[q]));
                    i2  = _mm512_dpbusd_epi32(i2,  w_u8, _mm512_set1_epi32(q2[q]));
                    i3  = _mm512_dpbusd_epi32(i3,  w_u8, _mm512_set1_epi32(q3[q]));
                    i4  = _mm512_dpbusd_epi32(i4,  w_u8, _mm512_set1_epi32(q4[q]));
                    i5  = _mm512_dpbusd_epi32(i5,  w_u8, _mm512_set1_epi32(q5[q]));
                    i6  = _mm512_dpbusd_epi32(i6,  w_u8, _mm512_set1_epi32(q6[q]));
                    i7  = _mm512_dpbusd_epi32(i7,  w_u8, _mm512_set1_epi32(q7[q]));
                    i8  = _mm512_dpbusd_epi32(i8,  w_u8, _mm512_set1_epi32(q8[q]));
                    i9  = _mm512_dpbusd_epi32(i9,  w_u8, _mm512_set1_epi32(q9[q]));
                    i10 = _mm512_dpbusd_epi32(i10, w_u8, _mm512_set1_epi32(q10[q]));
                    i11 = _mm512_dpbusd_epi32(i11, w_u8, _mm512_set1_epi32(q11[q]));
                }
                __m512 dw = _mm512_loadu_ps(scales);
                acc0  = _mm512_fmadd_ps(dw, _mm512_fmsub_ps(_mm512_cvtepi32_ps(i0), _mm512_set1_ps(a0[b].d), _mm512_set1_ps(a0[b].d_sum128)),  acc0);
                acc1  = _mm512_fmadd_ps(dw, _mm512_fmsub_ps(_mm512_cvtepi32_ps(i1), _mm512_set1_ps(a1[b].d), _mm512_set1_ps(a1[b].d_sum128)),  acc1);
                acc2  = _mm512_fmadd_ps(dw, _mm512_fmsub_ps(_mm512_cvtepi32_ps(i2), _mm512_set1_ps(a2[b].d), _mm512_set1_ps(a2[b].d_sum128)),  acc2);
                acc3  = _mm512_fmadd_ps(dw, _mm512_fmsub_ps(_mm512_cvtepi32_ps(i3), _mm512_set1_ps(a3[b].d), _mm512_set1_ps(a3[b].d_sum128)),  acc3);
                acc4  = _mm512_fmadd_ps(dw, _mm512_fmsub_ps(_mm512_cvtepi32_ps(i4), _mm512_set1_ps(a4[b].d), _mm512_set1_ps(a4[b].d_sum128)),  acc4);
                acc5  = _mm512_fmadd_ps(dw, _mm512_fmsub_ps(_mm512_cvtepi32_ps(i5), _mm512_set1_ps(a5[b].d), _mm512_set1_ps(a5[b].d_sum128)),  acc5);
                acc6  = _mm512_fmadd_ps(dw, _mm512_fmsub_ps(_mm512_cvtepi32_ps(i6), _mm512_set1_ps(a6[b].d), _mm512_set1_ps(a6[b].d_sum128)),  acc6);
                acc7  = _mm512_fmadd_ps(dw, _mm512_fmsub_ps(_mm512_cvtepi32_ps(i7), _mm512_set1_ps(a7[b].d), _mm512_set1_ps(a7[b].d_sum128)),  acc7);
                acc8  = _mm512_fmadd_ps(dw, _mm512_fmsub_ps(_mm512_cvtepi32_ps(i8), _mm512_set1_ps(a8[b].d), _mm512_set1_ps(a8[b].d_sum128)),  acc8);
                acc9  = _mm512_fmadd_ps(dw, _mm512_fmsub_ps(_mm512_cvtepi32_ps(i9), _mm512_set1_ps(a9[b].d), _mm512_set1_ps(a9[b].d_sum128)),  acc9);
                acc10 = _mm512_fmadd_ps(dw, _mm512_fmsub_ps(_mm512_cvtepi32_ps(i10), _mm512_set1_ps(a10[b].d), _mm512_set1_ps(a10[b].d_sum128)), acc10);
                acc11 = _mm512_fmadd_ps(dw, _mm512_fmsub_ps(_mm512_cvtepi32_ps(i11), _mm512_set1_ps(a11[b].d), _mm512_set1_ps(a11[b].d_sum128)), acc11);
            }
            if (valid_n == 16) {
                if (bias) {
                    acc0  = _mm512_add_ps(acc0,  vbias); acc1  = _mm512_add_ps(acc1,  vbias); acc2  = _mm512_add_ps(acc2,  vbias);
                    acc3  = _mm512_add_ps(acc3,  vbias); acc4  = _mm512_add_ps(acc4,  vbias); acc5  = _mm512_add_ps(acc5,  vbias);
                    acc6  = _mm512_add_ps(acc6,  vbias); acc7  = _mm512_add_ps(acc7,  vbias); acc8  = _mm512_add_ps(acc8,  vbias);
                    acc9  = _mm512_add_ps(acc9,  vbias); acc10 = _mm512_add_ps(acc10, vbias); acc11 = _mm512_add_ps(acc11, vbias);
                }
                _mm512_storeu_ps(c_panel + (m +  0) * ldc, acc0);  _mm512_storeu_ps(c_panel + (m +  1) * ldc, acc1);
                _mm512_storeu_ps(c_panel + (m +  2) * ldc, acc2);  _mm512_storeu_ps(c_panel + (m +  3) * ldc, acc3);
                _mm512_storeu_ps(c_panel + (m +  4) * ldc, acc4);  _mm512_storeu_ps(c_panel + (m +  5) * ldc, acc5);
                _mm512_storeu_ps(c_panel + (m +  6) * ldc, acc6);  _mm512_storeu_ps(c_panel + (m +  7) * ldc, acc7);
                _mm512_storeu_ps(c_panel + (m +  8) * ldc, acc8);  _mm512_storeu_ps(c_panel + (m +  9) * ldc, acc9);
                _mm512_storeu_ps(c_panel + (m + 10) * ldc, acc10); _mm512_storeu_ps(c_panel + (m + 11) * ldc, acc11);
            } else {
                alignas(64) float tmp[12][16];
                _mm512_store_ps(tmp[ 0], acc0);  _mm512_store_ps(tmp[ 1], acc1);  _mm512_store_ps(tmp[ 2], acc2);
                _mm512_store_ps(tmp[ 3], acc3);  _mm512_store_ps(tmp[ 4], acc4);  _mm512_store_ps(tmp[ 5], acc5);
                _mm512_store_ps(tmp[ 6], acc6);  _mm512_store_ps(tmp[ 7], acc7);  _mm512_store_ps(tmp[ 8], acc8);
                _mm512_store_ps(tmp[ 9], acc9);  _mm512_store_ps(tmp[10], acc10); _mm512_store_ps(tmp[11], acc11);
                for (std::size_t i = 0; i < 12; ++i) {
                    float* crow = c_panel + (m + i) * ldc;
                    for (std::size_t r = 0; r < valid_n; ++r) crow[r] = tmp[i][r] + (bias ? bias[r] : 0.0f);
                }
            }
        }
        for (; m + 8 <= M; m += 8) {
            __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
            __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
            __m512 acc4 = _mm512_setzero_ps(), acc5 = _mm512_setzero_ps();
            __m512 acc6 = _mm512_setzero_ps(), acc7 = _mm512_setzero_ps();
            const VnniActBlockQ8* a0 = a_q8 + (m + 0) * nb;
            const VnniActBlockQ8* a1 = a_q8 + (m + 1) * nb;
            const VnniActBlockQ8* a2 = a_q8 + (m + 2) * nb;
            const VnniActBlockQ8* a3 = a_q8 + (m + 3) * nb;
            const VnniActBlockQ8* a4 = a_q8 + (m + 4) * nb;
            const VnniActBlockQ8* a5 = a_q8 + (m + 5) * nb;
            const VnniActBlockQ8* a6 = a_q8 + (m + 6) * nb;
            const VnniActBlockQ8* a7 = a_q8 + (m + 7) * nb;

            for (std::size_t b = 0; b < nb; ++b) {
                const std::uint8_t* bp = b_panel + b * blk_bytes;
                if constexpr (PREFETCH_BYTES > 0) {
                    if (b + 2 < nb) simd::prefetch_t0(bp + 2 * blk_bytes);
                }
                const float* scales = reinterpret_cast<const float*>(bp);
                const std::uint8_t* qs = bp + 16 * sizeof(float);
                const std::int32_t* q0 = reinterpret_cast<const std::int32_t*>(a0[b].qs);
                const std::int32_t* q1 = reinterpret_cast<const std::int32_t*>(a1[b].qs);
                const std::int32_t* q2 = reinterpret_cast<const std::int32_t*>(a2[b].qs);
                const std::int32_t* q3 = reinterpret_cast<const std::int32_t*>(a3[b].qs);
                const std::int32_t* q4 = reinterpret_cast<const std::int32_t*>(a4[b].qs);
                const std::int32_t* q5 = reinterpret_cast<const std::int32_t*>(a5[b].qs);
                const std::int32_t* q6 = reinterpret_cast<const std::int32_t*>(a6[b].qs);
                const std::int32_t* q7 = reinterpret_cast<const std::int32_t*>(a7[b].qs);

                __m512i i0 = _mm512_setzero_si512(), i1 = _mm512_setzero_si512();
                __m512i i2 = _mm512_setzero_si512(), i3 = _mm512_setzero_si512();
                __m512i i4 = _mm512_setzero_si512(), i5 = _mm512_setzero_si512();
                __m512i i6 = _mm512_setzero_si512(), i7 = _mm512_setzero_si512();
                for (int q = 0; q < 8; ++q) {
                    __m512i w_u8 = _mm512_loadu_si512(qs + q * 64);
                    i0 = _mm512_dpbusd_epi32(i0, w_u8, _mm512_set1_epi32(q0[q]));
                    i1 = _mm512_dpbusd_epi32(i1, w_u8, _mm512_set1_epi32(q1[q]));
                    i2 = _mm512_dpbusd_epi32(i2, w_u8, _mm512_set1_epi32(q2[q]));
                    i3 = _mm512_dpbusd_epi32(i3, w_u8, _mm512_set1_epi32(q3[q]));
                    i4 = _mm512_dpbusd_epi32(i4, w_u8, _mm512_set1_epi32(q4[q]));
                    i5 = _mm512_dpbusd_epi32(i5, w_u8, _mm512_set1_epi32(q5[q]));
                    i6 = _mm512_dpbusd_epi32(i6, w_u8, _mm512_set1_epi32(q6[q]));
                    i7 = _mm512_dpbusd_epi32(i7, w_u8, _mm512_set1_epi32(q7[q]));
                }
                __m512 dw = _mm512_loadu_ps(scales);
                acc0 = _mm512_fmadd_ps(dw, _mm512_fmsub_ps(_mm512_cvtepi32_ps(i0), _mm512_set1_ps(a0[b].d), _mm512_set1_ps(a0[b].d_sum128)), acc0);
                acc1 = _mm512_fmadd_ps(dw, _mm512_fmsub_ps(_mm512_cvtepi32_ps(i1), _mm512_set1_ps(a1[b].d), _mm512_set1_ps(a1[b].d_sum128)), acc1);
                acc2 = _mm512_fmadd_ps(dw, _mm512_fmsub_ps(_mm512_cvtepi32_ps(i2), _mm512_set1_ps(a2[b].d), _mm512_set1_ps(a2[b].d_sum128)), acc2);
                acc3 = _mm512_fmadd_ps(dw, _mm512_fmsub_ps(_mm512_cvtepi32_ps(i3), _mm512_set1_ps(a3[b].d), _mm512_set1_ps(a3[b].d_sum128)), acc3);
                acc4 = _mm512_fmadd_ps(dw, _mm512_fmsub_ps(_mm512_cvtepi32_ps(i4), _mm512_set1_ps(a4[b].d), _mm512_set1_ps(a4[b].d_sum128)), acc4);
                acc5 = _mm512_fmadd_ps(dw, _mm512_fmsub_ps(_mm512_cvtepi32_ps(i5), _mm512_set1_ps(a5[b].d), _mm512_set1_ps(a5[b].d_sum128)), acc5);
                acc6 = _mm512_fmadd_ps(dw, _mm512_fmsub_ps(_mm512_cvtepi32_ps(i6), _mm512_set1_ps(a6[b].d), _mm512_set1_ps(a6[b].d_sum128)), acc6);
                acc7 = _mm512_fmadd_ps(dw, _mm512_fmsub_ps(_mm512_cvtepi32_ps(i7), _mm512_set1_ps(a7[b].d), _mm512_set1_ps(a7[b].d_sum128)), acc7);
            }
            if (valid_n == 16) {
                if (bias) {
                    acc0 = _mm512_add_ps(acc0, vbias); acc1 = _mm512_add_ps(acc1, vbias);
                    acc2 = _mm512_add_ps(acc2, vbias); acc3 = _mm512_add_ps(acc3, vbias);
                    acc4 = _mm512_add_ps(acc4, vbias); acc5 = _mm512_add_ps(acc5, vbias);
                    acc6 = _mm512_add_ps(acc6, vbias); acc7 = _mm512_add_ps(acc7, vbias);
                }
                _mm512_storeu_ps(c_panel + (m + 0) * ldc, acc0); _mm512_storeu_ps(c_panel + (m + 1) * ldc, acc1);
                _mm512_storeu_ps(c_panel + (m + 2) * ldc, acc2); _mm512_storeu_ps(c_panel + (m + 3) * ldc, acc3);
                _mm512_storeu_ps(c_panel + (m + 4) * ldc, acc4); _mm512_storeu_ps(c_panel + (m + 5) * ldc, acc5);
                _mm512_storeu_ps(c_panel + (m + 6) * ldc, acc6); _mm512_storeu_ps(c_panel + (m + 7) * ldc, acc7);
            } else {
                alignas(64) float tmp[8][16];
                _mm512_store_ps(tmp[0], acc0); _mm512_store_ps(tmp[1], acc1);
                _mm512_store_ps(tmp[2], acc2); _mm512_store_ps(tmp[3], acc3);
                _mm512_store_ps(tmp[4], acc4); _mm512_store_ps(tmp[5], acc5);
                _mm512_store_ps(tmp[6], acc6); _mm512_store_ps(tmp[7], acc7);
                for (std::size_t i = 0; i < 8; ++i) {
                    float* crow = c_panel + (m + i) * ldc;
                    for (std::size_t r = 0; r < valid_n; ++r) crow[r] = tmp[i][r] + (bias ? bias[r] : 0.0f);
                }
            }
        }
        for (; m + 4 <= M; m += 4) {
            __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
            __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
            const VnniActBlockQ8* a0 = a_q8 + (m + 0) * nb;
            const VnniActBlockQ8* a1 = a_q8 + (m + 1) * nb;
            const VnniActBlockQ8* a2 = a_q8 + (m + 2) * nb;
            const VnniActBlockQ8* a3 = a_q8 + (m + 3) * nb;

            for (std::size_t b = 0; b < nb; ++b) {
                const std::uint8_t* bp = b_panel + b * blk_bytes;
                if constexpr (PREFETCH_BYTES > 0) {
                    if (b + 1 < nb) simd::prefetch_t0(bp + blk_bytes);
                }
                const float* scales = reinterpret_cast<const float*>(bp);
                const std::uint8_t* qs = bp + 16 * sizeof(float);
                const std::int32_t* q0 = reinterpret_cast<const std::int32_t*>(a0[b].qs);
                const std::int32_t* q1 = reinterpret_cast<const std::int32_t*>(a1[b].qs);
                const std::int32_t* q2 = reinterpret_cast<const std::int32_t*>(a2[b].qs);
                const std::int32_t* q3 = reinterpret_cast<const std::int32_t*>(a3[b].qs);

                __m512i i0 = _mm512_setzero_si512(), i1 = _mm512_setzero_si512();
                __m512i i2 = _mm512_setzero_si512(), i3 = _mm512_setzero_si512();
                for (int q = 0; q < 8; ++q) {
                    __m512i w_u8 = _mm512_loadu_si512(qs + q * 64);
                    i0 = _mm512_dpbusd_epi32(i0, w_u8, _mm512_set1_epi32(q0[q]));
                    i1 = _mm512_dpbusd_epi32(i1, w_u8, _mm512_set1_epi32(q1[q]));
                    i2 = _mm512_dpbusd_epi32(i2, w_u8, _mm512_set1_epi32(q2[q]));
                    i3 = _mm512_dpbusd_epi32(i3, w_u8, _mm512_set1_epi32(q3[q]));
                }
                __m512 dw = _mm512_loadu_ps(scales);
                acc0 = _mm512_fmadd_ps(dw, _mm512_fmsub_ps(_mm512_cvtepi32_ps(i0), _mm512_set1_ps(a0[b].d), _mm512_set1_ps(a0[b].d_sum128)), acc0);
                acc1 = _mm512_fmadd_ps(dw, _mm512_fmsub_ps(_mm512_cvtepi32_ps(i1), _mm512_set1_ps(a1[b].d), _mm512_set1_ps(a1[b].d_sum128)), acc1);
                acc2 = _mm512_fmadd_ps(dw, _mm512_fmsub_ps(_mm512_cvtepi32_ps(i2), _mm512_set1_ps(a2[b].d), _mm512_set1_ps(a2[b].d_sum128)), acc2);
                acc3 = _mm512_fmadd_ps(dw, _mm512_fmsub_ps(_mm512_cvtepi32_ps(i3), _mm512_set1_ps(a3[b].d), _mm512_set1_ps(a3[b].d_sum128)), acc3);
            }
            if (valid_n == 16) {
                if (bias) {
                    acc0 = _mm512_add_ps(acc0, vbias); acc1 = _mm512_add_ps(acc1, vbias);
                    acc2 = _mm512_add_ps(acc2, vbias); acc3 = _mm512_add_ps(acc3, vbias);
                }
                _mm512_storeu_ps(c_panel + (m + 0) * ldc, acc0); _mm512_storeu_ps(c_panel + (m + 1) * ldc, acc1);
                _mm512_storeu_ps(c_panel + (m + 2) * ldc, acc2); _mm512_storeu_ps(c_panel + (m + 3) * ldc, acc3);
            } else {
                alignas(64) float tmp[4][16];
                _mm512_store_ps(tmp[0], acc0); _mm512_store_ps(tmp[1], acc1);
                _mm512_store_ps(tmp[2], acc2); _mm512_store_ps(tmp[3], acc3);
                for (std::size_t i = 0; i < 4; ++i) {
                    float* crow = c_panel + (m + i) * ldc;
                    for (std::size_t r = 0; r < valid_n; ++r) crow[r] = tmp[i][r] + (bias ? bias[r] : 0.0f);
                }
            }
        }
    }
#endif

#if (defined(__AVX512VNNI__) && defined(__AVX512VL__)) || defined(__AVXVNNI__)
    if constexpr (NR == 8) {
        for (; m + 4 <= M; m += 4) {
            __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
            const VnniActBlockQ8* a0 = a_q8 + (m + 0) * nb;
            const VnniActBlockQ8* a1 = a_q8 + (m + 1) * nb;
            const VnniActBlockQ8* a2 = a_q8 + (m + 2) * nb;
            const VnniActBlockQ8* a3 = a_q8 + (m + 3) * nb;

            for (std::size_t b = 0; b < nb; ++b) {
                const std::uint8_t* bp = b_panel + b * blk_bytes;
                if constexpr (PREFETCH_BYTES > 0) {
                    if (b + 1 < nb) simd::prefetch_t0(bp + blk_bytes);
                }
                const float* scales = reinterpret_cast<const float*>(bp);
                const std::uint8_t* qs = bp + 8 * sizeof(float);
                const std::int32_t* q0 = reinterpret_cast<const std::int32_t*>(a0[b].qs);
                const std::int32_t* q1 = reinterpret_cast<const std::int32_t*>(a1[b].qs);
                const std::int32_t* q2 = reinterpret_cast<const std::int32_t*>(a2[b].qs);
                const std::int32_t* q3 = reinterpret_cast<const std::int32_t*>(a3[b].qs);

                __m256i i0 = _mm256_setzero_si256(), i1 = _mm256_setzero_si256();
                __m256i i2 = _mm256_setzero_si256(), i3 = _mm256_setzero_si256();
                for (int q = 0; q < 8; ++q) {
                    __m256i w_u8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + q * 32));
                    i0 = _mm256_dpbusd_epi32(i0, w_u8, _mm256_set1_epi32(q0[q]));
                    i1 = _mm256_dpbusd_epi32(i1, w_u8, _mm256_set1_epi32(q1[q]));
                    i2 = _mm256_dpbusd_epi32(i2, w_u8, _mm256_set1_epi32(q2[q]));
                    i3 = _mm256_dpbusd_epi32(i3, w_u8, _mm256_set1_epi32(q3[q]));
                }
                __m256 dw = _mm256_loadu_ps(scales);
                acc0 = _mm256_fmadd_ps(dw, _mm256_fmsub_ps(_mm256_cvtepi32_ps(i0), _mm256_set1_ps(a0[b].d), _mm256_set1_ps(a0[b].d_sum128)), acc0);
                acc1 = _mm256_fmadd_ps(dw, _mm256_fmsub_ps(_mm256_cvtepi32_ps(i1), _mm256_set1_ps(a1[b].d), _mm256_set1_ps(a1[b].d_sum128)), acc1);
                acc2 = _mm256_fmadd_ps(dw, _mm256_fmsub_ps(_mm256_cvtepi32_ps(i2), _mm256_set1_ps(a2[b].d), _mm256_set1_ps(a2[b].d_sum128)), acc2);
                acc3 = _mm256_fmadd_ps(dw, _mm256_fmsub_ps(_mm256_cvtepi32_ps(i3), _mm256_set1_ps(a3[b].d), _mm256_set1_ps(a3[b].d_sum128)), acc3);
            }
            alignas(32) float tmp[4][8];
            _mm256_store_ps(tmp[0], acc0); _mm256_store_ps(tmp[1], acc1);
            _mm256_store_ps(tmp[2], acc2); _mm256_store_ps(tmp[3], acc3);
            for (std::size_t i = 0; i < 4; ++i) {
                float* crow = c_panel + (m + i) * ldc;
                for (std::size_t r = 0; r < valid_n; ++r) crow[r] = tmp[i][r] + (bias ? bias[r] : 0.0f);
            }
        }
    }
#elif defined(__ARM_FEATURE_SVE)
    {
        const std::size_t vl = svcntw();
        const svint8_t xor80 = svdup_n_s8(static_cast<std::int8_t>(-128));
        for (; m + 4 <= M; m += 4) {
            const VnniActBlockQ8* a0 = a_q8 + (m + 0) * nb;
            const VnniActBlockQ8* a1 = a_q8 + (m + 1) * nb;
            const VnniActBlockQ8* a2 = a_q8 + (m + 2) * nb;
            const VnniActBlockQ8* a3 = a_q8 + (m + 3) * nb;
            for (std::size_t r0 = 0; r0 < valid_n; r0 += vl) {
                svbool_t pg32 = svwhilelt_b32(r0, valid_n);
                svbool_t pg8  = svwhilelt_b8(r0 * 4, valid_n * 4);
                svfloat32_t acc0 = svdup_n_f32(0.0f), acc1 = svdup_n_f32(0.0f);
                svfloat32_t acc2 = svdup_n_f32(0.0f), acc3 = svdup_n_f32(0.0f);
                for (std::size_t b = 0; b < nb; ++b) {
                    const std::uint8_t* bp = b_panel + b * blk_bytes;
                    const float* scales = reinterpret_cast<const float*>(bp);
                    const std::uint8_t* qs = bp + NR * sizeof(float);
                    const std::int32_t* q0 = reinterpret_cast<const std::int32_t*>(a0[b].qs);
                    const std::int32_t* q1 = reinterpret_cast<const std::int32_t*>(a1[b].qs);
                    const std::int32_t* q2 = reinterpret_cast<const std::int32_t*>(a2[b].qs);
                    const std::int32_t* q3 = reinterpret_cast<const std::int32_t*>(a3[b].qs);
                    svint32_t i0 = svdup_n_s32(0), i1 = svdup_n_s32(0);
                    svint32_t i2 = svdup_n_s32(0), i3 = svdup_n_s32(0);
                    for (int q = 0; q < 8; ++q) {
                        const std::uint8_t* wptr = qs + q * (NR * 4) + r0 * 4;
#  if defined(__ARM_FEATURE_SVE_MATMUL_INT8)
                        svuint8_t wu8 = svld1_u8(pg8, wptr);
                        i0 = svusdot_s32(i0, wu8, svreinterpret_s8_s32(svdup_n_s32(q0[q])));
                        i1 = svusdot_s32(i1, wu8, svreinterpret_s8_s32(svdup_n_s32(q1[q])));
                        i2 = svusdot_s32(i2, wu8, svreinterpret_s8_s32(svdup_n_s32(q2[q])));
                        i3 = svusdot_s32(i3, wu8, svreinterpret_s8_s32(svdup_n_s32(q3[q])));
#  else
                        svint8_t ws8 = sveor_s8_x(pg8, svreinterpret_s8_u8(svld1_u8(pg8, wptr)), xor80);
                        i0 = svdot_s32(i0, ws8, svreinterpret_s8_s32(svdup_n_s32(q0[q])));
                        i1 = svdot_s32(i1, ws8, svreinterpret_s8_s32(svdup_n_s32(q1[q])));
                        i2 = svdot_s32(i2, ws8, svreinterpret_s8_s32(svdup_n_s32(q2[q])));
                        i3 = svdot_s32(i3, ws8, svreinterpret_s8_s32(svdup_n_s32(q3[q])));
#  endif
                    }
                    svfloat32_t dw = svld1_f32(pg32, scales + r0);
                    svfloat32_t t0 = svmul_f32_x(pg32, svcvt_f32_s32_x(pg32, i0), svdup_n_f32(a0[b].d));
                    svfloat32_t t1 = svmul_f32_x(pg32, svcvt_f32_s32_x(pg32, i1), svdup_n_f32(a1[b].d));
                    svfloat32_t t2 = svmul_f32_x(pg32, svcvt_f32_s32_x(pg32, i2), svdup_n_f32(a2[b].d));
                    svfloat32_t t3 = svmul_f32_x(pg32, svcvt_f32_s32_x(pg32, i3), svdup_n_f32(a3[b].d));
#  if defined(__ARM_FEATURE_SVE_MATMUL_INT8)
                    t0 = svsub_f32_x(pg32, t0, svdup_n_f32(a0[b].d_sum128));
                    t1 = svsub_f32_x(pg32, t1, svdup_n_f32(a1[b].d_sum128));
                    t2 = svsub_f32_x(pg32, t2, svdup_n_f32(a2[b].d_sum128));
                    t3 = svsub_f32_x(pg32, t3, svdup_n_f32(a3[b].d_sum128));
#  endif
                    acc0 = svmla_f32_m(pg32, acc0, dw, t0); acc1 = svmla_f32_m(pg32, acc1, dw, t1);
                    acc2 = svmla_f32_m(pg32, acc2, dw, t2); acc3 = svmla_f32_m(pg32, acc3, dw, t3);
                }
                if (bias) {
                    svfloat32_t bv = svld1_f32(pg32, bias + r0);
                    acc0 = svadd_f32_m(pg32, acc0, bv); acc1 = svadd_f32_m(pg32, acc1, bv);
                    acc2 = svadd_f32_m(pg32, acc2, bv); acc3 = svadd_f32_m(pg32, acc3, bv);
                }
                svst1_f32(pg32, c_panel + (m + 0) * ldc + r0, acc0);
                svst1_f32(pg32, c_panel + (m + 1) * ldc + r0, acc1);
                svst1_f32(pg32, c_panel + (m + 2) * ldc + r0, acc2);
                svst1_f32(pg32, c_panel + (m + 3) * ldc + r0, acc3);
            }
        }
    }
#elif defined(__ARM_NEON) || defined(__aarch64__)
#  if defined(__ARM_FEATURE_MATMUL_INT8) || defined(__ARM_FEATURE_DOTPROD)
    {
        const int8x16_t xor80 = vdupq_n_s8(static_cast<std::int8_t>(-128));
        for (; m + 4 <= M; m += 4) {
            const VnniActBlockQ8* a0 = a_q8 + (m + 0) * nb;
            const VnniActBlockQ8* a1 = a_q8 + (m + 1) * nb;
            const VnniActBlockQ8* a2 = a_q8 + (m + 2) * nb;
            const VnniActBlockQ8* a3 = a_q8 + (m + 3) * nb;
            alignas(16) float tmp[4][16]{};
            for (std::size_t r0 = 0; r0 < NR; r0 += 4) {
                float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
                float32x4_t acc2 = vdupq_n_f32(0.0f), acc3 = vdupq_n_f32(0.0f);
                for (std::size_t b = 0; b < nb; ++b) {
                    const std::uint8_t* bp = b_panel + b * blk_bytes;
                    const float* scales = reinterpret_cast<const float*>(bp);
                    const std::uint8_t* qs = bp + NR * sizeof(float);
                    const std::int32_t* q0 = reinterpret_cast<const std::int32_t*>(a0[b].qs);
                    const std::int32_t* q1 = reinterpret_cast<const std::int32_t*>(a1[b].qs);
                    const std::int32_t* q2 = reinterpret_cast<const std::int32_t*>(a2[b].qs);
                    const std::int32_t* q3 = reinterpret_cast<const std::int32_t*>(a3[b].qs);
                    int32x4_t i0 = vdupq_n_s32(0), i1 = vdupq_n_s32(0);
                    int32x4_t i2 = vdupq_n_s32(0), i3 = vdupq_n_s32(0);
                    for (int q = 0; q < 8; ++q) {
                        const std::uint8_t* wptr = qs + q * (NR * 4) + r0 * 4;
#    if defined(__ARM_FEATURE_MATMUL_INT8)
                        uint8x16_t wu8 = vld1q_u8(wptr);
                        i0 = vusdotq_s32(i0, wu8, vreinterpretq_s8_s32(vdupq_n_s32(q0[q])));
                        i1 = vusdotq_s32(i1, wu8, vreinterpretq_s8_s32(vdupq_n_s32(q1[q])));
                        i2 = vusdotq_s32(i2, wu8, vreinterpretq_s8_s32(vdupq_n_s32(q2[q])));
                        i3 = vusdotq_s32(i3, wu8, vreinterpretq_s8_s32(vdupq_n_s32(q3[q])));
#    else
                        int8x16_t ws8 = veorq_s8(vreinterpretq_s8_u8(vld1q_u8(wptr)), xor80);
                        i0 = vdotq_s32(i0, ws8, vreinterpretq_s8_s32(vdupq_n_s32(q0[q])));
                        i1 = vdotq_s32(i1, ws8, vreinterpretq_s8_s32(vdupq_n_s32(q1[q])));
                        i2 = vdotq_s32(i2, ws8, vreinterpretq_s8_s32(vdupq_n_s32(q2[q])));
                        i3 = vdotq_s32(i3, ws8, vreinterpretq_s8_s32(vdupq_n_s32(q3[q])));
#    endif
                    }
                    float32x4_t dw = vld1q_f32(scales + r0);
                    float32x4_t t0 = vmulq_n_f32(vcvtq_f32_s32(i0), a0[b].d);
                    float32x4_t t1 = vmulq_n_f32(vcvtq_f32_s32(i1), a1[b].d);
                    float32x4_t t2 = vmulq_n_f32(vcvtq_f32_s32(i2), a2[b].d);
                    float32x4_t t3 = vmulq_n_f32(vcvtq_f32_s32(i3), a3[b].d);
#    if defined(__ARM_FEATURE_MATMUL_INT8)
                    t0 = vsubq_f32(t0, vdupq_n_f32(a0[b].d_sum128));
                    t1 = vsubq_f32(t1, vdupq_n_f32(a1[b].d_sum128));
                    t2 = vsubq_f32(t2, vdupq_n_f32(a2[b].d_sum128));
                    t3 = vsubq_f32(t3, vdupq_n_f32(a3[b].d_sum128));
#    endif
                    acc0 = vfmaq_f32(acc0, dw, t0); acc1 = vfmaq_f32(acc1, dw, t1);
                    acc2 = vfmaq_f32(acc2, dw, t2); acc3 = vfmaq_f32(acc3, dw, t3);
                }
                vst1q_f32(tmp[0] + r0, acc0); vst1q_f32(tmp[1] + r0, acc1);
                vst1q_f32(tmp[2] + r0, acc2); vst1q_f32(tmp[3] + r0, acc3);
            }
            for (std::size_t i = 0; i < 4; ++i) {
                float* crow = c_panel + (m + i) * ldc;
                for (std::size_t r = 0; r < valid_n; ++r) crow[r] = tmp[i][r] + (bias ? bias[r] : 0.0f);
            }
        }
    }
#  endif
#endif

    for (; m < M; ++m) {
        alignas(64) float tmp[16]{};
        gemv_q8_vnni4_micro<NR, PREFETCH_BYTES>(tmp, a_q8 + m * nb, b_panel, nb, nullptr);
        float* crow = c_panel + m * ldc;
        for (std::size_t r = 0; r < valid_n; ++r) crow[r] = tmp[r] + (bias ? bias[r] : 0.0f);
    }
}

// Panels [n0, n1) of 8-wide packed integer weights with the run-time selected kernel, two panels at a time.
inline void eval_int8_panels(tile::Int8PanelKernel::Run run, float* c_slice, std::size_t ldc, const VnniActBlockQ8* a_q8, std::size_t M,
                             std::size_t nb, const std::uint8_t* packed_b, std::size_t panel_bytes, const float* bias_full,
                             std::size_t n0, std::size_t n1) noexcept {
    for (std::size_t n = n0; n < n1;) {
        const std::size_t off = n % 8, lanes = off + (n1 - n) > 8 ? 16 : 8, count = std::min(lanes - off, n1 - n), col = n - n0;
        const std::uint8_t* b0 = packed_b + n / 8 * panel_bytes;
        const std::uint8_t* b1 = lanes == 16 ? b0 + panel_bytes : nullptr;
        const float* bias = bias_full ? bias_full + n : nullptr;
        const bool direct = count == lanes;
        float* out = direct ? c_slice + col : detail_packed_scratch(M * 16).data();
        const std::size_t ld = direct ? ldc : 16;
        run(a_q8, M, b0, b1, nb, out, ld);
        if (!direct || bias)
            for (std::size_t m = 0; m < M; ++m)
                for (std::size_t r = 0; r < count; ++r) c_slice[m * ldc + col + r] = out[m * ld + off + r] + (bias ? bias[r] : 0.0f);
        n += count;
    }
}

inline void eval_q8_vnni4_rows(
    float* __restrict c_slice, std::size_t ldc,
    const VnniActBlockQ8* __restrict a_q8, std::size_t M, std::size_t K,
    const std::uint8_t* __restrict packed_b, std::size_t pack_nr,
    const float* __restrict bias_full,
    std::size_t n0, std::size_t n1,
    std::size_t kb_blocks = 0) noexcept
{
    const std::size_t nr          = (pack_nr == 16 || pack_nr == 8) ? pack_nr : 16;
    const std::size_t nb          = K / 32;
    const std::size_t blk_bytes   = q8_vnni4_block_bytes(nr);
    const std::size_t panel_bytes = nb * blk_bytes;
    if (const tile::Int8PanelKernel* k = tile::int8_panel_kernel(); nr == 8 && k != nullptr && k->q8 != nullptr) {
        eval_int8_panels(k->q8, c_slice, ldc, a_q8, M, nb, packed_b, panel_bytes, bias_full, n0, n1);
        return;
    }
    std::size_t n = n0;
    while (n < n1) {
        const std::size_t p       = n / nr;
        const std::size_t off     = n % nr;
        const std::size_t valid_n = std::min(nr - off, n1 - n);
        const std::size_t col     = n - n0;
        const std::uint8_t* b_panel = packed_b + p * panel_bytes;
        const float* bptr = bias_full ? (bias_full + n) : nullptr;

        if (off == 0 && valid_n == nr && M == 1) {
            alignas(64) float tmp[16];
            if (nr == 16) gemv_q8_vnni4_micro<16>(tmp, a_q8, b_panel, nb, bptr);
            else          gemv_q8_vnni4_micro<8>(tmp, a_q8, b_panel, nb, bptr);
            std::memcpy(c_slice + col, tmp, nr * sizeof(float));
        } else if (off == 0) {
            if (nr == 16) gemm_q8_vnni4_panel<16>(c_slice + col, ldc, a_q8, b_panel, M, valid_n, nb, bptr, kb_blocks);
            else          gemm_q8_vnni4_panel<8>(c_slice + col, ldc, a_q8, b_panel, M, valid_n, nb, bptr, kb_blocks);
        } else {
            // Range starts inside a panel: same panel kernel on the whole panel, keep the needed columns.
            auto& full = detail_packed_scratch(M * nr);
            if (nr == 16) gemm_q8_vnni4_panel<16>(full.data(), nr, a_q8, b_panel, M, nr, nb, nullptr, kb_blocks);
            else          gemm_q8_vnni4_panel<8>(full.data(), nr, a_q8, b_panel, M, nr, nb, nullptr, kb_blocks);
            for (std::size_t m = 0; m < M; ++m)
                for (std::size_t r = 0; r < valid_n; ++r)
                    c_slice[m * ldc + col + r] = full[m * nr + off + r] + (bptr ? bptr[r] : 0.0f);
        }
        n += valid_n;
    }
}

// ============================================================================
// VNNI-4 Quantized 4-bit Weight Packing (`Q4_VNNI4`, 32-element block quantized)
//
// Organizes GGUF Q4_0 and Q4_K blocks into NR-wide column panels (`NR = 16` or `8`):
//   panels = ceil(N / NR), nb = K / 32
//   Each block `b` in panel `p` stores sequentially (`q4_vnni4_block_bytes(NR) = NR * 24` bytes):
//     1) `float d[NR]`           (FP32 scales d_w[0..NR-1], 0 for tail lanes)
//     2) `float m[NR]`           (FP32 additive min offset: -8*d for Q4_0, -dmin*sc_m for Q4_K)
//     3) `uint8 qs[4][NR][4]`    (4 quad-K slices; byte j of row r holds low nibble w[4q+j]
//                                 and high nibble w[16+4q+j] so one vector load unpacks both!)
// ============================================================================

inline std::size_t q4_vnni4_block_bytes(std::size_t NR) noexcept {
    return NR * (sizeof(float) * 2 + 16); // NR * 24: 16->384B, 8->192B
}

inline std::size_t packed_b_bytes_q4_vnni4(std::size_t N, std::size_t K, std::size_t NR) noexcept {
    const std::size_t panels = (N + NR - 1) / NR;
    const std::size_t nb     = K / 32;
    return panels * nb * q4_vnni4_block_bytes(NR);
}

template <typename Fp16ToF32Fn>
inline void pack_b_q4_vnni4_from_q4_0(
    const std::uint8_t* __restrict src_q4_0,
    std::size_t N, std::size_t K, std::size_t NR,
    std::uint8_t* __restrict dst_packed,
    Fp16ToF32Fn fp16_to_f32_fn,
    ThreadPool* pool = nullptr) noexcept
{
    const std::size_t panels      = (N + NR - 1) / NR;
    const std::size_t nb          = K / 32;
    const std::size_t src_stride  = nb * 18;
    const std::size_t blk_bytes   = q4_vnni4_block_bytes(NR);
    const std::size_t panel_bytes = nb * blk_bytes;

    auto pack_panel = [&](std::size_t p) {
        const std::size_t n0 = p * NR;
        const std::size_t valid_n = std::min(NR, N - n0);
        std::uint8_t* pdst = dst_packed + p * panel_bytes;
        for (std::size_t b = 0; b < nb; ++b) {
            std::uint8_t* bdst = pdst + b * blk_bytes;
            float* scales = reinterpret_cast<float*>(bdst);
            float* mins   = scales + NR;
            std::uint8_t* qs = bdst + NR * sizeof(float) * 2;
            for (std::size_t r = 0; r < valid_n; ++r) {
                const std::uint8_t* sb = src_q4_0 + (n0 + r) * src_stride + b * 18;
                std::uint16_t dh = 0;
                std::memcpy(&dh, sb, 2);
                const float d = fp16_to_f32_fn(dh);
                scales[r] = d;
                mins[r]   = -8.0f * d;
                const std::uint8_t* sq = sb + 2;
                for (std::size_t q = 0; q < 4; ++q) {
                    std::memcpy(qs + q * (NR * 4) + r * 4, sq + q * 4, 4);
                }
            }
            for (std::size_t r = valid_n; r < NR; ++r) {
                scales[r] = 0.0f;
                mins[r]   = 0.0f;
                for (std::size_t q = 0; q < 4; ++q) {
                    std::memset(qs + q * (NR * 4) + r * 4, 0, 4);
                }
            }
        }
    };

    if (pool && N * K >= 32768) {
        pool->parallel_for_static(panels, 1, pool->num_workers(), [&](std::size_t p0, std::size_t p1, std::size_t) {
            for (std::size_t p = p0; p < p1; ++p) pack_panel(p);
        });
    } else {
        for (std::size_t p = 0; p < panels; ++p) pack_panel(p);
    }
}

template <typename Fp16ToF32Fn>
inline void pack_b_q4_vnni4_from_q4_k(
    const std::uint8_t* __restrict src_q4_k,
    std::size_t N, std::size_t K, std::size_t NR,
    std::uint8_t* __restrict dst_packed,
    Fp16ToF32Fn fp16_to_f32_fn,
    ThreadPool* pool = nullptr) noexcept
{
    const std::size_t panels      = (N + NR - 1) / NR;
    const std::size_t nb32        = K / 32;
    const std::size_t n_super     = K / 256;
    if ((K % 256) != 0) {
        std::memset(dst_packed, 0, panels * nb32 * q4_vnni4_block_bytes(NR));
        return;
    }
    const std::size_t src_stride  = n_super * 144;
    const std::size_t blk_bytes   = q4_vnni4_block_bytes(NR);
    const std::size_t panel_bytes = nb32 * blk_bytes;

    auto unpack_sm = [](const std::uint8_t* sc, int idx, std::uint8_t& s_out, std::uint8_t& m_out) noexcept {
        if (idx < 4) {
            s_out = sc[idx] & 63u;
            m_out = sc[idx + 4] & 63u;
        } else {
            s_out = static_cast<std::uint8_t>((sc[idx + 4] & 0x0Fu) | ((sc[idx - 4] >> 6) << 4));
            m_out = static_cast<std::uint8_t>((sc[idx + 4] >> 4)    | ((sc[idx]     >> 6) << 4));
        }
    };

    auto pack_panel = [&](std::size_t p) {
        const std::size_t n0 = p * NR;
        const std::size_t valid_n = std::min(NR, N - n0);
        std::uint8_t* pdst = dst_packed + p * panel_bytes;
        for (std::size_t sb_idx = 0; sb_idx < n_super; ++sb_idx) {
            for (int is = 0; is < 8; ++is) {
                const std::size_t b = sb_idx * 8 + static_cast<std::size_t>(is);
                std::uint8_t* bdst = pdst + b * blk_bytes;
                float* scales = reinterpret_cast<float*>(bdst);
                float* mins   = scales + NR;
                std::uint8_t* qs = bdst + NR * sizeof(float) * 2;
                const bool high_nib = (is & 1) != 0;
                const std::size_t qs_off = 16 + static_cast<std::size_t>(is / 2) * 32;

                for (std::size_t r = 0; r < valid_n; ++r) {
                    const std::uint8_t* sb = src_q4_k + (n0 + r) * src_stride + sb_idx * 144;
                    std::uint16_t dh = 0, dmh = 0;
                    std::memcpy(&dh, sb, 2);
                    std::memcpy(&dmh, sb + 2, 2);
                    std::uint8_t sc_u = 0, m_u = 0;
                    unpack_sm(sb + 4, is, sc_u, m_u);
                    scales[r] = fp16_to_f32_fn(dh)  * static_cast<float>(sc_u);
                    mins[r]   = -fp16_to_f32_fn(dmh) * static_cast<float>(m_u);
                    const std::uint8_t* sq = sb + qs_off;
                    for (std::size_t q = 0; q < 4; ++q) {
                        std::uint8_t* dq = qs + q * (NR * 4) + r * 4;
                        for (std::size_t j = 0; j < 4; ++j) {
                            std::uint8_t lo = high_nib ? (sq[q * 4 + j] >> 4)      : (sq[q * 4 + j] & 0x0Fu);
                            std::uint8_t hi = high_nib ? (sq[16 + q * 4 + j] >> 4) : (sq[16 + q * 4 + j] & 0x0Fu);
                            dq[j] = static_cast<std::uint8_t>(lo | (hi << 4));
                        }
                    }
                }
                for (std::size_t r = valid_n; r < NR; ++r) {
                    scales[r] = 0.0f;
                    mins[r]   = 0.0f;
                    for (std::size_t q = 0; q < 4; ++q) {
                        std::memset(qs + q * (NR * 4) + r * 4, 0, 4);
                    }
                }
            }
        }
    };

    if (pool && N * K >= 32768) {
        pool->parallel_for_static(panels, 1, pool->num_workers(), [&](std::size_t p0, std::size_t p1, std::size_t) {
            for (std::size_t p = p0; p < p1; ++p) pack_panel(p);
        });
    } else {
        for (std::size_t p = 0; p < panels; ++p) pack_panel(p);
    }
}

// Portable fallback, out of line: under -ffast-math an inlined copy could be contracted / reassociated differently in
// each caller (the M = 1 GEMV vs the panel kernel's row tail), so the same row would round differently per batch size.
template <std::size_t NR>
DREX_NOINLINE void gemv_q4_vnni4_scalar(float* __restrict out, const VnniActBlockQ8* __restrict a_q8,
                         const std::uint8_t* __restrict b_panel, std::size_t nb,
                         const float* __restrict bias) noexcept
{
    const std::size_t blk_bytes = q4_vnni4_block_bytes(NR);
    float acc[NR]{};
    for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* bp = b_panel + b * blk_bytes;
        const float* scales = reinterpret_cast<const float*>(bp);
        const float* mins   = scales + NR;
        const std::uint8_t* qs = bp + NR * sizeof(float) * 2;
        std::int32_t isum[NR]{};
        for (std::size_t q = 0; q < 4; ++q) {
            const std::uint8_t* qb = qs + q * (NR * 4);
            for (std::size_t r = 0; r < NR; ++r) {
                for (std::size_t j = 0; j < 4; ++j) {
                    const std::uint8_t bv = qb[r * 4 + j];
                    isum[r] += static_cast<int>(bv & 0x0Fu) * static_cast<int>(a_q8[b].qs[q * 4 + j]);
                    isum[r] += static_cast<int>(bv >> 4)    * static_cast<int>(a_q8[b].qs[16 + q * 4 + j]);
                }
            }
        }
        const float dsum1 = a_q8[b].d_sum8 * 0.125f;
        for (std::size_t r = 0; r < NR; ++r) {
            acc[r] += scales[r] * a_q8[b].d * static_cast<float>(isum[r]) + mins[r] * dsum1;
        }
    }
    for (std::size_t r = 0; r < NR; ++r) out[r] = acc[r] + (bias ? bias[r] : 0.0f);
}

template <std::size_t NR, std::size_t PREFETCH_BYTES = cfg::kPrefetchBytes, bool SYM_Q4_0 = false>
inline void gemv_q4_vnni4_micro(
    float* __restrict out,
    const VnniActBlockQ8* __restrict a_q8,
    const std::uint8_t* __restrict b_panel,
    std::size_t nb,
    const float* __restrict bias) noexcept
{
    const std::size_t blk_bytes = q4_vnni4_block_bytes(NR);

#if defined(__AVX512F__)
    if constexpr (NR == 16) {
        const __m512i m0f = _mm512_set1_epi8(0x0F);
        __m512 acc = _mm512_setzero_ps();
        for (std::size_t b = 0; b < nb; ++b) {
            const std::uint8_t* bp = b_panel + b * blk_bytes;
            if constexpr (PREFETCH_BYTES > 0) {
                if (b + 1 < nb) simd::prefetch_t0(bp + blk_bytes);
            }
            const float* scales = reinterpret_cast<const float*>(bp);
            const float* mins   = scales + 16;
            const std::uint8_t* qs = bp + 16 * sizeof(float) * 2;
            __m512i iacc = _mm512_setzero_si512();
            const std::int32_t* aq32 = reinterpret_cast<const std::int32_t*>(a_q8[b].qs);
            for (int q = 0; q < 4; ++q) {
                __m512i raw  = _mm512_loadu_si512(qs + q * 64);
                __m512i w_lo = _mm512_and_si512(raw, m0f);
                __m512i w_hi = _mm512_and_si512(_mm512_srli_epi16(raw, 4), m0f);
#  if defined(__AVX512VNNI__)
                iacc = _mm512_dpbusd_epi32(iacc, w_lo, _mm512_set1_epi32(aq32[q]));
                iacc = _mm512_dpbusd_epi32(iacc, w_hi, _mm512_set1_epi32(aq32[q + 4]));
#  else
                __m512i p0 = _mm512_maddubs_epi16(w_lo, _mm512_set1_epi32(aq32[q]));
                __m512i p1 = _mm512_maddubs_epi16(w_hi, _mm512_set1_epi32(aq32[q + 4]));
                iacc = _mm512_add_epi32(iacc, _mm512_madd_epi16(_mm512_add_epi16(p0, p1), _mm512_set1_epi16(1)));
#  endif
            }
            __m512 dw   = _mm512_loadu_ps(scales);
            if constexpr (SYM_Q4_0) {
                // Symmetric Q4_0 (mins = -8*d): fold the -8 offset in integers, exactly like the MR=8/4/12 tiles,
                // so a token's outputs do not depend on how many rows share the batch.
                acc = _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(iacc, _mm512_set1_epi32(a_q8[b].sum8))),
                                                        _mm512_set1_ps(a_q8[b].d)), acc);
            } else {
                __m512 dm   = _mm512_loadu_ps(mins);
                __m512 term = _mm512_mul_ps(_mm512_cvtepi32_ps(iacc), _mm512_set1_ps(a_q8[b].d));
                acc = _mm512_fmadd_ps(dw, term, acc);
                acc = _mm512_fmadd_ps(dm, _mm512_set1_ps(a_q8[b].d_sum8 * 0.125f), acc);
            }
        }
        if (bias) acc = _mm512_add_ps(acc, _mm512_loadu_ps(bias));
        _mm512_storeu_ps(out, acc);
        return;
    }
#endif

#if defined(__AVX2__)
    if constexpr (NR == 8) {
        const __m256i m0f = _mm256_set1_epi8(0x0F);
        __m256 acc = _mm256_setzero_ps();
        for (std::size_t b = 0; b < nb; ++b) {
            const std::uint8_t* bp = b_panel + b * blk_bytes;
            if constexpr (PREFETCH_BYTES > 0) {
                if (b + 1 < nb) simd::prefetch_t0(bp + blk_bytes);
            }
            const float* scales = reinterpret_cast<const float*>(bp);
            const float* mins   = scales + 8;
            const std::uint8_t* qs = bp + 8 * sizeof(float) * 2;
            __m256i iacc = _mm256_setzero_si256();
            const std::int32_t* aq32 = reinterpret_cast<const std::int32_t*>(a_q8[b].qs);
            for (int q = 0; q < 4; ++q) {
                __m256i raw  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + q * 32));
                __m256i w_lo = _mm256_and_si256(raw, m0f);
                __m256i w_hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f);
#  if (defined(__AVX512VNNI__) && defined(__AVX512VL__)) || defined(__AVXVNNI__)
                iacc = _mm256_dpbusd_epi32(iacc, w_lo, _mm256_set1_epi32(aq32[q]));
                iacc = _mm256_dpbusd_epi32(iacc, w_hi, _mm256_set1_epi32(aq32[q + 4]));
#  else
                __m256i p0 = _mm256_maddubs_epi16(w_lo, _mm256_set1_epi32(aq32[q]));
                __m256i p1 = _mm256_maddubs_epi16(w_hi, _mm256_set1_epi32(aq32[q + 4]));
                iacc = _mm256_add_epi32(iacc, _mm256_madd_epi16(_mm256_add_epi16(p0, p1), _mm256_set1_epi16(1)));
#  endif
            }
            __m256 dw   = _mm256_loadu_ps(scales);
            __m256 dm   = _mm256_loadu_ps(mins);
            __m256 term = _mm256_mul_ps(_mm256_cvtepi32_ps(iacc), _mm256_set1_ps(a_q8[b].d));
            acc = _mm256_fmadd_ps(dw, term, acc);
            acc = _mm256_fmadd_ps(dm, _mm256_set1_ps(a_q8[b].d_sum8 * 0.125f), acc);
        }
        if (bias) acc = _mm256_add_ps(acc, _mm256_loadu_ps(bias));
        _mm256_storeu_ps(out, acc);
        return;
    }
#elif defined(__ARM_NEON) || defined(__aarch64__)
#  if defined(__ARM_FEATURE_MATMUL_INT8) || defined(__ARM_FEATURE_DOTPROD)
    {
        const uint8x16_t m0f = vdupq_n_u8(0x0F);
        for (std::size_t r0 = 0; r0 < NR; r0 += 4) {
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (std::size_t b = 0; b < nb; ++b) {
                const std::uint8_t* bp = b_panel + b * blk_bytes;
                if constexpr (PREFETCH_BYTES > 0) {
                    if (b + 1 < nb) simd::prefetch_t0(bp + blk_bytes);
                }
                const float* scales = reinterpret_cast<const float*>(bp);
                const float* mins   = scales + NR;
                const std::uint8_t* qs = bp + NR * sizeof(float) * 2;
                int32x4_t iacc = vdupq_n_s32(0);
                const std::int32_t* aq32 = reinterpret_cast<const std::int32_t*>(a_q8[b].qs);
                for (int q = 0; q < 4; ++q) {
                    uint8x16_t raw = vld1q_u8(qs + q * (NR * 4) + r0 * 4);
                    uint8x16_t wlo = vandq_u8(raw, m0f);
                    uint8x16_t whi = vshrq_n_u8(raw, 4);
                    int8x16_t  a0  = vreinterpretq_s8_s32(vdupq_n_s32(aq32[q]));
                    int8x16_t  a1  = vreinterpretq_s8_s32(vdupq_n_s32(aq32[q + 4]));
#    if defined(__ARM_FEATURE_MATMUL_INT8)
                    iacc = vusdotq_s32(iacc, wlo, a0);
                    iacc = vusdotq_s32(iacc, whi, a1);
#    else
                    iacc = vdotq_s32(iacc, vreinterpretq_s8_u8(wlo), a0);
                    iacc = vdotq_s32(iacc, vreinterpretq_s8_u8(whi), a1);
#    endif
                }
                float32x4_t dw = vld1q_f32(scales + r0);
                float32x4_t dm = vld1q_f32(mins + r0);
                acc = vfmaq_f32(acc, dw, vmulq_n_f32(vcvtq_f32_s32(iacc), a_q8[b].d));
                acc = vfmaq_f32(acc, dm, vdupq_n_f32(a_q8[b].d_sum8 * 0.125f));
            }
            if (bias) acc = vaddq_f32(acc, vld1q_f32(bias + r0));
            vst1q_f32(out + r0, acc);
        }
        return;
    }
#  endif
#endif

    gemv_q4_vnni4_scalar<NR>(out, a_q8, b_panel, nb, bias);
}

template <std::size_t NR, std::size_t PREFETCH_BYTES = cfg::kPrefetchBytes, bool SYM_Q4_0 = false>
inline void gemm_q4_vnni4_panel(
    float* __restrict c_panel, std::size_t ldc,
    const VnniActBlockQ8* __restrict a_q8,
    const std::uint8_t* __restrict b_panel,
    std::size_t M, std::size_t valid_n, std::size_t nb,
    const float* __restrict bias,
    std::size_t kb_blocks = 0) noexcept
{
    const std::size_t blk_bytes = q4_vnni4_block_bytes(NR);
    std::size_t m = 0;

#if defined(__AVX512F__)
    if constexpr (NR == 16) {
        const __m512i m0f = _mm512_set1_epi8(0x0F);
        const __m512 vbias = (bias && valid_n == 16) ? _mm512_loadu_ps(bias) : _mm512_setzero_ps();

        // L1d-resident K-tiling for wide K (e.g., W_down K=4864 where b_panel > 48KB L1d):
        // keeps 64 blocks (~24KB) of b_panel hot in L1d across all MR=12 sweeps!
        if constexpr (SYM_Q4_0) {
            const std::size_t kKb = kb_blocks > 0 ? kb_blocks : kDefaultQ4Vnni4KbBlocks;
            if (nb > 80 && nb > kKb && M >= 24 && valid_n == 16) {
                const std::size_t m_bulk = (M / 4) * 4;
                for (std::size_t b0 = 0; b0 < nb; b0 += kKb) {
                    const std::size_t b1 = std::min(nb, b0 + kKb);
                    const bool first_k = (b0 == 0);
                    const bool last_k  = (b1 == nb);
                    std::size_t mk = 0;
                    for (; mk + 12 <= m_bulk; mk += 12) {
                        __m512 acc0  = first_k ? _mm512_setzero_ps() : _mm512_loadu_ps(c_panel + (mk +  0) * ldc);
                        __m512 acc1  = first_k ? _mm512_setzero_ps() : _mm512_loadu_ps(c_panel + (mk +  1) * ldc);
                        __m512 acc2  = first_k ? _mm512_setzero_ps() : _mm512_loadu_ps(c_panel + (mk +  2) * ldc);
                        __m512 acc3  = first_k ? _mm512_setzero_ps() : _mm512_loadu_ps(c_panel + (mk +  3) * ldc);
                        __m512 acc4  = first_k ? _mm512_setzero_ps() : _mm512_loadu_ps(c_panel + (mk +  4) * ldc);
                        __m512 acc5  = first_k ? _mm512_setzero_ps() : _mm512_loadu_ps(c_panel + (mk +  5) * ldc);
                        __m512 acc6  = first_k ? _mm512_setzero_ps() : _mm512_loadu_ps(c_panel + (mk +  6) * ldc);
                        __m512 acc7  = first_k ? _mm512_setzero_ps() : _mm512_loadu_ps(c_panel + (mk +  7) * ldc);
                        __m512 acc8  = first_k ? _mm512_setzero_ps() : _mm512_loadu_ps(c_panel + (mk +  8) * ldc);
                        __m512 acc9  = first_k ? _mm512_setzero_ps() : _mm512_loadu_ps(c_panel + (mk +  9) * ldc);
                        __m512 acc10 = first_k ? _mm512_setzero_ps() : _mm512_loadu_ps(c_panel + (mk + 10) * ldc);
                        __m512 acc11 = first_k ? _mm512_setzero_ps() : _mm512_loadu_ps(c_panel + (mk + 11) * ldc);
                        const VnniActBlockQ8* a0  = a_q8 + (mk +  0) * nb; const VnniActBlockQ8* a1  = a_q8 + (mk +  1) * nb;
                        const VnniActBlockQ8* a2  = a_q8 + (mk +  2) * nb; const VnniActBlockQ8* a3  = a_q8 + (mk +  3) * nb;
                        const VnniActBlockQ8* a4  = a_q8 + (mk +  4) * nb; const VnniActBlockQ8* a5  = a_q8 + (mk +  5) * nb;
                        const VnniActBlockQ8* a6  = a_q8 + (mk +  6) * nb; const VnniActBlockQ8* a7  = a_q8 + (mk +  7) * nb;
                        const VnniActBlockQ8* a8  = a_q8 + (mk +  8) * nb; const VnniActBlockQ8* a9  = a_q8 + (mk +  9) * nb;
                        const VnniActBlockQ8* a10 = a_q8 + (mk + 10) * nb; const VnniActBlockQ8* a11 = a_q8 + (mk + 11) * nb;
                        for (std::size_t b = b0; b < b1; ++b) {
                            const std::uint8_t* bp = b_panel + b * blk_bytes;
                            if constexpr (PREFETCH_BYTES > 0) {
                                if (b + 2 < b1) simd::prefetch_t0(bp + 2 * blk_bytes);
                            }
                            const float* scales = reinterpret_cast<const float*>(bp);
                            const std::uint8_t* qs = bp + 16 * sizeof(float) * 2;
                            const std::int32_t* q0  = reinterpret_cast<const std::int32_t*>(a0[b].qs);
                            const std::int32_t* q1  = reinterpret_cast<const std::int32_t*>(a1[b].qs);
                            const std::int32_t* q2  = reinterpret_cast<const std::int32_t*>(a2[b].qs);
                            const std::int32_t* q3  = reinterpret_cast<const std::int32_t*>(a3[b].qs);
                            const std::int32_t* q4  = reinterpret_cast<const std::int32_t*>(a4[b].qs);
                            const std::int32_t* q5  = reinterpret_cast<const std::int32_t*>(a5[b].qs);
                            const std::int32_t* q6  = reinterpret_cast<const std::int32_t*>(a6[b].qs);
                            const std::int32_t* q7  = reinterpret_cast<const std::int32_t*>(a7[b].qs);
                            const std::int32_t* q8  = reinterpret_cast<const std::int32_t*>(a8[b].qs);
                            const std::int32_t* q9  = reinterpret_cast<const std::int32_t*>(a9[b].qs);
                            const std::int32_t* q10 = reinterpret_cast<const std::int32_t*>(a10[b].qs);
                            const std::int32_t* q11 = reinterpret_cast<const std::int32_t*>(a11[b].qs);
                            __m512i i0  = _mm512_setzero_si512(), i1  = _mm512_setzero_si512(), i2  = _mm512_setzero_si512();
                            __m512i i3  = _mm512_setzero_si512(), i4  = _mm512_setzero_si512(), i5  = _mm512_setzero_si512();
                            __m512i i6  = _mm512_setzero_si512(), i7  = _mm512_setzero_si512(), i8  = _mm512_setzero_si512();
                            __m512i i9  = _mm512_setzero_si512(), i10 = _mm512_setzero_si512(), i11 = _mm512_setzero_si512();
                            for (int q = 0; q < 4; ++q) {
                                __m512i raw  = _mm512_loadu_si512(qs + q * 64);
                                __m512i w_lo = _mm512_and_si512(raw, m0f);
                                __m512i w_hi = _mm512_and_si512(_mm512_srli_epi16(raw, 4), m0f);
#  if defined(__AVX512VNNI__)
                                i0  = _mm512_dpbusd_epi32(i0,  w_lo, _mm512_set1_epi32(q0[q]));
                                i0  = _mm512_dpbusd_epi32(i0,  w_hi, _mm512_set1_epi32(q0[q + 4]));
                                i1  = _mm512_dpbusd_epi32(i1,  w_lo, _mm512_set1_epi32(q1[q]));
                                i1  = _mm512_dpbusd_epi32(i1,  w_hi, _mm512_set1_epi32(q1[q + 4]));
                                i2  = _mm512_dpbusd_epi32(i2,  w_lo, _mm512_set1_epi32(q2[q]));
                                i2  = _mm512_dpbusd_epi32(i2,  w_hi, _mm512_set1_epi32(q2[q + 4]));
                                i3  = _mm512_dpbusd_epi32(i3,  w_lo, _mm512_set1_epi32(q3[q]));
                                i3  = _mm512_dpbusd_epi32(i3,  w_hi, _mm512_set1_epi32(q3[q + 4]));
                                i4  = _mm512_dpbusd_epi32(i4,  w_lo, _mm512_set1_epi32(q4[q]));
                                i4  = _mm512_dpbusd_epi32(i4,  w_hi, _mm512_set1_epi32(q4[q + 4]));
                                i5  = _mm512_dpbusd_epi32(i5,  w_lo, _mm512_set1_epi32(q5[q]));
                                i5  = _mm512_dpbusd_epi32(i5,  w_hi, _mm512_set1_epi32(q5[q + 4]));
                                i6  = _mm512_dpbusd_epi32(i6,  w_lo, _mm512_set1_epi32(q6[q]));
                                i6  = _mm512_dpbusd_epi32(i6,  w_hi, _mm512_set1_epi32(q6[q + 4]));
                                i7  = _mm512_dpbusd_epi32(i7,  w_lo, _mm512_set1_epi32(q7[q]));
                                i7  = _mm512_dpbusd_epi32(i7,  w_hi, _mm512_set1_epi32(q7[q + 4]));
                                i8  = _mm512_dpbusd_epi32(i8,  w_lo, _mm512_set1_epi32(q8[q]));
                                i8  = _mm512_dpbusd_epi32(i8,  w_hi, _mm512_set1_epi32(q8[q + 4]));
                                i9  = _mm512_dpbusd_epi32(i9,  w_lo, _mm512_set1_epi32(q9[q]));
                                i9  = _mm512_dpbusd_epi32(i9,  w_hi, _mm512_set1_epi32(q9[q + 4]));
                                i10 = _mm512_dpbusd_epi32(i10, w_lo, _mm512_set1_epi32(q10[q]));
                                i10 = _mm512_dpbusd_epi32(i10, w_hi, _mm512_set1_epi32(q10[q + 4]));
                                i11 = _mm512_dpbusd_epi32(i11, w_lo, _mm512_set1_epi32(q11[q]));
                                i11 = _mm512_dpbusd_epi32(i11, w_hi, _mm512_set1_epi32(q11[q + 4]));
#  else
                                auto acc_quad = [](__m512i cur, __m512i wl, __m512i wh, int32_t al, int32_t ah) noexcept {
                                    __m512i p0 = _mm512_maddubs_epi16(wl, _mm512_set1_epi32(al));
                                    __m512i p1 = _mm512_maddubs_epi16(wh, _mm512_set1_epi32(ah));
                                    return _mm512_add_epi32(cur, _mm512_madd_epi16(_mm512_add_epi16(p0, p1), _mm512_set1_epi16(1)));
                                };
                                i0  = acc_quad(i0,  w_lo, w_hi, q0[q],  q0[q + 4]);  i1  = acc_quad(i1,  w_lo, w_hi, q1[q],  q1[q + 4]);
                                i2  = acc_quad(i2,  w_lo, w_hi, q2[q],  q2[q + 4]);  i3  = acc_quad(i3,  w_lo, w_hi, q3[q],  q3[q + 4]);
                                i4  = acc_quad(i4,  w_lo, w_hi, q4[q],  q4[q + 4]);  i5  = acc_quad(i5,  w_lo, w_hi, q5[q],  q5[q + 4]);
                                i6  = acc_quad(i6,  w_lo, w_hi, q6[q],  q6[q + 4]);  i7  = acc_quad(i7,  w_lo, w_hi, q7[q],  q7[q + 4]);
                                i8  = acc_quad(i8,  w_lo, w_hi, q8[q],  q8[q + 4]);  i9  = acc_quad(i9,  w_lo, w_hi, q9[q],  q9[q + 4]);
                                i10 = acc_quad(i10, w_lo, w_hi, q10[q], q10[q + 4]); i11 = acc_quad(i11, w_lo, w_hi, q11[q], q11[q + 4]);
#  endif
                            }
                            __m512 dw = _mm512_loadu_ps(scales);
                            acc0  = _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(i0,  _mm512_set1_epi32(a0[b].sum8))),  _mm512_set1_ps(a0[b].d)),  acc0);
                            acc1  = _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(i1,  _mm512_set1_epi32(a1[b].sum8))),  _mm512_set1_ps(a1[b].d)),  acc1);
                            acc2  = _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(i2,  _mm512_set1_epi32(a2[b].sum8))),  _mm512_set1_ps(a2[b].d)),  acc2);
                            acc3  = _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(i3,  _mm512_set1_epi32(a3[b].sum8))),  _mm512_set1_ps(a3[b].d)),  acc3);
                            acc4  = _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(i4,  _mm512_set1_epi32(a4[b].sum8))),  _mm512_set1_ps(a4[b].d)),  acc4);
                            acc5  = _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(i5,  _mm512_set1_epi32(a5[b].sum8))),  _mm512_set1_ps(a5[b].d)),  acc5);
                            acc6  = _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(i6,  _mm512_set1_epi32(a6[b].sum8))),  _mm512_set1_ps(a6[b].d)),  acc6);
                            acc7  = _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(i7,  _mm512_set1_epi32(a7[b].sum8))),  _mm512_set1_ps(a7[b].d)),  acc7);
                            acc8  = _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(i8,  _mm512_set1_epi32(a8[b].sum8))),  _mm512_set1_ps(a8[b].d)),  acc8);
                            acc9  = _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(i9,  _mm512_set1_epi32(a9[b].sum8))),  _mm512_set1_ps(a9[b].d)),  acc9);
                            acc10 = _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(i10, _mm512_set1_epi32(a10[b].sum8))), _mm512_set1_ps(a10[b].d)), acc10);
                            acc11 = _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(i11, _mm512_set1_epi32(a11[b].sum8))), _mm512_set1_ps(a11[b].d)), acc11);
                        }
                        if (last_k && bias) {
                            acc0  = _mm512_add_ps(acc0,  vbias); acc1  = _mm512_add_ps(acc1,  vbias); acc2  = _mm512_add_ps(acc2,  vbias);
                            acc3  = _mm512_add_ps(acc3,  vbias); acc4  = _mm512_add_ps(acc4,  vbias); acc5  = _mm512_add_ps(acc5,  vbias);
                            acc6  = _mm512_add_ps(acc6,  vbias); acc7  = _mm512_add_ps(acc7,  vbias); acc8  = _mm512_add_ps(acc8,  vbias);
                            acc9  = _mm512_add_ps(acc9,  vbias); acc10 = _mm512_add_ps(acc10, vbias); acc11 = _mm512_add_ps(acc11, vbias);
                        }
                        _mm512_storeu_ps(c_panel + (mk +  0) * ldc, acc0);  _mm512_storeu_ps(c_panel + (mk +  1) * ldc, acc1);
                        _mm512_storeu_ps(c_panel + (mk +  2) * ldc, acc2);  _mm512_storeu_ps(c_panel + (mk +  3) * ldc, acc3);
                        _mm512_storeu_ps(c_panel + (mk +  4) * ldc, acc4);  _mm512_storeu_ps(c_panel + (mk +  5) * ldc, acc5);
                        _mm512_storeu_ps(c_panel + (mk +  6) * ldc, acc6);  _mm512_storeu_ps(c_panel + (mk +  7) * ldc, acc7);
                        _mm512_storeu_ps(c_panel + (mk +  8) * ldc, acc8);  _mm512_storeu_ps(c_panel + (mk +  9) * ldc, acc9);
                        _mm512_storeu_ps(c_panel + (mk + 10) * ldc, acc10); _mm512_storeu_ps(c_panel + (mk + 11) * ldc, acc11);
                    }
                    for (; mk + 4 <= m_bulk; mk += 4) {
                        __m512 acc0 = first_k ? _mm512_setzero_ps() : _mm512_loadu_ps(c_panel + (mk + 0) * ldc);
                        __m512 acc1 = first_k ? _mm512_setzero_ps() : _mm512_loadu_ps(c_panel + (mk + 1) * ldc);
                        __m512 acc2 = first_k ? _mm512_setzero_ps() : _mm512_loadu_ps(c_panel + (mk + 2) * ldc);
                        __m512 acc3 = first_k ? _mm512_setzero_ps() : _mm512_loadu_ps(c_panel + (mk + 3) * ldc);
                        const VnniActBlockQ8* a0 = a_q8 + (mk + 0) * nb; const VnniActBlockQ8* a1 = a_q8 + (mk + 1) * nb;
                        const VnniActBlockQ8* a2 = a_q8 + (mk + 2) * nb; const VnniActBlockQ8* a3 = a_q8 + (mk + 3) * nb;
                        for (std::size_t b = b0; b < b1; ++b) {
                            const std::uint8_t* bp = b_panel + b * blk_bytes;
                            const float* scales = reinterpret_cast<const float*>(bp);
                            const std::uint8_t* qs = bp + 16 * sizeof(float) * 2;
                            const std::int32_t* q0 = reinterpret_cast<const std::int32_t*>(a0[b].qs);
                            const std::int32_t* q1 = reinterpret_cast<const std::int32_t*>(a1[b].qs);
                            const std::int32_t* q2 = reinterpret_cast<const std::int32_t*>(a2[b].qs);
                            const std::int32_t* q3 = reinterpret_cast<const std::int32_t*>(a3[b].qs);
                            __m512i i0 = _mm512_setzero_si512(), i1 = _mm512_setzero_si512();
                            __m512i i2 = _mm512_setzero_si512(), i3 = _mm512_setzero_si512();
                            for (int q = 0; q < 4; ++q) {
                                __m512i raw  = _mm512_loadu_si512(qs + q * 64);
                                __m512i w_lo = _mm512_and_si512(raw, m0f);
                                __m512i w_hi = _mm512_and_si512(_mm512_srli_epi16(raw, 4), m0f);
#  if defined(__AVX512VNNI__)
                                i0 = _mm512_dpbusd_epi32(i0, w_lo, _mm512_set1_epi32(q0[q]));
                                i0 = _mm512_dpbusd_epi32(i0, w_hi, _mm512_set1_epi32(q0[q + 4]));
                                i1 = _mm512_dpbusd_epi32(i1, w_lo, _mm512_set1_epi32(q1[q]));
                                i1 = _mm512_dpbusd_epi32(i1, w_hi, _mm512_set1_epi32(q1[q + 4]));
                                i2 = _mm512_dpbusd_epi32(i2, w_lo, _mm512_set1_epi32(q2[q]));
                                i2 = _mm512_dpbusd_epi32(i2, w_hi, _mm512_set1_epi32(q2[q + 4]));
                                i3 = _mm512_dpbusd_epi32(i3, w_lo, _mm512_set1_epi32(q3[q]));
                                i3 = _mm512_dpbusd_epi32(i3, w_hi, _mm512_set1_epi32(q3[q + 4]));
#  else
                                auto acc_quad = [](__m512i cur, __m512i wl, __m512i wh, int32_t al, int32_t ah) noexcept {
                                    __m512i p0 = _mm512_maddubs_epi16(wl, _mm512_set1_epi32(al));
                                    __m512i p1 = _mm512_maddubs_epi16(wh, _mm512_set1_epi32(ah));
                                    return _mm512_add_epi32(cur, _mm512_madd_epi16(_mm512_add_epi16(p0, p1), _mm512_set1_epi16(1)));
                                };
                                i0 = acc_quad(i0, w_lo, w_hi, q0[q], q0[q + 4]); i1 = acc_quad(i1, w_lo, w_hi, q1[q], q1[q + 4]);
                                i2 = acc_quad(i2, w_lo, w_hi, q2[q], q2[q + 4]); i3 = acc_quad(i3, w_lo, w_hi, q3[q], q3[q + 4]);
#  endif
                            }
                            __m512 dw = _mm512_loadu_ps(scales);
                            acc0 = _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(i0, _mm512_set1_epi32(a0[b].sum8))), _mm512_set1_ps(a0[b].d)), acc0);
                            acc1 = _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(i1, _mm512_set1_epi32(a1[b].sum8))), _mm512_set1_ps(a1[b].d)), acc1);
                            acc2 = _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(i2, _mm512_set1_epi32(a2[b].sum8))), _mm512_set1_ps(a2[b].d)), acc2);
                            acc3 = _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(i3, _mm512_set1_epi32(a3[b].sum8))), _mm512_set1_ps(a3[b].d)), acc3);
                        }
                        if (last_k && bias) {
                            acc0 = _mm512_add_ps(acc0, vbias); acc1 = _mm512_add_ps(acc1, vbias);
                            acc2 = _mm512_add_ps(acc2, vbias); acc3 = _mm512_add_ps(acc3, vbias);
                        }
                        _mm512_storeu_ps(c_panel + (mk + 0) * ldc, acc0); _mm512_storeu_ps(c_panel + (mk + 1) * ldc, acc1);
                        _mm512_storeu_ps(c_panel + (mk + 2) * ldc, acc2); _mm512_storeu_ps(c_panel + (mk + 3) * ldc, acc3);
                    }
                }
                m = m_bulk;
            }
        }

        for (; m + 12 <= M; m += 12) {
            __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps(), acc2  = _mm512_setzero_ps();
            __m512 acc3 = _mm512_setzero_ps(), acc4 = _mm512_setzero_ps(), acc5  = _mm512_setzero_ps();
            __m512 acc6 = _mm512_setzero_ps(), acc7 = _mm512_setzero_ps(), acc8  = _mm512_setzero_ps();
            __m512 acc9 = _mm512_setzero_ps(), acc10 = _mm512_setzero_ps(), acc11 = _mm512_setzero_ps();
            const VnniActBlockQ8* a0  = a_q8 + (m +  0) * nb; const VnniActBlockQ8* a1  = a_q8 + (m +  1) * nb;
            const VnniActBlockQ8* a2  = a_q8 + (m +  2) * nb; const VnniActBlockQ8* a3  = a_q8 + (m +  3) * nb;
            const VnniActBlockQ8* a4  = a_q8 + (m +  4) * nb; const VnniActBlockQ8* a5  = a_q8 + (m +  5) * nb;
            const VnniActBlockQ8* a6  = a_q8 + (m +  6) * nb; const VnniActBlockQ8* a7  = a_q8 + (m +  7) * nb;
            const VnniActBlockQ8* a8  = a_q8 + (m +  8) * nb; const VnniActBlockQ8* a9  = a_q8 + (m +  9) * nb;
            const VnniActBlockQ8* a10 = a_q8 + (m + 10) * nb; const VnniActBlockQ8* a11 = a_q8 + (m + 11) * nb;
            for (std::size_t b = 0; b < nb; ++b) {
                const std::uint8_t* bp = b_panel + b * blk_bytes;
                if constexpr (PREFETCH_BYTES > 0) {
                    if (b + 2 < nb) simd::prefetch_t0(bp + 2 * blk_bytes);
                }
                const float* scales = reinterpret_cast<const float*>(bp);
                const float* mins   = scales + 16;
                const std::uint8_t* qs = bp + 16 * sizeof(float) * 2;
                const std::int32_t* q0  = reinterpret_cast<const std::int32_t*>(a0[b].qs);
                const std::int32_t* q1  = reinterpret_cast<const std::int32_t*>(a1[b].qs);
                const std::int32_t* q2  = reinterpret_cast<const std::int32_t*>(a2[b].qs);
                const std::int32_t* q3  = reinterpret_cast<const std::int32_t*>(a3[b].qs);
                const std::int32_t* q4  = reinterpret_cast<const std::int32_t*>(a4[b].qs);
                const std::int32_t* q5  = reinterpret_cast<const std::int32_t*>(a5[b].qs);
                const std::int32_t* q6  = reinterpret_cast<const std::int32_t*>(a6[b].qs);
                const std::int32_t* q7  = reinterpret_cast<const std::int32_t*>(a7[b].qs);
                const std::int32_t* q8  = reinterpret_cast<const std::int32_t*>(a8[b].qs);
                const std::int32_t* q9  = reinterpret_cast<const std::int32_t*>(a9[b].qs);
                const std::int32_t* q10 = reinterpret_cast<const std::int32_t*>(a10[b].qs);
                const std::int32_t* q11 = reinterpret_cast<const std::int32_t*>(a11[b].qs);
                __m512i i0  = _mm512_setzero_si512(), i1  = _mm512_setzero_si512(), i2  = _mm512_setzero_si512();
                __m512i i3  = _mm512_setzero_si512(), i4  = _mm512_setzero_si512(), i5  = _mm512_setzero_si512();
                __m512i i6  = _mm512_setzero_si512(), i7  = _mm512_setzero_si512(), i8  = _mm512_setzero_si512();
                __m512i i9  = _mm512_setzero_si512(), i10 = _mm512_setzero_si512(), i11 = _mm512_setzero_si512();
                for (int q = 0; q < 4; ++q) {
                    __m512i raw  = _mm512_loadu_si512(qs + q * 64);
                    __m512i w_lo = _mm512_and_si512(raw, m0f);
                    __m512i w_hi = _mm512_and_si512(_mm512_srli_epi16(raw, 4), m0f);
#  if defined(__AVX512VNNI__)
                    i0  = _mm512_dpbusd_epi32(i0,  w_lo, _mm512_set1_epi32(q0[q]));
                    i0  = _mm512_dpbusd_epi32(i0,  w_hi, _mm512_set1_epi32(q0[q + 4]));
                    i1  = _mm512_dpbusd_epi32(i1,  w_lo, _mm512_set1_epi32(q1[q]));
                    i1  = _mm512_dpbusd_epi32(i1,  w_hi, _mm512_set1_epi32(q1[q + 4]));
                    i2  = _mm512_dpbusd_epi32(i2,  w_lo, _mm512_set1_epi32(q2[q]));
                    i2  = _mm512_dpbusd_epi32(i2,  w_hi, _mm512_set1_epi32(q2[q + 4]));
                    i3  = _mm512_dpbusd_epi32(i3,  w_lo, _mm512_set1_epi32(q3[q]));
                    i3  = _mm512_dpbusd_epi32(i3,  w_hi, _mm512_set1_epi32(q3[q + 4]));
                    i4  = _mm512_dpbusd_epi32(i4,  w_lo, _mm512_set1_epi32(q4[q]));
                    i4  = _mm512_dpbusd_epi32(i4,  w_hi, _mm512_set1_epi32(q4[q + 4]));
                    i5  = _mm512_dpbusd_epi32(i5,  w_lo, _mm512_set1_epi32(q5[q]));
                    i5  = _mm512_dpbusd_epi32(i5,  w_hi, _mm512_set1_epi32(q5[q + 4]));
                    i6  = _mm512_dpbusd_epi32(i6,  w_lo, _mm512_set1_epi32(q6[q]));
                    i6  = _mm512_dpbusd_epi32(i6,  w_hi, _mm512_set1_epi32(q6[q + 4]));
                    i7  = _mm512_dpbusd_epi32(i7,  w_lo, _mm512_set1_epi32(q7[q]));
                    i7  = _mm512_dpbusd_epi32(i7,  w_hi, _mm512_set1_epi32(q7[q + 4]));
                    i8  = _mm512_dpbusd_epi32(i8,  w_lo, _mm512_set1_epi32(q8[q]));
                    i8  = _mm512_dpbusd_epi32(i8,  w_hi, _mm512_set1_epi32(q8[q + 4]));
                    i9  = _mm512_dpbusd_epi32(i9,  w_lo, _mm512_set1_epi32(q9[q]));
                    i9  = _mm512_dpbusd_epi32(i9,  w_hi, _mm512_set1_epi32(q9[q + 4]));
                    i10 = _mm512_dpbusd_epi32(i10, w_lo, _mm512_set1_epi32(q10[q]));
                    i10 = _mm512_dpbusd_epi32(i10, w_hi, _mm512_set1_epi32(q10[q + 4]));
                    i11 = _mm512_dpbusd_epi32(i11, w_lo, _mm512_set1_epi32(q11[q]));
                    i11 = _mm512_dpbusd_epi32(i11, w_hi, _mm512_set1_epi32(q11[q + 4]));
#  else
                    auto acc_quad = [](__m512i cur, __m512i wl, __m512i wh, int32_t al, int32_t ah) noexcept {
                        __m512i p0 = _mm512_maddubs_epi16(wl, _mm512_set1_epi32(al));
                        __m512i p1 = _mm512_maddubs_epi16(wh, _mm512_set1_epi32(ah));
                        return _mm512_add_epi32(cur, _mm512_madd_epi16(_mm512_add_epi16(p0, p1), _mm512_set1_epi16(1)));
                    };
                    i0  = acc_quad(i0,  w_lo, w_hi, q0[q],  q0[q + 4]);  i1  = acc_quad(i1,  w_lo, w_hi, q1[q],  q1[q + 4]);
                    i2  = acc_quad(i2,  w_lo, w_hi, q2[q],  q2[q + 4]);  i3  = acc_quad(i3,  w_lo, w_hi, q3[q],  q3[q + 4]);
                    i4  = acc_quad(i4,  w_lo, w_hi, q4[q],  q4[q + 4]);  i5  = acc_quad(i5,  w_lo, w_hi, q5[q],  q5[q + 4]);
                    i6  = acc_quad(i6,  w_lo, w_hi, q6[q],  q6[q + 4]);  i7  = acc_quad(i7,  w_lo, w_hi, q7[q],  q7[q + 4]);
                    i8  = acc_quad(i8,  w_lo, w_hi, q8[q],  q8[q + 4]);  i9  = acc_quad(i9,  w_lo, w_hi, q9[q],  q9[q + 4]);
                    i10 = acc_quad(i10, w_lo, w_hi, q10[q], q10[q + 4]); i11 = acc_quad(i11, w_lo, w_hi, q11[q], q11[q + 4]);
#  endif
                }
                __m512 dw = _mm512_loadu_ps(scales);
                if constexpr (SYM_Q4_0) {
                    acc0  = _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(i0,  _mm512_set1_epi32(a0[b].sum8))),  _mm512_set1_ps(a0[b].d)),  acc0);
                    acc1  = _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(i1,  _mm512_set1_epi32(a1[b].sum8))),  _mm512_set1_ps(a1[b].d)),  acc1);
                    acc2  = _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(i2,  _mm512_set1_epi32(a2[b].sum8))),  _mm512_set1_ps(a2[b].d)),  acc2);
                    acc3  = _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(i3,  _mm512_set1_epi32(a3[b].sum8))),  _mm512_set1_ps(a3[b].d)),  acc3);
                    acc4  = _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(i4,  _mm512_set1_epi32(a4[b].sum8))),  _mm512_set1_ps(a4[b].d)),  acc4);
                    acc5  = _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(i5,  _mm512_set1_epi32(a5[b].sum8))),  _mm512_set1_ps(a5[b].d)),  acc5);
                    acc6  = _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(i6,  _mm512_set1_epi32(a6[b].sum8))),  _mm512_set1_ps(a6[b].d)),  acc6);
                    acc7  = _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(i7,  _mm512_set1_epi32(a7[b].sum8))),  _mm512_set1_ps(a7[b].d)),  acc7);
                    acc8  = _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(i8,  _mm512_set1_epi32(a8[b].sum8))),  _mm512_set1_ps(a8[b].d)),  acc8);
                    acc9  = _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(i9,  _mm512_set1_epi32(a9[b].sum8))),  _mm512_set1_ps(a9[b].d)),  acc9);
                    acc10 = _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(i10, _mm512_set1_epi32(a10[b].sum8))), _mm512_set1_ps(a10[b].d)), acc10);
                    acc11 = _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(i11, _mm512_set1_epi32(a11[b].sum8))), _mm512_set1_ps(a11[b].d)), acc11);
                } else {
                    __m512 dm = _mm512_loadu_ps(mins);
                    acc0  = _mm512_fmadd_ps(dm, _mm512_set1_ps(a0[b].d_sum8  * 0.125f), _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(i0),  _mm512_set1_ps(a0[b].d)),  acc0));
                    acc1  = _mm512_fmadd_ps(dm, _mm512_set1_ps(a1[b].d_sum8  * 0.125f), _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(i1),  _mm512_set1_ps(a1[b].d)),  acc1));
                    acc2  = _mm512_fmadd_ps(dm, _mm512_set1_ps(a2[b].d_sum8  * 0.125f), _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(i2),  _mm512_set1_ps(a2[b].d)),  acc2));
                    acc3  = _mm512_fmadd_ps(dm, _mm512_set1_ps(a3[b].d_sum8  * 0.125f), _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(i3),  _mm512_set1_ps(a3[b].d)),  acc3));
                    acc4  = _mm512_fmadd_ps(dm, _mm512_set1_ps(a4[b].d_sum8  * 0.125f), _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(i4),  _mm512_set1_ps(a4[b].d)),  acc4));
                    acc5  = _mm512_fmadd_ps(dm, _mm512_set1_ps(a5[b].d_sum8  * 0.125f), _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(i5),  _mm512_set1_ps(a5[b].d)),  acc5));
                    acc6  = _mm512_fmadd_ps(dm, _mm512_set1_ps(a6[b].d_sum8  * 0.125f), _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(i6),  _mm512_set1_ps(a6[b].d)),  acc6));
                    acc7  = _mm512_fmadd_ps(dm, _mm512_set1_ps(a7[b].d_sum8  * 0.125f), _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(i7),  _mm512_set1_ps(a7[b].d)),  acc7));
                    acc8  = _mm512_fmadd_ps(dm, _mm512_set1_ps(a8[b].d_sum8  * 0.125f), _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(i8),  _mm512_set1_ps(a8[b].d)),  acc8));
                    acc9  = _mm512_fmadd_ps(dm, _mm512_set1_ps(a9[b].d_sum8  * 0.125f), _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(i9),  _mm512_set1_ps(a9[b].d)),  acc9));
                    acc10 = _mm512_fmadd_ps(dm, _mm512_set1_ps(a10[b].d_sum8 * 0.125f), _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(i10), _mm512_set1_ps(a10[b].d)), acc10));
                    acc11 = _mm512_fmadd_ps(dm, _mm512_set1_ps(a11[b].d_sum8 * 0.125f), _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(i11), _mm512_set1_ps(a11[b].d)), acc11));
                }
            }
            if (valid_n == 16) {
                if (bias) {
                    acc0  = _mm512_add_ps(acc0,  vbias); acc1  = _mm512_add_ps(acc1,  vbias); acc2  = _mm512_add_ps(acc2,  vbias);
                    acc3  = _mm512_add_ps(acc3,  vbias); acc4  = _mm512_add_ps(acc4,  vbias); acc5  = _mm512_add_ps(acc5,  vbias);
                    acc6  = _mm512_add_ps(acc6,  vbias); acc7  = _mm512_add_ps(acc7,  vbias); acc8  = _mm512_add_ps(acc8,  vbias);
                    acc9  = _mm512_add_ps(acc9,  vbias); acc10 = _mm512_add_ps(acc10, vbias); acc11 = _mm512_add_ps(acc11, vbias);
                }
                _mm512_storeu_ps(c_panel + (m +  0) * ldc, acc0);  _mm512_storeu_ps(c_panel + (m +  1) * ldc, acc1);
                _mm512_storeu_ps(c_panel + (m +  2) * ldc, acc2);  _mm512_storeu_ps(c_panel + (m +  3) * ldc, acc3);
                _mm512_storeu_ps(c_panel + (m +  4) * ldc, acc4);  _mm512_storeu_ps(c_panel + (m +  5) * ldc, acc5);
                _mm512_storeu_ps(c_panel + (m +  6) * ldc, acc6);  _mm512_storeu_ps(c_panel + (m +  7) * ldc, acc7);
                _mm512_storeu_ps(c_panel + (m +  8) * ldc, acc8);  _mm512_storeu_ps(c_panel + (m +  9) * ldc, acc9);
                _mm512_storeu_ps(c_panel + (m + 10) * ldc, acc10); _mm512_storeu_ps(c_panel + (m + 11) * ldc, acc11);
            } else {
                alignas(64) float tmp[12][16];
                _mm512_store_ps(tmp[ 0], acc0);  _mm512_store_ps(tmp[ 1], acc1);  _mm512_store_ps(tmp[ 2], acc2);
                _mm512_store_ps(tmp[ 3], acc3);  _mm512_store_ps(tmp[ 4], acc4);  _mm512_store_ps(tmp[ 5], acc5);
                _mm512_store_ps(tmp[ 6], acc6);  _mm512_store_ps(tmp[ 7], acc7);  _mm512_store_ps(tmp[ 8], acc8);
                _mm512_store_ps(tmp[ 9], acc9);  _mm512_store_ps(tmp[10], acc10); _mm512_store_ps(tmp[11], acc11);
                for (std::size_t i = 0; i < 12; ++i) {
                    float* crow = c_panel + (m + i) * ldc;
                    for (std::size_t r = 0; r < valid_n; ++r) crow[r] = tmp[i][r] + (bias ? bias[r] : 0.0f);
                }
            }
        }
        for (; m + 8 <= M; m += 8) {
            __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
            __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
            __m512 acc4 = _mm512_setzero_ps(), acc5 = _mm512_setzero_ps();
            __m512 acc6 = _mm512_setzero_ps(), acc7 = _mm512_setzero_ps();
            const VnniActBlockQ8* a0 = a_q8 + (m + 0) * nb;
            const VnniActBlockQ8* a1 = a_q8 + (m + 1) * nb;
            const VnniActBlockQ8* a2 = a_q8 + (m + 2) * nb;
            const VnniActBlockQ8* a3 = a_q8 + (m + 3) * nb;
            const VnniActBlockQ8* a4 = a_q8 + (m + 4) * nb;
            const VnniActBlockQ8* a5 = a_q8 + (m + 5) * nb;
            const VnniActBlockQ8* a6 = a_q8 + (m + 6) * nb;
            const VnniActBlockQ8* a7 = a_q8 + (m + 7) * nb;
            for (std::size_t b = 0; b < nb; ++b) {
                const std::uint8_t* bp = b_panel + b * blk_bytes;
                if constexpr (PREFETCH_BYTES > 0) {
                    if (b + 2 < nb) simd::prefetch_t0(bp + 2 * blk_bytes);
                }
                const float* scales = reinterpret_cast<const float*>(bp);
                const float* mins   = scales + 16;
                const std::uint8_t* qs = bp + 16 * sizeof(float) * 2;
                const std::int32_t* q0 = reinterpret_cast<const std::int32_t*>(a0[b].qs);
                const std::int32_t* q1 = reinterpret_cast<const std::int32_t*>(a1[b].qs);
                const std::int32_t* q2 = reinterpret_cast<const std::int32_t*>(a2[b].qs);
                const std::int32_t* q3 = reinterpret_cast<const std::int32_t*>(a3[b].qs);
                const std::int32_t* q4 = reinterpret_cast<const std::int32_t*>(a4[b].qs);
                const std::int32_t* q5 = reinterpret_cast<const std::int32_t*>(a5[b].qs);
                const std::int32_t* q6 = reinterpret_cast<const std::int32_t*>(a6[b].qs);
                const std::int32_t* q7 = reinterpret_cast<const std::int32_t*>(a7[b].qs);
                __m512i i0 = _mm512_setzero_si512(), i1 = _mm512_setzero_si512();
                __m512i i2 = _mm512_setzero_si512(), i3 = _mm512_setzero_si512();
                __m512i i4 = _mm512_setzero_si512(), i5 = _mm512_setzero_si512();
                __m512i i6 = _mm512_setzero_si512(), i7 = _mm512_setzero_si512();
                for (int q = 0; q < 4; ++q) {
                    __m512i raw  = _mm512_loadu_si512(qs + q * 64);
                    __m512i w_lo = _mm512_and_si512(raw, m0f);
                    __m512i w_hi = _mm512_and_si512(_mm512_srli_epi16(raw, 4), m0f);
#  if defined(__AVX512VNNI__)
                    i0 = _mm512_dpbusd_epi32(i0, w_lo, _mm512_set1_epi32(q0[q]));
                    i0 = _mm512_dpbusd_epi32(i0, w_hi, _mm512_set1_epi32(q0[q + 4]));
                    i1 = _mm512_dpbusd_epi32(i1, w_lo, _mm512_set1_epi32(q1[q]));
                    i1 = _mm512_dpbusd_epi32(i1, w_hi, _mm512_set1_epi32(q1[q + 4]));
                    i2 = _mm512_dpbusd_epi32(i2, w_lo, _mm512_set1_epi32(q2[q]));
                    i2 = _mm512_dpbusd_epi32(i2, w_hi, _mm512_set1_epi32(q2[q + 4]));
                    i3 = _mm512_dpbusd_epi32(i3, w_lo, _mm512_set1_epi32(q3[q]));
                    i3 = _mm512_dpbusd_epi32(i3, w_hi, _mm512_set1_epi32(q3[q + 4]));
                    i4 = _mm512_dpbusd_epi32(i4, w_lo, _mm512_set1_epi32(q4[q]));
                    i4 = _mm512_dpbusd_epi32(i4, w_hi, _mm512_set1_epi32(q4[q + 4]));
                    i5 = _mm512_dpbusd_epi32(i5, w_lo, _mm512_set1_epi32(q5[q]));
                    i5 = _mm512_dpbusd_epi32(i5, w_hi, _mm512_set1_epi32(q5[q + 4]));
                    i6 = _mm512_dpbusd_epi32(i6, w_lo, _mm512_set1_epi32(q6[q]));
                    i6 = _mm512_dpbusd_epi32(i6, w_hi, _mm512_set1_epi32(q6[q + 4]));
                    i7 = _mm512_dpbusd_epi32(i7, w_lo, _mm512_set1_epi32(q7[q]));
                    i7 = _mm512_dpbusd_epi32(i7, w_hi, _mm512_set1_epi32(q7[q + 4]));
#  else
                    auto acc_quad = [](__m512i cur, __m512i wl, __m512i wh, int32_t al, int32_t ah) noexcept {
                        __m512i p0 = _mm512_maddubs_epi16(wl, _mm512_set1_epi32(al));
                        __m512i p1 = _mm512_maddubs_epi16(wh, _mm512_set1_epi32(ah));
                        return _mm512_add_epi32(cur, _mm512_madd_epi16(_mm512_add_epi16(p0, p1), _mm512_set1_epi16(1)));
                    };
                    i0 = acc_quad(i0, w_lo, w_hi, q0[q], q0[q + 4]);
                    i1 = acc_quad(i1, w_lo, w_hi, q1[q], q1[q + 4]);
                    i2 = acc_quad(i2, w_lo, w_hi, q2[q], q2[q + 4]);
                    i3 = acc_quad(i3, w_lo, w_hi, q3[q], q3[q + 4]);
                    i4 = acc_quad(i4, w_lo, w_hi, q4[q], q4[q + 4]);
                    i5 = acc_quad(i5, w_lo, w_hi, q5[q], q5[q + 4]);
                    i6 = acc_quad(i6, w_lo, w_hi, q6[q], q6[q + 4]);
                    i7 = acc_quad(i7, w_lo, w_hi, q7[q], q7[q + 4]);
#  endif
                }
                __m512 dw = _mm512_loadu_ps(scales);
                if constexpr (SYM_Q4_0) {
                    acc0 = _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(i0, _mm512_set1_epi32(a0[b].sum8))), _mm512_set1_ps(a0[b].d)), acc0);
                    acc1 = _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(i1, _mm512_set1_epi32(a1[b].sum8))), _mm512_set1_ps(a1[b].d)), acc1);
                    acc2 = _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(i2, _mm512_set1_epi32(a2[b].sum8))), _mm512_set1_ps(a2[b].d)), acc2);
                    acc3 = _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(i3, _mm512_set1_epi32(a3[b].sum8))), _mm512_set1_ps(a3[b].d)), acc3);
                    acc4 = _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(i4, _mm512_set1_epi32(a4[b].sum8))), _mm512_set1_ps(a4[b].d)), acc4);
                    acc5 = _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(i5, _mm512_set1_epi32(a5[b].sum8))), _mm512_set1_ps(a5[b].d)), acc5);
                    acc6 = _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(i6, _mm512_set1_epi32(a6[b].sum8))), _mm512_set1_ps(a6[b].d)), acc6);
                    acc7 = _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(i7, _mm512_set1_epi32(a7[b].sum8))), _mm512_set1_ps(a7[b].d)), acc7);
                } else {
                    __m512 dm = _mm512_loadu_ps(mins);
                    acc0 = _mm512_fmadd_ps(dm, _mm512_set1_ps(a0[b].d_sum8 * 0.125f), _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(i0), _mm512_set1_ps(a0[b].d)), acc0));
                    acc1 = _mm512_fmadd_ps(dm, _mm512_set1_ps(a1[b].d_sum8 * 0.125f), _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(i1), _mm512_set1_ps(a1[b].d)), acc1));
                    acc2 = _mm512_fmadd_ps(dm, _mm512_set1_ps(a2[b].d_sum8 * 0.125f), _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(i2), _mm512_set1_ps(a2[b].d)), acc2));
                    acc3 = _mm512_fmadd_ps(dm, _mm512_set1_ps(a3[b].d_sum8 * 0.125f), _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(i3), _mm512_set1_ps(a3[b].d)), acc3));
                    acc4 = _mm512_fmadd_ps(dm, _mm512_set1_ps(a4[b].d_sum8 * 0.125f), _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(i4), _mm512_set1_ps(a4[b].d)), acc4));
                    acc5 = _mm512_fmadd_ps(dm, _mm512_set1_ps(a5[b].d_sum8 * 0.125f), _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(i5), _mm512_set1_ps(a5[b].d)), acc5));
                    acc6 = _mm512_fmadd_ps(dm, _mm512_set1_ps(a6[b].d_sum8 * 0.125f), _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(i6), _mm512_set1_ps(a6[b].d)), acc6));
                    acc7 = _mm512_fmadd_ps(dm, _mm512_set1_ps(a7[b].d_sum8 * 0.125f), _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(i7), _mm512_set1_ps(a7[b].d)), acc7));
                }
            }
            if (valid_n == 16) {
                if (bias) {
                    acc0 = _mm512_add_ps(acc0, vbias); acc1 = _mm512_add_ps(acc1, vbias);
                    acc2 = _mm512_add_ps(acc2, vbias); acc3 = _mm512_add_ps(acc3, vbias);
                    acc4 = _mm512_add_ps(acc4, vbias); acc5 = _mm512_add_ps(acc5, vbias);
                    acc6 = _mm512_add_ps(acc6, vbias); acc7 = _mm512_add_ps(acc7, vbias);
                }
                _mm512_storeu_ps(c_panel + (m + 0) * ldc, acc0); _mm512_storeu_ps(c_panel + (m + 1) * ldc, acc1);
                _mm512_storeu_ps(c_panel + (m + 2) * ldc, acc2); _mm512_storeu_ps(c_panel + (m + 3) * ldc, acc3);
                _mm512_storeu_ps(c_panel + (m + 4) * ldc, acc4); _mm512_storeu_ps(c_panel + (m + 5) * ldc, acc5);
                _mm512_storeu_ps(c_panel + (m + 6) * ldc, acc6); _mm512_storeu_ps(c_panel + (m + 7) * ldc, acc7);
            } else {
                alignas(64) float tmp[8][16];
                _mm512_store_ps(tmp[0], acc0); _mm512_store_ps(tmp[1], acc1);
                _mm512_store_ps(tmp[2], acc2); _mm512_store_ps(tmp[3], acc3);
                _mm512_store_ps(tmp[4], acc4); _mm512_store_ps(tmp[5], acc5);
                _mm512_store_ps(tmp[6], acc6); _mm512_store_ps(tmp[7], acc7);
                for (std::size_t i = 0; i < 8; ++i) {
                    float* crow = c_panel + (m + i) * ldc;
                    for (std::size_t r = 0; r < valid_n; ++r) crow[r] = tmp[i][r] + (bias ? bias[r] : 0.0f);
                }
            }
        }
        for (; m + 4 <= M; m += 4) {
            __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
            __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
            const VnniActBlockQ8* a0 = a_q8 + (m + 0) * nb;
            const VnniActBlockQ8* a1 = a_q8 + (m + 1) * nb;
            const VnniActBlockQ8* a2 = a_q8 + (m + 2) * nb;
            const VnniActBlockQ8* a3 = a_q8 + (m + 3) * nb;
            for (std::size_t b = 0; b < nb; ++b) {
                const std::uint8_t* bp = b_panel + b * blk_bytes;
                if constexpr (PREFETCH_BYTES > 0) {
                    if (b + 1 < nb) simd::prefetch_t0(bp + blk_bytes);
                }
                const float* scales = reinterpret_cast<const float*>(bp);
                const float* mins   = scales + 16;
                const std::uint8_t* qs = bp + 16 * sizeof(float) * 2;
                const std::int32_t* q0 = reinterpret_cast<const std::int32_t*>(a0[b].qs);
                const std::int32_t* q1 = reinterpret_cast<const std::int32_t*>(a1[b].qs);
                const std::int32_t* q2 = reinterpret_cast<const std::int32_t*>(a2[b].qs);
                const std::int32_t* q3 = reinterpret_cast<const std::int32_t*>(a3[b].qs);
                __m512i i0 = _mm512_setzero_si512(), i1 = _mm512_setzero_si512();
                __m512i i2 = _mm512_setzero_si512(), i3 = _mm512_setzero_si512();
                for (int q = 0; q < 4; ++q) {
                    __m512i raw  = _mm512_loadu_si512(qs + q * 64);
                    __m512i w_lo = _mm512_and_si512(raw, m0f);
                    __m512i w_hi = _mm512_and_si512(_mm512_srli_epi16(raw, 4), m0f);
#  if defined(__AVX512VNNI__)
                    i0 = _mm512_dpbusd_epi32(i0, w_lo, _mm512_set1_epi32(q0[q]));
                    i0 = _mm512_dpbusd_epi32(i0, w_hi, _mm512_set1_epi32(q0[q + 4]));
                    i1 = _mm512_dpbusd_epi32(i1, w_lo, _mm512_set1_epi32(q1[q]));
                    i1 = _mm512_dpbusd_epi32(i1, w_hi, _mm512_set1_epi32(q1[q + 4]));
                    i2 = _mm512_dpbusd_epi32(i2, w_lo, _mm512_set1_epi32(q2[q]));
                    i2 = _mm512_dpbusd_epi32(i2, w_hi, _mm512_set1_epi32(q2[q + 4]));
                    i3 = _mm512_dpbusd_epi32(i3, w_lo, _mm512_set1_epi32(q3[q]));
                    i3 = _mm512_dpbusd_epi32(i3, w_hi, _mm512_set1_epi32(q3[q + 4]));
#  else
                    auto acc_quad = [](__m512i cur, __m512i wl, __m512i wh, int32_t al, int32_t ah) noexcept {
                        __m512i p0 = _mm512_maddubs_epi16(wl, _mm512_set1_epi32(al));
                        __m512i p1 = _mm512_maddubs_epi16(wh, _mm512_set1_epi32(ah));
                        return _mm512_add_epi32(cur, _mm512_madd_epi16(_mm512_add_epi16(p0, p1), _mm512_set1_epi16(1)));
                    };
                    i0 = acc_quad(i0, w_lo, w_hi, q0[q], q0[q + 4]);
                    i1 = acc_quad(i1, w_lo, w_hi, q1[q], q1[q + 4]);
                    i2 = acc_quad(i2, w_lo, w_hi, q2[q], q2[q + 4]);
                    i3 = acc_quad(i3, w_lo, w_hi, q3[q], q3[q + 4]);
#  endif
                }
                __m512 dw = _mm512_loadu_ps(scales);
                if constexpr (SYM_Q4_0) {
                    acc0 = _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(i0, _mm512_set1_epi32(a0[b].sum8))), _mm512_set1_ps(a0[b].d)), acc0);
                    acc1 = _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(i1, _mm512_set1_epi32(a1[b].sum8))), _mm512_set1_ps(a1[b].d)), acc1);
                    acc2 = _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(i2, _mm512_set1_epi32(a2[b].sum8))), _mm512_set1_ps(a2[b].d)), acc2);
                    acc3 = _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(i3, _mm512_set1_epi32(a3[b].sum8))), _mm512_set1_ps(a3[b].d)), acc3);
                } else {
                    __m512 dm = _mm512_loadu_ps(mins);
                    acc0 = _mm512_fmadd_ps(dm, _mm512_set1_ps(a0[b].d_sum8 * 0.125f), _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(i0), _mm512_set1_ps(a0[b].d)), acc0));
                    acc1 = _mm512_fmadd_ps(dm, _mm512_set1_ps(a1[b].d_sum8 * 0.125f), _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(i1), _mm512_set1_ps(a1[b].d)), acc1));
                    acc2 = _mm512_fmadd_ps(dm, _mm512_set1_ps(a2[b].d_sum8 * 0.125f), _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(i2), _mm512_set1_ps(a2[b].d)), acc2));
                    acc3 = _mm512_fmadd_ps(dm, _mm512_set1_ps(a3[b].d_sum8 * 0.125f), _mm512_fmadd_ps(dw, _mm512_mul_ps(_mm512_cvtepi32_ps(i3), _mm512_set1_ps(a3[b].d)), acc3));
                }
            }
            if (valid_n == 16) {
                if (bias) {
                    acc0 = _mm512_add_ps(acc0, vbias); acc1 = _mm512_add_ps(acc1, vbias);
                    acc2 = _mm512_add_ps(acc2, vbias); acc3 = _mm512_add_ps(acc3, vbias);
                }
                _mm512_storeu_ps(c_panel + (m + 0) * ldc, acc0); _mm512_storeu_ps(c_panel + (m + 1) * ldc, acc1);
                _mm512_storeu_ps(c_panel + (m + 2) * ldc, acc2); _mm512_storeu_ps(c_panel + (m + 3) * ldc, acc3);
            } else {
                alignas(64) float tmp[4][16];
                _mm512_store_ps(tmp[0], acc0); _mm512_store_ps(tmp[1], acc1);
                _mm512_store_ps(tmp[2], acc2); _mm512_store_ps(tmp[3], acc3);
                for (std::size_t i = 0; i < 4; ++i) {
                    float* crow = c_panel + (m + i) * ldc;
                    for (std::size_t r = 0; r < valid_n; ++r) crow[r] = tmp[i][r] + (bias ? bias[r] : 0.0f);
                }
            }
        }
    }
#endif

#if defined(__AVX2__)
    if constexpr (NR == 8) {
        const __m256i m0f = _mm256_set1_epi8(0x0F);
        for (; m + 4 <= M; m += 4) {
            __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
            const VnniActBlockQ8* a0 = a_q8 + (m + 0) * nb;
            const VnniActBlockQ8* a1 = a_q8 + (m + 1) * nb;
            const VnniActBlockQ8* a2 = a_q8 + (m + 2) * nb;
            const VnniActBlockQ8* a3 = a_q8 + (m + 3) * nb;
            for (std::size_t b = 0; b < nb; ++b) {
                const std::uint8_t* bp = b_panel + b * blk_bytes;
                if constexpr (PREFETCH_BYTES > 0) {
                    if (b + 1 < nb) simd::prefetch_t0(bp + blk_bytes);
                }
                const float* scales = reinterpret_cast<const float*>(bp);
                const float* mins   = scales + 8;
                const std::uint8_t* qs = bp + 8 * sizeof(float) * 2;
                const std::int32_t* q0 = reinterpret_cast<const std::int32_t*>(a0[b].qs);
                const std::int32_t* q1 = reinterpret_cast<const std::int32_t*>(a1[b].qs);
                const std::int32_t* q2 = reinterpret_cast<const std::int32_t*>(a2[b].qs);
                const std::int32_t* q3 = reinterpret_cast<const std::int32_t*>(a3[b].qs);
                __m256i i0 = _mm256_setzero_si256(), i1 = _mm256_setzero_si256();
                __m256i i2 = _mm256_setzero_si256(), i3 = _mm256_setzero_si256();
                for (int q = 0; q < 4; ++q) {
                    __m256i raw  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + q * 32));
                    __m256i w_lo = _mm256_and_si256(raw, m0f);
                    __m256i w_hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m0f);
#  if (defined(__AVX512VNNI__) && defined(__AVX512VL__)) || defined(__AVXVNNI__)
                    i0 = _mm256_dpbusd_epi32(i0, w_lo, _mm256_set1_epi32(q0[q]));
                    i0 = _mm256_dpbusd_epi32(i0, w_hi, _mm256_set1_epi32(q0[q + 4]));
                    i1 = _mm256_dpbusd_epi32(i1, w_lo, _mm256_set1_epi32(q1[q]));
                    i1 = _mm256_dpbusd_epi32(i1, w_hi, _mm256_set1_epi32(q1[q + 4]));
                    i2 = _mm256_dpbusd_epi32(i2, w_lo, _mm256_set1_epi32(q2[q]));
                    i2 = _mm256_dpbusd_epi32(i2, w_hi, _mm256_set1_epi32(q2[q + 4]));
                    i3 = _mm256_dpbusd_epi32(i3, w_lo, _mm256_set1_epi32(q3[q]));
                    i3 = _mm256_dpbusd_epi32(i3, w_hi, _mm256_set1_epi32(q3[q + 4]));
#  else
                    auto acc_quad = [](__m256i cur, __m256i wl, __m256i wh, int32_t al, int32_t ah) noexcept {
                        __m256i p0 = _mm256_maddubs_epi16(wl, _mm256_set1_epi32(al));
                        __m256i p1 = _mm256_maddubs_epi16(wh, _mm256_set1_epi32(ah));
                        return _mm256_add_epi32(cur, _mm256_madd_epi16(_mm256_add_epi16(p0, p1), _mm256_set1_epi16(1)));
                    };
                    i0 = acc_quad(i0, w_lo, w_hi, q0[q], q0[q + 4]);
                    i1 = acc_quad(i1, w_lo, w_hi, q1[q], q1[q + 4]);
                    i2 = acc_quad(i2, w_lo, w_hi, q2[q], q2[q + 4]);
                    i3 = acc_quad(i3, w_lo, w_hi, q3[q], q3[q + 4]);
#  endif
                }
                __m256 dw = _mm256_loadu_ps(scales);
                __m256 dm = _mm256_loadu_ps(mins);
                acc0 = _mm256_fmadd_ps(dm, _mm256_set1_ps(a0[b].d_sum8 * 0.125f), _mm256_fmadd_ps(dw, _mm256_mul_ps(_mm256_cvtepi32_ps(i0), _mm256_set1_ps(a0[b].d)), acc0));
                acc1 = _mm256_fmadd_ps(dm, _mm256_set1_ps(a1[b].d_sum8 * 0.125f), _mm256_fmadd_ps(dw, _mm256_mul_ps(_mm256_cvtepi32_ps(i1), _mm256_set1_ps(a1[b].d)), acc1));
                acc2 = _mm256_fmadd_ps(dm, _mm256_set1_ps(a2[b].d_sum8 * 0.125f), _mm256_fmadd_ps(dw, _mm256_mul_ps(_mm256_cvtepi32_ps(i2), _mm256_set1_ps(a2[b].d)), acc2));
                acc3 = _mm256_fmadd_ps(dm, _mm256_set1_ps(a3[b].d_sum8 * 0.125f), _mm256_fmadd_ps(dw, _mm256_mul_ps(_mm256_cvtepi32_ps(i3), _mm256_set1_ps(a3[b].d)), acc3));
            }
            alignas(32) float tmp[4][8];
            _mm256_store_ps(tmp[0], acc0); _mm256_store_ps(tmp[1], acc1);
            _mm256_store_ps(tmp[2], acc2); _mm256_store_ps(tmp[3], acc3);
            for (std::size_t i = 0; i < 4; ++i) {
                float* crow = c_panel + (m + i) * ldc;
                for (std::size_t r = 0; r < valid_n; ++r) crow[r] = tmp[i][r] + (bias ? bias[r] : 0.0f);
            }
        }
    }
#elif defined(__ARM_NEON) || defined(__aarch64__)
#  if defined(__ARM_FEATURE_MATMUL_INT8) || defined(__ARM_FEATURE_DOTPROD)
    {
        const uint8x16_t m0f = vdupq_n_u8(0x0F);
        for (; m + 4 <= M; m += 4) {
            const VnniActBlockQ8* a0 = a_q8 + (m + 0) * nb;
            const VnniActBlockQ8* a1 = a_q8 + (m + 1) * nb;
            const VnniActBlockQ8* a2 = a_q8 + (m + 2) * nb;
            const VnniActBlockQ8* a3 = a_q8 + (m + 3) * nb;
            alignas(16) float tmp[4][16]{};
            for (std::size_t r0 = 0; r0 < NR; r0 += 4) {
                float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
                float32x4_t acc2 = vdupq_n_f32(0.0f), acc3 = vdupq_n_f32(0.0f);
                for (std::size_t b = 0; b < nb; ++b) {
                    const std::uint8_t* bp = b_panel + b * blk_bytes;
                    const float* scales = reinterpret_cast<const float*>(bp);
                    const float* mins   = scales + NR;
                    const std::uint8_t* qs = bp + NR * sizeof(float) * 2;
                    const std::int32_t* q0 = reinterpret_cast<const std::int32_t*>(a0[b].qs);
                    const std::int32_t* q1 = reinterpret_cast<const std::int32_t*>(a1[b].qs);
                    const std::int32_t* q2 = reinterpret_cast<const std::int32_t*>(a2[b].qs);
                    const std::int32_t* q3 = reinterpret_cast<const std::int32_t*>(a3[b].qs);
                    int32x4_t i0 = vdupq_n_s32(0), i1 = vdupq_n_s32(0);
                    int32x4_t i2 = vdupq_n_s32(0), i3 = vdupq_n_s32(0);
                    for (int q = 0; q < 4; ++q) {
                        uint8x16_t raw = vld1q_u8(qs + q * (NR * 4) + r0 * 4);
                        uint8x16_t wlo = vandq_u8(raw, m0f);
                        uint8x16_t whi = vshrq_n_u8(raw, 4);
#    if defined(__ARM_FEATURE_MATMUL_INT8)
                        i0 = vusdotq_s32(vusdotq_s32(i0, wlo, vreinterpretq_s8_s32(vdupq_n_s32(q0[q]))), whi, vreinterpretq_s8_s32(vdupq_n_s32(q0[q + 4])));
                        i1 = vusdotq_s32(vusdotq_s32(i1, wlo, vreinterpretq_s8_s32(vdupq_n_s32(q1[q]))), whi, vreinterpretq_s8_s32(vdupq_n_s32(q1[q + 4])));
                        i2 = vusdotq_s32(vusdotq_s32(i2, wlo, vreinterpretq_s8_s32(vdupq_n_s32(q2[q]))), whi, vreinterpretq_s8_s32(vdupq_n_s32(q2[q + 4])));
                        i3 = vusdotq_s32(vusdotq_s32(i3, wlo, vreinterpretq_s8_s32(vdupq_n_s32(q3[q]))), whi, vreinterpretq_s8_s32(vdupq_n_s32(q3[q + 4])));
#    else
                        int8x16_t slo = vreinterpretq_s8_u8(wlo), shi = vreinterpretq_s8_u8(whi);
                        i0 = vdotq_s32(vdotq_s32(i0, slo, vreinterpretq_s8_s32(vdupq_n_s32(q0[q]))), shi, vreinterpretq_s8_s32(vdupq_n_s32(q0[q + 4])));
                        i1 = vdotq_s32(vdotq_s32(i1, slo, vreinterpretq_s8_s32(vdupq_n_s32(q1[q]))), shi, vreinterpretq_s8_s32(vdupq_n_s32(q1[q + 4])));
                        i2 = vdotq_s32(vdotq_s32(i2, slo, vreinterpretq_s8_s32(vdupq_n_s32(q2[q]))), shi, vreinterpretq_s8_s32(vdupq_n_s32(q2[q + 4])));
                        i3 = vdotq_s32(vdotq_s32(i3, slo, vreinterpretq_s8_s32(vdupq_n_s32(q3[q]))), shi, vreinterpretq_s8_s32(vdupq_n_s32(q3[q + 4])));
#    endif
                    }
                    float32x4_t dw = vld1q_f32(scales + r0);
                    float32x4_t dm = vld1q_f32(mins + r0);
                    acc0 = vfmaq_f32(vfmaq_f32(acc0, dw, vmulq_n_f32(vcvtq_f32_s32(i0), a0[b].d)), dm, vdupq_n_f32(a0[b].d_sum8 * 0.125f));
                    acc1 = vfmaq_f32(vfmaq_f32(acc1, dw, vmulq_n_f32(vcvtq_f32_s32(i1), a1[b].d)), dm, vdupq_n_f32(a1[b].d_sum8 * 0.125f));
                    acc2 = vfmaq_f32(vfmaq_f32(acc2, dw, vmulq_n_f32(vcvtq_f32_s32(i2), a2[b].d)), dm, vdupq_n_f32(a2[b].d_sum8 * 0.125f));
                    acc3 = vfmaq_f32(vfmaq_f32(acc3, dw, vmulq_n_f32(vcvtq_f32_s32(i3), a3[b].d)), dm, vdupq_n_f32(a3[b].d_sum8 * 0.125f));
                }
                vst1q_f32(tmp[0] + r0, acc0); vst1q_f32(tmp[1] + r0, acc1);
                vst1q_f32(tmp[2] + r0, acc2); vst1q_f32(tmp[3] + r0, acc3);
            }
            for (std::size_t i = 0; i < 4; ++i) {
                float* crow = c_panel + (m + i) * ldc;
                for (std::size_t r = 0; r < valid_n; ++r) crow[r] = tmp[i][r] + (bias ? bias[r] : 0.0f);
            }
        }
    }
#  endif
#endif

    for (; m < M; ++m) {
        alignas(64) float tmp[16]{};
        gemv_q4_vnni4_micro<NR, PREFETCH_BYTES, SYM_Q4_0>(tmp, a_q8 + m * nb, b_panel, nb, nullptr);
        float* crow = c_panel + m * ldc;
        for (std::size_t r = 0; r < valid_n; ++r) crow[r] = tmp[r] + (bias ? bias[r] : 0.0f);
    }
}

inline void eval_q4_vnni4_rows(
    float* __restrict c_slice, std::size_t ldc,
    const VnniActBlockQ8* __restrict a_q8, std::size_t M, std::size_t K,
    const std::uint8_t* __restrict packed_b, std::size_t pack_nr,
    const float* __restrict bias_full,
    std::size_t n0, std::size_t n1,
    bool sym_q4_0 = false,
    std::size_t kb_blocks = 0) noexcept
{
    const std::size_t nr          = (pack_nr == 16 || pack_nr == 8) ? pack_nr : 16;
    const std::size_t nb          = K / 32;
    const std::size_t blk_bytes   = q4_vnni4_block_bytes(nr);
    const std::size_t panel_bytes = nb * blk_bytes;
    if (const tile::Int8PanelKernel* k = tile::int8_panel_kernel(); nr == 8 && k != nullptr && k->q4 != nullptr) {
        eval_int8_panels(k->q4, c_slice, ldc, a_q8, M, nb, packed_b, panel_bytes, bias_full, n0, n1);
        return;
    }
    std::size_t n = n0;
    while (n < n1) {
        const std::size_t p       = n / nr;
        const std::size_t off     = n % nr;
        const std::size_t valid_n = std::min(nr - off, n1 - n);
        const std::size_t col     = n - n0;
        const std::uint8_t* b_panel = packed_b + p * panel_bytes;
        const float* bptr = bias_full ? (bias_full + n) : nullptr;

        if (off == 0 && valid_n == nr && M == 1) {
            alignas(64) float tmp[16];
            if (nr == 16) {
                if (sym_q4_0) gemv_q4_vnni4_micro<16, cfg::kPrefetchBytes, true>(tmp, a_q8, b_panel, nb, bptr);
                else          gemv_q4_vnni4_micro<16>(tmp, a_q8, b_panel, nb, bptr);
            } else {
                gemv_q4_vnni4_micro<8>(tmp, a_q8, b_panel, nb, bptr);
            }
            std::memcpy(c_slice + col, tmp, nr * sizeof(float));
        } else if (off == 0) {
            if (nr == 16) {
                if (sym_q4_0) gemm_q4_vnni4_panel<16, cfg::kPrefetchBytes, true>(c_slice + col, ldc, a_q8, b_panel, M, valid_n, nb, bptr, kb_blocks);
                else          gemm_q4_vnni4_panel<16, cfg::kPrefetchBytes, false>(c_slice + col, ldc, a_q8, b_panel, M, valid_n, nb, bptr, kb_blocks);
            } else {
                gemm_q4_vnni4_panel<8>(c_slice + col, ldc, a_q8, b_panel, M, valid_n, nb, bptr);
            }
        } else {
            // Range starts inside a panel: same panel kernel on the whole panel, keep the needed columns.
            auto& full = detail_packed_scratch(M * nr);
            if (nr == 16) {
                if (sym_q4_0) gemm_q4_vnni4_panel<16, cfg::kPrefetchBytes, true>(full.data(), nr, a_q8, b_panel, M, nr, nb, nullptr, kb_blocks);
                else          gemm_q4_vnni4_panel<16, cfg::kPrefetchBytes, false>(full.data(), nr, a_q8, b_panel, M, nr, nb, nullptr, kb_blocks);
            } else {
                gemm_q4_vnni4_panel<8>(full.data(), nr, a_q8, b_panel, M, nr, nb, nullptr);
            }
            for (std::size_t m = 0; m < M; ++m)
                for (std::size_t r = 0; r < valid_n; ++r)
                    c_slice[m * ldc + col + r] = full[m * nr + off + r] + (bptr ? bptr[r] : 0.0f);
        }
        n += valid_n;
    }
}

} // namespace drex::pack
