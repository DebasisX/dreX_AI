// AVX2 + FMA tile kernel: 6 x 32 F32, run as two 6 x 16 halves (12 accumulators, 2 weight registers, 1 broadcast)
#include "drex/kernels/cpu/tile/tile_kernel.hpp"

#include <cstring>

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(_MSC_VER))
#include <immintrin.h>

#if defined(__clang__)
#  pragma clang attribute push(__attribute__((target("avx2,fma,f16c"))), apply_to = function)
#elif defined(__GNUC__)
#  pragma GCC push_options
#  pragma GCC target("avx2,fma,f16c")
#endif

namespace drex::tile {
namespace {

constexpr std::size_t MR = 6;

#include "drex/kernels/cpu/tile/blocks_avx2.inc"

inline __m256 widen_bf16(const std::uint16_t* p) {
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))), 16));
}

// ---- activations ----

std::size_t strip_bytes(std::size_t k) { return k * MR * sizeof(float); }

void pack_strip(const std::uint16_t* a, std::size_t lda, std::size_t m, std::size_t k, std::size_t padded_k, void* dst) {
    float* d = static_cast<float*>(dst);
    for (std::size_t j = 0; j < padded_k; j += 8) {
        const std::size_t have = j >= k ? 0 : (k - j < 8 ? k - j : 8);
        __m256 r[8];
        for (std::size_t i = 0; i < 8; ++i) {
            if (i >= m || have == 0) r[i] = _mm256_setzero_ps();
            else if (have == 8) r[i] = widen_bf16(a + i * lda + j);
            else {
                std::uint16_t tail[8] = {};
                std::memcpy(tail, a + i * lda + j, have * sizeof(std::uint16_t));
                r[i] = widen_bf16(tail);
            }
        }
        transpose8(r);
        for (std::size_t i = 0; i < 7; ++i) _mm256_storeu_ps(d + (j + i) * MR, r[i]); // the next column overwrites the two extra lanes
        float last[8];
        _mm256_storeu_ps(last, r[7]);
        std::memcpy(d + (j + 7) * MR, last, MR * sizeof(float));
    }
}

// ---- multiply ----
// Named registers instead of arrays: some compilers keep arrays in memory, and AVX2 has 16 registers in all.

template <std::size_t M>
void micro(float* c, std::size_t ldc, const float* a, const float* b, std::size_t k, bool accumulate) {
    __m256 x0 = _mm256_setzero_ps(), x1 = x0, x2 = x0, x3 = x0, x4 = x0, x5 = x0, y0 = x0, y1 = x0, y2 = x0, y3 = x0, y4 = x0, y5 = x0;
#define DREX_ROWS(DO) \
    DO(0) if constexpr (M > 1) { DO(1) } if constexpr (M > 2) { DO(2) } if constexpr (M > 3) { DO(3) } if constexpr (M > 4) { DO(4) } if constexpr (M > 5) { DO(5) }
#define DREX_LOAD(i) x##i = _mm256_loadu_ps(c + i * ldc); y##i = _mm256_loadu_ps(c + i * ldc + 8);
#define DREX_FMA(i) { const __m256 q = _mm256_broadcast_ss(a + i); x##i = _mm256_fmadd_ps(q, u, x##i); y##i = _mm256_fmadd_ps(q, v, y##i); }
#define DREX_STORE(i) _mm256_storeu_ps(c + i * ldc, x##i); _mm256_storeu_ps(c + i * ldc + 8, y##i);
    if (accumulate) { DREX_ROWS(DREX_LOAD) }
    for (std::size_t p = 0; p < k; ++p, a += MR, b += 16) {
        const __m256 u = _mm256_loadu_ps(b), v = _mm256_loadu_ps(b + 8);
        DREX_ROWS(DREX_FMA)
    }
    DREX_ROWS(DREX_STORE)
#undef DREX_LOAD
#undef DREX_FMA
#undef DREX_STORE
#undef DREX_ROWS
}

using Micro = void (*)(float*, std::size_t, const float*, const float*, std::size_t, bool);
constexpr Micro kMicro[MR + 1] = {nullptr, micro<1>, micro<2>, micro<3>, micro<4>, micro<5>, micro<6>};

void run(float* c, std::size_t ldc, const void* strip, std::size_t m, const void* b0, const void* b1, std::size_t k, bool accumulate) {
    kMicro[m](c, ldc, static_cast<const float*>(strip), static_cast<const float*>(b0), k, accumulate);
    kMicro[m](c + 16, ldc, static_cast<const float*>(strip), static_cast<const float*>(b1), k, accumulate);
}

// ---- weight rows -> panels ----

inline void put_linear(float* out, __m256i q_u8, __m256 d0, __m256 m0, __m256 d1, __m256 m1) { // 32 values, one scale per 16
    const __m128i lo = _mm256_castsi256_si128(q_u8), hi = _mm256_extracti128_si256(q_u8, 1);
    const auto put = [](float* o, __m128i q, __m256 d, __m256 m) { _mm256_storeu_ps(o, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q)), d, m)); };
    put(out, lo, d0, m0);
    put(out + 8, _mm_srli_si128(lo, 8), d0, m0);
    put(out + 16, hi, d1, m1);
    put(out + 24, _mm_srli_si128(hi, 8), d1, m1);
}
struct PutFloat {
    float* out;
    void operator()(std::size_t k, __m256i q, float d0, float m0, float d1, float m1) const {
        put_linear(out + k, q, _mm256_set1_ps(d0), _mm256_set1_ps(m0), _mm256_set1_ps(d1), _mm256_set1_ps(m1));
    }
};
// Values [k0, k0 + n) of one row; n is a multiple of 32 and, for K-quants, k0 and n of 256
inline bool decode_row(WeightFormat f, const std::uint8_t* row, std::size_t k0, std::size_t n, float* out) {
    switch (f) {
        case WeightFormat::F32: std::memcpy(out, row + k0 * 4, n * 4); return true;
        case WeightFormat::F16:
            for (std::size_t k = 0; k < n; k += 8)
                _mm256_storeu_ps(out + k, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row + (k0 + k) * 2))));
            return true;
        case WeightFormat::BF16:
            for (std::size_t k = 0; k < n; k += 8) _mm256_storeu_ps(out + k, widen_bf16(reinterpret_cast<const std::uint16_t*>(row) + k0 + k));
            return true;
        default: {
            PutFloat put{out};
            return read_blocks(f, row, k0, n, put);
        }
    }
}

inline std::size_t dense_bytes(WeightFormat f) { return f == WeightFormat::F32 ? 4 : f == WeightFormat::F16 || f == WeightFormat::BF16 ? 2 : 0; }

// 16 staged rows of n floats -> panel rows
inline void stage_to_panel(const float* stage, std::size_t stage_ld, std::size_t n, float* dst) {
    __m256 r[8];
    for (std::size_t half = 0; half < 16; half += 8)
        for (std::size_t k = 0; k < n; k += 8) {
            for (std::size_t i = 0; i < 8; ++i) r[i] = _mm256_loadu_ps(stage + (half + i) * stage_ld + k);
            transpose8(r);
            for (std::size_t i = 0; i < 8; ++i) _mm256_storeu_ps(dst + (k + i) * 16 + half, r[i]);
        }
}

bool decode_panel(const PanelSource& src, std::size_t padded_k, void* dst) {
    float* d = static_cast<float*>(dst);
    if (src.format == WeightFormat::BF16_VNNI2) {
        const __m256i hi = _mm256_set1_epi32(static_cast<int>(0xFFFF0000u));
        const std::size_t pairs = (src.cols + 1) / 2;
        for (std::size_t p = 0; p < padded_k / 2; ++p)
            for (std::size_t h = 0; h < 2; ++h) {
                const __m256i w = p < pairs ? load32(src.data + p * 64 + h * 32) : _mm256_setzero_si256();
                _mm256_storeu_ps(d + p * 32 + h * 8, _mm256_castsi256_ps(_mm256_slli_epi32(w, 16)));
                _mm256_storeu_ps(d + p * 32 + 16 + h * 8, _mm256_castsi256_ps(_mm256_and_si256(w, hi)));
            }
        return true;
    }
    if (dense_bytes(src.format) == 0 && !has_block_reader(src.format)) return false;
    constexpr std::size_t kChunk = 256; // block size of the K-quants
    alignas(64) float stage[16 * kChunk];
    if (src.rows < 16) std::memset(stage, 0, sizeof(stage));
    for (std::size_t k = 0; k < padded_k; k += kChunk) {
        const std::size_t n = padded_k - k < kChunk ? padded_k - k : kChunk;
        const std::size_t have = src.cols - k < n ? src.cols - k : n;
        for (std::size_t r = 0; r < src.rows; ++r) {
            const std::uint8_t* row = src.data + r * src.row_bytes;
            const std::size_t next = src.row_bytes * (k + kChunk) / src.cols;
            for (std::size_t p = 0; p < src.row_bytes * kChunk / src.cols; p += 64)
                _mm_prefetch(reinterpret_cast<const char*>(row + next + p), _MM_HINT_T0);
            if (have % 32 == 0) {
                decode_row(src.format, row, k, have, stage + r * kChunk);
            } else { // only dense formats can end inside a group of 32
                const std::size_t es = dense_bytes(src.format);
                alignas(64) std::uint8_t tail[kChunk * 4] = {};
                std::memcpy(tail, row + k * es, have * es);
                decode_row(src.format, tail, 0, n, stage + r * kChunk);
            }
        }
        stage_to_panel(stage, kChunk, n, d + k * 16);
    }
    return true;
}

void pack_panel(const float* rows16, std::size_t padded_k, void* dst) { stage_to_panel(rows16, padded_k, padded_k, static_cast<float*>(dst)); }

// ---- attention ----

void pack_columns(const std::uint16_t* rows, std::size_t n, std::size_t cols, std::size_t padded_cols, std::size_t panel_stride, void* dst) {
    for (std::size_t c = 0; c < padded_cols; c += 16) {
        auto* d = reinterpret_cast<float*>(static_cast<std::uint8_t*>(dst) + c / 16 * panel_stride);
        const std::size_t have = c >= cols ? 0 : (cols - c < 16 ? cols - c : 16);
        for (std::size_t t = 0; t < 16; ++t) {
            std::uint16_t part[16] = {};
            const std::uint16_t* s = part;
            if (t < n && have == 16) s = rows + t * cols + c;
            else if (t < n && have > 0) std::memcpy(part, rows + t * cols + c, have * sizeof(std::uint16_t));
            _mm256_storeu_ps(d + t * 16, widen_bf16(s));
            _mm256_storeu_ps(d + t * 16 + 8, widen_bf16(s + 8));
        }
    }
}

// x <= 0. Results below 2e-35 become zero: they cannot change a sum, and denormal numbers would slow every later step.
inline __m256 exp_ps(__m256 x) {
    const __m256 counts = _mm256_cmp_ps(x, _mm256_set1_ps(-80.0f), _CMP_GT_OQ);
    x = _mm256_max_ps(x, _mm256_set1_ps(-80.0f));
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.4426950408889634f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.6931471805599453f), x);
    __m256 p = _mm256_set1_ps(0.008333334f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.041666668f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.16666667f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    return _mm256_and_ps(counts, _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(p), _mm256_slli_epi32(_mm256_cvtps_epi32(n), 23))));
}

float probabilities(const float* s, std::size_t n, float scale, std::uint16_t* p) {
    const std::size_t whole = n / 16 * 16;
    alignas(32) float tail[16];
    for (std::size_t i = 0; i < 16; ++i) tail[i] = whole + i < n ? s[whole + i] : -3.0e38f;
    __m256 m0 = _mm256_load_ps(tail), m1 = _mm256_load_ps(tail + 8);
    for (std::size_t i = 0; i < whole; i += 16) {
        m0 = _mm256_max_ps(m0, _mm256_loadu_ps(s + i));
        m1 = _mm256_max_ps(m1, _mm256_loadu_ps(s + i + 8));
    }
    alignas(32) float t[8];
    _mm256_store_ps(t, _mm256_max_ps(m0, m1));
    float highest = t[0];
    for (int i = 1; i < 8; ++i) highest = t[i] > highest ? t[i] : highest;
    const __m256 top = _mm256_set1_ps(highest), sc = _mm256_set1_ps(scale);

    __m256 s0 = _mm256_setzero_ps(), s1 = s0;
    const auto put = [&](const float* from, std::uint16_t* to) { // round to nearest bf16, ties up
        const auto half = [&](const float* x) {
            const __m256 e = exp_ps(_mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(x), top), sc));
            return _mm256_srli_epi32(_mm256_add_epi32(_mm256_castps_si256(e), _mm256_set1_epi32(0x8000)), 16);
        };
        const __m256i a = half(from), b = half(from + 8);
        s0 = _mm256_add_ps(s0, _mm256_castsi256_ps(_mm256_slli_epi32(a, 16)));
        s1 = _mm256_add_ps(s1, _mm256_castsi256_ps(_mm256_slli_epi32(b, 16)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(to), _mm256_permute4x64_epi64(_mm256_packus_epi32(a, b), 0xD8));
    };
    for (std::size_t i = 0; i < whole; i += 16) put(s + i, p + i);
    if (whole < n) { // the padding rounds to about 1e-38, which the sum cannot see
        std::uint16_t part[16];
        put(tail, part);
        std::memcpy(p + whole, part, (n - whole) * sizeof(std::uint16_t));
    }
    _mm256_store_ps(t, _mm256_add_ps(s0, s1));
    return ((t[0] + t[4]) + (t[1] + t[5])) + ((t[2] + t[6]) + (t[3] + t[7]));
}

using Vec = __m256;
constexpr std::size_t kWidth = 8;
inline Vec v_zero() { return _mm256_setzero_ps(); }
inline Vec v_load(const float* p) { return _mm256_loadu_ps(p); }
inline void v_store(float* p, Vec v) { _mm256_storeu_ps(p, v); }
inline Vec v_set1(float x) { return _mm256_set1_ps(x); }
inline Vec v_fma(Vec a, Vec b, Vec c) { return _mm256_fmadd_ps(a, b, c); }
inline Vec v_widen(const std::uint16_t* p) { return widen_bf16(p); }
inline Vec v_mul(Vec a, Vec b) { return _mm256_mul_ps(a, b); }
inline Vec v_even(const std::uint16_t* p) { return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)), 16)); }
inline Vec v_odd(const std::uint16_t* p) {
    return _mm256_castsi256_ps(_mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)), _mm256_set1_epi32(static_cast<int>(0xFFFF0000u))));
}
inline void v_split(const std::uint16_t* p, float* out) { v_store(out, v_even(p)); v_store(out + 8, v_odd(p)); }
inline __m256i round_half(Vec v) { // to nearest, ties to even; the upper 16 bits are the bf16
    const __m256i x = _mm256_castps_si256(v), odd = _mm256_and_si256(_mm256_srli_epi32(x, 16), _mm256_set1_epi32(1));
    return _mm256_add_epi32(x, _mm256_add_epi32(_mm256_set1_epi32(0x7FFF), odd));
}
inline void v_join(Vec even, Vec odd, std::uint16_t* out) {
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out), _mm256_blend_epi16(_mm256_srli_epi32(round_half(even), 16), round_half(odd), 0xAA));
}
inline __m256 sum_pairs4(__m256 a, __m256 b, __m256 c, __m256 d) { return _mm256_hadd_ps(_mm256_hadd_ps(a, b), _mm256_hadd_ps(c, d)); } // per 128 bits: the sums of a, b, c, d
inline __m256 v_sum8(Vec a, Vec b, Vec c, Vec d, Vec e, Vec f, Vec g, Vec h) {
    const __m256 u = sum_pairs4(a, b, c, d), v = sum_pairs4(e, f, g, h);
    return _mm256_add_ps(_mm256_permute2f128_ps(u, v, 0x20), _mm256_permute2f128_ps(u, v, 0x31));
}
#include "drex/kernels/cpu/tile/attention_rows.inc"

constexpr TileKernel kKernel{"avx2_f32_6x32", PanelType::F32, MR, 32, 256, 32, strip_bytes, pack_strip, run, decode_panel, pack_panel, pack_columns, probabilities, &kRowAttention};

} // namespace
} // namespace drex::tile

#if defined(__clang__)
#  pragma clang attribute pop
#elif defined(__GNUC__)
#  pragma GCC pop_options
#endif

namespace drex::tile {
const TileKernel* avx2_kernel() { return cpu_has_avx2() ? &kKernel : nullptr; }
} // namespace drex::tile
#else
namespace drex::tile { const TileKernel* avx2_kernel() { return nullptr; } }
#endif
