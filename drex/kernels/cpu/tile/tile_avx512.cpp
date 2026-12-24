// AVX-512F tile kernel: 14 x 32 F32 FMA (28 accumulators, 2 weight registers, 1 broadcast)
#include "drex/kernels/cpu/tile/compact_panels.hpp"
#include "drex/kernels/cpu/tile/tile_kernel.hpp"

#include <cstring>

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(_MSC_VER))
#include <immintrin.h>

#if defined(__clang__)
#  pragma clang attribute push(__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,avx2,fma,f16c"))), apply_to = function)
#elif defined(__GNUC__)
#  pragma GCC push_options
#  pragma GCC target("avx512f,avx512bw,avx512vl,avx512dq,avx2,fma,f16c")
#endif

namespace drex::tile {
namespace {

using Elem = float;
inline void put32(float* out, __m512 a, __m512 b) { _mm512_store_ps(out, a); _mm512_store_ps(out + 16, b); }
#include "drex/kernels/cpu/tile/decode_avx512.inc"

constexpr std::size_t MR = 14;

std::size_t strip_bytes(std::size_t k) { return k * MR * sizeof(float); }

void pack_strip(const std::uint16_t* a, std::size_t lda, std::size_t m, std::size_t k, std::size_t padded_k, void* dst) {
    float* d = static_cast<float*>(dst);
    __m512i r[16];
    for (std::size_t j = 0; j < padded_k; j += 16) {
        const std::size_t have = j >= k ? 0 : (k - j < 16 ? k - j : 16);
        const __mmask16 mask = static_cast<__mmask16>((1u << have) - 1u);
        for (std::size_t i = 0; i < 16; ++i)
            r[i] = i < m && have > 0 ? _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(mask, a + i * lda + j)), 16)
                                     : _mm512_setzero_si512();
        transpose16(r);
        for (std::size_t i = 0; i < 16; ++i) _mm512_mask_storeu_epi32(d + (j + i) * MR, 0x3FFF, r[i]);
    }
}

template <std::size_t M>
void micro(float* c, std::size_t ldc, const float* a, const float* b0, const float* b1, std::size_t k, bool accumulate) {
    __m512 x[M], y[M];
    for (std::size_t i = 0; i < M; ++i) {
        x[i] = accumulate ? _mm512_loadu_ps(c + i * ldc) : _mm512_setzero_ps();
        y[i] = accumulate ? _mm512_loadu_ps(c + i * ldc + 16) : _mm512_setzero_ps();
    }
    for (std::size_t p = 0; p < k; ++p, a += MR, b0 += 16, b1 += 16) {
        const __m512 u = _mm512_load_ps(b0), v = _mm512_load_ps(b1);
#if defined(__GNUC__)
#  pragma GCC unroll 14
#endif
        for (std::size_t i = 0; i < M; ++i) {
            const __m512 q = _mm512_set1_ps(a[i]);
            x[i] = _mm512_fmadd_ps(q, u, x[i]);
            y[i] = _mm512_fmadd_ps(q, v, y[i]);
        }
    }
    for (std::size_t i = 0; i < M; ++i) {
        _mm512_storeu_ps(c + i * ldc, x[i]);
        _mm512_storeu_ps(c + i * ldc + 16, y[i]);
    }
}

using Micro = void (*)(float*, std::size_t, const float*, const float*, const float*, std::size_t, bool);
constexpr Micro kMicro[MR + 1] = {nullptr, micro<1>, micro<2>, micro<3>, micro<4>, micro<5>, micro<6>, micro<7>, micro<8>,
                                  micro<9>, micro<10>, micro<11>, micro<12>, micro<13>, micro<14>};

void run(float* c, std::size_t ldc, const void* strip, std::size_t m, const void* b0, const void* b1, std::size_t k, bool accumulate) {
    kMicro[m](c, ldc, static_cast<const float*>(strip), static_cast<const float*>(b0), static_cast<const float*>(b1), k, accumulate);
}

bool decode_panel(const PanelSource& src, std::size_t padded_k, void* dst) {
    float* d = static_cast<float*>(dst);
    if (src.format == WeightFormat::BF16_VNNI2 || (src.format == WeightFormat::BF16)) {
        if (src.format == WeightFormat::BF16_VNNI2) {
            const __m512i hi = _mm512_set1_epi32(static_cast<int>(0xFFFF0000u));
            const std::size_t pairs = (src.cols + 1) / 2;
            for (std::size_t p = 0; p < padded_k / 2; ++p) {
                const __m512i w = p < pairs ? _mm512_loadu_si512(src.data + p * 64) : _mm512_setzero_si512();
                _mm_prefetch(reinterpret_cast<const char*>(src.data + p * 64 + 1024), _MM_HINT_T0);
                _mm512_store_si512(d + p * 32, _mm512_slli_epi32(w, 16));
                _mm512_store_si512(d + p * 32 + 16, _mm512_and_si512(w, hi));
            }
            return true;
        }
        __m512i r[16];
        for (std::size_t k = 0; k < padded_k; k += 16) {
            const std::size_t have = k >= src.cols ? 0 : (src.cols - k < 16 ? src.cols - k : 16);
            const __mmask16 mask = static_cast<__mmask16>((1u << have) - 1u);
            for (std::size_t i = 0; i < 16; ++i) {
                const std::uint8_t* s = src.data + i * src.row_bytes + 2 * k;
                r[i] = i < src.rows && have > 0 ? _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(mask, s)), 16) : _mm512_setzero_si512();
                if (i < src.rows) _mm_prefetch(reinterpret_cast<const char*>(s + 256), _MM_HINT_T0);
            }
            transpose16(r);
            for (std::size_t i = 0; i < 16; ++i) _mm512_store_si512(d + (k + i) * 16, r[i]);
        }
        return true;
    }
    const auto store4 = [&](std::size_t k, __m512 a, __m512 b, __m512 c, __m512 e) {
        _mm512_store_ps(d + k * 16, a); _mm512_store_ps(d + k * 16 + 16, b);
        _mm512_store_ps(d + k * 16 + 32, c); _mm512_store_ps(d + k * 16 + 48, e);
    };
    if (decode_vnni4_panel(src, store4) || decode_compact_panel(src, store4)) return true;
    return decode_rows_to_panel(src, padded_k, d);
}

void pack_panel(const float* rows16, std::size_t padded_k, void* dst) { stage_to_panel(rows16, padded_k, padded_k, static_cast<float*>(dst)); }

void pack_columns(const std::uint16_t* rows, std::size_t n, std::size_t cols, std::size_t padded_cols, std::size_t panel_stride, void* dst) {
    for (std::size_t c = 0; c < padded_cols; c += 16) {
        auto* d = reinterpret_cast<float*>(static_cast<std::uint8_t*>(dst) + c / 16 * panel_stride);
        for (std::size_t t = 0; t < 16; ++t) _mm512_store_si512(d + t * 16, _mm512_slli_epi32(column_group(rows, n, cols, t, c), 16));
    }
}

constexpr TileKernel kKernel{"avx512_f32_14x32", PanelType::F32, MR, 32, 192, 48, strip_bytes, pack_strip, run, decode_panel, pack_panel, pack_columns, probabilities, &kRowAttention};

} // namespace
} // namespace drex::tile

#if defined(__clang__)
#  pragma clang attribute pop
#elif defined(__GNUC__)
#  pragma GCC pop_options
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#  include <intrin.h>
#endif
namespace drex::tile {
const TileKernel* avx512_kernel() {
#if defined(__GNUC__)
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl") &&
           __builtin_cpu_supports("avx512dq") ? &kKernel : nullptr;
#else
    int r[4];
    __cpuidex(r, 1, 0);
    if ((r[2] & (1 << 27)) == 0 || (_xgetbv(0) & 0xE6) != 0xE6) return nullptr;
    __cpuidex(r, 7, 0);
    const unsigned need = (1u << 16) | (1u << 17) | (1u << 30) | (1u << 31);
    return (static_cast<unsigned>(r[1]) & need) == need ? &kKernel : nullptr;
#endif
}
} // namespace drex::tile
#else
namespace drex::tile { const TileKernel* avx512_kernel() { return nullptr; } }
#endif
