// AMX BF16 tile kernel: 32 x 32 with four result tiles, two activation tiles and two weight tiles
#include "drex/kernels/cpu/tile/compact_panels.hpp"
#include "drex/kernels/cpu/tile/tile_kernel.hpp"

#include <cstring>

#if defined(__x86_64__) && defined(__linux__) && (defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 11))
#include <cpuid.h>
#include <immintrin.h>
#include <sys/syscall.h>
#include <unistd.h>

#define DREX_AMX_TARGET "avx512f,avx512bw,avx512vl,avx512dq,avx512bf16,avx2,fma,f16c,amx-tile,amx-bf16"
#if defined(__clang__)
#  pragma clang attribute push(__attribute__((target(DREX_AMX_TARGET))), apply_to = function)
#else
#  pragma GCC push_options
#  pragma GCC target("avx512f,avx512bw,avx512vl,avx512dq,avx512bf16,avx2,fma,f16c,amx-tile,amx-bf16")
#endif

namespace drex::tile {
namespace {

using Elem = std::uint16_t;
inline void put32(std::uint16_t* out, __m512 a, __m512 b) {
    _mm512_store_si512(out, reinterpret_cast<__m512i>(_mm512_cvtne2ps_pbh(b, a)));
}
#include "drex/kernels/cpu/tile/decode_avx512.inc"

struct alignas(64) TileConfig {
    std::uint8_t  palette = 1, start_row = 0, reserved[14]{};
    std::uint16_t colsb[16]{};
    std::uint8_t  rows[16]{};
};

// Tiles 0-3: C, 4-5: A (row count follows m), 6-7: B
inline void configure(std::size_t m) {
    const std::uint64_t key = 0x5449'0000u + m;
    if (tls_amx_config_key == key) return;
    TileConfig c;
    const std::uint8_t r0 = static_cast<std::uint8_t>(m < 16 ? m : 16), r1 = static_cast<std::uint8_t>(m > 16 ? m - 16 : 1);
    for (int t = 0; t < 8; ++t) c.colsb[t] = 64;
    c.rows[0] = c.rows[1] = c.rows[4] = r0;
    c.rows[2] = c.rows[3] = c.rows[5] = r1;
    c.rows[6] = c.rows[7] = 16;
    _tile_loadconfig(&c);
    tls_amx_config_key = key;
}

// Strip: for every 32 columns, 32 rows of 64 bytes (two A tiles back to back)
std::size_t strip_bytes(std::size_t k) { return k * 32 * 2; }

void pack_strip(const std::uint16_t* a, std::size_t lda, std::size_t m, std::size_t k, std::size_t padded_k, void* dst) {
    std::uint16_t* d = static_cast<std::uint16_t*>(dst);
    for (std::size_t j = 0; j < padded_k; j += 32) {
        const std::size_t have = k - j < 32 ? k - j : 32;
        const __mmask32 mask = have == 32 ? 0xFFFFFFFFu : (1u << have) - 1u;
        for (std::size_t i = 0; i < m; ++i) _mm512_store_si512(d + j * 32 + i * 32, _mm512_maskz_loadu_epi16(mask, a + i * lda + j));
    }
}

void run(float* c, std::size_t ldc, const void* strip, std::size_t m, const void* b0, const void* b1, std::size_t k, bool accumulate) {
    configure(m);
    const char* a = static_cast<const char*>(strip);
    const char* p0 = static_cast<const char*>(b0);
    const char* p1 = static_cast<const char*>(b1);
    const long cs = static_cast<long>(ldc * sizeof(float));
    const bool two = m > 16;
    if (accumulate) {
        _tile_loadd(0, c, cs);
        _tile_loadd(1, c + 16, cs);
        if (two) { _tile_loadd(2, c + 16 * ldc, cs); _tile_loadd(3, c + 16 * ldc + 16, cs); }
    } else {
        _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
    }
    if (two) {
        for (std::size_t j = 0; j < k; j += 32, a += 2048, p0 += 1024, p1 += 1024) {
            _tile_loadd(4, a, 64);
            _tile_loadd(6, p0, 64);
            _tile_dpbf16ps(0, 4, 6);
            _tile_loadd(7, p1, 64);
            _tile_dpbf16ps(1, 4, 7);
            _tile_loadd(5, a + 1024, 64);
            _tile_dpbf16ps(2, 5, 6);
            _tile_dpbf16ps(3, 5, 7);
        }
    } else {
        for (std::size_t j = 0; j < k; j += 32, a += 2048, p0 += 1024, p1 += 1024) {
            _tile_loadd(4, a, 64);
            _tile_loadd(6, p0, 64);
            _tile_dpbf16ps(0, 4, 6);
            _tile_loadd(7, p1, 64);
            _tile_dpbf16ps(1, 4, 7);
        }
    }
    _tile_stored(0, c, cs);
    _tile_stored(1, c + 16, cs);
    if (two) { _tile_stored(2, c + 16 * ldc, cs); _tile_stored(3, c + 16 * ldc + 16, cs); }
}

// Lanes of (k, k + 1) as bf16 pairs. Rounding with integers (to nearest, ties up) takes half the work of the conversion instructions.
inline void store_pairs(std::uint16_t* d, __m512 even, __m512 odd) {
    const __m512i half = _mm512_set1_epi32(0x8000);
    const __m512i e = _mm512_srli_epi32(_mm512_add_epi32(_mm512_castps_si512(even), half), 16), o = _mm512_add_epi32(_mm512_castps_si512(odd), half);
    _mm512_store_si512(d, _mm512_mask_blend_epi16(0xAAAAAAAAu, e, o));
}

bool decode_panel(const PanelSource& src, std::size_t padded_k, void* dst) {
    std::uint16_t* d = static_cast<std::uint16_t*>(dst);
    if (src.format == WeightFormat::BF16_VNNI2) {
        const std::size_t bytes = (src.cols + 1) / 2 * 64;
        std::memcpy(d, src.data, bytes);
        std::memset(reinterpret_cast<std::uint8_t*>(d) + bytes, 0, padded_k * 32 - bytes);
        return true;
    }
    if (src.format == WeightFormat::BF16) {
        __m512i r[16];
        for (std::size_t k = 0; k < padded_k; k += 32) {
            const std::size_t have = src.cols - k < 32 ? src.cols - k : 32;
            const __mmask32 mask = have == 32 ? 0xFFFFFFFFu : (1u << have) - 1u;
            for (std::size_t i = 0; i < 16; ++i) {
                const std::uint8_t* s = src.data + i * src.row_bytes + 2 * k;
                r[i] = i < src.rows ? _mm512_maskz_loadu_epi16(mask, s) : _mm512_setzero_si512();
                if (i < src.rows) _mm_prefetch(reinterpret_cast<const char*>(s + 512), _MM_HINT_T0);
            }
            transpose16(r);
            for (std::size_t i = 0; i < 16; ++i) _mm512_store_si512(d + k * 16 + i * 32, r[i]);
        }
        return true;
    }
    const auto store4 = [&](std::size_t k, __m512 v0, __m512 v1, __m512 v2, __m512 v3) {
        store_pairs(d + k * 16, v0, v1);
        store_pairs(d + k * 16 + 32, v2, v3);
    };
    if (decode_vnni4_panel(src, store4) || decode_compact_panel(src, store4)) return true;
    return decode_rows_to_panel(src, padded_k, d);
}

void pack_panel(const float* rows16, std::size_t padded_k, void* dst) {
    std::uint16_t* d = static_cast<std::uint16_t*>(dst);
    __m512i r[16];
    for (std::size_t k = 0; k < padded_k; k += 32) {
        for (std::size_t i = 0; i < 16; ++i) {
            const float* s = rows16 + i * padded_k + k;
            r[i] = reinterpret_cast<__m512i>(_mm512_cvtne2ps_pbh(_mm512_loadu_ps(s + 16), _mm512_loadu_ps(s)));
        }
        transpose16(r);
        for (std::size_t i = 0; i < 16; ++i) _mm512_store_si512(d + k * 16 + i * 32, r[i]);
    }
}

void pack_columns(const std::uint16_t* rows, std::size_t n, std::size_t cols, std::size_t padded_cols, std::size_t panel_stride, void* dst) {
    for (std::size_t c = 0; c < padded_cols; c += 16) {
        auto* d = reinterpret_cast<std::uint16_t*>(static_cast<std::uint8_t*>(dst) + c / 16 * panel_stride);
        for (std::size_t t = 0; t < 16; t += 2)
            _mm512_store_si512(d + t * 16, _mm512_or_si512(column_group(rows, n, cols, t, c), _mm512_slli_epi32(column_group(rows, n, cols, t + 1, c), 16)));
    }
}

constexpr TileKernel kKernel{"amx_bf16_32x32", PanelType::Bf16Pairs, 32, 32, 256, 32, strip_bytes, pack_strip, run, decode_panel, pack_panel, pack_columns, probabilities, &kRowAttention};

} // namespace

void release_amx_tiles() noexcept {
    _tile_release();
    tls_amx_config_key = 0;
}
} // namespace drex::tile

#if defined(__clang__)
#  pragma clang attribute pop
#else
#  pragma GCC pop_options
#endif

namespace drex::tile {
const TileKernel* amx_bf16_kernel() {
    static const bool ok = [] {
        unsigned a = 0, b = 0, c = 0, d = 0;
        if (!__builtin_cpu_supports("avx512bw") || !__builtin_cpu_supports("avx512vl") || !__builtin_cpu_supports("avx512dq")) return false;
        if (__get_cpuid_count(7, 0, &a, &b, &c, &d) == 0) return false;
        if ((d & (1u << 24)) == 0 || (d & (1u << 22)) == 0) return false;           // AMX-TILE, AMX-BF16
        if (__get_cpuid_count(7, 1, &a, &b, &c, &d) == 0 || (a & (1u << 5)) == 0) return false; // AVX512-BF16
        return syscall(SYS_arch_prctl, 0x1023 /* ARCH_REQ_XCOMP_PERM */, 18 /* XTILEDATA */) == 0;
    }();
    return ok ? &kKernel : nullptr;
}
} // namespace drex::tile
#else
#if defined(__AMX_TILE__)
#  include <immintrin.h>
#endif
namespace drex::tile {
const TileKernel* amx_bf16_kernel() { return nullptr; }
void release_amx_tiles() noexcept {
#if defined(__AMX_TILE__)
    _tile_release();
#endif
    tls_amx_config_key = 0;
}
} // namespace drex::tile
#endif
