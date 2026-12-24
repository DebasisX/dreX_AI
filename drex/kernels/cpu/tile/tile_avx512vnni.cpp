// AVX-512 VNNI: compact panels (8 rows x 16 outputs) and quantized weights decoded on the fly (12 rows x 16 outputs)
#include "drex/kernels/cpu/tile/compact_panels.hpp"
#include "drex/kernels/cpu/tile/tile_kernel.hpp"

#include <cstring>

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(_MSC_VER))
#include <immintrin.h>

#if defined(__clang__)
#  pragma clang attribute push(__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c"))), apply_to = function)
#elif defined(__GNUC__)
#  pragma GCC push_options
#  pragma GCC target("avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c")
#endif

namespace drex::tile {
namespace {

#include "drex/kernels/cpu/tile/blocks_avx2.inc"

constexpr std::size_t kLanes = 16, kRows = 12, kKRows = 8; // K-quants: 12 rows measured 10-20% slower than 8

// Where a kernel finds the activations of row i in the current block of 32 columns: rows of blocks, or an interleaved strip
struct RowActs {
    const ActBlockQ8* a;
    std::size_t stride;
    const std::int32_t* step(std::size_t i, std::size_t s) const { return reinterpret_cast<const std::int32_t*>(a[i * stride].qs) + s; }
    float scale(std::size_t i) const { return a[i * stride].d; }
    // Totals start at minus the offset of the weights (128 or 8) times the sum of the activations
    __m512i start(std::size_t i, bool eight) const { return _mm512_set1_epi32(-(eight ? a[i * stride].sum128 : a[i * stride].sum8)); }
    float scaled_sum(std::size_t i) const { return a[i * stride].d_sum8 * 0.125f; }
    float half(std::size_t i, std::size_t h) const { return a[i * stride].d_half[h]; }
    void next() { ++a; }
};
template <std::size_t R>
struct StripActs {
    const std::uint8_t* p;
    const float* field(std::size_t f) const { return reinterpret_cast<const float*>(p) + f * R; }
    const std::int32_t* step(std::size_t i, std::size_t s) const { return reinterpret_cast<const std::int32_t*>(p) + (ActStrip::kFields + s) * R + i; }
    float scale(std::size_t i) const { return field(ActStrip::kScale)[i]; }
    __m512i start(std::size_t i, bool eight) const { return _mm512_set1_epi32((reinterpret_cast<const std::int32_t*>(p) + (eight ? ActStrip::kStart8 : ActStrip::kStart4) * R)[i]); }
    float scaled_sum(std::size_t i) const { return field(ActStrip::kScaledSum)[i]; }
    float half(std::size_t i, std::size_t h) const { return field(ActStrip::kHalf0 + h)[i]; }
    void next() { p += ActStrip::block_bytes(R); }
};

inline __m512i load(const std::uint8_t* p) { return _mm512_loadu_si512(p); }
inline __m512 bytes_to_ps(const std::uint8_t* p) { return _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)))); }
inline __m512 sbytes_to_ps(const std::uint8_t* p) { return _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)))); }
inline __m512 half_to_ps(const std::uint8_t* p) { return _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))); }

// Weight bytes of step s: nibbles, plus one or two high bits moved to bit 4 (0xF8 = a | (b & c))
template <WeightFormat F>
inline __m512i weights(const std::uint8_t* high, const std::uint8_t* low, std::size_t s) {
    const __m512i raw = load(low + 64 * (s % 4)), nib = _mm512_and_si512(s < 4 ? raw : _mm512_srli_epi16(raw, 4), _mm512_set1_epi8(0x0F));
    if constexpr (F == WeightFormat::Q4_K_PANELS) return nib;
    if constexpr (F == WeightFormat::Q5_K_PANELS) {
        const __m512i h = load(high);
        const __m512i at4 = s < 4 ? _mm512_sll_epi16(h, _mm_cvtsi32_si128(static_cast<int>(4 - s))) : _mm512_srl_epi16(h, _mm_cvtsi32_si128(static_cast<int>(s - 4)));
        return _mm512_ternarylogic_epi32(nib, at4, _mm512_set1_epi8(0x10), 0xF8);
    }
    const __m512i h = load(high + 64 * (s / 4));
    const std::size_t p = 2 * (s % 4);
    const __m512i at4 = p < 4 ? _mm512_sll_epi16(h, _mm_cvtsi32_si128(static_cast<int>(4 - p))) : _mm512_srl_epi16(h, _mm_cvtsi32_si128(static_cast<int>(p - 4)));
    return _mm512_ternarylogic_epi32(nib, at4, _mm512_set1_epi8(0x30), 0xF8);
}

// c[M x 16] += rows of activations * `blocks` blocks of one panel. Integer totals are exact, and the float additions run in
// column order for every row on its own.
template <std::size_t M, WeightFormat F, typename Acts>
void block_rows(Acts a, const std::uint8_t* p, std::size_t blocks, float* c, std::size_t ldc, bool first) {
#define DREX_ROWS(DO) \
    DO(0) if constexpr (M > 1) { DO(1) } if constexpr (M > 2) { DO(2) } if constexpr (M > 3) { DO(3) } \
    if constexpr (M > 4) { DO(4) } if constexpr (M > 5) { DO(5) } if constexpr (M > 6) { DO(6) } if constexpr (M > 7) { DO(7) }
    constexpr CompactBlock B = compact_block(F, kLanes);
    constexpr bool six = F == WeightFormat::Q6_K_PANELS;
    __m512 f0 = _mm512_setzero_ps(), f1 = f0, f2 = f0, f3 = f0, f4 = f0, f5 = f0, f6 = f0, f7 = f0;
#define DREX_LOAD(i) f##i = _mm512_loadu_ps(c + i * ldc);
    if (!first) { DREX_ROWS(DREX_LOAD) }
#undef DREX_LOAD
    for (std::size_t b = 0; b < blocks; ++b, p += B.bytes) {
        const char* ahead = reinterpret_cast<const char*>(p) + 2048; // spread over the block: a burst of requests stalls the loads
        for (std::size_t off = 0; off < B.groups; off += 64) _mm_prefetch(ahead + off, _MM_HINT_T0);
        const __m512 d = half_to_ps(p);
        const __m512 dmin = six ? d : half_to_ps(p + 2 * kLanes);
        for (std::size_t g = 0; g < 8; ++g, a.next()) {
            const std::uint8_t* high = p + B.groups + g * B.group_bytes;
            const std::uint8_t* low = high + B.low;
            for (std::size_t off = 0; off < B.group_bytes; off += 64) _mm_prefetch(ahead + B.groups + g * B.group_bytes + off, _MM_HINT_T0);
#define DREX_DOT(i) x##i = _mm512_dpbusd_epi32(x##i, w, _mm512_set1_epi32(*a.step(i, s)));
            if constexpr (six) { // one scale per 16 columns; values are offset by 32
                for (std::size_t h = 0; h < 2; ++h) {
                    __m512i x0 = _mm512_setzero_si512(), x1 = x0, x2 = x0, x3 = x0, x4 = x0, x5 = x0, x6 = x0, x7 = x0;
                    for (std::size_t s = 4 * h; s < 4 * h + 4; ++s) {
                        const __m512i w = weights<F>(high, low, s);
                        DREX_ROWS(DREX_DOT)
                    }
                    const __m512 scale = _mm512_mul_ps(d, sbytes_to_ps(p + B.scales + (2 * g + h) * kLanes));
#define DREX_ADD(i) f##i = _mm512_fmadd_ps(scale, _mm512_fmsub_ps(_mm512_cvtepi32_ps(x##i), _mm512_set1_ps(a.scale(i)), _mm512_set1_ps(32.0f * a.half(i, h))), f##i);
                    DREX_ROWS(DREX_ADD)
#undef DREX_ADD
                }
            } else {
                __m512i x0 = _mm512_setzero_si512(), x1 = x0, x2 = x0, x3 = x0, x4 = x0, x5 = x0, x6 = x0, x7 = x0;
                for (std::size_t s = 0; s < 8; ++s) {
                    const __m512i w = weights<F>(high, low, s);
                    DREX_ROWS(DREX_DOT)
                }
                const __m512 scale = _mm512_mul_ps(d, bytes_to_ps(p + B.scales + g * kLanes)), offset = _mm512_mul_ps(dmin, bytes_to_ps(p + B.mins + g * kLanes));
#define DREX_ADD(i) f##i = _mm512_fmadd_ps(scale, _mm512_mul_ps(_mm512_cvtepi32_ps(x##i), _mm512_set1_ps(a.scale(i))), f##i); \
                    f##i = _mm512_fnmadd_ps(offset, _mm512_set1_ps(a.scaled_sum(i)), f##i);
                DREX_ROWS(DREX_ADD)
#undef DREX_ADD
            }
#undef DREX_DOT
        }
    }
#define DREX_STORE(i) _mm512_storeu_ps(c + i * ldc, f##i);
    DREX_ROWS(DREX_STORE)
#undef DREX_STORE
#undef DREX_ROWS
}

template <typename Acts>
using BlockFn = void (*)(Acts, const std::uint8_t*, std::size_t, float*, std::size_t, bool);
template <WeightFormat F, typename Acts>
constexpr BlockFn<Acts> kBlockFn[kKRows + 1] = {nullptr, block_rows<1, F, Acts>, block_rows<2, F, Acts>, block_rows<3, F, Acts>, block_rows<4, F, Acts>,
    block_rows<5, F, Acts>, block_rows<6, F, Acts>, block_rows<7, F, Acts>, block_rows<8, F, Acts>};

inline std::size_t least(std::size_t a, std::size_t b) { return a < b ? a : b; }
// Rows per kernel call: 9 rows are 5 + 4, not 8 + 1, because a call reads the weights again however few rows it has
inline std::size_t even_rows(std::size_t M) {
    const std::size_t calls = (M + kKRows - 1) / kKRows;
    return (M + calls - 1) / calls;
}

template <WeightFormat F>
void run(const ActBlockQ8* a, std::size_t M, const std::uint8_t* p, std::size_t panels, std::size_t nb, float* c, std::size_t ldc) {
    constexpr std::size_t bytes = compact_block(F, kLanes).bytes;
    const std::size_t blocks = nb / 8, pass = M > 1 ? 8 : blocks; // up to 27 KB of weights stay in the first-level cache for all rows
    const std::size_t rows = even_rows(M);
    std::size_t n = 0;
    if (M == 1) // memory is the limit: two panels in turn keep two hardware prefetch streams busy
        for (; n + 2 <= panels; n += 2, p += 2 * blocks * bytes)
            for (std::size_t k = 0; k < blocks; ++k) {
                block_rows<1, F>(RowActs{a + 8 * k, nb}, p + k * bytes, 1, c + n * kLanes, ldc, k == 0);
                block_rows<1, F>(RowActs{a + 8 * k, nb}, p + (blocks + k) * bytes, 1, c + (n + 1) * kLanes, ldc, k == 0);
            }
    for (; n < panels; ++n, p += blocks * bytes)
        for (std::size_t k = 0; k < blocks; k += pass)
            for (std::size_t m = 0; m < M; m += rows)
                kBlockFn<F, RowActs>[least(M - m, rows)](RowActs{a + m * nb + 8 * k, nb}, p + k * bytes, least(blocks - k, pass), c + m * ldc + n * kLanes, ldc, k == 0);
}
template <WeightFormat F>
void run_strips(const std::uint8_t* strips, std::size_t M, const std::uint8_t* p, std::size_t panels, std::size_t nb, float* c, std::size_t ldc) {
    constexpr std::size_t bytes = compact_block(F, kLanes).bytes, act = ActStrip::block_bytes(kKRows), pass = 8;
    const std::size_t blocks = nb / 8;
    for (std::size_t n = 0; n < panels; ++n, p += blocks * bytes)
        for (std::size_t k = 0; k < blocks; k += pass)
            for (std::size_t m = 0; m < M; m += kKRows)
                kBlockFn<F, StripActs<kKRows>>[least(M - m, kKRows)](StripActs<kKRows>{strips + (m / kKRows * nb + 8 * k) * act}, p + k * bytes, least(blocks - k, pass),
                                                                   c + m * ldc + n * kLanes, ldc, k == 0);
}

// Q8_0 and Q4_0: one scale per 32 columns. The offset of the weights (128 or 8) leaves through the integer totals.
template <std::size_t M, bool Eight, typename Acts>
void plain_rows(Acts a, const std::uint8_t* p, std::size_t blocks, float* c, std::size_t ldc, bool first) {
#define DREX_ROWS(DO) \
    DO(0) if constexpr (M > 1) { DO(1) } if constexpr (M > 2) { DO(2) } if constexpr (M > 3) { DO(3) } if constexpr (M > 4) { DO(4) } if constexpr (M > 5) { DO(5) } \
    if constexpr (M > 6) { DO(6) } if constexpr (M > 7) { DO(7) } if constexpr (M > 8) { DO(8) } if constexpr (M > 9) { DO(9) } if constexpr (M > 10) { DO(10) } if constexpr (M > 11) { DO(11) }
    constexpr std::size_t bytes = 32 + (Eight ? 512 : 256);
    const __m512i nibble = _mm512_set1_epi8(0x0F);
    __m512 f0 = _mm512_setzero_ps(), f1 = f0, f2 = f0, f3 = f0, f4 = f0, f5 = f0, f6 = f0, f7 = f0, f8 = f0, f9 = f0, f10 = f0, f11 = f0;
#define DREX_LOAD(i) f##i = _mm512_loadu_ps(c + i * ldc);
    if (!first) { DREX_ROWS(DREX_LOAD) }
#undef DREX_LOAD
    for (std::size_t b = 0; b < blocks; ++b, a.next(), p += bytes) {
        for (std::size_t off = 0; off < bytes; off += 64) _mm_prefetch(reinterpret_cast<const char*>(p + 2048 + off), _MM_HINT_T0);
        __m512i x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11;
#define DREX_START(i) x##i = a.start(i, Eight);
        DREX_ROWS(DREX_START)
#undef DREX_START
#define DREX_DOT(i) x##i = _mm512_dpbusd_epi32(x##i, w, _mm512_set1_epi32(*a.step(i, s)));
        for (std::size_t s = 0; s < 8; ++s) {
            const __m512i raw = load(p + 32 + 64 * (Eight ? s : s % 4));
            const __m512i w = Eight ? raw : _mm512_and_si512(s < 4 ? raw : _mm512_srli_epi16(raw, 4), nibble);
            DREX_ROWS(DREX_DOT)
        }
#undef DREX_DOT
        const __m512 d = half_to_ps(p);
#define DREX_ADD(i) f##i = _mm512_fmadd_ps(d, _mm512_mul_ps(_mm512_cvtepi32_ps(x##i), _mm512_set1_ps(a.scale(i))), f##i);
        DREX_ROWS(DREX_ADD)
#undef DREX_ADD
    }
#define DREX_STORE(i) _mm512_storeu_ps(c + i * ldc, f##i);
    DREX_ROWS(DREX_STORE)
#undef DREX_STORE
#undef DREX_ROWS
}

template <bool Eight, typename Acts>
constexpr BlockFn<Acts> kPlainFn[kRows + 1] = {nullptr, plain_rows<1, Eight, Acts>, plain_rows<2, Eight, Acts>, plain_rows<3, Eight, Acts>,
    plain_rows<4, Eight, Acts>, plain_rows<5, Eight, Acts>, plain_rows<6, Eight, Acts>, plain_rows<7, Eight, Acts>, plain_rows<8, Eight, Acts>,
    plain_rows<9, Eight, Acts>, plain_rows<10, Eight, Acts>, plain_rows<11, Eight, Acts>, plain_rows<12, Eight, Acts>};
template <bool Eight>
constexpr std::size_t kPlainBytes = 32 + (Eight ? 512 : 256);
template <bool Eight>
constexpr std::size_t kPlainPass = Eight ? 32 : 64; // 17-18 KB of weights

template <bool Eight>
void run_plain(const ActBlockQ8* a, std::size_t M, const std::uint8_t* p, std::size_t panels, std::size_t nb, float* c, std::size_t ldc) {
    constexpr std::size_t bytes = kPlainBytes<Eight>;
    std::size_t n = 0;
    if (M == 1) // two panels in turn, as above, 8 blocks at a time
        for (; n + 2 <= panels; n += 2, p += 2 * nb * bytes)
            for (std::size_t k = 0; k < nb; k += 8) {
                plain_rows<1, Eight>(RowActs{a + k, nb}, p + k * bytes, least(nb - k, 8), c + n * kLanes, ldc, k == 0);
                plain_rows<1, Eight>(RowActs{a + k, nb}, p + (nb + k) * bytes, least(nb - k, 8), c + (n + 1) * kLanes, ldc, k == 0);
            }
    const std::size_t pass = M > 1 ? kPlainPass<Eight> : nb;
    for (; n < panels; ++n, p += nb * bytes)
        for (std::size_t k = 0; k < nb; k += pass)
            for (std::size_t m = 0; m < M; m += kRows)
                kPlainFn<Eight, RowActs>[least(M - m, kRows)](RowActs{a + m * nb + k, nb}, p + k * bytes, least(nb - k, pass), c + m * ldc + n * kLanes, ldc, k == 0);
}
template <bool Eight>
void run_plain_strips(const std::uint8_t* strips, std::size_t M, const std::uint8_t* p, std::size_t panels, std::size_t nb, float* c, std::size_t ldc) {
    constexpr std::size_t bytes = kPlainBytes<Eight>, pass = kPlainPass<Eight>, act = ActStrip::block_bytes(kRows);
    for (std::size_t n = 0; n < panels; ++n, p += nb * bytes)
        for (std::size_t k = 0; k < nb; k += pass)
            for (std::size_t m = 0; m < M; m += kRows)
                kPlainFn<Eight, StripActs<kRows>>[least(M - m, kRows)](StripActs<kRows>{strips + (m / kRows * nb + k) * act}, p + k * bytes, least(nb - k, pass),
                                                                       c + m * ldc + n * kLanes, ldc, k == 0);
}

constexpr CompactKernel kKernel{"avx512_vnni", kLanes, run<WeightFormat::Q4_K_PANELS>, run<WeightFormat::Q5_K_PANELS>, run<WeightFormat::Q6_K_PANELS>, run_plain<true>, run_plain<false>,
    kKRows, kRows, run_strips<WeightFormat::Q4_K_PANELS>, run_strips<WeightFormat::Q5_K_PANELS>, run_strips<WeightFormat::Q6_K_PANELS>, run_plain_strips<true>, run_plain_strips<false>};

// ---- weights decoded on the fly ----
// 16 rows at a time become one panel of unsigned bytes: per block of 32 columns (16 for Q6_K) 16 scales, 16 offsets and
// steps of 4 columns [16][4]. The size is that of the two 8-wide panels which Int8PanelKernel describes.

constexpr std::size_t kDecodedRows = 12;

struct PutLanes { // row `lane` of 16
    std::uint8_t* q;              // [16][256]
    float *scale, *offset;        // [8 groups][2 halves][16 lanes]
    std::size_t lane;
    void operator()(std::size_t k, __m256i v, float d0, float m0, float d1, float m1) const {
        _mm256_store_si256(reinterpret_cast<__m256i*>(q + lane * 256 + k), v);
        const std::size_t at = k + lane;
        scale[at] = d0; scale[at + 16] = d1;
        offset[at] = m0; offset[at + 16] = m1;
    }
};

inline bool half_blocks(WeightFormat f) { return f == WeightFormat::GGUF_Q6_K; }

std::size_t decoded_bytes(WeightFormat f, std::size_t cols) { // half a panel: see above
    const std::size_t unit = f == WeightFormat::GGUF_Q4_K || f == WeightFormat::GGUF_Q5_K || f == WeightFormat::GGUF_Q6_K ? 256 : 32;
    return has_block_reader(f) && cols % unit == 0 ? cols / 32 * (half_blocks(f) ? 384 : 320) : 0;
}

void decode_rows(const PanelSource& src, std::uint8_t* dst) {
    alignas(64) std::uint8_t q[16 * 256];
    alignas(64) float scale[256], offset[256];
    if (src.rows < 16) { std::memset(q, 0, sizeof(q)); std::memset(scale, 0, sizeof(scale)); std::memset(offset, 0, sizeof(offset)); }
    const std::size_t halves = half_blocks(src.format) ? 2 : 1, n_steps = 8 / halves;
    for (std::size_t k = 0; k < src.cols; k += 256) {
        const std::size_t n = src.cols - k < 256 ? src.cols - k : 256;
        const PanelSource::Ahead ahead = src.ahead(k, 256, 16);
        for (std::size_t r = 0; r < src.rows; ++r) {
            const std::uint8_t* row = src.data + r * src.row_bytes;
            for (std::size_t p = 0; p < ahead.bytes; p += 64) _mm_prefetch(reinterpret_cast<const char*>(row + ahead.at + p), _MM_HINT_T0);
            PutLanes put{q, scale, offset, r};
            read_blocks(src.format, row, k, n, put);
        }
        for (std::size_t g = 0; g < n / 32; ++g) {
            __m256 low[8], high[8]; // rows 0-7 and 8-15: 8 steps each after the transpose
            for (std::size_t r = 0; r < 8; ++r) {
                low[r]  = _mm256_castsi256_ps(load32(q + r * 256 + g * 32));
                high[r] = _mm256_castsi256_ps(load32(q + (r + 8) * 256 + g * 32));
            }
            transpose8(low);
            transpose8(high);
            for (std::size_t h = 0; h < halves; ++h) {
                std::memcpy(dst, scale + 32 * g + 16 * h, 64);
                std::memcpy(dst + 64, offset + 32 * g + 16 * h, 64);
                dst += 128;
                for (std::size_t s = 0; s < n_steps; ++s, dst += 64) {
                    _mm256_storeu_ps(reinterpret_cast<float*>(dst), low[h * n_steps + s]);
                    _mm256_storeu_ps(reinterpret_cast<float*>(dst + 32), high[h * n_steps + s]);
                }
            }
        }
    }
}

template <std::size_t M, bool Half>
void decoded_rows(const ActBlockQ8* a, std::size_t stride, const std::uint8_t* p, std::size_t nb, float* c, std::size_t ldc, bool first) {
#define DREX_ROWS(DO) \
    DO(0) if constexpr (M > 1) { DO(1) } if constexpr (M > 2) { DO(2) } if constexpr (M > 3) { DO(3) } \
    if constexpr (M > 4) { DO(4) } if constexpr (M > 5) { DO(5) } if constexpr (M > 6) { DO(6) } if constexpr (M > 7) { DO(7) } \
    if constexpr (M > 8) { DO(8) } if constexpr (M > 9) { DO(9) } if constexpr (M > 10) { DO(10) } if constexpr (M > 11) { DO(11) }
    constexpr std::size_t halves = Half ? 2 : 1, n_steps = 8 / halves;
    __m512 f0 = _mm512_setzero_ps(), f1 = f0, f2 = f0, f3 = f0, f4 = f0, f5 = f0, f6 = f0, f7 = f0, f8 = f0, f9 = f0, f10 = f0, f11 = f0;
#define DREX_LOAD(i) f##i = _mm512_loadu_ps(c + i * ldc);
    if (!first) { DREX_ROWS(DREX_LOAD) }
#undef DREX_LOAD
    for (std::size_t b = 0; b < nb; ++b, ++a)
        for (std::size_t h = 0; h < halves; ++h) {
            const __m512 scale = _mm512_loadu_ps(p), offset = _mm512_loadu_ps(p + 64);
            p += 128;
            __m512i x0 = _mm512_setzero_si512(), x1 = x0, x2 = x0, x3 = x0, x4 = x0, x5 = x0, x6 = x0, x7 = x0, x8 = x0, x9 = x0, x10 = x0, x11 = x0;
#define DREX_DOT(i) x##i = _mm512_dpbusd_epi32(x##i, w, _mm512_set1_epi32(reinterpret_cast<const std::int32_t*>(a[i * stride].qs)[h * n_steps + s]));
            for (std::size_t s = 0; s < n_steps; ++s, p += 64) {
                const __m512i w = load(p);
                DREX_ROWS(DREX_DOT)
            }
#undef DREX_DOT
#define DREX_ADD(i) f##i = _mm512_fmadd_ps(scale, _mm512_mul_ps(_mm512_cvtepi32_ps(x##i), _mm512_set1_ps(a[i * stride].d)), f##i); \
            f##i = _mm512_fmadd_ps(offset, _mm512_set1_ps(Half ? a[i * stride].d_half[h] : a[i * stride].d_sum8 * 0.125f), f##i);
            DREX_ROWS(DREX_ADD)
#undef DREX_ADD
        }
#define DREX_STORE(i) _mm512_storeu_ps(c + i * ldc, f##i);
    DREX_ROWS(DREX_STORE)
#undef DREX_STORE
#undef DREX_ROWS
}

template <bool Half>
void run_rows(const ActBlockQ8* a, std::size_t M, const std::uint8_t* p, std::size_t nb, float* c, std::size_t ldc) {
    using Fn = void (*)(const ActBlockQ8*, std::size_t, const std::uint8_t*, std::size_t, float*, std::size_t, bool);
    static constexpr Fn kFn[kDecodedRows + 1] = {nullptr, decoded_rows<1, Half>, decoded_rows<2, Half>, decoded_rows<3, Half>, decoded_rows<4, Half>,
        decoded_rows<5, Half>, decoded_rows<6, Half>, decoded_rows<7, Half>, decoded_rows<8, Half>, decoded_rows<9, Half>, decoded_rows<10, Half>,
        decoded_rows<11, Half>, decoded_rows<12, Half>};
    constexpr std::size_t bytes = Half ? 768 : 640, pass = 32; // 20-24 KB of weights
    for (std::size_t k = 0; k < nb; k += pass)
        for (std::size_t m = 0; m < M; m += kDecodedRows)
            kFn[M - m < kDecodedRows ? M - m : kDecodedRows](a + m * nb + k, nb, p + k * bytes, nb - k < pass ? nb - k : pass, c + m * ldc, ldc, k == 0);
}
void run_decoded(WeightFormat f, const ActBlockQ8* a, std::size_t M, const std::uint8_t* b0, const std::uint8_t*, std::size_t nb, float* c, std::size_t ldc) {
    (half_blocks(f) ? run_rows<true> : run_rows<false>)(a, M, b0, nb, c, ldc); // always 16 outputs: c has room for them
}

constexpr Int8PanelKernel kDecoded{"avx512_vnni_int8_12x16", nullptr, nullptr, decoded_bytes, decode_rows, run_decoded};

} // namespace
} // namespace drex::tile

#if defined(__clang__)
#  pragma clang attribute pop
#elif defined(__GNUC__)
#  pragma GCC pop_options
#endif

namespace drex::tile {
const CompactKernel* avx512_vnni_compact_kernel() { return avx512_kernel() != nullptr && cpu_has_avx512_vnni() ? &kKernel : nullptr; }
const Int8PanelKernel* avx512_vnni_int8_kernel() { return avx512_kernel() != nullptr && cpu_has_avx512_vnni() ? &kDecoded : nullptr; }
} // namespace drex::tile
#else
namespace drex::tile {
const CompactKernel* avx512_vnni_compact_kernel() { return nullptr; }
const Int8PanelKernel* avx512_vnni_int8_kernel() { return nullptr; }
}
#endif
