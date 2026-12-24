// Rows of 8-bit activations x 8-wide panels of unsigned weight bytes. Included by tile_avxvnni.cpp and tile_int8_avx2.cpp
// inside an anonymous namespace; each defines `Dot` first:
//   Dot::add(acc, w, a)   acc += w (unsigned bytes) * a (signed bytes), summed in groups of 4 bytes
//   Dot::sum(acc)         the 8 x int32 totals of one block
//   Dot::kMaxWeight       largest weight byte whose block totals cannot overflow
//
// 6 rows x 2 panels = 12 accumulators. Integer totals are exact and the float additions run block by block in K order,
// so one row and a batch give the same bits. A block starts with its 8 scales, then (except Q8) 8 offsets:
//   Q8     Q8_VNNI4: 32 values, bytes hold w + 128
//   Q4     Q4_VNNI4: 32 values, two per byte
//   Full   32 values                       panels decoded on the fly by decode_pair()
//   Half   16 values (Q6_K scales)         same

#include "drex/kernels/cpu/tile/blocks_avx2.inc"

enum class Kind { Q8, Q4, Full, Half };
constexpr std::size_t kRows = 6, kPassBlocks = 32;
constexpr std::size_t head_bytes(Kind k) { return k == Kind::Q8 ? 32 : 64; }
constexpr std::size_t steps(Kind k) { return k == Kind::Half ? 4 : 8; }                        // groups of 4 values per block
constexpr std::size_t block_bytes(Kind k) { return head_bytes(k) + (k == Kind::Q4 ? 4 : steps(k)) * 32; }

// int32 -> float for |total| < 2^22, which holds for every block (32 * 255 * 127 plus the offset): the integer is added to the bits of
// 1.5 * 2^23 and that number subtracted as a float. Both steps are exact, so the result is that of a conversion instruction, but
// they can use a port the multiplications leave free. Kernels whose totals start at an offset add kFloatBits there, for nothing.
constexpr int kFloatBits = 0x4B400000;
inline __m256 float_of_bits(__m256i total) { return _mm256_sub_ps(_mm256_castsi256_ps(total), _mm256_set1_ps(12582912.0f)); }
inline __m256 to_float(__m256i total) { return float_of_bits(_mm256_add_epi32(total, _mm256_set1_epi32(kFloatBits))); }

inline void finish_q8(float* out, __m256i total, const std::uint8_t* panel, float d, float d_sum128) {
    const __m256 t = to_float(Dot::sum(total)), dw = _mm256_loadu_ps(reinterpret_cast<const float*>(panel));
    _mm256_storeu_ps(out, _mm256_fmadd_ps(dw, _mm256_fmsub_ps(t, _mm256_set1_ps(d), _mm256_set1_ps(d_sum128)), _mm256_loadu_ps(out)));
}
inline void finish_offset(float* out, __m256i total, const std::uint8_t* panel, float d, float d_sum) {
    const float* scales = reinterpret_cast<const float*>(panel);
    const __m256 t = to_float(Dot::sum(total));
    const __m256 r = _mm256_fmadd_ps(_mm256_loadu_ps(scales), _mm256_mul_ps(t, _mm256_set1_ps(d)), _mm256_loadu_ps(out));
    _mm256_storeu_ps(out, _mm256_fmadd_ps(_mm256_loadu_ps(scales + 8), _mm256_set1_ps(d_sum), r));
}

// Weight bytes of step s
template <Kind K>
inline __m256i weights(const std::uint8_t* block, std::size_t s) {
    const std::uint8_t* q = block + head_bytes(K);
    if constexpr (K == Kind::Q4) {
        const __m256i v = load32(q + 32 * (s % 4));
        return _mm256_and_si256(s < 4 ? v : _mm256_srli_epi16(v, 4), _mm256_set1_epi8(0x0F));
    } else {
        return load32(q + 32 * s);
    }
}

template <std::size_t M, bool Two, Kind K>
void block_rows(const ActBlockQ8* a, std::size_t a_stride, const std::uint8_t* b0, const std::uint8_t* b1, std::size_t nb, float* c, std::size_t ldc, bool first) {
#define DREX_ROWS(DO) \
    DO(0) if constexpr (M > 1) { DO(1) } if constexpr (M > 2) { DO(2) } if constexpr (M > 3) { DO(3) } if constexpr (M > 4) { DO(4) } if constexpr (M > 5) { DO(5) }
    constexpr std::size_t bytes = block_bytes(K), halves = K == Kind::Half ? 2 : 1;
    if (first) for (std::size_t m = 0; m < M; ++m) std::memset(c + m * ldc, 0, (Two ? 16 : 8) * sizeof(float));
    for (std::size_t b = 0; b < nb; ++b, ++a)
        for (std::size_t half = 0; half < halves; ++half, b0 += bytes, b1 += Two ? bytes : 0) {
            if constexpr (K == Kind::Q8 || K == Kind::Q4) // weights in memory; decoded panels are already in the cache
                for (std::size_t off = 0; off < bytes; off += 64) {
                    _mm_prefetch(reinterpret_cast<const char*>(b0 + 4 * bytes + off), _MM_HINT_T0);
                    if constexpr (Two) _mm_prefetch(reinterpret_cast<const char*>(b1 + 4 * bytes + off), _MM_HINT_T0);
                }
            __m256i x0 = _mm256_setzero_si256(), x1 = x0, x2 = x0, x3 = x0, x4 = x0, x5 = x0, y0 = x0, y1 = x0, y2 = x0, y3 = x0, y4 = x0, y5 = x0;
#define DREX_DOT(i) { \
                const __m256i q = _mm256_castps_si256(_mm256_broadcast_ss(reinterpret_cast<const float*>(a[i * a_stride].qs + 16 * half + 4 * s))); \
                x##i = Dot::add(x##i, u, q); \
                if constexpr (Two) y##i = Dot::add(y##i, v, q); }
            for (std::size_t s = 0; s < steps(K); ++s) {
                const __m256i u = weights<K>(b0, s);
                const __m256i v = Two ? weights<K>(b1, s) : u;
                DREX_ROWS(DREX_DOT)
            }
#undef DREX_DOT
#define DREX_FINISH(i) { \
                const ActBlockQ8& act = a[i * a_stride]; \
                if constexpr (K == Kind::Q8) { \
                    finish_q8(c + i * ldc, x##i, b0, act.d, act.d_sum128); \
                    if constexpr (Two) finish_q8(c + i * ldc + 8, y##i, b1, act.d, act.d_sum128); \
                } else { \
                    const float d_sum = K == Kind::Half ? act.d_half[half] : act.d_sum8 * 0.125f; \
                    finish_offset(c + i * ldc, x##i, b0, act.d, d_sum); \
                    if constexpr (Two) finish_offset(c + i * ldc + 8, y##i, b1, act.d, d_sum); \
                } }
            DREX_ROWS(DREX_FINISH)
#undef DREX_FINISH
        }
#undef DREX_ROWS
}

template <Kind K>
void run_panels(const ActBlockQ8* a, std::size_t M, const std::uint8_t* b0, const std::uint8_t* b1, std::size_t nb, float* c, std::size_t ldc) {
    using Fn = void (*)(const ActBlockQ8*, std::size_t, const std::uint8_t*, const std::uint8_t*, std::size_t, float*, std::size_t, bool);
    static constexpr Fn kTwo[kRows + 1] = {nullptr, block_rows<1, true, K>, block_rows<2, true, K>, block_rows<3, true, K>,
                                           block_rows<4, true, K>, block_rows<5, true, K>, block_rows<6, true, K>};
    static constexpr Fn kOne[kRows + 1] = {nullptr, block_rows<1, false, K>, block_rows<2, false, K>, block_rows<3, false, K>,
                                           block_rows<4, false, K>, block_rows<5, false, K>, block_rows<6, false, K>};
    const Fn* fn = b1 != nullptr ? kTwo : kOne;
    const std::size_t bytes = block_bytes(K) * (K == Kind::Half ? 2 : 1), pass = M > 1 ? kPassBlocks : nb;
    for (std::size_t k = 0; k < nb; k += pass) {
        const std::size_t n = nb - k < pass ? nb - k : pass;
        for (std::size_t m = 0; m < M; m += kRows)
            fn[M - m < kRows ? M - m : kRows](a + m * nb + k, nb, b0 + k * bytes, b1 != nullptr ? b1 + k * bytes : nullptr, n, c + m * ldc, ldc, k == 0);
    }
}

// ---- decoding on the fly ----

struct PutBytes { // row `lane` of a staged group of 8 rows
    std::uint8_t* q;      // [8][256]
    float* scale;         // [8 blocks][2 halves][8 lanes], same for offset
    float* offset;
    std::size_t lane;
    void operator()(std::size_t k, __m256i v, float d0, float m0, float d1, float m1) const {
        _mm256_store_si256(reinterpret_cast<__m256i*>(q + lane * 256 + k), v);
        const std::size_t at = k / 32 * 16 + lane;
        scale[at] = d0; scale[at + 8] = d1;
        offset[at] = m0; offset[at + 8] = m1;
    }
};

inline Kind decoded_kind(WeightFormat f) { return f == WeightFormat::GGUF_Q6_K ? Kind::Half : Kind::Full; }

std::size_t decoded_bytes(WeightFormat f, std::size_t cols) {
    const unsigned largest = f == WeightFormat::GGUF_Q8_0 ? 255 : f == WeightFormat::GGUF_Q6_K ? 63
                           : f == WeightFormat::GGUF_Q5_0 || f == WeightFormat::GGUF_Q5_1 || f == WeightFormat::GGUF_Q5_K ? 31 : 15;
    const std::size_t unit = f == WeightFormat::GGUF_Q4_K || f == WeightFormat::GGUF_Q5_K || f == WeightFormat::GGUF_Q6_K ? 256 : 32;
    if (!has_block_reader(f) || largest > Dot::kMaxWeight || cols % unit != 0) return 0;
    return cols / 32 * (decoded_kind(f) == Kind::Half ? 2 * block_bytes(Kind::Half) : block_bytes(Kind::Full));
}

void decode_panel8(const PanelSource& src, std::uint8_t* dst) {
    alignas(32) std::uint8_t q[8 * 256];
    alignas(32) float scale[8 * 16], offset[8 * 16];
    if (src.rows < 8) { std::memset(q, 0, sizeof(q)); std::memset(scale, 0, sizeof(scale)); std::memset(offset, 0, sizeof(offset)); }
    const bool half = decoded_kind(src.format) == Kind::Half;
    for (std::size_t k = 0; k < src.cols; k += 256) {
        const std::size_t n = src.cols - k < 256 ? src.cols - k : 256;
        const PanelSource::Ahead ahead = src.ahead(k, 256, 8);
        for (std::size_t r = 0; r < src.rows; ++r) {
            const std::uint8_t* row = src.data + r * src.row_bytes;
            for (std::size_t p = 0; p < ahead.bytes; p += 64) _mm_prefetch(reinterpret_cast<const char*>(row + ahead.at + p), _MM_HINT_T0);
            PutBytes put{q, scale, offset, r};
            read_blocks(src.format, row, k, n, put);
        }
        for (std::size_t b = 0; b < n / 32; ++b) {
            __m256 g[8];
            for (std::size_t r = 0; r < 8; ++r) g[r] = _mm256_castsi256_ps(load32(q + r * 256 + b * 32));
            transpose8(g);
            for (std::size_t h = 0; h < (half ? 2u : 1u); ++h) {
                std::memcpy(dst, scale + b * 16 + h * 8, 32);
                std::memcpy(dst + 32, offset + b * 16 + h * 8, 32);
                dst += 64;
                for (std::size_t s = 0; s < (half ? 4u : 8u); ++s, dst += 32) _mm256_storeu_ps(reinterpret_cast<float*>(dst), g[4 * h + s]);
            }
        }
    }
}

void decode_pair(const PanelSource& src, std::uint8_t* dst) {
    PanelSource part = src;
    part.rows = src.rows < 8 ? src.rows : 8;
    decode_panel8(part, dst);
    if (src.rows <= 8) return;
    part.data = src.data + 8 * src.row_bytes;
    part.rows = src.rows - 8;
    decode_panel8(part, dst + decoded_bytes(src.format, src.cols));
}

void run_decoded(WeightFormat f, const ActBlockQ8* a, std::size_t M, const std::uint8_t* b0, const std::uint8_t* b1, std::size_t nb, float* c, std::size_t ldc) {
    (decoded_kind(f) == Kind::Half ? run_panels<Kind::Half> : run_panels<Kind::Full>)(a, M, b0, b1, nb, c, ldc);
}
