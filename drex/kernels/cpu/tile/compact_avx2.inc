// Kernels for compact panels (compact_panels.hpp) with 256-bit integers: up to 6 rows x 16 outputs. Included after
// int8_panels.inc, inside the same anonymous namespace; uses its `Dot`.

// Where a kernel finds the activations of row i in the current block of 32 columns: rows of blocks, or an interleaved strip
struct RowActs {
    const ActBlockQ8* a;
    std::size_t stride;
    const std::int32_t* step(std::size_t i, std::size_t s) const { return reinterpret_cast<const std::int32_t*>(a[i * stride].qs) + s; }
    float scale(std::size_t i) const { return a[i * stride].d; }
    // Totals start at minus the offset of the weights (128 or 8) times the sum of the activations
    __m256i start(std::size_t i, bool eight) const { return _mm256_set1_epi32(-(eight ? a[i * stride].sum128 : a[i * stride].sum8)); }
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
    __m256i start(std::size_t i, bool eight) const { return _mm256_set1_epi32((reinterpret_cast<const std::int32_t*>(p) + (eight ? ActStrip::kStart8 : ActStrip::kStart4) * R)[i]); }
    float scaled_sum(std::size_t i) const { return field(ActStrip::kScaledSum)[i]; }
    float half(std::size_t i, std::size_t h) const { return field(ActStrip::kHalf0 + h)[i]; }
    void next() { p += ActStrip::block_bytes(R); }
};

inline __m256 lane_bytes(const std::uint8_t* p) { return _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p)))); }
inline __m256 lane_sbytes(const std::uint8_t* p) { return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p)))); }
inline __m256 lane_halves(const std::uint8_t* p) { return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))); }

// Weight bytes of step s: nibbles, plus one or two high bits moved to bit 4
template <WeightFormat F>
inline __m256i compact_weights(const std::uint8_t* high, const std::uint8_t* low, std::size_t s) {
    const __m256i raw = load32(low + 32 * (s % 4)), nib = _mm256_and_si256(s < 4 ? raw : _mm256_srli_epi16(raw, 4), _mm256_set1_epi8(0x0F));
    if constexpr (F == WeightFormat::Q4_K_PANELS) return nib;
    const bool five = F == WeightFormat::Q5_K_PANELS;
    const __m256i h = load32(five ? high : high + 32 * (s / 4));
    const int bit = static_cast<int>(five ? s : 2 * (s % 4));
    const __m256i at4 = bit < 4 ? _mm256_sll_epi16(h, _mm_cvtsi32_si128(4 - bit)) : _mm256_srl_epi16(h, _mm_cvtsi32_si128(bit - 4));
    return _mm256_or_si256(nib, _mm256_and_si256(at4, _mm256_set1_epi8(five ? 0x10 : 0x30)));
}

inline void add_scaled(float* out, __m256i total, __m256 scale, float d, __m256 offset, float d_sum) {
    const __m256 r = _mm256_fmadd_ps(scale, _mm256_mul_ps(to_float(Dot::sum(total)), _mm256_set1_ps(d)), _mm256_loadu_ps(out));
    _mm256_storeu_ps(out, _mm256_fnmadd_ps(offset, _mm256_set1_ps(d_sum), r));
}

// The weight bytes of `blocks` blocks of one panel, [blocks][8 groups][8 steps][32]: with many rows, the bits are put together once
template <WeightFormat F>
void unpack_steps(const std::uint8_t* p, std::size_t blocks, std::uint8_t* out) {
    constexpr CompactBlock B = compact_block(F, 8);
    for (std::size_t b = 0; b < blocks; ++b, p += B.bytes)
        for (std::size_t g = 0; g < 8; ++g) {
            const std::uint8_t* at = p + B.groups + g * B.group_bytes;
            for (std::size_t s = 0; s < 8; ++s, out += 32) _mm256_store_si256(reinterpret_cast<__m256i*>(out), compact_weights<F>(at, at + B.low, s));
        }
}

// `bytes`: unpack_steps() of the first panel and, `kUnpacked` later, of the second one; null = read the panels
constexpr std::size_t kUnpackedBlocks = 4, kUnpacked = kUnpackedBlocks * 8 * 8 * 32;
template <std::size_t M, bool Two, WeightFormat F, typename Acts>
void compact_rows(Acts a, const std::uint8_t* p0, std::size_t panel_bytes, std::size_t blocks, float* c, std::size_t ldc, bool first,
                  const std::uint8_t* bytes) {
#define DREX_ROWS(DO) \
    DO(0) if constexpr (M > 1) { DO(1) } if constexpr (M > 2) { DO(2) } if constexpr (M > 3) { DO(3) } if constexpr (M > 4) { DO(4) } if constexpr (M > 5) { DO(5) }
    constexpr CompactBlock B = compact_block(F, 8);
    constexpr bool six = F == WeightFormat::Q6_K_PANELS;
    constexpr std::size_t parts = six ? 2 : 1, per_part = 8 / parts; // Q6_K has one scale per 16 columns
    if (first) for (std::size_t m = 0; m < M; ++m) std::memset(c + m * ldc, 0, (Two ? 16 : 8) * sizeof(float));
    const std::uint8_t* p1 = p0 + panel_bytes;
    for (std::size_t b = 0; b < blocks; ++b, p0 += B.bytes, p1 += B.bytes) {
        if (bytes == nullptr) for (std::size_t off = 0; off < B.bytes; off += 64) {
            _mm_prefetch(reinterpret_cast<const char*>(p0 + 2048 + off), _MM_HINT_T0);
            if constexpr (Two) _mm_prefetch(reinterpret_cast<const char*>(p1 + 2048 + off), _MM_HINT_T0);
        }
        const __m256 d0 = lane_halves(p0), d1 = Two ? lane_halves(p1) : d0;
        const __m256 m0 = six ? d0 : lane_halves(p0 + 16), m1 = six || !Two ? m0 : lane_halves(p1 + 16);
        for (std::size_t g = 0; g < 8; ++g, a.next()) {
            const std::size_t at = B.groups + g * B.group_bytes;
            for (std::size_t part = 0; part < parts; ++part) {
                __m256i x0 = _mm256_setzero_si256(), x1 = x0, x2 = x0, x3 = x0, x4 = x0, x5 = x0, y0 = x0, y1 = x0, y2 = x0, y3 = x0, y4 = x0, y5 = x0;
#define DREX_DOT(i) { \
                    const __m256i q = _mm256_castps_si256(_mm256_broadcast_ss(reinterpret_cast<const float*>(a.step(i, s)))); \
                    x##i = Dot::add(x##i, u, q); \
                    if constexpr (Two) y##i = Dot::add(y##i, v, q); }
                for (std::size_t s = part * per_part; s < (part + 1) * per_part; ++s) {
                    const std::uint8_t* w = bytes + ((b * 8 + g) * 8 + s) * 32;
                    const __m256i u = bytes != nullptr ? load32(w) : compact_weights<F>(p0 + at, p0 + at + B.low, s);
                    const __m256i v = !Two ? u : bytes != nullptr ? load32(w + kUnpacked) : compact_weights<F>(p1 + at, p1 + at + B.low, s);
                    DREX_ROWS(DREX_DOT)
                }
#undef DREX_DOT
                const std::size_t row = 8 * (parts * g + part);
                const __m256 s0 = _mm256_mul_ps(d0, six ? lane_sbytes(p0 + B.scales + row) : lane_bytes(p0 + B.scales + row));
                const __m256 s1 = !Two ? s0 : _mm256_mul_ps(d1, six ? lane_sbytes(p1 + B.scales + row) : lane_bytes(p1 + B.scales + row));
                // Q6_K values are offset by 32 times their scale; the others have offsets of their own
                const __m256 o0 = six ? _mm256_mul_ps(s0, _mm256_set1_ps(32.0f)) : _mm256_mul_ps(m0, lane_bytes(p0 + B.mins + row));
                const __m256 o1 = !Two ? o0 : six ? _mm256_mul_ps(s1, _mm256_set1_ps(32.0f)) : _mm256_mul_ps(m1, lane_bytes(p1 + B.mins + row));
#define DREX_ADD(i) { \
                    const float d = a.scale(i), d_sum = six ? a.half(i, part) : a.scaled_sum(i); \
                    add_scaled(c + i * ldc, x##i, s0, d, o0, d_sum); \
                    if constexpr (Two) add_scaled(c + i * ldc + 8, y##i, s1, d, o1, d_sum); }
                DREX_ROWS(DREX_ADD)
#undef DREX_ADD
            }
        }
    }
#undef DREX_ROWS
}

inline RowActs acts_at(const ActBlockQ8* a, std::size_t nb, std::size_t m, std::size_t block) { return {a + m * nb + block, nb}; }
inline StripActs<kRows> acts_at(const std::uint8_t* strips, std::size_t nb, std::size_t m, std::size_t block) {
    return {strips + (m / kRows * nb + block) * ActStrip::block_bytes(kRows)};
}
inline std::size_t least(std::size_t a, std::size_t b) { return a < b ? a : b; }

// `a`: rows of blocks or strips
template <WeightFormat F, typename Acts, typename Source>
void run_compact_from(Source a, std::size_t M, const std::uint8_t* p, std::size_t panels, std::size_t nb, float* c, std::size_t ldc) {
    using Fn = void (*)(Acts, const std::uint8_t*, std::size_t, std::size_t, float*, std::size_t, bool, const std::uint8_t*);
    static constexpr Fn kTwo[kRows + 1] = {nullptr, compact_rows<1, true, F, Acts>, compact_rows<2, true, F, Acts>, compact_rows<3, true, F, Acts>,
                                           compact_rows<4, true, F, Acts>, compact_rows<5, true, F, Acts>, compact_rows<6, true, F, Acts>};
    static constexpr Fn kOne[kRows + 1] = {nullptr, compact_rows<1, false, F, Acts>, compact_rows<2, false, F, Acts>, compact_rows<3, false, F, Acts>,
                                           compact_rows<4, false, F, Acts>, compact_rows<5, false, F, Acts>, compact_rows<6, false, F, Acts>};
    const std::size_t blocks = nb / 8, bytes = blocks * compact_block(F, 8).bytes, one = compact_block(F, 8).bytes;
    const bool unpack = M > 2 * kRows;
    const std::size_t pass = unpack ? kUnpackedBlocks : M > 1 ? 8 : blocks;
    alignas(32) std::uint8_t steps[2 * kUnpacked];
    for (std::size_t n = 0; n < panels;) {
        const bool two = M > 1 && n + 2 <= panels; // one token reads a single stream
        for (std::size_t k = 0; k < blocks; k += pass) {
            const std::size_t count = least(blocks - k, pass);
            if (unpack) {
                unpack_steps<F>(p + n * bytes + k * one, count, steps);
                if (two) unpack_steps<F>(p + (n + 1) * bytes + k * one, count, steps + kUnpacked);
            }
            for (std::size_t m = 0; m < M; m += kRows)
                (two ? kTwo : kOne)[least(M - m, kRows)](acts_at(a, nb, m, 8 * k), p + n * bytes + k * one, bytes, count, c + m * ldc + 8 * n, ldc, k == 0, unpack ? steps : nullptr);
        }
        n += two ? 2 : 1;
    }
}
template <WeightFormat F>
void run_compact(const ActBlockQ8* a, std::size_t M, const std::uint8_t* p, std::size_t panels, std::size_t nb, float* c, std::size_t ldc) {
    run_compact_from<F, RowActs>(a, M, p, panels, nb, c, ldc);
}
template <WeightFormat F>
void run_compact_strips(const std::uint8_t* a, std::size_t M, const std::uint8_t* p, std::size_t panels, std::size_t nb, float* c, std::size_t ldc) {
    run_compact_from<F, StripActs<kRows>>(a, M, p, panels, nb, c, ldc);
}

// Q8_0 and Q4_0: one scale per 32 columns. The offset of the weights (128 or 8) leaves through the integer totals.
template <std::size_t M, bool Two, bool Eight, typename Acts>
void plain_rows(Acts a, const std::uint8_t* p0, std::size_t panel_bytes, std::size_t blocks, float* c, std::size_t ldc, bool first) {
#define DREX_ROWS(DO) \
    DO(0) if constexpr (M > 1) { DO(1) } if constexpr (M > 2) { DO(2) } if constexpr (M > 3) { DO(3) } if constexpr (M > 4) { DO(4) } if constexpr (M > 5) { DO(5) }
    constexpr std::size_t bytes = 16 + (Eight ? 256 : 128);
    if (first) for (std::size_t m = 0; m < M; ++m) std::memset(c + m * ldc, 0, (Two ? 16 : 8) * sizeof(float));
    const std::uint8_t* p1 = p0 + panel_bytes;
    const __m256i nibble = _mm256_set1_epi8(0x0F);
    for (std::size_t b = 0; b < blocks; ++b, a.next(), p0 += bytes, p1 += bytes) {
        for (std::size_t off = 0; off < bytes; off += 64) {
            _mm_prefetch(reinterpret_cast<const char*>(p0 + 2048 + off), _MM_HINT_T0);
            if constexpr (Two) _mm_prefetch(reinterpret_cast<const char*>(p1 + 2048 + off), _MM_HINT_T0);
        }
        __m256i x0 = _mm256_setzero_si256(), x1 = x0, x2 = x0, x3 = x0, x4 = x0, x5 = x0, y0 = x0, y1 = x0, y2 = x0, y3 = x0, y4 = x0, y5 = x0;
        constexpr bool wide = Dot::kMaxWeight == 255; // totals of 16 bits have no room for the offset
#define DREX_START(i) x##i = y##i = _mm256_add_epi32(a.start(i, Eight), _mm256_set1_epi32(kFloatBits));
        if constexpr (wide) { DREX_ROWS(DREX_START) }
#undef DREX_START
#define DREX_DOT(i) { \
            const __m256i q = _mm256_castps_si256(_mm256_broadcast_ss(reinterpret_cast<const float*>(a.step(i, s)))); \
            x##i = Dot::add(x##i, u, q); \
            if constexpr (Two) y##i = Dot::add(y##i, v, q); }
        for (std::size_t s = 0; s < 8; ++s) {
            const std::size_t at = 16 + 32 * (Eight ? s : s % 4);
            __m256i u = load32(p0 + at), v = Two ? load32(p1 + at) : u;
            if constexpr (!Eight) {
                if (s >= 4) { u = _mm256_srli_epi16(u, 4); v = _mm256_srli_epi16(v, 4); }
                u = _mm256_and_si256(u, nibble);
                v = _mm256_and_si256(v, nibble);
            }
            DREX_ROWS(DREX_DOT)
        }
#undef DREX_DOT
        const __m256 d0 = lane_halves(p0), d1 = Two ? lane_halves(p1) : d0;
#define DREX_ADD(i) { \
            const __m256 scale = _mm256_set1_ps(a.scale(i)); \
            float* out = c + i * ldc; \
            _mm256_storeu_ps(out, _mm256_fmadd_ps(d0, _mm256_mul_ps((wide ? float_of_bits(x##i) : to_float(_mm256_add_epi32(Dot::sum(x##i), a.start(i, Eight)))), scale), _mm256_loadu_ps(out))); \
            if constexpr (Two) _mm256_storeu_ps(out + 8, _mm256_fmadd_ps(d1, _mm256_mul_ps((wide ? float_of_bits(y##i) : to_float(_mm256_add_epi32(Dot::sum(y##i), a.start(i, Eight)))), scale), _mm256_loadu_ps(out + 8))); }
        DREX_ROWS(DREX_ADD)
#undef DREX_ADD
    }
#undef DREX_ROWS
}

template <bool Eight, typename Acts, typename Source>
void run_plain_from(Source a, std::size_t M, const std::uint8_t* p, std::size_t panels, std::size_t nb, float* c, std::size_t ldc) {
    using Fn = void (*)(Acts, const std::uint8_t*, std::size_t, std::size_t, float*, std::size_t, bool);
    static constexpr Fn kTwo[kRows + 1] = {nullptr, plain_rows<1, true, Eight, Acts>, plain_rows<2, true, Eight, Acts>, plain_rows<3, true, Eight, Acts>,
                                           plain_rows<4, true, Eight, Acts>, plain_rows<5, true, Eight, Acts>, plain_rows<6, true, Eight, Acts>};
    static constexpr Fn kOne[kRows + 1] = {nullptr, plain_rows<1, false, Eight, Acts>, plain_rows<2, false, Eight, Acts>, plain_rows<3, false, Eight, Acts>,
                                           plain_rows<4, false, Eight, Acts>, plain_rows<5, false, Eight, Acts>, plain_rows<6, false, Eight, Acts>};
    constexpr std::size_t block = 16 + (Eight ? 256 : 128);
    const std::size_t bytes = nb * block, pass = M > 1 ? (Eight ? 32 : 64) : nb;
    for (std::size_t n = 0; n < panels;) {
        const bool two = M > 1 && n + 2 <= panels; // one token reads a single stream
        for (std::size_t k = 0; k < nb; k += pass)
            for (std::size_t m = 0; m < M; m += kRows)
                (two ? kTwo : kOne)[least(M - m, kRows)](acts_at(a, nb, m, k), p + n * bytes + k * block, bytes, least(nb - k, pass), c + m * ldc + 8 * n, ldc, k == 0);
        n += two ? 2 : 1;
    }
}
template <bool Eight>
void run_plain(const ActBlockQ8* a, std::size_t M, const std::uint8_t* p, std::size_t panels, std::size_t nb, float* c, std::size_t ldc) {
    run_plain_from<Eight, RowActs>(a, M, p, panels, nb, c, ldc);
}
template <bool Eight>
void run_plain_strips(const std::uint8_t* a, std::size_t M, const std::uint8_t* p, std::size_t panels, std::size_t nb, float* c, std::size_t ldc) {
    run_plain_from<Eight, StripActs<kRows>>(a, M, p, panels, nb, c, ldc);
}
