// Quantized weight rows as unsigned bytes with scale and offset, AVX2. Included by tile_avx2.cpp and int8_panels.inc
// inside an anonymous namespace.

inline std::uint16_t read_u16(const std::uint8_t* p) { std::uint16_t v; std::memcpy(&v, p, 2); return v; }
inline float read_half(const std::uint8_t* p) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(read_u16(p)))); }
inline __m256i load32(const void* p) { return _mm256_loadu_si256(static_cast<const __m256i*>(p)); }

inline void transpose8(__m256 r[8]) {
    __m256 t[8];
    for (int i = 0; i < 8; i += 2) {
        t[i]     = _mm256_unpacklo_ps(r[i], r[i + 1]);
        t[i + 1] = _mm256_unpackhi_ps(r[i], r[i + 1]);
    }
    __m256 u[8];
    for (int i = 0; i < 8; i += 4) {
        u[i]     = _mm256_shuffle_ps(t[i], t[i + 2], 0x44);
        u[i + 1] = _mm256_shuffle_ps(t[i], t[i + 2], 0xEE);
        u[i + 2] = _mm256_shuffle_ps(t[i + 1], t[i + 3], 0x44);
        u[i + 3] = _mm256_shuffle_ps(t[i + 1], t[i + 3], 0xEE);
    }
    for (int i = 0; i < 4; ++i) {
        r[i]     = _mm256_permute2f128_ps(u[i], u[i + 4], 0x20);
        r[i + 4] = _mm256_permute2f128_ps(u[i], u[i + 4], 0x31);
    }
}

inline __m256i nibbles_split(const std::uint8_t* p) { // low nibbles of 16 bytes, then high nibbles
    const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    return _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(v, 4), v), _mm256_set1_epi8(0x0F));
}
inline __m256i flag_16(__m256i bytes, __m256i bit) { return _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(bytes, bit), bit), _mm256_set1_epi8(16)); }
inline __m256i bits_to_16(std::uint32_t bits) { // bit i -> byte i = 16
    const __m256i spread = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(bits)),
        _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3));
    return flag_16(spread, _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ull)));
}
inline void k_scale_min(const std::uint8_t* s, int i, int& sc, int& mn) { // 6-bit scales and minimums of Q4_K / Q5_K
    if (i < 4) { sc = s[i] & 63; mn = s[i + 4] & 63; }
    else {
        sc = (s[i + 4] & 15) | ((s[i - 4] >> 6) << 4);
        mn = (s[i + 4] >> 4) | ((s[i] >> 6) << 4);
    }
}

// Calls put(k, q, d0, m0, d1, m1) for every 32 values [k0 + k, k0 + k + 32) of one row: value = q * d0 + m0 in the first
// 16 and q * d1 + m1 in the other 16. n is a multiple of 32; for K-quants k0 and n are multiples of 256.
template <typename Put>
inline bool read_blocks(WeightFormat f, const std::uint8_t* row, std::size_t k0, std::size_t n, Put& put) {
    switch (f) {
        case WeightFormat::GGUF_Q8_0: {
            const std::uint8_t* b = row + k0 / 32 * 34;
            for (std::size_t k = 0; k < n; k += 32, b += 34) {
                const float d = read_half(b); // signed bytes: flip the sign bit and take 128 off through the offset
                put(k, _mm256_xor_si256(load32(b + 2), _mm256_set1_epi8(static_cast<char>(0x80))), d, -128.0f * d, d, -128.0f * d);
            }
            return true;
        }
        case WeightFormat::GGUF_Q4_0: {
            const std::uint8_t* b = row + k0 / 32 * 18;
            for (std::size_t k = 0; k < n; k += 32, b += 18) { const float d = read_half(b); put(k, nibbles_split(b + 2), d, -8.0f * d, d, -8.0f * d); }
            return true;
        }
        case WeightFormat::GGUF_Q4_1: {
            const std::uint8_t* b = row + k0 / 32 * 20;
            for (std::size_t k = 0; k < n; k += 32, b += 20) { const float d = read_half(b), m = read_half(b + 2); put(k, nibbles_split(b + 4), d, m, d, m); }
            return true;
        }
        case WeightFormat::GGUF_Q5_0:
        case WeightFormat::GGUF_Q5_1: {
            const bool sym = f == WeightFormat::GGUF_Q5_0;
            const std::size_t head = sym ? 2 : 4, bytes = head + 20;
            const std::uint8_t* b = row + k0 / 32 * bytes;
            for (std::size_t k = 0; k < n; k += 32, b += bytes) {
                std::uint32_t hi; std::memcpy(&hi, b + head, 4);
                const float d = read_half(b), m = sym ? -16.0f * d : read_half(b + 2);
                put(k, _mm256_or_si256(nibbles_split(b + head + 4), bits_to_16(hi)), d, m, d, m);
            }
            return true;
        }
        case WeightFormat::GGUF_Q4_K:
        case WeightFormat::GGUF_Q5_K: {
            const bool five = f == WeightFormat::GGUF_Q5_K;
            const std::size_t bytes = five ? 176 : 144;
            const std::uint8_t* b = row + k0 / 256 * bytes;
            const __m256i nib = _mm256_set1_epi8(0x0F);
            for (std::size_t k = 0; k < n; k += 256, b += bytes) {
                const float d = read_half(b), dm = read_half(b + 2);
                const __m256i hb = five ? load32(b + 16) : _mm256_setzero_si256();
                const std::uint8_t* qs = b + (five ? 48 : 16);
                for (std::size_t g = 0; g < 4; ++g) {
                    int s0, m0, s1, m1;
                    k_scale_min(b + 4, static_cast<int>(2 * g), s0, m0);
                    k_scale_min(b + 4, static_cast<int>(2 * g + 1), s1, m1);
                    const __m256i q = load32(qs + 32 * g);
                    __m256i lo = _mm256_and_si256(q, nib), hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), nib);
                    if (five) {
                        lo = _mm256_or_si256(lo, flag_16(hb, _mm256_set1_epi8(static_cast<char>(1 << (2 * g)))));
                        hi = _mm256_or_si256(hi, flag_16(hb, _mm256_set1_epi8(static_cast<char>(2 << (2 * g)))));
                    }
                    const float d0 = d * static_cast<float>(s0), o0 = -dm * static_cast<float>(m0), d1 = d * static_cast<float>(s1), o1 = -dm * static_cast<float>(m1);
                    put(k + 64 * g, lo, d0, o0, d0, o0);
                    put(k + 64 * g + 32, hi, d1, o1, d1, o1);
                }
            }
            return true;
        }
        case WeightFormat::GGUF_Q6_K: {
            const std::uint8_t* b = row + k0 / 256 * 210;
            const __m256i nib = _mm256_set1_epi8(0x0F), two = _mm256_set1_epi8(0x30);
            for (std::size_t k = 0; k < n; k += 256, b += 210) {
                const float d = read_half(b + 208);
                float s[16];
                for (int i = 0; i < 16; ++i) s[i] = d * static_cast<float>(static_cast<std::int8_t>(b[192 + i]));
                for (std::size_t h = 0; h < 2; ++h) {
                    const __m256i l0 = load32(b + 64 * h), l1 = load32(b + 64 * h + 32), hb = load32(b + 128 + 32 * h);
                    const __m256i q[4] = {
                        _mm256_or_si256(_mm256_and_si256(l0, nib), _mm256_and_si256(_mm256_slli_epi16(hb, 4), two)),
                        _mm256_or_si256(_mm256_and_si256(l1, nib), _mm256_and_si256(_mm256_slli_epi16(hb, 2), two)),
                        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l0, 4), nib), _mm256_and_si256(hb, two)),
                        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 4), nib), _mm256_and_si256(_mm256_srli_epi16(hb, 2), two))};
                    for (std::size_t g = 0; g < 4; ++g) {
                        const float a = s[8 * h + 2 * g], c = s[8 * h + 2 * g + 1];
                        put(k + 128 * h + 32 * g, q[g], a, -32.0f * a, c, -32.0f * c);
                    }
                }
            }
            return true;
        }
        default: return false;
    }
}

inline bool has_block_reader(WeightFormat f) {
    switch (f) {
        case WeightFormat::GGUF_Q8_0: case WeightFormat::GGUF_Q4_0: case WeightFormat::GGUF_Q4_1: case WeightFormat::GGUF_Q5_0:
        case WeightFormat::GGUF_Q5_1: case WeightFormat::GGUF_Q4_K: case WeightFormat::GGUF_Q5_K: case WeightFormat::GGUF_Q6_K: return true;
        default: return false;
    }
}
