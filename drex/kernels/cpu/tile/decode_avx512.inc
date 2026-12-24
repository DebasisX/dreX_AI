// Weight rows -> 16-lane panels with AVX-512. Included by tile_amx.cpp and tile_avx512.cpp inside an
// anonymous namespace; each defines `Elem` and `put32` (32 floats -> 32 stored elements) first.

inline std::uint16_t read_u16(const std::uint8_t* p) { std::uint16_t v; std::memcpy(&v, p, 2); return v; }
inline float read_half(const std::uint8_t* p) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(read_u16(p)))); }

inline void transpose16(__m512i r[16]) {
    __m512i t[16];
    for (int i = 0; i < 16; i += 2) {
        t[i]     = _mm512_unpacklo_epi32(r[i], r[i + 1]);
        t[i + 1] = _mm512_unpackhi_epi32(r[i], r[i + 1]);
    }
    for (int i = 0; i < 16; i += 4) {
        r[i]     = _mm512_unpacklo_epi64(t[i], t[i + 2]);
        r[i + 1] = _mm512_unpackhi_epi64(t[i], t[i + 2]);
        r[i + 2] = _mm512_unpacklo_epi64(t[i + 1], t[i + 3]);
        r[i + 3] = _mm512_unpackhi_epi64(t[i + 1], t[i + 3]);
    }
    for (int i = 0; i < 4; ++i) {
        t[i]      = _mm512_shuffle_i32x4(r[i], r[i + 4], 0x88);
        t[i + 4]  = _mm512_shuffle_i32x4(r[i], r[i + 4], 0xdd);
        t[i + 8]  = _mm512_shuffle_i32x4(r[i + 8], r[i + 12], 0x88);
        t[i + 12] = _mm512_shuffle_i32x4(r[i + 8], r[i + 12], 0xdd);
    }
    for (int i = 0; i < 4; ++i) {
        r[i]      = _mm512_shuffle_i32x4(t[i], t[i + 8], 0x88);
        r[i + 8]  = _mm512_shuffle_i32x4(t[i], t[i + 8], 0xdd);
        r[i + 4]  = _mm512_shuffle_i32x4(t[i + 4], t[i + 12], 0x88);
        r[i + 12] = _mm512_shuffle_i32x4(t[i + 4], t[i + 12], 0xdd);
    }
}

// value = q * d + m, 32 values
inline void put_linear(Elem* out, __m256i q_u8, __m512 d0, __m512 m0, __m512 d1, __m512 m1) {
    const __m512 a = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(q_u8)));
    const __m512 b = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(q_u8, 1)));
    put32(out, _mm512_fmadd_ps(a, d0, m0), _mm512_fmadd_ps(b, d1, m1));
}
inline void put_linear(Elem* out, __m256i q_u8, float d, float m) {
    const __m512 dv = _mm512_set1_ps(d), mv = _mm512_set1_ps(m);
    put_linear(out, q_u8, dv, mv, dv, mv);
}
inline __m256i nibbles_split(const std::uint8_t* p) { // low nibbles of 16 bytes, then high nibbles
    const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    return _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(v, 4), v), _mm256_set1_epi8(0x0F));
}
inline __m256i load32(const std::uint8_t* p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); }
inline __m256i bits_to_16(std::uint32_t bits) { return _mm256_maskz_set1_epi8(static_cast<__mmask32>(bits), 16); }
inline void k_scale_min(const std::uint8_t* s, int i, int& sc, int& mn) { // 6-bit scales and minimums of Q4_K / Q5_K
    if (i < 4) { sc = s[i] & 63; mn = s[i + 4] & 63; }
    else {
        sc = (s[i + 4] & 15) | ((s[i - 4] >> 6) << 4);
        mn = (s[i + 4] >> 4) | ((s[i] >> 6) << 4);
    }
}

// Values [k0, k0 + n) of one row; n is a multiple of 32 and, for K-quants, k0 and n of 256
inline bool decode_row(WeightFormat f, const std::uint8_t* row, std::size_t k0, std::size_t n, Elem* out) {
    switch (f) {
        case WeightFormat::F32: {
            const float* s = reinterpret_cast<const float*>(row) + k0;
            for (std::size_t k = 0; k < n; k += 32) put32(out + k, _mm512_loadu_ps(s + k), _mm512_loadu_ps(s + k + 16));
            return true;
        }
        case WeightFormat::F16: {
            const std::uint8_t* s = row + k0 * 2;
            for (std::size_t k = 0; k < n; k += 32)
                put32(out + k, _mm512_cvtph_ps(load32(s + 2 * k)), _mm512_cvtph_ps(load32(s + 2 * k + 32)));
            return true;
        }
        case WeightFormat::GGUF_Q8_0: {
            const std::uint8_t* b = row + k0 / 32 * 34;
            for (std::size_t k = 0; k < n; k += 32, b += 34) {
                const float d = read_half(b); // signed bytes: flip the sign bit and take 128 off through the offset
                put_linear(out + k, _mm256_xor_si256(load32(b + 2), _mm256_set1_epi8(static_cast<char>(0x80))), d, -128.0f * d);
            }
            return true;
        }
        case WeightFormat::GGUF_Q4_0: {
            const std::uint8_t* b = row + k0 / 32 * 18;
            for (std::size_t k = 0; k < n; k += 32, b += 18) { const float d = read_half(b); put_linear(out + k, nibbles_split(b + 2), d, -8.0f * d); }
            return true;
        }
        case WeightFormat::GGUF_Q4_1: {
            const std::uint8_t* b = row + k0 / 32 * 20;
            for (std::size_t k = 0; k < n; k += 32, b += 20) put_linear(out + k, nibbles_split(b + 4), read_half(b), read_half(b + 2));
            return true;
        }
        case WeightFormat::GGUF_Q5_0:
        case WeightFormat::GGUF_Q5_1: {
            const bool sym = f == WeightFormat::GGUF_Q5_0;
            const std::size_t head = sym ? 2 : 4, bytes = head + 20;
            const std::uint8_t* b = row + k0 / 32 * bytes;
            for (std::size_t k = 0; k < n; k += 32, b += bytes) {
                std::uint32_t hi; std::memcpy(&hi, b + head, 4);
                const float d = read_half(b);
                put_linear(out + k, _mm256_or_si256(nibbles_split(b + head + 4), bits_to_16(hi)), d, sym ? -16.0f * d : read_half(b + 2));
            }
            return true;
        }
        case WeightFormat::GGUF_Q4_K:
        case WeightFormat::GGUF_Q5_K: {
            const bool five = f == WeightFormat::GGUF_Q5_K;
            const std::size_t bytes = five ? 176 : 144;
            const std::uint8_t* b = row + k0 / 256 * bytes;
            const __m256i nib = _mm256_set1_epi8(0x0F);
            for (std::size_t k = 0; k < n; k += 256, b += bytes, out += 256) {
                const float d = read_half(b), dm = read_half(b + 2);
                const __m256i hb = five ? load32(b + 16) : _mm256_setzero_si256();
                const std::uint8_t* qs = b + (five ? 48 : 16);
                for (int g = 0; g < 4; ++g) {
                    int s0, m0, s1, m1;
                    k_scale_min(b + 4, 2 * g, s0, m0);
                    k_scale_min(b + 4, 2 * g + 1, s1, m1);
                    const __m256i q = load32(qs + 32 * g);
                    __m256i lo = _mm256_and_si256(q, nib), hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), nib);
                    if (five) {
                        lo = _mm256_or_si256(lo, bits_to_16(_mm256_test_epi8_mask(hb, _mm256_set1_epi8(static_cast<char>(1 << (2 * g))))));
                        hi = _mm256_or_si256(hi, bits_to_16(_mm256_test_epi8_mask(hb, _mm256_set1_epi8(static_cast<char>(2 << (2 * g))))));
                    }
                    put_linear(out + 64 * g, lo, d * static_cast<float>(s0), -dm * static_cast<float>(m0));
                    put_linear(out + 64 * g + 32, hi, d * static_cast<float>(s1), -dm * static_cast<float>(m1));
                }
            }
            return true;
        }
        case WeightFormat::GGUF_Q6_K: {
            const std::uint8_t* b = row + k0 / 256 * 210;
            const __m256i nib = _mm256_set1_epi8(0x0F), two = _mm256_set1_epi8(0x30);
            for (std::size_t k = 0; k < n; k += 256, b += 210, out += 256) {
                const __m512 sc = _mm512_mul_ps(_mm512_set1_ps(read_half(b + 208)),
                    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 192)))));
                alignas(64) float s[16];
                _mm512_store_ps(s, sc);
                for (int h = 0; h < 2; ++h) {
                    const __m256i l0 = load32(b + 64 * h), l1 = load32(b + 64 * h + 32), hb = load32(b + 128 + 32 * h);
                    const __m256i q[4] = {
                        _mm256_or_si256(_mm256_and_si256(l0, nib), _mm256_and_si256(_mm256_slli_epi16(hb, 4), two)),
                        _mm256_or_si256(_mm256_and_si256(l1, nib), _mm256_and_si256(_mm256_slli_epi16(hb, 2), two)),
                        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l0, 4), nib), _mm256_and_si256(hb, two)),
                        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 4), nib), _mm256_and_si256(_mm256_srli_epi16(hb, 2), two))};
                    for (int g = 0; g < 4; ++g) {
                        const float a = s[8 * h + 2 * g], c = s[8 * h + 2 * g + 1];
                        put_linear(out + 128 * h + 32 * g, q[g], _mm512_set1_ps(a), _mm512_set1_ps(-32.0f * a), _mm512_set1_ps(c), _mm512_set1_ps(-32.0f * c));
                    }
                }
            }
            return true;
        }
        default: return false;
    }
}

inline bool has_row_decoder(WeightFormat f) {
    switch (f) {
        case WeightFormat::F32: case WeightFormat::F16: case WeightFormat::GGUF_Q8_0: case WeightFormat::GGUF_Q4_0:
        case WeightFormat::GGUF_Q4_1: case WeightFormat::GGUF_Q5_0: case WeightFormat::GGUF_Q5_1:
        case WeightFormat::GGUF_Q4_K: case WeightFormat::GGUF_Q5_K: case WeightFormat::GGUF_Q6_K: return true;
        default: return false;
    }
}

// 16 staged rows of `n` elements -> panel rows. A panel row is 64 bytes in both panel types.
inline void stage_to_panel(const Elem* stage, std::size_t stage_ld, std::size_t n, Elem* dst) {
    constexpr std::size_t step = 64 / sizeof(Elem);
    __m512i r[16];
    for (std::size_t k = 0; k < n; k += step) {
        for (std::size_t i = 0; i < 16; ++i) r[i] = _mm512_loadu_si512(stage + i * stage_ld + k);
        transpose16(r);
        for (std::size_t i = 0; i < 16; ++i) _mm512_store_si512(dst + k * 16 + i * step, r[i]);
    }
}

inline bool decode_rows_to_panel(const PanelSource& src, std::size_t padded_k, Elem* dst) {
    if (!has_row_decoder(src.format)) return false;
    constexpr std::size_t kChunk = 256; // block size of the K-quants
    alignas(64) Elem stage[16 * kChunk];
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
            } else { // only F32 / F16 can end inside a group of 32
                const std::size_t es = src.format == WeightFormat::F32 ? 4 : 2;
                alignas(64) std::uint8_t tail[kChunk * 4] = {};
                std::memcpy(tail, row + k * es, have * es);
                decode_row(src.format, tail, 0, n, stage + r * kChunk);
            }
        }
        stage_to_panel(stage, kChunk, n, dst + k * 16);
    }
    return true;
}

// Q8_VNNI4 / Q4_VNNI4 blocks already hold 16 lanes of 4 consecutive values: no transpose needed.
// `emit(k, v0, v1, v2, v3)` stores panel columns k..k+3.
template <typename Emit>
inline bool decode_vnni4_panel(const PanelSource& src, Emit&& emit) {
    const bool q8 = src.format == WeightFormat::Q8_VNNI4;
    if (!q8 && src.format != WeightFormat::Q4_VNNI4) return false;
    const std::size_t nb = src.cols / 32, bytes = q8 ? 576 : 384;
    const __m512i low = _mm512_set1_epi32(q8 ? 0xFF : 0x0F);
    for (std::size_t b = 0; b < nb; ++b) {
        const std::uint8_t* p = src.data + b * bytes;
        const __m512 d = _mm512_loadu_ps(p);
        const __m512 m = q8 ? _mm512_mul_ps(d, _mm512_set1_ps(-128.0f)) : _mm512_loadu_ps(p + 64);
        const std::uint8_t* qs = p + (q8 ? 64 : 128);
        _mm_prefetch(reinterpret_cast<const char*>(p + 8 * bytes), _MM_HINT_T0);
        for (std::size_t q = 0; q < 8; ++q) {
            __m512i w = _mm512_loadu_si512(qs + 64 * (q8 ? q : q % 4));
            if (!q8 && q >= 4) w = _mm512_srli_epi32(w, 4);
            const auto val = [&](__m512i x) { return _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_and_si512(x, low)), d, m); };
            emit(b * 32 + q * 4, val(w), val(_mm512_srli_epi32(w, 8)), val(_mm512_srli_epi32(w, 16)), val(_mm512_srli_epi32(w, 24)));
        }
    }
    return true;
}

inline __m512 lane_halves(const std::uint8_t* p) { return _mm512_cvtph_ps(load32(p)); }
inline __m512 lane_bytes(const std::uint8_t* p, bool is_signed) {
    const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    return _mm512_cvtepi32_ps(is_signed ? _mm512_cvtepi8_epi32(v) : _mm512_cvtepu8_epi32(v));
}
inline __m512 byte_values(__m512i w, unsigned shift, __m512 scale, __m512 offset) { // byte `shift / 8` of every lane
    const __m512i v = _mm512_and_si512(_mm512_srl_epi32(w, _mm_cvtsi32_si128(static_cast<int>(shift))), _mm512_set1_epi32(0xFF));
    return _mm512_fmadd_ps(_mm512_cvtepi32_ps(v), scale, offset);
}

// Compact panels (compact_panels.hpp) with 16 lanes: like the VNNI-4 blocks, 4 consecutive values per lane
template <typename Emit>
inline bool decode_compact_panel(const PanelSource& src, Emit&& emit) {
    if (!is_compact(src.format)) return false;
    const CompactBlock B = compact_block(src.format, 16);
    if (compact_cols(src.format) == 32) {
        const bool eight = src.format == WeightFormat::Q8_0_PANELS;
        const std::uint8_t* p = src.data;
        for (std::size_t k = 0; k < src.cols; k += 32, p += B.bytes) {
            for (std::size_t off = 0; off < B.bytes; off += 64) _mm_prefetch(reinterpret_cast<const char*>(p + 2048 + off), _MM_HINT_T0);
            const __m512 scale = lane_halves(p), offset = _mm512_mul_ps(scale, _mm512_set1_ps(eight ? -128.0f : -8.0f));
            for (std::size_t s = 0; s < 8; ++s) {
                __m512i w = _mm512_loadu_si512(p + B.groups + 64 * (eight ? s : s % 4));
                if (!eight) w = _mm512_and_si512(s < 4 ? w : _mm512_srli_epi16(w, 4), _mm512_set1_epi8(0x0F));
                emit(k + 4 * s, byte_values(w, 0, scale, offset), byte_values(w, 8, scale, offset), byte_values(w, 16, scale, offset), byte_values(w, 24, scale, offset));
            }
        }
        return true;
    }
    const bool five = src.format == WeightFormat::Q5_K_PANELS, six = src.format == WeightFormat::Q6_K_PANELS;
    const __m512i low = _mm512_set1_epi8(0x0F);
    const std::uint8_t* p = src.data;
    for (std::size_t k = 0; k < src.cols; k += 256, p += B.bytes) {
        for (std::size_t off = 0; off < B.bytes; off += 64) _mm_prefetch(reinterpret_cast<const char*>(p + B.bytes + off), _MM_HINT_T0);
        const __m512 d = lane_halves(p), dmin = six ? d : lane_halves(p + 32);
        for (std::size_t g = 0; g < 8; ++g) {
            const std::uint8_t* high = p + B.groups + g * B.group_bytes;
            __m512 scale = d, offset = d;
            for (std::size_t s = 0; s < 8; ++s) {
                if (six ? s % 4 == 0 : s == 0) {
                    const std::size_t row = 16 * (six ? 2 * g + s / 4 : g);
                    scale  = _mm512_mul_ps(d, lane_bytes(p + B.scales + row, six));
                    offset = six ? _mm512_mul_ps(scale, _mm512_set1_ps(-32.0f)) : _mm512_fnmadd_ps(dmin, lane_bytes(p + B.mins + row, false), _mm512_setzero_ps());
                }
                __m512i w = _mm512_loadu_si512(high + B.low + 64 * (s % 4));
                w = _mm512_and_si512(s < 4 ? w : _mm512_srli_epi16(w, 4), low);
                if (five || six) {
                    const std::size_t bit = five ? s : 2 * (s % 4);
                    const __m512i h = _mm512_loadu_si512(five ? high : high + 64 * (s / 4));
                    const __m512i at4 = bit < 4 ? _mm512_sll_epi16(h, _mm_cvtsi32_si128(static_cast<int>(4 - bit))) : _mm512_srl_epi16(h, _mm_cvtsi32_si128(static_cast<int>(bit - 4)));
                    w = _mm512_or_si512(w, _mm512_and_si512(at4, _mm512_set1_epi8(five ? 0x10 : 0x30)));
                }
                emit(k + 32 * g + 4 * s, byte_values(w, 0, scale, offset), byte_values(w, 8, scale, offset),
                     byte_values(w, 16, scale, offset), byte_values(w, 24, scale, offset));
            }
        }
    }
    return true;
}

// ---- attention ----

// x <= 0. Results below 2e-35 become zero: they cannot change a sum, and denormal numbers would slow every later step.
inline __m512 exp_ps(__m512 x) {
    const __mmask16 counts = _mm512_cmp_ps_mask(x, _mm512_set1_ps(-80.0f), _CMP_GT_OQ);
    const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.4426950408889634f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.6931471805599453f), x);
    __m512 p = _mm512_set1_ps(0.008333334f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.041666668f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.16666667f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    return _mm512_maskz_scalef_ps(counts, p, n);
}

float probabilities(const float* s, std::size_t n, float scale, std::uint16_t* p) {
    const auto mask_at = [n](std::size_t i) { return static_cast<__mmask16>(n - i >= 16 ? 0xFFFFu : (1u << (n - i)) - 1u); };
    const __m512 lowest = _mm512_set1_ps(-3.0e38f), sc = _mm512_set1_ps(scale);
    __m512 m0 = lowest, m1 = lowest;
    std::size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        m0 = _mm512_max_ps(m0, _mm512_loadu_ps(s + i));
        m1 = _mm512_max_ps(m1, _mm512_loadu_ps(s + i + 16));
    }
    for (; i < n; i += 16) m0 = _mm512_max_ps(m0, _mm512_mask_loadu_ps(lowest, mask_at(i), s + i));
    const __m512 top = _mm512_set1_ps(_mm512_reduce_max_ps(_mm512_max_ps(m0, m1)));
    // Round to nearest (ties up) with integers: the same result with and without AVX512-BF16
    const auto store = [&](std::size_t at, __mmask16 mask) {
        const __m512 e = exp_ps(_mm512_mul_ps(_mm512_sub_ps(_mm512_maskz_loadu_ps(mask, s + at), top), sc));
        const __m512i hi = _mm512_srli_epi32(_mm512_add_epi32(_mm512_castps_si512(e), _mm512_set1_epi32(0x8000)), 16);
        _mm512_mask_cvtepi32_storeu_epi16(p + at, mask, hi);
        return _mm512_maskz_mov_ps(mask, _mm512_castsi512_ps(_mm512_slli_epi32(hi, 16)));
    };
    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
    for (i = 0; i + 32 <= n; i += 32) {
        s0 = _mm512_add_ps(s0, store(i, 0xFFFF));
        s1 = _mm512_add_ps(s1, store(i + 16, 0xFFFF));
    }
    for (; i < n; i += 16) s0 = _mm512_add_ps(s0, store(i, mask_at(i)));
    return _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
}

// Column group [c, c + 16) of row t, or zeros
inline __m512i column_group(const std::uint16_t* rows, std::size_t n, std::size_t cols, std::size_t t, std::size_t c) {
    if (t >= n || c >= cols) return _mm512_setzero_si512();
    const __mmask16 mask = static_cast<__mmask16>(cols - c >= 16 ? 0xFFFFu : (1u << (cols - c)) - 1u);
    return _mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(mask, rows + t * cols + c));
}

// ---- attention for a few queries ----

using Vec = __m512;
constexpr std::size_t kWidth = 16;
inline Vec v_zero() { return _mm512_setzero_ps(); }
inline Vec v_load(const float* p) { return _mm512_loadu_ps(p); }
inline void v_store(float* p, Vec v) { _mm512_storeu_ps(p, v); }
inline Vec v_set1(float x) { return _mm512_set1_ps(x); }
inline Vec v_fma(Vec a, Vec b, Vec c) { return _mm512_fmadd_ps(a, b, c); }
inline Vec v_widen(const std::uint16_t* p) {
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))), 16));
}
inline Vec v_mul(Vec a, Vec b) { return _mm512_mul_ps(a, b); }
inline Vec v_even(const std::uint16_t* p) { return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_loadu_si512(p), 16)); }
inline Vec v_odd(const std::uint16_t* p) { return _mm512_castsi512_ps(_mm512_and_si512(_mm512_loadu_si512(p), _mm512_set1_epi32(static_cast<int>(0xFFFF0000u)))); }
inline void v_split(const std::uint16_t* p, float* out) { v_store(out, v_even(p)); v_store(out + 16, v_odd(p)); }
inline __m512i round_half(Vec v) { // to nearest, ties to even; the upper 16 bits are the bf16
    const __m512i x = _mm512_castps_si512(v), odd = _mm512_and_si512(_mm512_srli_epi32(x, 16), _mm512_set1_epi32(1));
    return _mm512_add_epi32(x, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), odd));
}
inline void v_join(Vec even, Vec odd, std::uint16_t* out) {
    _mm512_storeu_si512(out, _mm512_mask_blend_epi16(0xAAAAAAAAu, _mm512_srli_epi32(round_half(even), 16), round_half(odd)));
}
inline __m512 sum_pairs4(__m512 a, __m512 b, __m512 c, __m512 d) { // per 128 bits: the sums of a, b, c, d
    const __m512 ab = _mm512_add_ps(_mm512_unpacklo_ps(a, b), _mm512_unpackhi_ps(a, b)), cd = _mm512_add_ps(_mm512_unpacklo_ps(c, d), _mm512_unpackhi_ps(c, d));
    return _mm512_add_ps(_mm512_shuffle_ps(ab, cd, 0x44), _mm512_shuffle_ps(ab, cd, 0xEE));
}
inline __m256 v_sum8(Vec a, Vec b, Vec c, Vec d, Vec e, Vec f, Vec g, Vec h) {
    const __m512 u = sum_pairs4(a, b, c, d), v = sum_pairs4(e, f, g, h);
    const __m512 x = _mm512_add_ps(_mm512_shuffle_f32x4(u, v, 0x88), _mm512_shuffle_f32x4(u, v, 0xDD));
    const __m256 lo = _mm512_castps512_ps256(x), hi = _mm512_extractf32x8_ps(x, 1);
    return _mm256_add_ps(_mm256_permute2f128_ps(lo, hi, 0x20), _mm256_permute2f128_ps(lo, hi, 0x31));
}
#include "drex/kernels/cpu/tile/attention_rows.inc"
