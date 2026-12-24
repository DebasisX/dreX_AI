// Attention for a few queries, for one vector width. Included by the AVX-512 and AVX2 files inside their anonymous namespace,
// after Vec, kWidth and the v_ functions. Row lengths are padded to a multiple of 32.

// Split order: of every 2 * kWidth values, first the even ones, then the odd ones. In that order one load of bf16 becomes two
// vectors of floats with a shift and a mask. Queries, keys, values and sums all use it, so nothing has to be reordered.
void split_rows(const std::uint16_t* rows, std::size_t n, std::size_t cols, std::size_t padded, float* dst) {
    const std::size_t whole = cols / (2 * kWidth) * (2 * kWidth);
    for (std::size_t i = 0; i < n; ++i, rows += cols, dst += padded) {
        for (std::size_t k = 0; k < cols; k += 32) _mm_prefetch(reinterpret_cast<const char*>(rows + k + 1024), _MM_HINT_T0);
        for (std::size_t k = 0; k < whole; k += 2 * kWidth) v_split(rows + k, dst + k);
        if (whole < padded) {
            std::uint16_t tail[32] = {};
            std::memcpy(tail, rows + whole, (cols - whole) * sizeof(std::uint16_t));
            for (std::size_t k = whole; k < padded; k += 2 * kWidth) v_split(tail + (k - whole), dst + k);
        }
    }
}

// One row in split order, times `factor`, back to `cols` bf16 (round to nearest, ties to even)
void join_row(const float* src, float factor, std::size_t cols, std::uint16_t* out) {
    const Vec f = v_set1(factor);
    std::size_t k = 0;
    for (; k + 2 * kWidth <= cols; k += 2 * kWidth) v_join(v_mul(v_load(src + k), f), v_mul(v_load(src + k + kWidth), f), out + k);
    if (k < cols) {
        std::uint16_t tail[32];
        v_join(v_mul(v_load(src + k), f), v_mul(v_load(src + k + kWidth), f), tail);
        std::memcpy(out + k, tail, (cols - k) * sizeof(std::uint16_t));
    }
}

// n bf16 -> floats in their own order
void widen(const std::uint16_t* src, std::size_t n, float* dst) {
    std::size_t k = 0;
    for (; k + kWidth <= n; k += kWidth) v_store(dst + k, v_widen(src + k));
    for (; k < n; ++k) {
        const std::uint32_t bits = std::uint32_t{src[k]} << 16;
        std::memcpy(dst + k, &bits, sizeof(bits));
    }
}

// s[t] = q * k[t] for n tokens, a multiple of 8. Eight sums at a time keep both multipliers busy.
void score_rows(const float* q, const float* k, std::size_t n, std::size_t padded, float* s) {
    for (std::size_t t = 0; t < n; t += 8, k += 8 * padded) {
        Vec d0 = v_zero(), d1 = d0, d2 = d0, d3 = d0, d4 = d0, d5 = d0, d6 = d0, d7 = d0;
        for (std::size_t i = 0; i < padded; i += kWidth) {
            const Vec x = v_load(q + i);
            const float* r = k + i;
            d0 = v_fma(x, v_load(r), d0);
            d1 = v_fma(x, v_load(r + padded), d1);
            d2 = v_fma(x, v_load(r + 2 * padded), d2);
            d3 = v_fma(x, v_load(r + 3 * padded), d3);
            d4 = v_fma(x, v_load(r + 4 * padded), d4);
            d5 = v_fma(x, v_load(r + 5 * padded), d5);
            d6 = v_fma(x, v_load(r + 6 * padded), d6);
            d7 = v_fma(x, v_load(r + 7 * padded), d7);
        }
        _mm256_storeu_ps(s + t, v_sum8(d0, d1, d2, d3, d4, d5, d6, d7));
    }
}

// acc[i] += sum over t of p[t] * v[t][i], in token order, for 8 vectors of one head or 4 vectors of one or two heads
inline void add_wide(const float* p, const float* v, std::size_t n, std::size_t padded, float* acc) {
    Vec a0 = v_load(acc), a1 = v_load(acc + kWidth), a2 = v_load(acc + 2 * kWidth), a3 = v_load(acc + 3 * kWidth);
    Vec a4 = v_load(acc + 4 * kWidth), a5 = v_load(acc + 5 * kWidth), a6 = v_load(acc + 6 * kWidth), a7 = v_load(acc + 7 * kWidth);
    for (std::size_t t = 0; t < n; ++t, v += padded) {
        const Vec x = v_set1(p[t]);
        a0 = v_fma(x, v_load(v), a0);
        a1 = v_fma(x, v_load(v + kWidth), a1);
        a2 = v_fma(x, v_load(v + 2 * kWidth), a2);
        a3 = v_fma(x, v_load(v + 3 * kWidth), a3);
        a4 = v_fma(x, v_load(v + 4 * kWidth), a4);
        a5 = v_fma(x, v_load(v + 5 * kWidth), a5);
        a6 = v_fma(x, v_load(v + 6 * kWidth), a6);
        a7 = v_fma(x, v_load(v + 7 * kWidth), a7);
    }
    v_store(acc, a0); v_store(acc + kWidth, a1); v_store(acc + 2 * kWidth, a2); v_store(acc + 3 * kWidth, a3);
    v_store(acc + 4 * kWidth, a4); v_store(acc + 5 * kWidth, a5); v_store(acc + 6 * kWidth, a6); v_store(acc + 7 * kWidth, a7);
}
template <bool Two>
inline void add_narrow(const float* p, const float* p2, const float* v, std::size_t n, std::size_t padded, float* acc, float* acc2) {
    Vec a0 = v_load(acc), a1 = v_load(acc + kWidth), b0 = v_zero(), b1 = b0;
    if constexpr (Two) { b0 = v_load(acc2); b1 = v_load(acc2 + kWidth); }
    for (std::size_t t = 0; t < n; ++t, v += padded) {
        const Vec v0 = v_load(v), v1 = v_load(v + kWidth), x = v_set1(p[t]);
        a0 = v_fma(x, v0, a0);
        a1 = v_fma(x, v1, a1);
        if constexpr (Two) {
            const Vec y = v_set1(p2[t]);
            b0 = v_fma(y, v0, b0);
            b1 = v_fma(y, v1, b1);
        }
    }
    v_store(acc, a0); v_store(acc + kWidth, a1);
    if constexpr (Two) { v_store(acc2, b0); v_store(acc2 + kWidth, b1); }
}
inline void add_two(const float* p, const float* p2, const float* v, std::size_t n, std::size_t padded, float* acc, float* acc2) {
    Vec a0 = v_load(acc), a1 = v_load(acc + kWidth), a2 = v_load(acc + 2 * kWidth), a3 = v_load(acc + 3 * kWidth);
    Vec b0 = v_load(acc2), b1 = v_load(acc2 + kWidth), b2 = v_load(acc2 + 2 * kWidth), b3 = v_load(acc2 + 3 * kWidth);
    for (std::size_t t = 0; t < n; ++t, v += padded) {
        const Vec v0 = v_load(v), v1 = v_load(v + kWidth), v2 = v_load(v + 2 * kWidth), v3 = v_load(v + 3 * kWidth);
        const Vec x = v_set1(p[t]), y = v_set1(p2[t]);
        a0 = v_fma(x, v0, a0); a1 = v_fma(x, v1, a1); a2 = v_fma(x, v2, a2); a3 = v_fma(x, v3, a3);
        b0 = v_fma(y, v0, b0); b1 = v_fma(y, v1, b1); b2 = v_fma(y, v2, b2); b3 = v_fma(y, v3, b3);
    }
    v_store(acc, a0); v_store(acc + kWidth, a1); v_store(acc + 2 * kWidth, a2); v_store(acc + 3 * kWidth, a3);
    v_store(acc2, b0); v_store(acc2 + kWidth, b1); v_store(acc2 + 2 * kWidth, b2); v_store(acc2 + 3 * kWidth, b3);
}

// The same for `heads` rows of probabilities (stride ldp) and sums (stride `padded`)
void add_rows(const float* p, std::size_t ldp, std::size_t heads, const float* v, std::size_t n, std::size_t padded, float* acc) {
    std::size_t i = 0;
    for (; i + 8 * kWidth <= padded; i += 8 * kWidth)
        for (std::size_t h = 0; h < heads; ++h) add_wide(p + h * ldp, v + i, n, padded, acc + h * padded + i);
    for (; i < padded; ) {
        const bool four = i + 4 * kWidth <= padded;
        for (std::size_t h = 0; h < heads; h += 2) {
            const float *p0 = p + h * ldp, *p1 = p0 + ldp;
            float *a0 = acc + h * padded + i, *a1 = a0 + padded;
            const bool two = h + 1 < heads;
            if (four && two) add_two(p0, p1, v + i, n, padded, a0, a1);
            else
                for (std::size_t j = 0; j < (four ? 4 : 2) * kWidth; j += 2 * kWidth) {
                    if (two) add_narrow<true>(p0, p1, v + i + j, n, padded, a0 + j, a1 + j);
                    else     add_narrow<false>(p0, nullptr, v + i + j, n, padded, a0 + j, nullptr);
                }
        }
        i += (four ? 4 : 2) * kWidth;
    }
}

// score_rows() and add_rows() for one head, straight from bf16 rows whose length is a multiple of 32: with a single reader the
// float copy costs more than it saves. The same operations in the same order, so the same bits.
void score_bf16(const float* q, const std::uint16_t* k, std::size_t n, std::size_t cols, float* s) {
    for (std::size_t t = 0; t < n; t += 8, k += 8 * cols) {
        Vec d0 = v_zero(), d1 = d0, d2 = d0, d3 = d0, d4 = d0, d5 = d0, d6 = d0, d7 = d0;
        for (std::size_t i = 0; i < cols; i += 2 * kWidth) {
            const Vec even = v_load(q + i), odd = v_load(q + i + kWidth);
            const std::uint16_t* r = k + i;
#define DREX_ROW(j) d##j = v_fma(odd, v_odd(r + j * cols), v_fma(even, v_even(r + j * cols), d##j)); _mm_prefetch(reinterpret_cast<const char*>(r + (j + 16) * cols), _MM_HINT_T0);
            DREX_ROW(0) DREX_ROW(1) DREX_ROW(2) DREX_ROW(3) DREX_ROW(4) DREX_ROW(5) DREX_ROW(6) DREX_ROW(7)
#undef DREX_ROW
        }
        _mm256_storeu_ps(s + t, v_sum8(d0, d1, d2, d3, d4, d5, d6, d7));
    }
}
void add_bf16(const float* p, const std::uint16_t* v, std::size_t n, std::size_t cols, float* acc) {
    for (std::size_t i = 0; i < cols; i += 32) {
        constexpr std::size_t kVecs = 32 / kWidth; // 2 or 4
        Vec a0 = v_load(acc + i), a1 = v_load(acc + i + kWidth), a2 = v_zero(), a3 = a2;
        if constexpr (kVecs == 4) { a2 = v_load(acc + i + 2 * kWidth); a3 = v_load(acc + i + 3 * kWidth); }
        const std::uint16_t* r = v + i;
        for (std::size_t t = 0; t < n; ++t, r += cols) {
            const Vec x = v_set1(p[t]);
            _mm_prefetch(reinterpret_cast<const char*>(r + 16 * cols), _MM_HINT_T0);
            a0 = v_fma(x, v_even(r), a0);
            a1 = v_fma(x, v_odd(r), a1);
            if constexpr (kVecs == 4) {
                a2 = v_fma(x, v_even(r + 2 * kWidth), a2);
                a3 = v_fma(x, v_odd(r + 2 * kWidth), a3);
            }
        }
        v_store(acc + i, a0); v_store(acc + i + kWidth, a1);
        if constexpr (kVecs == 4) { v_store(acc + i + 2 * kWidth, a2); v_store(acc + i + 3 * kWidth, a3); }
    }
}

constexpr RowAttention kRowAttention{split_rows, score_rows, add_rows, score_bf16, add_bf16, widen, join_row};
