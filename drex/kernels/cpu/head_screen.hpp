#pragma once

#include "drex/common/parallel.hpp"
#include "drex/kernels/cpu/quant_weights.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <vector>

namespace drex {

// ============================================================================
// Exact greedy choice from an F16 LM head while reading about half of its bytes.
//
// A copy with 8-bit integers q and one scale s per row gives an estimate e_n = s * (q . x) of every logit.
// By Cauchy-Schwarz the F16 logit differs from it by at most |x| * slack_n, where slack_n is the norm of
// the row's rounding error (computed from the weights) plus a margin for floating-point summation. Rows
// whose upper bound is below the best lower bound cannot win. All others are evaluated again with the F16
// weights, and only those values decide. So the token is the F16 argmax; the copy never chooses it.
//
// Only the argmax is available this way: sampling and penalties need all logits and use the full pass.
// ============================================================================
class HeadScreen {
public:
    static constexpr std::size_t kNone = std::numeric_limits<std::size_t>::max();

    // nullptr: format not supported, non-finite weights, or no memory
    static std::unique_ptr<HeadScreen> build(const QuantLinearWeight& w, ThreadPool& pool) {
#if defined(DREX_HAS_F16_GEMV_VARIANTS)
        if (w.format != WeightFormat::F16 || !w.valid() || w.row_scales || w.tensor_scale != 1.0f || w.rows == 0 || w.cols == 0) return nullptr;
        try {
            std::unique_ptr<HeadScreen> s(new HeadScreen());
            s->w_ = w;
            s->q_.resize(w.rows * w.cols);
            s->scale_.resize(w.rows);
            s->slack_.resize(w.rows);
            s->upper_.resize(w.rows);
            std::atomic<bool> finite{true};
            const auto* src = reinterpret_cast<const std::uint16_t*>(w.ptr);
            const std::size_t K = w.cols;
            // Bound on the relative error of a sum of K products, once for the estimate and once for the F16 value
            const double rounding = 2.0 * static_cast<double>(K / ops::detail::F16Vec::W + 64) * 1.2e-7;
            pool.parallel_for_static(w.rows, 64, pool.num_workers(), [&](std::size_t n0, std::size_t n1, std::size_t) {
                std::vector<float> row(K);
                for (std::size_t n = n0; n < n1; ++n) {
                    float top = 0.0f;
                    for (std::size_t k = 0; k < K; ++k) {
                        row[k] = fp16_to_f32(src[n * K + k]);
                        if ((src[n * K + k] & 0x7C00u) == 0x7C00u) finite.store(false, std::memory_order_relaxed);
                        top = std::max(top, std::fabs(row[k]));
                    }
                    const float scale = top / 127.0f, inv = top > 0.0f ? 127.0f / top : 0.0f;
                    std::int8_t* q = s->q_.data() + n * K;
                    double err = 0.0, norm = 0.0;
                    for (std::size_t k = 0; k < K; ++k) {
                        const int v = std::clamp(static_cast<int>(std::lrint(row[k] * inv)), -127, 127);
                        q[k] = static_cast<std::int8_t>(v);
                        const double d = static_cast<double>(row[k]) - static_cast<double>(v) * static_cast<double>(scale);
                        err  += d * d;
                        norm += static_cast<double>(row[k]) * static_cast<double>(row[k]);
                    }
                    s->scale_[n] = scale;
                    s->slack_[n] = static_cast<float>((std::sqrt(err) + rounding * (std::sqrt(norm) + std::sqrt(err))) * 1.00001);
                }
            });
            if (finite.load()) return s;
        } catch (const std::bad_alloc&) {
        }
#else
        (void)w; (void)pool;
#endif
        return nullptr;
    }

    bool covers(const QuantLinearWeight& w) const noexcept {
        return w.ptr == w_.ptr && w.rows == w_.rows && w.cols == w_.cols && w.format == w_.format;
    }
    std::size_t bytes() const noexcept { return q_.size() + 4 * sizeof(float) * scale_.size(); }
    std::size_t last_rescored() const noexcept { return rescored_; }

    // Index of the largest F16 logit (the lowest index on a tie), or kNone when too many rows are too close
    // to rule out: the caller then does the full pass. One call at a time, like every forward of a model.
    std::size_t argmax(const float* x, std::size_t threads, ThreadPool& pool) noexcept {
#if defined(DREX_HAS_F16_GEMV_VARIANTS)
        const std::size_t V = w_.rows, K = w_.cols;
        double sq = 0.0;
        for (std::size_t k = 0; k < K; ++k) sq += static_cast<double>(x[k]) * static_cast<double>(x[k]);
        const float norm = static_cast<float>(std::sqrt(sq) * 1.00001);
        // Bit tests and finite limits: the build may assume that no NaN or infinity occurs
        for (std::size_t k = 0; k < K; ++k)
            if ((std::bit_cast<std::uint32_t>(x[k]) & 0x7F800000u) == 0x7F800000u) return kNone;

        struct alignas(64) Best { float lower = std::numeric_limits<float>::lowest(); };
        Best best[kMaxWorkers];
        if (pool.num_workers() > kMaxWorkers) return kNone;
        pool.parallel_for_static(V, 64, threads, [&](std::size_t n0, std::size_t n1, std::size_t wid) {
            float lower = best[wid].lower;
            for (std::size_t n = n0; n < n1; ++n) {
                const float e = scale_[n] * dot_i8(x, q_.data() + n * K, K);
                const float d = norm * slack_[n];
                upper_[n] = e + d;
                lower = std::max(lower, e - d);
            }
            best[wid].lower = lower;
        });
        float lower = std::numeric_limits<float>::lowest();
        for (const Best& b : best) lower = std::max(lower, b.lower);

        const auto* src = reinterpret_cast<const std::uint16_t*>(w_.ptr);
        const std::size_t limit = std::max<std::size_t>(64, V / 128);
        std::size_t winner = kNone, seen = 0;
        float top = std::numeric_limits<float>::lowest();
        const float* u = upper_.data();
        for (std::size_t b = 0; b < V; b += 64) {
            const std::size_t e = std::min(V, b + 64);
            int any = 0;
            for (std::size_t n = b; n < e; ++n) any |= u[n] >= lower ? 1 : 0;
            if (!any) continue;
            for (std::size_t n = b; n < e; ++n) {
                if (!(u[n] >= lower)) continue;
                if (++seen > limit) return kNone;
                float v = 0.0f;
                ops::detail::gemv_f16_rows<1, 8, 0>(&v, x, src + n * K, K, K, 0, nullptr);
                if (v > top) { top = v; winner = n; }
            }
        }
        rescored_ = seen;
        return winner;
#else
        (void)x; (void)threads; (void)pool;
        return kNone;
#endif
    }

private:
    static constexpr std::size_t kMaxWorkers = 64;
    HeadScreen() = default;

#if defined(DREX_HAS_F16_GEMV_VARIANTS)
    static float dot_i8(const float* __restrict x, const std::int8_t* __restrict q, std::size_t K) noexcept {
        using V = ops::detail::F16Vec;
        constexpr std::size_t U = 8;
        typename V::reg acc[U];
        for (auto& a : acc) a = V::zero();
        std::size_t k = 0;
        for (; k + U * V::W <= K; k += U * V::W)
            for (std::size_t u = 0; u < U; ++u) acc[u] = V::fma(V::load_a(x + k + u * V::W), load_i8(q + k + u * V::W), acc[u]);
        for (; k + V::W <= K; k += V::W) acc[0] = V::fma(V::load_a(x + k), load_i8(q + k), acc[0]);
        for (std::size_t u = 1; u < U; ++u) acc[0] = V::add(acc[0], acc[u]);
        float s = V::hsum(acc[0]);
        for (; k < K; ++k) s += x[k] * static_cast<float>(q[k]);
        return s;
    }
    static ops::detail::F16Vec::reg load_i8(const std::int8_t* p) noexcept {
#if defined(__AVX512F__)
        return _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))));
#elif defined(__AVX2__)
        return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p))));
#else
        const int16x8_t h = vmovl_s8(vld1_s8(p));
        return {vcvtq_f32_s32(vmovl_s16(vget_low_s16(h))), vcvtq_f32_s32(vmovl_s16(vget_high_s16(h)))};
#endif
    }
#endif

    QuantLinearWeight w_;
    aligned_vector<std::int8_t> q_;
    std::vector<float> scale_, slack_;
    std::vector<float> upper_;
    std::size_t rescored_ = 0;
};

} // namespace drex
