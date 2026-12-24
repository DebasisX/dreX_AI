#pragma once

#include "drex/common/parallel.hpp"
#include "drex/kernels/cpu/quant_weights.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <vector>

namespace drex {

// ============================================================================
// Exact greedy choice from an LM head while reading a part of its bytes.
//
// The LM head is 20 to 40% of what a small model reads per token, and one row of it wins. A copy with 5 bits per weight (the layout
// of GGUF Q5_0, 0.69 bytes per weight instead of 1.06 for Q8_0 and 2 for F16) gives an estimate e_n of every logit. By
// Cauchy-Schwarz the logit of the full pass differs from it by at most
//
//   d_n = |x'| * |w_n - w'_n|  +  |x - x'| * |w_n|  +  a margin for floating-point summation
//
// where w' is the copy, x' the hidden state in the 8-bit form the kernels use, and x the one the full pass uses (x' itself for integer
// kernels, so the second term is zero there). The norms of the rows are computed from the weights when the copy is made.
//
// The row with the best estimate is evaluated first, with the kernel and the weights of the full pass. Only rows with e_n + d_n at
// least as large can win or tie; they are evaluated the same way, and only those values decide. So the token is the one of the full
// pass, bit for bit; the copy never chooses it. On text, some 10 of 150,000 rows are left; the full pass takes over when many are.
//
// Only the argmax is available this way: sampling and penalties need all logits and use the full pass.
// ============================================================================
class HeadScreen {
public:
    static constexpr std::size_t kNone = std::numeric_limits<std::size_t>::max();

    // nullptr: nothing to gain for this format, no kernel, non-finite weights, or no memory
    static std::unique_ptr<HeadScreen> build(const QuantLinearWeight& w, ThreadPool& pool) {
#if defined(__AVX2__) || defined(__ARM_NEON) || defined(__aarch64__)
        const bool gains = w.format == WeightFormat::F16 || w.format == WeightFormat::F32 || w.format == WeightFormat::GGUF_Q8_0 || w.format == WeightFormat::GGUF_Q6_K;
        if (!gains || !w.valid() || w.row_scales || w.tensor_scale != 1.0f || w.rows == 0 || w.cols == 0 || w.cols % 32 != 0) return nullptr;
        const std::size_t K = w.cols, nb = K / 32, stride = nb * kBlock;
        if (const std::size_t ram = available_ram_bytes(); ram > 0 && ram < 3 * w.rows * stride) return nullptr;
        try {
            std::unique_ptr<HeadScreen> s(new HeadScreen());
            s->w_ = w;
            s->stride_ = stride;
            s->rows_.resize((w.rows + 3) / 4 * 4 * stride);
            s->error_.resize(w.rows);
            s->norm_.resize(w.rows);
            s->upper_.resize((w.rows + 3) / 4 * 4);
            std::atomic<bool> finite{true};
            // Relative error of summing the products of a row, for the estimate and for the full pass
            const double rounding = 2.0 * static_cast<double>(nb + 64) * 1.2e-7;
            pool.parallel_for_static(w.rows, 64, pool.num_workers(), [&](std::size_t n0, std::size_t n1, std::size_t) {
                aligned_vector<float> row(K);
                for (std::size_t n = n0; n < n1; ++n) {
                    ops::dequantize_row_to_f32(w, n, row.data());
                    std::uint32_t special = 0; // bit test: the build may assume that no NaN or infinity occurs
                    for (std::size_t k = 0; k < K; ++k) special |= (std::bit_cast<std::uint32_t>(row[k]) & 0x7F800000u) == 0x7F800000u ? 1u : 0u;
                    if (special) { finite.store(false, std::memory_order_relaxed); return; }
                    double err = 0.0, norm = 0.0, reach = 0.0;
                    for (std::size_t b = 0; b < nb; ++b) {
                        const Fit f = fit_block(row.data() + 32 * b, s->rows_.data() + n * stride + b * kBlock);
                        err   += f.error;
                        norm  += f.norm;
                        reach += 32.0 * 31.0 * 31.0 * f.scale * f.scale; // the kernel adds up products with values from 0 to 31
                    }
                    s->norm_[n]  = static_cast<float>(std::sqrt(norm) * 1.0001);
                    s->error_[n] = static_cast<float>((std::sqrt(err) + rounding * (2.0 * std::sqrt(norm) + 2.0 * std::sqrt(reach))) * 1.0001);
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
    std::size_t bytes() const noexcept { return rows_.size() + sizeof(float) * (error_.size() + norm_.size() + upper_.size()); }
    std::size_t last_rescored() const noexcept { return rescored_; } // rows evaluated with the original weights

    // The token ops::linear_argmax_quant would choose, or kNone when too many rows are too close to rule out: the caller then does the
    // full pass. One call at a time, like every forward of a model.
    std::size_t argmax(std::span<const bf16> hidden, const RuntimePlanner& planner, ThreadPool& pool) noexcept {
        rescored_ = 0;
#if defined(__AVX2__) || defined(__ARM_NEON) || defined(__aarch64__)
        const std::size_t V = w_.rows, K = w_.cols, nb = K / 32, workers = std::max<std::size_t>(1, pool.num_workers());
        if (hidden.size() != K || workers > kMaxWorkers) return kNone;
        const QuantLinearWeight& full = planner.cpu_weights_prepared() ? ops::cpu_weight_for(planner, w_, 1, pool) : w_;
        // The bounds hold for the values of the file. Compact and VNNI layouts of integer weights keep them, others may round.
        if (full.format != w_.format && !tile::is_compact(full.format) && full.format != WeightFormat::Q8_VNNI4) return kNone;
        const OpPlan plan = planner.plan_linear_for_format(1, V, K, full.format, full.row_bytes());

        auto& x = ops::detail::tls_a_scratch(K);
        simd::bf16_to_f32_row(hidden.data(), x.data(), K);
        auto& qbuf = ops::vnni::tls_act_q8_scratch(nb);
        ops::vnni::quantize_bf16_row_act_q8(hidden.data(), qbuf.data(), K);
        const ops::vnni::ActBlockQ8* a = qbuf.data();
        double sq = 0.0, dq = 0.0;
        for (std::size_t b = 0; b < nb; ++b)
            for (std::size_t i = 0; i < 32; ++i) {
                const float v = x[32 * b + i], q = a[b].d * static_cast<float>(a[b].qs[i]);
                if ((std::bit_cast<std::uint32_t>(v) & 0x7F800000u) == 0x7F800000u) return kNone;
                sq += static_cast<double>(q) * q;
                dq += static_cast<double>(v - q) * (v - q);
            }
        const float size = static_cast<float>(std::sqrt(sq) * 1.0001);
        const float diff = ops::detail::format_only_needs_act_q8(full.format, K) ? 0.0f : static_cast<float>(std::sqrt(dq) * 1.0001);

        // Estimate and upper limit of every row
        ops::ArgmaxBest guess[kMaxWorkers], best[kMaxWorkers];
        pool.parallel_for_static(V, 64, plan.num_threads, [&](std::size_t n0, std::size_t n1, std::size_t wid) {
            ops::ArgmaxRange top(guess[wid]);
            for (std::size_t n = n0; n < n1; n += 4) {
                alignas(16) float e[4];
                ops::vnni::dot4_q5_0_act_q8(a, nb, rows_.data() + n * stride_, stride_, nullptr, e); // rows after the last one are zero
                for (std::size_t j = 0; j < std::min<std::size_t>(4, n1 - n); ++j) {
                    upper_[n + j] = e[j] + size * error_[n + j] + diff * norm_[n + j];
                    if (e[j] > top.val) { top.val = e[j]; top.idx = n + j; }
                }
            }
        });
        for (std::size_t w = 1; w < workers; ++w) guess[0].merge(guess[w].val, guess[w].idx);

        const std::size_t group = full.pack_nr ? full.pack_nr : 4, groups = (V + group - 1) / group;
        const float* a_f32 = x.data();
        const auto evaluate = [&](std::size_t g, ops::ArgmaxBest& into) {
            ops::argmax_rows(full, plan, a_f32, a, hidden.data(), g * group, std::min(V, (g + 1) * group), into);
        };
        ops::ArgmaxBest winner;
        evaluate(guess[0].idx / group, winner);

        left_.clear();
        const float need = winner.val;
        const std::size_t limit = std::max<std::size_t>(16, groups / 6), first = guess[0].idx / group;
        for (std::size_t g = 0; g < groups; ++g) {
            const float* u = upper_.data() + g * group;
            int any = 0;
            for (std::size_t j = 0, m = std::min(group, V - g * group); j < m; ++j) any |= u[j] >= need ? 1 : 0;
            if (!any || g == first) continue;
            if (left_.size() == limit) return kNone;
            left_.push_back(static_cast<std::uint32_t>(g));
        }
        if (left_.size() < 64) {
            for (const std::uint32_t g : left_) evaluate(g, winner);
        } else {
            pool.parallel_for_static(left_.size(), 8, plan.num_threads, [&](std::size_t i0, std::size_t i1, std::size_t wid) {
                for (std::size_t i = i0; i < i1; ++i) evaluate(left_[i], best[wid]);
            });
            for (std::size_t w = 0; w < workers; ++w) winner.merge(best[w].val, best[w].idx);
        }
        rescored_ = (left_.size() + 1) * group;
        return winner.idx;
#else
        (void)hidden; (void)planner; (void)pool;
        return kNone;
#endif
    }

private:
    static constexpr std::size_t kMaxWorkers = 64, kBlock = 22; // GGUF Q5_0: F16 scale, 32 high bits, 32 nibbles
    HeadScreen() = default;

    struct Fit { double error, norm; float scale; };
    // Best of a few scales for 32 weights, and the squared error of what is stored
    static Fit fit_block(const float* v, std::uint8_t* out) noexcept {
        float top = 0.0f, most = 0.0f, norm = 0.0f;
        for (std::size_t i = 0; i < 32; ++i) {
            if (std::fabs(v[i]) > most) { most = std::fabs(v[i]); top = v[i]; }
            norm += v[i] * v[i];
        }
        Fit best{0.0, norm, 0.0f};
        std::uint8_t q[32];
        std::memset(q, 16, sizeof q);
        std::uint16_t scale = 0;
        if (most > 0.0f) {
            float least = std::numeric_limits<float>::max();
            for (const float steps : {-16.0f, -17.5f, -19.5f, 15.5f}) { // the largest weight is step -16, is cut a little, or is step 15.5
                const std::uint16_t h = f32_to_fp16(top / steps);
                const float d = fp16_to_f32(h);
                if (d == 0.0f || (h & 0x7C00u) == 0x7C00u) continue;
                const float inv = 1.0f / d;
                std::uint8_t c[32];
                float e = 0.0f;
                for (std::size_t i = 0; i < 32; ++i) {
                    const int s = static_cast<int>(std::min(31.0f, std::max(0.0f, v[i] * inv + 16.5f)));
                    const float r = v[i] - d * static_cast<float>(s - 16);
                    c[i] = static_cast<std::uint8_t>(s);
                    e += r * r;
                }
                if (e < least) { least = e; scale = h; best.scale = d; std::memcpy(q, c, sizeof q); }
            }
            double e = 0.0;
            for (std::size_t i = 0; i < 32; ++i) {
                const double r = static_cast<double>(v[i]) - static_cast<double>(best.scale) * (static_cast<int>(q[i]) - 16);
                e += r * r;
            }
            best.error = e; // also right when no scale fits: then the copy is zero
        }
        std::uint32_t high = 0;
        std::memcpy(out, &scale, 2);
        for (std::size_t i = 0; i < 32; ++i) high |= static_cast<std::uint32_t>(q[i] >> 4) << i;
        std::memcpy(out + 2, &high, 4);
        for (std::size_t i = 0; i < 16; ++i) out[6 + i] = static_cast<std::uint8_t>((q[i] & 15) | ((q[i + 16] & 15) << 4));
        return best;
    }

    QuantLinearWeight w_;
    std::size_t stride_ = 0;
    aligned_vector<std::uint8_t> rows_;
    std::vector<float> error_, norm_; // |w - w'| with the margin, |w|
    aligned_vector<float> upper_;
    std::vector<std::uint32_t> left_;
    std::size_t rescored_ = 0;
};

} // namespace drex
