#pragma once
// Which products of a model can be summed in F16. That is up to twice as fast as F32 on a GPU, but ends at 65504: a sum beyond it becomes infinite, and
// what follows infinite or not a number, up to the hidden state after the last layer. So an engine looks there after a step and runs it again in F32.
// Only queries and keys could hide it: a score of minus infinity just removes a token. They need a proof. Their inputs are normalized, so the length of
// an input is at most sqrt(H) times the largest weight of the norm, and no sum, complete or not, exceeds that length times the length of the weight row.
#include "drex/hal/resident_engine.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

namespace drex::hal::f16_sums {

// At least the length of the longest row, infinite if it cannot be told. Q8_0 and Q4_0: from the scales alone, which is much less to read.
inline double longest_row(const QuantLinearWeight& w) {
    double longest = 0.0;
    if ((w.format == WeightFormat::GGUF_Q8_0 || w.format == WeightFormat::GGUF_Q4_0) && w.cols % 32 == 0 && !w.row_scales && w.tensor_scale == 1.0f) {
        const bool eight = w.format == WeightFormat::GGUF_Q8_0;
        const std::size_t block = eight ? 34 : 18, blocks = w.cols / 32;
        for (std::size_t n = 0; n < w.rows; ++n) {
            double sum = 0.0;
            for (std::size_t b = 0; b < blocks; ++b) {
                std::uint16_t bits;
                std::memcpy(&bits, w.ptr + (n * blocks + b) * block, 2);
                const double d = fp16_to_f32(bits);
                sum += d * d;
            }
            longest = std::max(longest, sum * 32.0 * (eight ? 128.0 * 128.0 : 8.0 * 8.0)); // no value is larger, in units of the scale
        }
    } else {
        std::vector<float> row(w.cols);
        for (std::size_t n = 0; n < w.rows; ++n) {
            ops::dequantize_row_to_f32(w, n, row.data());
            std::array<float, 16> sum{};
            for (std::size_t k = 0; k < w.cols; ++k) sum[k % 16] += row[k] * row[k];
            double all = 0.0;
            for (const float v : sum) all += v;
            longest = std::max(longest, all);
        }
    }
    return longest > 0.0 && std::isfinite(longest) ? 1.01 * std::sqrt(longest) : std::numeric_limits<double>::infinity(); // 0: a format that cannot be read
}

// For every layer: do all sums of Q, K and V, their inputs, and what the rotation by position makes of them provably stay in the range of F16?
inline std::vector<std::array<bool, 3>> proven_qkv(const ResidentModelDesc& desc) {
    constexpr double kLargest = 45000.0; // the rotation turns pairs of values, which makes one at most sqrt(2) larger; the rest is for rounding
    const std::size_t H = desc.hidden_size, L = desc.layers.size();
    std::vector<std::array<bool, 3>> safe(L);
    const auto one = [&](std::size_t i) {
        const auto& d = desc.layers[i];
        if (!d.in_norm_w) return;
        double most = 0.0;
        for (std::size_t k = 0; k < H; ++k) most = std::max(most, std::abs((d.norm_zero_centered ? 1.0 : 0.0) + static_cast<double>(d.in_norm_w[k].to_float())));
        const double input = most * std::sqrt(static_cast<double>(H));
        const auto check = [&](const QuantLinearWeight& w, const float* bias) {
            double extra = 0.0;
            for (std::size_t n = 0; bias && n < w.rows; ++n) extra = std::max(extra, std::abs(static_cast<double>(bias[n])));
            return w.ptr && w.cols == H && input < kLargest && input * longest_row(w) + extra < kLargest;
        };
        safe[i] = {check(d.wq, d.bq), check(d.wk, d.bk), check(d.wv, d.bv)};
    };
    std::atomic<std::size_t> next{0};
    std::vector<std::thread> team;
    const auto work = [&] { for (std::size_t i; (i = next.fetch_add(1)) < L;) one(i); };
    for (std::size_t t = 1; t < std::min<std::size_t>({8, L, std::max(1u, std::thread::hardware_concurrency())}); ++t) team.emplace_back(work);
    work();
    for (std::thread& t : team) t.join();
    return safe;
}

} // namespace drex::hal::f16_sums
