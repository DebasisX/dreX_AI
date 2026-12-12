#pragma once

#include "drex/core/gemm.hpp"
#include "drex/core/parallel.hpp"
#include "drex/core/planner.hpp"
#include "drex/core/quant_weights.hpp"
#include "drex/core/simd_ops.hpp"
#include "drex/core/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <random>
#include <span>
#include <vector>

namespace drex {

struct SamplingParams {
    float temperature = 0.0f; // 0.0 = greedy argmax (fastest, zero logits write!)
    std::size_t top_k = 40;
    float top_p       = 0.9f;
    std::uint64_t seed = 42;
};

class LmHead {
public:
    LmHead() = default;
    explicit LmHead(mdspan2d<const bf16> weight) noexcept : weight_(QuantLinearWeight::from_bf16(weight)) {}
    explicit LmHead(QuantLinearWeight weight) noexcept : weight_(weight) {}

    // Greedy argmax: zero logits buffer write (supports BF16 & quantized GGUF/Safetensors!)
    std::size_t forward_argmax(std::span<const bf16> last_hidden,
                               const RuntimePlanner& planner,
                               ThreadPool& pool) const noexcept {
        return ops::linear_argmax_quant(last_hidden, weight_, planner, pool);
    }

    // Speculative batch greedy argmax: streams W_vocab ONCE for M tokens with zero logits write!
    void forward_batch_argmax(mdspan2d<const bf16> hidden_rows,
                              std::span<std::size_t> out_ids,
                              const RuntimePlanner& planner,
                              ThreadPool& pool) const noexcept {
        ops::linear_batch_argmax_quant(hidden_rows, out_ids, weight_, planner, pool);
    }

    // Full FP32 logits (for sampling or logprobs)
    void forward_logits(std::span<const bf16> last_hidden,
                        std::span<float> logits_out,
                        const RuntimePlanner& planner,
                        ThreadPool& pool) const noexcept {
        mdspan2d<const bf16> A(last_hidden.data(), 1, last_hidden.size());
        mdspan2d<float>      C(logits_out.data(), 1, weight_.rows);
        ops::linear_quant_f32_out(C, A, weight_, nullptr, planner, pool);
    }

    void forward_batch_logits(mdspan2d<const bf16> hidden_rows,
                              mdspan2d<float> logits_out,
                              const RuntimePlanner& planner,
                              ThreadPool& pool) const noexcept {
        ops::linear_quant_f32_out(logits_out, hidden_rows, weight_, nullptr, planner, pool);
    }

    std::size_t sample_from_logits(std::span<const float> logits,
                                   const SamplingParams& params,
                                   std::mt19937_64& rng) const {
        const std::size_t V = logits.size();
        if (params.temperature <= 1e-6f) {
            return static_cast<std::size_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
        }
        const float inv_t = 1.0f / params.temperature;
        std::vector<std::pair<float, std::size_t>> cands(V);
        for (std::size_t i = 0; i < V; ++i) cands[i] = {logits[i] * inv_t, i};

        std::size_t k = std::min(V, params.top_k > 0 ? params.top_k : V);
        std::nth_element(cands.begin(), cands.begin() + k, cands.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
        cands.resize(k);
        std::sort(cands.begin(), cands.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });

        float max_l = cands[0].first;
        float sum = 0.0f;
        for (auto& c : cands) {
            c.first = std::exp(c.first - max_l);
            sum += c.first;
        }
        float inv_s = 1.0f / sum;
        float cum = 0.0f;
        std::size_t keep = cands.size();
        for (std::size_t i = 0; i < cands.size(); ++i) {
            cands[i].first *= inv_s;
            cum += cands[i].first;
            if (cum >= params.top_p) { keep = i + 1; break; }
        }
        cands.resize(keep);

        std::uniform_real_distribution<float> dist(0.0f, cum);
        float r = dist(rng);
        float acc = 0.0f;
        for (const auto& c : cands) {
            acc += c.first;
            if (r <= acc) return c.second;
        }
        return cands.back().second;
    }

    std::size_t sample(std::span<const bf16> last_hidden,
                       const SamplingParams& params,
                       std::mt19937_64& rng,
                       aligned_vector<float>& logits_scratch,
                       const RuntimePlanner& planner,
                       ThreadPool& pool) const {
        if (params.temperature <= 1e-6f) {
            return forward_argmax(last_hidden, planner, pool);
        }
        const std::size_t V = weight_.rows;
        if (logits_scratch.size() < V) logits_scratch.resize(V);
        forward_logits(last_hidden, std::span<float>(logits_scratch.data(), V), planner, pool);
        return sample_from_logits(std::span<const float>(logits_scratch.data(), V), params, rng);
    }

    std::size_t vocab_size() const noexcept { return weight_.rows; }
    const QuantLinearWeight& weight() const noexcept { return weight_; }

private:
    QuantLinearWeight weight_;
};

} // namespace drex
