#pragma once

#include "drex/kernels/cpu/head_screen.hpp"
#include "drex/common/parallel.hpp"
#include "drex/planner/planner.hpp"
#include "drex/kernels/cpu/quant_weights.hpp"
#include "drex/common/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <span>
#include <vector>

namespace drex {

struct SamplingParams {
    float temperature         = 0.0f; // 0.0 = greedy argmax (fastest, zero logits write when repeat_penalty==1)
    std::size_t top_k         = 40;
    float top_p               = 0.9f;
    float min_p               = 0.0f; // 0.0 = disabled
    float repeat_penalty      = 1.0f; // 1.0 = disabled. Multiplicative (HF / llama.cpp), over the last
                                      // repeat_last_n tokens of prompt + output.
    std::size_t repeat_last_n = 64;
    float presence_penalty    = 0.0f; // 0.0 = disabled. OpenAI/vLLM style: logit -= presence if the token was
                                      // generated before, over generated tokens only (not the prompt).
    float frequency_penalty   = 0.0f; // 0.0 = disabled. logit -= frequency * (times generated so far).
    std::uint64_t seed        = 42;

    bool operator==(const SamplingParams&) const = default;

    bool has_penalties() const noexcept {
        return repeat_penalty > 1.0001f || presence_penalty != 0.0f || frequency_penalty != 0.0f;
    }
    // Greedy with no penalties: the LM head can take the zero-logits argmax fast path.
    bool is_plain_greedy() const noexcept { return temperature <= 1e-6f && !has_penalties(); }
};

class LmHead {
public:
    LmHead() = default;
    explicit LmHead(mdspan2d<const bf16> weight) noexcept : weight_(QuantLinearWeight::from_bf16(weight)) {}
    explicit LmHead(QuantLinearWeight weight) noexcept : weight_(weight) {}

    // Greedy argmax: zero logits buffer write (supports BF16 & quantized GGUF/Safetensors!)
    std::size_t forward_argmax(std::span<const bf16> last_hidden,
                               const RuntimePlanner& planner,
                               ThreadPool& pool) const {
        if (!planner.prefers_fused_cpu(1, weight_.rows, last_hidden.size(), static_cast<std::uint8_t>(weight_.format)) && weight_.rows > 0) {
            static thread_local aligned_vector<bf16> logits_bf16;
            if (logits_bf16.size() < weight_.rows) logits_bf16.resize(weight_.rows);
            mdspan2d<const bf16> A(last_hidden.data(), 1, last_hidden.size());
            mdspan2d<bf16> C(logits_bf16.data(), 1, weight_.rows);
            ops::linear_quant_bf16_out(C, A, weight_, nullptr, planner, pool);
            std::size_t best_id = 0;
            float best_val = logits_bf16[0].to_float();
            for (std::size_t i = 1; i < weight_.rows; ++i) {
                float v = logits_bf16[i].to_float();
                if (v > best_val) { best_val = v; best_id = i; }
            }
            return best_id;
        }
        if (HeadScreen* screen = planner.head_screen(); screen && screen->covers(weight_)) {
            static thread_local aligned_vector<float> x;
            if (x.size() < last_hidden.size()) x.resize(last_hidden.size());
            simd::bf16_to_f32_row(last_hidden.data(), x.data(), last_hidden.size());
            const std::size_t threads = planner.plan_linear_for_format(1, weight_.rows, weight_.cols, weight_.format, weight_.row_bytes()).num_threads;
            const std::size_t id = screen->argmax(x.data(), threads, pool);
            if (id != HeadScreen::kNone) return id;
        }
        return ops::linear_argmax_quant(last_hidden, weight_, planner, pool);
    }

    // Speculative batch greedy argmax: streams W_vocab ONCE for M tokens with zero logits write!
    void forward_batch_argmax(mdspan2d<const bf16> hidden_rows,
                              std::span<std::size_t> out_ids,
                              const RuntimePlanner& planner,
                              ThreadPool& pool) const {
        if (!planner.prefers_fused_cpu(hidden_rows.extent(0), weight_.rows, hidden_rows.extent(1), static_cast<std::uint8_t>(weight_.format)) && weight_.rows > 0 && hidden_rows.extent(0) > 0) {
            const std::size_t M = hidden_rows.extent(0);
            const std::size_t V = weight_.rows;
            static thread_local aligned_vector<bf16> logits_bf16;
            if (logits_bf16.size() < M * V) logits_bf16.resize(M * V);
            mdspan2d<bf16> C(logits_bf16.data(), M, V);
            ops::linear_quant_bf16_out(C, hidden_rows, weight_, nullptr, planner, pool);
            for (std::size_t m = 0; m < M; ++m) {
                const bf16* row = logits_bf16.data() + m * V;
                std::size_t best_id = 0;
                float best_val = row[0].to_float();
                for (std::size_t i = 1; i < V; ++i) {
                    float v = row[i].to_float();
                    if (v > best_val) { best_val = v; best_id = i; }
                }
                out_ids[m] = best_id;
            }
            return;
        }
        ops::linear_batch_argmax_quant(hidden_rows, out_ids, weight_, planner, pool);
    }

    // Full FP32 logits (for sampling or logprobs)
    void forward_logits(std::span<const bf16> last_hidden,
                        std::span<float> logits_out,
                        const RuntimePlanner& planner,
                        ThreadPool& pool) const {
        mdspan2d<const bf16> A(last_hidden.data(), 1, last_hidden.size());
        if (!planner.prefers_fused_cpu(1, weight_.rows, last_hidden.size(), static_cast<std::uint8_t>(weight_.format)) && weight_.rows > 0) {
            static thread_local aligned_vector<bf16> logits_bf16;
            if (logits_bf16.size() < weight_.rows) logits_bf16.resize(weight_.rows);
            mdspan2d<bf16> C(logits_bf16.data(), 1, weight_.rows);
            ops::linear_quant_bf16_out(C, A, weight_, nullptr, planner, pool);
            simd::bf16_to_f32_row(logits_bf16.data(), logits_out.data(), weight_.rows);
            return;
        }
        mdspan2d<float> C(logits_out.data(), 1, weight_.rows);
        ops::linear_quant_f32_out(C, A, weight_, nullptr, planner, pool);
    }

    void forward_batch_logits(mdspan2d<const bf16> hidden_rows,
                              mdspan2d<float> logits_out,
                              const RuntimePlanner& planner,
                              ThreadPool& pool) const {
        if (!planner.prefers_fused_cpu(hidden_rows.extent(0), weight_.rows, hidden_rows.extent(1), static_cast<std::uint8_t>(weight_.format)) && weight_.rows > 0 && hidden_rows.extent(0) > 0) {
            const std::size_t M = hidden_rows.extent(0);
            const std::size_t V = weight_.rows;
            static thread_local aligned_vector<bf16> logits_bf16;
            if (logits_bf16.size() < M * V) logits_bf16.resize(M * V);
            mdspan2d<bf16> C(logits_bf16.data(), M, V);
            ops::linear_quant_bf16_out(C, hidden_rows, weight_, nullptr, planner, pool);
            simd::bf16_to_f32_row(logits_bf16.data(), logits_out.data_handle(), M * V);
            return;
        }
        ops::linear_quant_f32_out(logits_out, hidden_rows, weight_, nullptr, planner, pool);
    }

    std::size_t sample_from_logits(std::span<const float> logits,
                                   const SamplingParams& params,
                                   std::mt19937_64& rng,
                                   std::span<const std::size_t> recent_tokens = {},
                                   std::span<const std::size_t> generated_tokens = {}) const {
        const std::size_t V = logits.size();
        if (V == 0) return 0;
        const bool use_rp = (params.repeat_penalty > 1.0001f && !recent_tokens.empty());
        const bool use_pf = ((params.presence_penalty != 0.0f || params.frequency_penalty != 0.0f) &&
                             !generated_tokens.empty());
        const float* active_logits = logits.data();
        static thread_local std::vector<float> penalized_buf;
        static thread_local std::vector<std::size_t> unique_recent;
        if (use_rp || use_pf) {
            penalized_buf.assign(logits.begin(), logits.end());
            active_logits = penalized_buf.data();
        }
        if (use_rp) {
            const std::size_t win = std::min(recent_tokens.size(), params.repeat_last_n > 0 ? params.repeat_last_n : recent_tokens.size());
            const std::size_t start = recent_tokens.size() - win;
            unique_recent.assign(recent_tokens.begin() + start, recent_tokens.end());
            std::sort(unique_recent.begin(), unique_recent.end());
            unique_recent.erase(std::unique(unique_recent.begin(), unique_recent.end()), unique_recent.end());
            const float rp = params.repeat_penalty;
            for (const std::size_t tid : unique_recent) {
                if (tid < V) {
                    float& sc = penalized_buf[tid];
                    sc = (sc > 0.0f) ? (sc / rp) : (sc * rp);
                }
            }
        }
        if (use_pf) {
            // Sort a copy so equal ids are adjacent; each run gives the token's count.
            unique_recent.assign(generated_tokens.begin(), generated_tokens.end());
            std::sort(unique_recent.begin(), unique_recent.end());
            for (std::size_t i = 0; i < unique_recent.size();) {
                std::size_t j = i;
                while (j < unique_recent.size() && unique_recent[j] == unique_recent[i]) ++j;
                const std::size_t tid = unique_recent[i];
                if (tid < V) {
                    penalized_buf[tid] -= params.presence_penalty +
                                          params.frequency_penalty * static_cast<float>(j - i);
                }
                i = j;
            }
        }

        if (params.temperature <= 1e-6f) {
            return static_cast<std::size_t>(std::max_element(active_logits, active_logits + V) - active_logits);
        }
        const float inv_t = 1.0f / params.temperature;
        static thread_local std::vector<std::pair<float, std::size_t>> cands;
        cands.resize(V);
        for (std::size_t i = 0; i < V; ++i) cands[i] = {active_logits[i] * inv_t, i};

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
        const float inv_s = (sum > 0.0f) ? (1.0f / sum) : 1.0f;
        for (auto& c : cands) c.first *= inv_s;

        const float min_prob_thresh = (params.min_p > 0.0f && !cands.empty())
            ? (params.min_p * cands[0].first)
            : 0.0f;
        float cum = 0.0f;
        std::size_t keep = cands.size();
        for (std::size_t i = 0; i < cands.size(); ++i) {
            if (min_prob_thresh > 0.0f && i > 0 && cands[i].first < min_prob_thresh) {
                keep = i;
                break;
            }
            cum += cands[i].first;
            if (cum >= params.top_p) { keep = i + 1; break; }
        }
        cands.resize(keep);
        if (cum <= 0.0f) return cands[0].second;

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
                       ThreadPool& pool,
                       std::span<const std::size_t> recent_tokens = {},
                       std::span<const std::size_t> generated_tokens = {}) const {
        if (params.is_plain_greedy()) {
            return forward_argmax(last_hidden, planner, pool);
        }
        const std::size_t V = weight_.rows;
        if (logits_scratch.size() < V) logits_scratch.resize(V);
        forward_logits(last_hidden, std::span<float>(logits_scratch.data(), V), planner, pool);
        return sample_from_logits(std::span<const float>(logits_scratch.data(), V), params, rng, recent_tokens,
                                  generated_tokens);
    }

    std::size_t vocab_size() const noexcept { return weight_.rows; }
    const QuantLinearWeight& weight() const noexcept { return weight_; }

private:
    QuantLinearWeight weight_;
};

} // namespace drex
