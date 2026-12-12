#pragma once

#include "drex/components/swiglu_ffn.hpp"
#include "drex/core/gemm.hpp"
#include "drex/core/parallel.hpp"
#include "drex/core/planner.hpp"
#include "drex/core/simd_ops.hpp"
#include "drex/core/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace drex {

// ============================================================================
// Zero-Copy Sparse Mixture-of-Experts (MoE) FFN
// Supports: Qwen3-MoE (30B-A3B, 235B-A22B), Qwen3.5-MoE (35B, 122B, 397B),
//           Qwen3.6-MoE, Qwen3.8-MoE!
// Supports BOTH:
//   - Packed 3D HF expert tensors (experts.gate_up_proj + experts.down_proj)
//   - Unstacked per-expert tensors (experts.{e}.gate_proj/up_proj/down_proj)
//   - Optional shared expert + sigmoid shared_expert_gate
// ============================================================================
struct MoeWeights {
    QuantLinearWeight router_gate; // [num_experts, hidden]

    // Each expert's zero-copy weight views into mmap (works for both packed & unstacked!)
    std::vector<SwigluWeights> experts;

    // Optional shared expert (Qwen3.5-MoE / Qwen2.5-MoE)
    bool has_shared_expert = false;
    SwigluWeights shared_expert;
    QuantLinearWeight shared_expert_gate; // [1, hidden] (optional)
};

class MoeFfn {
public:
    MoeFfn() = default;
    MoeFfn(std::size_t top_k, bool norm_topk_prob, MoeWeights w) noexcept
        : top_k_(top_k), norm_topk_prob_(norm_topk_prob), w_(std::move(w)) {}

    void forward(
        mdspan2d<const bf16> x,
        mdspan2d<bf16> out,
        FfnScratch& scratch,
        const RuntimePlanner& planner,
        ThreadPool& pool) const noexcept
    {
        const std::size_t M = x.extent(0);
        const std::size_t H = x.extent(1);
        const std::size_t E = w_.experts.size();
        const std::size_t K_sel = std::min(top_k_, E);

        static thread_local aligned_vector<float> router_logits;
        static thread_local aligned_vector<float> acc_out;
        static thread_local aligned_vector<bf16>  exp_out;
        if (router_logits.size() < M * E) router_logits.resize(M * E);
        if (acc_out.size()       < M * H) acc_out.resize(M * H);
        if (exp_out.size()       < H)     exp_out.resize(H);

        // 1. Router logits: [M, E] = x * router_gate^T
        ops::linear_quant_f32_out(mdspan2d<float>(router_logits.data(), M, E),
                                  x, w_.router_gate, nullptr, planner, pool);

        std::fill(acc_out.begin(), acc_out.begin() + M * H, 0.0f);

        // 2. Route each token to its Top-K experts (zero weight copy!)
        std::vector<std::pair<float, std::size_t>> scores(E);
        for (std::size_t m = 0; m < M; ++m) {
            const float* rl = router_logits.data() + m * E;
            float max_l = rl[0];
            for (std::size_t e = 1; e < E; ++e) max_l = std::max(max_l, rl[e]);

            float sum_exp = 0.0f;
            for (std::size_t e = 0; e < E; ++e) {
                float p = simd::fast_exp_scalar(rl[e] - max_l);
                scores[e] = {p, e};
                sum_exp += p;
            }
            float inv_sum = 1.0f / sum_exp;
            for (auto& s : scores) s.first *= inv_sum;

            std::partial_sort(scores.begin(), scores.begin() + K_sel, scores.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });

            float topk_sum = 0.0f;
            for (std::size_t k = 0; k < K_sel; ++k) topk_sum += scores[k].first;
            float norm = (norm_topk_prob_ && topk_sum > 0.0f) ? (1.0f / topk_sum) : 1.0f;

            mdspan2d<const bf16> x_tok(x.data_handle() + m * H, 1, H);
            mdspan2d<bf16>       e_out(exp_out.data(), 1, H);
            float* acc_row = acc_out.data() + m * H;

            for (std::size_t k = 0; k < K_sel; ++k) {
                float weight = scores[k].first * norm;
                std::size_t eid = scores[k].second;
                SwigluFfn expert(w_.experts[eid]);
                expert.forward(x_tok, e_out, scratch, planner, pool);
                for (std::size_t d = 0; d < H; ++d) {
                    acc_row[d] += weight * exp_out[d].to_float();
                }
            }
        }

        // 3. Optional Shared Expert (+ sigmoid gate)
        if (w_.has_shared_expert) {
            static thread_local aligned_vector<bf16> shared_out;
            static thread_local aligned_vector<float> sg_buf;
            if (shared_out.size() < M * H) shared_out.resize(M * H);
            SwigluFfn shared_ffn(w_.shared_expert);
            shared_ffn.forward(x, mdspan2d<bf16>(shared_out.data(), M, H), scratch, planner, pool);

            bool has_gate = w_.shared_expert_gate.valid();
            if (has_gate) {
                if (sg_buf.size() < M) sg_buf.resize(M);
                ops::linear_quant_f32_out(mdspan2d<float>(sg_buf.data(), M, 1),
                                          x, w_.shared_expert_gate, nullptr, planner, pool);
            }
            for (std::size_t m = 0; m < M; ++m) {
                float scale = has_gate ? (1.0f / (1.0f + simd::fast_exp_scalar(-sg_buf[m]))) : 1.0f;
                float* acc_row = acc_out.data() + m * H;
                const bf16* sr = shared_out.data() + m * H;
                for (std::size_t d = 0; d < H; ++d) acc_row[d] += scale * sr[d].to_float();
            }
        }

        // 4. Downcast final FP32 sum to BF16 output
        for (std::size_t m = 0; m < M; ++m) {
            simd::f32_to_bf16_row(acc_out.data() + m * H, out.data_handle() + m * H, H);
        }
    }

private:
    std::size_t top_k_ = 8;
    bool norm_topk_prob_ = true;
    MoeWeights w_;
};

} // namespace drex
