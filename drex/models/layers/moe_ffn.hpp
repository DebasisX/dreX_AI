#pragma once

#include "drex/models/layers/swiglu_ffn.hpp"
#include "drex/common/parallel.hpp"
#include "drex/planner/planner.hpp"
#include "drex/kernels/cpu/simd_ops.hpp"
#include "drex/common/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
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

    // Optional shared expert (Qwen3.5-MoE / Qwen2.5-MoE / DeepSeek-V2/V3 / Llama-4)
    bool has_shared_expert = false;
    SwigluWeights shared_expert;
    QuantLinearWeight shared_expert_gate; // [1, hidden] (optional)

    // DeepSeek-V3 / MoE sigmoid routing & scaling
    const float* routing_bias = nullptr; // optional [num_experts] e_score_correction_bias
    bool use_sigmoid_router = false;
    float routed_scaling_factor = 1.0f;

    // Group-limited routing (DeepSeek-V2 `group_limited_greedy`, DeepSeek-V3 `noaux_tc`):
    // experts are split into n_group groups; only the best topk_group groups are eligible.
    // Group score = max expert score (V2) or sum of the top-2 expert scores (V3).
    std::size_t n_group        = 1;
    std::size_t topk_group     = 1;
    bool        group_score_top2 = false;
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
        ThreadPool& pool) const
    {
        const std::size_t M = x.extent(0);
        const std::size_t H = x.extent(1);
        const std::size_t E = w_.experts.size();
        if (M == 0 || H == 0) return;
        if (E == 0) {
            std::fill_n(out.data_handle(), M * H, bf16{0});
            return;
        }
        const std::size_t K_sel = std::min(top_k_, E);

        static thread_local aligned_vector<float> router_logits;
        static thread_local aligned_vector<float> acc_out;
        static thread_local aligned_vector<bf16>  exp_in;
        static thread_local aligned_vector<bf16>  exp_out;
        static thread_local aligned_vector<bf16>  router_bf16;
        if (router_logits.size() < M * E) router_logits.resize(M * E);
        if (acc_out.size()       < M * H) acc_out.resize(M * H);

        // 1. Router logits: [M, E] = x * router_gate^T (GPU/NPU offloaded when hetero active)
        if (planner.hetero_fn() != nullptr) {
            if (router_bf16.size() < M * E) router_bf16.resize(M * E);
            ops::linear_quant_bf16_out(mdspan2d<bf16>(router_bf16.data(), M, E),
                                       x, w_.router_gate, nullptr, planner, pool);
            simd::bf16_to_f32_row(router_bf16.data(), router_logits.data(), M * E);
        } else {
            ops::linear_quant_f32_out(mdspan2d<float>(router_logits.data(), M, E),
                                      x, w_.router_gate, nullptr, planner, pool);
        }

        std::fill(acc_out.begin(), acc_out.begin() + M * H, 0.0f);

        // 2. Route each token to Top-K experts + Grouped-GEMM batching when M > 1
        struct TokenAssign { std::size_t m; std::size_t k; };
        static thread_local std::vector<std::vector<TokenAssign>> expert_buckets;
        // Batched path: expert outputs are parked per (token, rank) and summed afterwards in rank order, exactly like
        // the M == 1 path, so a token's FP32 accumulation order (and its result) does not depend on the batch.
        static thread_local aligned_vector<bf16> tok_out;
        static thread_local std::vector<float>   tok_w;
        if (M > 1) {
            if (tok_out.size() < M * K_sel * H) tok_out.resize(M * K_sel * H);
            if (tok_w.size() < M * K_sel) tok_w.resize(M * K_sel);
            if (expert_buckets.size() < E) expert_buckets.resize(E);
            for (std::size_t e = 0; e < E; ++e) expert_buckets[e].clear();
        }

        std::vector<std::pair<float, std::size_t>> scores(E);
        std::vector<float> raw_probs(E);
        if (exp_out.size() < H) exp_out.resize(H);

        for (std::size_t m = 0; m < M; ++m) {
            const float* rl = router_logits.data() + m * E;
            if (w_.use_sigmoid_router) {
                for (std::size_t e = 0; e < E; ++e) {
                    float p = 1.0f / (1.0f + simd::fast_exp_scalar(-rl[e]));
                    raw_probs[e] = p;
                    float sel_s = w_.routing_bias ? (p + w_.routing_bias[e]) : p;
                    scores[e] = {sel_s, e};
                }
            } else {
                float max_l = rl[0];
                for (std::size_t e = 1; e < E; ++e) max_l = std::max(max_l, rl[e]);
                float sum_exp = 0.0f;
                for (std::size_t e = 0; e < E; ++e) {
                    float p = simd::fast_exp_scalar(rl[e] - max_l);
                    raw_probs[e] = p;
                    sum_exp += p;
                }
                float inv_sum = 1.0f / sum_exp;
                for (std::size_t e = 0; e < E; ++e) {
                    raw_probs[e] *= inv_sum;
                    scores[e] = {raw_probs[e], e};
                }
            }

            if (w_.n_group > 1 && w_.topk_group < w_.n_group && E % w_.n_group == 0) {
                // Mask out experts outside the best `topk_group` groups (selection scores include the bias).
                const std::size_t per = E / w_.n_group;
                std::vector<std::pair<float, std::size_t>> gsc(w_.n_group);
                for (std::size_t gi = 0; gi < w_.n_group; ++gi) {
                    float b1 = -std::numeric_limits<float>::infinity(), b2 = b1;
                    for (std::size_t e = gi * per; e < (gi + 1) * per; ++e) {
                        const float v = scores[e].first;
                        if (v > b1) { b2 = b1; b1 = v; } else if (v > b2) { b2 = v; }
                    }
                    gsc[gi] = {w_.group_score_top2 ? (b1 + (per > 1 ? b2 : 0.0f)) : b1, gi};
                }
                std::partial_sort(gsc.begin(), gsc.begin() + w_.topk_group, gsc.end(),
                                  [](const auto& a, const auto& b) { return a.first > b.first; });
                std::vector<std::uint8_t> keep(w_.n_group, 0);
                for (std::size_t k = 0; k < w_.topk_group; ++k) keep[gsc[k].second] = 1;
                for (std::size_t e = 0; e < E; ++e) {
                    // HF masks with 0.0 (scores are >= 0 for both softmax and sigmoid routers)
                    if (!keep[e / per]) scores[e].first = 0.0f;
                }
            }
            std::partial_sort(scores.begin(), scores.begin() + K_sel, scores.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });

            float topk_sum = 0.0f;
            for (std::size_t k = 0; k < K_sel; ++k) topk_sum += raw_probs[scores[k].second];
            float norm = ((norm_topk_prob_ && topk_sum > 0.0f) ? (1.0f / topk_sum) : 1.0f) * w_.routed_scaling_factor;

            if (M == 1) {
                mdspan2d<const bf16> x_tok(x.data_handle(), 1, H);
                mdspan2d<bf16>       e_out(exp_out.data(), 1, H);
                float* acc_row = acc_out.data();
                for (std::size_t k = 0; k < K_sel; ++k) {
                    std::size_t eid = scores[k].second;
                    float weight = raw_probs[eid] * norm;
                    SwigluFfn expert(w_.experts[eid]);
                    expert.forward(x_tok, e_out, scratch, planner, pool);
                    for (std::size_t d = 0; d < H; ++d) {
                        acc_row[d] += weight * exp_out[d].to_float();
                    }
                }
            } else {
                for (std::size_t k = 0; k < K_sel; ++k) {
                    std::size_t eid = scores[k].second;
                    tok_w[m * K_sel + k] = raw_probs[eid] * norm;
                    expert_buckets[eid].push_back(TokenAssign{m, k});
                }
            }
        }

        if (M > 1) {
            for (std::size_t eid = 0; eid < E; ++eid) {
                const auto& bucket = expert_buckets[eid];
                if (bucket.empty()) continue;
                const std::size_t cnt = bucket.size();
                if (exp_in.size()  < cnt * H) exp_in.resize(cnt * H);
                if (exp_out.size() < cnt * H) exp_out.resize(cnt * H);

                for (std::size_t i = 0; i < cnt; ++i) {
                    std::memcpy(exp_in.data() + i * H, x.data_handle() + bucket[i].m * H, H * sizeof(bf16));
                }
                SwigluFfn expert(w_.experts[eid]);
                expert.forward(mdspan2d<const bf16>(exp_in.data(), cnt, H),
                               mdspan2d<bf16>(exp_out.data(), cnt, H),
                               scratch, planner, pool);

                for (std::size_t i = 0; i < cnt; ++i) {
                    std::memcpy(tok_out.data() + (bucket[i].m * K_sel + bucket[i].k) * H,
                                exp_out.data() + i * H, H * sizeof(bf16));
                }
            }
            for (std::size_t m = 0; m < M; ++m) {
                float* acc_row = acc_out.data() + m * H;
                for (std::size_t k = 0; k < K_sel; ++k) {
                    const float weight = tok_w[m * K_sel + k];
                    const bf16* erow = tok_out.data() + (m * K_sel + k) * H;
                    for (std::size_t d = 0; d < H; ++d) {
                        acc_row[d] += weight * erow[d].to_float();
                    }
                }
            }
        }

        // 3. Optional Shared Expert (+ sigmoid gate)
        if (w_.has_shared_expert) {
            static thread_local aligned_vector<bf16> shared_out;
            static thread_local aligned_vector<bf16> sg_bf16;
            static thread_local aligned_vector<float> sg_buf;
            if (shared_out.size() < M * H) shared_out.resize(M * H);
            SwigluFfn shared_ffn(w_.shared_expert);
            shared_ffn.forward(x, mdspan2d<bf16>(shared_out.data(), M, H), scratch, planner, pool);

            bool has_gate = w_.shared_expert_gate.valid();
            if (has_gate) {
                if (sg_buf.size() < M) sg_buf.resize(M);
                if (planner.hetero_fn() != nullptr) {
                    if (sg_bf16.size() < M) sg_bf16.resize(M);
                    ops::linear_quant_bf16_out(mdspan2d<bf16>(sg_bf16.data(), M, 1),
                                               x, w_.shared_expert_gate, nullptr, planner, pool);
                    simd::bf16_to_f32_row(sg_bf16.data(), sg_buf.data(), M);
                } else {
                    ops::linear_quant_f32_out(mdspan2d<float>(sg_buf.data(), M, 1),
                                              x, w_.shared_expert_gate, nullptr, planner, pool);
                }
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

    const MoeWeights& weights() const noexcept { return w_; }

private:
    std::size_t top_k_ = 8;
    bool norm_topk_prob_ = true;
    MoeWeights w_;
};

} // namespace drex
