#pragma once

#include "drex/core/parallel.hpp"
#include "drex/core/planner.hpp"
#include "drex/core/quant_weights.hpp"
#include "drex/core/types.hpp"

#include <cmath>
#include <cstddef>

namespace drex {

struct FfnScratch {
    aligned_vector<bf16> mid; // [max_batch_seq, intermediate_size]

    void ensure(std::size_t seq_len, std::size_t inter_dim) {
        if (mid.size() < seq_len * inter_dim) mid.resize(seq_len * inter_dim);
    }
};

struct SwigluWeights {
    QuantLinearWeight w_gate; // [intermediate, hidden]
    QuantLinearWeight w_up;   // [intermediate, hidden]
    QuantLinearWeight w_down; // [hidden, intermediate]
    bool use_geglu = false;   // Gemma 2/3 GeGLU: gelu_tanh(gate) * up
};

class SwigluFfn {
public:
    SwigluFfn() = default;
    explicit SwigluFfn(SwigluWeights w) noexcept : w_(w) {}

    void forward(
        mdspan2d<const bf16> x,
        mdspan2d<bf16> out,
        FfnScratch& scratch,
        const RuntimePlanner& planner,
        ThreadPool& pool) const
    {
        const std::size_t M = x.extent(0);
        const std::size_t inter = w_.w_gate.rows;
        scratch.ensure(M, inter);

        mdspan2d<bf16> mid(scratch.mid.data(), M, inter);

        // Phase 1: Gate + Up + (SwiGLU or GeGLU) (routed through MultiDeviceDispatcher when GPU/NPU is active)
        if (planner.hetero_fn() != nullptr || w_.use_geglu) {
            static thread_local aligned_vector<bf16> up_buf;
            if (up_buf.size() < M * inter) up_buf.resize(M * inter);
            mdspan2d<bf16> up_view(up_buf.data(), M, inter);
            ops::linear_quant_bf16_out(mid, x, w_.w_gate, nullptr, planner, pool);
            ops::linear_quant_bf16_out(up_view, x, w_.w_up, nullptr, planner, pool);
            bf16* g_ptr = mid.data_handle();
            const bf16* u_ptr = up_buf.data();
            const std::size_t total = M * inter;
            const std::size_t nth = planner.plan_elementwise(M, inter).num_threads;
            if (w_.use_geglu) {
                constexpr float kSqrt2OverPi = 0.7978845608f;
                pool.parallel_for(total, 256, nth, [=](std::size_t i0, std::size_t i1, std::size_t) {
                    for (std::size_t i = i0; i < i1; ++i) {
                        const float g = g_ptr[i].to_float();
                        const float gelu = 0.5f * g * (1.0f + std::tanh(kSqrt2OverPi * (g + 0.044715f * g * g * g)));
                        g_ptr[i] = bf16::from_float(gelu * u_ptr[i].to_float());
                    }
                });
            } else {
                pool.parallel_for(total, 256, nth, [=](std::size_t i0, std::size_t i1, std::size_t) {
                    for (std::size_t i = i0; i < i1; ++i) {
                        const float g = g_ptr[i].to_float();
                        const float silu = g / (1.0f + simd::fast_exp_scalar(-g));
                        g_ptr[i] = bf16::from_float(silu * u_ptr[i].to_float());
                    }
                });
            }
        } else {
            ops::fused_gate_up_swiglu_quant_bf16(mid, x, w_.w_gate, w_.w_up, planner, pool);
        }

        // Phase 2: Down projection
        ops::linear_quant_bf16_out(
            out,
            mdspan2d<const bf16>(mid.data_handle(), M, inter),
            w_.w_down, nullptr, planner, pool);
    }

    const SwigluWeights& weights() const noexcept { return w_; }

private:
    SwigluWeights w_;
};

} // namespace drex
