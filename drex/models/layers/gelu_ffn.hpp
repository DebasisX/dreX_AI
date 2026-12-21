#pragma once

#include "drex/models/layers/swiglu_ffn.hpp"
#include "drex/kernels/cpu/kernels.hpp"
#include "drex/common/parallel.hpp"
#include "drex/planner/planner.hpp"
#include "drex/kernels/cpu/quant_weights.hpp"
#include "drex/common/types.hpp"

#include <cstddef>

namespace drex {

// ============================================================================
// Zero-Copy GELU FFN Component: out = fc2(GELU_tanh(fc1(x) + b1)) + b2
// Used by Qwen2-VL, Qwen3-VL / Qwen3.5 / Qwen3.6 Vision Encoders, ViT, BERT, etc.
// ============================================================================
struct GeluWeights {
    mdspan2d<const bf16> fc1_w;       // [intermediate, hidden] (mmap zero-copy!)
    const float*         fc1_b = nullptr;
    mdspan2d<const bf16> fc2_w;       // [hidden, intermediate] (mmap zero-copy!)
    const float*         fc2_b = nullptr;
};

class GeluFfn {
public:
    GeluFfn() = default;
    explicit GeluFfn(GeluWeights w) noexcept : w_(w) {}

    void forward(
        mdspan2d<const bf16> x,
        mdspan2d<bf16> out,
        FfnScratch& scratch,
        const RuntimePlanner& planner,
        ThreadPool& pool) const
    {
        const std::size_t M     = x.extent(0);
        const std::size_t inter = w_.fc1_w.extent(0);
        scratch.ensure(M, inter);

        mdspan2d<bf16> mid(scratch.mid.data(), M, inter);

        // 1. Up projection + optional bias (routes through MultiDeviceDispatcher when GPU/NPU active)
        if (planner.hetero_fn() != nullptr) {
            ops::linear_quant_bf16_out(mid, x, QuantLinearWeight::from_bf16(w_.fc1_w), w_.fc1_b, planner, pool);
        } else {
            ops::linear_bf16_out(mid, x, w_.fc1_w, w_.fc1_b, planner, pool);
        }

        // 2. Vectorized SIMD GELU (PyTorch tanh approximation) in-place
        ops::gelu_tanh_bf16(mid, planner, pool);

        // 3. Down projection + optional bias
        if (planner.hetero_fn() != nullptr) {
            ops::linear_quant_bf16_out(
                out,
                mdspan2d<const bf16>(mid.data_handle(), M, inter),
                QuantLinearWeight::from_bf16(w_.fc2_w), w_.fc2_b, planner, pool);
        } else {
            ops::linear_bf16_out(
                out,
                mdspan2d<const bf16>(mid.data_handle(), M, inter),
                w_.fc2_w, w_.fc2_b, planner, pool);
        }
    }

private:
    GeluWeights w_;
};

} // namespace drex
