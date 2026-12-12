#pragma once

#include "drex/core/gemm.hpp"
#include "drex/core/parallel.hpp"
#include "drex/core/planner.hpp"
#include "drex/core/quant_weights.hpp"
#include "drex/core/types.hpp"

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
        ThreadPool& pool) const noexcept
    {
        const std::size_t M = x.extent(0);
        const std::size_t inter = w_.w_gate.rows;
        scratch.ensure(M, inter);

        mdspan2d<bf16> mid(scratch.mid.data(), M, inter);

        // Phase 1: Single-barrier Fused Gate + Up + SwiGLU (BF16 & Quantized GGUF/Safetensors!)
        ops::fused_gate_up_swiglu_quant_bf16(mid, x, w_.w_gate, w_.w_up, planner, pool);

        // Phase 2: Down projection
        ops::linear_quant_bf16_out(
            out,
            mdspan2d<const bf16>(mid.data_handle(), M, inter),
            w_.w_down, nullptr, planner, pool);
    }

private:
    SwigluWeights w_;
};

} // namespace drex
