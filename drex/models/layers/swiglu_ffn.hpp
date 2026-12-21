#pragma once

#include "drex/common/parallel.hpp"
#include "drex/planner/planner.hpp"
#include "drex/kernels/cpu/quant_weights.hpp"
#include "drex/common/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace drex {

struct FfnScratch {
    aligned_vector<bf16> mid; // [max_batch_seq, intermediate_size]

    void ensure(std::size_t seq_len, std::size_t inter_dim) {
        if (mid.size() < seq_len * inter_dim) mid.resize(seq_len * inter_dim);
    }
};

// gelu_tanh(g) * u and silu(g) * u over one block, in place in g. Out of line so every call compiles to one body.
DREX_NOINLINE inline void geglu_block(bf16* __restrict g, const bf16* __restrict u, std::size_t len) noexcept {
    constexpr float kSqrt2OverPi = 0.7978845608f;
    for (std::size_t i = 0; i < len; ++i) {
        const float x = g[i].to_float();
        const float gelu = 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * (x + 0.044715f * x * x * x)));
        g[i] = bf16::from_float(gelu * u[i].to_float());
    }
}
DREX_NOINLINE inline void silu_mul_block(bf16* __restrict g, const bf16* __restrict u, std::size_t len) noexcept {
    for (std::size_t i = 0; i < len; ++i) {
        const float x = g[i].to_float();
        g[i] = bf16::from_float(x / (1.0f + simd::fast_exp_scalar(-x)) * u[i].to_float());
    }
}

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

        // Phase 1: Gate + Up + (SwiGLU or GeGLU) (routed through MultiDeviceDispatcher only when GPU/NPU participates)
        const bool use_fused_cpu = planner.prefers_fused_cpu(
            M, inter, x.extent(1), static_cast<std::uint8_t>(w_.w_gate.format));
        if (!use_fused_cpu) {
            static thread_local aligned_vector<bf16> up_buf;
            if (up_buf.size() < M * inter) up_buf.resize(M * inter);
            mdspan2d<bf16> up_view(up_buf.data(), M, inter);
            ops::linear_quant_bf16_out(mid, x, w_.w_gate, nullptr, planner, pool);
            ops::linear_quant_bf16_out(up_view, x, w_.w_up, nullptr, planner, pool);
            bf16* g_ptr = mid.data_handle();
            const bf16* u_ptr = up_buf.data();
            const std::size_t nth = planner.plan_elementwise(M, inter).num_threads;
            // Work items are fixed (row, 256-column block) pairs, so every element is computed by the same code
            // (same vector / scalar split) whatever the batch size: decode output never depends on batch composition.
            constexpr std::size_t kBlk = 256;
            const std::size_t nblk = (inter + kBlk - 1) / kBlk;
            const bool geglu = w_.use_geglu;
            pool.parallel_for(M * nblk, 1, nth, [=](std::size_t t0, std::size_t t1, std::size_t) {
                for (std::size_t t = t0; t < t1; ++t) {
                    const std::size_t m = t / nblk, c0 = (t % nblk) * kBlk;
                    const std::size_t off = m * inter + c0, len = std::min(kBlk, inter - c0);
                    if (geglu) geglu_block(g_ptr + off, u_ptr + off, len);
                    else       silu_mul_block(g_ptr + off, u_ptr + off, len);
                }
            });
        } else {
            ops::fused_gate_up_swiglu_quant_bf16(mid, x, w_.w_gate, w_.w_up, planner, pool, w_.use_geglu);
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
