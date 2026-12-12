#pragma once

#include "drex/core/quant_weights.hpp"
#include "drex/core/simd_ops.hpp"
#include "drex/core/types.hpp"

#include <cmath>
#include <cstddef>

namespace drex {

// ============================================================================
// Diffusion Timestep Embedder (Sinusoidal Fourier [freq_dim=256] + 2-Layer SiLU MLP)
// Matches `time_text_embed.timestep_embedder` in QwenImage21Transformer2DModel
// ============================================================================
struct TimestepEmbedWeights {
    QuantLinearWeight linear_1; // [inner_dim, freq_dim]
    const float*      bias_1 = nullptr;
    QuantLinearWeight linear_2; // [inner_dim, inner_dim]
    const float*      bias_2 = nullptr;
    std::size_t       freq_dim = 256;
};

class TimestepEmbedder {
public:
    TimestepEmbedder() = default;
    explicit TimestepEmbedder(TimestepEmbedWeights w) noexcept : w_(w) {}

    bool valid() const noexcept { return w_.linear_1.valid() && w_.linear_2.valid(); }

    // Computes temb [1, inner_dim] in BF16 for timestep `t` (typically scaled in [0, 1000])
    void forward(float timestep, aligned_vector<bf16>& out_temb,
                 const RuntimePlanner& planner, ThreadPool& pool) const
    {
        const std::size_t fdim = w_.linear_1.cols;
        const std::size_t hdim = w_.linear_2.rows;
        const std::size_t half = fdim / 2;

        aligned_vector<bf16> emb(fdim);
        const double log_max = std::log(10000.0);
        for (std::size_t i = 0; i < half; ++i) {
            double freq = std::exp(-log_max * static_cast<double>(i) / static_cast<double>(half));
            double arg  = static_cast<double>(timestep) * freq;
            // Diffusers flip_sin_to_cos=True: [cos, sin]
            emb[i]        = bf16::from_float(static_cast<float>(std::cos(arg)));
            emb[i + half] = bf16::from_float(static_cast<float>(std::sin(arg)));
        }

        aligned_vector<float> mid_f32(w_.linear_1.rows);
        ops::linear_quant_f32_out(
            mdspan2d<float>(mid_f32.data(), 1, w_.linear_1.rows),
            mdspan2d<const bf16>(emb.data(), 1, fdim),
            w_.linear_1, w_.bias_1, planner, pool);

        aligned_vector<bf16> mid_bf16(w_.linear_1.rows);
        for (std::size_t i = 0; i < mid_f32.size(); ++i) {
            float x = mid_f32[i];
            float silu = x / (1.0f + simd::fast_exp_scalar(-x));
            mid_bf16[i] = bf16::from_float(silu);
        }

        out_temb.resize(hdim);
        ops::linear_quant_bf16_out(
            mdspan2d<bf16>(out_temb.data(), 1, hdim),
            mdspan2d<const bf16>(mid_bf16.data(), 1, mid_bf16.size()),
            w_.linear_2, w_.bias_2, planner, pool);
    }

private:
    TimestepEmbedWeights w_;
};

} // namespace drex
