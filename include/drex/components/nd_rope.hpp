#pragma once

#include "drex/core/types.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <span>
#include <vector>

namespace drex {

// ============================================================================
// 3-Axis DiT Rotary Positional Embedding (`axes_dims_rope = [16, 56, 56]`, sum = 128)
// Used by QwenImage21Transformer2DModel & QwenImageTransformer2DModel:
//   - Axis 0 (dim 16): stream / frame / image-id coordinate
//   - Axis 1 (dim 56): height patch coordinate
//   - Axis 2 (dim 56): width  patch coordinate
// ============================================================================
class AxialRopeTable {
public:
    AxialRopeTable() = default;

    AxialRopeTable(std::array<std::size_t, 3> axes_dims, float theta = 10000.0f)
        : axes_dims_(axes_dims), theta_(theta)
    {
        head_dim_ = axes_dims_[0] + axes_dims_[1] + axes_dims_[2];
    }

    // Precompute per-token [seq_len, head_dim / 2] cos & sin tables for arbitrary 3D coords!
    struct TokenFreqs {
        std::size_t seq_len  = 0;
        std::size_t half_dim = 0;
        aligned_vector<float> cos_buf; // [seq_len, half_dim]
        aligned_vector<float> sin_buf; // [seq_len, half_dim]
    };

    TokenFreqs build(std::span<const std::array<float, 3>> coords) const {
        TokenFreqs tf;
        tf.seq_len  = coords.size();
        tf.half_dim = head_dim_ / 2;
        tf.cos_buf.resize(tf.seq_len * tf.half_dim);
        tf.sin_buf.resize(tf.seq_len * tf.half_dim);

        for (std::size_t t = 0; t < tf.seq_len; ++t) {
            float* c_row = tf.cos_buf.data() + t * tf.half_dim;
            float* s_row = tf.sin_buf.data() + t * tf.half_dim;
            std::size_t off = 0;
            for (std::size_t ax = 0; ax < 3; ++ax) {
                std::size_t d_ax = axes_dims_[ax];
                std::size_t half_ax = d_ax / 2;
                double pos = static_cast<double>(coords[t][ax]);
                for (std::size_t j = 0; j < half_ax; ++j) {
                    double inv_freq = 1.0 / std::pow(static_cast<double>(theta_),
                                                     (2.0 * static_cast<double>(j)) / static_cast<double>(d_ax));
                    double ang = pos * inv_freq;
                    c_row[off + j] = static_cast<float>(std::cos(ang));
                    s_row[off + j] = static_cast<float>(std::sin(ang));
                }
                off += half_ax;
            }
        }
        return tf;
    }

    // Interleaved complex-pair RoPE (Flux / Qwen-Image DiT convention: [x0, x1] -> [x0*c - x1*s, x0*s + x1*c])
    static inline void apply_token_heads(
        bf16* token_q_or_k, std::size_t num_heads, std::size_t head_dim,
        const float* cos_row, const float* sin_row) noexcept
    {
        const std::size_t half = head_dim / 2;
        for (std::size_t h = 0; h < num_heads; ++h) {
            bf16* hp = token_q_or_k + h * head_dim;
            for (std::size_t j = 0; j < half; ++j) {
                float x0 = hp[2 * j + 0].to_float();
                float x1 = hp[2 * j + 1].to_float();
                float c  = cos_row[j];
                float s  = sin_row[j];
                hp[2 * j + 0] = bf16::from_float(x0 * c - x1 * s);
                hp[2 * j + 1] = bf16::from_float(x0 * s + x1 * c);
            }
        }
    }

private:
    std::array<std::size_t, 3> axes_dims_ = {16, 56, 56};
    std::size_t head_dim_ = 128;
    float theta_ = 10000.0f;
};

} // namespace drex
