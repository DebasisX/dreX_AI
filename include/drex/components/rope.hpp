#pragma once

#include "drex/core/kernels.hpp"
#include "drex/core/types.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <span>

namespace drex {

// ============================================================================
// Unified RoPE + Partial RoPE + 3D Multimodal M-RoPE (Qwen2 / 2-VL / 3 / 3.5 / 3.6)
// ============================================================================
class RotaryEmbedding {
public:
    RotaryEmbedding() = default;

    RotaryEmbedding(std::size_t max_seq_len, std::size_t rotary_dim, float theta,
                    bool has_mrope = false,
                    std::array<std::size_t, 3> mrope_section = {16, 24, 24})
        : max_seq_len_(max_seq_len),
          rotary_dim_(rotary_dim),
          half_dim_(rotary_dim / 2),
          has_mrope_(has_mrope),
          mrope_section_(mrope_section),
          cos_table_(max_seq_len * (rotary_dim / 2)),
          sin_table_(max_seq_len * (rotary_dim / 2))
    {
        for (std::size_t j = 0; j < half_dim_; ++j) {
            double inv_freq = 1.0 / std::pow(static_cast<double>(theta),
                                             (2.0 * static_cast<double>(j)) / static_cast<double>(rotary_dim));
            for (std::size_t pos = 0; pos < max_seq_len_; ++pos) {
                double angle = static_cast<double>(pos) * inv_freq;
                cos_table_[pos * half_dim_ + j] = static_cast<float>(std::cos(angle));
                sin_table_[pos * half_dim_ + j] = static_cast<float>(std::sin(angle));
            }
        }
    }

    // Standard 1D RoPE (also exact for text tokens in M-RoPE since t == h == w == pos!)
    void apply_head(std::span<bf16> head, std::size_t pos) const noexcept {
        std::size_t p = pos < max_seq_len_ ? pos : (max_seq_len_ - 1);
        std::span<bf16> rot_slice(head.data(), std::min(rotary_dim_, head.size()));
        std::span<const float> c(cos_table_.data() + p * half_dim_, half_dim_);
        std::span<const float> s(sin_table_.data() + p * half_dim_, half_dim_);
        ops::apply_rope_half_split_bf16(rot_slice, c, s);
    }

    // 3D M-RoPE for multimodal tokens (t, h, w) split across mrope_section[3]
    void apply_head_3d(std::span<bf16> head, std::array<std::size_t, 3> pos3d) const noexcept {
        if (!has_mrope_ || (pos3d[0] == pos3d[1] && pos3d[1] == pos3d[2])) {
            apply_head(head, pos3d[0]);
            return;
        }
        const std::size_t rdim = std::min(rotary_dim_, head.size());
        const std::size_t half = rdim / 2;
        std::size_t offset = 0;
        for (std::size_t axis = 0; axis < 3 && offset < half; ++axis) {
            std::size_t sec = std::min(mrope_section_[axis], half - offset);
            std::size_t p = pos3d[axis] < max_seq_len_ ? pos3d[axis] : (max_seq_len_ - 1);
            const float* c = cos_table_.data() + p * half_dim_ + offset;
            const float* s = sin_table_.data() + p * half_dim_ + offset;
            for (std::size_t i = 0; i < sec; ++i) {
                std::size_t idx = offset + i;
                float x0 = head[idx].to_float();
                float x1 = head[idx + half].to_float();
                head[idx]        = bf16::from_float(x0 * c[i] - x1 * s[i]);
                head[idx + half] = bf16::from_float(x1 * c[i] + x0 * s[i]);
            }
            offset += sec;
        }
    }

    std::size_t  rotary_dim() const noexcept { return rotary_dim_; }
    std::size_t  max_seq_len() const noexcept { return max_seq_len_; }
    const float* cos_ptr() const noexcept { return cos_table_.data(); }
    const float* sin_ptr() const noexcept { return sin_table_.data(); }

private:
    std::size_t max_seq_len_ = 0;
    std::size_t rotary_dim_  = 0;
    std::size_t half_dim_    = 0;
    bool        has_mrope_   = false;
    std::array<std::size_t, 3> mrope_section_ = {16, 24, 24};
    aligned_vector<float> cos_table_;
    aligned_vector<float> sin_table_;
};

} // namespace drex
