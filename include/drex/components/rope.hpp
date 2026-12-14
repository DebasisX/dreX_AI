#pragma once

#include "drex/core/kernels.hpp"
#include "drex/core/types.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <span>
#include <string>

namespace drex {

struct RopeScalingConfig {
    std::string        type;
    float              factor          = 1.0f;
    float              low_freq_factor  = 1.0f;
    float              high_freq_factor = 4.0f;
    std::size_t        orig_max_pos    = 8192;
    std::vector<float> freq_factors;   // Optional per-frequency divisor (Llama 3 rope_freqs / Phi-4 LongRoPE)
    bool               interleaved     = false; // GGUF LLAMA_ROPE_TYPE_NORM (2i, 2i+1) vs NeoX half-split
};

// ============================================================================
// Unified RoPE + Partial RoPE + Llama-3/YaRN/Linear Scaling + 3D M-RoPE
// ============================================================================
class RotaryEmbedding {
public:
    RotaryEmbedding() = default;

    RotaryEmbedding(std::size_t max_seq_len, std::size_t rotary_dim, float theta,
                    bool has_mrope = false,
                    std::array<std::size_t, 3> mrope_section = {16, 24, 24},
                    RopeScalingConfig scaling = {})
        : max_seq_len_(max_seq_len),
          rotary_dim_(rotary_dim),
          half_dim_(rotary_dim / 2),
          has_mrope_(has_mrope),
          interleaved_(scaling.interleaved),
          mrope_section_(mrope_section),
          cos_table_(max_seq_len * (rotary_dim / 2)),
          sin_table_(max_seq_len * (rotary_dim / 2))
    {
        constexpr double kTwoPi = 6.283185307179586476925286766559;
        for (std::size_t j = 0; j < half_dim_; ++j) {
            double inv_freq = 1.0 / std::pow(static_cast<double>(theta),
                                             (2.0 * static_cast<double>(j)) / static_cast<double>(rotary_dim));
            if (j < scaling.freq_factors.size() && scaling.freq_factors[j] > 0.0f) {
                // Explicit per-frequency scaling divisors override parametric scaling (GGUF rope_freqs / HF LongRoPE)
                inv_freq /= static_cast<double>(scaling.freq_factors[j]);
            } else if (scaling.factor > 1.0f && !scaling.type.empty()) {
                if (scaling.type == "llama3") {
                    double wavelen = kTwoPi / inv_freq;
                    const double low_f  = std::max(1e-6, static_cast<double>(scaling.low_freq_factor));
                    const double high_f = std::max(low_f + 1e-6, static_cast<double>(scaling.high_freq_factor));
                    double low_w   = static_cast<double>(scaling.orig_max_pos) / low_f;
                    double high_w  = static_cast<double>(scaling.orig_max_pos) / high_f;
                    if (wavelen > low_w) {
                        inv_freq /= static_cast<double>(scaling.factor);
                    } else if (wavelen >= high_w) {
                        double smooth = (static_cast<double>(scaling.orig_max_pos) / wavelen - low_f) / (high_f - low_f);
                        inv_freq = (1.0 - smooth) * (inv_freq / static_cast<double>(scaling.factor)) + smooth * inv_freq;
                    }
                } else if (scaling.type == "linear") {
                    inv_freq /= static_cast<double>(scaling.factor);
                } else if (scaling.type == "yarn" || scaling.type == "dynamic" || scaling.type == "longrope") {
                    double ratio = static_cast<double>(j) / std::max<double>(1.0, static_cast<double>(half_dim_));
                    double scaled = inv_freq / static_cast<double>(scaling.factor);
                    inv_freq = scaled * ratio + inv_freq * (1.0 - ratio);
                }
            }
            for (std::size_t pos = 0; pos < max_seq_len_; ++pos) {
                double angle = static_cast<double>(pos) * inv_freq;
                cos_table_[pos * half_dim_ + j] = static_cast<float>(std::cos(angle));
                sin_table_[pos * half_dim_ + j] = static_cast<float>(std::sin(angle));
            }
        }
    }

    // Standard 1D RoPE (also exact for text tokens in M-RoPE since t == h == w == pos!)
    void apply_head(std::span<bf16> head, std::size_t pos) const noexcept {
        if (max_seq_len_ == 0 || half_dim_ == 0 || cos_table_.empty()) return;
        std::size_t p = pos < max_seq_len_ ? pos : (max_seq_len_ - 1);
        std::span<bf16> rot_slice(head.data(), std::min(rotary_dim_, head.size()));
        std::span<const float> c(cos_table_.data() + p * half_dim_, half_dim_);
        std::span<const float> s(sin_table_.data() + p * half_dim_, half_dim_);
        if (interleaved_) {
            ops::apply_rope_interleaved_bf16(rot_slice, c, s);
        } else {
            ops::apply_rope_half_split_bf16(rot_slice, c, s);
        }
    }

    // 3D M-RoPE for multimodal tokens (t, h, w) split across mrope_section[3]
    void apply_head_3d(std::span<bf16> head, std::array<std::size_t, 3> pos3d) const noexcept {
        if (max_seq_len_ == 0 || half_dim_ == 0 || cos_table_.empty()) return;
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
    bool         interleaved() const noexcept { return interleaved_; }
    const float* cos_ptr() const noexcept { return cos_table_.data(); }
    const float* sin_ptr() const noexcept { return sin_table_.data(); }

private:
    std::size_t max_seq_len_ = 0;
    std::size_t rotary_dim_  = 0;
    std::size_t half_dim_    = 0;
    bool        has_mrope_   = false;
    bool        interleaved_ = false;
    std::array<std::size_t, 3> mrope_section_ = {16, 24, 24};
    aligned_vector<float> cos_table_;
    aligned_vector<float> sin_table_;
};

} // namespace drex
