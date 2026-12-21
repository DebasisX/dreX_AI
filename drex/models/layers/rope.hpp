#pragma once

#include "drex/kernels/cpu/kernels.hpp"
#include "drex/common/types.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <span>
#include <string>
#include <vector>
#include <algorithm>

namespace drex {

struct RopeScalingConfig {
    std::string        type;
    float              factor          = 1.0f;
    float              low_freq_factor  = 1.0f;
    float              high_freq_factor = 4.0f;
    std::size_t        orig_max_pos    = 8192;
    std::vector<float> freq_factors;   // Optional per-frequency divisor (Llama 3 rope_freqs / Phi-4 LongRoPE)
    bool               interleaved     = false; // GGUF LLAMA_ROPE_TYPE_NORM (2i, 2i+1) vs NeoX half-split
    // YaRN parameters (HF `_compute_yarn_parameters`)
    float              beta_fast       = 32.0f;
    float              beta_slow       = 1.0f;
    bool               yarn_truncate   = true;
    // Post-processing scale multiplied into cos/sin (HF `attention_scaling`: LongRoPE / YaRN mscale).
    // <= 0 means "derive": 1.0 for most types, 0.1*ln(factor)+1 for YaRN.
    float              attn_factor     = 0.0f;
};

// ============================================================================
// Inverse RoPE frequencies for every HF `rope_type` (default, linear, dynamic, llama3,
// longrope / su, yarn). Mirrors transformers.modeling_rope_utils exactly so that
// cos/sin tables are bit-compatible with the reference implementation. Returns the
// cos/sin post-scaling ("attention factor") through `attn_scale`.
// ============================================================================
inline std::vector<double> compute_rope_inv_freq(float theta, std::size_t rotary_dim,
                                                 const RopeScalingConfig& sc, double& attn_scale) {
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    const std::size_t half = rotary_dim / 2;
    const double base = static_cast<double>(theta);
    const double dim  = static_cast<double>(rotary_dim);
    std::vector<double> inv(half);
    for (std::size_t j = 0; j < half; ++j) {
        inv[j] = 1.0 / std::pow(base, (2.0 * static_cast<double>(j)) / dim);
    }
    attn_scale = 1.0;
    const std::string& t = sc.type;
    const double factor = static_cast<double>(sc.factor);

    if (!sc.freq_factors.empty()) {
        // Explicit per-frequency divisors (GGUF rope_freqs.weight / rope_factors_*.weight, HF LongRoPE ext_factors)
        for (std::size_t j = 0; j < half && j < sc.freq_factors.size(); ++j) {
            if (sc.freq_factors[j] > 0.0f) inv[j] /= static_cast<double>(sc.freq_factors[j]);
        }
    } else if (t == "llama3" && factor > 1.0) {
        const double low_f  = std::max(1e-6, static_cast<double>(sc.low_freq_factor));
        const double high_f = std::max(low_f + 1e-6, static_cast<double>(sc.high_freq_factor));
        const double old_ctx = static_cast<double>(sc.orig_max_pos);
        const double low_w  = old_ctx / low_f;
        const double high_w = old_ctx / high_f;
        for (std::size_t j = 0; j < half; ++j) {
            const double wavelen = kTwoPi / inv[j];
            if (wavelen > low_w) {
                inv[j] /= factor;
            } else if (wavelen >= high_w) {
                const double smooth = (old_ctx / wavelen - low_f) / (high_f - low_f);
                inv[j] = (1.0 - smooth) * (inv[j] / factor) + smooth * inv[j];
            }
        }
    } else if (t == "linear" && factor > 1.0) {
        for (auto& f : inv) f /= factor;
    } else if (t == "yarn" && factor > 1.0) {
        const double orig = static_cast<double>(sc.orig_max_pos);
        auto corr_dim = [&](double rot) {
            return (dim * std::log(orig / (rot * kTwoPi))) / (2.0 * std::log(base));
        };
        double low  = corr_dim(static_cast<double>(sc.beta_fast));
        double high = corr_dim(static_cast<double>(sc.beta_slow));
        if (sc.yarn_truncate) {
            low  = std::floor(low);
            high = std::ceil(high);
        }
        low  = std::max(low, 0.0);
        high = std::min(high, dim - 1.0);
        if (low == high) high += 0.001;
        for (std::size_t j = 0; j < half; ++j) {
            const double ramp = std::clamp((static_cast<double>(j) - low) / (high - low), 0.0, 1.0);
            const double extrap = 1.0 - ramp; // weight of the un-scaled frequency
            inv[j] = (inv[j] / factor) * (1.0 - extrap) + inv[j] * extrap;
        }
        attn_scale = 0.1 * std::log(factor) + 1.0;
    }
    // "dynamic" (NTK) equals the default frequencies until seq_len exceeds max_position_embeddings.
    if (sc.attn_factor > 0.0f) attn_scale = static_cast<double>(sc.attn_factor);
    return inv;
}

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
        double attn_scale = 1.0;
        const std::vector<double> inv = compute_rope_inv_freq(theta, rotary_dim, scaling, attn_scale);
        attn_scale_ = static_cast<float>(attn_scale);
        for (std::size_t j = 0; j < half_dim_; ++j) {
            for (std::size_t pos = 0; pos < max_seq_len_; ++pos) {
                const double angle = static_cast<double>(pos) * inv[j];
                cos_table_[pos * half_dim_ + j] = static_cast<float>(std::cos(angle) * attn_scale);
                sin_table_[pos * half_dim_ + j] = static_cast<float>(std::sin(angle) * attn_scale);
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
    float        attn_scale() const noexcept { return attn_scale_; }
    const float* cos_ptr() const noexcept { return cos_table_.data(); }
    const float* sin_ptr() const noexcept { return sin_table_.data(); }

private:
    std::size_t max_seq_len_ = 0;
    std::size_t rotary_dim_  = 0;
    std::size_t half_dim_    = 0;
    bool        has_mrope_   = false;
    bool        interleaved_ = false;
    float       attn_scale_  = 1.0f;
    std::array<std::size_t, 3> mrope_section_ = {16, 24, 24};
    aligned_vector<float> cos_table_;
    aligned_vector<float> sin_table_;
};

} // namespace drex
