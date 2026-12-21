#pragma once

#include "drex/common/numa_mem.hpp"
#include "drex/common/types.hpp"

#include <algorithm>
#include <cmath>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace drex {

enum class KvCacheDtype : std::uint8_t {
    BF16     = 0,
    INT8     = 1,
    FP8_E4M3 = 2,
    Q4_0     = 3,
};

inline const char* kv_dtype_name(KvCacheDtype dt) noexcept {
    switch (dt) {
        case KvCacheDtype::BF16:     return "bf16";
        case KvCacheDtype::INT8:     return "int8";
        case KvCacheDtype::FP8_E4M3: return "fp8_e4m3";
        case KvCacheDtype::Q4_0:     return "q4_0";
        default:                     return "bf16";
    }
}

inline KvCacheDtype parse_kv_dtype(std::string_view s) noexcept {
    std::string lo;
    lo.reserve(s.size());
    for (unsigned char c : s) lo.push_back(static_cast<char>(std::tolower(c)));
    if (lo == "int8" || lo == "q8" || lo == "q8_0") return KvCacheDtype::INT8;
    if (lo == "fp8" || lo == "fp8_e4m3" || lo == "e4m3") return KvCacheDtype::FP8_E4M3;
    if (lo == "q4" || lo == "q4_0" || lo == "int4") return KvCacheDtype::Q4_0;
    return KvCacheDtype::BF16;
}

inline std::uint8_t kv_f32_to_fp8_e4m3(float v) noexcept {
    if (std::isnan(v) || v == 0.0f) return 0u;
    const std::uint8_t sign = (v < 0.0f) ? 0x80u : 0x00u;
    float av = std::abs(v);
    if (av > 448.0f) return sign | 0x7Eu; // max finite E4M3FN = 448.0
    if (av < 0.015625f) { // 2^-6: smallest normal E4M3FN value
        int m = static_cast<int>(std::lround(av * 512.0f));
        if (m <= 0) return sign;
        if (m >= 8) return sign | 0x08u; // promote to smallest normal (exp=1, mant=0)
        return sign | static_cast<std::uint8_t>(m);
    }
    int e = 0;
    float mant = std::frexp(av, &e); // av = mant * 2^e, mant in [0.5, 1)
    int exp_unbiased = e - 1;
    int exp_bits = exp_unbiased + 7;
    if (exp_bits <= 0) return sign;
    int m = static_cast<int>(std::lround((mant * 2.0f - 1.0f) * 8.0f));
    if (m >= 8) { m = 0; ++exp_bits; }
    if (exp_bits >= 15 && m >= 7) { exp_bits = 15; m = 6; } // avoid E4M3FN NaN (0x7F)
    return sign | static_cast<std::uint8_t>((exp_bits << 3) | (m & 7));
}

// ============================================================================
// Contiguous Aligned Batched KV Cache (`batch_size >= 1`)
// Layout: [batch_size, num_layers, num_kv_heads, max_seq_len, head_dim]
// Supports BF16 (2B/elem), INT8 (1B/elem + scale), FP8_E4M3 (1B/elem + scale),
// and Q4_0 (0.5B/elem + scale).
// ============================================================================
class KVCache {
public:
    KVCache() = default;

    KVCache(std::size_t num_layers, std::size_t num_kv_heads,
            std::size_t max_seq_len, std::size_t head_dim,
            std::size_t batch_size = 1,
            bool deferred_numa_commit = false,
            KvCacheDtype dtype = KvCacheDtype::BF16)
        : num_layers_(num_layers),
          num_kv_heads_(num_kv_heads),
          max_seq_len_(max_seq_len),
          head_dim_(head_dim),
          batch_size_(std::max<std::size_t>(1, batch_size)),
          layer_stride_(num_kv_heads * max_seq_len * head_dim),
          batch_stride_(num_layers * layer_stride_),
          scale_layer_stride_(num_kv_heads * max_seq_len),
          scale_batch_stride_(num_layers * scale_layer_stride_),
          q_elem_bytes_per_tok_(dtype == KvCacheDtype::Q4_0 ? ((head_dim + 1) / 2) : head_dim),
          q_layer_stride_(num_kv_heads * max_seq_len * q_elem_bytes_per_tok_),
          q_batch_stride_(num_layers * q_layer_stride_),
          dtype_(dtype),
          deferred_numa_(deferred_numa_commit),
          seq_lens_(batch_size_, 0)
    {
        alloc_storage(deferred_numa_commit);
    }

    void set_dtype(KvCacheDtype dt) {
        if (dt == dtype_) return;
        dtype_ = dt;
        q_elem_bytes_per_tok_ = (dt == KvCacheDtype::Q4_0) ? ((head_dim_ + 1) / 2) : head_dim_;
        q_layer_stride_       = num_kv_heads_ * max_seq_len_ * q_elem_bytes_per_tok_;
        q_batch_stride_       = num_layers_ * q_layer_stride_;
        k_storage_.release();
        v_storage_.release();
        k_q_storage_.clear(); k_q_storage_.shrink_to_fit();
        v_q_storage_.clear(); v_q_storage_.shrink_to_fit();
        k_scales_.clear();    k_scales_.shrink_to_fit();
        v_scales_.clear();    v_scales_.shrink_to_fit();
        std::fill(seq_lens_.begin(), seq_lens_.end(), 0);
        alloc_storage(deferred_numa_);
    }

    void ensure_batch_size(std::size_t batch_size) {
        if (batch_size <= batch_size_ || num_layers_ == 0) return;
        batch_size_ = batch_size;
        seq_lens_.resize(batch_size_, 0);
        if (dtype_ == KvCacheDtype::BF16) {
            k_storage_.resize(batch_size_ * batch_stride_);
            v_storage_.resize(batch_size_ * batch_stride_);
        } else {
            k_q_storage_.resize(batch_size_ * q_batch_stride_, 0);
            v_q_storage_.resize(batch_size_ * q_batch_stride_, 0);
            k_scales_.resize(batch_size_ * scale_batch_stride_, 0.0f);
            v_scales_.resize(batch_size_ * scale_batch_stride_, 0.0f);
        }
    }

    mdspan3d<bf16> k_layer(std::size_t layer, std::size_t batch_idx = 0) noexcept {
        return mdspan3d<bf16>(k_storage_.data() + batch_idx * batch_stride_ + layer * layer_stride_,
                              num_kv_heads_, max_seq_len_, head_dim_);
    }

    mdspan3d<bf16> v_layer(std::size_t layer, std::size_t batch_idx = 0) noexcept {
        return mdspan3d<bf16>(v_storage_.data() + batch_idx * batch_stride_ + layer * layer_stride_,
                              num_kv_heads_, max_seq_len_, head_dim_);
    }

    mdspan3d<const bf16> k_layer_const(std::size_t layer, std::size_t batch_idx = 0) const noexcept {
        return mdspan3d<const bf16>(k_storage_.data() + batch_idx * batch_stride_ + layer * layer_stride_,
                                    num_kv_heads_, max_seq_len_, head_dim_);
    }

    mdspan3d<const bf16> v_layer_const(std::size_t layer, std::size_t batch_idx = 0) const noexcept {
        return mdspan3d<const bf16>(v_storage_.data() + batch_idx * batch_stride_ + layer * layer_stride_,
                                    num_kv_heads_, max_seq_len_, head_dim_);
    }

    const std::uint8_t* k_q_layer(std::size_t layer, std::size_t batch_idx = 0) const noexcept {
        return k_q_storage_.data() + batch_idx * q_batch_stride_ + layer * q_layer_stride_;
    }
    const std::uint8_t* v_q_layer(std::size_t layer, std::size_t batch_idx = 0) const noexcept {
        return v_q_storage_.data() + batch_idx * q_batch_stride_ + layer * q_layer_stride_;
    }
    const float* k_scale_layer(std::size_t layer, std::size_t batch_idx = 0) const noexcept {
        return k_scales_.data() + batch_idx * scale_batch_stride_ + layer * scale_layer_stride_;
    }
    const float* v_scale_layer(std::size_t layer, std::size_t batch_idx = 0) const noexcept {
        return v_scales_.data() + batch_idx * scale_batch_stride_ + layer * scale_layer_stride_;
    }

    void store_kv_token(std::size_t layer, std::size_t batch_idx, std::size_t kv_head, std::size_t pos,
                        const bf16* k_src, const bf16* v_src) noexcept
    {
        if (layer >= num_layers_ || pos >= max_seq_len_ || batch_idx >= batch_size_ || kv_head >= num_kv_heads_) return;
        if (dtype_ == KvCacheDtype::BF16) {
            const std::size_t off = batch_idx * batch_stride_ + layer * layer_stride_ +
                                    (kv_head * max_seq_len_ + pos) * head_dim_;
            std::memcpy(k_storage_.data() + off, k_src, head_dim_ * sizeof(bf16));
            std::memcpy(v_storage_.data() + off, v_src, head_dim_ * sizeof(bf16));
            return;
        }
        const std::size_t s_idx = batch_idx * scale_batch_stride_ + layer * scale_layer_stride_ +
                                  kv_head * max_seq_len_ + pos;
        const std::size_t q_off = batch_idx * q_batch_stride_ + layer * q_layer_stride_ +
                                  (kv_head * max_seq_len_ + pos) * q_elem_bytes_per_tok_;
        quantize_vec(k_src, k_q_storage_.data() + q_off, k_scales_[s_idx]);
        quantize_vec(v_src, v_q_storage_.data() + q_off, v_scales_[s_idx]);
    }

    KvCacheDtype dtype() const noexcept      { return dtype_; }
    std::size_t  q_row_bytes() const noexcept { return q_elem_bytes_per_tok_; }
    std::size_t  num_layers() const noexcept { return num_layers_; }
    std::size_t  num_kv_heads() const noexcept { return num_kv_heads_; }
    std::size_t  head_dim() const noexcept { return head_dim_; }
    std::size_t  batch_size() const noexcept { return batch_size_; }
    std::size_t  seq_len(std::size_t batch_idx = 0) const noexcept {
        return batch_idx < seq_lens_.size() ? seq_lens_[batch_idx] : 0;
    }
    std::size_t max_seq_len() const noexcept { return max_seq_len_; }

    std::size_t memory_bytes() const noexcept {
        if (dtype_ == KvCacheDtype::BF16) {
            return 2ull * batch_size_ * batch_stride_ * sizeof(bf16);
        }
        return 2ull * (k_q_storage_.size() + k_scales_.size() * sizeof(float));
    }

    void advance(std::size_t tokens, std::size_t batch_idx = 0) noexcept {
        if (batch_idx < seq_lens_.size()) seq_lens_[batch_idx] += tokens;
    }
    void rewind(std::size_t new_seq_len, std::size_t batch_idx = 0) noexcept {
        if (batch_idx < seq_lens_.size() && new_seq_len < seq_lens_[batch_idx]) {
            seq_lens_[batch_idx] = new_seq_len;
        }
    }
    void reset() noexcept {
        std::fill(seq_lens_.begin(), seq_lens_.end(), 0);
    }

    template <typename Pool>
    void numa_first_touch(Pool& pool) noexcept {
        if (dtype_ != KvCacheDtype::BF16) return;
        const std::size_t head_bytes = max_seq_len_ * head_dim_ * sizeof(bf16);
        k_storage_.commit_by_kv_head(batch_size_, num_layers_, num_kv_heads_, head_bytes, pool);
        v_storage_.commit_by_kv_head(batch_size_, num_layers_, num_kv_heads_, head_bytes, pool);
    }

private:
    void alloc_storage(bool deferred_numa) {
        if (num_layers_ == 0 || batch_size_ == 0) return;
        if (dtype_ == KvCacheDtype::BF16) {
            k_storage_ = numa::NumaBuffer<bf16>(batch_size_ * batch_stride_, deferred_numa);
            v_storage_ = numa::NumaBuffer<bf16>(batch_size_ * batch_stride_, deferred_numa);
        } else {
            k_q_storage_.assign(batch_size_ * q_batch_stride_, 0);
            v_q_storage_.assign(batch_size_ * q_batch_stride_, 0);
            k_scales_.assign(batch_size_ * scale_batch_stride_, 0.0f);
            v_scales_.assign(batch_size_ * scale_batch_stride_, 0.0f);
        }
    }

    void quantize_vec(const bf16* src, std::uint8_t* dst, float& out_scale) const noexcept {
        float amax = 0.0f;
        for (std::size_t d = 0; d < head_dim_; ++d) {
            float v = std::abs(src[d].to_float());
            if (v > amax) amax = v;
        }
        if (dtype_ == KvCacheDtype::INT8) {
            const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
            out_scale = (amax > 1e-8f) ? (amax / 127.0f) : 0.0f;
            for (std::size_t d = 0; d < head_dim_; ++d) {
                int q = static_cast<int>(std::lround(src[d].to_float() * inv));
                q = std::max(-127, std::min(127, q));
                dst[d] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
            }
        } else if (dtype_ == KvCacheDtype::FP8_E4M3) {
            out_scale = (amax > 1e-8f) ? (amax / 448.0f) : 0.0f;
            const float inv = (out_scale > 0.0f) ? (1.0f / out_scale) : 0.0f;
            for (std::size_t d = 0; d < head_dim_; ++d) {
                dst[d] = kv_f32_to_fp8_e4m3(src[d].to_float() * inv);
            }
        } else { // Q4_0
            out_scale = (amax > 1e-8f) ? (amax / 7.5f) : 0.0f;
            const float inv = (out_scale > 0.0f) ? (1.0f / out_scale) : 0.0f;
            for (std::size_t d = 0; d < head_dim_; d += 2) {
                int q0 = static_cast<int>(std::lround(src[d].to_float() * inv)) + 8;
                q0 = std::max(0, std::min(15, q0));
                int q1 = 8;
                if (d + 1 < head_dim_) {
                    q1 = static_cast<int>(std::lround(src[d + 1].to_float() * inv)) + 8;
                    q1 = std::max(0, std::min(15, q1));
                }
                dst[d / 2] = static_cast<std::uint8_t>(q0 | (q1 << 4));
            }
        }
    }

    std::size_t num_layers_           = 0;
    std::size_t num_kv_heads_         = 0;
    std::size_t max_seq_len_          = 0;
    std::size_t head_dim_             = 0;
    std::size_t batch_size_           = 1;
    std::size_t layer_stride_         = 0;
    std::size_t batch_stride_         = 0;
    std::size_t scale_layer_stride_   = 0;
    std::size_t scale_batch_stride_   = 0;
    std::size_t q_elem_bytes_per_tok_ = 0;
    std::size_t q_layer_stride_       = 0;
    std::size_t q_batch_stride_       = 0;
    KvCacheDtype dtype_               = KvCacheDtype::BF16;
    bool         deferred_numa_       = false;
    std::vector<std::size_t> seq_lens_;

    numa::NumaBuffer<bf16>   k_storage_;
    numa::NumaBuffer<bf16>   v_storage_;
    std::vector<std::uint8_t> k_q_storage_;
    std::vector<std::uint8_t> v_q_storage_;
    std::vector<float>        k_scales_;
    std::vector<float>        v_scales_;
};

} // namespace drex
