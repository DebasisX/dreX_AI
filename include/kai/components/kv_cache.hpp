#pragma once

#include "kai/core/types.hpp"

#include <cstddef>
#include <cstring>

namespace kai {

// ============================================================================
// Contiguous Aligned KV Cache using simple aligned_vector + mdspan3d
// Layout per layer: [num_kv_heads, max_seq_len, head_dim]
// Enables 100% sequential cache-line streaming during Flash-GQA decode!
// ============================================================================
class KVCache {
public:
    KVCache() = default;

    KVCache(std::size_t num_layers, std::size_t num_kv_heads,
            std::size_t max_seq_len, std::size_t head_dim)
        : num_layers_(num_layers),
          num_kv_heads_(num_kv_heads),
          max_seq_len_(max_seq_len),
          head_dim_(head_dim),
          layer_stride_(num_kv_heads * max_seq_len * head_dim),
          k_storage_(num_layers * layer_stride_),
          v_storage_(num_layers * layer_stride_) {}

    mdspan3d<bf16> k_layer(std::size_t layer) noexcept {
        return mdspan3d<bf16>(k_storage_.data() + layer * layer_stride_,
                              num_kv_heads_, max_seq_len_, head_dim_);
    }

    mdspan3d<bf16> v_layer(std::size_t layer) noexcept {
        return mdspan3d<bf16>(v_storage_.data() + layer * layer_stride_,
                              num_kv_heads_, max_seq_len_, head_dim_);
    }

    mdspan3d<const bf16> k_layer_const(std::size_t layer) const noexcept {
        return mdspan3d<const bf16>(k_storage_.data() + layer * layer_stride_,
                                    num_kv_heads_, max_seq_len_, head_dim_);
    }

    mdspan3d<const bf16> v_layer_const(std::size_t layer) const noexcept {
        return mdspan3d<const bf16>(v_storage_.data() + layer * layer_stride_,
                                    num_kv_heads_, max_seq_len_, head_dim_);
    }

    std::size_t num_layers() const noexcept  { return num_layers_; }
    std::size_t seq_len() const noexcept     { return seq_len_; }
    std::size_t max_seq_len() const noexcept { return max_seq_len_; }
    void advance(std::size_t tokens) noexcept { seq_len_ += tokens; }
    void rewind(std::size_t new_seq_len) noexcept {
        if (new_seq_len < seq_len_) seq_len_ = new_seq_len;
    }
    void reset() noexcept { seq_len_ = 0; }

private:
    std::size_t num_layers_   = 0;
    std::size_t num_kv_heads_ = 0;
    std::size_t max_seq_len_  = 0;
    std::size_t head_dim_     = 0;
    std::size_t layer_stride_ = 0;
    std::size_t seq_len_      = 0;

    aligned_vector<bf16> k_storage_;
    aligned_vector<bf16> v_storage_;
};

} // namespace kai
