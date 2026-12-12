#pragma once

#include "drex/core/types.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <vector>

namespace drex {

// ============================================================================
// Contiguous Aligned Batched KV Cache (`batch_size >= 1`)
// Layout: [batch_size, num_layers, num_kv_heads, max_seq_len, head_dim]
// Enables 100% sequential cache-line streaming during Flash-GQA decode!
// ============================================================================
class KVCache {
public:
    KVCache() = default;

    KVCache(std::size_t num_layers, std::size_t num_kv_heads,
            std::size_t max_seq_len, std::size_t head_dim,
            std::size_t batch_size = 1,
            bool deferred_numa_commit = false)
        : num_layers_(num_layers),
          num_kv_heads_(num_kv_heads),
          max_seq_len_(max_seq_len),
          head_dim_(head_dim),
          batch_size_(std::max<std::size_t>(1, batch_size)),
          layer_stride_(num_kv_heads * max_seq_len * head_dim),
          batch_stride_(num_layers * layer_stride_),
          seq_lens_(batch_size_, 0),
          k_storage_(batch_size_ * batch_stride_, deferred_numa_commit),
          v_storage_(batch_size_ * batch_stride_, deferred_numa_commit) {}

    void ensure_batch_size(std::size_t batch_size) {
        if (batch_size <= batch_size_ || num_layers_ == 0) return;
        batch_size_ = batch_size;
        seq_lens_.resize(batch_size_, 0);
        k_storage_.resize(batch_size_ * batch_stride_);
        v_storage_.resize(batch_size_ * batch_stride_);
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

    std::size_t num_layers() const noexcept  { return num_layers_; }
    std::size_t batch_size() const noexcept  { return batch_size_; }
    std::size_t seq_len(std::size_t batch_idx = 0) const noexcept {
        return batch_idx < seq_lens_.size() ? seq_lens_[batch_idx] : 0;
    }
    std::size_t max_seq_len() const noexcept { return max_seq_len_; }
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
        const std::size_t head_bytes = max_seq_len_ * head_dim_ * sizeof(bf16);
        k_storage_.commit_by_kv_head(batch_size_, num_layers_, num_kv_heads_, head_bytes, pool);
        v_storage_.commit_by_kv_head(batch_size_, num_layers_, num_kv_heads_, head_bytes, pool);
    }

private:
    std::size_t num_layers_   = 0;
    std::size_t num_kv_heads_ = 0;
    std::size_t max_seq_len_  = 0;
    std::size_t head_dim_     = 0;
    std::size_t batch_size_   = 1;
    std::size_t layer_stride_ = 0;
    std::size_t batch_stride_ = 0;
    std::vector<std::size_t> seq_lens_;

    numa::NumaBuffer<bf16> k_storage_;
    numa::NumaBuffer<bf16> v_storage_;
};

} // namespace drex
