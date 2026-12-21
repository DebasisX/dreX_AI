#pragma once

#include "drex/common/types.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <span>
#include <unordered_map>
#include <vector>

namespace drex {

// ============================================================================
// PagedKVCache — Dynamic Block-Allocated KV Cache with Copy-on-Write Prefix Sharing
//
// Replaces static [max_batch * max_seq_len] over-allocation with fixed-size
// physical KV blocks (`block_size` tokens per block, default 16).
// - Sequences allocate blocks lazily as tokens arrive.
// - `fork_sequence(src, dst)` shares prefix blocks zero-copy via refcounting,
//   performing Copy-on-Write only if a tail block is later mutated.
// - `free_sequence(seq_id)` immediately returns zero-ref blocks to the pool.
// ============================================================================
class PagedKVCache {
public:
    using CowCopyCallback = std::function<void(std::uint32_t src_block, std::uint32_t dst_block)>;

    struct SeqState {
        std::vector<std::uint32_t> block_table;
        std::size_t                seq_len = 0;
    };

    PagedKVCache() = default;

    PagedKVCache(std::size_t num_layers,
                 std::size_t num_kv_heads,
                 std::size_t head_dim,
                 std::size_t num_physical_blocks,
                 std::size_t block_size = 16)
        : num_layers_(num_layers),
          num_kv_heads_(num_kv_heads),
          head_dim_(head_dim),
          block_size_(std::max<std::size_t>(1, block_size)),
          num_blocks_(num_physical_blocks),
          block_elems_(num_layers * num_kv_heads * std::max<std::size_t>(1, block_size) * head_dim)
    {
        if (num_blocks_ > 0 && block_elems_ > 0) {
            k_pool_.resize(num_blocks_ * block_elems_);
            v_pool_.resize(num_blocks_ * block_elems_);
        }
        block_refcounts_.assign(num_blocks_, 0);
        free_blocks_.reserve(num_blocks_);
        for (std::size_t i = num_blocks_; i > 0; --i) {
            free_blocks_.push_back(static_cast<std::uint32_t>(i - 1));
        }
    }

    bool allocate_sequence(std::uint64_t seq_id) {
        if (seqs_.find(seq_id) != seqs_.end()) return false;
        seqs_.emplace(seq_id, SeqState{});
        return true;
    }

    bool fork_sequence(std::uint64_t src_id, std::uint64_t dst_id) {
        auto it = seqs_.find(src_id);
        if (it == seqs_.end() || seqs_.find(dst_id) != seqs_.end()) return false;
        SeqState copy = it->second;
        for (std::uint32_t blk : copy.block_table) {
            if (blk < block_refcounts_.size()) ++block_refcounts_[blk];
        }
        seqs_.emplace(dst_id, std::move(copy));
        return true;
    }

    // Reserve a writable physical slot for the next token of `seq_id`.
    // Returns false if out of physical KV blocks.
    bool append_token_slot(std::uint64_t seq_id,
                           std::uint32_t* out_block_id = nullptr,
                           std::size_t* out_offset = nullptr)
    {
        auto it = seqs_.find(seq_id);
        if (it == seqs_.end()) return false;
        SeqState& st = it->second;
        const std::size_t pos    = st.seq_len;
        const std::size_t blk_i  = pos / block_size_;
        const std::size_t offset = pos % block_size_;

        if (blk_i >= st.block_table.size()) {
            if (free_blocks_.empty()) return false;
            std::uint32_t new_blk = free_blocks_.back();
            free_blocks_.pop_back();
            block_refcounts_[new_blk] = 1;
            st.block_table.push_back(new_blk);
        } else {
            // Copy-on-Write if this tail block is shared across forked sequences
            std::uint32_t cur_blk = st.block_table[blk_i];
            if (cur_blk < block_refcounts_.size() && block_refcounts_[cur_blk] > 1) {
                if (free_blocks_.empty()) return false;
                std::uint32_t cow_blk = free_blocks_.back();
                free_blocks_.pop_back();
                if (block_elems_ > 0) {
                    const std::size_t src_off = static_cast<std::size_t>(cur_blk) * block_elems_;
                    const std::size_t dst_off = static_cast<std::size_t>(cow_blk) * block_elems_;
                    std::memcpy(k_pool_.data() + dst_off, k_pool_.data() + src_off, block_elems_ * sizeof(bf16));
                    std::memcpy(v_pool_.data() + dst_off, v_pool_.data() + src_off, block_elems_ * sizeof(bf16));
                }
                --block_refcounts_[cur_blk];
                block_refcounts_[cow_blk] = 1;
                st.block_table[blk_i]     = cow_blk;
                if (on_cow_copy_) on_cow_copy_(cur_blk, cow_blk);
            }
        }

        if (out_block_id) *out_block_id = st.block_table[blk_i];
        if (out_offset) *out_offset = offset;
        ++st.seq_len;
        return true;
    }

    bool reserve_tokens(std::uint64_t seq_id, std::size_t count) {
        auto it = seqs_.find(seq_id);
        if (it == seqs_.end()) return false;
        if (count == 0) return true;
        const SeqState& st = it->second;
        const std::size_t total_blocks_needed = (st.seq_len + count + block_size_ - 1) / block_size_;
        const std::size_t new_blocks = (total_blocks_needed > st.block_table.size())
                                           ? (total_blocks_needed - st.block_table.size())
                                           : 0;
        std::size_t cow_blocks = 0;
        if ((st.seq_len % block_size_) != 0 && !st.block_table.empty()) {
            const std::uint32_t tail_blk = st.block_table.back();
            if (tail_blk < block_refcounts_.size() && block_refcounts_[tail_blk] > 1) cow_blocks = 1;
        }
        if (free_blocks_.size() < new_blocks + cow_blocks) return false;
        for (std::size_t i = 0; i < count; ++i) {
            if (!append_token_slot(seq_id)) return false;
        }
        return true;
    }

    void free_sequence(std::uint64_t seq_id) {
        auto it = seqs_.find(seq_id);
        if (it == seqs_.end()) return;
        for (std::uint32_t blk : it->second.block_table) {
            if (blk < block_refcounts_.size() && block_refcounts_[blk] > 0) {
                --block_refcounts_[blk];
                if (block_refcounts_[blk] == 0) {
                    free_blocks_.push_back(blk);
                }
            }
        }
        seqs_.erase(it);
    }

    bf16* k_slot(std::uint32_t block_id, std::size_t layer, std::size_t kv_head, std::size_t offset) noexcept {
        const std::size_t idx = ((static_cast<std::size_t>(block_id) * num_layers_ + layer) * num_kv_heads_ + kv_head)
                                * block_size_ * head_dim_ + offset * head_dim_;
        return k_pool_.data() + idx;
    }

    bf16* v_slot(std::uint32_t block_id, std::size_t layer, std::size_t kv_head, std::size_t offset) noexcept {
        const std::size_t idx = ((static_cast<std::size_t>(block_id) * num_layers_ + layer) * num_kv_heads_ + kv_head)
                                * block_size_ * head_dim_ + offset * head_dim_;
        return v_pool_.data() + idx;
    }

    const bf16* k_slot_const(std::uint32_t block_id, std::size_t layer, std::size_t kv_head, std::size_t offset) const noexcept {
        const std::size_t idx = ((static_cast<std::size_t>(block_id) * num_layers_ + layer) * num_kv_heads_ + kv_head)
                                * block_size_ * head_dim_ + offset * head_dim_;
        return k_pool_.data() + idx;
    }

    const bf16* v_slot_const(std::uint32_t block_id, std::size_t layer, std::size_t kv_head, std::size_t offset) const noexcept {
        const std::size_t idx = ((static_cast<std::size_t>(block_id) * num_layers_ + layer) * num_kv_heads_ + kv_head)
                                * block_size_ * head_dim_ + offset * head_dim_;
        return v_pool_.data() + idx;
    }

    struct PagedBatchView {
        std::vector<std::size_t>   seq_lens;
        std::vector<std::size_t>   past_lens;
        std::vector<std::uint32_t> block_tables;
        std::size_t                max_blocks_per_seq = 0;
        std::size_t                block_size         = 16;
    };

    bool build_batch_view(std::span<const std::uint64_t> seq_ids,
                          std::span<const std::size_t> batch_seq_lens,
                          std::span<const std::size_t> past_lens,
                          PagedBatchView& out) const
    {
        if (seq_ids.size() != batch_seq_lens.size() || seq_ids.size() != past_lens.size()) return false;
        const std::size_t B = seq_ids.size();
        out.seq_lens.assign(batch_seq_lens.begin(), batch_seq_lens.end());
        out.past_lens.assign(past_lens.begin(), past_lens.end());
        out.block_size = block_size_;
        out.max_blocks_per_seq = 0;
        for (std::uint64_t id : seq_ids) {
            const SeqState* st = sequence(id);
            if (!st) return false;
            out.max_blocks_per_seq = std::max(out.max_blocks_per_seq, st->block_table.size());
        }
        out.block_tables.assign(B * out.max_blocks_per_seq, 0u);
        for (std::size_t b = 0; b < B; ++b) {
            const SeqState* st = sequence(seq_ids[b]);
            if (!st) return false;
            for (std::size_t bi = 0; bi < st->block_table.size(); ++bi) {
                out.block_tables[b * out.max_blocks_per_seq + bi] = st->block_table[bi];
            }
        }
        return true;
    }

    const SeqState* sequence(std::uint64_t seq_id) const noexcept {
        auto it = seqs_.find(seq_id);
        return it == seqs_.end() ? nullptr : &it->second;
    }

    const bf16* k_pool_data() const noexcept  { return k_pool_.data(); }
    const bf16* v_pool_data() const noexcept  { return v_pool_.data(); }
    std::size_t num_layers() const noexcept   { return num_layers_; }
    std::size_t num_kv_heads() const noexcept { return num_kv_heads_; }
    std::size_t head_dim() const noexcept     { return head_dim_; }
    std::size_t total_blocks() const noexcept { return num_blocks_; }
    std::size_t free_blocks() const noexcept  { return free_blocks_.size(); }
    std::size_t used_blocks() const noexcept  { return num_blocks_ - free_blocks_.size(); }
    std::size_t block_size() const noexcept   { return block_size_; }
    std::size_t active_sequences() const noexcept { return seqs_.size(); }
    double      memory_utilization() const noexcept {
        return num_blocks_ > 0 ? static_cast<double>(used_blocks()) / static_cast<double>(num_blocks_) : 0.0;
    }
    void set_on_cow_copy(CowCopyCallback cb) { on_cow_copy_ = std::move(cb); }

    std::size_t refcount(std::uint32_t block_id) const noexcept {
        return block_id < block_refcounts_.size() ? block_refcounts_[block_id] : 0;
    }

private:
    std::size_t num_layers_   = 0;
    std::size_t num_kv_heads_ = 0;
    std::size_t head_dim_     = 0;
    std::size_t block_size_   = 16;
    std::size_t num_blocks_   = 0;
    std::size_t block_elems_  = 0;

    std::vector<bf16>          k_pool_;
    std::vector<bf16>          v_pool_;
    std::vector<std::uint32_t> block_refcounts_;
    std::vector<std::uint32_t> free_blocks_;
    std::unordered_map<std::uint64_t, SeqState> seqs_;
    CowCopyCallback on_cow_copy_;
};

} // namespace drex
