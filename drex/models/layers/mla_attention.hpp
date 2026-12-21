#pragma once

#include "drex/models/layers/rms_norm.hpp"
#include "drex/models/layers/rope.hpp"
#include "drex/kernels/cpu/gemm.hpp"
#include "drex/kernels/cpu/kernels.hpp"
#include "drex/common/parallel.hpp"
#include "drex/planner/planner.hpp"
#include "drex/kernels/cpu/quant_weights.hpp"
#include "drex/kernels/cpu/simd_ops.hpp"
#include "drex/common/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <span>
#include <vector>

namespace drex {

// ============================================================================
// DeepSeek-V2 / V3 / R1 Multi-Head Latent Attention (MLA) Compressed KV Cache
// Stores only the low-rank latent c_kv[kv_lora_rank] + decoupled k_pe[qk_rope_head_dim]
// per token, cutting KV memory by 10x-20x vs full MHA/GQA!
// ============================================================================
class MlaCache {
public:
    MlaCache() = default;

    MlaCache(std::size_t num_layers, std::size_t max_seq, std::size_t latent_dim,
             std::size_t batch_size = 1)
        : num_layers_(num_layers),
          max_seq_(max_seq),
          latent_dim_(latent_dim),
          batch_size_(std::max<std::size_t>(1, batch_size)),
          storage_(num_layers * std::max<std::size_t>(1, batch_size) * max_seq * latent_dim),
          seq_lens_(std::max<std::size_t>(1, batch_size), 0) {}

    void reset() noexcept {
        std::fill(seq_lens_.begin(), seq_lens_.end(), 0);
    }

    void rewind(std::size_t new_seq_len, std::size_t b = 0) noexcept {
        if (b < seq_lens_.size() && new_seq_len <= seq_lens_[b]) {
            seq_lens_[b] = new_seq_len;
        }
    }

    void advance(std::size_t n_tokens, std::size_t b = 0) noexcept {
        if (b < seq_lens_.size()) seq_lens_[b] += n_tokens;
    }

    void ensure_batch_capacity(std::size_t required_batch) {
        if (required_batch <= batch_size_ || num_layers_ == 0 || max_seq_ == 0 || latent_dim_ == 0) return;
        const std::size_t per_slot_elems = max_seq_ * latent_dim_;
        aligned_vector<bf16> next_stor(num_layers_ * required_batch * per_slot_elems);
        for (std::size_t l = 0; l < num_layers_; ++l) {
            for (std::size_t b = 0; b < batch_size_; ++b) {
                std::memcpy(
                    next_stor.data() + (l * required_batch + b) * per_slot_elems,
                    storage_.data() + (l * batch_size_ + b) * per_slot_elems,
                    per_slot_elems * sizeof(bf16));
            }
        }
        storage_.swap(next_stor);
        seq_lens_.resize(required_batch, 0);
        batch_size_ = required_batch;
    }

    bf16* layer_ptr(std::size_t layer, std::size_t b = 0) noexcept {
        return storage_.data() + (layer * batch_size_ + b) * max_seq_ * latent_dim_;
    }
    const bf16* layer_ptr(std::size_t layer, std::size_t b = 0) const noexcept {
        return storage_.data() + (layer * batch_size_ + b) * max_seq_ * latent_dim_;
    }

    std::size_t seq_len(std::size_t b = 0) const noexcept {
        return b < seq_lens_.size() ? seq_lens_[b] : 0;
    }
    std::size_t max_seq_len() const noexcept { return max_seq_; }
    std::size_t latent_dim() const noexcept { return latent_dim_; }
    std::size_t batch_size() const noexcept { return batch_size_; }

private:
    std::size_t num_layers_ = 0;
    std::size_t max_seq_    = 0;
    std::size_t latent_dim_ = 0;
    std::size_t batch_size_ = 1;
    aligned_vector<bf16> storage_;
    std::vector<std::size_t> seq_lens_;
};

struct MlaWeights {
    QuantLinearWeight q_proj;          // used when q_lora_rank == 0: [H * (d_nope + d_rope), hidden]
    QuantLinearWeight q_a_proj;        // used when q_lora_rank > 0:  [q_lora_rank, hidden]
    RMSNorm           q_a_norm;        // [q_lora_rank]
    QuantLinearWeight q_b_proj;        // [H * (d_nope + d_rope), q_lora_rank]

    QuantLinearWeight kv_a_proj_mqa;   // [kv_lora_rank + d_rope, hidden]
    RMSNorm           kv_a_norm;       // [kv_lora_rank]
    QuantLinearWeight kv_b_proj;       // [H * (d_nope + d_v), kv_lora_rank]
    QuantLinearWeight o_proj;          // [hidden, H * d_v]
};

// ============================================================================
// DeepSeek-V2 / V3 / R1 Multi-Head Latent Attention (MLA)
// Projects Q (direct or via q_a -> RMSNorm -> q_b) and compresses KV into
// latent c_kv + decoupled RoPE key k_pe cached in MlaCache. All projections
// dispatch through ops::linear_quant_bf16_out so GPU/NPU offload works seamlessly.
// ============================================================================
class MlaAttention {
public:
    MlaAttention() = default;
    MlaAttention(std::size_t num_heads, std::size_t q_lora_rank, std::size_t kv_lora_rank,
                 std::size_t nope_dim, std::size_t rope_dim, std::size_t v_dim,
                 MlaWeights w) noexcept
        : num_heads_(num_heads),
          q_lora_rank_(q_lora_rank),
          kv_lora_rank_(kv_lora_rank),
          nope_dim_(nope_dim),
          rope_dim_(rope_dim),
          v_dim_(v_dim),
          w_(w) {}

    void forward(
        mdspan2d<const bf16> x,
        mdspan2d<bf16> out,
        std::size_t mla_layer_idx,
        MlaCache& cache,
        const RotaryEmbedding& rope,
        const RuntimePlanner& planner,
        ThreadPool& pool) const
    {
        std::size_t seq = x.extent(0);
        forward_batch(x, out, mla_layer_idx, cache, rope, planner, pool,
                      std::span<const std::size_t>(&seq, 1));
    }

    void forward_batch(
        mdspan2d<const bf16> x,
        mdspan2d<bf16> out,
        std::size_t mla_layer_idx,
        MlaCache& cache,
        const RotaryEmbedding& rope,
        const RuntimePlanner& planner,
        ThreadPool& pool,
        std::span<const std::size_t> seq_lens) const
    {
        const std::size_t B = seq_lens.size();
        const std::size_t total_tok = x.extent(0);
        if (B == 0 || total_tok == 0) return;

        const std::size_t q_head_dim = nope_dim_ + rope_dim_;
        const std::size_t kv_b_head  = nope_dim_ + v_dim_;
        const std::size_t lat_dim    = kv_lora_rank_ + rope_dim_;

        static thread_local aligned_vector<bf16> q_buf, qa_buf, kv_lat_buf, k_expand, attn_out;
        if (q_buf.size()      < total_tok * num_heads_ * q_head_dim) q_buf.resize(total_tok * num_heads_ * q_head_dim);
        if (kv_lat_buf.size() < total_tok * lat_dim)                 kv_lat_buf.resize(total_tok * lat_dim);
        if (attn_out.size()   < total_tok * num_heads_ * v_dim_)     attn_out.resize(total_tok * num_heads_ * v_dim_);

        // 1. Project Q
        if (q_lora_rank_ > 0 && w_.q_a_proj.valid()) {
            if (qa_buf.size() < total_tok * q_lora_rank_) qa_buf.resize(total_tok * q_lora_rank_);
            mdspan2d<bf16> qa_2d(qa_buf.data(), total_tok, q_lora_rank_);
            ops::linear_quant_bf16_out(qa_2d, x, w_.q_a_proj, nullptr, planner, pool);
            if (w_.q_a_norm.valid()) w_.q_a_norm.forward(qa_2d, qa_2d, planner, pool);
            ops::linear_quant_bf16_out(
                mdspan2d<bf16>(q_buf.data(), total_tok, num_heads_ * q_head_dim),
                mdspan2d<const bf16>(qa_buf.data(), total_tok, q_lora_rank_),
                w_.q_b_proj, nullptr, planner, pool);
        } else {
            ops::linear_quant_bf16_out(
                mdspan2d<bf16>(q_buf.data(), total_tok, num_heads_ * q_head_dim),
                x, w_.q_proj, nullptr, planner, pool);
        }

        // 2. Project compressed KV latent + decoupled k_pe
        ops::linear_quant_bf16_out(
            mdspan2d<bf16>(kv_lat_buf.data(), total_tok, lat_dim),
            x, w_.kv_a_proj_mqa, nullptr, planner, pool);

        // HF DeepSeek: softmax_scale = qk_head_dim^-0.5 * mscale(factor, mscale_all_dim)^2 under YaRN
        const float scale = softmax_mscale_ / std::sqrt(static_cast<float>(q_head_dim));
        std::size_t offset = 0;

        for (std::size_t b = 0; b < B; ++b) {
            const std::size_t seq_b = seq_lens[b];
            const std::size_t past  = cache.seq_len(b);
            bf16* c_layer = cache.layer_ptr(mla_layer_idx, b);

            const std::size_t max_seq_cap = cache.max_seq_len();
            const std::size_t seq_fit = (past < max_seq_cap) ? std::min(seq_b, max_seq_cap - past) : 0;

            // Apply kv_a_norm to c_kv slice, RoPE to q_rope & k_pe, and write compressed slot to MlaCache
            for (std::size_t t = 0; t < seq_fit; ++t) {
                const std::size_t gt  = offset + t;
                const std::size_t pos = past + t;
                bf16* src_lat = kv_lat_buf.data() + gt * lat_dim;
                bf16* dst_lat = c_layer + pos * lat_dim;
                std::memcpy(dst_lat, src_lat, lat_dim * sizeof(bf16));
                if (w_.kv_a_norm.valid()) {
                    w_.kv_a_norm.apply_in_place(std::span<bf16>(dst_lat, kv_lora_rank_));
                }
                if (rope_dim_ > 0) {
                    rope.apply_head(std::span<bf16>(dst_lat + kv_lora_rank_, rope_dim_), pos);
                    for (std::size_t h = 0; h < num_heads_; ++h) {
                        bf16* qr = q_buf.data() + gt * (num_heads_ * q_head_dim) + h * q_head_dim + nope_dim_;
                        rope.apply_head(std::span<bf16>(qr, rope_dim_), pos);
                    }
                }
            }

            // Expand cached c_kv[0..kv_total) -> [kv_total, H * (nope_dim + v_dim)] via kv_b_proj
            const std::size_t kv_total = past + seq_fit;
            if (k_expand.size() < kv_total * num_heads_ * kv_b_head) {
                k_expand.resize(kv_total * num_heads_ * kv_b_head);
            }
            if (kv_total > 0) {
                static thread_local aligned_vector<bf16> c_kv_only;
                if (c_kv_only.size() < kv_total * kv_lora_rank_) c_kv_only.resize(kv_total * kv_lora_rank_);
                for (std::size_t t = 0; t < kv_total; ++t) {
                    std::memcpy(c_kv_only.data() + t * kv_lora_rank_,
                                c_layer + t * lat_dim, kv_lora_rank_ * sizeof(bf16));
                }
                ops::linear_quant_bf16_out(
                    mdspan2d<bf16>(k_expand.data(), kv_total, num_heads_ * kv_b_head),
                    mdspan2d<const bf16>(c_kv_only.data(), kv_total, kv_lora_rank_),
                    w_.kv_b_proj, nullptr, planner, pool);
            }

            // Causal online-softmax attention per (head, query token)
            const std::size_t total_work = num_heads_ * seq_b;
            const bf16* q_b_ptr  = q_buf.data() + offset * (num_heads_ * q_head_dim);
            const bf16* exp_ptr  = k_expand.data();
            bf16*       out_b    = attn_out.data() + offset * (num_heads_ * v_dim_);

            pool.parallel_for(total_work, 1, planner.plan_attention(total_work, kv_total).num_threads,
                [&](std::size_t w0, std::size_t w1, std::size_t) {
                    aligned_vector<float> qn_f32(nope_dim_), qr_f32(rope_dim_), acc(v_dim_);
                    for (std::size_t wi = w0; wi < w1; ++wi) {
                        const std::size_t h  = wi / seq_b;
                        const std::size_t qi = wi % seq_b;
                        const std::size_t kv_end = past + qi + 1;
                        const bf16* q_head = q_b_ptr + qi * (num_heads_ * q_head_dim) + h * q_head_dim;
                        simd::bf16_to_f32_row(q_head, qn_f32.data(), nope_dim_);
                        if (rope_dim_ > 0) simd::bf16_to_f32_row(q_head + nope_dim_, qr_f32.data(), rope_dim_);

                        std::fill(acc.begin(), acc.end(), 0.0f);
                        float m_max = -std::numeric_limits<float>::max();
                        float l_sum = 0.0f;
                        for (std::size_t t = 0; t < kv_end; ++t) {
                            const bf16* kv_h = exp_ptr + t * (num_heads_ * kv_b_head) + h * kv_b_head;
                            const bf16* k_pe = c_layer + t * lat_dim + kv_lora_rank_;
                            float s = ops::dot_f32_bf16(qn_f32.data(), kv_h, nope_dim_);
                            if (rope_dim_ > 0) s += ops::dot_f32_bf16(qr_f32.data(), k_pe, rope_dim_);
                            s *= scale;

                            const float m_new = std::max(m_max, s);
                            const float resc  = (l_sum > 0.0f) ? simd::fast_exp_scalar(m_max - m_new) : 0.0f;
                            const float p     = simd::fast_exp_scalar(s - m_new);
                            l_sum = l_sum * resc + p;
                            ops::axpy_rescale_f32_bf16(acc.data(), resc, p, kv_h + nope_dim_, v_dim_);
                            m_max = m_new;
                        }
                        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
                        ops::scale_f32(acc.data(), inv_l, v_dim_);
                        simd::f32_to_bf16_row(acc.data(), out_b + qi * (num_heads_ * v_dim_) + h * v_dim_, v_dim_);
                    }
                });

            offset += seq_b;
        }

        // 3. Output projection
        ops::linear_quant_bf16_out(
            out,
            mdspan2d<const bf16>(attn_out.data(), total_tok, num_heads_ * v_dim_),
            w_.o_proj, nullptr, planner, pool);
    }

    const MlaWeights& weights() const noexcept { return w_; }
    void set_softmax_mscale(float m) noexcept { softmax_mscale_ = (m > 0.0f) ? m : 1.0f; }

private:
    std::size_t num_heads_    = 0;
    std::size_t q_lora_rank_  = 0;
    std::size_t kv_lora_rank_ = 0;
    std::size_t nope_dim_     = 0;
    std::size_t rope_dim_     = 0;
    std::size_t v_dim_        = 0;
    float       softmax_mscale_ = 1.0f;
    MlaWeights  w_;
};

} // namespace drex
