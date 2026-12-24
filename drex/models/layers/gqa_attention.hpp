#pragma once

#include "drex/models/layers/kv_cache.hpp"
#include "drex/models/layers/rms_norm.hpp"
#include "drex/models/layers/rope.hpp"
#include "drex/kernels/cpu/kernels.hpp"
#include "drex/common/parallel.hpp"
#include "drex/planner/planner.hpp"
#include "drex/kernels/cpu/quant_weights.hpp"
#include "drex/kernels/cpu/simd_ops.hpp"
#include "drex/common/types.hpp"
#include "drex/execution/paged_kv_cache.hpp"

#include <array>
#include <cstddef>
#include <cstring>
#include <span>
#include <vector>
#include <utility>

namespace drex {

// Shared scratch buffers for GQA (allocated once per model, reused across all layers)
struct GqaScratch {
    aligned_vector<bf16> q_buf;    // [seq, (attn_output_gate ? 2 : 1) * num_heads * head_dim]
    aligned_vector<bf16> k_buf;    // [seq, num_kv_heads * head_dim]
    aligned_vector<bf16> v_buf;    // [seq, num_kv_heads * head_dim]
    aligned_vector<bf16> attn_out; // [seq, num_heads * head_dim]

    void ensure(std::size_t seq_len, std::size_t q_proj_dim, std::size_t q_dim, std::size_t kv_dim) {
        if (q_buf.size()    < seq_len * q_proj_dim) q_buf.resize(seq_len * q_proj_dim);
        if (k_buf.size()    < seq_len * kv_dim)     k_buf.resize(seq_len * kv_dim);
        if (v_buf.size()    < seq_len * kv_dim)     v_buf.resize(seq_len * kv_dim);
        if (attn_out.size() < seq_len * q_dim)      attn_out.resize(seq_len * q_dim);
    }
};

struct GqaWeights {
    QuantLinearWeight wq; // [num_heads * head_dim (*2 if gated), hidden] (mmap zero-copy!)
    QuantLinearWeight wk; // [num_kv_heads * head_dim, hidden]
    QuantLinearWeight wv; // [num_kv_heads * head_dim, hidden]
    QuantLinearWeight wo; // [hidden, num_heads * head_dim]

    const float* bq = nullptr; // optional QKV biases (Qwen2 / Qwen2-VL)
    const float* bk = nullptr;
    const float* bv = nullptr;

    RMSNorm q_norm; // optional per-head QK-Norm (Qwen3 / Qwen3.5 / Qwen3.6 / Qwen3.8)
    RMSNorm k_norm;
    bool    has_output_gate = false; // Qwen3.5 / 3.6 Gated Attention
    std::size_t sliding_window = 0;  // Gemma 2/3 & Mistral sliding window (0 = full causal)
    float   logit_softcap  = 0.0f;   // Gemma 2/3 attention logit softcapping (0 = disabled)
    float   scale_override = 0.0f;   // Gemma 2 query_pre_attn_scalar^(-0.5) (0 = 1/sqrt(head_dim))
};

class GqaAttention {
public:
    GqaAttention() = default;
    GqaAttention(std::size_t num_heads, std::size_t num_kv_heads, std::size_t head_dim,
                 GqaWeights w) noexcept
        : num_heads_(num_heads), num_kv_heads_(num_kv_heads), head_dim_(head_dim), w_(w) {}

    void forward(
        mdspan2d<const bf16> x,
        mdspan2d<bf16> out,
        std::size_t kv_layer_idx,
        KVCache& kv_cache,
        const RotaryEmbedding& rope,
        GqaScratch& scratch,
        const RuntimePlanner& planner,
        ThreadPool& pool,
        std::span<const std::array<std::size_t, 3>> pos3d = {}) const
    {
        const std::size_t seq_q      = x.extent(0);
        const std::size_t q_dim      = num_heads_ * head_dim_;
        const std::size_t q_proj_dim = w_.wq.rows; // q_dim or 2 * q_dim (when gated!)
        const std::size_t kv_dim     = num_kv_heads_ * head_dim_;
        const std::size_t past       = kv_cache.seq_len();
        const bool gated             = w_.has_output_gate && (q_proj_dim == 2 * q_dim);

        scratch.ensure(seq_q, q_proj_dim, q_dim, kv_dim);

        mdspan2d<bf16> Q_raw(scratch.q_buf.data(), seq_q, q_proj_dim);
        mdspan2d<bf16> K(scratch.k_buf.data(), seq_q, kv_dim);
        mdspan2d<bf16> V(scratch.v_buf.data(), seq_q, kv_dim);
        mdspan2d<bf16> A(scratch.attn_out.data(), seq_q, q_dim);

        // 1. Q + K + V projection (routed via MultiDeviceDispatcher only when GPU/NPU actually participates)
        const bool use_fused_cpu = planner.prefers_fused_cpu(
            seq_q, q_proj_dim + 2 * kv_dim, x.extent(1), static_cast<std::uint8_t>(w_.wq.format));
        if (!use_fused_cpu) {
            ops::linear_quant_bf16_out(Q_raw, x, w_.wq, w_.bq, planner, pool);
            ops::linear_quant_bf16_out(K,     x, w_.wk, w_.bk, planner, pool);
            ops::linear_quant_bf16_out(V,     x, w_.wv, w_.bv, planner, pool);
        } else {
            ops::fused_qkv_quant_bf16_out(Q_raw, K, V, x,
                                          w_.wq, w_.bq, w_.wk, w_.bk, w_.wv, w_.bv,
                                          planner, pool);
        }

        static thread_local aligned_vector<bf16> gate_buf;
        if (gated) {
            if (gate_buf.size() < seq_q * q_dim) gate_buf.resize(seq_q * q_dim);
            for (std::size_t t = 0; t < seq_q; ++t) {
                const bf16* src = Q_raw.data_handle() + t * q_proj_dim;
                bf16* q_dst = scratch.q_buf.data() + t * q_dim;
                bf16* g_dst = gate_buf.data() + t * q_dim;
                for (std::size_t h = 0; h < num_heads_; ++h) {
                    std::memcpy(g_dst + h * head_dim_, src + (2 * h + 1) * head_dim_, head_dim_ * sizeof(bf16));
                    std::memmove(q_dst + h * head_dim_, src + (2 * h) * head_dim_, head_dim_ * sizeof(bf16));
                }
            }
        }
        mdspan2d<bf16> Q(scratch.q_buf.data(), seq_q, q_dim);

        // 2. Optional QK-Norm + RoPE / 3D M-RoPE + KV Cache scatter
        const std::size_t max_seq = kv_cache.max_seq_len();
        const bool is_bf16_kv = (kv_cache.dtype() == KvCacheDtype::BF16);

        auto prep_tokens = [&](std::size_t t0, std::size_t t1) {
            for (std::size_t t = t0; t < t1; ++t) {
                const std::size_t pos = past + t;
                const bool use_3d = (t < pos3d.size());

                for (std::size_t h = 0; h < num_heads_; ++h) {
                    std::span<bf16> qh(Q.data_handle() + t * q_dim + h * head_dim_, head_dim_);
                    if (w_.q_norm.valid()) w_.q_norm.apply_in_place(qh);
                    if (use_3d) rope.apply_head_3d(qh, pos3d[t]);
                    else        rope.apply_head(qh, pos);
                }
                for (std::size_t kvh = 0; kvh < num_kv_heads_; ++kvh) {
                    std::span<bf16> kh(K.data_handle() + t * kv_dim + kvh * head_dim_, head_dim_);
                    if (w_.k_norm.valid()) w_.k_norm.apply_in_place(kh);
                    if (use_3d) rope.apply_head_3d(kh, pos3d[t]);
                    else        rope.apply_head(kh, pos);

                    kv_cache.store_kv_token(
                        kv_layer_idx, 0, kvh, pos,
                        kh.data(), V.data_handle() + t * kv_dim + kvh * head_dim_);
                }
            }
        };

        if (seq_q <= 4) {
            prep_tokens(0, seq_q);
        } else {
            pool.parallel_for(seq_q, 1, planner.plan_elementwise(seq_q, q_dim).num_threads,
                [&](std::size_t t0, std::size_t t1, std::size_t) { prep_tokens(t0, t1); });
        }

        // 3. Online-Softmax Flash-GQA (BF16 or Quantized INT8 / FP8_E4M3 / Q4_0)
        if (is_bf16_kv) {
            ops::flash_gqa_bf16(
                A,
                mdspan2d<const bf16>(Q.data_handle(), seq_q, q_dim),
                kv_cache.k_layer_const(kv_layer_idx),
                kv_cache.v_layer_const(kv_layer_idx),
                past, num_heads_, num_kv_heads_, head_dim_,
                planner, pool, w_.sliding_window, w_.logit_softcap, w_.scale_override);
        } else {
            ops::flash_gqa_quant_kv(
                A,
                mdspan2d<const bf16>(Q.data_handle(), seq_q, q_dim),
                kv_cache.k_q_layer(kv_layer_idx),
                kv_cache.v_q_layer(kv_layer_idx),
                kv_cache.k_scale_layer(kv_layer_idx),
                kv_cache.v_scale_layer(kv_layer_idx),
                kv_cache.q_row_bytes(),
                static_cast<int>(kv_cache.dtype()),
                max_seq, past, num_heads_, num_kv_heads_, head_dim_,
                planner, pool, w_.sliding_window, w_.logit_softcap, w_.scale_override);
        }

        // 4. Optional Qwen3.5/3.6 Gated Attention output gate: A *= sigmoid(gate)
        if (gated) {
            bf16* ap = A.data_handle();
            const bf16* gp = gate_buf.data();
            const std::size_t total = seq_q * q_dim;
            for (std::size_t i = 0; i < total; ++i) {
                float g = gp[i].to_float();
                float sig = 1.0f / (1.0f + simd::fast_exp_scalar(-g));
                ap[i] = bf16::from_float(ap[i].to_float() * sig);
            }
        }

        // 5. Output projection: out = A * Wo^T
        ops::linear_quant_bf16_out(
            out,
            mdspan2d<const bf16>(A.data_handle(), seq_q, q_dim),
            w_.wo, nullptr, planner, pool);
    }

    // Batched GQA across B independent sequences packed into x[sum(seq_lens), hidden]
    // Executes ONE batched QKV projection + ONE batched O projection across all B sequences!
    void forward_batch(
        mdspan2d<const bf16> x,
        mdspan2d<bf16> out,
        std::size_t kv_layer_idx,
        KVCache& kv_cache,
        const RotaryEmbedding& rope,
        GqaScratch& scratch,
        const RuntimePlanner& planner,
        ThreadPool& pool,
        std::span<const std::size_t> seq_lens,
        std::span<const std::array<std::size_t, 3>> pos3d = {}) const
    {
        if (seq_lens.size() <= 1) {
            forward(x, out, kv_layer_idx, kv_cache, rope, scratch, planner, pool, pos3d);
            return;
        }
        const std::size_t B          = seq_lens.size();
        const std::size_t total_tok  = x.extent(0);
        const std::size_t q_dim      = num_heads_ * head_dim_;
        const std::size_t q_proj_dim = w_.wq.rows;
        const std::size_t kv_dim     = num_kv_heads_ * head_dim_;
        const bool gated             = w_.has_output_gate && (q_proj_dim == 2 * q_dim);

        scratch.ensure(total_tok, q_proj_dim, q_dim, kv_dim);

        mdspan2d<bf16> Q_raw(scratch.q_buf.data(), total_tok, q_proj_dim);
        mdspan2d<bf16> K(scratch.k_buf.data(), total_tok, kv_dim);
        mdspan2d<bf16> V(scratch.v_buf.data(), total_tok, kv_dim);
        mdspan2d<bf16> A(scratch.attn_out.data(), total_tok, q_dim);

        // 1. Batched QKV projection (routed via MultiDeviceDispatcher when GPU/NPU is active)
        if (planner.hetero_fn() != nullptr) {
            ops::linear_quant_bf16_out(Q_raw, x, w_.wq, w_.bq, planner, pool);
            ops::linear_quant_bf16_out(K,     x, w_.wk, w_.bk, planner, pool);
            ops::linear_quant_bf16_out(V,     x, w_.wv, w_.bv, planner, pool);
        } else {
            ops::fused_qkv_quant_bf16_out(Q_raw, K, V, x,
                                          w_.wq, w_.bq, w_.wk, w_.bk, w_.wv, w_.bv,
                                          planner, pool);
        }

        static thread_local aligned_vector<bf16> gate_buf;
        if (gated) {
            if (gate_buf.size() < total_tok * q_dim) gate_buf.resize(total_tok * q_dim);
            for (std::size_t t = 0; t < total_tok; ++t) {
                const bf16* src = Q_raw.data_handle() + t * q_proj_dim;
                bf16* q_dst = scratch.q_buf.data() + t * q_dim;
                bf16* g_dst = gate_buf.data() + t * q_dim;
                for (std::size_t h = 0; h < num_heads_; ++h) {
                    std::memcpy(g_dst + h * head_dim_, src + (2 * h + 1) * head_dim_, head_dim_ * sizeof(bf16));
                    std::memmove(q_dst + h * head_dim_, src + (2 * h) * head_dim_, head_dim_ * sizeof(bf16));
                }
            }
        }
        mdspan2d<bf16> Q(scratch.q_buf.data(), total_tok, q_dim);

        // 2. Per-batch QK-Norm, RoPE, KV scatter, and Flash-GQA
        std::size_t offset = 0;
        const std::size_t max_seq = kv_cache.max_seq_len();
        const bool is_bf16_kv = (kv_cache.dtype() == KvCacheDtype::BF16);
        for (std::size_t b = 0; b < B; ++b) {
            const std::size_t seq_b = seq_lens[b];
            const std::size_t past  = kv_cache.seq_len(b);

            for (std::size_t t = 0; t < seq_b; ++t) {
                const std::size_t gt  = offset + t;
                const std::size_t pos = past + t;
                const bool use_3d     = (gt < pos3d.size());

                for (std::size_t h = 0; h < num_heads_; ++h) {
                    std::span<bf16> qh(Q.data_handle() + gt * q_dim + h * head_dim_, head_dim_);
                    if (w_.q_norm.valid()) w_.q_norm.apply_in_place(qh);
                    if (use_3d) rope.apply_head_3d(qh, pos3d[gt]);
                    else        rope.apply_head(qh, pos);
                }
                for (std::size_t kvh = 0; kvh < num_kv_heads_; ++kvh) {
                    std::span<bf16> kh(K.data_handle() + gt * kv_dim + kvh * head_dim_, head_dim_);
                    if (w_.k_norm.valid()) w_.k_norm.apply_in_place(kh);
                    if (use_3d) rope.apply_head_3d(kh, pos3d[gt]);
                    else        rope.apply_head(kh, pos);

                    kv_cache.store_kv_token(
                        kv_layer_idx, b, kvh, pos,
                        kh.data(), V.data_handle() + gt * kv_dim + kvh * head_dim_);
                }
            }

            if (is_bf16_kv) {
                ops::flash_gqa_bf16(
                    mdspan2d<bf16>(A.data_handle() + offset * q_dim, seq_b, q_dim),
                    mdspan2d<const bf16>(Q.data_handle() + offset * q_dim, seq_b, q_dim),
                    kv_cache.k_layer_const(kv_layer_idx, b),
                    kv_cache.v_layer_const(kv_layer_idx, b),
                    past, num_heads_, num_kv_heads_, head_dim_,
                    planner, pool, w_.sliding_window, w_.logit_softcap, w_.scale_override);
            } else {
                ops::flash_gqa_quant_kv(
                    mdspan2d<bf16>(A.data_handle() + offset * q_dim, seq_b, q_dim),
                    mdspan2d<const bf16>(Q.data_handle() + offset * q_dim, seq_b, q_dim),
                    kv_cache.k_q_layer(kv_layer_idx, b),
                    kv_cache.v_q_layer(kv_layer_idx, b),
                    kv_cache.k_scale_layer(kv_layer_idx, b),
                    kv_cache.v_scale_layer(kv_layer_idx, b),
                    kv_cache.q_row_bytes(),
                    static_cast<int>(kv_cache.dtype()),
                    max_seq, past, num_heads_, num_kv_heads_, head_dim_,
                    planner, pool, w_.sliding_window, w_.logit_softcap, w_.scale_override);
            }

            offset += seq_b;
        }

        if (gated) {
            bf16* ap = A.data_handle();
            const bf16* gp = gate_buf.data();
            const std::size_t total = total_tok * q_dim;
            for (std::size_t i = 0; i < total; ++i) {
                float g = gp[i].to_float();
                float sig = 1.0f / (1.0f + simd::fast_exp_scalar(-g));
                ap[i] = bf16::from_float(ap[i].to_float() * sig);
            }
        }

        // 3. Batched Output projection: out = A * Wo^T
        ops::linear_quant_bf16_out(
            out,
            mdspan2d<const bf16>(A.data_handle(), total_tok, q_dim),
            w_.wo, nullptr, planner, pool);
    }

    // True PagedAttention GQA over non-contiguous physical KV blocks (`PagedKVCache`)
    void forward_paged(
        mdspan2d<const bf16> x,
        mdspan2d<bf16> out,
        std::size_t kv_layer_idx,
        PagedKVCache& paged_kv,
        const RotaryEmbedding& rope,
        GqaScratch& scratch,
        const RuntimePlanner& planner,
        ThreadPool& pool,
        std::span<const std::size_t> seq_lens,
        std::span<const std::size_t> past_lens,
        std::span<const std::uint32_t> block_tables,
        std::size_t max_blocks_per_seq) const
    {
        const std::size_t B          = seq_lens.size();
        const std::size_t total_tok  = x.extent(0);
        if (B == 0 || total_tok == 0) return;

        const std::size_t q_dim      = num_heads_ * head_dim_;
        const std::size_t q_proj_dim = w_.wq.rows;
        const std::size_t kv_dim     = num_kv_heads_ * head_dim_;
        const bool gated             = w_.has_output_gate && (q_proj_dim == 2 * q_dim);
        const std::size_t bsize      = paged_kv.block_size();

        scratch.ensure(total_tok, q_proj_dim, q_dim, kv_dim);
        mdspan2d<bf16> Q_raw(scratch.q_buf.data(), total_tok, q_proj_dim);
        mdspan2d<bf16> K(scratch.k_buf.data(), total_tok, kv_dim);
        mdspan2d<bf16> V(scratch.v_buf.data(), total_tok, kv_dim);
        mdspan2d<bf16> A(scratch.attn_out.data(), total_tok, q_dim);

        if (planner.hetero_fn() != nullptr) {
            ops::linear_quant_bf16_out(Q_raw, x, w_.wq, w_.bq, planner, pool);
            ops::linear_quant_bf16_out(K,     x, w_.wk, w_.bk, planner, pool);
            ops::linear_quant_bf16_out(V,     x, w_.wv, w_.bv, planner, pool);
        } else {
            ops::fused_qkv_quant_bf16_out(Q_raw, K, V, x,
                                          w_.wq, w_.bq, w_.wk, w_.bk, w_.wv, w_.bv,
                                          planner, pool);
        }

        static thread_local aligned_vector<bf16> gate_buf;
        if (gated) {
            if (gate_buf.size() < total_tok * q_dim) gate_buf.resize(total_tok * q_dim);
            for (std::size_t t = 0; t < total_tok; ++t) {
                const bf16* src = Q_raw.data_handle() + t * q_proj_dim;
                bf16* q_dst = scratch.q_buf.data() + t * q_dim;
                bf16* g_dst = gate_buf.data() + t * q_dim;
                for (std::size_t h = 0; h < num_heads_; ++h) {
                    std::memcpy(g_dst + h * head_dim_, src + (2 * h + 1) * head_dim_, head_dim_ * sizeof(bf16));
                    std::memmove(q_dst + h * head_dim_, src + (2 * h) * head_dim_, head_dim_ * sizeof(bf16));
                }
            }
        }
        mdspan2d<bf16> Q(scratch.q_buf.data(), total_tok, q_dim);

        // Sequence and position of every row
        static thread_local std::vector<std::pair<std::uint32_t, std::uint32_t>> where;
        where.clear();
        for (std::size_t b = 0; b < B; ++b)
            for (std::size_t t = 0; t < seq_lens[b]; ++t) where.emplace_back(static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(past_lens[b] + t));
        pool.parallel_for(total_tok, 1, planner.plan_elementwise(total_tok, q_dim).num_threads,
            [&, rows = where.data()](std::size_t r0, std::size_t r1, std::size_t) {
            for (std::size_t gt = r0; gt < r1; ++gt) {
                const std::size_t pos = rows[gt].second, boff = pos % bsize;
                const std::uint32_t blk = block_tables[rows[gt].first * max_blocks_per_seq + pos / bsize];
                for (std::size_t h = 0; h < num_heads_; ++h) {
                    std::span<bf16> qh(Q.data_handle() + gt * q_dim + h * head_dim_, head_dim_);
                    if (w_.q_norm.valid()) w_.q_norm.apply_in_place(qh);
                    rope.apply_head(qh, pos);
                }
                for (std::size_t kvh = 0; kvh < num_kv_heads_; ++kvh) {
                    std::span<bf16> kh(K.data_handle() + gt * kv_dim + kvh * head_dim_, head_dim_);
                    if (w_.k_norm.valid()) w_.k_norm.apply_in_place(kh);
                    rope.apply_head(kh, pos);
                    std::memcpy(paged_kv.k_slot(blk, kv_layer_idx, kvh, boff), kh.data(), head_dim_ * sizeof(bf16));
                    std::memcpy(paged_kv.v_slot(blk, kv_layer_idx, kvh, boff),
                                V.data_handle() + gt * kv_dim + kvh * head_dim_, head_dim_ * sizeof(bf16));
                }
            }
        });

        ops::flash_gqa_paged_bf16(
            A,
            mdspan2d<const bf16>(Q.data_handle(), total_tok, q_dim),
            paged_kv.k_pool_data(),
            paged_kv.v_pool_data(),
            kv_layer_idx,
            paged_kv.num_layers(),
            bsize,
            seq_lens, past_lens, block_tables, max_blocks_per_seq,
            num_heads_, num_kv_heads_, head_dim_, planner, pool,
            w_.sliding_window, w_.logit_softcap, w_.scale_override);

        if (gated) {
            bf16* ap = A.data_handle();
            const bf16* gp = gate_buf.data();
            const std::size_t total = total_tok * q_dim;
            for (std::size_t i = 0; i < total; ++i) {
                float g = gp[i].to_float();
                float sig = 1.0f / (1.0f + simd::fast_exp_scalar(-g));
                ap[i] = bf16::from_float(ap[i].to_float() * sig);
            }
        }

        ops::linear_quant_bf16_out(
            out,
            mdspan2d<const bf16>(A.data_handle(), total_tok, q_dim),
            w_.wo, nullptr, planner, pool);
    }

    const GqaWeights& weights() const noexcept { return w_; }

private:
    std::size_t num_heads_    = 0;
    std::size_t num_kv_heads_ = 0;
    std::size_t head_dim_     = 0;
    GqaWeights  w_;
};

} // namespace drex
