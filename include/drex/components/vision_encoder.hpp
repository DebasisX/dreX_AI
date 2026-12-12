#pragma once

#include "drex/components/gelu_ffn.hpp"
#include "drex/components/model_config.hpp"
#include "drex/components/rms_norm.hpp"
#include "drex/components/swiglu_ffn.hpp"
#include "drex/core/gemm.hpp"
#include "drex/core/kernels.hpp"
#include "drex/core/parallel.hpp"
#include "drex/core/planner.hpp"
#include "drex/core/simd_ops.hpp"
#include "drex/core/types.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

namespace drex {

struct VisionBlockWeights {
    RMSNorm norm1;
    RMSNorm norm2;
    mdspan2d<const bf16> qkv_w;  // [3 * hidden, hidden]
    const float*         qkv_b = nullptr;
    mdspan2d<const bf16> proj_w; // [hidden, hidden]
    const float*         proj_b = nullptr;

    // Qwen2.5-VL uses SwiGLU; Qwen2-VL / Qwen3-VL / Qwen3.5 / Qwen3.6 Vision uses GeluFfn
    bool use_swiglu = true;
    SwigluWeights swiglu;
    GeluWeights   gelu;
};

struct VisionWeights {
    mdspan2d<const bf16> patch_embed_w; // [hidden, in_chans * t_patch * p * p] (zero-copy!)
    std::vector<VisionBlockWeights> blocks;

    // Spatial Patch Merger (2x2 spatial_merge_size -> out_hidden_size)
    RMSNorm merger_norm;
    mdspan2d<const bf16> merger_mlp0_w; // [merged_dim, merged_dim]
    const float*         merger_mlp0_b = nullptr;
    mdspan2d<const bf16> merger_mlp2_w; // [out_hidden_size, merged_dim]
    const float*         merger_mlp2_b = nullptr;
};

// ============================================================================
// Zero-Copy Qwen2-VL / Qwen2.5-VL / Qwen3-VL / Qwen3.5 Vision Encoder (ViT)
// Input:  patches [num_patches, patch_volume] BF16 + grid_thw {T, H, W}
// Output: merged visual tokens [T * (H/m) * (W/m), text_hidden_size] BF16
// ============================================================================
class VisionEncoder {
public:
    VisionEncoder() = default;
    VisionEncoder(VisionConfig cfg, VisionWeights w) noexcept
        : cfg_(cfg), w_(std::move(w)) {}

    bool valid() const noexcept { return w_.patch_embed_w.data_handle() != nullptr; }

    aligned_vector<bf16> encode(
        mdspan2d<const bf16> patches,
        std::array<std::size_t, 3> grid_thw,
        const RuntimePlanner& planner,
        ThreadPool& pool) const
    {
        const std::size_t N  = patches.extent(0);
        const std::size_t D  = cfg_.hidden_size;
        const std::size_t NH = cfg_.num_heads;
        const std::size_t HD = cfg_.head_dim();
        const std::size_t sm = cfg_.spatial_merge_size;

        aligned_vector<bf16> hidden(N * D);
        aligned_vector<bf16> normed(N * D);
        aligned_vector<bf16> qkv(N * 3 * D);
        aligned_vector<bf16> attn_out(N * D);
        aligned_vector<bf16> delta(N * D);
        FfnScratch ffn_scratch;

        // 1. 3D Patch Embedding (zero-copy linear projection!)
        ops::linear_bf16_out(mdspan2d<bf16>(hidden.data(), N, D),
                             patches, w_.patch_embed_w, nullptr, planner, pool);

        // Precompute 2D Vision RoPE angles for (h, w) coordinates
        const std::size_t half_head = HD / 2;
        const std::size_t quarter   = half_head / 2;
        const std::size_t grid_t = grid_thw[0], grid_h = grid_thw[1], grid_w = grid_thw[2];
        aligned_vector<float> inv_freq(quarter);
        for (std::size_t i = 0; i < quarter; ++i) {
            inv_freq[i] = 1.0f / std::pow(10000.0f, static_cast<float>(2 * i) / static_cast<float>(half_head));
        }

        // 2. ViT Transformer Blocks
        for (const auto& blk : w_.blocks) {
            blk.norm1.forward(mdspan2d<const bf16>(hidden.data(), N, D),
                              mdspan2d<bf16>(normed.data(), N, D), planner, pool);

            // Fused QKV projection
            ops::linear_bf16_out(mdspan2d<bf16>(qkv.data(), N, 3 * D),
                                 mdspan2d<const bf16>(normed.data(), N, D),
                                 blk.qkv_w, blk.qkv_b, planner, pool);

            // Apply 2D Vision RoPE to Q and K
            for (std::size_t idx = 0; idx < N; ++idx) {
                std::size_t hw_idx = idx % (grid_h * grid_w);
                std::size_t ph = hw_idx / grid_w;
                std::size_t pw = hw_idx % grid_w;
                for (std::size_t qk = 0; qk < 2; ++qk) {
                    bf16* base = qkv.data() + idx * 3 * D + qk * D;
                    for (std::size_t h = 0; h < NH; ++h) {
                        bf16* hp = base + h * HD;
                        for (std::size_t i = 0; i < quarter; ++i) {
                            float ah = static_cast<float>(ph) * inv_freq[i];
                            float ch = std::cos(ah), sh = std::sin(ah);
                            float x0 = hp[i].to_float(), x1 = hp[i + half_head].to_float();
                            hp[i]             = bf16::from_float(x0 * ch - x1 * sh);
                            hp[i + half_head] = bf16::from_float(x1 * ch + x0 * sh);

                            float aw = static_cast<float>(pw) * inv_freq[i];
                            float cw = std::cos(aw), sw = std::sin(aw);
                            std::size_t j = quarter + i;
                            float y0 = hp[j].to_float(), y1 = hp[j + half_head].to_float();
                            hp[j]             = bf16::from_float(y0 * cw - y1 * sw);
                            hp[j + half_head] = bf16::from_float(y1 * cw + y0 * sw);
                        }
                    }
                }
            }

            // Bidirectional Full Self-Attention (Online-Softmax, zero N x N matrix!)
            const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
            pool.parallel_for(NH * N, 1, planner.plan_attention(NH * N, N).num_threads,
                [&](std::size_t w0, std::size_t w1, std::size_t) {
                    static thread_local aligned_vector<float> q_f32, acc;
                    if (q_f32.size() < HD) q_f32.resize(HD);
                    if (acc.size()   < HD) acc.resize(HD);
                    for (std::size_t wi = w0; wi < w1; ++wi) {
                        std::size_t h  = wi / N;
                        std::size_t qi = wi % N;
                        simd::bf16_to_f32_row(qkv.data() + qi * 3 * D + h * HD, q_f32.data(), HD);
                        std::fill(acc.begin(), acc.begin() + HD, 0.0f);
                        float m_max = -std::numeric_limits<float>::max();
                        float l_sum = 0.0f;
                        for (std::size_t t = 0; t < N; ++t) {
                            const bf16* kt = qkv.data() + t * 3 * D + D + h * HD;
                            const bf16* vt = qkv.data() + t * 3 * D + 2 * D + h * HD;
                            float s = ops::dot_f32_bf16(q_f32.data(), kt, HD) * scale;
                            float m_new = std::max(m_max, s);
                            float resc = (l_sum > 0.0f) ? simd::fast_exp_scalar(m_max - m_new) : 0.0f;
                            float p = simd::fast_exp_scalar(s - m_new);
                            l_sum = l_sum * resc + p;
                            ops::axpy_rescale_f32_bf16(acc.data(), resc, p, vt, HD);
                            m_max = m_new;
                        }
                        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
                        for (std::size_t d = 0; d < HD; ++d) acc[d] *= inv_l;
                        simd::f32_to_bf16_row(acc.data(), attn_out.data() + qi * D + h * HD, HD);
                    }
                });

            // Output projection + Fused Residual + Norm2
            ops::linear_bf16_out(mdspan2d<bf16>(delta.data(), N, D),
                                 mdspan2d<const bf16>(attn_out.data(), N, D),
                                 blk.proj_w, blk.proj_b, planner, pool);
            blk.norm2.forward_fused_residual(mdspan2d<bf16>(hidden.data(), N, D),
                                             mdspan2d<const bf16>(delta.data(), N, D),
                                             mdspan2d<bf16>(normed.data(), N, D), planner, pool);

            // MLP (SwiGLU for Qwen2.5-VL, GeluFfn for Qwen2-VL / Qwen3-VL / Qwen3.5 / Qwen3.6)
            if (blk.use_swiglu) {
                SwigluFfn ffn(blk.swiglu);
                ffn.forward(mdspan2d<const bf16>(normed.data(), N, D),
                            mdspan2d<bf16>(delta.data(), N, D), ffn_scratch, planner, pool);
            } else {
                GeluFfn ffn(blk.gelu);
                ffn.forward(mdspan2d<const bf16>(normed.data(), N, D),
                            mdspan2d<bf16>(delta.data(), N, D), ffn_scratch, planner, pool);
            }
            ops::residual_add_bf16(mdspan2d<bf16>(hidden.data(), N, D),
                                   mdspan2d<const bf16>(delta.data(), N, D), planner, pool);
        }

        // 3. Spatial Patch Merger (merge sm x sm adjacent patches -> out_hidden_size)
        w_.merger_norm.forward(mdspan2d<const bf16>(hidden.data(), N, D),
                               mdspan2d<bf16>(normed.data(), N, D), planner, pool);

        const std::size_t merge_unit = sm * sm;
        const std::size_t num_merged = N / merge_unit;
        const std::size_t merged_dim = D * merge_unit;
        aligned_vector<bf16> mid(num_merged * merged_dim);
        aligned_vector<bf16> visual_tokens(num_merged * cfg_.out_hidden_size);

        ops::linear_bf16_out(mdspan2d<bf16>(mid.data(), num_merged, merged_dim),
                             mdspan2d<const bf16>(normed.data(), num_merged, merged_dim),
                             w_.merger_mlp0_w, w_.merger_mlp0_b, planner, pool);
        ops::gelu_tanh_bf16(mdspan2d<bf16>(mid.data(), num_merged, merged_dim), planner, pool);
        ops::linear_bf16_out(mdspan2d<bf16>(visual_tokens.data(), num_merged, cfg_.out_hidden_size),
                             mdspan2d<const bf16>(mid.data(), num_merged, merged_dim),
                             w_.merger_mlp2_w, w_.merger_mlp2_b, planner, pool);
        (void)grid_t;
        return visual_tokens;
    }

private:
    VisionConfig  cfg_;
    VisionWeights w_;
};

} // namespace drex
