#pragma once

#include "drex/models/layers/gelu_ffn.hpp"
#include "drex/models/model_config.hpp"
#include "drex/models/layers/rms_norm.hpp"
#include "drex/models/layers/swiglu_ffn.hpp"
#include "drex/kernels/cpu/gemm.hpp"
#include "drex/kernels/cpu/kernels.hpp"
#include "drex/common/parallel.hpp"
#include "drex/planner/planner.hpp"
#include "drex/kernels/cpu/quant_weights.hpp"
#include "drex/kernels/cpu/simd_ops.hpp"
#include "drex/common/types.hpp"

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
        const std::size_t sm = std::max<std::size_t>(1, cfg_.spatial_merge_size);

        aligned_vector<bf16> hidden(N * D);
        aligned_vector<bf16> normed(N * D);
        aligned_vector<bf16> qkv(N * 3 * D);
        aligned_vector<bf16> attn_out(N * D);
        aligned_vector<bf16> delta(N * D);
        FfnScratch ffn_scratch;

        // Helper: route ViT projections to GPU/NPU when hetero backend is active
        auto linear_vision = [&](mdspan2d<bf16> out_m, mdspan2d<const bf16> in_m,
                                 mdspan2d<const bf16> w_m, const float* b_p) {
            if (planner.hetero_fn() != nullptr) {
                ops::linear_quant_bf16_out(out_m, in_m, QuantLinearWeight::from_bf16(w_m), b_p, planner, pool);
            } else {
                ops::linear_bf16_out(out_m, in_m, w_m, b_p, planner, pool);
            }
        };

        // 1. 3D Patch Embedding (zero-copy linear projection!)
        linear_vision(mdspan2d<bf16>(hidden.data(), N, D), patches, w_.patch_embed_w, nullptr);

        // Precompute 2D Vision RoPE cos/sin tables ONCE for all grid positions (eliminates depth * 2 * NH redundant trig calls!)
        const std::size_t grid_h = grid_thw[1], grid_w = grid_thw[2];
        if (N == 0 || HD == 0 || NH == 0 || grid_h == 0 || grid_w == 0) return {};
        const std::size_t half_head = HD / 2;
        const std::size_t quarter   = half_head / 2;
        const std::size_t hw_total  = grid_h * grid_w;
        aligned_vector<float> cos_h(hw_total * quarter), sin_h(hw_total * quarter);
        aligned_vector<float> cos_w(hw_total * quarter), sin_w(hw_total * quarter);
        for (std::size_t i = 0; i < quarter; ++i) {
            const float inv_f = 1.0f / std::pow(10000.0f, static_cast<float>(2 * i) / static_cast<float>(half_head));
            for (std::size_t hw = 0; hw < hw_total; ++hw) {
                const std::size_t ph = hw / grid_w;
                const std::size_t pw = hw % grid_w;
                const float ah = static_cast<float>(ph) * inv_f;
                const float aw = static_cast<float>(pw) * inv_f;
                cos_h[hw * quarter + i] = std::cos(ah);
                sin_h[hw * quarter + i] = std::sin(ah);
                cos_w[hw * quarter + i] = std::cos(aw);
                sin_w[hw * quarter + i] = std::sin(aw);
            }
        }

        // 2. ViT Transformer Blocks
        for (const auto& blk : w_.blocks) {
            blk.norm1.forward(mdspan2d<const bf16>(hidden.data(), N, D),
                              mdspan2d<bf16>(normed.data(), N, D), planner, pool);

            // Fused QKV projection
            linear_vision(mdspan2d<bf16>(qkv.data(), N, 3 * D),
                          mdspan2d<const bf16>(normed.data(), N, D),
                          blk.qkv_w, blk.qkv_b);

            // Apply 2D Vision RoPE to Q and K (using precomputed cos/sin tables)
            for (std::size_t idx = 0; idx < N; ++idx) {
                const std::size_t hw = idx % hw_total;
                const float* chp = cos_h.data() + hw * quarter;
                const float* shp = sin_h.data() + hw * quarter;
                const float* cwp = cos_w.data() + hw * quarter;
                const float* swp = sin_w.data() + hw * quarter;
                for (std::size_t qk = 0; qk < 2; ++qk) {
                    bf16* base = qkv.data() + idx * 3 * D + qk * D;
                    for (std::size_t h = 0; h < NH; ++h) {
                        bf16* hp = base + h * HD;
                        for (std::size_t i = 0; i < quarter; ++i) {
                            const float ch = chp[i], sh = shp[i];
                            const float x0 = hp[i].to_float(), x1 = hp[i + half_head].to_float();
                            hp[i]             = bf16::from_float(x0 * ch - x1 * sh);
                            hp[i + half_head] = bf16::from_float(x1 * ch + x0 * sh);

                            const float cw = cwp[i], sw = swp[i];
                            const std::size_t j = quarter + i;
                            const float y0 = hp[j].to_float(), y1 = hp[j + half_head].to_float();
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
            linear_vision(mdspan2d<bf16>(delta.data(), N, D),
                          mdspan2d<const bf16>(attn_out.data(), N, D),
                          blk.proj_w, blk.proj_b);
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

        linear_vision(mdspan2d<bf16>(mid.data(), num_merged, merged_dim),
                      mdspan2d<const bf16>(normed.data(), num_merged, merged_dim),
                      w_.merger_mlp0_w, w_.merger_mlp0_b);
        ops::gelu_tanh_bf16(mdspan2d<bf16>(mid.data(), num_merged, merged_dim), planner, pool);
        linear_vision(mdspan2d<bf16>(visual_tokens.data(), num_merged, cfg_.out_hidden_size),
                      mdspan2d<const bf16>(mid.data(), num_merged, merged_dim),
                      w_.merger_mlp2_w, w_.merger_mlp2_b);
        return visual_tokens;
    }

private:
    VisionConfig  cfg_;
    VisionWeights w_;
};

} // namespace drex
