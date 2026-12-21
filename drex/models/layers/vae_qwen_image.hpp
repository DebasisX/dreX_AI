#pragma once

#include "drex/loader/image_io.hpp"
#include "drex/kernels/cpu/gemm.hpp"
#include "drex/common/parallel.hpp"
#include "drex/planner/planner.hpp"
#include "drex/kernels/cpu/quant_weights.hpp"
#include "drex/kernels/cpu/simd_ops.hpp"
#include "drex/common/types.hpp"
#include "drex/loader/safetensors.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <string>
#include <vector>

namespace drex {

// ============================================================================
// AutoencoderKLQwenImage (4-ch RGBA / 3-ch RGB <-> 16-ch Latents <-> 64-ch 2x2 Packed)
// Uses GEMM-backed SIMD `im2col` 2D Convolution (handles both 2D weights and
// T=1 CausalConv3d weights `[out_c, in_c, kt, kh, kw]` by summing/slicing temporal pad=0
// cleanly at zero-copy load or single-frame slice!).
// ============================================================================
struct VaeConfig {
    std::size_t in_channels   = 4;  // 4 for Qwen-Image-2.1 RGBA, 3 for RGB
    std::size_t out_channels  = 4;
    std::size_t z_dim         = 16; // Latent channels before 2x2 packing
    std::size_t base_dim      = 96;
    std::vector<std::size_t> dim_mult = {1, 2, 4, 4};
    std::size_t num_res_blocks = 2;
    float       norm_eps      = 1e-6f;
    float       scaling_factor = 1.0f;
    float       shift_factor   = 0.0f;
    std::vector<float> latents_mean; // [z_dim]
    std::vector<float> latents_std;  // [z_dim]

    std::size_t spatial_downsample_factor() const noexcept {
        return dim_mult.size() > 1 ? (std::size_t{1} << (dim_mult.size() - 1)) : 1;
    }
};

struct Conv2dWeights {
    aligned_vector<bf16> weight_2d_owned; // Used ONLY if collapsing kt > 1 CausalConv3d at load time
    mdspan2d<const bf16> weight_gemm;     // [out_c, in_c * kh * kw] (ZERO-COPY if kt==1!)
    const float*         bias = nullptr;
    std::size_t out_c = 0, in_c = 0, kh = 1, kw = 1, stride = 1, pad = 0;

    Conv2dWeights() = default;
    Conv2dWeights(Conv2dWeights&&) noexcept = default;
    Conv2dWeights& operator=(Conv2dWeights&&) noexcept = default;
    Conv2dWeights(const Conv2dWeights&) = delete;
    Conv2dWeights& operator=(const Conv2dWeights&) = delete;

    bool valid() const noexcept { return weight_gemm.data_handle() != nullptr; }
};

namespace detail {

// GEMM-accelerated Conv2D using our autotuned SIMD A*W^T microkernels!
inline void conv2d_bf16_f32(
    aligned_vector<float>& out, std::size_t& out_h, std::size_t& out_w,
    const aligned_vector<float>& in, std::size_t in_c, std::size_t in_h, std::size_t in_w,
    const Conv2dWeights& conv,
    const RuntimePlanner& planner, ThreadPool& pool)
{
    if (conv.stride == 0 || conv.out_c == 0 || in_c == 0 || in_h + 2 * conv.pad < conv.kh || in_w + 2 * conv.pad < conv.kw) {
        out.clear(); out_h = 0; out_w = 0;
        return;
    }
    out_h = (in_h + 2 * conv.pad - conv.kh) / conv.stride + 1;
    out_w = (in_w + 2 * conv.pad - conv.kw) / conv.stride + 1;
    const std::size_t M = out_h * out_w;
    const std::size_t K = in_c * conv.kh * conv.kw;
    const std::size_t N = conv.out_c;

    // Build im2col in BF16 [M, K] in parallel
    static thread_local aligned_vector<bf16> col_buf;
    if (col_buf.size() < M * K) col_buf.resize(M * K);
    bf16* col_ptr = col_buf.data();
    const float* in_ptr = in.data();

    pool.parallel_for(M, 16, planner.plan_elementwise(M, K).num_threads,
        [&conv, col_ptr, in_ptr, out_w, in_c, in_h, in_w, K](std::size_t m0, std::size_t m1, std::size_t) {
            for (std::size_t m = m0; m < m1; ++m) {
                std::size_t oy = m / out_w;
                std::size_t ox = m % out_w;
                bf16* dst = col_ptr + m * K;
                std::size_t idx = 0;
                for (std::size_t c = 0; c < in_c; ++c) {
                    const float* ch_in = in_ptr + c * in_h * in_w;
                    for (std::size_t ky = 0; ky < conv.kh; ++ky) {
                        std::ptrdiff_t iy = static_cast<std::ptrdiff_t>(oy * conv.stride + ky) - static_cast<std::ptrdiff_t>(conv.pad);
                        for (std::size_t kx = 0; kx < conv.kw; ++kx) {
                            std::ptrdiff_t ix = static_cast<std::ptrdiff_t>(ox * conv.stride + kx) - static_cast<std::ptrdiff_t>(conv.pad);
                            float v = (iy >= 0 && iy < static_cast<std::ptrdiff_t>(in_h) &&
                                       ix >= 0 && ix < static_cast<std::ptrdiff_t>(in_w))
                                          ? ch_in[static_cast<std::size_t>(iy) * in_w + static_cast<std::size_t>(ix)]
                                          : 0.0f;
                            dst[idx++] = bf16::from_float(v);
                        }
                    }
                }
            }
        });

    // Compute [M, N] = col[M, K] * W[N, K]^T + bias using GPU/NPU Roofline offload or SIMD GEMM!
    out.resize(N * M);
    if (planner.hetero_fn() != nullptr) {
        static thread_local aligned_vector<bf16> gemm_bf16;
        if (gemm_bf16.size() < M * N) gemm_bf16.resize(M * N);
        QuantLinearWeight w_view = QuantLinearWeight::from_bf16(conv.weight_gemm);
        ops::linear_quant_bf16_out(
            mdspan2d<bf16>(gemm_bf16.data(), M, N),
            mdspan2d<const bf16>(col_ptr, M, K),
            w_view, conv.bias, planner, pool);

        const bf16* gp = gemm_bf16.data();
        float* op = out.data();
        pool.parallel_for(N, 4, planner.plan_elementwise(N, M).num_threads,
            [=](std::size_t n0, std::size_t n1, std::size_t) {
                for (std::size_t n = n0; n < n1; ++n) {
                    float* dst_c = op + n * M;
                    for (std::size_t m = 0; m < M; ++m) dst_c[m] = gp[m * N + n].to_float();
                }
            });
        return;
    }

    static thread_local aligned_vector<float> gemm_out;
    if (gemm_out.size() < M * N) gemm_out.resize(M * N);
    ops::linear_f32_out(
        mdspan2d<float>(gemm_out.data(), M, N),
        mdspan2d<const bf16>(col_ptr, M, K),
        conv.weight_gemm, conv.bias, planner, pool);

    // Transpose [M, N] -> planar [N, M] ([out_c, out_h, out_w])
    for (std::size_t m = 0; m < M; ++m) {
        const float* r = gemm_out.data() + m * N;
        for (std::size_t n = 0; n < N; ++n) {
            out[n * M + m] = r[n];
        }
    }
}

// Channel-wise RMSNorm (used by AutoencoderKLQwenImage / Wan-VAE) + SiLU
inline void vae_channel_rmsnorm_silu(
    aligned_vector<float>& dst,
    const aligned_vector<float>& src,
    std::size_t C, std::size_t H, std::size_t W,
    const bf16* gamma, float eps,
    ThreadPool* pool = nullptr)
{
    const std::size_t HW = H * W;
    dst.resize(C * HW);
    if (C == 0 || HW == 0) return;
    float* dp = dst.data();
    const float* sp = src.data();
    auto run_range = [=](std::size_t p0, std::size_t p1) noexcept {
        for (std::size_t p = p0; p < p1; ++p) {
            float sq = 0.0f;
            for (std::size_t c = 0; c < C; ++c) {
                float v = sp[c * HW + p];
                sq += v * v;
            }
            float inv = 1.0f / std::sqrt(sq / static_cast<float>(C) + eps);
            for (std::size_t c = 0; c < C; ++c) {
                float g = gamma ? gamma[c].to_float() : 1.0f;
                float x = sp[c * HW + p] * inv * g;
                dp[c * HW + p] = x / (1.0f + simd::fast_exp_scalar(-x)); // SiLU
            }
        }
    };
    if (pool && HW >= 256 && pool->num_workers() > 1) {
        pool->parallel_for(HW, 64, pool->num_workers(),
            [=](std::size_t p0, std::size_t p1, std::size_t) { run_range(p0, p1); });
    } else {
        run_range(0, HW);
    }
}

} // namespace detail

struct VaeResBlock {
    const bf16*   norm1_gamma = nullptr;
    Conv2dWeights conv1;
    const bf16*   norm2_gamma = nullptr;
    Conv2dWeights conv2;
    Conv2dWeights shortcut; // valid() only if in_c != out_c

    void forward(aligned_vector<float>& x, std::size_t& c, std::size_t h, std::size_t w,
                 float eps, const RuntimePlanner& planner, ThreadPool& pool) const
    {
        aligned_vector<float> h_buf, c1_out, c2_out;
        std::size_t oh = h, ow = w;
        detail::vae_channel_rmsnorm_silu(h_buf, x, c, h, w, norm1_gamma, eps, &pool);
        detail::conv2d_bf16_f32(c1_out, oh, ow, h_buf, c, h, w, conv1, planner, pool);

        detail::vae_channel_rmsnorm_silu(h_buf, c1_out, conv1.out_c, oh, ow, norm2_gamma, eps, &pool);
        detail::conv2d_bf16_f32(c2_out, oh, ow, h_buf, conv1.out_c, oh, ow, conv2, planner, pool);

        if (shortcut.valid()) {
            aligned_vector<float> sc_out;
            detail::conv2d_bf16_f32(sc_out, oh, ow, x, c, h, w, shortcut, planner, pool);
            x = std::move(sc_out);
        }
        c = conv2.out_c;
        const std::size_t n_elem = std::min(x.size(), c2_out.size());
        for (std::size_t i = 0; i < n_elem; ++i) x[i] += c2_out[i];
    }
};

struct VaeStage {
    std::vector<VaeResBlock> resnets;
    bool has_spatial_resample = false;
    bool is_upsample          = false;
    Conv2dWeights resample_conv;
};

// ============================================================================
// AutoencoderKLQwenImage Component
//   - encode(): ImageBuffer [C, H, W] -> packed DiT latents [num_patches, 64] BF16
//   - decode(): packed DiT latents [num_patches, 64] BF16 -> ImageBuffer [C, H, W]
// ============================================================================
class QwenImageVae {
public:
    QwenImageVae() = default;

    static Result<Conv2dWeights> load_conv_auto(SafetensorsArchive& arch,
                                                const std::string& prefix,
                                                std::size_t stride = 1) {
        std::string wk = prefix + ".weight";
        std::string bk = prefix + ".bias";
        if (!arch.contains(wk) && arch.contains(prefix + ".conv3d.weight")) {
            wk = prefix + ".conv3d.weight";
            bk = prefix + ".conv3d.bias";
        }
        auto tv = arch.get(wk);
        if (!tv) return std::unexpected(tv.error());

        Conv2dWeights cw;
        cw.stride = stride;
        if (tv->shape.size() == 4) {
            cw.out_c = tv->shape[0];
            cw.in_c  = tv->shape[1];
            cw.kh    = tv->shape[2];
            cw.kw    = tv->shape[3];
            cw.pad   = cw.kh / 2;
            auto w2d = arch.get_bf16_2d_reshaped(wk, cw.out_c, cw.in_c * cw.kh * cw.kw);
            if (!w2d) return std::unexpected(w2d.error());
            cw.weight_gemm = *w2d; // ZERO COPY!
        } else if (tv->shape.size() == 5) {
            // CausalConv3d [out_c, in_c, kt, kh, kw]: for single-frame image (T=1) with causal zero-padding,
            // only the last temporal slice (kt - 1) multiplies the frame!
            cw.out_c = tv->shape[0];
            cw.in_c  = tv->shape[1];
            std::size_t kt = tv->shape[2];
            cw.kh    = tv->shape[3];
            cw.kw    = tv->shape[4];
            cw.pad   = cw.kh / 2;
            if (kt == 1) {
                auto w2d = arch.get_bf16_2d_reshaped(wk, cw.out_c, cw.in_c * cw.kh * cw.kw);
                if (!w2d) return std::unexpected(w2d.error());
                cw.weight_gemm = *w2d; // ZERO COPY!
            } else {
                const std::size_t hw = cw.kh * cw.kw;
                cw.weight_2d_owned.resize(cw.out_c * cw.in_c * hw);
                auto full = arch.get_bf16_2d_reshaped(wk, cw.out_c * cw.in_c, kt * hw);
                if (!full) return std::unexpected(full.error());
                for (std::size_t oc_ic = 0; oc_ic < cw.out_c * cw.in_c; ++oc_ic) {
                    std::memcpy(cw.weight_2d_owned.data() + oc_ic * hw,
                                full->data_handle() + oc_ic * kt * hw + (kt - 1) * hw,
                                hw * sizeof(bf16));
                }
                cw.weight_gemm = mdspan2d<const bf16>(cw.weight_2d_owned.data(), cw.out_c, cw.in_c * hw);
            }
        } else {
            return fail(ErrorCode::InvalidDimension, "Unsupported conv rank for: " + wk);
        }

        if (arch.contains(bk)) {
            auto b = arch.get_f32_1d(bk);
            if (!b) return std::unexpected(b.error());
            cw.bias = b->data_handle();
        }
        return cw;
    }

    static const bf16* load_norm_gamma_opt(SafetensorsArchive& arch, const std::string& prefix) {
        for (const std::string& k : {prefix + ".weight", prefix + ".gamma"}) {
            if (arch.contains(k)) {
                auto tv = arch.get(k);
                if (tv) {
                    auto v = arch.get_bf16_2d_reshaped(k, 1, tv->numel());
                    if (v) return v->data_handle();
                }
            }
        }
        return nullptr;
    }

    static Result<QwenImageVae> load(const VaeConfig& cfg, SafetensorsArchive&& archive) {
        QwenImageVae vae;
        vae.cfg_ = cfg;
        vae.archive_ = std::move(archive);

        // Encoder
        if (vae.archive_.contains("encoder.conv_in.weight") || vae.archive_.contains("encoder.conv_in.conv3d.weight")) {
            auto ci = load_conv_auto(vae.archive_, "encoder.conv_in");
            if (!ci) return std::unexpected(ci.error());
            vae.enc_conv_in_ = std::move(*ci);

            for (std::size_t b = 0; b < cfg.dim_mult.size(); ++b) {
                VaeStage stg;
                std::string sp = "encoder.down_blocks." + std::to_string(b);
                for (std::size_t r = 0; r < cfg.num_res_blocks; ++r) {
                    std::string rp = sp + ".resnets." + std::to_string(r);
                    if (!vae.archive_.contains(rp + ".conv1.weight") && !vae.archive_.contains(rp + ".conv1.conv3d.weight")) break;
                    VaeResBlock rb;
                    rb.norm1_gamma = load_norm_gamma_opt(vae.archive_, rp + ".norm1");
                    rb.norm2_gamma = load_norm_gamma_opt(vae.archive_, rp + ".norm2");
                    auto c1 = load_conv_auto(vae.archive_, rp + ".conv1");
                    auto c2 = load_conv_auto(vae.archive_, rp + ".conv2");
                    if (!c1) return std::unexpected(c1.error());
                    if (!c2) return std::unexpected(c2.error());
                    rb.conv1 = std::move(*c1);
                    rb.conv2 = std::move(*c2);
                    if (vae.archive_.contains(rp + ".conv_shortcut.weight") || vae.archive_.contains(rp + ".conv_shortcut.conv3d.weight")) {
                        auto sc = load_conv_auto(vae.archive_, rp + ".conv_shortcut");
                        if (!sc) return std::unexpected(sc.error());
                        rb.shortcut = std::move(*sc);
                    }
                    stg.resnets.push_back(std::move(rb));
                }
                if (vae.archive_.contains(sp + ".downsample.conv.weight")) {
                    stg.has_spatial_resample = true;
                    auto dc = load_conv_auto(vae.archive_, sp + ".downsample.conv", 2);
                    if (!dc) return std::unexpected(dc.error());
                    stg.resample_conv = std::move(*dc);
                }
                vae.enc_stages_.push_back(std::move(stg));
            }

            vae.enc_norm_out_ = load_norm_gamma_opt(vae.archive_, "encoder.norm_out");
            auto co = load_conv_auto(vae.archive_, "encoder.conv_out");
            if (!co) return std::unexpected(co.error());
            vae.enc_conv_out_ = std::move(*co);
        }

        // Decoder
        if (vae.archive_.contains("decoder.conv_in.weight") || vae.archive_.contains("decoder.conv_in.conv3d.weight")) {
            auto ci = load_conv_auto(vae.archive_, "decoder.conv_in");
            if (!ci) return std::unexpected(ci.error());
            vae.dec_conv_in_ = std::move(*ci);

            for (std::size_t b = 0; b < cfg.dim_mult.size(); ++b) {
                VaeStage stg;
                std::string sp = "decoder.up_blocks." + std::to_string(b);
                for (std::size_t r = 0; r < cfg.num_res_blocks + 1; ++r) {
                    std::string rp = sp + ".resnets." + std::to_string(r);
                    if (!vae.archive_.contains(rp + ".conv1.weight") && !vae.archive_.contains(rp + ".conv1.conv3d.weight")) break;
                    VaeResBlock rb;
                    rb.norm1_gamma = load_norm_gamma_opt(vae.archive_, rp + ".norm1");
                    rb.norm2_gamma = load_norm_gamma_opt(vae.archive_, rp + ".norm2");
                    auto c1 = load_conv_auto(vae.archive_, rp + ".conv1");
                    auto c2 = load_conv_auto(vae.archive_, rp + ".conv2");
                    if (!c1) return std::unexpected(c1.error());
                    if (!c2) return std::unexpected(c2.error());
                    rb.conv1 = std::move(*c1);
                    rb.conv2 = std::move(*c2);
                    if (vae.archive_.contains(rp + ".conv_shortcut.weight") || vae.archive_.contains(rp + ".conv_shortcut.conv3d.weight")) {
                        auto sc = load_conv_auto(vae.archive_, rp + ".conv_shortcut");
                        if (!sc) return std::unexpected(sc.error());
                        rb.shortcut = std::move(*sc);
                    }
                    stg.resnets.push_back(std::move(rb));
                }
                if (vae.archive_.contains(sp + ".upsample.conv.weight")) {
                    stg.has_spatial_resample = true;
                    stg.is_upsample = true;
                    auto uc = load_conv_auto(vae.archive_, sp + ".upsample.conv", 1);
                    if (!uc) return std::unexpected(uc.error());
                    stg.resample_conv = std::move(*uc);
                }
                vae.dec_stages_.push_back(std::move(stg));
            }

            vae.dec_norm_out_ = load_norm_gamma_opt(vae.archive_, "decoder.norm_out");
            auto co = load_conv_auto(vae.archive_, "decoder.conv_out");
            if (!co) return std::unexpected(co.error());
            vae.dec_conv_out_ = std::move(*co);
        }

        return vae;
    }

    bool valid() const noexcept { return dec_conv_out_.valid(); }

    // Encode ImageBuffer [in_c, H, W] -> packed 2x2 DiT tokens [(H_lat/p)*(W_lat/p), z_dim*p*p] BF16
    aligned_vector<bf16> encode_to_patches(
        const ImageBuffer& img,
        std::size_t patch_size,
        std::size_t& out_grid_h,
        std::size_t& out_grid_w,
        const RuntimePlanner& planner,
        ThreadPool& pool) const
    {
        aligned_vector<float> h_buf;
        std::size_t ch = img.channels, h = img.height, w = img.width;
        detail::conv2d_bf16_f32(h_buf, h, w, img.data, ch, img.height, img.width, enc_conv_in_, planner, pool);
        ch = enc_conv_in_.out_c;

        for (const auto& stg : enc_stages_) {
            for (const auto& rb : stg.resnets) {
                rb.forward(h_buf, ch, h, w, cfg_.norm_eps, planner, pool);
            }
            if (stg.has_spatial_resample) {
                aligned_vector<float> ds;
                std::size_t nh = 0, nw = 0;
                detail::conv2d_bf16_f32(ds, nh, nw, h_buf, ch, h, w, stg.resample_conv, planner, pool);
                h_buf = std::move(ds);
                ch = stg.resample_conv.out_c;
                h = nh; w = nw;
            }
        }

        aligned_vector<float> normed, conv_out;
        detail::vae_channel_rmsnorm_silu(normed, h_buf, ch, h, w, enc_norm_out_, cfg_.norm_eps, &pool);
        detail::conv2d_bf16_f32(conv_out, h, w, normed, ch, h, w, enc_conv_out_, planner, pool);
        // Take mean half [0 .. z_dim) of [2 * z_dim, h, w] and normalize by latents_mean / latents_std
        const std::size_t Z = cfg_.z_dim;
        const std::size_t ps = std::max<std::size_t>(1, patch_size);
        for (std::size_t z = 0; z < Z; ++z) {
            float m = (z < cfg_.latents_mean.size()) ? cfg_.latents_mean[z] : cfg_.shift_factor;
            float s = (z < cfg_.latents_std.size() && cfg_.latents_std[z] != 0.0f)
                ? (1.0f / cfg_.latents_std[z]) : cfg_.scaling_factor;
            float* zr = conv_out.data() + z * h * w;
            for (std::size_t i = 0; i < h * w; ++i) zr[i] = (zr[i] - m) * s;
        }

        // Pack into [grid_h * grid_w, Z * patch_size * patch_size] BF16 tokens
        out_grid_h = h / ps;
        out_grid_w = w / ps;
        const std::size_t tok_dim = Z * ps * ps;
        aligned_vector<bf16> patches(out_grid_h * out_grid_w * tok_dim);

        for (std::size_t gy = 0; gy < out_grid_h; ++gy) {
            for (std::size_t gx = 0; gx < out_grid_w; ++gx) {
                bf16* dst = patches.data() + (gy * out_grid_w + gx) * tok_dim;
                std::size_t idx = 0;
                for (std::size_t z = 0; z < Z; ++z) {
                    for (std::size_t py = 0; py < ps; ++py) {
                        for (std::size_t px = 0; px < ps; ++px) {
                            float v = conv_out[z * h * w + (gy * ps + py) * w + (gx * ps + px)];
                            dst[idx++] = bf16::from_float(v);
                        }
                    }
                }
            }
        }
        return patches;
    }

    // Decode packed DiT tokens [grid_h * grid_w, Z * patch_size * patch_size] -> ImageBuffer
    ImageBuffer decode_from_patches(
        std::span<const bf16> patches,
        std::size_t grid_h,
        std::size_t grid_w,
        std::size_t patch_size,
        const RuntimePlanner& planner,
        ThreadPool& pool) const
    {
        const std::size_t Z  = cfg_.z_dim;
        const std::size_t ps = std::max<std::size_t>(1, patch_size);
        std::size_t h = grid_h * ps;
        std::size_t w = grid_w * ps;
        const std::size_t tok_dim = Z * ps * ps;
        const float safe_sf = (cfg_.scaling_factor != 0.0f) ? cfg_.scaling_factor : 1.0f;

        // Unpatchify + un-normalize latents
        aligned_vector<float> z_planar(Z * h * w);
        for (std::size_t gy = 0; gy < grid_h; ++gy) {
            for (std::size_t gx = 0; gx < grid_w; ++gx) {
                const bf16* src = patches.data() + (gy * grid_w + gx) * tok_dim;
                std::size_t idx = 0;
                for (std::size_t z = 0; z < Z; ++z) {
                    float m = (z < cfg_.latents_mean.size()) ? cfg_.latents_mean[z] : cfg_.shift_factor;
                    float s = (z < cfg_.latents_std.size())  ? cfg_.latents_std[z] : (1.0f / safe_sf);
                    for (std::size_t py = 0; py < ps; ++py) {
                        for (std::size_t px = 0; px < ps; ++px) {
                            float val = src[idx++].to_float() * s + m;
                            z_planar[z * h * w + (gy * ps + py) * w + (gx * ps + px)] = val;
                        }
                    }
                }
            }
        }

        aligned_vector<float> h_buf;
        std::size_t ch = Z;
        detail::conv2d_bf16_f32(h_buf, h, w, z_planar, ch, h, w, dec_conv_in_, planner, pool);
        ch = dec_conv_in_.out_c;

        for (const auto& stg : dec_stages_) {
            for (const auto& rb : stg.resnets) {
                rb.forward(h_buf, ch, h, w, cfg_.norm_eps, planner, pool);
            }
            if (stg.has_spatial_resample && stg.is_upsample) {
                // 2x Nearest-neighbor spatial upsample + Conv2D
                std::size_t nh = h * 2, nw = w * 2;
                aligned_vector<float> up(ch * nh * nw);
                for (std::size_t c = 0; c < ch; ++c) {
                    const float* sc = h_buf.data() + c * h * w;
                    float* dc = up.data() + c * nh * nw;
                    for (std::size_t y = 0; y < nh; ++y)
                        for (std::size_t x = 0; x < nw; ++x)
                            dc[y * nw + x] = sc[(y / 2) * w + (x / 2)];
                }
                detail::conv2d_bf16_f32(h_buf, h, w, up, ch, nh, nw, stg.resample_conv, planner, pool);
                ch = stg.resample_conv.out_c;
            }
        }

        aligned_vector<float> normed;
        detail::vae_channel_rmsnorm_silu(normed, h_buf, ch, h, w, dec_norm_out_, cfg_.norm_eps, &pool);

        ImageBuffer out_img;
        detail::conv2d_bf16_f32(out_img.data, out_img.height, out_img.width,
                                normed, ch, h, w, dec_conv_out_, planner, pool);
        out_img.channels = dec_conv_out_.out_c;
        for (auto& v : out_img.data) v = std::clamp(v, -1.0f, 1.0f);
        return out_img;
    }

    const VaeConfig& config() const noexcept { return cfg_; }

private:
    VaeConfig cfg_;
    SafetensorsArchive archive_;

    Conv2dWeights enc_conv_in_;
    std::vector<VaeStage> enc_stages_;
    const bf16* enc_norm_out_ = nullptr;
    Conv2dWeights enc_conv_out_;

    Conv2dWeights dec_conv_in_;
    std::vector<VaeStage> dec_stages_;
    const bf16* dec_norm_out_ = nullptr;
    Conv2dWeights dec_conv_out_;
};

} // namespace drex
