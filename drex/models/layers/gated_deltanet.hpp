#pragma once

#include "drex/common/parallel.hpp"
#include "drex/planner/planner.hpp"
#include "drex/kernels/cpu/quant_weights.hpp"
#include "drex/kernels/cpu/simd_ops.hpp"
#include "drex/common/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>

namespace drex {

// ============================================================================
// Persistent O(1) Recurrent State per Gated DeltaNet Layer (Qwen3.5 / 3.6 / 3.8)
//   conv_state : [conv_dim, kernel_size - 1] FP32
//   ssm_state  : [num_v_heads, k_head_dim, v_head_dim] FP32
// ============================================================================
struct DeltaNetState {
    std::size_t conv_dim    = 0;
    std::size_t kernel_size = 4;
    std::size_t num_v_heads = 0;
    std::size_t k_dim       = 0;
    std::size_t v_dim       = 0;

    aligned_vector<float> conv_buf; // [conv_dim, kernel_size - 1]
    aligned_vector<float> ssm_buf;  // [num_v_heads, k_dim, v_dim]

    void init(std::size_t cdim, std::size_t ksz, std::size_t nvh, std::size_t kd, std::size_t vd) {
        conv_dim = cdim;
        kernel_size = ksz;
        num_v_heads = nvh;
        k_dim = kd;
        v_dim = vd;
        conv_buf.assign(conv_dim * (kernel_size > 1 ? kernel_size - 1 : 1), 0.0f);
        ssm_buf.assign(num_v_heads * k_dim * v_dim, 0.0f);
    }

    void reset() noexcept {
        std::fill(conv_buf.begin(), conv_buf.end(), 0.0f);
        std::fill(ssm_buf.begin(), ssm_buf.end(), 0.0f);
    }
};

struct DeltaNetWeights {
    QuantLinearWeight in_proj_qkv; // [2*key_dim + value_dim, hidden]
    QuantLinearWeight in_proj_z;   // [value_dim, hidden]
    QuantLinearWeight in_proj_a;   // [num_v_heads, hidden] (decay gate)
    QuantLinearWeight in_proj_b;   // [num_v_heads, hidden] (beta update gate)
    mdspan2d<const bf16> conv1d_w; // [conv_dim, kernel_size] (reshaped from [conv_dim, 1, K])
    mdspan1d<const float> a_log;   // [num_v_heads]
    mdspan1d<const float> dt_bias; // [num_v_heads]
    mdspan1d<const bf16>  norm_w;  // [v_head_dim] (gated RMSNorm)
    QuantLinearWeight  out_proj;   // [hidden, value_dim]
};

// ============================================================================
// Gated DeltaNet Linear Attention (Qwen3.5 / Qwen3.6 / Qwen3.8)
// O(1) memory per token, zero-copy weights, P/E parallel across value heads!
// ============================================================================
class GatedDeltaNet {
public:
    GatedDeltaNet() = default;
    GatedDeltaNet(std::size_t num_k_heads, std::size_t num_v_heads,
                  std::size_t k_dim, std::size_t v_dim, std::size_t conv_kernel,
                  float rms_eps, DeltaNetWeights w) noexcept
        : num_k_heads_(num_k_heads),
          num_v_heads_(num_v_heads),
          k_dim_(k_dim),
          v_dim_(v_dim),
          conv_kernel_(conv_kernel),
          rms_eps_(rms_eps),
          w_(w) {}

    void forward(
        mdspan2d<const bf16> x,
        mdspan2d<bf16> out,
        DeltaNetState& state,
        const RuntimePlanner& planner,
        ThreadPool& pool) const
    {
        DeltaNetState* ptr = &state;
        std::size_t seq = x.extent(0);
        forward_batch(x, out, std::span<DeltaNetState*>(&ptr, 1), std::span<const std::size_t>(&seq, 1), planner, pool);
    }

    // Batched Gated DeltaNet across B sequences packed into x[sum(seq_lens), hidden]!
    // Amortizes in_proj & out_proj weight streaming across all B sequences while keeping
    // independent conv1d + Delta-Rule recurrent states per batch slot (parallel across B).
    void forward_batch(
        mdspan2d<const bf16> x,
        mdspan2d<bf16> out,
        std::span<DeltaNetState*> states,
        std::span<const std::size_t> seq_lens,
        const RuntimePlanner& planner,
        ThreadPool& pool) const
    {
        const std::size_t total_seq = x.extent(0);
        if (total_seq == 0 || states.empty() || seq_lens.empty()) return;
        const std::size_t key_dim   = num_k_heads_ * k_dim_;
        const std::size_t val_dim   = num_v_heads_ * v_dim_;
        const std::size_t conv_dim  = 2 * key_dim + val_dim;
        const std::size_t hist_len  = conv_kernel_ > 1 ? conv_kernel_ - 1 : 0;

        static thread_local aligned_vector<float> qkv_buf, z_buf, a_buf, b_buf;
        static thread_local aligned_vector<bf16>  y_bf16, qkv_bf16, z_bf16, a_bf16, b_bf16;
        if (qkv_buf.size() < total_seq * conv_dim)     qkv_buf.resize(total_seq * conv_dim);
        if (z_buf.size()   < total_seq * val_dim)      z_buf.resize(total_seq * val_dim);
        if (a_buf.size()   < total_seq * num_v_heads_) a_buf.resize(total_seq * num_v_heads_);
        if (b_buf.size()   < total_seq * num_v_heads_) b_buf.resize(total_seq * num_v_heads_);
        if (y_bf16.size()  < total_seq * val_dim)      y_bf16.resize(total_seq * val_dim);

        // 1. Batched Input projections (GPU/NPU offloaded via MultiDeviceDispatcher when active)
        if (planner.hetero_fn() != nullptr) {
            if (qkv_bf16.size() < total_seq * conv_dim)     qkv_bf16.resize(total_seq * conv_dim);
            if (z_bf16.size()   < total_seq * val_dim)      z_bf16.resize(total_seq * val_dim);
            if (a_bf16.size()   < total_seq * num_v_heads_) a_bf16.resize(total_seq * num_v_heads_);
            if (b_bf16.size()   < total_seq * num_v_heads_) b_bf16.resize(total_seq * num_v_heads_);
            ops::linear_quant_bf16_out(mdspan2d<bf16>(qkv_bf16.data(), total_seq, conv_dim),     x, w_.in_proj_qkv, nullptr, planner, pool);
            ops::linear_quant_bf16_out(mdspan2d<bf16>(z_bf16.data(),   total_seq, val_dim),      x, w_.in_proj_z,   nullptr, planner, pool);
            ops::linear_quant_bf16_out(mdspan2d<bf16>(a_bf16.data(),   total_seq, num_v_heads_), x, w_.in_proj_a,   nullptr, planner, pool);
            ops::linear_quant_bf16_out(mdspan2d<bf16>(b_bf16.data(),   total_seq, num_v_heads_), x, w_.in_proj_b,   nullptr, planner, pool);
            simd::bf16_to_f32_row(qkv_bf16.data(), qkv_buf.data(), total_seq * conv_dim);
            simd::bf16_to_f32_row(z_bf16.data(),   z_buf.data(),   total_seq * val_dim);
            simd::bf16_to_f32_row(a_bf16.data(),   a_buf.data(),   total_seq * num_v_heads_);
            simd::bf16_to_f32_row(b_bf16.data(),   b_buf.data(),   total_seq * num_v_heads_);
        } else {
            ops::linear_quant_f32_out(mdspan2d<float>(qkv_buf.data(), total_seq, conv_dim),     x, w_.in_proj_qkv, nullptr, planner, pool);
            ops::linear_quant_f32_out(mdspan2d<float>(z_buf.data(),   total_seq, val_dim),      x, w_.in_proj_z,   nullptr, planner, pool);
            ops::linear_quant_f32_out(mdspan2d<float>(a_buf.data(),   total_seq, num_v_heads_), x, w_.in_proj_a,   nullptr, planner, pool);
            ops::linear_quant_f32_out(mdspan2d<float>(b_buf.data(),   total_seq, num_v_heads_), x, w_.in_proj_b,   nullptr, planner, pool);
        }

        const std::size_t v_per_k = std::max<std::size_t>(1, num_v_heads_ / std::max<std::size_t>(1, num_k_heads_));
        const float q_scale = 1.0f / std::sqrt(static_cast<float>(k_dim_));
        const std::size_t B = seq_lens.size();

        auto run_head = [&](std::size_t vh, DeltaNetState& state,
                            const float* q_t, const float* k_t, const float* v_t,
                            const float* z_t, const float* a_t, const float* b_t,
                            bf16* y_t, float* qn, float* kn, float* o_head, float* readout) noexcept {

            const std::size_t kh = vh / v_per_k;
            const float* qh   = q_t + kh * k_dim_;
            const float* kh_p = k_t + kh * k_dim_;
            const float* vh_p = v_t + vh * v_dim_;

            float q_sq = 0.0f, k_sq = 0.0f;
            for (std::size_t d = 0; d < k_dim_; ++d) {
                q_sq += qh[d] * qh[d];
                k_sq += kh_p[d] * kh_p[d];
            }
            float q_inv = q_scale / std::sqrt(q_sq + 1e-6f);
            float k_inv = 1.0f / std::sqrt(k_sq + 1e-6f);
            for (std::size_t d = 0; d < k_dim_; ++d) {
                qn[d] = qh[d] * q_inv;
                kn[d] = kh_p[d] * k_inv;
            }

            float sp_in = a_t[vh] + w_.dt_bias[vh];
            float softplus = (sp_in > 20.0f) ? sp_in : std::log1p(simd::fast_exp_scalar(sp_in));
            float g = simd::fast_exp_scalar(-simd::fast_exp_scalar(w_.a_log[vh]) * softplus);
            float beta = 1.0f / (1.0f + simd::fast_exp_scalar(-b_t[vh]));

            float* S = state.ssm_buf.data() + vh * k_dim_ * v_dim_;
            std::fill(o_head, o_head + v_dim_, 0.0f);
            for (std::size_t i = 0; i < k_dim_; ++i) {
                float* s_row = S + i * v_dim_;
                float ki = kn[i];
                for (std::size_t j = 0; j < v_dim_; ++j) {
                    float val = s_row[j] * g;
                    s_row[j] = val;
                    o_head[j] += val * ki;
                }
            }

            for (std::size_t j = 0; j < v_dim_; ++j) {
                o_head[j] = beta * (vh_p[j] - o_head[j]);
            }
            std::fill(readout, readout + v_dim_, 0.0f);
            for (std::size_t i = 0; i < k_dim_; ++i) {
                float* s_row = S + i * v_dim_;
                float ki = kn[i];
                float qi = qn[i];
                for (std::size_t j = 0; j < v_dim_; ++j) {
                    float val = s_row[j] + ki * o_head[j];
                    s_row[j] = val;
                    readout[j] += val * qi;
                }
            }

            float r_sq = 0.0f;
            for (std::size_t j = 0; j < v_dim_; ++j) r_sq += readout[j] * readout[j];
            float inv_rms = 1.0f / std::sqrt(r_sq / static_cast<float>(v_dim_) + rms_eps_);
            const float* zh = z_t + vh * v_dim_;
            bf16* yh = y_t + vh * v_dim_;
            for (std::size_t j = 0; j < v_dim_; ++j) {
                float silu_z = zh[j] / (1.0f + simd::fast_exp_scalar(-zh[j]));
                float val = readout[j] * inv_rms * w_.norm_w[j].to_float() * silu_z;
                yh[j] = bf16::from_float(val);
            }
        };

        auto run_conv_slot = [&](DeltaNetState& state, float* qkv_t) noexcept {
            for (std::size_t c = 0; c < conv_dim; ++c) {
                float cur = qkv_t[c];
                float* hist = state.conv_buf.data() + c * hist_len;
                const bf16* kw = w_.conv1d_w.data_handle() + c * conv_kernel_;
                float acc = 0.0f;
                for (std::size_t k = 0; k < hist_len; ++k) acc += hist[k] * kw[k].to_float();
                acc += cur * kw[hist_len].to_float();
                if (hist_len > 1) std::memmove(hist, hist + 1, (hist_len - 1) * sizeof(float));
                if (hist_len > 0) hist[hist_len - 1] = cur;
                qkv_t[c] = acc / (1.0f + simd::fast_exp_scalar(-acc));
            }
        };

        if (B == 1) {
            DeltaNetState& state = *states[0];
            for (std::size_t t = 0; t < total_seq; ++t) {
                float* qkv_t = qkv_buf.data() + t * conv_dim;
                run_conv_slot(state, qkv_t);
                const float* q_t = qkv_t;
                const float* k_t = qkv_t + key_dim;
                const float* v_t = qkv_t + 2 * key_dim;
                const float* z_t = z_buf.data() + t * val_dim;
                const float* a_t = a_buf.data() + t * num_v_heads_;
                const float* b_t = b_buf.data() + t * num_v_heads_;
                bf16*        y_t = y_bf16.data() + t * val_dim;
                pool.parallel_for(num_v_heads_, 1, planner.plan_attention(num_v_heads_, std::max<std::size_t>(256, k_dim_ * v_dim_)).num_threads,
                    [&](std::size_t h0, std::size_t h1, std::size_t) {
                        static thread_local aligned_vector<float> qn, kn, o_head, readout;
                        if (qn.size()      < k_dim_) qn.resize(k_dim_);
                        if (kn.size()      < k_dim_) kn.resize(k_dim_);
                        if (o_head.size()  < v_dim_) o_head.resize(v_dim_);
                        if (readout.size() < v_dim_) readout.resize(v_dim_);
                        for (std::size_t vh = h0; vh < h1; ++vh) {
                            run_head(vh, state, q_t, k_t, v_t, z_t, a_t, b_t, y_t,
                                     qn.data(), kn.data(), o_head.data(), readout.data());
                        }
                    });
            }
        } else {
            // Compute sequence start offsets and parallelize across batch items!
            // Capture caller's thread_local buffers before entering worker threads.
            float*       qkv_base = qkv_buf.data();
            const float* z_base   = z_buf.data();
            const float* a_base   = a_buf.data();
            const float* b_base   = b_buf.data();
            bf16*        y_base   = y_bf16.data();
            std::vector<std::size_t> offsets(B, 0);
            for (std::size_t b = 1; b < B; ++b) offsets[b] = offsets[b - 1] + seq_lens[b - 1];
            pool.parallel_for(B, 1, std::min(B, pool.num_workers()),
                [&](std::size_t b0, std::size_t b1, std::size_t) {
                    static thread_local aligned_vector<float> qn, kn, o_head, readout;
                    if (qn.size()      < k_dim_) qn.resize(k_dim_);
                    if (kn.size()      < k_dim_) kn.resize(k_dim_);
                    if (o_head.size()  < v_dim_) o_head.resize(v_dim_);
                    if (readout.size() < v_dim_) readout.resize(v_dim_);
                    for (std::size_t b = b0; b < b1; ++b) {
                        DeltaNetState& state = *states[b];
                        const std::size_t off = offsets[b];
                        const std::size_t seq_b = seq_lens[b];
                        for (std::size_t t = 0; t < seq_b; ++t) {
                            const std::size_t gt = off + t;
                            float* qkv_t = qkv_base + gt * conv_dim;
                            run_conv_slot(state, qkv_t);
                            const float* q_t = qkv_t;
                            const float* k_t = qkv_t + key_dim;
                            const float* v_t = qkv_t + 2 * key_dim;
                            const float* z_t = z_base + gt * val_dim;
                            const float* a_t = a_base + gt * num_v_heads_;
                            const float* b_t = b_base + gt * num_v_heads_;
                            bf16*        y_t = y_base + gt * val_dim;
                            for (std::size_t vh = 0; vh < num_v_heads_; ++vh) {
                                run_head(vh, state, q_t, k_t, v_t, z_t, a_t, b_t, y_t,
                                         qn.data(), kn.data(), o_head.data(), readout.data());
                            }
                        }
                    }
                });
        }

        // 3. Batched Output projection
        ops::linear_quant_bf16_out(
            out,
            mdspan2d<const bf16>(y_bf16.data(), total_seq, val_dim),
            w_.out_proj, nullptr, planner, pool);
    }

    const DeltaNetWeights& weights() const noexcept { return w_; }

private:
    std::size_t num_k_heads_ = 0;
    std::size_t num_v_heads_ = 0;
    std::size_t k_dim_       = 0;
    std::size_t v_dim_       = 0;
    std::size_t conv_kernel_ = 4;
    float       rms_eps_     = 1e-6f;
    DeltaNetWeights w_;
};

} // namespace drex
