#pragma once

#include "drex/kernels/cpu/kernels.hpp"
#include "drex/common/parallel.hpp"
#include "drex/planner/planner.hpp"
#include "drex/common/types.hpp"

namespace drex {

class RMSNorm {
public:
    RMSNorm() = default;
    RMSNorm(mdspan1d<const bf16> weight, float eps, bool zero_centered = false) noexcept
        : weight_(weight), eps_(eps), zero_centered_(zero_centered) {}

    void forward(mdspan2d<const bf16> x, mdspan2d<bf16> out,
                 const RuntimePlanner& planner, ThreadPool& pool) const noexcept {
        const std::size_t M = x.extent(0);
        const std::size_t D = x.extent(1);
        std::span<const bf16> gamma(weight_.data_handle(), weight_.extent(0));
        if (M == 1) {
            ops::rms_norm_row_bf16(std::span<const bf16>(x.data_handle(), D), gamma,
                                   std::span<bf16>(out.data_handle(), D), eps_, zero_centered_);
            return;
        }
        const OpPlan plan = planner.plan_elementwise(M, D);
        pool.parallel_for(M, 1, plan.num_threads, [&](std::size_t r0, std::size_t r1, std::size_t) {
            for (std::size_t r = r0; r < r1; ++r) {
                ops::rms_norm_row_bf16(row_span(x, r), gamma, row_span(out, r), eps_, zero_centered_);
            }
        });
    }

    // Fused: residual += delta; norm_out = rms_norm(residual) * weight
    void forward_fused_residual(mdspan2d<bf16> residual, mdspan2d<const bf16> delta,
                                mdspan2d<bf16> norm_out,
                                const RuntimePlanner& planner, ThreadPool& pool) const noexcept {
        const std::size_t M = residual.extent(0);
        const std::size_t D = residual.extent(1);
        std::span<const bf16> gamma(weight_.data_handle(), weight_.extent(0));
        if (M == 1) {
            ops::fused_residual_rms_norm_row_bf16(
                std::span<bf16>(residual.data_handle(), D),
                std::span<const bf16>(delta.data_handle(), D),
                gamma,
                std::span<bf16>(norm_out.data_handle(), D),
                eps_, zero_centered_);
            return;
        }
        const OpPlan plan = planner.plan_elementwise(M, D);
        pool.parallel_for(M, 1, plan.num_threads, [&](std::size_t r0, std::size_t r1, std::size_t) {
            for (std::size_t r = r0; r < r1; ++r) {
                ops::fused_residual_rms_norm_row_bf16(
                    row_span(residual, r), row_span(delta, r), gamma, row_span(norm_out, r), eps_, zero_centered_);
            }
        });
    }

    void apply_in_place(std::span<bf16> row) const noexcept {
        std::span<const bf16> gamma(weight_.data_handle(), weight_.extent(0));
        ops::rms_norm_row_bf16(std::span<const bf16>(row.data(), row.size()), gamma, row, eps_, zero_centered_);
    }

    bool valid() const noexcept { return weight_.data_handle() != nullptr; }
    const bf16* weight_ptr() const noexcept { return weight_.data_handle(); }
    float eps() const noexcept { return eps_; }
    bool zero_centered() const noexcept { return zero_centered_; }

private:
    mdspan1d<const bf16> weight_;
    float eps_ = 1e-6f;
    bool zero_centered_ = false;
};

} // namespace drex
