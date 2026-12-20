#pragma once

#include <array>
#include <span>

namespace drex::hal::cuda_tuning {

// This is the cuBLAS ABI value for CUBLAS_GEMM_DEFAULT_TENSOR_OP.
inline constexpr int default_tensor_op = 99;
inline constexpr std::array direct = {default_tensor_op, 100, 101, 102, 103, 104, 105, 106, 107,
                                     108, 109, 110, 111, 112, 113, 114, 115};
inline constexpr std::array dequant = {default_tensor_op, 100, 102, 105, 107, 110, 114};

// Large quantized projections can favor a non-default algorithm even
// when cuBLASLt already returned a viable plan.
inline constexpr std::span<const int> algorithms(bool bf16) noexcept {
    if (bf16) return direct;
    return dequant;
}
inline constexpr int lt_limit(bool bf16) noexcept { return bf16 ? 32 : 10; }

// Re-time incumbents in deep mode. Break near ties in their favor,
// never crediting an unavailable variant or a failed launch.
struct KernelRace {
    int incumbent;
    double score = 1e12;
    bool leads(double us, int choice) {
        if (!(us < 1e12)) return false;
        const double adjusted = choice == incumbent ? us * 0.995 : us;
        if (adjusted >= score) return false;
        score = adjusted;
        return true;
    }
};

} // namespace drex::hal::cuda_tuning
