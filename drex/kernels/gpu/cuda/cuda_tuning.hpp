#pragma once

#include <algorithm>
#include <array>
#include <span>
#include <utility>
#include <vector>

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
    std::vector<std::pair<double, int>> times{}; // of every choice that ran
    bool leads(double us, int choice) {
        if (!(us < 1e12)) return false;
        times.emplace_back(us, choice);
        const double adjusted = choice == incumbent ? us * 0.995 : us;
        if (adjusted >= score) return false;
        score = adjusted;
        return true;
    }
    // The choices close to the fastest one, best first. One short timing each cannot tell them apart: the clock of a GPU moves by more.
    std::vector<int> finalists(std::size_t most, double within) {
        std::sort(times.begin(), times.end());
        std::vector<int> out;
        for (const auto& [us, choice] : times)
            if (out.size() < most && us <= within * times.front().first) out.push_back(choice);
        return out;
    }
};

} // namespace drex::hal::cuda_tuning
