#pragma once

#include "drex/kernels/cpu/quant_weights.hpp"
#include "drex/common/types.hpp"

#include <cstddef>
#include <span>

namespace drex {

// Zero-copy token embedding table backed directly by mmap'd BF16 or quantized GGUF/Safetensors!
class TokenEmbedding {
public:
    TokenEmbedding() = default;
    explicit TokenEmbedding(mdspan2d<const bf16> table) noexcept
        : quant_(QuantLinearWeight::from_bf16(table)) {}
    explicit TokenEmbedding(QuantLinearWeight quant) noexcept
        : quant_(quant) {}

    void lookup(std::span<const std::size_t> token_ids, mdspan2d<bf16> out) const noexcept {
        if (!quant_.valid() || quant_.rows == 0 || quant_.cols == 0) return;
        const std::size_t hidden = quant_.cols;
        const std::size_t vocab  = quant_.rows;
        for (std::size_t i = 0; i < token_ids.size(); ++i) {
            std::size_t tid = token_ids[i] < vocab ? token_ids[i] : 0;
            ops::dequantize_row_to_bf16(quant_, tid, out.data_handle() + i * hidden);
        }
    }

    void lookup_single(std::size_t token_id, std::span<bf16> out) const noexcept {
        if (!quant_.valid() || quant_.rows == 0 || quant_.cols == 0) return;
        const std::size_t tid = token_id < quant_.rows ? token_id : 0;
        ops::dequantize_row_to_bf16(quant_, tid, out.data());
    }

    const QuantLinearWeight& weight() const noexcept { return quant_; }

    mdspan2d<const bf16> table() const noexcept {
        if (quant_.is_pure_bf16()) {
            return mdspan2d<const bf16>(reinterpret_cast<const bf16*>(quant_.ptr), quant_.rows, quant_.cols);
        }
        return mdspan2d<const bf16>{};
    }

private:
    QuantLinearWeight quant_;
};

} // namespace drex
