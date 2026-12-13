#pragma once

#include "drex/core/quant_weights.hpp"
#include "drex/core/status.hpp"
#include "drex/core/types.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace drex::hal {

// ============================================================================
// ResidentLayerDesc / ResidentModelDesc / IResidentTransformer
//
// Zero-host-sync GPU-resident execution contract for full or prefix-tiered
// transformers (`gpu_layers` of L layers + optional `lm_head`).
// Eliminates per-op CPU<->GPU copies and host synchronization barriers.
// ============================================================================
struct ResidentLayerDesc {
    const bf16* in_norm_w          = nullptr;
    const bf16* post_norm_w        = nullptr;
    float       norm_eps           = 1e-6f;
    bool        norm_zero_centered = false;

    QuantLinearWeight wq;
    QuantLinearWeight wk;
    QuantLinearWeight wv;
    QuantLinearWeight wo;
    const float* bq = nullptr;
    const float* bk = nullptr;
    const float* bv = nullptr;

    const bf16* q_norm_w = nullptr;
    const bf16* k_norm_w = nullptr;

    QuantLinearWeight w_gate;
    QuantLinearWeight w_up;
    QuantLinearWeight w_down;
};

struct ResidentModelDesc {
    std::size_t hidden_size     = 0;
    std::size_t intermediate_size = 0;
    std::size_t vocab_size      = 0;
    std::size_t num_heads       = 0;
    std::size_t num_kv_heads    = 0;
    std::size_t head_dim        = 0;
    std::size_t rotary_dim      = 0;
    std::size_t max_seq_len     = 0;
    std::size_t max_batch_size  = 1;

    const float* cos_table      = nullptr; // [max_seq_len, rotary_dim / 2]
    const float* sin_table      = nullptr; // [max_seq_len, rotary_dim / 2]

    std::vector<ResidentLayerDesc> layers;

    bool              has_lm_head              = false;
    const bf16*       final_norm_w             = nullptr;
    float             final_norm_eps           = 1e-6f;
    bool              final_norm_zero_centered = false;
    QuantLinearWeight lm_head_w;
};

class IResidentTransformer {
public:
    virtual ~IResidentTransformer() = default;

    virtual std::size_t num_resident_layers() const noexcept = 0;
    virtual bool        has_lm_head() const noexcept = 0;
    virtual bool        graph_enabled() const noexcept = 0;
    virtual void        reset() noexcept = 0;
    virtual void        rewind(std::size_t new_seq_len, std::size_t batch_idx = 0) noexcept = 0;
    virtual Status      ensure_batch_capacity(std::size_t batch_size) = 0;

    // Full-model greedy forward (requires has_lm_head() == true)
    virtual Result<std::size_t> forward_greedy(
        const bf16* hidden_in,
        std::size_t seq_len,
        std::size_t past_len,
        std::uint64_t& out_linear_ops,
        std::uint64_t& out_linear_rows) = 0;

    virtual Result<std::vector<std::size_t>> forward_batch_greedy(
        const bf16* hidden_in,
        std::span<const std::size_t> seq_lens,
        std::span<const std::size_t> past_lens,
        std::uint64_t& out_linear_ops,
        std::uint64_t& out_linear_rows) = 0;

    // Full-model logits forward (B sequences packed in hidden_in, outputs [B, vocab_size] FP32)
    virtual Status forward_logits(
        const bf16* hidden_in,
        std::span<const std::size_t> seq_lens,
        std::span<const std::size_t> past_lens,
        float* logits_out,
        std::uint64_t& out_linear_ops,
        std::uint64_t& out_linear_rows) = 0;

    // Partial-layers forward (layers 0 .. num_resident_layers()-1, e.g. TieredGpuNpuCpu)
    virtual Status forward_layers(
        const bf16* hidden_in,
        bf16* hidden_out,
        std::span<const std::size_t> seq_lens,
        std::span<const std::size_t> past_lens,
        std::uint64_t& out_linear_ops,
        std::uint64_t& out_linear_rows) = 0;
};

} // namespace drex::hal
