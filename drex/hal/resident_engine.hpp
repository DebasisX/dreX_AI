#pragma once

#include "drex/hal/kernel_search.hpp"

#include "drex/models/layers/kv_cache.hpp"
#include "drex/kernels/cpu/quant_weights.hpp"
#include "drex/common/status.hpp"
#include "drex/common/types.hpp"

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

    // Extended per-layer flags (Qwen3.5 gated attention, Gemma 2/3 GeGLU / SWA / SoftCap / 4-norm sandwich)
    bool        has_output_gate     = false;
    bool        use_geglu           = false;
    std::size_t sliding_window      = 0;
    float       attn_logit_softcap  = 0.0f;
    float       attn_scale_override = 0.0f;
    const bf16* pre_ffn_norm_w      = nullptr;
    const bf16* post_ffn_norm_w     = nullptr;
};

struct ResidentModelDesc {
    std::shared_ptr<strategy::KernelSearch> kernel_search;
    std::size_t hidden_size     = 0;
    std::size_t intermediate_size = 0;
    std::size_t vocab_size      = 0;
    std::size_t num_heads       = 0;
    std::size_t num_kv_heads    = 0;
    std::size_t head_dim        = 0;
    std::size_t rotary_dim      = 0;
    std::size_t max_seq_len     = 0;
    std::size_t max_batch_size  = 1;
    KvCacheDtype kv_dtype       = KvCacheDtype::BF16;
    bool        rope_interleaved = false;

    const float* cos_table       = nullptr; // [max_seq_len, rotary_dim / 2]
    const float* sin_table       = nullptr; // [max_seq_len, rotary_dim / 2]
    const float* cos_table_local = nullptr; // Optional Gemma 3 sliding-window local RoPE
    const float* sin_table_local = nullptr;

    std::vector<ResidentLayerDesc> layers;

    bool              has_lm_head              = false;
    bool              embed_tied_with_lm_head  = false;
    float             embed_scale              = 1.0f;
    const bf16*       final_norm_w             = nullptr;
    float             final_norm_eps           = 1e-6f;
    bool              final_norm_zero_centered = false;
    float             final_logit_softcap      = 0.0f;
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

    // Optional zero-copy GPU embedding lookup + greedy forward (avoids CPU gather + H2D hidden copy)
    virtual bool supports_gpu_embedding() const noexcept { return false; }

    virtual Result<std::size_t> forward_tokens_greedy(
        std::span<const std::size_t> tokens,
        std::size_t past_len,
        std::uint64_t& out_linear_ops,
        std::uint64_t& out_linear_rows)
    {
        (void)tokens; (void)past_len; (void)out_linear_ops; (void)out_linear_rows;
        return fail(ErrorCode::UnsupportedDtype, "Backend does not implement GPU embedding lookup");
    }

    virtual Result<std::vector<std::size_t>> forward_batch_greedy(
        const bf16* hidden_in,
        std::span<const std::size_t> seq_lens,
        std::span<const std::size_t> past_lens,
        std::uint64_t& out_linear_ops,
        std::uint64_t& out_linear_rows) = 0;

    // Speculative decode verification verification (seq_len candidate tokens, returns seq_len greedy tokens)
    virtual Result<std::vector<std::size_t>> forward_verify_greedy(
        const bf16* hidden_in,
        std::size_t seq_len,
        std::size_t past_len,
        std::uint64_t& out_linear_ops,
        std::uint64_t& out_linear_rows)
    {
        (void)hidden_in; (void)seq_len; (void)past_len;
        (void)out_linear_ops; (void)out_linear_rows;
        return fail(ErrorCode::UnsupportedDtype, "Backend does not implement resident forward_verify_greedy");
    }

    // Optional GPU PagedAttention KV Pool (zero-fragmentation continuous batching)
    virtual bool supports_paged_kv() const noexcept { return false; }

    virtual Status init_paged_kv(std::size_t num_physical_blocks, std::size_t block_size) {
        (void)num_physical_blocks; (void)block_size;
        return fail(ErrorCode::UnsupportedDtype, "Backend does not implement GPU paged KV pool");
    }

    virtual Status copy_paged_block(std::uint32_t src_block, std::uint32_t dst_block) {
        (void)src_block; (void)dst_block;
        return fail(ErrorCode::UnsupportedDtype, "Backend does not implement GPU paged block copy");
    }

    virtual Result<std::vector<std::size_t>> forward_paged_greedy(
        const bf16* hidden_in,
        std::span<const std::size_t> seq_lens,
        std::span<const std::size_t> past_lens,
        std::span<const std::uint32_t> block_tables,
        std::size_t max_blocks_per_seq,
        std::uint64_t& out_linear_ops,
        std::uint64_t& out_linear_rows)
    {
        (void)hidden_in; (void)seq_lens; (void)past_lens;
        (void)block_tables; (void)max_blocks_per_seq;
        (void)out_linear_ops; (void)out_linear_rows;
        return fail(ErrorCode::UnsupportedDtype, "Backend does not implement GPU resident PagedAttention");
    }

    // ---- Serving ----
    // Every running sequence owns one contiguous cache (a slot), so a batch runs on the same tuned kernels and recorded command
    // lists as a single request. The caller keeps track of how many tokens each slot holds.
    struct SlotStep {
        std::span<const std::size_t> tokens;              // of all sequences of the step, one after the other
        const bf16*                  hidden = nullptr;    // their embeddings [tokens, hidden_size]; not read if supports_gpu_embedding()
        std::span<const std::size_t> slots, seq_lens, past_lens; // one entry per sequence, each slot at most once
        std::span<const std::size_t> out_rows;            // rows of `tokens`, ascending, that produce a token
        bool                         want_logits = false; // for sampling
    };
    struct SlotOutput {
        std::vector<std::size_t> best;                    // most likely token of every entry of out_rows
        const float*             logits = nullptr;        // [out_rows, vocab_size], valid until the next call; only if asked for
    };
    // Makes room for up to `wanted` slots and prepares the kernels for them. Slots that existed before may lose their contents.
    // Returns the number of slots, 0 = not supported or not enough memory for a useful number.
    virtual std::size_t reserve_slots(std::size_t wanted) { (void)wanted; return 0; }
    virtual Status copy_slot(std::size_t from, std::size_t to, std::size_t tokens) {
        (void)from; (void)to; (void)tokens;
        return fail(ErrorCode::UnsupportedDtype, "Backend has no serving slots");
    }
    virtual Result<SlotOutput> forward_slots(const SlotStep& step, std::uint64_t& out_linear_ops, std::uint64_t& out_linear_rows) {
        (void)step; (void)out_linear_ops; (void)out_linear_rows;
        return fail(ErrorCode::UnsupportedDtype, "Backend has no serving slots");
    }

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

    // Optional host <-> device KV cache synchronization for phase-aware hybrid execution
    // (e.g. GpuPrefillCpuDecode: GPU prefills prompt tokens and lazily exports KV to CPU decode)
    virtual bool supports_kv_sync() const noexcept { return false; }

    virtual Status export_kv_to_host(
        KVCache& /*dst*/,
        std::size_t /*seq_begin*/,
        std::size_t /*seq_count*/,
        std::size_t /*batch_idx*/ = 0)
    {
        return fail(ErrorCode::UnsupportedDtype, "Backend does not support host KV cache export");
    }

    virtual Status import_kv_from_host(
        const KVCache& /*src*/,
        std::size_t /*seq_begin*/,
        std::size_t /*seq_count*/,
        std::size_t /*batch_idx*/ = 0)
    {
        return fail(ErrorCode::UnsupportedDtype, "Backend does not support host KV cache import");
    }
};

} // namespace drex::hal
