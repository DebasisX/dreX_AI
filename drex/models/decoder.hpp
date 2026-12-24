#pragma once

#include "drex/models/layers/embedding.hpp"
#include "drex/models/layers/gated_deltanet.hpp"
#include "drex/models/layers/gqa_attention.hpp"
#include "drex/models/layers/kv_cache.hpp"
#include "drex/models/layers/lm_head.hpp"
#include "drex/models/layers/mla_attention.hpp"
#include "drex/models/model_config.hpp"
#include "drex/models/layers/moe_ffn.hpp"
#include "drex/models/layers/rms_norm.hpp"
#include "drex/models/layers/rope.hpp"
#include "drex/models/layers/swiglu_ffn.hpp"
#include "drex/models/layers/vision_encoder.hpp"
#include "drex/planner/hetero_planner.hpp"
#include "drex/hal/resident_engine.hpp"
#include "drex/loader/gguf.hpp"
#include "drex/models/model_base.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <random>
#include <span>
#include <unordered_map>
#include <vector>

namespace drex {

struct QwenLayer {
    LayerAttnType attn_type = LayerAttnType::FullAttention;
    std::size_t   kv_layer_idx  = 0; // Index into KVCache (only for FullAttention layers -> saves 75% KV RAM on Qwen3.5+!)
    std::size_t   dn_layer_idx  = 0; // Index into DeltaNet states (only for LinearAttention layers)
    std::size_t   mla_layer_idx = 0; // Index into MlaCache (only for MlaAttention layers)

    RMSNorm input_norm;
    GqaAttention  full_attn;
    GatedDeltaNet linear_attn;
    MlaAttention  mla_attn;

    RMSNorm post_attn_norm;
    RMSNorm pre_ffn_norm;   // Optional Gemma 2/3 pre-feedforward RMSNorm
    RMSNorm post_ffn_norm;  // Optional Gemma 2/3 post-feedforward RMSNorm
    bool is_moe = false;
    SwigluFfn dense_ffn;
    MoeFfn    moe_ffn;
};

// ============================================================================
// Unified All-Qwen Transformer Model (Zero-Copy Safetensors & GGUF!)
// Supports:
//   - Qwen2 / Qwen2.5 (0.5B .. 72B, BF16 / F16 / FP8 / INT8 / GGUF Q4_0, Q4_K, Q6_K, Q8_0)
//   - Qwen2-VL / Qwen2.5-VL (VisionEncoder + PatchMerger + 3D M-RoPE)
//   - Qwen3 / Qwen3-MoE / Qwen3-VL (0.6B .. 235B, QK-Norm, Sparse MoE)
//   - Qwen3.5 / Qwen3.5-MoE / Qwen3.6 / Qwen3.8 (0.6B .. 397B, Hybrid 3:1
//     Gated DeltaNet + Gated Full Attention, zero-centered RMSNorm, MoE + Shared Expert, VL)
// ============================================================================
class Qwen2Model final : public IModel {
public:
    static Result<std::unique_ptr<Qwen2Model>> create(
        const ModelConfig& cfg,
        SafetensorsArchive&& archive,
        std::size_t max_seq_len,
        WeightFormat runtime_quant = WeightFormat::Empty,
        ThreadPool* quant_pool = nullptr,
        bool pack_b = cfg::kPackB,
        std::size_t max_batch_size = cfg::kDefaultBatchSize);

    static Result<std::unique_ptr<Qwen2Model>> create_from_gguf(
        const ModelConfig& cfg,
        GgufArchive&& archive,
        std::size_t max_seq_len,
        bool pack_b = cfg::kPackB,
        std::size_t max_batch_size = cfg::kDefaultBatchSize,
        ThreadPool* quant_pool = nullptr,
        WeightFormat runtime_quant = WeightFormat::Empty);

    const ModelConfig& config() const noexcept override { return cfg_; }

    Result<std::size_t> prefill(
        std::span<const std::size_t> tokens,
        const SamplingParams& sampling,
        const RuntimePlanner& planner,
        ThreadPool& pool) override;

    Result<std::vector<std::size_t>> prefill_batch(
        std::span<const std::span<const std::size_t>> sequences,
        const SamplingParams& sampling,
        const RuntimePlanner& planner,
        ThreadPool& pool) override;

    Result<std::size_t> prefill_multimodal(
        std::span<const std::size_t> tokens,
        mdspan2d<const bf16> image_patches,
        std::array<std::size_t, 3> grid_thw,
        const SamplingParams& sampling,
        const RuntimePlanner& planner,
        ThreadPool& pool) override;

    Result<std::size_t> decode_next(
        std::size_t token_id,
        const SamplingParams& sampling,
        const RuntimePlanner& planner,
        ThreadPool& pool) override;

    Result<std::vector<std::size_t>> decode_batch(
        std::span<const std::size_t> tokens,
        const SamplingParams& sampling,
        const RuntimePlanner& planner,
        ThreadPool& pool) override;

    Result<aligned_vector<float>> forward_logits(
        std::span<const std::size_t> tokens,
        const RuntimePlanner& planner,
        ThreadPool& pool) override;

    bool supports_speculative() const noexcept override { return dn_states_.empty() && num_mla_layers_ == 0; }

    void rewind(std::size_t new_seq_len) noexcept override {
        kv_cache_.rewind(new_seq_len);
        mla_cache_.rewind(new_seq_len);
        if (resident_) resident_->rewind(new_seq_len);
        gpu_kv_len_ = std::min(gpu_kv_len_, new_seq_len);
        cpu_kv_len_ = std::min(cpu_kv_len_, new_seq_len);
    }

    void  track_confidence(bool on) override { track_confidence_ = on; confidence_ = -1.0f; }
    float confidence() const noexcept override { return confidence_; }

    Result<std::vector<std::size_t>> forward_verify_batch(
        std::span<const std::size_t> batch_tokens,
        const SamplingParams& sampling,
        const RuntimePlanner& planner,
        ThreadPool& pool) override;

    Result<aligned_vector<bf16>> encode_hidden_states(
        std::span<const std::size_t> tokens,
        mdspan2d<const bf16> image_patches,
        std::array<std::size_t, 3> grid_thw,
        const RuntimePlanner& planner,
        ThreadPool& pool) override;

    void reset() noexcept override;
    strategy::ModelWorkload describe_workload() const override;
    void set_strategy(const strategy::StrategyPlan* plan) override;
    void kernels_changed(const RuntimePlanner& planner) override { if (cpu_decode_planner_) make_cpu_planner(planner); }
    strategy::StrategyPlan resolve_plan(const RuntimePlanner& planner) override;
    strategy::Placement executed_placement() const noexcept override { return executed_; }
    std::string fallback_reason() const override { return fallback_reason_; }
    void for_each_weight(const std::function<void(const QuantLinearWeight&, std::size_t, WeightUse)>& fn) const override;
    bool maps_file(const std::uint8_t* p, std::size_t bytes) const noexcept override { return archive_.maps(p, bytes) || gguf_archive_.maps(p, bytes); }
    double time_operator(const strategy::OperatorShape& op, std::size_t first, std::size_t instances,
                         const RuntimePlanner& planner, ThreadPool& pool, std::size_t batch = 1) override;

    HeadScreen* head_screen(ThreadPool& pool) override {
        if (!head_screen_) head_screen_ = HeadScreen::build(lm_head_.weight(), pool);
        return head_screen_.get();
    }
    void release_head_screen() noexcept override { head_screen_.reset(); }

    void invalidate_placement() noexcept override {
        resident_.reset();
        resident_key_.reset();
        resident_active_ = false;
        cpu_decode_planner_.reset();
        fallback_reason_.clear();
        resident_attempted_ = false;
        gpu_paged_kv_ready_ = false;
        paged_kv_on_gpu_    = false;
        device_slots_       = 0;
        cpu_kv_only_seq_    = false;
        gpu_kv_len_         = 0;
        cpu_kv_len_         = 0;
        paged_recent_tokens_.clear();
        paged_generated_tokens_.clear();
        paged_rng_.clear();
        placement_ = hal::ModelPlacementPlan{};
    }
    void set_kv_dtype(KvCacheDtype dt) override {
        if (kv_cache_.dtype() == dt) return;
        kv_cache_.set_dtype(dt);
        invalidate_placement();
    }
    KvCacheDtype kv_dtype() const noexcept override { return kv_cache_.dtype(); }
    bool supports_paged_attention() const noexcept override { return dn_states_.empty() && num_mla_layers_ == 0; }

    std::size_t prompt_class(std::size_t prompt_tokens, const RuntimePlanner& planner) const override;
    bool paged_batch_is_greedy_only() const noexcept override { return paged_kv_on_gpu_; }
    std::size_t reserve_slots(std::size_t wanted, const RuntimePlanner& planner) override;
    std::size_t reserved_slots() const noexcept override { return device_slots_; }
    Status copy_slot(std::size_t from, std::size_t to, std::size_t tokens) override;
    Result<std::vector<std::size_t>> forward_paged_batch(
        std::span<const std::size_t> tokens_packed,
        std::span<const std::size_t> seq_lens,
        std::span<const std::size_t> past_lens,
        std::span<const std::uint32_t> block_tables,
        std::size_t max_blocks_per_seq,
        PagedKVCache& paged_kv,
        std::span<const SamplingParams> sampling,
        std::span<ServedSequence* const> sequences,
        const RuntimePlanner& planner,
        ThreadPool& pool) override;
    bool is_eos(std::size_t token_id) const noexcept override {
        return cfg_.eos_token_ids.contains(token_id);
    }
    std::size_t kv_seq_len() const noexcept override { return kv_cache_.seq_len(); }
    std::size_t batch_size() const noexcept override { return kv_cache_.batch_size(); }
    std::string placement_summary(const RuntimePlanner* planner = nullptr) const override;

private:
    Qwen2Model() = default;

    struct ResidentKey {
        hal::BackendKind kind   = hal::BackendKind::CPU;
        std::uint32_t    index  = 0;
        std::size_t      layers = 0;
        bool             lm_head = false;
        // A resident with an LM head also serves plans that do not use it
        bool serves(const ResidentKey& need) const noexcept {
            return kind == need.kind && index == need.index && layers == need.layers && (lm_head || !need.lm_head);
        }
    };

    bool ensure_resident_ready(const RuntimePlanner& planner);
    bool activate_resident(const RuntimePlanner& planner);
    // Planner for this forward: a CPU-only strategy must not reach the per-operator accelerator hooks
    const RuntimePlanner& route(const RuntimePlanner& planner);
    void make_cpu_planner(const RuntimePlanner& planner);
    Status check_kv() const;
    void sync_gpu_kv_to_cpu(std::size_t batch_idx = 0);
    void run_layers(std::size_t seq_len, const RuntimePlanner& planner, ThreadPool& pool,
                    std::span<const std::array<std::size_t, 3>> pos3d = {}, bool single_token_bits = false);
    // `single_token_bits`: the rows must come out as if computed one by one (speculative checks), not as fast as a prompt
    void run_layers_batch(std::span<const std::size_t> seq_lens, const RuntimePlanner& planner,
                          ThreadPool& pool, std::span<const std::array<std::size_t, 3>> pos3d = {}, bool single_token_bits = false);
    void ensure_hidden_scratch(std::size_t seq_len);
    void ensure_batch_capacity(std::size_t batch_size);
    void record_recent_token(std::size_t slot, std::size_t tok);
    // Called once the prompt tokens of `slot` are recorded: tokens recorded after this are output tokens.
    void mark_prompt_end(std::size_t slot);
    // Output tokens of `slot` still in the recent window (what presence/frequency penalties count).
    std::span<const std::size_t> generated_recent(std::size_t slot) const noexcept;
    void maybe_scale_embeddings(std::size_t num_tokens) noexcept;
    void apply_final_softcap(std::span<float> logits) const noexcept;

    ModelConfig cfg_;
    SafetensorsArchive archive_;      // Keeps safetensors mmap pages alive!
    GgufArchive        gguf_archive_; // Keeps GGUF mmap pages alive!
    std::vector<aligned_vector<bf16>>  aux_bf16_; // Tiny 1D converted GGUF F32/F16 norms
    std::vector<aligned_vector<float>> aux_f32_;  // Tiny 1D converted GGUF BF16/F16 biases
    std::vector<numa::NumaBuffer<std::uint8_t>> quant_arena_; // Optional NUMA-sharded converted/packed weights

    TokenEmbedding  embedding_;
    VisionEncoder   vision_;
    std::vector<QwenLayer> layers_;
    RMSNorm         final_norm_;
    LmHead          lm_head_;
    static constexpr std::size_t kHiddenRing = 8;
    aligned_vector<bf16> hidden_ring_;     // final hidden states of the last tokens, for timing the LM head on real input
    std::size_t          hidden_seen_ = 0;
    std::unique_ptr<HeadScreen> head_screen_; // only while a strategy or the tuner uses it
    RotaryEmbedding rope_;
    std::optional<RotaryEmbedding> rope_local_; // Optional Gemma 3 local sliding-window RoPE
    KVCache         kv_cache_;
    std::size_t     num_dn_layers_ = 0;
    std::vector<DeltaNetState> dn_states_; // [batch_idx * num_dn_layers_ + dn_layer_idx]
    std::size_t     num_mla_layers_ = 0;
    MlaCache        mla_cache_;

    // Shared reusable activation scratch buffers
    aligned_vector<bf16> hidden_;
    aligned_vector<bf16> norm_buf_;
    aligned_vector<bf16> delta_buf_;
    GqaScratch gqa_scratch_;
    FfnScratch ffn_scratch_;
    aligned_vector<float> logits_scratch_;
    std::mt19937_64 rng_{42};
    std::vector<std::vector<std::size_t>> recent_tokens_;
    bool  track_confidence_ = false;
    float confidence_       = -1.0f;
    std::size_t pick_token(const SamplingParams& sampling, const RuntimePlanner& planner, ThreadPool& pool); // from norm_buf_, slot 0
    std::unordered_map<std::uint32_t, std::vector<std::size_t>> paged_recent_tokens_;
    std::vector<std::size_t> recent_gen_start_;  // per slot: index in recent_tokens_[slot] where output begins
    std::unordered_map<std::uint32_t, std::vector<std::size_t>> paged_generated_tokens_;
    // Each paged sequence draws from its own generator, so its output does not depend on the rest of the batch
    std::unordered_map<std::uint32_t, std::mt19937_64> paged_rng_;

    std::vector<std::vector<std::uint16_t>>    device_weights_;                // decoded for the device, see hal::resident_format_decoded
    std::unique_ptr<hal::IResidentTransformer> resident_;
    std::unique_ptr<RuntimePlanner>            cpu_decode_planner_;
    std::uint64_t                              cpu_decode_rows_ = 0;
    std::uint64_t                              cpu_decode_ops_ = 0;
    hal::ModelPlacementPlan                    placement_;
    bool                                       resident_attempted_ = false;
    bool                                       gpu_paged_kv_ready_ = false;
    bool                                       paged_kv_on_gpu_    = false;
    std::size_t                                device_slots_       = 0;     // sequences served from device memory, see reserve_slots()
    bool                                       cpu_kv_only_seq_    = false;
    std::size_t                                gpu_kv_len_         = 0;
    std::size_t                                cpu_kv_len_         = 0;

    std::optional<strategy::StrategyPlan>      strategy_;          // fixed plan; empty = automatic placement
    std::optional<ResidentKey>                 resident_key_;      // what resident_ was built as
    bool                                       resident_active_ = false; // resident_ serves the current plan
    std::string                                fallback_reason_;   // why the plan is not running as requested
    strategy::Placement                        executed_ = strategy::Placement::CpuOnly;
    bool                                       kv_lost_  = false;  // device KV unreachable mid-sequence
};

using QwenModel = Qwen2Model;

} // namespace drex
