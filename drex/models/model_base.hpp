#pragma once

#include "drex/hal/kernel_search.hpp"

#include "drex/models/layers/kv_cache.hpp"
#include "drex/models/layers/lm_head.hpp"
#include "drex/models/model_config.hpp"
#include "drex/common/parallel.hpp"
#include "drex/planner/planner.hpp"
#include "drex/common/status.hpp"
#include "drex/tuner/strategy.hpp"
#include "drex/profiler/workload.hpp"
#include "drex/loader/gguf.hpp"
#include "drex/loader/safetensors.hpp"
#include "drex/execution/paged_kv_cache.hpp"

#include <cstddef>
#include <functional>
#include <algorithm>
#include <random>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace drex {

// ============================================================================
// Generic Model Interface (extendable to Llama, Mistral, Gemma, Qwen3, etc.)
// ============================================================================
// What a model needs to know about one served sequence besides its KV blocks. The scheduler owns it.
struct ServedSequence {
    std::size_t prompt_rows = 0;           // length of the whole prompt while a step computes a part of it; 0 = decode step
    bool        wants_token = true;        // false: more of the prompt follows, so nothing is sampled
    std::vector<std::size_t> recent;       // last tokens of prompt and output (repeat penalty)
    std::vector<std::size_t> output;       // last tokens of the output (presence and frequency penalties)
    std::mt19937_64          rng;
    std::size_t              guesses = 0;  // decode step: this many of the tokens fed after the first are guesses
    std::vector<std::size_t> tokens;       // out, with guesses: the tokens produced, up to the first that differs from its guess
    std::size_t              slot = 0;     // where it lives on the device (IModel::reserve_slots)

    static constexpr std::size_t kRecent = 256, kOutput = 512;
    void start(std::span<const std::size_t> prompt, std::uint64_t seed) {
        recent.assign(prompt.end() - static_cast<std::ptrdiff_t>(std::min(prompt.size(), kRecent)), prompt.end());
        output.clear();
        rng.seed(seed);
    }
    void produced(std::size_t token) {
        const auto keep = [token](std::vector<std::size_t>& v, std::size_t n) {
            v.push_back(token);
            if (v.size() > n) v.erase(v.begin(), v.end() - static_cast<std::ptrdiff_t>(n));
        };
        keep(recent, kRecent);
        keep(output, kOutput);
    }
};

enum class WeightUse : std::uint8_t { Multiply, Lookup };

class IModel {
public:
    std::shared_ptr<strategy::KernelSearch> kernel_search = std::make_shared<strategy::KernelSearch>();

    virtual ~IModel() = default;

    virtual const ModelConfig& config() const noexcept = 0;

    // Prefill prompt tokens -> returns next predicted token ID
    virtual Result<std::size_t> prefill(
        std::span<const std::size_t> tokens,
        const SamplingParams& sampling,
        const RuntimePlanner& planner,
        ThreadPool& pool) = 0;

    // Multimodal Prefill (Qwen2-VL / Qwen2.5-VL / Qwen3-VL / Qwen3.5 / Qwen3.6):
    // Encodes image/video patches with ViT, splices them at `image_token_id` positions,
    // and runs 3D M-RoPE prefill!
    virtual Result<std::size_t> prefill_multimodal(
        std::span<const std::size_t> tokens,
        mdspan2d<const bf16> image_patches,
        std::array<std::size_t, 3> grid_thw,
        const SamplingParams& sampling,
        const RuntimePlanner& planner,
        ThreadPool& pool) {
        (void)image_patches; (void)grid_thw;
        return prefill(tokens, sampling, planner, pool);
    }

    // Batched Prefill across B independent sequences -> returns B next predicted token IDs
    virtual Result<std::vector<std::size_t>> prefill_batch(
        std::span<const std::span<const std::size_t>> sequences,
        const SamplingParams& sampling,
        const RuntimePlanner& planner,
        ThreadPool& pool)
    {
        if (sequences.empty()) return std::vector<std::size_t>{};
        if (sequences.size() == 1) {
            auto r = prefill(sequences[0], sampling, planner, pool);
            if (!r) return std::unexpected(r.error());
            return std::vector<std::size_t>{*r};
        }
        return fail(ErrorCode::UnsupportedModel, "prefill_batch not implemented for this model");
    }

    // Batched Decode across B active sequences -> returns B next predicted token IDs
    virtual Result<std::vector<std::size_t>> decode_batch(
        std::span<const std::size_t> tokens,
        const SamplingParams& sampling,
        const RuntimePlanner& planner,
        ThreadPool& pool)
    {
        if (tokens.empty()) return std::vector<std::size_t>{};
        if (tokens.size() == 1) {
            auto r = decode_next(tokens[0], sampling, planner, pool);
            if (!r) return std::unexpected(r.error());
            return std::vector<std::size_t>{*r};
        }
        return fail(ErrorCode::UnsupportedModel, "decode_batch not implemented for this model");
    }

    // Decode 1 token -> returns next predicted token ID
    virtual Result<std::size_t> decode_next(
        std::size_t token_id,
        const SamplingParams& sampling,
        const RuntimePlanner& planner,
        ThreadPool& pool) = 0;

    // Compute raw FP32 logits for the last token of `tokens`
    virtual Result<aligned_vector<float>> forward_logits(
        std::span<const std::size_t> tokens,
        const RuntimePlanner& planner,
        ThreadPool& pool) = 0;

    // Speculative decoding: feeds `batch_tokens` = [current token, guesses...] in one pass and returns the tokens that decode_next()
    // would have produced one after the other, up to and including the first that differs from its guess. Penalties and random
    // numbers follow the same tokens. The cache then holds all fed tokens: the caller rewinds it by the wrong ones.
    virtual bool supports_speculative() const noexcept { return false; }

    virtual void rewind(std::size_t new_seq_len) noexcept { (void)new_seq_len; }
    virtual std::size_t batch_size() const noexcept { return 1; }

    virtual Result<std::vector<std::size_t>> forward_verify_batch(
        std::span<const std::size_t> batch_tokens,
        const SamplingParams& sampling,
        const RuntimePlanner& planner,
        ThreadPool& pool) {
        std::vector<std::size_t> preds;
        preds.reserve(batch_tokens.size());
        for (std::size_t j = 0; j < batch_tokens.size(); ++j) {
            auto r = decode_next(batch_tokens[j], sampling, planner, pool);
            if (!r) return std::unexpected(r.error());
            preds.push_back(*r);
            if (j + 1 < batch_tokens.size() && *r != batch_tokens[j + 1]) break;
        }
        return preds;
    }

    // For draft models: also compute how sure the model is of the token it returns (the softmax probability). -1 = unknown.
    virtual void track_confidence(bool on) { (void)on; }
    virtual float confidence() const noexcept { return -1.0f; }

    // Extract last-layer hidden states [tokens.size(), hidden_size] BF16 for multimodal conditioning
    virtual Result<aligned_vector<bf16>> encode_hidden_states(
        std::span<const std::size_t> tokens,
        mdspan2d<const bf16> image_patches,
        std::array<std::size_t, 3> grid_thw,
        const RuntimePlanner& planner,
        ThreadPool& pool) {
        (void)tokens; (void)image_patches; (void)grid_thw; (void)planner; (void)pool;
        return fail(ErrorCode::UnsupportedModel, "encode_hidden_states not implemented for this model");
    }

    virtual void reset() noexcept = 0;
    virtual void invalidate_placement() noexcept {}
    virtual void set_kv_dtype(KvCacheDtype dt) { (void)dt; }
    virtual KvCacheDtype kv_dtype() const noexcept { return KvCacheDtype::BF16; }
    virtual bool supports_paged_attention() const noexcept { return false; }

    // Serving from device memory: makes room for up to `wanted` sequences on the device of the current plan and returns how many fit.
    // 0 = not available, steps use the paged cache. From then until reset() or a new plan, forward_paged_batch keeps the keys and values
    // of every sequence in its ServedSequence::slot (without sequences: by position in the batch) and does not look at the paged cache.
    virtual std::size_t reserve_slots(std::size_t wanted, const RuntimePlanner& planner) { (void)wanted; (void)planner; return 0; }
    // Slots in use now. 0 after anything that may have changed their contents.
    virtual std::size_t reserved_slots() const noexcept { return 0; }
    virtual Status copy_slot(std::size_t from, std::size_t to, std::size_t tokens) {
        (void)from; (void)to; (void)tokens;
        return fail(ErrorCode::UnsupportedModel, "No serving slots");
    }

    // Prompts of the same class use the same kernels, so they can share a step without changing each other's bits
    virtual std::size_t prompt_class(std::size_t prompt_tokens, const RuntimePlanner& planner) const { (void)planner; return prompt_tokens >= 32 ? 1 : 0; }
    // True while the running paged sequences live on a device that can only pick tokens greedily. A request with other
    // sampling settings must then wait until they have finished.
    virtual bool paged_batch_is_greedy_only() const noexcept { return false; }

    // One step for a mixed batch of prompts and running sequences. `sampling` holds one entry per sequence, one
    // entry for all of them, or nothing (greedy). `sequences`: one per sequence, or nothing; without them the model keeps the
    // sampling state itself, by first KV block, and takes past_len 0 as the start of a new sequence.
    virtual Result<std::vector<std::size_t>> forward_paged_batch(
        std::span<const std::size_t> tokens_packed,
        std::span<const std::size_t> seq_lens,
        std::span<const std::size_t> past_lens,
        std::span<const std::uint32_t> block_tables,
        std::size_t max_blocks_per_seq,
        PagedKVCache& paged_kv,
        std::span<const SamplingParams> sampling,
        std::span<ServedSequence* const> sequences,
        const RuntimePlanner& planner,
        ThreadPool& pool)
    {
        (void)sequences;
        (void)tokens_packed; (void)seq_lens; (void)past_lens;
        (void)block_tables; (void)max_blocks_per_seq; (void)paged_kv;
        (void)sampling; (void)planner; (void)pool;
        return fail(ErrorCode::UnsupportedModel, "PagedAttention not implemented for this model");
    }

    virtual bool is_eos(std::size_t token_id) const noexcept = 0;
    virtual std::size_t kv_seq_len() const noexcept = 0;
    virtual std::string placement_summary(const RuntimePlanner* = nullptr) const { return "CPU-Only"; }

    // ---- Strategy planning (drex/tuner/strategy_manager.hpp) ----
    // Operator shapes, formats and KV needs of the loaded weights. Empty ops = not plannable.
    virtual strategy::ModelWorkload describe_workload() const { return {}; }

    // Execute exactly this plan until it is replaced; nullptr returns to automatic placement.
    // Call only between requests: KV contents are dropped. Nothing is allocated until the next forward.
    virtual void set_strategy(const strategy::StrategyPlan* plan) { (void)plan; }
    // The planner's single-token kernels changed in the middle of a sequence: use them from the next
    // token on and keep the sequence. Only for plans that differ in nothing else.
    virtual void kernels_changed(const RuntimePlanner& planner) { (void)planner; }

    // The plan in use. Under automatic placement: what that placement resolved to on this machine
    // (this may upload weights to the accelerator, exactly as the first forward would).
    virtual strategy::StrategyPlan resolve_plan(const RuntimePlanner& planner) { (void)planner; return {}; }

    // Placement the last forward really used, which differs from the requested one after a fallback
    virtual strategy::Placement executed_placement() const noexcept { return strategy::Placement::CpuOnly; }
    virtual std::string fallback_reason() const { return {}; }

    // Every weight matrix that operators multiply with, and the tables that are only read row by row
    virtual void for_each_weight(const std::function<void(const QuantLinearWeight&, std::size_t layer, WeightUse)>& fn) const { (void)fn; }

    // Whether these bytes are part of a read-only file mapping that can be read again at any time
    virtual bool maps_file(const std::uint8_t* p, std::size_t bytes) const noexcept { (void)p; (void)bytes; return false; }

    // Shortcut for greedy decoding on this model's LM head, built on the first call. nullptr = not available
    virtual HeadScreen* head_screen(ThreadPool& pool) { (void)pool; return nullptr; }
    virtual void release_head_screen() noexcept {}

    // Seconds for up to `instances` executions of `op` on `batch` rows with this model's real weights,
    // starting at the `first`-th occurrence (wraps around). <= 0 = the model has no such operator.
    virtual double time_operator(const strategy::OperatorShape& op, std::size_t first, std::size_t instances,
                                 const RuntimePlanner& planner, ThreadPool& pool, std::size_t batch = 1) {
        (void)op; (void)first; (void)instances; (void)planner; (void)pool; (void)batch;
        return 0.0;
    }
    virtual std::size_t vocab_size() const noexcept { return config().vocab_size; }
};

using ModelFactoryFn = std::function<Result<std::unique_ptr<IModel>>(
    const ModelConfig& cfg,
    SafetensorsArchive&& archive,
    std::size_t max_seq_len,
    WeightFormat runtime_quant,
    bool pack_b,
    std::size_t max_batch_size,
    ThreadPool* quant_pool)>;

using GgufModelFactoryFn = std::function<Result<std::unique_ptr<IModel>>(
    const ModelConfig& cfg,
    GgufArchive&& archive,
    std::size_t max_seq_len,
    bool pack_b,
    std::size_t max_batch_size,
    ThreadPool* quant_pool,
    WeightFormat runtime_quant)>;

class ModelRegistry {
public:
    static ModelRegistry& instance() {
        static ModelRegistry reg;
        return reg;
    }

    void register_model(std::string model_type, ModelFactoryFn fn, GgufModelFactoryFn gguf_fn = nullptr) {
        if (gguf_fn) gguf_factories_[model_type] = std::move(gguf_fn);
        factories_[std::move(model_type)] = std::move(fn);
    }

    bool supports(const std::string& model_type) const noexcept {
        return factories_.contains(model_type) || gguf_factories_.contains(model_type);
    }

    Result<std::unique_ptr<IModel>> create(
        const ModelConfig& cfg,
        SafetensorsArchive&& archive,
        std::size_t max_seq_len,
        WeightFormat runtime_quant = WeightFormat::Empty,
        ThreadPool* quant_pool = nullptr,
        bool pack_b = cfg::kPackB,
        std::size_t max_batch_size = cfg::kDefaultBatchSize) const
    {
        auto it = factories_.find(cfg.model_type);
        if (it == factories_.end()) {
            return fail(ErrorCode::UnsupportedModel,
                        "No model factory registered for model_type: " + cfg.model_type);
        }
        return it->second(cfg, std::move(archive), max_seq_len, runtime_quant, pack_b, max_batch_size, quant_pool);
    }

    Result<std::unique_ptr<IModel>> create_from_gguf(
        const ModelConfig& cfg,
        GgufArchive&& archive,
        std::size_t max_seq_len,
        bool pack_b = cfg::kPackB,
        std::size_t max_batch_size = cfg::kDefaultBatchSize,
        ThreadPool* quant_pool = nullptr,
        WeightFormat runtime_quant = WeightFormat::Empty) const
    {
        auto it = gguf_factories_.find(cfg.model_type);
        if (it == gguf_factories_.end()) {
            return fail(ErrorCode::UnsupportedModel,
                        "No GGUF model factory registered for model_type: " + cfg.model_type);
        }
        return it->second(cfg, std::move(archive), max_seq_len, pack_b, max_batch_size, quant_pool, runtime_quant);
    }

private:
    std::unordered_map<std::string, ModelFactoryFn>     factories_;
    std::unordered_map<std::string, GgufModelFactoryFn> gguf_factories_;
};

// Explicit registration hooks (called by runtime init to avoid static-init stripping)
void register_qwen2_model();

} // namespace drex
