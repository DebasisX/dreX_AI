#pragma once

#include "drex/models/layers/lm_head.hpp"
#include "drex/models/model_config.hpp"
#include "drex/profiler/compiled_config.hpp"
#include "drex/profiler/hw_profile.hpp"
#include "drex/common/parallel.hpp"
#include "drex/planner/planner.hpp"
#include "drex/common/status.hpp"
#include "drex/execution/dispatcher.hpp"
#include "drex/execution/speculation.hpp"
#include "drex/execution/weight_prep.hpp"
#include "drex/planner/hetero_planner.hpp"
#include "drex/models/model_base.hpp"
#include "drex/tuner/strategy_manager.hpp"

#include <cstddef>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace drex {

struct RuntimeOptions {
    std::filesystem::path hw_profile_path; // Optional path to drex_hw_profile.json (live probe if empty/missing)
    std::size_t max_seq_len    = 2048;     // KV cache capacity per sequence
    bool prefetch_mmap         = true;     // Advise OS to prefetch mmap pages
    WeightFormat runtime_quant = WeightFormat::Empty; // Empty -> resolved from compiled/env DREX_DTYPE
    KvCacheDtype kv_dtype      = KvCacheDtype::BF16;  // KV cache precision (bf16, int8, fp8_e4m3, q4_0)
    std::size_t max_batch_size = cfg::kDefaultBatchSize; // Batched inference slot capacity
    bool pack_b                = cfg::kPackB; // Optional NR-interleaved Pack-B weights
    bool enable_hetero         = true;        // Enable dynamic CPU + GPU + NPU co-execution when profiled
    std::uint8_t hw_mask       = hal::kMaskAll; // Composable device mask (kMaskCPU | kMaskGPU | kMaskNPU)
    std::optional<strategy::TuneMode> tune;   // empty -> DREX_TUNE (auto|quick|deep|verify|off), else auto
    strategy::TuneOptions tuning;             // startup budget, cache directory, workload hints
    std::optional<bool> speculate;            // guess tokens from the text so far (empty -> DREX_SPECULATE, else yes when the CPU runs the model)
    std::optional<bool> prepare;              // get everything ready while loading (empty -> DREX_PREPARE, else yes)
};

// What loading a model did before it was ready for the first request
struct ReadyReport {
    double load_s = 0.0, prepare_s = 0.0, tune_s = 0.0, warm_up_s = 0.0; // file, weights, strategy, hidden first request
    double total_s() const noexcept { return load_s + prepare_s + tune_s + warm_up_s; }
};

struct SpeculativeParams {
    bool enabled        = false; // Auto-enabled if a draft model is loaded
    std::size_t draft_k = 0;     // most guesses checked per step; 0 = no limit but what pays off (speculation.hpp)
};

struct GenerationStats {
    std::size_t prompt_tokens    = 0;
    std::size_t generated_tokens = 0;
    std::size_t draft_proposed   = 0;
    std::size_t draft_accepted   = 0;
    std::size_t verify_steps     = 0;
    double prefill_ms            = 0.0;
    double decode_ms             = 0.0;
    double itl_p50_ms            = 0.0;
    double itl_p95_ms            = 0.0;
    std::uint64_t gpu_ops        = 0;
    std::uint64_t total_ops      = 0;
    double gpu_row_pct           = 0.0;
    std::uint8_t active_hw_mask  = hal::kMaskAll;

    double prefill_tok_per_sec() const noexcept {
        return prefill_ms > 0.0 ? (static_cast<double>(prompt_tokens) * 1000.0 / prefill_ms) : 0.0;
    }
    double decode_tok_per_sec() const noexcept {
        return decode_ms > 0.0 ? (static_cast<double>(generated_tokens) * 1000.0 / decode_ms) : 0.0;
    }
    double acceptance_rate() const noexcept {
        return draft_proposed > 0 ? (static_cast<double>(draft_accepted) / static_cast<double>(draft_proposed)) : 0.0;
    }
};

class DrexRuntime {
public:
    explicit DrexRuntime(const RuntimeOptions& opts = {});

    // Load any supported HuggingFace directory (config.json + *.safetensors) OR standalone .gguf file!
    Status load_model(const std::filesystem::path& model_path);

    // Load with an explicit ModelConfig + safetensors or .gguf path
    Status load_model(const ModelConfig& cfg, const std::filesystem::path& weights_path);

    // Optional Draft Model for Speculative Decoding (e.g., Q4_0/Q4_K GGUF or smaller parameter model)
    Status load_draft_model(const std::filesystem::path& draft_model_path);
    Status load_draft_model(const ModelConfig& cfg, const std::filesystem::path& weights_path);

    // Prefill prompt tokens -> returns first generated token ID
    Result<std::size_t> prefill(std::span<const std::size_t> tokens,
                                const SamplingParams& sampling = {});

    // Batched Prefill across B independent sequences
    Result<std::vector<std::size_t>> prefill_batch(
        std::span<const std::span<const std::size_t>> sequences,
        const SamplingParams& sampling = {});

    // Multimodal prefill (Qwen2-VL, Qwen2.5-VL, Qwen3-VL, Qwen3.5, Qwen3.6)
    Result<std::size_t> prefill_multimodal(std::span<const std::size_t> tokens,
                                           mdspan2d<const bf16> image_patches,
                                           std::array<std::size_t, 3> grid_thw,
                                           const SamplingParams& sampling = {});

    // Generate next single token
    Result<std::size_t> decode_next(std::size_t token_id,
                                    const SamplingParams& sampling = {});

    // Batched decode across B sequences -> returns B next tokens
    Result<std::vector<std::size_t>> decode_batch(std::span<const std::size_t> tokens,
                                                  const SamplingParams& sampling = {});

    // Mixed Prefill + Decode PagedAttention forward (used by ContinuousBatchScheduler)
    Result<std::vector<std::size_t>> forward_paged_batch(
        std::span<const std::size_t> tokens_packed,
        std::span<const std::size_t> seq_lens,
        std::span<const std::size_t> past_lens,
        std::span<const std::uint32_t> block_tables,
        std::size_t max_blocks_per_seq,
        PagedKVCache& paged_kv,
        std::span<const SamplingParams> sampling = {},
        std::span<ServedSequence* const> sequences = {});
    // For callers that pass `sequences`: no sequence is in flight, so the plan for serving may be applied now
    void begin_server_batch();
    bool prepares() const noexcept; // get everything ready before the first request (RuntimeOptions::prepare)
    void serving_is_ready();      // the scheduler has met every batch size: store what was learned
    std::size_t prompt_class(std::size_t prompt_tokens) const { return model_ ? model_->prompt_class(prompt_tokens, *planner_) : 0; }
    // Sequences the device of the current plan can serve, at most `wanted` (IModel::reserve_slots); keeps slots that are still intact
    std::size_t reserve_slots(std::size_t wanted) {
        if (!model_) return 0;
        const std::size_t now = model_->reserved_slots();
        return now >= wanted ? now : model_->reserve_slots(wanted, *planner_);
    }
    std::size_t reserved_slots() const noexcept { return model_ ? model_->reserved_slots() : 0; }
    Status copy_slot(std::size_t from, std::size_t to, std::size_t tokens) { return model_->copy_slot(from, to, tokens); }
    // Every step of a served batch runs on the CPU
    bool serves_on_cpu() const noexcept { return planner_->hetero_planner_ptr() == nullptr; }

    // Standard generation loop (automatically uses draft_model_ if loaded!)
    Result<std::vector<std::size_t>> generate(
        std::span<const std::size_t> prompt_tokens,
        std::size_t max_new_tokens,
        const SamplingParams& sampling = {},
        const std::function<void(std::size_t)>& on_token = nullptr,
        GenerationStats* out_stats = nullptr);

    // Batched generation loop across B prompts concurrently!
    Result<std::vector<std::vector<std::size_t>>> generate_batch(
        std::span<const std::span<const std::size_t>> prompt_sequences,
        std::size_t max_new_tokens,
        const SamplingParams& sampling = {},
        GenerationStats* out_stats = nullptr);

    // The same tokens as generate(), with guesses from the draft model (if loaded) and from earlier text, wherever the model runs
    Result<std::vector<std::size_t>> generate_speculative(
        std::span<const std::size_t> prompt_tokens,
        std::size_t max_new_tokens,
        const SamplingParams& sampling = {},
        const SpeculativeParams& spec = {true, 0},
        const std::function<void(std::size_t)>& on_token = nullptr,
        GenerationStats* out_stats = nullptr);

    Result<aligned_vector<float>> forward_logits(std::span<const std::size_t> tokens);

    void reset() noexcept;

    const HardwareProfile& hw_profile() const noexcept { return planner_->hw(); }
    const RuntimeOptions&  options() const noexcept    { return opts_; }
    const RuntimePlanner&  planner() const noexcept    { return *planner_; }
    ThreadPool&            pool() noexcept             { return *pool_; }
    const IModel*          model() const noexcept      { return model_.get(); }
    const IModel*          draft_model() const noexcept { return draft_model_.get(); }
    hal::HeterogeneousPlanner* hetero_planner() noexcept { return hetero_planner_.get(); }
    const hal::HeterogeneousPlanner* hetero_planner() const noexcept { return hetero_planner_.get(); }
    void reset_telemetry() noexcept {
        if (hetero_planner_) hetero_planner_->reset_telemetry();
    }
    void set_thermal_headroom(float headroom) noexcept {
        if (hetero_planner_) hetero_planner_->set_thermal_headroom(headroom);
    }
    void set_hw_mask(std::uint8_t mask) noexcept;
    std::uint8_t hw_mask() const noexcept { return opts_.hw_mask; }
    std::string placement_summary() const;

    // ---- Execution strategy (see strategy_manager.hpp) ----
    // Tune or verify now. Drops the current sequence; call between requests.
    Status tune(strategy::TuneMode mode);
    // Takes effect at the next load_model()
    void set_tuning(std::optional<strategy::TuneMode> mode, strategy::TuneOptions opts) {
        opts_.tune = mode;
        opts_.tuning = std::move(opts);
    }
    // Stop a running tune() from another thread after the current trial; its progress is kept
    void cancel_tuning() noexcept { if (strategy_) strategy_->cancel(); }
    const strategy::StrategyManager* strategy() const noexcept { return strategy_.get(); }
    std::string strategy_summary() const { return strategy_ ? strategy_->summary() : "no model loaded"; }
    std::string strategy_report() const; // JSON text
    const ReadyReport& ready_report() const noexcept { return ready_; }
    const PreparedWeights::Report& weight_report() const noexcept { return prepared_.report(); }
    // Packing and device uploads since the model was ready. Anything but zero made a request wait.
    SetupWork late_work() const noexcept { const SetupWork n = SetupWork::now(); return {n.packs - at_ready_.packs, n.uploads - at_ready_.uploads}; }
    // Closed-loop OnlineCalibrator state (per-device compute / bandwidth / phase corrections)
    std::string calibration_summary() const;
    // Non-empty when the loaded drex_hw_profile.json was probed on different hardware / drivers
    const std::string& profile_stale_reason() const noexcept { return profile_stale_reason_; }
    std::size_t vocab_size() const noexcept { return model_ ? model_->vocab_size() : 0; }

private:
    void configure_hetero_hooks();
    void check_profile_staleness(const hal::IComputeBackend* primary_gpu);
    Result<std::unique_ptr<IModel>> load_model_impl(const std::filesystem::path& model_path);
    Result<std::unique_ptr<IModel>> load_model_cfg_impl(const ModelConfig& cfg, const std::filesystem::path& weights_path);

    strategy::TuneMode tune_mode() const;    // option, else DREX_TUNE, else auto
    Status start_strategy();
    Status start_draft(std::unique_ptr<IModel> model);
    void   prepare_weights(IModel& model, PreparedWeights& weights, const strategy::TuneOptions& tuning, strategy::TuneMode mode);
    void   warm_up(IModel& model);
    Status begin_request(std::size_t prompt_tokens, std::size_t outputs = 0); // selects the plan of this prompt length
    void   note_prefill(std::size_t tokens, double ms) noexcept;
    void   note_decode(double ms) noexcept;
    Result<std::vector<std::size_t>> generate_loop(std::span<const std::size_t> prompt, std::size_t max_new_tokens, const SamplingParams& sampling,
                                                   const SpeculativeParams& spec, const std::function<void(std::size_t)>& on_token, GenerationStats* out_stats);
    void   check_drift();

    struct HeteroHookCtx {
        hal::HeterogeneousPlanner* planner = nullptr;
        hal::WeightShardCache*     cache   = nullptr;
    };

    RuntimeOptions opts_;
    std::unique_ptr<RuntimePlanner>            planner_;
    std::unique_ptr<ThreadPool>                pool_;
    std::unique_ptr<hal::HeterogeneousPlanner> hetero_planner_;
    std::unique_ptr<hal::WeightShardCache>     shard_cache_;
    HeteroHookCtx                              hetero_ctx_;
    PreparedWeights                            prepared_, draft_prepared_;
    PreparedWeights*                           prepared_slots_[PreparedWeights::kModels] = {&prepared_, &draft_prepared_};
    ReadyReport                                ready_;
    SetupWork                                  at_ready_;
    std::unique_ptr<IModel>                    model_;
    std::unique_ptr<IModel>                    draft_model_;
    std::unique_ptr<strategy::StrategyManager> strategy_;     // refers to model_, planner_, pool_: declared after them
    StepCost                                   step_cost_;         // of the main model, by rows, measured while generating
    double                                     draft_step_s_ = 0.0, draft_read_s_ = 0.0; // of the draft model: one token, and per token of a longer text
    bool                                       drift_reported_ = false;
    bool                                      profile_from_json_ = false;
    bool                                       stale_warned_      = false;
    std::string                                profile_stale_reason_;
};

} // namespace drex
