#pragma once

#include "drex/profiler/roofline.hpp"
#include "drex/tuner/strategy_optimizer.hpp"
#include "drex/profiler/workload.hpp"
#include "drex/planner/hetero_planner.hpp"
#include "drex/models/model_base.hpp"
#include "drex/execution/perf_monitor.hpp"
#include "drex/tuner/strategy_store.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace drex::strategy {

enum class TuneMode : std::uint8_t {
    Auto,   // use the stored winner; tune within the startup budget when there is none
    Quick,  // tune now within the startup budget
    Deep,   // full search without the startup budget; resumable
    Verify, // measure the stored winner against the default, change nothing
    Off,    // automatic placement and profile kernels, as without this feature
    Offline, // verified prepared routes only, with no timed trials
};

const char* tune_mode_name(TuneMode m) noexcept;
std::optional<TuneMode> parse_tune_mode(std::string_view s) noexcept;

struct TuneOptions {
    double      startup_budget_s = 10.0;  // auto and quick; model loading is not included
    double      deep_budget_s    = 900.0;
    std::size_t prompt_tokens    = 128;   // workload hint: typical prompt length
    std::size_t server_batch     = 0;     // above 1: also tune batched serving for this many sequences
    std::filesystem::path cache_dir;      // empty = StrategyStore::default_root()
    std::size_t expected_decode_steps = 64;
    std::vector<std::size_t> prepare_lengths;
    std::vector<std::size_t> validation_tokens;
    aligned_vector<float> validation_logits; // Optional trusted final-position reference
    std::string benchmark_pin; // Explicit diagnostic placement, isolated from normal strategy keys
};

// One row of the strategy report
struct CandidateReport {
    std::string    label;
    StrategyPlan   plan;
    CandidateState state = CandidateState::NotTried;
    TrialMetrics   measured;
    std::string    reason;                // why it was not used
};

// Outcome of the kernel search for one operator shape
struct KernelSearchReport {
    std::string role, winner;             // label of the chosen kernel, "incumbent" = unchanged
    std::size_t N = 0, K = 0, candidates = 0, trials = 0;
    double      gain      = 0.0;          // median paired time reduction of this operator
    bool        completed = false;        // false: out of time, so the incumbent was kept
};

struct TuneReport {
    TuneMode    mode      = TuneMode::Off;
    bool        from_cache = false;       // an existing strategy was applied
    bool        measured   = false;       // trials ran
    bool        cancelled  = false;
    double      seconds    = 0.0;         // spent on tuning, all stages
    double      setup_s    = 0.0;         // default placement set-up (weight upload), not part of `seconds`
    std::string key;
    std::string note;                     // one sentence: what was decided and why
    std::vector<std::string>     warnings;
    std::vector<CandidateReport> candidates; // one row per measurement round
    std::vector<Rejection>       rejected;   // never measured, with the reason
    PromotionDecision           decision;
    std::size_t kernel_trials = 0;
    std::vector<KernelSearchReport> kernels;
    // Batched serving is its own workload with its own stored strategy
    std::string server_key, server_note;
    std::vector<CandidateReport> server_candidates;
    std::vector<Rejection>       server_rejected;
};

// ============================================================================
// Finds, proves, stores and applies execution strategies for one loaded model.
// Everything here runs between requests. Generation only sees the applied plan.
// ============================================================================
class StrategyManager {
public:
    StrategyManager(IModel& model, RuntimePlanner& planner, ThreadPool& pool,
                    hal::HeterogeneousPlanner* hetero, std::uint8_t device_mask, TuneOptions opts);

    // Load the stored plans and, depending on `mode`, tune. Leaves the KV cache empty.
    Status start(TuneMode mode);

    // Apply the stored plans for the current device mask without measuring anything
    void load_only(std::uint8_t device_mask);

    // Request boundary: select the plan of this prompt length. No I/O, no search.
    void on_request(std::size_t prompt_tokens);
    Status select_request(std::size_t prompt_tokens, std::size_t outputs = 0);
    bool allow_decode() const noexcept;
    void complete_prefill(std::size_t tokens);
    void   borrow_gpu_kernels();
    Status restore_prepared(bool required);
    std::string prepared_key() const;
    // The same for a paged batch in which no sequence is in flight yet
    void on_server_batch();
    // Keep the device kernels that batches of every size were found to need, so the next start of a server measures none of them
    void save_server_kernels();

    // Stop a running start() from another thread after the current trial
    void cancel() noexcept { cancel_.store(true, std::memory_order_relaxed); }

    // Record that the active plan got slower. It stays active and is compared again at the next start.
    void note_drift(const std::string& reason);

    RuntimePerformanceMonitor&  monitor() noexcept { return monitor_; }
    const TuneReport&           report() const noexcept { return report_; }
    const StrategyRecord*       active() const noexcept;
    const StrategyRecord*       server_active() const noexcept { return server_ ? &*server_ : nullptr; }
    std::string                 summary() const;
    json::Value                 report_json() const;
    std::vector<RooflineEstimate> roofline() const; // prefill and decode of the active plan (empty = not available)
    const ModelWorkload&        workload() const noexcept { return workload_; }

private:
    using Routes = std::map<std::size_t, StrategyRecord>;
    Status prepare(Routes& updates);
    Status publish(Routes updates);
    struct Reference { // what a correct run of the trial prompt produces
        std::vector<std::size_t> tokens;
        aligned_vector<float>    logits;
    };
    static constexpr std::size_t kBuckets = 32;

    double now_s() const noexcept;
    void   identify();
    void   apply(const StrategyPlan& plan);
    void   apply_default();
    void   expect_measured() noexcept;
    void   load_table();
    void   load_server();
    Status start_server(TuneMode mode);
    std::string server_kernels_key();
    void load_server_kernels();
    StrategyPlan server_reference() const;
    CandidateSet server_candidates(CandidateSet text, const StrategyPlan& reference, bool deep) const;
    TrialOutcome paged_trial(const StrategyPlan& plan);
    bool   serves_batches() const noexcept { return opts_.server_batch > 1 && model_.supports_paged_attention(); }
    void   install(std::size_t bucket, StrategyRecord rec);
    void   refresh_nearest() noexcept;
    bool   make_prompt();
    Status check_short_route(bool measure, Routes* updates = nullptr);
    void calibrate_long_prompt(double deadline);
    Status verify();
    Status tune(TuneMode mode, bool reopen);
    Status tune_step(std::optional<StrategyRecord>& rec, const StrategyPlan& fallback,
                     const std::optional<StrategyPlan>& earlier, bool deep, double begin, double deadline, bool& done);
    ValidationResult measure(const std::vector<StrategyCandidate>& cands, bool has_incumbent, double deadline_s,
                             std::vector<PairedTrial> prior, bool resume = false);
    PlanningInput planning_input(bool deep, const StrategyPlan& reference) const;
    TrialOutcome  trial(const StrategyPlan& plan, std::uint32_t window);
    TrialOutcome  interleaved_pair(const StrategyPlan& incumbent, const StrategyPlan& challenger, PairedTrial& p);
    void          swap_kernels(const StrategyPlan& plan);
    std::vector<ShapeKernel> tune_kernels(std::size_t token_threads, bool deep, double deadline_s);
    std::size_t tune_prompt_threads(double deadline_s);
    std::size_t tune_token_threads(double deadline_s, double& token_s); // token_s: about how long a token takes with every core
    bool        idle_cores_would_help(const StrategyPlan& plan);
    std::size_t tune_stealing(const std::vector<ShapeKernel>& kernels, std::size_t token_threads, double deadline_s);
    bool        tune_head(const std::vector<ShapeKernel>& kernels, std::size_t token_threads, bool deep, double deadline_s);
    void        use_head(bool screened);
    Status save(StrategyRecord& rec, bool new_plan);
    std::string key_for(std::size_t prompt_tokens, std::optional<std::size_t> steps = {}) const;
    std::string plan_label(const StrategyPlan& p) const;

    IModel&                     model_;
    RuntimePlanner&             planner_;
    ThreadPool&                 pool_;
    hal::HeterogeneousPlanner*  hetero_;
    std::uint8_t                mask_;
    TuneOptions                 opts_;
    StrategyStore               store_;
    ModelWorkload               workload_;
    std::string                 hardware_key_; // stable device identity
    std::string                 hardware_fp_;  // plus driver and OS versions
    std::string                 model_fp_;
    std::string                 weight_dtype_;
    std::size_t                 profile_stealing_ = 0;
    std::array<std::optional<StrategyRecord>, kBuckets> table_{};
    std::array<std::int8_t, kBuckets>                   nearest_{};
    int                         applied_bucket_ = -1;
    std::optional<StrategyPlan> applied_;
    std::optional<StrategyRecord> server_;          // strategy for batched serving
    bool                        server_applied_ = false;
    bool                        serving_        = false; // tune() works on the server workload
    double                      used_s_         = 0.0;   // startup budget spent on an earlier stage
    bool                        search_cut_     = false; // the last kernel search ran out of time
    std::vector<std::size_t>    prompt_;
    Reference                   reference_;
    std::vector<aligned_vector<float>> cpu_logits_;
    std::vector<std::vector<std::size_t>> validation_prompts_;
    double                      best_request_ms_ = 0;
    std::size_t saved_server_trials_ = 0;       // kernel measurements in the stored choices of the server
    double best_batch_ms_ = 0;                  // the same for a trial of batches
    PromotionRules text_rules() const noexcept;
    double                      trial_cost_s_ = 0.0; // slowest trial so far
    double                      trial_deadline_s_ = 0.0; // a running trial stops here
    bool                        short_trials_ = false;  // screening only confirms correctness, pairs decide
    std::uint32_t               pair_window_  = 0;      // window whose sequence is in the KV cache (0 = none)
    double                      pair_first_ms_ = 0.0;   // its TTFT
    std::size_t                 pair_token_   = 0;      // its latest token
    std::uint64_t               revision_     = 0;   // of the stored record this run builds on
    Routes prepared_;
    std::uint64_t prepared_revision_ = 0;
    std::size_t saved_trials_ = 0, calibrated_long_ = 0;
    bool learn_ = false, alternate_horizon_ = false;
    std::map<std::string, std::optional<StrategyRecord>> horizons_;
    std::optional<StrategyRecord> request_plan_, short_cpu_;
    std::size_t offline_prompt_ = 0;
    std::atomic<bool>          cancel_{false};
    RuntimePerformanceMonitor   monitor_;
    TuneReport                  report_;
};

} // namespace drex::strategy
