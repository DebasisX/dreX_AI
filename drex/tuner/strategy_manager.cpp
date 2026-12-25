#include <charconv>
#include "drex/tuner/strategy_manager.hpp"

#include "drex/tuner/joint_tuner.hpp"
#include "drex/profiler/roofline.hpp"
#include "drex/planner/backend_select.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <ctime>
#include <limits>
#include <utility>

namespace drex::strategy {
namespace {

constexpr std::size_t kTrialSteps   = 16;  // decode steps of one trial: at least this many,
constexpr std::size_t kMaxTrialSteps = 64; // and up to this many on fast models: p95 needs samples
constexpr double kTrialDecodeS      = 1.2; // decode time that is enough after kTrialSteps
constexpr std::size_t kPairBlock    = 4;   // tokens before interleaved plans take turns
constexpr std::size_t kMaxPairSteps = 32;  // per plan and pair
constexpr double kPairDecodeS       = 0.6; // decode time per plan and pair that is enough
constexpr std::size_t kLogitsTokens = 32;  // prompt length of the numerical comparison
constexpr double kMinTokenAgreement = 0.75;  // argmax ties may flip between devices
constexpr double kMinLogitsCosine   = 0.995;
// One token repeated drives a model far from any text, and small differences grow: the CPU kernels are down to 0.965 from the exact
// result there, correct GPU kernels down to 0.982 from the CPU. The check is for overflow and the like, which ends far below.
constexpr double kMinRepeatedCosine = 0.95;
// A shape keeps any consistent gain, however small: all of them together form one candidate, and only
// that candidate has to pass the promotion rules on the whole model
constexpr double kMinKernelGain     = 0.005;
constexpr std::size_t kMaxStarts    = 8;     // auto mode stops exploring after this many starts
constexpr std::size_t kServerTrialBatch = 4; // sequences of one batched trial
constexpr std::size_t kServerSteps  = 12;    // decode steps of one batched trial
constexpr double kReserveRam        = 1 << 30; // bytes that an upload leaves to everything else
const std::string kKernelKey        = "kernels";

double wall_s() noexcept {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::string utc_now() {
    const std::time_t t = std::time(nullptr);
    std::tm tm{};
#if defined(_WIN32)
    gmtime_s(&tm, &t);
#else
    gmtime_r(&t, &tm);
#endif
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm);
    return buf;
}

double cosine(const aligned_vector<float>& a, const aligned_vector<float>& b) noexcept {
    if (a.empty() || a.size() != b.size()) return 0.0;
    double ab = 0.0, aa = 0.0, bb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double x = a[i], y = b[i];
        ab += x * y; aa += x * x; bb += y * y;
    }
    return aa > 0.0 && bb > 0.0 ? ab / std::sqrt(aa * bb) : 0.0; // NaN compares false below
}

const char* state_name(CandidateState s) noexcept {
    switch (s) {
        case CandidateState::NotTried:   return "not_tried";
        case CandidateState::Measured:   return "measured";
        case CandidateState::Failed:     return "failed";
        case CandidateState::Incorrect:  return "incorrect";
        case CandidateState::NoTimeLeft: return "no_time_left";
    }
    return "unknown";
}

std::size_t bucket_index(std::size_t tokens) noexcept {
    return std::min<std::size_t>(std::bit_width(std::max<std::size_t>(1, tokens) - 1), 31);
}

bool decodes_on_cpu(const StrategyPlan& p) noexcept {
    return p.placement != Placement::GpuResident && p.placement != Placement::NpuResident;
}

// Thread counts worth trying: half, three quarters, all but one (which leaves a core to the rest of the system), all, and
// the fast cores alone or with half of the slow ones
std::vector<std::size_t> thread_counts(std::size_t cores, std::size_t fast) {
    std::vector<std::size_t> v{cores / 2, cores * 3 / 4, cores - 1, cores};
    if (fast > 0 && fast < cores) { v.push_back(fast); v.push_back(fast + (cores - fast) / 2); }
    std::erase_if(v, [](std::size_t t) { return t < 2; });
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    return v;
}

// The same for work that waits for memory: a part of the fast cores is often enough, on servers a quarter of all
std::vector<std::size_t> token_thread_counts(std::size_t cores, std::size_t fast) {
    std::vector<std::size_t> v = thread_counts(cores, fast);
    v.push_back(cores / 4);
    v.push_back(cores * 3 / 8);
    if (fast > 2 && fast < cores) { v.push_back(fast - 1); v.push_back(fast * 3 / 4); v.push_back(fast / 2); }
    std::erase_if(v, [&](std::size_t t) { return t < 2 || t >= cores; });
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    return v;
}

// The same kernels with the other order of the two matrices
void add_stream_orders(std::vector<KernelCandidate>& cands, bool all) {
    const std::size_t n = cands.size();
    for (std::size_t i = 0; i < n; ++i) {
        if (!all && !cands[i].pinned) continue;
        KernelCandidate c = cands[i];
        c.policy.swiglu_contiguous = !c.policy.swiglu_contiguous;
        c.policy.tuned = true;
        c.label += c.policy.swiglu_contiguous ? "-seq" : "-turns";
        c.pinned = false;
        cands.push_back(std::move(c));
    }
}

} // namespace

const char* tune_mode_name(TuneMode m) noexcept {
    switch (m) {
        case TuneMode::Auto:   return "auto";
        case TuneMode::Quick:  return "quick";
        case TuneMode::Deep:   return "deep";
        case TuneMode::Verify: return "verify";
        case TuneMode::Offline: return "offline";
        case TuneMode::Off:    return "off";
    }
    return "unknown";
}

std::optional<TuneMode> parse_tune_mode(std::string_view s) noexcept {
    for (const TuneMode m : {TuneMode::Auto, TuneMode::Quick, TuneMode::Deep, TuneMode::Verify, TuneMode::Off, TuneMode::Offline})
        if (s == tune_mode_name(m)) return m;
    return std::nullopt;
}

StrategyManager::StrategyManager(IModel& model, RuntimePlanner& planner, ThreadPool& pool,
                                 hal::HeterogeneousPlanner* hetero, std::uint8_t device_mask, TuneOptions opts)
    : model_(model), planner_(planner), pool_(pool), hetero_(hetero), mask_(device_mask), opts_(std::move(opts)),
      store_(opts_.cache_dir.empty() ? StrategyStore::default_root() : opts_.cache_dir),
      profile_stealing_(pool.steal_subchunks()) {
    nearest_.fill(-1);
    identify();
}

double StrategyManager::now_s() const noexcept {
    // A cancelled run has no time left: every stage then stops at its next deadline check
    return cancel_.load(std::memory_order_relaxed) ? std::numeric_limits<double>::infinity() : wall_s();
}

void StrategyManager::identify() {
    workload_ = model_.describe_workload();
    model_fp_ = workload_fingerprint(workload_);
    if (!opts_.validation_tokens.empty()) {
        Fingerprint example;
        example.add(model_fp_).add(opts_.validation_tokens.size());
        for (const auto token : opts_.validation_tokens) example.add(token);
        for (const auto x : opts_.validation_logits) example.add(std::bit_cast<std::uint32_t>(x));
        model_fp_ = example.hex();
    }
    for (const OperatorShape& o : workload_.ops) {
        const std::string key = weight_format_profile_key(o.fmt);
        if (("+" + weight_dtype_ + "+").find("+" + key + "+") == std::string::npos)
            weight_dtype_ += (weight_dtype_.empty() ? "" : "+") + key;
    }
    const HardwareProfile& hw = planner_.hw();
    const ProfileFingerprint live = HardwareProfile::live_fingerprint();
    Fingerprint id, versions;
    id.add(live.cpu_model).add(live.isa_name).add(compiled_isa()).add(static_cast<std::uint64_t>(hw.physical_cores))
      .add(static_cast<std::uint64_t>(pool_.num_workers()));
    versions.add(live.kernel_abi_version);
    if (hetero_)
        for (const auto* b : hal::BackendRegistry::instance().available_backends()) {
            const auto& c = b->caps();
            id.add(hal::backend_kind_name(c.backend)).add(static_cast<std::uint64_t>(c.device_index)).add(c.name);
            versions.add(c.driver_ver);
        }
    hardware_key_ = id.hex();
    hardware_fp_  = hardware_key_ + "-" + versions.hex();
}

std::string StrategyManager::key_for(std::size_t prompt_tokens, std::optional<std::size_t> steps) const {
    return strategy_key(hardware_key_, model_fp_, serving_ ? WorkloadClass::Server : WorkloadClass::Text, prompt_tokens,
                        serving_ ? opts_.server_batch : 1, mask_) +
           (serving_ ? std::string{} : "-d" + std::to_string(steps.value_or(opts_.expected_decode_steps))) +
           (opts_.benchmark_pin.empty() ? "" : "-pin" + Fingerprint{}.add(opts_.benchmark_pin).hex());
}

std::string StrategyManager::plan_label(const StrategyPlan& p) const {
    std::string s(placement_name(p.placement));
    if (!p.backend.empty()) s += " on " + p.backend + ":" + std::to_string(p.device_index);
    if (p.shared_decode) s += ", shared decode";
    if (!p.kernels.empty()) s += ", " + std::to_string(p.kernels.size()) + " tuned kernel shape" + (p.kernels.size() > 1 ? "s" : "");
    if (p.prompt_threads > 0) s += ", " + std::to_string(p.prompt_threads) + " prompt threads";
    if (p.token_threads > 0) s += ", " + std::to_string(p.token_threads) + " decode threads";
    if (p.steal_subchunks > 0) s += ", steal " + std::to_string(p.steal_subchunks);
    if (p.screened_head) s += ", screened LM head";
    return s;
}

// ----------------------------------------------------------------------------
// Applying plans
// ----------------------------------------------------------------------------
void StrategyManager::apply(const StrategyPlan& plan) {
    if (applied_ && *applied_ == plan) return;
    // Kernels first: set_strategy() drops the model's private copies of the planner
    planner_.clear_shape_policies();
    for (const ShapeKernel& k : plan.kernels) planner_.set_shape_policy(k.fmt, k.N, k.K, k.single_token, k.policy);
    planner_.set_prompt_threads(plan.prompt_threads);
    planner_.set_token_threads(plan.token_threads);
    pool_.set_steal_subchunks(plan.steal_subchunks > 0 ? plan.steal_subchunks : profile_stealing_);
    use_head(plan.screened_head);
    model_.set_strategy(&plan);
    applied_ = plan;
}

void StrategyManager::swap_kernels(const StrategyPlan& plan) {
    planner_.clear_shape_policies();
    for (const ShapeKernel& k : plan.kernels) planner_.set_shape_policy(k.fmt, k.N, k.K, k.single_token, k.policy);
    planner_.set_prompt_threads(plan.prompt_threads);
    planner_.set_token_threads(plan.token_threads);
    pool_.set_steal_subchunks(plan.steal_subchunks > 0 ? plan.steal_subchunks : profile_stealing_);
    use_head(plan.screened_head);
    model_.kernels_changed(planner_);
}

// Built on first use and then kept while tuning, so plans can take turns on it
void StrategyManager::use_head(bool screened) { planner_.set_head_screen(screened ? model_.head_screen(pool_) : nullptr); }

void StrategyManager::apply_default() {
    planner_.clear_shape_policies();
    planner_.set_head_screen(nullptr);
    planner_.set_prompt_threads(0);
    planner_.set_token_threads(0);
    pool_.set_steal_subchunks(profile_stealing_);
    model_.set_strategy(nullptr);
    applied_.reset();
    request_plan_.reset();
    offline_prompt_ = 0;
    applied_bucket_ = -1;
    server_applied_ = false;
}

void StrategyManager::install(std::size_t bucket, StrategyRecord rec) {
    table_[bucket] = std::move(rec);
    refresh_nearest();
}

void StrategyManager::refresh_nearest() noexcept {
    for (std::size_t i = 0; i < kBuckets; ++i) {
        nearest_[i] = -1;
        for (std::size_t d = 0; d < kBuckets && nearest_[i] < 0; ++d) {
            if (i >= d && table_[i - d]) nearest_[i] = static_cast<std::int8_t>(i - d);
            else if (i + d < kBuckets && table_[i + d]) nearest_[i] = static_cast<std::int8_t>(i + d);
        }
    }
}

void StrategyManager::load_table() {
    for (auto& t : table_) t.reset();
    for (std::size_t b = 0; b < kBuckets; ++b) {
        const std::size_t tokens = std::size_t{1} << b;
        if (b > 0 && tokens / 2 >= std::max<std::size_t>(1, workload_.max_seq_len)) break;
        const StoredStrategy s = store_.load(key_for(tokens));
        if (!s.warning.empty()) report_.warnings.push_back(s.warning);
        // Only independently measured placements seed the table. Exact
        // requests learned on a neighboring plan and short CPU overrides
        // remain scoped to their own prompt length.
        if (auto it = prepared_.find(tokens); it != prepared_.end() && it->second.measured_prompt == tokens) {
            table_[b] = it->second;
            if (s.warning.empty()) continue;
            table_[b]->explored = false;
            table_[b]->measured = {};
        }
        if (!s.active) continue;
        auto rec = record_from_json(*s.active);
        if (!rec) { report_.warnings.push_back("ignored a stored strategy: " + rec.error().message); continue; }
        const std::string stale = stale_reason(*rec, hardware_fp_, model_fp_, weight_dtype_, workload_.kv_dtype, mask_);
        if (!stale.empty()) { report_.warnings.push_back("stored strategy needs revalidation: " + stale); continue; }
        // One-way import of backend choices written by older Auto builds.
        if ((report_.mode == TuneMode::Auto || report_.mode == TuneMode::Deep) && rec->status == Validation::Validated &&
            b == bucket_index(opts_.prompt_tokens) && prepared_.empty()) {
            const auto* kernels = s.active->get("backend_choices");
            if (kernels && kernels->is_object())
                for (const auto& [name, choice] : kernels->as_object())
                    if (choice.is_int() && choice.as_int() >= 0 && choice.as_int() <= 65535)
                        model_.kernel_search->choices[name] = static_cast<int>(choice.as_int());
        }
        table_[b] = std::move(*rec);
    }
    refresh_nearest();
}

void StrategyManager::load_server() {
    server_.reset();
    const StoredStrategy s = store_.load(report_.server_key);
    if (!s.warning.empty()) report_.warnings.push_back(s.warning);
    if (!s.active) return;
    auto rec = record_from_json(*s.active);
    if (!rec) { report_.warnings.push_back("ignored a stored server strategy: " + rec.error().message); return; }
    const std::string stale = stale_reason(*rec, hardware_fp_, model_fp_, weight_dtype_, workload_.kv_dtype, mask_);
    if (!stale.empty()) { report_.warnings.push_back("stored server strategy needs revalidation: " + stale); return; }
    server_ = std::move(*rec);
}

// Batches of a server meet other shapes than single requests, and the snapshot of prepared prompt lengths does not cover them.
std::string StrategyManager::server_kernels_key() {
    const bool was = std::exchange(serving_, true);
    std::string key = key_for(opts_.prompt_tokens) + "-kernels";
    serving_ = was;
    return key;
}

void StrategyManager::load_server_kernels() {
    auto doc = store_.load_document("models", server_kernels_key());
    for (std::uint8_t other = 1; !doc && (mask_ & kGpuBit) && other < 8; ++other) { // see borrow_gpu_kernels
        if (other == mask_ || !(other & kGpuBit)) continue;
        const std::uint8_t own = std::exchange(mask_, other);
        doc = store_.load_document("models", server_kernels_key());
        mask_ = own;
    }
    if (!doc || !doc->is_object()) return;
    const auto *rev = doc->get("kernel_revision"), *fp = doc->get("hardware_fp"), *all = doc->get("choices");
    if (!rev || !rev->is_int() || rev->as_int() != kKernelRevision || !fp || !fp->is_string() || fp->as_string() != hardware_fp_ ||
        !all || !all->is_object()) return;
    auto& search = *model_.kernel_search;
    for (const auto& [name, v] : all->as_object())
        if (v.is_int() && v.as_int() >= 0 && v.as_int() <= 65535) search.choices[name] = static_cast<int>(v.as_int());
    saved_server_trials_ = search.trials;
}

void StrategyManager::save_server_kernels() {
    const auto& search = *model_.kernel_search;
    if (!serves_batches() || store_.root().empty() || search.choices.empty() || search.trials == saved_server_trials_ || search.interrupted) return;
    if (report_.mode == TuneMode::Off || report_.mode == TuneMode::Verify || report_.mode == TuneMode::Offline) return;
    json::Object doc, all;
    for (const auto& [name, choice] : search.choices) all[name] = json::Value(choice);
    doc["kernel_revision"] = json::Value(kKernelRevision);
    doc["hardware_fp"]     = json::Value(hardware_fp_);
    doc["choices"]         = json::Value(std::move(all));
    if (store_.save_document("models", server_kernels_key(), json::Value(std::move(doc)))) saved_server_trials_ = search.trials;
}

// Batches run the server plan. A batch of one uses single-token kernels, which the text strategy tuned.
void StrategyManager::on_server_batch() {
    if (!server_ || server_applied_) return;
    StrategyPlan plan = server_->plan;
    if (const StrategyRecord* a = active()) {
        plan.kernels = a->plan.kernels;
        plan.screened_head = a->plan.screened_head;
        plan.prompt_threads = a->plan.prompt_threads;
        plan.token_threads = a->plan.token_threads;
    }
    apply(plan);
    // The resident copy of the weights only serves the text plan
    if (plan.placement == Placement::CpuOnly || plan.placement == Placement::PerOperator) model_.invalidate_placement();
    server_applied_ = true;
}

void StrategyManager::load_only(std::uint8_t device_mask) {
    short_cpu_.reset();
    horizons_.clear();
    prepared_.clear();
    learn_ = report_.mode != TuneMode::Offline && !serves_batches();
    saved_trials_ = model_.kernel_search->trials;
    model_.kernel_search->choices.clear();
    if (report_.mode == TuneMode::Offline) {
        apply_default();
        mask_ = device_mask;
        for (auto& t : table_) t.reset();
        applied_bucket_ = -1;
        refresh_nearest();
        if (auto st = restore_prepared(true); !st) report_.note = st.error().message;
        return;
    }
    mask_ = device_mask;
    report_ = {};
    report_.mode = TuneMode::Auto;
    report_.key  = key_for(opts_.prompt_tokens);
    monitor_.reset();
    (void)restore_prepared(false);
    load_table();
    (void)check_short_route(false);
    apply_default();
    on_request(opts_.prompt_tokens);
    expect_measured();
    server_.reset();
    if (serves_batches()) {
        serving_ = true;
        report_.server_key = key_for(opts_.prompt_tokens);
        serving_ = false;
        load_server();
        on_server_batch();
    }
    report_.from_cache = applied_.has_value();
    report_.note = applied_ ? "using the stored strategy" : "no stored strategy for this device mask, using the default";
}

void StrategyManager::on_request(std::size_t prompt_tokens) {
    if (request_plan_) {
        request_plan_.reset();
        applied_bucket_ = -1;
    }
    if (short_cpu_ && prompt_tokens == kLogitsTokens) {
        request_plan_ = *short_cpu_;
        apply(request_plan_->plan);
        applied_bucket_ = static_cast<int>(bucket_index(prompt_tokens));
        server_applied_ = false;
        return;
    }
    const int b = nearest_[bucket_index(prompt_tokens)];
    if (b < 0 || (b == applied_bucket_ && !server_applied_)) return;
    apply(table_[static_cast<std::size_t>(b)]->plan);
    applied_bucket_ = b;
    server_applied_ = false;
}

const StrategyRecord* StrategyManager::active() const noexcept {
    if (request_plan_) return &*request_plan_;
    return applied_bucket_ >= 0 && table_[static_cast<std::size_t>(applied_bucket_)]
        ? &*table_[static_cast<std::size_t>(applied_bucket_)] : nullptr;
}

// ----------------------------------------------------------------------------
// Trials on the loaded model
// ----------------------------------------------------------------------------
TrialOutcome StrategyManager::trial(const StrategyPlan& plan, std::uint32_t window) {
    if (serving_) return paged_trial(plan);
    TrialOutcome out;
    const SamplingParams greedy{};
    const bool is_reference = reference_.tokens.empty();
    // Single-token kernels need no set-up of their own
    const bool changed = !applied_ || (!(*applied_ == plan) && !same_prefill(*applied_, plan));
    const auto late = [&] { return now_s() > trial_deadline_s_; };
    const bool uploads = !is_reference && plan.uses_accelerator() && plan.placement != Placement::PerOperator &&
                         !(applied_ && same_residency(*applied_, plan));
    apply(plan);
    // Some GPU drivers end the whole process when an upload does not fit. Uploading needs room for staging too.
    if (const std::size_t ram = available_ram_bytes(); uploads && ram > 0 &&
        static_cast<double>(ram) < 1.5 * workload_.decode_bytes() + kReserveRam) {
        out.error = "not enough free memory to upload the weights";
        return out;
    }

    // The first run of a plan also builds the pipelines and buffers of this prompt length
    const std::size_t warm = window == 0 ? prompt_.size() : std::min<std::size_t>(8, prompt_.size());
    if (changed || is_reference) {
        // One-off work (device upload, pipeline creation, weight packing) is not part of a request
        model_.reset();
        // Before a full warm-up, bound the cost of a new placement with a
        // short, warm decode. Do not charge pipeline creation or uploads.
        const bool probe = window == 0 && !is_reference && best_request_ms_ > 0;
        const auto prefix = probe ? std::min<std::size_t>(8, warm) : warm;
        auto w = model_.prefill(std::span(prompt_).first(prefix), greedy, planner_, pool_);
        if (probe && w) {
            if (late()) { model_.reset(); out.out_of_time = true; return out; }
            w = model_.decode_next(*w, greedy, planner_, pool_);
            if (!w) { out.error = w.error().message; return out; }
            double decode_ms = std::numeric_limits<double>::infinity();
            for (int i = 0; i < 2; ++i) {
                const double start = wall_s();
                w = model_.decode_next(*w, greedy, planner_, pool_);
                if (!w) { out.error = w.error().message; return out; }
                decode_ms = std::min(decode_ms, (wall_s()-start)*1e3);
            }
            if (decode_ms * text_rules().decode_steps > 2.0 * best_request_ms_) {
                model_.reset();
                out.error = "pruned: warm decode alone exceeds twice the best measured request";
                return out;
            }
            model_.reset();
            w = model_.prefill(std::span(prompt_).first(warm), greedy, planner_, pool_);
        }
        if (w) w = model_.decode_next(*w, greedy, planner_, pool_);
        if (!w) { out.error = w.error().message; return out; }
        if (late()) { model_.reset(); out.out_of_time = true; return out; }
    }

    model_.reset();
    std::vector<double> steps;
    steps.reserve(kMaxTrialSteps);
    std::size_t agree = 0;
    const double t0 = wall_s();
    auto tok = model_.prefill(prompt_, greedy, planner_, pool_);
    const double t1 = wall_s();
    if (!tok) { out.error = tok.error().message; return out; }
    if (is_reference) reference_.tokens.push_back(*tok);
    agree += *tok == reference_.tokens[0] ? 1 : 0;
    const Placement ran = model_.executed_placement();
    // The reference run decides the number of steps; every other run repeats exactly those
    const auto more = [&](std::size_t i) {
        if (!is_reference) return i + 1 < reference_.tokens.size();
        if (short_trials_) return i < kPairBlock * 2;
        return i < kTrialSteps || (i < kMaxTrialSteps && wall_s() - t1 < kTrialDecodeS);
    };
    for (std::size_t i = 0; more(i); ++i) {
        // Feed the reference tokens, so one different choice does not change the later ones
        const double s0 = wall_s();
        tok = model_.decode_next(reference_.tokens[i], greedy, planner_, pool_);
        const double s1 = wall_s();
        if (!tok) { out.error = tok.error().message; return out; }
        if (late()) { model_.reset(); out.out_of_time = true; return out; }
        steps.push_back((s1 - s0) * 1e3);
        if (is_reference) reference_.tokens.push_back(*tok);
        agree += *tok == reference_.tokens[i + 1] ? 1 : 0;
    }
    out.metrics.first_ms = (t1 - t0) * 1e3;
    out.metrics.step_ms  = median_of(steps);
    out.repeat_s         = wall_s() - t0 + 4.0 * out.metrics.step_ms / 1e3; // plus the short warm-up after a plan change
    std::sort(steps.begin(), steps.end());
    out.metrics.step_p95_ms = steps[std::min(steps.size() - 1, steps.size() * 95 / 100)];

    // A plan that silently ran somewhere else must not be credited with the result
    if (std::string why = model_.fallback_reason(); !why.empty()) { out.error = std::move(why); return out; }
    if (plan.placement != Placement::PerOperator && plan.placement != Placement::NpuResident &&
        plan.placement != ran && prompt_.size() >= plan.gpu_prefill_min_seq) {
        out.error = "requested " + std::string(placement_name(plan.placement)) + " but ran " + std::string(placement_name(ran));
        return out;
    }

    out.correct = static_cast<double>(agree) >= kMinTokenAgreement * static_cast<double>(steps.size() + 1);
    if (!out.correct) out.differs = std::to_string(agree) + " of " + std::to_string(steps.size() + 1) + " tokens agree";
    if (!window && out.correct && !opts_.validation_tokens.empty()) {
        model_.reset();
        auto logits = model_.forward_logits(opts_.validation_tokens, planner_, pool_);
        if (!logits) { out.error = logits.error().message; return out; }
        out.correct = cosine(opts_.validation_logits, *logits) >= kMinLogitsCosine;
        if (!out.correct) out.error = "trusted reference logits differ";
    }
    if (window == 0 && out.correct) {
        const auto checks = plan.uses_accelerator() && !cpu_logits_.empty() ? cpu_logits_.size() : 1;
        for (std::size_t i = 0; i < checks && out.correct; ++i) {
            if (late()) { model_.reset(); out.out_of_time = true; return out; }
            model_.reset();
            auto logits = model_.forward_logits(validation_prompts_[i], planner_, pool_);
            if (!logits) { out.error = logits.error().message; return out; }
            if (cpu_logits_.empty() && reference_.logits.empty()) { reference_.logits = std::move(*logits); continue; }
            const double same = cosine(cpu_logits_.empty() ? reference_.logits : cpu_logits_[i], *logits);
            const auto& ids = validation_prompts_[i];
            const bool repeated = ids.size() > 2 && std::all_of(ids.begin() + 1, ids.end(), [&](std::size_t id) { return id == ids[1]; });
            out.correct = same >= (repeated ? kMinRepeatedCosine : kMinLogitsCosine);
            if (!out.correct) out.differs = "cosine " + std::to_string(same) + " of the logits of check " + std::to_string(i + 1);
        }
    }
    model_.reset();
    return out;
}

// Several sequences admitted together into a paged KV pool of their own, as the server scheduler does it.
// The prompt is shared out between them, so a trial costs about as much as one for a single request.
TrialOutcome StrategyManager::paged_trial(const StrategyPlan& plan) {
    TrialOutcome out;
    const bool is_reference = reference_.tokens.empty();
    const bool changed = !applied_ || !(*applied_ == plan);
    const std::size_t B = std::min(opts_.server_batch, kServerTrialBatch), len = std::max<std::size_t>(1, prompt_.size() / B);
    const auto late = [&] { return now_s() > trial_deadline_s_; };
    apply(plan);

    std::vector<double> steps;
    std::size_t agree = 0, seen = 0;
    double last_ms = 0.0;
    const auto pass = [&](std::size_t decode_steps, bool timed) {
        constexpr std::size_t kBlock = 16;
        PagedKVCache kv(workload_.layers, workload_.kv_heads, workload_.head_dim, B * ((len + decode_steps) / kBlock + 1), kBlock);
        std::vector<std::uint64_t> ids(B);
        std::vector<std::size_t> tokens, lens(B, len), past(B, 0);
        for (std::size_t b = 0; b < B; ++b) {
            ids[b] = b + 1;
            if (!kv.allocate_sequence(ids[b]) || !kv.reserve_tokens(ids[b], len)) { out.error = "paged KV pool too small"; return false; }
            for (std::size_t i = 0; i < len; ++i) tokens.push_back(prompt_[(b * len + i) % prompt_.size()]);
        }
        for (std::size_t s = 0; s <= decode_steps; ++s) {
            if (s > 0)
                for (std::size_t b = 0; b < B; ++b) {
                    past[b] = len + s - 1;
                    lens[b] = 1;
                    if (!kv.append_token_slot(ids[b])) { out.error = "paged KV pool too small"; return false; }
                }
            PagedKVCache::PagedBatchView view;
            if (!kv.build_batch_view(ids, lens, past, view)) { out.error = "paged KV view failed"; return false; }
            const double t0 = wall_s();
            auto next = model_.forward_paged_batch(tokens, view.seq_lens, view.past_lens, view.block_tables,
                                                   view.max_blocks_per_seq, kv, {}, {}, planner_, pool_);
            const double ms = (wall_s() - t0) * 1e3;
            last_ms = ms;
            if (!next) { out.error = next.error().message; return false; }
            if (next->size() != B) { out.error = "wrong number of tokens"; return false; }
            if (late()) { out.out_of_time = true; return false; }
            tokens = *next;
            if (!timed) continue;
            if (s == 0) out.metrics.first_ms = ms;
            else        steps.push_back(ms);
            for (std::size_t b = 0; b < B; ++b, ++seen) {
                if (is_reference) reference_.tokens.push_back(tokens[b]);
                agree += tokens[b] == reference_.tokens[seen] ? 1 : 0;
                tokens[b] = reference_.tokens[seen]; // one different choice must not change the later ones
            }
        }
        return true;
    };
    // The server gives every sequence a part of device memory where the device can do that (continuous_scheduler.hpp)
    const auto start = [&] {
        model_.reset();
        if (plan.placement != Placement::CpuOnly && model_.reserve_slots(B, planner_) < B) model_.reset();
    };
    start();
    // Uploads and pipelines are not part of a request
    if (changed || is_reference) {
        if (!pass(is_reference ? 1 : 2, false)) { model_.reset(); return out; }
        if (!is_reference && best_batch_ms_ > 0.0 && last_ms * static_cast<double>(kServerSteps) > 2.0 * best_batch_ms_) {
            model_.reset();
            out.error = "pruned: warm decode alone exceeds twice the best measured batch";
            return out;
        }
    }
    start();
    const double t0 = wall_s();
    const bool ran = pass(kServerSteps, true);
    model_.reset();
    if (!ran) return out;
    out.repeat_s = (wall_s() - t0) * 1.6; // a later trial switches the plan back and warms up again
    out.metrics.step_ms = median_of(steps);
    std::sort(steps.begin(), steps.end());
    out.metrics.step_p95_ms = steps[std::min(steps.size() - 1, steps.size() * 95 / 100)];
    if (std::string why = model_.fallback_reason(); !why.empty()) { out.error = std::move(why); return out; }
    if (plan.placement == Placement::GpuResident && model_.executed_placement() != Placement::GpuResident) {
        out.error = "batches did not run on the resident engine";
        return out;
    }
    out.correct = static_cast<double>(agree) >= kMinTokenAgreement * static_cast<double>(seen);
    if (!out.correct) out.differs = std::to_string(agree) + " of " + std::to_string(seen) + " tokens agree";
    const double batch_ms = out.metrics.first_ms + out.metrics.step_ms * static_cast<double>(kServerSteps);
    if (out.correct && (best_batch_ms_ <= 0.0 || batch_ms < best_batch_ms_)) best_batch_ms_ = batch_ms;
    return out;
}

// Both plans decode the same sequence, taking turns every few tokens. One prompt serves a whole window.
TrialOutcome StrategyManager::interleaved_pair(const StrategyPlan& incumbent, const StrategyPlan& challenger, PairedTrial& p) {
    TrialOutcome out;
    const SamplingParams greedy{};
    const auto late = [&] { return now_s() > trial_deadline_s_; };
    apply(incumbent); // the model keeps this plan; only the planner's kernels change below
    if (pair_window_ != p.window || model_.kv_seq_len() + 2 * kMaxPairSteps > workload_.max_seq_len) {
        pair_window_ = 0;
        model_.reset();
        const double t0 = wall_s();
        auto tok = model_.prefill(prompt_, greedy, planner_, pool_);
        pair_first_ms_ = (wall_s() - t0) * 1e3;
        if (tok) tok = model_.decode_next(*tok, greedy, planner_, pool_); // carries the deferred KV export
        if (!tok) { out.error = tok.error().message; return out; }
        pair_token_  = *tok;
        pair_window_ = p.window;
    }
    std::vector<double> steps[2]; // incumbent, challenger
    std::size_t per_side = kPairBlock * 2;
    // Blocks in the order A B B A, so a steady drift cancels out
    for (std::size_t block = 0; block * kPairBlock < 2 * per_side; ++block) {
        const bool second = block % 4 == 1 || block % 4 == 2;
        const std::size_t side = (p.challenger_first ? 1 : 0) ^ (second ? 1 : 0);
        swap_kernels(side ? challenger : incumbent);
        for (std::size_t i = 0; i < kPairBlock && out.error.empty() && !out.out_of_time; ++i) {
            const double s0 = wall_s();
            auto tok = model_.decode_next(pair_token_, greedy, planner_, pool_);
            steps[side].push_back((wall_s() - s0) * 1e3);
            if (!tok) out.error = tok.error().message;
            else pair_token_ = *tok;
            out.out_of_time = late();
        }
        if (!out.error.empty() || out.out_of_time) break;
        if (block == 0) { // fast models take more steps, in whole A B B A rounds
            const double wanted = kPairDecodeS * 1e3 / std::max(1e-3, median_of(steps[side]));
            while (static_cast<double>(per_side) < wanted && per_side < kMaxPairSteps) per_side += kPairBlock * 2;
        }
    }
    swap_kernels(incumbent);
    if (!out.error.empty() || out.out_of_time) { pair_window_ = 0; model_.reset(); return out; }
    for (const std::size_t side : {std::size_t{0}, std::size_t{1}}) {
        TrialMetrics& m = side ? p.challenger : p.incumbent;
        m.first_ms = pair_first_ms_;
        m.step_ms  = median_of(steps[side]);
        std::sort(steps[side].begin(), steps[side].end());
        m.step_p95_ms = steps[side][std::min(steps[side].size() - 1, steps[side].size() * 95 / 100)];
    }
    out.correct = true;
    return out;
}

// ----------------------------------------------------------------------------
// Kernel parameters, measured on the model's own weights
// ----------------------------------------------------------------------------
std::vector<ShapeKernel> StrategyManager::tune_kernels(std::size_t token_threads, bool deep, double deadline_s) {
    std::vector<ShapeKernel> out;
    RuntimePlanner cpu = planner_; // trial policies must not leak into the planner in use
    cpu.clear_accelerator_hooks();
    cpu.clear_shape_policies();
    cpu.set_token_threads(token_threads);
    const HardwareProfile& hw = planner_.hw();

    const std::vector<std::size_t> order = workload_.by_cost();
    double bytes_left = 0.0;
    for (const std::size_t i : order) bytes_left += workload_.ops[i].bytes_per_forward();

    for (const std::size_t i : order) {
        const OperatorShape& op = workload_.ops[i];
        const double share = bytes_left > 0.0 ? op.bytes_per_forward() / bytes_left : 1.0;
        bytes_left -= op.bytes_per_forward();
        // Operators that are a negligible part of a token cannot change the result measurably
        if (!deep && op.bytes_per_forward() < 0.02 * workload_.decode_bytes()) continue;
        const double start = now_s();
        const double stop  = start + (deadline_s - start) * std::clamp(share, 0.0, 1.0);

        const CpuDtypeKernelPolicy incumbent = planner_.policy(op.fmt);
        std::vector<KernelCandidate> cands;
        const std::size_t cores = std::min(hw.max_tuned_threads(), pool_.num_workers());
        const std::size_t planned = cpu.plan_linear_for_format(1, op.N, op.K, op.fmt, op.row_bytes, op.stream_row_bytes).num_threads;
        const std::size_t fast = hw.p_core_count; // the pool puts these workers first
        if (op.fmt == WeightFormat::F16) {
            GemvSearchSpace space;
            if (planned < cores && token_threads == 0) space.threads = {0, cores}; // else the team was measured already
            if (fast > 0 && fast < cores && fast != planned && token_threads == 0) space.threads.push_back(fast);
            if (deep) space.distances = {256, 512, 1024};
            if (!deep) {
                space.unroll = {8}; space.hints = {PrefetchHint::T0}; space.distances = {512};
                space.direct_bf16 = false;
            }
            cands = gemv_candidates(incumbent, space);
            // Two weight matrices in one operator: one after the other, or in turns every few rows
            if (op.stream_row_bytes > op.row_bytes) add_stream_orders(cands, deep);
        } else {
            cands.push_back({incumbent, "incumbent", true});
            for (const std::size_t t : thread_counts(cores, fast)) {
                if (t == planned || (!deep && token_threads > 0)) continue; // what the incumbent already does
                CpuDtypeKernelPolicy p = incumbent;
                p.gemv_threads = t;
                if (!(p == incumbent)) cands.push_back({p, "t" + std::to_string(t), false});
            }
        }
        if (cands.size() < 2) continue;

        // Enough consecutive layers per sample that no candidate finds its weights in cache
        const double one = static_cast<double>(op.N) * static_cast<double>(op.stream_row_bytes);
        const std::size_t n = std::clamp<std::size_t>(
            static_cast<std::size_t>(std::ceil(2.0 * static_cast<double>(hw.l3_bytes) / std::max(1.0, one))), 1, op.per_forward);
        std::size_t at = 0;
        const auto measure = [&](std::size_t c) {
            cpu.set_shape_policy(op.fmt, op.N, op.K, true, cands[c].policy);
            const double s = model_.time_operator(op, at, n, cpu, pool_);
            at += n;
            return s;
        };
        JointSearchOptions search;
        search.min_gain = kMinKernelGain;
        if (deep) search.final_pairs = 9;
        const JointSearchResult r = joint_search(cands, measure, [&] { return stop - now_s(); }, search);
        report_.kernel_trials += r.trials;
        report_.kernels.push_back({op.role, cands[r.winner].label, op.N, op.K, cands.size(), r.trials, r.gain, r.completed});
        if (r.completed && r.winner != 0) out.push_back({op.fmt, op.N, op.K, true, cands[r.winner].policy});
        // Later shapes are measured with the kernels chosen so far
        cpu.set_shape_policy(op.fmt, op.N, op.K, true, cands[r.completed ? r.winner : 0].policy);
    }
    return out;
}

// Threads for prompts. Prompts are limited by arithmetic, so all their operators want the same team: it is judged on one
// layer's worth of them. More cores are not always faster: the slowest one can hold up every operator.
std::size_t StrategyManager::tune_prompt_threads(double deadline_s) {
    const HardwareProfile& hw = planner_.hw();
    const std::size_t cores = std::min(hw.max_tuned_threads(), pool_.num_workers());
    if (cores < 2) return 0;
    RuntimePlanner cpu = planner_;
    cpu.clear_accelerator_hooks();
    std::vector<std::size_t> values{0};
    std::vector<KernelCandidate> cands{{{}, "t" + std::to_string(cores), true}};
    for (const std::size_t t : thread_counts(cores, hw.p_core_count))
        if (t < cores) { values.push_back(t); cands.push_back({{}, "t" + std::to_string(t), false}); }
    const std::size_t batch = std::clamp<std::size_t>(prompt_.size(), 32, 128);
    const auto measure = [&](std::size_t c) { // always the first layer: its weights stay in memory, and arithmetic is the limit
        cpu.set_prompt_threads(values[c]);
        double s = 0.0;
        for (const OperatorShape& op : workload_.ops)
            if (!op.last_token_only) s += model_.time_operator(op, 0, 1, cpu, pool_, batch) * static_cast<double>(op.per_forward);
        return s;
    };
    (void)measure(0); // loads and packs the weights; not counted
    JointSearchOptions search;
    search.min_gain = kMinKernelGain;
    const JointSearchResult r = joint_search(cands, measure, [&] { return deadline_s - now_s(); }, search);
    report_.kernel_trials += r.trials;
    report_.kernels.push_back({"prompt_threads", cands[r.winner].label, 0, 0, cands.size(), r.trials, r.gain, r.completed});
    return r.completed ? values[r.winner] : 0;
}

// Threads for the linear layers of single tokens. They all wait for the same memory, so the team is judged on whole layers: measured
// alone, one operator hides what the next one gains. The output layer is left out, it is one long read that would hide the rest.
std::size_t StrategyManager::tune_token_threads(double deadline_s, double& token_s) {
    const HardwareProfile& hw = planner_.hw();
    const std::size_t cores = std::min(hw.max_tuned_threads(), pool_.num_workers());
    if (cores < 3) return 0;
    RuntimePlanner cpu = planner_;
    cpu.clear_accelerator_hooks();
    cpu.clear_shape_policies();
    cpu.set_token_threads(0);
    double bytes = 0.0; // of one layer
    std::size_t layers = 0;
    for (const OperatorShape& op : workload_.ops) {
        if (op.last_token_only) continue;
        bytes += op.bytes_per_forward();
        layers = std::max(layers, op.per_forward);
    }
    if (bytes <= 0.0) return 0;
    layers = std::max<std::size_t>(2, layers);
    bytes /= static_cast<double>(layers);
    std::vector<std::size_t> values{0};
    std::vector<KernelCandidate> cands{{{}, "t" + std::to_string(cores), true}};
    for (const std::size_t t : token_thread_counts(cores, hw.p_core_count)) { values.push_back(t); cands.push_back({{}, "t" + std::to_string(t), false}); }
    std::size_t at = 0, n = layers;
    const auto measure = [&](std::size_t c) {
        cpu.set_token_threads(values[c]);
        double s = 0.0;
        for (std::size_t i = 0; i < n; ++i, ++at)
            for (const OperatorShape& op : workload_.ops)
                if (!op.last_token_only && at % layers < op.per_forward) s += model_.time_operator(op, at % layers, 1, cpu, pool_); // what a token reads
        return s;
    };
    (void)measure(0); // loads the weights; not counted
    // A sample has to be long, the effect is smaller than the noise of a millisecond. And none may find its weights in the cache.
    const double layer_s = measure(0) / static_cast<double>(layers);
    const double least = std::max(2.0 * static_cast<double>(hw.l3_bytes) / bytes, layer_s > 0.0 ? 0.02 / layer_s : 0.0);
    n = std::clamp<std::size_t>(static_cast<std::size_t>(std::ceil(least)), 2, layers);
    JointSearchOptions search;
    search.min_gain = 0.01; // cores that add nothing cost power
    search.finalists = 3;   // neighbours differ by less than the noise of one sample
    search.final_pairs = 15;
    search.min_win_ratio = 0.65; // of more pairs: a gain of 5% is as large as the noise of one sample
    const JointSearchResult r = joint_search(cands, measure, [&] { return deadline_s - now_s(); }, search);
    report_.kernel_trials += r.trials;
    // With the output layer, at the same bytes per second
    token_s = r.median_s[0] / static_cast<double>(n) * static_cast<double>(workload_.decode_bytes()) / bytes;
    report_.kernels.push_back({"token_threads", cands[r.winner].label, 0, 0, cands.size(), r.trials, r.gain, r.completed});
    return r.completed ? values[r.winner] : 0;
}

// A plan that leaves cores out may have been measured while another program was using them. Then nothing gets slower when
// they are free again, so the drift monitor cannot notice. This does: a few paired samples against all cores, on the
// operators themselves. At most half a second after the weights are in memory, and nothing for plans that use every core.
bool StrategyManager::idle_cores_would_help(const StrategyPlan& plan) {
    const std::size_t cores = std::min(planner_.hw().max_tuned_threads(), pool_.num_workers());
    const auto fewer = [&](std::size_t t) { return t > 0 && t < cores; };
    RuntimePlanner chosen = planner_;
    chosen.clear_accelerator_hooks();
    chosen.clear_shape_policies();
    chosen.set_prompt_threads(plan.prompt_threads);
    chosen.set_token_threads(plan.token_threads);
    for (const ShapeKernel& k : plan.kernels) chosen.set_shape_policy(k.fmt, k.N, k.K, k.single_token, k.policy);
    RuntimePlanner all = chosen;
    all.set_prompt_threads(0);
    all.set_token_threads(0);
    for (ShapeKernel k : plan.kernels) {
        if (fewer(k.policy.gemv_threads)) k.policy.gemv_threads = cores;
        all.set_shape_policy(k.fmt, k.N, k.K, k.single_token, k.policy);
    }
    const auto clearly_faster = [&](std::size_t batch, auto&& affected) {
        constexpr int kPairs = 5;
        constexpr double kSeconds = 0.25;
        std::vector<double> gains;
        std::size_t at = 0;
        const auto sample = [&](const RuntimePlanner& pl) {
            double s = 0.0;
            for (const OperatorShape& op : workload_.ops)
                if (affected(op)) s += model_.time_operator(op, batch > 1 ? 0 : at, 1, pl, pool_, batch) * static_cast<double>(op.per_forward);
            ++at; // a single token reads other weights than the sample before: they must not come from the cache
            return s;
        };
        for (const OperatorShape& op : workload_.ops) // loads the weights; not counted
            if (affected(op)) (void)model_.time_operator(op, 0, batch > 1 ? 1 : op.per_forward, all, pool_, batch);
        const double stop = now_s() + kSeconds;
        for (int i = 0; i < kPairs && now_s() < stop; ++i) {
            const bool swap = i % 2 != 0;
            const double first = sample(swap ? chosen : all), second = sample(swap ? all : chosen);
            const double a = swap ? second : first, c = swap ? first : second;
            if (a > 0.0 && c > 0.0) gains.push_back(1.0 - a / c);
        }
        return gains.size() >= 3 && median_of(gains) > 0.08 &&
               std::count_if(gains.begin(), gains.end(), [](double g) { return g > 0.0; }) + 1 >= static_cast<std::ptrdiff_t>(gains.size());
    };
    if (fewer(plan.prompt_threads) && clearly_faster(64, [](const OperatorShape& op) { return !op.last_token_only; })) return true;
    if (fewer(plan.token_threads)) return clearly_faster(1, [](const OperatorShape& op) { return !op.last_token_only; });
    return std::any_of(plan.kernels.begin(), plan.kernels.end(), [&](const ShapeKernel& k) { return fewer(k.policy.gemv_threads); }) &&
           clearly_faster(1, [&](const OperatorShape& op) {
               return std::any_of(plan.kernels.begin(), plan.kernels.end(), [&](const ShapeKernel& k) {
                   return fewer(k.policy.gemv_threads) && k.fmt == op.fmt && k.N == op.N && k.K == op.K;
               });
           });
}

// Dispatch granularity of the thread pool. It is shared by all operators, so it is judged on a
// whole forward pass worth of them.
std::size_t StrategyManager::tune_stealing(const std::vector<ShapeKernel>& kernels, std::size_t token_threads, double deadline_s) {
    RuntimePlanner cpu = planner_;
    cpu.set_token_threads(token_threads);
    cpu.clear_accelerator_hooks();
    cpu.clear_shape_policies();
    for (const ShapeKernel& k : kernels) cpu.set_shape_policy(k.fmt, k.N, k.K, k.single_token, k.policy);
    std::vector<KernelCandidate> cands;
    std::vector<std::size_t> values{profile_stealing_};
    cands.push_back({{}, "steal", true});
    for (const std::size_t v : {std::size_t{1}, std::size_t{2}, std::size_t{4}, std::size_t{8}})
        if (v != profile_stealing_) { values.push_back(v); cands.push_back({{}, "steal", false}); }
    const std::size_t before = pool_.steal_subchunks();
    const auto measure = [&](std::size_t c) {
        pool_.set_steal_subchunks(values[c]);
        double s = 0.0;
        for (const OperatorShape& op : workload_.ops) s += model_.time_operator(op, 0, op.per_forward, cpu, pool_);
        return s;
    };
    JointSearchOptions search;
    search.min_gain = kMinKernelGain;
    const JointSearchResult r = joint_search(cands, measure, [&] { return deadline_s - now_s(); }, search);
    report_.kernel_trials += r.trials;
    pool_.set_steal_subchunks(before);
    return r.completed && r.winner != 0 ? values[r.winner] : 0;
}

// Every LM-head row in full, or only the rows that an error bound cannot rule out. Both give the same token.
bool StrategyManager::tune_head(const std::vector<ShapeKernel>& kernels, std::size_t token_threads, bool deep, double deadline_s) {
    const auto op = std::find_if(workload_.ops.begin(), workload_.ops.end(), [](const OperatorShape& o) { return o.last_token_only; });
    if (op == workload_.ops.end() || now_s() >= deadline_s) return false;
    HeadScreen* screen = model_.head_screen(pool_);
    if (!screen) return false;
    RuntimePlanner cpu = planner_;
    cpu.clear_accelerator_hooks();
    cpu.clear_shape_policies();
    cpu.set_token_threads(token_threads);
    for (const ShapeKernel& k : kernels) cpu.set_shape_policy(k.fmt, k.N, k.K, k.single_token, k.policy);
    // The rows a screen leaves depend on the hidden state, so both sides are timed on those of a few generated tokens
    model_.reset();
    const double stop = std::min(deadline_s, now_s() + 0.5);
    auto tok = model_.prefill(std::span(prompt_).first(std::min<std::size_t>(16, prompt_.size())), SamplingParams{}, cpu, pool_);
    for (int i = 0; i < 7 && tok && now_s() < stop; ++i) tok = model_.decode_next(*tok, SamplingParams{}, cpu, pool_);
    model_.reset();
    const std::vector<KernelCandidate> cands{{{}, "all rows", true}, {{}, "screened", true}};
    std::size_t calls[2] = {0, 0};
    const auto measure = [&](std::size_t c) {
        cpu.set_head_screen(c ? screen : nullptr);
        return model_.time_operator(*op, calls[c]++, 1, cpu, pool_);
    };
    JointSearchOptions search;
    search.min_gain = kMinKernelGain;
    search.final_pairs = deep ? 21 : 9;
    const JointSearchResult r = joint_search(cands, measure, [&] { return deadline_s - now_s(); }, search);
    report_.kernel_trials += r.trials;
    report_.kernels.push_back({"greedy_head", cands[r.winner].label, op->N, op->K, cands.size(), r.trials, r.gain, r.completed});
    return r.completed && r.winner == 1;
}

// ----------------------------------------------------------------------------
// Placement candidates
// ----------------------------------------------------------------------------
// Project a sequence of kernels independently. Using the first tensor's dtype
// for the whole graph loses mixed output heads and quantized projections.
static RooflineEstimate project_phase(const ModelWorkload& w, const HardwareProfile& hw,
                                      const hal::AcceleratorProfile* acc, bool hybrid,
                                      std::size_t tokens, bool decode, double measured = 0) {
    std::vector<std::pair<PhaseWork, DeviceRates>> parts;
    const auto rates = [&](const OperatorShape* op, bool device) {
        const auto* dtype = op ? hw.find_dtype(weight_format_profile_key(op->fmt)) : nullptr;
        DeviceRates r;
        if (!device) {
            r.peak_gflops = std::max(hw.peak_gflops, hw.vnni_peak_gflops);
            r.peak_gbps = std::max(hw.mem_bw_gbps, hw.best_read_gbps("cpu", "dram"));
            r.sustained_gflops = dtype && dtype->cpu_prefill_gflops > 0 ? dtype->cpu_prefill_gflops : hw.peak_gflops;
            r.sustained_gbps = dtype && decode && dtype->cpu_decode_gbps > 0 ? dtype->cpu_decode_gbps : hw.mem_bw_gbps;
        } else {
            const auto& ap = *acc;
            const bool here = dtype && dtype->gpu.tuned && hal::backend_name_matches(dtype->gpu.best_backend, ap.caps.backend);
            r.peak_gflops = std::max({ap.peak_fp16_gflops, ap.peak_fp32_gflops, ap.peak_bf16_gflops});
            r.peak_gbps = ap.mem_bw_gbps;
            r.sustained_gflops = here && dtype->gpu_prefill_gflops > 0 ? dtype->gpu_prefill_gflops : r.peak_gflops;
            r.sustained_gbps = here && decode && dtype->gpu_decode_gbps > 0 ? dtype->gpu_decode_gbps : r.peak_gbps;
        }
        r.peak_gflops = std::max(r.peak_gflops, r.sustained_gflops);
        r.peak_gbps = std::max(r.peak_gbps, r.sustained_gbps);
        return r;
    };
    const bool on_device = acc && !(hybrid && decode);
    const std::string device = on_device ? hal::backend_kind_name(acc->caps.backend) : "cpu";
    double overhead = on_device ? (acc->launch_latency_us + acc->sync_latency_us) / 1e3 : 0;
    const double kv_write = static_cast<double>(w.kv_bytes_per_token) * (decode ? 1 : tokens);
    if (hybrid && on_device) {
        const auto bw = acc->kv_export_bw_gbps > 0 ? acc->kv_export_bw_gbps : acc->d2h_bw_gbps;
        if (bw > 0) overhead += kv_write / bw / 1e6 + acc->kv_export_fixed_us / 1e3;
    }
    parts.push_back({{device, w.attention_flops(tokens, decode),
                      kv_write + (decode ? w.kv_read_bytes(tokens) : 0), overhead}, rates(nullptr, on_device)});
    for (const auto& op : w.ops) {
        const bool gpu = on_device && !(hybrid && op.last_token_only);
        parts.push_back({{gpu ? device : "cpu", op.flops_per_forward(decode ? 1 : tokens),
                          op.bytes_per_forward(), 0}, rates(&op, gpu)});
    }
    auto e = estimate_sequential(decode ? "decode" : "prefill", parts, measured);
    e.device = device + (hybrid && on_device ? " + cpu" : "");
    return e;
}

PlanningInput StrategyManager::planning_input(bool deep, const StrategyPlan& reference) const {
    PlanningInput in;
    const HardwareProfile& hw = planner_.hw();
    in.device_mask     = mask_;
    in.allow_unbounded = deep;
    in.layers          = workload_.layers;
    in.kv_bytes        = workload_.kv_bytes_per_token * workload_.max_seq_len;
    in.workspace_bytes = std::size_t{64} << 20;
    double layer_bytes = 0.0;
    for (const OperatorShape& o : workload_.ops) {
        if (o.last_token_only) in.lm_head_bytes += static_cast<std::size_t>(o.bytes_per_forward());
        else layer_bytes += o.bytes_per_forward();
    }
    in.layer_bytes = workload_.layers ? static_cast<std::size_t>(layer_bytes) / workload_.layers : 0;

    const auto predict = [&](const hal::AcceleratorProfile* ap, bool hybrid) {
        TrialMetrics m;
        m.first_ms = project_phase(workload_, hw, ap, hybrid, prompt_.size(), false).predicted_ms;
        m.step_ms = project_phase(workload_, hw, ap, hybrid, prompt_.size(), true).predicted_ms;
        return m;
    };
    in.predicted_cpu = predict(nullptr, false);

    if (!hetero_) return in;
    const auto backends = hal::BackendRegistry::instance().available_backends();
    std::vector<hal::AcceleratorCaps> all_caps;
    for (const auto* b : backends) all_caps.push_back(b->caps());
    const auto physical = group_physical_devices(hw.cpu_vendor, hw.cpu_model, all_caps);
    for (const auto* b : backends) {
        const auto& caps = b->caps();
        if (b->device_class() == hal::DeviceClass::CPU) continue;
        AcceleratorOption d;
        d.backend      = hal::backend_kind_name(b->kind());
        const std::string api = d.backend + ":" + std::to_string(caps.device_index);
        for (const auto& dev : physical)
            if (std::find(dev.backends.begin(), dev.backends.end(), api) != dev.backends.end()) d.physical_id = dev.id;
        d.device_index = caps.device_index;
        d.device_bit   = b->device_class() == hal::DeviceClass::NPU ? kNpuBit : kGpuBit;
        d.free_bytes   = b->free_memory_bytes();
        d.supports_weights = hal::has_resident_engine(b->kind()) && !workload_.ops.empty();
        for (const OperatorShape& o : workload_.ops) {
            const bool decoded = hal::resident_format_decoded(b->kind(), o.fmt, o.K);
            const bool ok = decoded || hal::resident_format_supported(b->kind(), o.fmt, o.K);
            if (decoded && !o.last_token_only && o.row_bytes > 0)
                d.decoded_bytes += static_cast<std::size_t>(o.bytes_per_forward() * (2.0 * static_cast<double>(o.K) / static_cast<double>(o.row_bytes) - 1.0));
            if (o.last_token_only) d.supports_lm_head = ok;
            else d.supports_weights = d.supports_weights && ok;
        }
        d.supports_kv_dtype  = workload_.kv_dtype == "bf16";
        d.supports_kv_export = hal::resident_exports_kv(b->kind());
        // Moving the weights to a second API of a device costs an upload nobody can interrupt
        d.bounded_trials = d.backend == reference.backend && d.device_index == reference.device_index;
        // A resolved full placement already owns its allocations. A second
        // free-memory sample cannot be used to reject that same allocation.
        if (d.bounded_trials && reference.placement == Placement::GpuResident &&
            reference.gpu_layers == in.layers && d.free_bytes) {
            const auto live = in.layers * in.layer_bytes + in.kv_bytes + in.workspace_bytes
                            + (reference.lm_head_on_gpu ? in.lm_head_bytes : 0);
            d.free_bytes = std::max(d.free_bytes, live);
        }
        for (const auto& ap : hw.accelerators) {
            if (ap.caps.backend != b->kind() || ap.caps.device_index != caps.device_index) continue;
            d.predicted_resident = predict(&ap, false);
            d.predicted_hybrid = predict(&ap, true);
        }
        in.accelerators.push_back(std::move(d));
    }
    return in;
}

// What the batched path does without a server strategy when accelerators are allowed
StrategyPlan StrategyManager::server_reference() const {
    StrategyPlan p;
    if (!hetero_ || (!hetero_->gpu_allowed() && !hetero_->npu_allowed())) return p;
    const auto& caps = hetero_->gpu_allowed() ? hetero_->gpu_profile().caps : hetero_->npu_profile().caps;
    p.placement    = Placement::PerOperator;
    p.backend      = hal::backend_kind_name(caps.backend);
    p.device_index = caps.device_index;
    return p;
}

// Placements that the batched path can execute: CPU, operators shared with a GPU, or a resident engine with a paged cache
CandidateSet StrategyManager::server_candidates(CandidateSet text, const StrategyPlan& reference, bool deep) const {
    CandidateSet out;
    out.rejected = std::move(text.rejected);
    for (StrategyCandidate& c : text.feasible) {
        const bool resident = c.plan.placement == Placement::GpuResident && c.plan.lm_head_on_gpu &&
                              hal::resident_serves_batches(hal::parse_backend_kind(c.plan.backend));
        if (c.plan.placement == Placement::CpuOnly || resident) out.add(std::move(c));
        else if (c.plan.placement == Placement::GpuResident) out.rejected.push_back({c.label, "no paged KV cache on this backend"});
    }
    if (reference.uses_accelerator()) out.add({reference, plan_label(reference), false, {}});
    if (!hetero_ || !hetero_->gpu_allowed()) return out;
    for (const auto* b : hal::BackendRegistry::instance().available_backends()) {
        if (b->device_class() != hal::DeviceClass::GPU) continue;
        StrategyPlan p;
        p.placement    = Placement::PerOperator;
        p.backend      = hal::backend_kind_name(b->kind());
        p.device_index = b->caps().device_index;
        const std::string label = p.backend + ":" + std::to_string(p.device_index) + " per operator";
        if (!deep && (p.backend != reference.backend || p.device_index != reference.device_index))
            out.rejected.push_back({label, "trial time is unbounded: deep tuning only"});
        else out.add({p, label, false, {}});
    }
    return out;
}

// Runs before the text stage and shares its startup budget
Status StrategyManager::start_server(TuneMode mode) {
    const double t0 = wall_s();
    const std::string text_key = report_.key;
    // The report of single requests, when they were tuned before
    auto text_note = std::exchange(report_.note, {});
    auto text_candidates = std::exchange(report_.candidates, {});
    auto text_rejected   = std::exchange(report_.rejected, {});
    auto text_decision   = std::exchange(report_.decision, {});
    serving_ = true;
    report_.key = report_.server_key = key_for(opts_.prompt_tokens);
    load_server();
    Status st;
    if (mode == TuneMode::Verify || (mode == TuneMode::Auto && server_ && server_->explored)) {
        report_.note = server_ ? "using the stored strategy" : "no stored strategy";
    } else if (mode != TuneMode::Deep && used_s_ > 0.7 * opts_.startup_budget_s) {
        report_.note = "single requests used the startup budget: batches run their plan and are tuned at the next start";
    } else {
        st = tune(mode, false);
    }
    serving_ = false;
    report_.key         = text_key;
    report_.server_note = std::exchange(report_.note, std::move(text_note));
    report_.server_candidates = std::exchange(report_.candidates, std::move(text_candidates));
    report_.server_rejected   = std::exchange(report_.rejected, std::move(text_rejected));
    report_.decision = std::move(text_decision);
    apply_default();
    used_s_ += wall_s() - t0;
    return st;
}

// ----------------------------------------------------------------------------
// Decision
// ----------------------------------------------------------------------------
Status StrategyManager::save(StrategyRecord& rec, bool new_plan) {
    rec.measured_prompt = prompt_.size();
    rec.hardware_fp     = hardware_fp_;
    rec.model_fp        = model_fp_;
    rec.weight_dtype    = weight_dtype_;
    rec.kv_dtype        = workload_.kv_dtype;
    rec.device_mask     = mask_;
    rec.kernel_revision = kKernelRevision;
    if (new_plan || rec.created_utc.empty()) rec.created_utc = utc_now();
    if (store_.root().empty()) return {};
    auto v = record_to_json(rec);
    // The bucket record is a resumable search journal. Only the committed
    // snapshot contains both routes and backend choices.
    auto st = new_plan ? store_.promote(report_.key, v, revision_) : store_.update(report_.key, v, revision_);
    if (st) ++revision_;
    return st;
}

// Prepared snapshots have their own revision history. A partial search or a
// cancelled preparation never overwrites the last complete manifest.
std::string StrategyManager::prepared_key() const {
    return "prepared-" + Fingerprint{}.add(key_for(1)).add(workload_.max_seq_len)
        .add(opts_.server_batch).hex();
}

// Kernels of a GPU depend on the GPU and the model, not on which other devices a plan may use. Taking over what another device mask
// found saves the search, and "all" cannot end up with slower kernels than "gpu".
void StrategyManager::borrow_gpu_kernels() {
    if (!(mask_ & kGpuBit)) return;
    for (std::uint8_t other = 1; other < 8; ++other) {
        if (other == mask_ || !(other & kGpuBit)) continue;
        const std::uint8_t own = std::exchange(mask_, other);
        const auto stored = store_.load(prepared_key());
        mask_ = own;
        const auto* rows = stored.active ? stored.active->get("routes") : nullptr;
        const auto* settings = stored.active ? stored.active->get("kernels") : nullptr;
        if (!rows || !rows->is_object() || !settings || !settings->is_object() || settings->as_object().empty()) continue;
        const bool valid = std::any_of(rows->as_object().begin(), rows->as_object().end(), [&](const auto& row) {
            const auto rec = record_from_json(row.second);
            return rec && stale_reason(*rec, hardware_fp_, model_fp_, weight_dtype_, workload_.kv_dtype, other).empty();
        });
        if (!valid) continue;
        for (const auto& [name, value] : settings->as_object())
            if (value.is_int() && value.as_int() >= 0 && value.as_int() <= 65535) model_.kernel_search->choices.try_emplace(name, static_cast<int>(value.as_int()));
        return;
    }
}

Status StrategyManager::restore_prepared(bool required) {
    const auto miss = [&](std::string reason) -> Status {
        if (!required) return {};
        return fail(ErrorCode::InvalidArgument, "Offline preparation required: " + reason);
    };
    const auto stored = store_.load(prepared_key());
    prepared_revision_ = stored.revision;
    if (!stored.warning.empty()) report_.warnings.push_back(stored.warning);
    if (!stored.active && !required) borrow_gpu_kernels();
    if (!stored.active) return miss("no compatible snapshot for this model and device mask");
    const auto* rows = stored.active->get("routes");
    const auto* settings = stored.active->get("kernels");
    if (!rows || !rows->is_object() || !settings || !settings->is_object()) return miss("invalid manifest");
    std::map<std::size_t, StrategyRecord> routes;
    for (const auto& [key, value] : rows->as_object()) {
        std::size_t n = 0;
        const auto parsed = std::from_chars(key.data(), key.data() + key.size(), n);
        if (parsed.ec != std::errc{} || parsed.ptr != key.data() + key.size() ||
            !n || n > workload_.max_seq_len) return miss("invalid prompt coverage");
        auto rec = record_from_json(value);
        if (!rec || rec->status != Validation::Validated || !rec->measured.valid() ||
            !stale_reason(*rec, hardware_fp_, model_fp_, weight_dtype_, workload_.kv_dtype, mask_).empty())
            return miss("stale or unverified route");
        routes.emplace(n, std::move(*rec));
    }
    if (routes.empty()) return miss("empty snapshot");
    KernelSearch::Choices choices;
    for (const auto& [name, value] : settings->as_object()) {
        if (!value.is_int() || value.as_int() < 0 || value.as_int() > 65535)
            return miss("invalid kernel choice");
        choices[name] = static_cast<int>(value.as_int());
    }
    model_.kernel_search->choices = std::move(choices);
    prepared_ = std::move(routes);
    if (required) {
        const auto& [n, rec] = *prepared_.begin();
        install(bucket_index(n), rec);
        on_request(n);
        report_.note = "using prepared routes without kernel search";
        report_.from_cache = true;
    }
    return {};
}

Status StrategyManager::prepare(Routes& updates) {
    if (store_.root().empty()) return fail(ErrorCode::IoError, "No strategy cache directory");
    auto lengths = opts_.prepare_lengths;
    // Revisit learned CUDA shapes on Deep, including a previously unseen
    // long prompt learned by Auto. One representative per bucket suffices.
    // Explicit preparation always runs every exact length requested.
    std::array<bool, kBuckets> seen{};
    for (auto n : lengths) seen[bucket_index(n)] = true;
    for (const auto& [n, rec] : updates) seen[bucket_index(n)] = true;
    for (auto it = prepared_.rbegin(); it != prepared_.rend(); ++it) {
        const auto& [n, rec] = *it;
        if (rec.plan.backend != "cuda" || n >= workload_.max_seq_len || seen[bucket_index(n)]) continue;
        lengths.push_back(n);
        seen[bucket_index(n)] = true;
    }
    for (const auto n : lengths) {
        if (!n || n >= workload_.max_seq_len || cancel_.load() || !model_.kernel_search->allowed())
            return fail(ErrorCode::InvalidArgument, "Incomplete preparation at prompt " + std::to_string(n));
        on_request(n);
        const auto* rec = active();
        if (!rec || rec->status != Validation::Validated || !rec->measured.valid())
            return fail(ErrorCode::InvalidArgument, "Preparation needs a validated strategy for " + std::to_string(n));
        std::vector<std::size_t> ids(n);
        const auto vocab = std::max<std::size_t>(1, workload_.vocab);
        for (std::size_t i = 0; i < n; ++i) ids[i] = (i * 7919 + 1013) % vocab;
        model_.reset();
        auto token = model_.prefill(ids, SamplingParams{}, planner_, pool_);
        const auto ran = model_.executed_placement();
        const auto intended = rec->plan.placement;
        if (token) token = model_.decode_next(*token, SamplingParams{}, planner_, pool_);
        const auto fallback = model_.fallback_reason();
        model_.reset();
        if (!token) return std::unexpected(token.error());
        if (ran != intended && intended != Placement::PerOperator && intended != Placement::NpuResident &&
            n >= rec->plan.gpu_prefill_min_seq)
            return fail(ErrorCode::BackendUnavailable, "Unexpected execution during preparation");
        if (!fallback.empty() || model_.kernel_search->interrupted || cancel_.load())
            return fail(ErrorCode::BackendUnavailable, "Preparation failed or interrupted: " + std::string(fallback));
        updates[n] = *rec;
    }
    return {};
}

// Publish once per completed search or newly observed shape. The revision
// comes from restore, never from a second read just before writing. A stale
// runtime cannot replace a more recent deep result.
Status StrategyManager::publish(Routes updates) {
    auto& search = *model_.kernel_search;
    if (updates.empty() || store_.root().empty() || search.interrupted || cancel_.load()) return {};
    json::Object rows, settings, snapshot;
    for (const auto& [n, rec] : prepared_)
        if (!updates.contains(n)) rows[std::to_string(n)] = record_to_json(rec);
    for (const auto& [n, rec] : updates) rows[std::to_string(n)] = record_to_json(rec);
    for (const auto& [name, choice] : search.choices) settings[name] = json::Value(choice);
    snapshot["kernels"] = json::Value(std::move(settings));
    snapshot["routes"] = json::Value(std::move(rows));
    if (cancel_.load()) return fail(ErrorCode::InvalidArgument, "Publication cancelled");
    auto st = store_.promote(prepared_key(), json::Value(std::move(snapshot)), prepared_revision_);
    if (st) {
        ++prepared_revision_;
        saved_trials_ = search.trials;
        for (auto& [n, rec] : updates) prepared_.insert_or_assign(n, std::move(rec));
    } else {
        learn_ = false;
    }
    return st;
}

void StrategyManager::complete_prefill(std::size_t tokens) {
    if (!learn_ || alternate_horizon_ || !tokens || tokens > workload_.max_seq_len ||
        (model_.kernel_search->trials == saved_trials_ && prepared_.contains(tokens))) return;
    const auto* rec = active();
    if (!rec || rec->status != Validation::Validated || !rec->measured.valid() ||
        !model_.fallback_reason().empty()) return;
    const auto intended = rec->plan.placement;
    if (model_.executed_placement() != intended && intended != Placement::PerOperator &&
        intended != Placement::NpuResident && tokens >= rec->plan.gpu_prefill_min_seq) return;
    try {
        if (auto st = publish({{tokens, *rec}}); !st) report_.warnings.push_back(st.error().message);
    } catch (const std::exception&) {
        // A filesystem exception cannot invalidate an already completed prefill.
        learn_ = false;
        report_.warnings.push_back("Unable to save the new prompt length");
    }
}

Status StrategyManager::select_request(std::size_t tokens, std::size_t outputs) {
    if (!opts_.validation_tokens.empty() && report_.mode != TuneMode::Offline) {
        const int b = nearest_[bucket_index(tokens)];
        if (b < 0 || table_[static_cast<std::size_t>(b)]->status != Validation::Validated)
            return fail(ErrorCode::BackendUnavailable, "No validated route for the trusted example");
    }
    if (report_.mode == TuneMode::Offline) {
        auto it = prepared_.find(tokens);
        if (it == prepared_.end() || (outputs && outputs - 1 > opts_.expected_decode_steps))
            return fail(ErrorCode::InvalidArgument, "Offline preparation required for prompt length " +
                        std::to_string(tokens) + " and requested output length");
        offline_prompt_ = tokens;
        install(bucket_index(tokens), it->second);
        applied_bucket_ = -1;
        on_request(tokens);
        return {};
    }
    alternate_horizon_ = false;
    const auto bucket = bucket_index(tokens);
    const auto exact = prepared_.find(tokens);
    const auto* baseline = exact != prepared_.end() ? &exact->second :
                           table_[bucket] ? &*table_[bucket] : nullptr;
    // If another run measured this exact output horizon, compare validated
    // plans for the same prompt bucket. Never swap a live KV sequence.
    if (!(short_cpu_ && tokens == kLogitsTokens) && outputs && outputs - 1 != opts_.expected_decode_steps && baseline &&
        report_.mode != TuneMode::Off && report_.mode != TuneMode::Verify) {
        const auto steps = outputs - 1;
        const auto key = key_for(tokens, steps);
        if (horizons_.size() >= 64) horizons_.clear();
        auto [it, fresh] = horizons_.try_emplace(key);
        if (fresh) {
            const auto stored = store_.load(key);
            if (stored.active) {
                auto alt = record_from_json(*stored.active);
                if (alt && alt->status == Validation::Validated && alt->measured.valid() &&
                    stale_reason(*alt, hardware_fp_, model_fp_, weight_dtype_, workload_.kv_dtype, mask_).empty())
                    it->second = std::move(*alt);
            }
        }
        const auto& alt = it->second;
        if (alt && request_ms(alt->measured, steps) < request_ms(baseline->measured, steps)) {
            alternate_horizon_ = true;
            request_plan_ = *alt;
            apply(alt->plan);
            applied_bucket_ = static_cast<int>(bucket);
            server_applied_ = false;
            return {};
        }
    }
    // Exact coverage must never install a special-case route for a neighbor
    // that merely rounds to the same bucket.
    if (exact != prepared_.end() && !(short_cpu_ && tokens == kLogitsTokens) &&
        (!table_[bucket] || table_[bucket]->status != Validation::Validated ||
         !(table_[bucket]->plan == exact->second.plan))) {
        request_plan_ = exact->second;
        apply(request_plan_->plan);
        applied_bucket_ = static_cast<int>(bucket);
        server_applied_ = false;
    } else on_request(tokens);
    return {};
}

bool StrategyManager::allow_decode() const noexcept {
    if (report_.mode != TuneMode::Offline) return true;
    const auto n = model_.kv_seq_len();
    return offline_prompt_ && n >= offline_prompt_ && n - offline_prompt_ < opts_.expected_decode_steps;
}

Status StrategyManager::start(TuneMode mode) {
    const double t0 = wall_s();
    cancel_.store(false, std::memory_order_relaxed);
    report_ = {};
    report_.mode = mode;
    short_cpu_.reset();
    horizons_.clear();
    prepared_.clear();
    prepared_revision_ = 0;
    calibrated_long_ = saved_trials_ = 0;
    learn_ = false;
    // Resident plans own CUDA graphs and shape maps. A mode switch must
    // rebuild these from the new search state, including on the same model.
    model_.invalidate_placement();
    auto& search = *model_.kernel_search;
    search = KernelSearch{};
    search.offline = mode == TuneMode::Offline;
    if (mode != TuneMode::Off) search.limit(mode == TuneMode::Deep ? opts_.deep_budget_s : opts_.startup_budget_s);
    report_.key  = key_for(opts_.prompt_tokens);
    monitor_.reset();
    for (auto& t : table_) t.reset();
    refresh_nearest();
    apply_default();
    if (!opts_.validation_tokens.empty() || !opts_.validation_logits.empty()) {
        if (opts_.validation_tokens.empty() || opts_.validation_tokens.size() > workload_.max_seq_len ||
            opts_.validation_logits.size() != workload_.vocab ||
            std::any_of(opts_.validation_tokens.begin(), opts_.validation_tokens.end(),
                        [&](auto id) { return id >= workload_.vocab; }) ||
            !(cosine(opts_.validation_logits, opts_.validation_logits) >= kMinLogitsCosine))
            return fail(ErrorCode::InvalidArgument, "Invalid trusted validation example");
        if (mode == TuneMode::Off || serves_batches())
            return fail(ErrorCode::InvalidArgument, "Trusted validation requires single-request strategy tuning");
    }
    if (mode == TuneMode::Offline) return restore_prepared(true);
    const bool persistent = (mode == TuneMode::Auto || mode == TuneMode::Deep || mode == TuneMode::Quick) && !serves_batches();
    if (persistent) (void)restore_prepared(false);
    if (serves_batches() && mode == TuneMode::Auto) load_server_kernels();
    if (mode == TuneMode::Off) { report_.note = "tuning is off: automatic placement and profile kernels"; return {}; }
    if (workload_.ops.empty() && !opts_.validation_tokens.empty())
        return fail(ErrorCode::InvalidArgument, "Model cannot validate a trusted example");
    if (workload_.ops.empty()) { report_.note = "this model type cannot be planned yet, using the default"; return {}; }

    load_table();
    if (mode == TuneMode::Deep && persistent) search.incumbents.swap(search.choices);
    used_s_ = 0.0;
    server_.reset();
    const auto serve = [&] {
        if (!serves_batches()) return;
        if (auto served = start_server(mode); !served) report_.warnings.push_back("server strategy: " + served.error().message);
    };
    // Batches matter most to a server, so they are tuned first. But where the resident engine of a device serves them, single
    // requests come first: they check the device against the CPU, and batches then start from a verified plan that is already loaded.
    // On the CPU alone too: there is only one plan for batches, and what makes single tokens fast has to be searched.
    const bool text_first = serves_batches() && (mask_ == kCpuBit || (hetero_ && hetero_->gpu_allowed() &&
                                                                      hal::resident_serves_batches(hetero_->gpu_profile().caps.backend)));
    if (!text_first) serve();
    const double text_start = wall_s();
    const std::string drift_key = report_.key + "-drift";
    const auto& cur = table_[bucket_index(opts_.prompt_tokens)];
    const bool drifted = store_.load_document("models", drift_key).has_value() ||
                         (mode == TuneMode::Auto && cur && !cur->contested && idle_cores_would_help(cur->plan));
    Status st;
    if (mode == TuneMode::Auto && cur && cur->explored && !drifted) {
        report_.from_cache = true;
        report_.note = "using the stored strategy";
    } else if (mode != TuneMode::Verify && mode != TuneMode::Deep && used_s_ > 0.7 * opts_.startup_budget_s) {
        report_.note = "batched serving used the startup budget: single requests are tuned at the next start";
    } else {
        st = mode == TuneMode::Verify ? verify() : tune(mode, drifted);
        if (st && drifted && mode != TuneMode::Verify) store_.remove_document("models", drift_key);
    }
    if (text_first) {
        used_s_ = wall_s() - text_start;
        serve();
    }
    const bool primary_verified = cur && cur->status == Validation::Validated && cur->measured.valid() &&
        std::any_of(report_.candidates.begin(), report_.candidates.end(), [&](const auto& c) {
            return c.state == CandidateState::Measured && c.plan == cur->plan;
        });
    if (st && mode == TuneMode::Deep && !serves_batches() && primary_verified)
        calibrate_long_prompt(t0 + opts_.deep_budget_s);
    report_.cancelled = cancel_.load(std::memory_order_relaxed);
    reference_ = {};
    cpu_logits_ = {};
    validation_prompts_.clear();
    applied_bucket_ = -1;
    if (nearest_[bucket_index(opts_.prompt_tokens)] >= 0) on_request(opts_.prompt_tokens);
    else apply_default();
    // Other prompt lengths may use the screened head: keep it, so that no request has to wait for it
    const bool keep_head = std::any_of(table_.begin(), table_.end(), [](const auto& r) { return r && r->plan.screened_head; });
    if (!keep_head) model_.release_head_screen();
    else (void)model_.head_screen(pool_);
    // A CPU-only winner must not keep a copy of the weights on the accelerator
    if (const StrategyRecord* a = active(); a && report_.measured && a->plan.placement == Placement::CpuOnly)
        model_.invalidate_placement();
    model_.reset();
    expect_measured();
    on_server_batch();
    if (st && !opts_.validation_tokens.empty() &&
        (!active() || active()->status != Validation::Validated))
        st = fail(ErrorCode::BackendUnavailable, "No validated route for the trusted example: " + report_.note);
    Routes updates;
    if (st && !serves_batches()) {
        st = check_short_route(report_.measured && mode != TuneMode::Verify, &updates);
        applied_bucket_ = -1;
        on_request(opts_.prompt_tokens);
        model_.reset();
    }
    const bool explicit_prep = mode == TuneMode::Deep && !opts_.prepare_lengths.empty();
    if (st && persistent && !cancel_.load()) {
        // Trials run at the rounded (and possibly context-clamped) size.
        // A hint by itself is not proof of coverage at its exact length.
        const bool migrate = report_.from_cache && prepared_.empty() && cur &&
            cur->status == Validation::Validated && cur->measured.valid() &&
            (cur->plan.placement == Placement::CpuOnly || !search.choices.empty());
        if (primary_verified || migrate) {
            const auto n = cur->measured_prompt ? cur->measured_prompt : length_bucket(opts_.prompt_tokens);
            updates[n] = *cur;
            if (calibrated_long_) updates[calibrated_long_] = *table_[bucket_index(calibrated_long_)];
            if (short_cpu_) updates[kLogitsTokens] = *short_cpu_;
        }
        if (mode == TuneMode::Deep && !primary_verified && (explicit_prep || !prepared_.empty())) {
            st = fail(ErrorCode::BackendUnavailable, "Deep tuning could not revalidate a placement");
        } else if (explicit_prep || (mode == TuneMode::Deep && !search.incumbents.empty())) {
            st = prepare(updates);
            on_request(opts_.prompt_tokens);
        }
    }
    report_.cancelled = cancel_.load();
    if (persistent && st && !search.interrupted && !report_.cancelled) {
        search.choices.merge(search.incumbents);
        search.incumbents.clear();
        learn_ = !store_.root().empty();
        if (auto saved = publish(std::move(updates)); !saved) {
            if (mode == TuneMode::Deep) st = saved;
            else report_.warnings.push_back(saved.error().message);
        }
    } else if (persistent) {
        // Discard partial backend timings and the resident copies that used
        // them. Reload only the last complete generation.
        model_.invalidate_placement();
        search.choices.clear();
        search.incumbents.clear();
        search.interrupted = false;
        (void)restore_prepared(false);
        if (st && (explicit_prep || (mode == TuneMode::Deep && !report_.cancelled)))
            st = fail(ErrorCode::InvalidArgument, "Incomplete preparation");
        if (st && !report_.cancelled) {
            learn_ = !store_.root().empty();
            report_.warnings.push_back("Incomplete backend search discarded, missing kernels will tune on demand");
        }
    }
    // The startup budget bounds startup only. A new CUDA bucket gets its
    // original one-time search on first use, even on a warm cache hit.
    search.deadline = (persistent || mode == TuneMode::Auto || mode == TuneMode::Deep)
        ? KernelSearch::Clock::time_point::max() : KernelSearch::Clock::now();
    report_.seconds = wall_s() - t0 - report_.setup_s;
    return st;
}

// A short GEMM can have different numerical behavior from both the GEMV
// and the long-prompt kernels. Validate a second contiguous vocabulary block
// independently. A failure restricts only the tested length, never its neighbors.
Status StrategyManager::check_short_route(bool measure, Routes* updates) {
    constexpr auto n = kLogitsTokens;
    if (!(mask_ & kCpuBit) || !opts_.benchmark_pin.empty() || workload_.max_seq_len <= n ||
        workload_.vocab < 2 * n || serves_batches()) return {};
    const int b = nearest_[bucket_index(n)];
    if (b < 0) return {};
    const auto& route = *table_[static_cast<std::size_t>(b)];
    if (!route.plan.uses_accelerator() || route.status != Validation::Validated) return {};
    const auto key = key_for(n) + "-short-cpu";
    if (auto value = store_.load_document("models", key)) {
        auto prior = record_from_json(*value);
        if (prior && prior->status == Validation::Validated && prior->plan.placement == Placement::CpuOnly &&
            prior->measured.valid() && stale_reason(*prior, hardware_fp_, model_fp_, weight_dtype_,
                                                   workload_.kv_dtype, mask_).empty())
            short_cpu_ = *prior;
    }
    if (!measure || !model_.kernel_search->allowed() || cancel_.load()) return {};
    std::vector<std::size_t> ids(n);
    for (std::size_t i = 0; i < n; ++i) ids[i] = n + i;
    apply(route.plan);
    model_.reset();
    auto candidate = model_.forward_logits(ids, planner_, pool_);
    const bool fallback = !model_.fallback_reason().empty();
    apply(StrategyPlan{});
    model_.reset();
    auto cpu = model_.forward_logits(ids, planner_, pool_);
    model_.reset();
    if (!cpu || !(cosine(*cpu, *cpu) >= kMinLogitsCosine))
        return fail(ErrorCode::BackendUnavailable, "Short prompt CPU reference unavailable");
    if (candidate && !fallback && cosine(*cpu, *candidate) >= kMinLogitsCosine) {
        if (updates && prepared_.contains(n)) (*updates)[n] = route;
        short_cpu_.reset();
        store_.remove_document("models", key);
        return {};
    }
    if (!opts_.validation_tokens.empty()) {
        auto trusted = model_.forward_logits(opts_.validation_tokens, planner_, pool_);
        model_.reset();
        if (!trusted || !(cosine(*trusted, opts_.validation_logits) >= kMinLogitsCosine))
            return fail(ErrorCode::BackendUnavailable, "Short prompt fallback failed trusted validation");
    }
    StrategyRecord rec;
    rec.hardware_fp = hardware_fp_; rec.model_fp = model_fp_;
    rec.weight_dtype = weight_dtype_; rec.kv_dtype = workload_.kv_dtype; rec.device_mask = mask_;
    const double start = wall_s();
    auto tok = model_.prefill(ids, SamplingParams{}, planner_, pool_);
    const double first = wall_s();
    if (tok) tok = model_.decode_next(*tok, SamplingParams{}, planner_, pool_);
    rec.measured = {(first - start) * 1e3, (wall_s() - first) * 1e3, 0};
    model_.reset();
    if (!tok || !rec.measured.valid() || !model_.fallback_reason().empty())
        return fail(ErrorCode::BackendUnavailable, "Short CPU fallback failed");
    rec.status = Validation::Validated;
    rec.created_utc = utc_now();
    short_cpu_ = rec;
    report_.warnings.push_back("Short prompt numerical check failed, using CPU for " + std::to_string(n) + " tokens");
    if (!store_.root().empty()) return store_.save_document("models", key, record_to_json(rec));
    return {};
}

// Recheck competitive placements at a longer length in the same tuning
// budget. Never extrapolate a measured speedup to a different KV layout.
void StrategyManager::calibrate_long_prompt(double deadline) {
    const auto& primary = table_[bucket_index(opts_.prompt_tokens)];
    if (!primary || primary->status != Validation::Validated || !primary->explored || !primary->measured.valid() ||
        workload_.max_seq_len <= kMaxTrialSteps + 2 || now_s() >= deadline) return;
    const auto base = length_bucket(opts_.prompt_tokens);
    const auto limit = std::bit_floor(workload_.max_seq_len - kMaxTrialSteps - 2);
    if (!base || base > limit / 4) return;
    const auto length = base * std::min<std::size_t>(limit / base, 8);
    const auto bucket = bucket_index(length);
    std::vector<StrategyCandidate> candidates{{primary->plan, plan_label(primary->plan), true, {}}};
    for (const auto& row : report_.candidates) {
        if (row.state != CandidateState::Measured || !row.measured.valid()) continue;
        if (row.measured.first_ms > 4 * primary->measured.first_ms &&
            row.measured.step_ms > 2 * primary->measured.step_ms) continue;
        if (std::none_of(candidates.begin(), candidates.end(), [&](const auto& c){return c.plan == row.plan;}))
            candidates.push_back({row.plan, row.label, true, {}});
    }
    if (candidates.size() < 2) return;
    if (table_[bucket] && table_[bucket]->status == Validation::Validated) {
        const auto& incumbent = table_[bucket]->plan;
        std::erase_if(candidates, [&](const auto& c) { return c.plan == incumbent; });
        candidates.insert(candidates.begin(), {incumbent, plan_label(incumbent), true, {}});
    }
    const auto hint = opts_.prompt_tokens;
    const auto key = report_.key;
    const auto revision = revision_;
    const auto decision = report_.decision;
    opts_.prompt_tokens = length;
    report_.key = key_for(length);
    revision_ = store_.load(report_.key).revision;
    make_prompt();
    // The first candidate is the already validated primary or an incumbent
    // for this bucket. Require a fresh screen here before retaining it.
    const auto result = measure(candidates, true, deadline, {});
    if (result.status == Validation::Validated && result.state[result.selected] == CandidateState::Measured &&
        (result.selected == result.reference || result.decision.promote())) {
        StrategyRecord rec;
        rec.plan = candidates[result.selected].plan;
        rec.measured = result.screening[result.selected];
        rec.explored = std::none_of(result.state.begin(), result.state.end(),
            [](auto state){ return state == CandidateState::NoTimeLeft; });
        rec.status = result.status;
        rec.starts = 1;
        if (result.decision.promote()) {
            rec.gain = result.decision.median_gain;
            rec.ci_low = result.decision.ci_low;
            rec.pairs = result.pairs.size();
            rec.windows = result.decision.windows;
        }
        if (!table_[bucket] || table_[bucket]->status != Validation::Validated ||
            rec.status == Validation::Validated) {
            if (auto st = save(rec, true); !st) report_.warnings.push_back(st.error().message);
            report_.note += ", prompt " + std::to_string(length) + ": " + plan_label(rec.plan);
            calibrated_long_ = length;
            install(bucket, std::move(rec));
        }
    }
    opts_.prompt_tokens = hint;
    report_.key = key;
    revision_ = revision;
    report_.decision = decision;
}

bool StrategyManager::make_prompt() {
    if (workload_.max_seq_len <= kMaxTrialSteps + 2) return false;
    prompt_.resize(std::min(length_bucket(opts_.prompt_tokens), workload_.max_seq_len - kMaxTrialSteps - 2));
    const std::size_t span = std::max<std::size_t>(1, std::min<std::size_t>(workload_.vocab, 20000));
    const bool use_bos = workload_.add_bos_token && workload_.bos_token_id < workload_.vocab;
    for (std::size_t i = 0; i < prompt_.size(); ++i) prompt_[i] = (i * 7919 + 1013) % span;
    if (use_bos && !prompt_.empty()) prompt_[0] = workload_.bos_token_id;
    reference_ = {};
    best_request_ms_ = best_batch_ms_ = 0;
    cpu_logits_.clear();
    const auto n = std::min(kLogitsTokens, prompt_.size());
    validation_prompts_.clear();
    validation_prompts_.emplace_back(prompt_.begin(), prompt_.begin() + n);
    // Consecutive IDs cover different distributions from the scattered trial.
    // Use the same checks when auto mode resumes a deep search.
    for (std::size_t start : {std::size_t{0}, span / 2}) {
        auto& seq = validation_prompts_.emplace_back(n);
        for (std::size_t i = 0; i < n; ++i) seq[i] = (start + i) % span;
        if (use_bos && !seq.empty()) seq[0] = workload_.bos_token_id;
        if (span <= n) break;
    }
    // Low entropy prompts can amplify numerical drift hidden by scattered IDs.
    if (n > 1 && span > 1) {
        auto& rep = validation_prompts_.emplace_back(n, 1);
        if (use_bos) rep[0] = workload_.bos_token_id;
    }
    trial_cost_s_ = 0.0;
    return true;
}

PromotionRules StrategyManager::text_rules() const noexcept {
    PromotionRules rules;
    if (!serving_ && opts_.expected_decode_steps) {
        // Allow first-token vs decode tradeoffs, retaining the tail guard on
        // the estimated duration of the entire request.
        rules.decode_steps = opts_.expected_decode_steps;
        rules.max_first_regression = rules.max_step_regression =
            std::numeric_limits<double>::infinity();
    }
    return rules;
}

// Measure `cands`; cands[0] also defines the expected output when nothing has run yet
ValidationResult StrategyManager::measure(const std::vector<StrategyCandidate>& cands, bool has_incumbent,
                                          double deadline_s, std::vector<PairedTrial> prior, bool resume) {
    report_.measured = true;
    trial_deadline_s_ = deadline_s;
    if (!serving_ && (mask_ & kCpuBit) && cpu_logits_.empty() &&
        std::any_of(cands.begin(), cands.end(), [](const auto& c){ return c.plan.uses_accelerator(); })) {
        apply(StrategyPlan{});
        for (const auto& ids : validation_prompts_) {
            if (now_s() >= deadline_s) break;
            model_.reset();
            auto oracle = model_.forward_logits(ids, planner_, pool_);
            model_.reset();
            if (!oracle) {
                report_.warnings.push_back("CPU reference unavailable: " + oracle.error().message);
                break;
            }
            cpu_logits_.push_back(std::move(*oracle));
        }
        if (cpu_logits_.size() != validation_prompts_.size()) cpu_logits_.clear();
    }
    pair_window_  = 0;
    short_trials_ = resume && cands.size() == 2 && same_prefill(cands[0].plan, cands[1].plan);
    const auto run = [&](std::size_t i, std::uint32_t window) {
        if (!serving_ && (mask_ & kCpuBit) && cands[i].plan.uses_accelerator() && cpu_logits_.empty()) {
            TrialOutcome unverified;
            unverified.error = "missing independent CPU reference";
            return unverified;
        }
        const bool defines_reference = reference_.tokens.empty();
        const double t0 = wall_s();
        TrialOutcome o = trial(cands[i].plan, window);
        if (!serving_ && !window && o.correct && o.error.empty() && o.metrics.valid()) {
            const double cost = request_ms(o.metrics, text_rules().decode_steps);
            if (!best_request_ms_ || cost < best_request_ms_) best_request_ms_ = cost;
        }
        trial_cost_s_ = std::max(trial_cost_s_, wall_s() - t0);
        if (defines_reference && (o.out_of_time || !o.error.empty() || !o.correct)) reference_ = {};
        return o;
    };
    ValidationResult v = validate_candidates(cands, has_incumbent, deadline_s, run, [&] { return now_s(); }, text_rules(), std::move(prior), resume,
        [&](std::size_t ref, std::size_t challenger, PairedTrial& p) { return interleaved_pair(cands[ref].plan, cands[challenger].plan, p); });
    for (std::size_t i = 0; i < cands.size(); ++i) {
        CandidateReport c{cands[i].label, cands[i].plan, v.state[i], v.screening[i], v.error[i]};
        if (c.state == CandidateState::NoTimeLeft) c.reason = c.reason.empty() ? "did not fit in the time budget" : c.reason;
        report_.candidates.push_back(std::move(c));
    }
    if (!v.pairs.empty()) report_.decision = v.decision;

    json::Object event;
    event["mode"]     = json::Value(std::string(tune_mode_name(report_.mode)));
    event["time"]     = json::Value(utc_now());
    event["selected"] = json::Value(cands[v.selected].label);
    event["against"]  = json::Value(cands[v.challenger == v.selected ? v.reference : v.challenger].label);
    event["verdict"]  = json::Value(std::string(v.pairs.empty() ? "screening_only" : promotion_verdict_name(v.decision.verdict)));
    event["pairs"]    = json::Value(static_cast<std::int64_t>(v.pairs.size()));
    event["gain"]     = json::Value(v.decision.median_gain);
    event["trials"]   = json::Value(static_cast<std::int64_t>(v.trials));
    if (!store_.root().empty())
        if (auto st = store_.append_history(report_.key, json::Value(std::move(event))); !st)
            report_.warnings.push_back(st.error().message);
    return v;
}

// The stored strategy against the default of this machine. Changes nothing.
Status StrategyManager::verify() {
    const auto& cur = table_[bucket_index(opts_.prompt_tokens)];
    if (!cur) { report_.note = "no stored strategy to verify"; return {}; }
    if (!make_prompt()) { report_.note = "the context is too short for a trial"; return {}; }
    const StrategyPlan fallback = model_.resolve_plan(planner_);
    if (cur->plan == fallback) { report_.note = "the stored strategy is the default of this machine"; return {}; }
    const std::vector<StrategyCandidate> cands{{cur->plan, plan_label(cur->plan), true, {}},
                                               {fallback, "default: " + plan_label(fallback), true, {}}};
    // Enough for two screening trials and six pairs whatever the model size
    const ValidationResult v = measure(cands, true, wall_s() + opts_.deep_budget_s, {});
    if (cancel_.load(std::memory_order_relaxed)) report_.note = "verification was cancelled";
    else if (v.state[0] != CandidateState::Measured) report_.note = "the stored strategy could not run: " + v.error[0];
    else report_.note = v.replaced_incumbent ? "the default is now faster than the stored strategy: run quick or deep tuning"
                                             : "verified: the default is not faster than the stored strategy";
    return {};
}

Status StrategyManager::tune(TuneMode mode, bool reopen) {
    const bool deep = mode == TuneMode::Deep;
    if (!make_prompt()) { report_.note = "the context is too short for a trial, using the default"; return {}; }
    const std::size_t bucket = bucket_index(opts_.prompt_tokens);
    const StoredStrategy stored = store_.load(report_.key);
    revision_ = stored.revision;
    std::optional<StrategyRecord> rec = serving_ ? server_ : table_[bucket];

    // A strategy from another driver, kernel revision or precision is a candidate, never a winner
    std::optional<StrategyPlan> earlier;
    if (!rec && stored.active)
        if (auto old = record_from_json(*stored.active); old && old->kv_dtype == workload_.kv_dtype && old->weight_dtype == weight_dtype_)
            earlier = old->plan;
    // Deep reopens validated incumbents even if Auto left candidates screened.
    if (rec && (reopen || mode == TuneMode::Quick || (deep && (rec->explored || rec->status == Validation::Validated)))) {
        if (rec->status != Validation::Validated) { earlier = rec->plan; rec.reset(); }
        else { rec->screened.clear(); rec->evidence.clear(); rec->contested = rec->explored = false; rec->starts = 0; }
    }

    const double setup = wall_s();
    // Resolving the text default uploads what the first request would upload anyway
    const auto& text = table_[bucket];
    const bool verified_device = serving_ && text && text->status == Validation::Validated && text->plan.placement == Placement::GpuResident &&
        text->plan.lm_head_on_gpu && hal::resident_serves_batches(hal::parse_backend_kind(text->plan.backend));
    StrategyPlan fallback = !serving_ ? model_.resolve_plan(planner_)
                                : verified_device ? text->plan       // compared with the CPU as the plan of single requests
                                : (mask_ & kCpuBit) ? StrategyPlan{} // nothing to upload, so it always gets measured
                                : server_reference();
    if (!serving_ && !opts_.benchmark_pin.empty()) {
        auto set = generate_candidates(planning_input(true, fallback));
        const auto match = [&](const auto& c) {
            const auto& p = c.plan;
            return p.backend + ":" + std::to_string(p.device_index) + ":" + std::string(placement_name(p.placement))
                + (p.shared_decode ? ":shared" : "") == opts_.benchmark_pin;
        };
        auto found = std::find_if(set.feasible.begin(), set.feasible.end(), match);
        if (found == set.feasible.end()) return fail(ErrorCode::BackendUnavailable, "Unavailable placement " + opts_.benchmark_pin);
        fallback = found->plan;
        if (fallback.placement == Placement::GpuResident && !fallback.lm_head_on_gpu)
            return fail(ErrorCode::BackendUnavailable, "Pinned resident placement needs a device LM head");
        fallback.gpu_prefill_min_seq = 1;
        earlier.reset();
    }
    const double begin    = wall_s();
    report_.setup_s += begin - setup;
    // A running step is only stopped when it ends, and the result still has to be stored
    const double deadline = begin + (deep ? opts_.deep_budget_s : opts_.startup_budget_s * 0.96 - used_s_);
    if (rec) ++rec->starts;

    for (int step = 0; step < 64; ++step) {
        if (step > 0 && now_s() + 2.0 * trial_cost_s_ > deadline) break;
        bool done = false;
        if (auto st = tune_step(rec, fallback, earlier, deep, begin, deadline, done); !st) return st;
        if (done) break;
    }
    if (!rec) return {};
    // Give up on questions that several starts could not answer; unproven means the reference stays
    if (!deep && !rec->explored && rec->starts >= kMaxStarts) {
        if (rec->contested && !rec->rival_is_challenger) rec->plan = rec->rival;
        rec->contested = false;
        rec->evidence.clear();
        rec->explored = true;
        if (auto st = save(*rec, false); !st) report_.warnings.push_back(st.error().message);
    }
    report_.note = std::string(!rec->explored ? "provisional, the next start continues the search: "
                               : rec->status == Validation::Validated ? "validated: " : "best so far: ") + plan_label(rec->plan);
    if (serving_) server_ = std::move(rec);
    else          install(bucket, std::move(*rec));
    return {};
}

// One comparison: either more evidence for an open one, or a screening of everything not judged yet
Status StrategyManager::tune_step(std::optional<StrategyRecord>& rec, const StrategyPlan& fallback,
                                  const std::optional<StrategyPlan>& earlier, bool deep, double begin, double deadline, bool& done) {
    std::vector<StrategyCandidate> cands;
    std::vector<std::string> keys;       // per candidate, for `screened`
    std::vector<PairedTrial> prior;
    const bool resume = rec && rec->contested;
    const bool has_incumbent = resume ? rec->rival_is_challenger : rec && rec->status == Validation::Validated;
    bool kernels_searched = rec && std::find(rec->screened.begin(), rec->screened.end(), kKernelKey) != rec->screened.end();
    const auto screened = [&](const std::string& k) {
        return rec && std::find(rec->screened.begin(), rec->screened.end(), k) != rec->screened.end();
    };
    const auto placement_key = [](const StrategyPlan& p) {
        return std::string(placement_name(p.placement)) + "/" + p.backend + "/" + std::to_string(p.device_index) + "/" +
               std::to_string(p.gpu_layers) + (p.lm_head_on_gpu ? "/lm" : "") + (p.shared_decode ? "/shared" : "");
    };

    if (resume) {
        const StrategyPlan& a = rec->rival_is_challenger ? rec->plan : rec->rival;
        const StrategyPlan& b = rec->rival_is_challenger ? rec->rival : rec->plan;
        for (const StrategyPlan* p : {&a, &b}) {
            cands.push_back({*p, plan_label(*p), true, {}});
            keys.push_back(placement_key(*p));
        }
        if (keys[0] == keys[1]) keys[1] = kKernelKey;
        prior = rec->evidence;
    } else {
        const auto add = [&](StrategyPlan p, std::string key, bool pinned, TrialMetrics predicted) {
            if (!cands.empty() && screened(key)) return;
            for (StrategyCandidate& c : cands)
                if (c.plan == p) { if (!c.predicted.valid()) c.predicted = predicted; return; }
            for (const std::string& k : keys) if (k == key) return;
            std::string label = plan_label(p);
            cands.push_back({std::move(p), std::move(label), pinned, predicted});
            keys.push_back(std::move(key));
        };
        // A rejected default cannot define subsequent screening rounds.
        // The surviving measured plan still needs the normal promotion checks.
        const bool resume_survivor = rec && rec->measured.valid() && screened(placement_key(fallback));
        const auto& first = has_incumbent || resume_survivor ? rec->plan : fallback;
        add(first, placement_key(first), true, {});

        // Kernel search first: every placement that decodes on the CPU then uses its result
        StrategyPlan tuned = cands[0].plan;
        search_cut_ = false;
        if (!serving_ && (mask_ & kCpuBit) && decodes_on_cpu(tuned) && !kernels_searched) {
            // A plan found here still has to be tried against the default. On large models both trials together take most of the
            // time: search less if that leaves room for them, else search as usual and let the next start try the result.
            double share = 1.0, token_s = 0.0;
            const auto until = [&](double part) { return begin + (deadline - begin) * part * share; };
            const std::size_t reported = report_.kernels.size();
            apply(first);
            tuned.token_threads = tune_token_threads(until(deep ? 0.1 : 0.2), token_s);
            const double trial_s = static_cast<double>(kTrialSteps + 14) * token_s; // steps, prompts, numerical checks
            if (const double left = (deadline - begin - 2.0 * trial_s) / (0.6 * (deadline - begin)); !deep && left >= 0.4) share = std::min(1.0, left);
            const double limit = until(deep ? 0.5 : 0.35);
            // In a hurry the output layer goes first: it gains far more than the kernels of single operators
            if (share < 1.0) tuned.screened_head = tune_head({}, tuned.token_threads, deep, until(0.6));
            tuned.kernels = tune_kernels(tuned.token_threads, deep, share < 1.0 ? until(0.6) : limit);
            tuned.prompt_threads = tune_prompt_threads(until(deep ? 0.55 : share < 1.0 ? 0.6 : 0.5));
            tuned.steal_subchunks = deep || tuned.kernels.empty() ? tune_stealing(tuned.kernels, tuned.token_threads, limit) : 0;
            if (share == 1.0) tuned.screened_head = tune_head(tuned.kernels, tuned.token_threads, deep, until(0.6));
            // Finding nothing only counts if the time was enough to look
            search_cut_ = now_s() >= until(0.6) || std::any_of(report_.kernels.begin() + static_cast<std::ptrdiff_t>(reported), report_.kernels.end(),
                                                              [](const KernelSearchReport& k) { return !k.completed; });
            if (tuned == cands[0].plan) kernels_searched = !search_cut_;
            else add(tuned, kKernelKey, true, {});
        }
        // The default stays a rival even when the winner only differs from it in its kernels
        std::string fallback_key = placement_key(fallback);
        if (fallback_key == keys[0] && !(fallback == cands[0].plan) && !screened(fallback_key)) fallback_key += "/default";
        add(fallback, std::move(fallback_key), true, {});
        if (earlier) add(*earlier, placement_key(*earlier) + "/earlier", true, {});
        // The server compares with the CPU, but its accelerator is the one a text request would use: without naming it,
        // the resident engine counts as a second device to upload to and is never tried
        CandidateSet set = generate_candidates(planning_input(deep, serving_ ? server_reference() : fallback));
        if (serving_) set = server_candidates(std::move(set), server_reference(), deep);
        else if (!opts_.benchmark_pin.empty()) set.feasible.clear();
        for (StrategyCandidate& c : set.feasible) {
            const std::string key = placement_key(c.plan);
            if (decodes_on_cpu(c.plan)) {
                c.plan.kernels = tuned.kernels;
                c.plan.steal_subchunks = tuned.steal_subchunks;
                c.plan.prompt_threads = tuned.prompt_threads;
                c.plan.token_threads = tuned.token_threads;
                c.plan.screened_head = tuned.screened_head;
            }
            if (c.plan.placement == fallback.placement) c.plan.gpu_prefill_min_seq = fallback.gpu_prefill_min_seq;
            if (key == keys[0]) cands[0].predicted = c.predicted; // same placement: lets the others be ranked against it
            else add(std::move(c.plan), key, c.pinned, c.predicted);
        }
        if (report_.rejected.empty()) report_.rejected = std::move(set.rejected);

        // Do not start what cannot fit: one comparison needs both sides once
        const TrialMetrics& p = cands[0].predicted;
        const double estimate_s = (p.first_ms + p.step_ms * static_cast<double>(kTrialSteps)) / 1e3;
        if (!deep && p.valid() && 2.0 * estimate_s > opts_.startup_budget_s) {
            report_.note = "a trial of this model does not fit in the startup budget, using the default; run deep tuning";
            done = true;
            return {};
        }
    }

    if (cands.size() == 1) { // nothing left to compare with
        const bool is_new = !rec;
        if (!rec) { rec.emplace(); rec->starts = 1; rec->plan = cands[0].plan; }
        if (!(rec->plan == cands.front().plan)) {
            rec->plan = cands.front().plan;
            rec->measured = {};
        }
        if (!rec->measured.valid() || (deep && !report_.measured)) {
            const ValidationResult v = measure(cands, false, deadline, {});
            if (v.state[0] != CandidateState::Measured) { rec.reset(); report_.note = "the default could not be measured: " + v.error[0]; done = true; return {}; }
            rec->measured = v.screening[0];
        }
        // Found nothing because the time ran out: the next start goes on with the search
        const bool open = !deep && search_cut_ && !kernels_searched;
        rec->status   = open ? Validation::Provisional : Validation::Validated;
        rec->explored = !open;
        done = true;
        if (auto st = save(*rec, is_new); !st) report_.warnings.push_back(st.error().message);
        return {};
    }

    ValidationResult v = measure(cands, has_incumbent, deadline, std::move(prior), resume);
    const auto measured = [&](std::size_t i) { return v.state[i] == CandidateState::Measured; };
    // The stored plan is only the default, kept because an earlier start had no time to try the other one. It has not earned the
    // protection of a validated plan: whichever leads clearly is used while the remaining pairs are collected.
    bool open = false;
    if (resume && has_incumbent && rec->status != Validation::Validated && v.selected == v.reference && v.challenger != v.reference && measured(v.challenger)) {
        if (v.pairs.size() >= 2 && v.decision.median_gain >= text_rules().min_gain && v.decision.ci_low > 0.0) v.selected = v.challenger;
        open = v.selected == v.challenger || v.decision.median_gain > 0.0;
        if (open) v.status = Validation::Provisional;
    }
    if (!measured(v.selected)) {
        if (!resume && v.state[v.selected] != CandidateState::NoTimeLeft)
            report_.note = "no candidate could be measured: " + v.error[v.selected];
        done = true; // keep whatever was stored
        return {};
    }

    const PromotionRules rules = text_rules();
    const bool met     = v.challenger != v.reference;
    const bool decided = met && (v.decision.promote() || !needs_more_pairs(v.decision, rules) ||
                                 (!v.pairs.empty() && v.decision.median_gain <= -kClearLoss) ||
                                 v.state[v.challenger] == CandidateState::Failed || v.state[v.challenger] == CandidateState::Incorrect);
    StrategyRecord next = rec ? *rec : StrategyRecord{};
    if (!rec) next.starts = 1;
    const StrategyPlan before = next.plan;
    next.plan     = cands[v.selected].plan;
    next.status   = v.status == Validation::Validated || (has_incumbent && !open && v.selected == v.reference) ? Validation::Validated
                                                                                                      : Validation::Provisional;
    next.measured = v.screening[v.selected];
    if (met && v.selected == v.challenger) {
        next.gain = v.decision.median_gain; next.ci_low = v.decision.ci_low;
        next.pairs = v.pairs.size();        next.windows = v.decision.windows;
    } else if (!has_incumbent) {
        next.gain = next.ci_low = 0.0; next.pairs = next.windows = 0;
    }
    next.contested           = met && !decided;
    next.rival_is_challenger = next.contested && v.selected == v.reference;
    next.rival               = next.contested ? cands[next.rival_is_challenger ? v.challenger : v.reference].plan : StrategyPlan{};
    next.evidence            = next.contested ? v.pairs : std::vector<PairedTrial>{};
    // Found, but no time left to try it: the next start tries it instead of searching again
    if (!met && v.selected == v.reference)
        for (std::size_t i = 0; i < cands.size() && !next.contested; ++i)
            if (keys[i] == kKernelKey && v.state[i] == CandidateState::NoTimeLeft) {
                next.contested = next.rival_is_challenger = true;
                next.rival = cands[i].plan;
            }

    // Rule out what failed or was much slower. Close candidates stay in play until paired trials settle them.
    const auto rule_out = [&](const std::string& k) {
        if (std::find(next.screened.begin(), next.screened.end(), k) == next.screened.end()) next.screened.push_back(k);
    };
    for (std::size_t i = 0; i < cands.size(); ++i) {
        if (i == v.selected || (met && i == v.challenger && !decided)) continue;
        // Set-up alone exceeds the budget: it would use up every later start as well. Left to deep tuning.
        if (serving_ && !deep && v.state[i] == CandidateState::NoTimeLeft && !v.error[i].empty() && measured(v.reference) &&
            !cancel_.load(std::memory_order_relaxed)) { rule_out(keys[i]); continue; }
        if (v.state[i] == CandidateState::NoTimeLeft || v.state[i] == CandidateState::NotTried) continue;
        const bool lost_to_reference = measured(i) && screening_gain(cands[v.reference].plan, v.screening[v.reference],
                                                                     cands[i].plan, v.screening[i], rules.decode_steps) <= -kClearLoss;
        if (!measured(i) || lost_to_reference || i == v.reference || i == v.challenger) rule_out(keys[i]);
    }
    if (kernels_searched || keys[v.selected] == kKernelKey) rule_out(kKernelKey);
    done = false;
    rec  = std::move(next);
    if (auto st = save(*rec, !(rec->plan == before) || revision_ == 0); !st) {
        // Another process finished first: its stored result wins at the next start
        report_.warnings.push_back(st.error().message);
    }
    return {};
}

// The monitor also compares live decoding with the time this plan was selected for
void StrategyManager::expect_measured() noexcept {
    const StrategyRecord* a = active();
    if (a && a->measured.valid()) monitor_.expect_decode(length_bucket(opts_.prompt_tokens) + 1, a->measured.step_ms);
}

void StrategyManager::note_drift(const std::string& reason) {
    if (store_.root().empty() || report_.key.empty()) return;
    json::Object o;
    o["reason"] = json::Value(reason);
    o["time"]   = json::Value(utc_now());
    const json::Value v{std::move(o)};
    (void)store_.append_history(report_.key, v);
    (void)store_.save_document("models", report_.key + "-drift", v);
}

// ----------------------------------------------------------------------------
// Reporting
// ----------------------------------------------------------------------------

// Hardware ceiling, prediction and measurement of the active plan at the workload's prompt length
std::vector<RooflineEstimate> StrategyManager::roofline() const {
    const StrategyRecord* a = active();
    if (!a || workload_.ops.empty() || !a->measured.valid()) return {};
    const StrategyPlan& plan = a->plan;
    const HardwareProfile& hw = planner_.hw();
    const bool hybrid = plan.placement == Placement::GpuPrefillCpuDecode;
    const hal::AcceleratorProfile* device = nullptr;
    if (plan.placement != Placement::CpuOnly) {
        if (!hybrid && (plan.placement != Placement::GpuResident || !plan.lm_head_on_gpu)) return {};
        for (const auto& ap : hw.accelerators)
            if (hal::backend_kind_name(ap.caps.backend) == plan.backend && ap.caps.device_index == plan.device_index)
                device = &ap;
        if (!device) return {};
    }
    const std::size_t prompt = std::size_t{1} << applied_bucket_;
    return {project_phase(workload_, hw, device, hybrid, prompt, false, a->measured.first_ms),
            project_phase(workload_, hw, device, hybrid, prompt, true, a->measured.step_ms)};
}

std::string StrategyManager::summary() const {
    const StrategyRecord* a = active();
    if (!a) return "default (" + report_.note + ")";
    std::string s = plan_label(a->plan) + (a->status == Validation::Validated ? " [validated" : " [provisional");
    if (a->pairs > 0) s += ", " + std::to_string(a->pairs) + " pairs, " +
                           std::to_string(static_cast<int>(std::lround(a->gain * 100.0))) + "% gain";
    s += "]";
    if (server_) s += "; batches: " + plan_label(server_->plan) +
                      (server_->status == Validation::Validated ? " [validated]" : " [provisional]");
    return s;
}

json::Value StrategyManager::report_json() const {
    json::Object o;
    o["mode"]          = json::Value(std::string(tune_mode_name(report_.mode)));
    o["key"]           = json::Value(report_.key);
    o["note"]          = json::Value(report_.note);
    o["from_cache"]    = json::Value(report_.from_cache);
    o["measured"]      = json::Value(report_.measured);
    o["cancelled"]     = json::Value(report_.cancelled);
    o["seconds"]       = json::Value(report_.seconds);
    o["setup_seconds"] = json::Value(report_.setup_s);
    o["backend_trials"] = json::Value(static_cast<std::int64_t>(model_.kernel_search->trials));
    o["backend_reused"] = json::Value(static_cast<std::int64_t>(model_.kernel_search->reused));
    o["short_cpu_tokens"] = json::Value(static_cast<std::int64_t>(short_cpu_ ? kLogitsTokens : 0));
    o["snapshot_revision"] = json::Value(static_cast<std::int64_t>(prepared_revision_));
    o["prepared_lengths"] = json::Value(static_cast<std::int64_t>(prepared_.size()));
    o["expected_decode_steps"] = json::Value(static_cast<std::int64_t>(opts_.expected_decode_steps));
    o["kernel_trials"] = json::Value(static_cast<std::int64_t>(report_.kernel_trials));
    o["architecture"]  = json::Value(workload_.architecture);
    o["weight_dtype"]  = json::Value(weight_dtype_);
    o["kv_dtype"]      = json::Value(workload_.kv_dtype);
    o["requested_placement"] = json::Value(std::string(applied_ ? placement_name(applied_->placement) : "automatic"));
    o["executed_placement"]  = json::Value(std::string(placement_name(model_.executed_placement())));
    o["fallback_reason"]     = json::Value(model_.fallback_reason());
    o["drift"]               = json::Value(monitor_.reason());
    json::Object live; // medians of the latest complete window of real requests, 0 = none yet
    live["prefill_ms_per_token"] = json::Value(monitor_.prefill_ms_per_token());
    live["decode_ms"]            = json::Value(monitor_.decode_ms());
    live["decode_windows"]       = json::Value(static_cast<std::int64_t>(monitor_.decode_windows()));
    if (hetero_) {
        live["operators"]         = json::Value(static_cast<std::int64_t>(hetero_->total_ops()));
        live["operators_on_gpu"]  = json::Value(static_cast<std::int64_t>(hetero_->gpu_ops()));
        live["gpu_row_percent"]   = json::Value(hetero_->gpu_row_pct());
    }
    o["live"] = json::Value(std::move(live));
    if (const StrategyRecord* a = active()) o["active"] = record_to_json(*a);
    json::Object d;
    d["verdict"]     = json::Value(std::string(report_.decision.pairs ? promotion_verdict_name(report_.decision.verdict) : "none"));
    d["median_gain"] = json::Value(report_.decision.median_gain);
    d["ci_low"]      = json::Value(report_.decision.ci_low);
    d["ci_high"]     = json::Value(report_.decision.ci_high);
    d["pairs"]       = json::Value(static_cast<std::int64_t>(report_.decision.pairs));
    d["windows"]     = json::Value(static_cast<std::int64_t>(report_.decision.windows));
    o["decision"]    = json::Value(std::move(d));
    const auto rows_of = [](const std::vector<CandidateReport>& candidates, const std::vector<Rejection>& rejected) {
    json::Array rows;
    for (const CandidateReport& c : candidates) {
        json::Object r;
        r["label"]  = json::Value(c.label);
        r["state"]  = json::Value(std::string(state_name(c.state)));
        r["reason"] = json::Value(c.reason);
        if (c.measured.valid()) r["measured"] = metrics_to_json(c.measured);
        rows.emplace_back(std::move(r));
    }
    for (const Rejection& x : rejected) {
        json::Object r;
        r["label"]  = json::Value(x.label);
        r["state"]  = json::Value(std::string("infeasible"));
        r["reason"] = json::Value(x.reason);
        rows.emplace_back(std::move(r));
    }
    return json::Value(std::move(rows));
    };
    o["candidates"] = rows_of(report_.candidates, report_.rejected);
    if (!report_.server_key.empty()) {
        json::Object s;
        s["key"]        = json::Value(report_.server_key);
        s["note"]       = json::Value(report_.server_note);
        s["candidates"] = rows_of(report_.server_candidates, report_.server_rejected);
        if (server_) s["active"] = record_to_json(*server_);
        o["server"] = json::Value(std::move(s));
    }
    json::Array searches;
    for (const KernelSearchReport& k : report_.kernels) {
        json::Object r;
        r["role"]       = json::Value(k.role);
        r["n"]          = json::Value(static_cast<std::int64_t>(k.N));
        r["k"]          = json::Value(static_cast<std::int64_t>(k.K));
        r["candidates"] = json::Value(static_cast<std::int64_t>(k.candidates));
        r["trials"]     = json::Value(static_cast<std::int64_t>(k.trials));
        r["winner"]     = json::Value(k.winner);
        r["gain"]       = json::Value(k.gain);
        r["completed"]  = json::Value(k.completed);
        searches.emplace_back(std::move(r));
    }
    o["kernel_search"] = json::Value(std::move(searches));
    json::Array roofs;
    for (const RooflineEstimate& e : roofline()) {
        json::Object x;
        x["phase"]  = json::Value(e.phase);
        x["device"] = json::Value(e.device);
        x["known"]  = json::Value(e.valid()); // false: the profile lacks a rate, nothing is guessed
        if (e.valid()) {
            x["flops"]            = json::Value(e.flops);
            x["bytes"]            = json::Value(e.bytes);
            x["intensity"]        = json::Value(e.intensity);
            x["bound"]            = json::Value(std::string(e.compute_bound ? "compute" : "bandwidth"));
            x["peak_gflops"]      = json::Value(e.rates.peak_gflops);
            x["peak_gbps"]        = json::Value(e.rates.peak_gbps);
            x["sustained_gflops"] = json::Value(e.rates.sustained_gflops);
            x["sustained_gbps"]   = json::Value(e.rates.sustained_gbps);
            x["ceiling_ms"]       = json::Value(e.ceiling_ms);
            x["predicted_ms"]     = json::Value(e.predicted_ms);
            x["overhead_ms"]      = json::Value(e.overhead_ms);
            x["achieved_ms"]      = json::Value(e.achieved_ms);
            x["efficiency"]       = json::Value(e.efficiency());
            x["above_ceiling"]    = json::Value(e.above_ceiling());
            x["unexplained_ms"]   = json::Value(e.unexplained_ms());
        }
        roofs.emplace_back(std::move(x));
    }
    o["roofline"] = json::Value(std::move(roofs));
    json::Array warnings;
    for (const std::string& w : report_.warnings) warnings.emplace_back(w);
    o["warnings"] = json::Value(std::move(warnings));
    return json::Value(std::move(o));
}

} // namespace drex::strategy
