#pragma once

#include "drex/tuner/promotion.hpp"
#include "drex/tuner/strategy.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace drex::strategy {

// Device mask bits, identical to hal::kMaskCPU / kMaskGPU / kMaskNPU
inline constexpr std::uint8_t kCpuBit = 1, kGpuBit = 2, kNpuBit = 4;

// One accelerator API. Several entries may share `physical_id`: they are alternative ways to
// drive the same device and are never combined in one plan.
struct AcceleratorOption {
    std::string   backend;
    std::string   physical_id;
    std::uint32_t device_index       = 0;
    std::uint8_t  device_bit         = kGpuBit;
    std::size_t   free_bytes         = 0;     // 0 = unknown
    std::size_t   decoded_bytes      = 0;     // extra bytes of layer weights this device keeps as F16 (hal::resident_format_decoded)
    bool          supports_weights   = false; // every layer weight in its requested precision
    bool          supports_lm_head   = false;
    bool          supports_kv_dtype  = false;
    bool          supports_kv_export = false; // needed for accelerator prefill + CPU decode
    bool          bounded_trials     = true;  // false: a trial cannot be interrupted (deep mode only)
    TrialMetrics  predicted_resident;         // zeros = no prediction
    TrialMetrics  predicted_hybrid;
};

struct PlanningInput {
    std::uint8_t device_mask     = kCpuBit;
    std::size_t  layers          = 0;
    std::size_t  layer_bytes     = 0;         // weights of one layer
    std::size_t  lm_head_bytes   = 0;
    std::size_t  kv_bytes        = 0;         // whole model at full capacity
    std::size_t  workspace_bytes = 0;
    bool         allow_unbounded = false;     // deep mode
    TrialMetrics predicted_cpu;
    std::vector<AcceleratorOption> accelerators;
};

struct StrategyCandidate {
    StrategyPlan plan;
    std::string  label;
    bool         pinned = false;              // incumbent, references and earlier winners
    TrialMetrics predicted;
};

struct Rejection {
    std::string label, reason;
};

struct CandidateSet {
    std::vector<StrategyCandidate> feasible;
    std::vector<Rejection>         rejected;

    void add(StrategyCandidate c) {
        for (StrategyCandidate& e : feasible) {
            if (!(e.plan == c.plan)) continue;
            e.pinned = e.pinned || c.pinned;
            return;
        }
        feasible.push_back(std::move(c));
    }
};

// Every placement the mask and the devices allow. Nothing is dropped without a recorded reason.
inline CandidateSet generate_candidates(const PlanningInput& in) {
    CandidateSet out;
    const bool cpu = (in.device_mask & kCpuBit) != 0;
    if (cpu) out.add({StrategyPlan{}, "cpu", true, in.predicted_cpu});
    else out.rejected.push_back({"cpu", "excluded by the device mask"});

    for (const AcceleratorOption& d : in.accelerators) {
        const std::string id = d.backend + ":" + std::to_string(d.device_index);
        const auto reject = [&](const std::string& what, std::string why) {
            out.rejected.push_back({id + " " + what, std::move(why)});
        };
        if ((in.device_mask & d.device_bit) == 0) { reject("all placements", "excluded by the device mask"); continue; }
        if (!d.supports_weights)  { reject("all placements", "weight format not supported at the requested precision"); continue; }
        if (!d.supports_kv_dtype) { reject("all placements", "KV precision not supported"); continue; }
        if (!d.bounded_trials && !in.allow_unbounded) { reject("all placements", "trial time is unbounded: deep tuning only"); continue; }

        StrategyPlan base;
        base.backend      = d.backend;
        base.device_index = d.device_index;
        base.gpu_layers   = in.layers;
        const std::size_t body  = in.layers * in.layer_bytes + d.decoded_bytes + in.kv_bytes + in.workspace_bytes;
        const auto fits = [&](std::size_t bytes) { return d.free_bytes == 0 || bytes <= d.free_bytes; };

        StrategyPlan resident = base;
        resident.placement      = d.device_bit == kNpuBit ? Placement::NpuResident : Placement::GpuResident;
        resident.lm_head_on_gpu = d.supports_lm_head && fits(body + in.lm_head_bytes);
        if (!fits(body))                             reject("resident", "does not fit in device memory");
        else if (!resident.lm_head_on_gpu && !cpu)   reject("resident", "LM head needs the CPU, which the mask excludes");
        else out.add({resident, id + " resident", false, d.predicted_resident});

        if (d.device_bit != kGpuBit) continue;
        StrategyPlan hybrid = base;
        hybrid.placement = Placement::GpuPrefillCpuDecode;
        if (!cpu)                       reject("prefill + cpu decode", "CPU excluded by the device mask");
        else if (!d.supports_kv_export) reject("prefill + cpu decode", "KV cache cannot be exported to the host");
        else if (!fits(body))           reject("prefill + cpu decode", "does not fit in device memory");
        else {
            out.add({hybrid, id + " prefill + cpu decode", false, d.predicted_hybrid});
            hybrid.shared_decode = true;
            out.add({hybrid, id + " prefill + shared decode", false, d.predicted_hybrid});
        }

        // Only when the whole model does not fit: keep as many leading layers as possible on the GPU
        if (!fits(body) && in.layers > 0) {
            const std::size_t per_layer = in.layer_bytes + (d.decoded_bytes + in.kv_bytes) / in.layers;
            const std::size_t room = d.free_bytes > in.workspace_bytes ? d.free_bytes - in.workspace_bytes : 0;
            StrategyPlan tiered = base;
            tiered.placement  = Placement::Tiered;
            tiered.gpu_layers = per_layer > 0 ? std::min(in.layers - 1, room / per_layer) : 0;
            if (!cpu)                        reject("tiered", "CPU excluded by the device mask");
            else if (tiered.gpu_layers == 0) reject("tiered", "not even one layer fits in device memory");
            else out.add({tiered, id + " tiered", false, {}});
        }
    }
    return out;
}

// ----------------------------------------------------------------------------
// Budgeted validation on the real model
// ----------------------------------------------------------------------------
struct TrialOutcome {
    TrialMetrics metrics;
    bool         correct = false; // produced the reference tokens
    std::string  error;           // load, allocation or device failure (empty = ran)
    std::string  differs;         // how far an output that is not correct is from the reference
    double       cost_s  = 0.0;   // set when the trial ran before this call; otherwise it is timed
    bool         out_of_time = false; // stopped at the deadline: says nothing about the candidate
    double       repeat_s = 0.0;  // what a later trial will cost, without one-off set-up (0 = as much as this one)
};

enum class CandidateState : std::uint8_t { NotTried, Measured, Failed, Incorrect, NoTimeLeft };

struct ValidationResult {
    std::size_t       selected = 0;
    Validation        status   = Validation::Provisional;
    bool              replaced_incumbent = false;
    std::size_t       reference  = 0;             // what the challenger was compared with
    std::size_t       challenger = 0;             // candidate that met the incumbent in paired trials
    std::vector<PairedTrial> pairs;               // including earlier evidence passed in by the caller
    PromotionDecision decision;                   // meaningful when pairs > 0
    std::size_t       trials = 0;
    std::vector<CandidateState> state;            // per candidate
    std::vector<TrialMetrics>   screening;        // single screening trial per candidate
    std::vector<std::string>    error;
};

// One screening trial per candidate is enough to drop a much slower one, not to judge a close one
inline constexpr double kClearLoss = 0.10;

// Identical prefill work gets one common TTFT, so its noise cannot hide or invent a decode difference
inline PairedTrial comparable_pair(const StrategyPlan& a, const StrategyPlan& b, PairedTrial p) noexcept {
    if (same_prefill(a, b)) p.incumbent.first_ms = p.challenger.first_ms = 0.5 * (p.incumbent.first_ms + p.challenger.first_ms);
    return p;
}
inline double screening_gain(const StrategyPlan& a, const TrialMetrics& ma, const StrategyPlan& b, const TrialMetrics& mb, std::size_t steps = 0) noexcept {
    const PairedTrial p = comparable_pair(a, b, {0, false, ma, mb});
    return combined_gain(p.incumbent, p.challenger, steps);
}

// cands[0] is the incumbent or, with an empty cache, the default reference.
//   run(i, window) -> TrialOutcome   one isolated trial; `window` 0 = screening
//   now_s()                          monotonic seconds, shared with every other startup stage
// With `has_incumbent` the stored winner is replaced only through the promotion rules. Without one
// the fastest correct candidate is selected, and is provisional until those rules hold.
// `prior` continues an unfinished comparison of cands[0] with cands[1] from an earlier start: only
// that pair is measured, in new windows, and the decision uses old and new pairs together. `resume`
// marks such a comparison even if the earlier start had no time for a pair.
//   pair(ref, challenger, PairedTrial&) -> TrialOutcome   optional: measures two plans with the same
// prefill inside one sequence. Alternating every few tokens exposes both to the same clocks and heat,
// which separate runs do not. `window` and `challenger_first` are set by the caller; metrics are unused.
template <typename Run, typename Now, typename Pair = std::nullptr_t>
ValidationResult validate_candidates(const std::vector<StrategyCandidate>& cands, bool has_incumbent, double deadline_s,
                                     Run&& run, Now&& now_s, const PromotionRules& rules = {},
                                     std::vector<PairedTrial> prior = {}, bool resume = false, Pair&& pair = {}) {
    ValidationResult r;
    const bool resumed = (resume || !prior.empty()) && cands.size() == 2;
    r.state.assign(cands.size(), CandidateState::NotTried);
    r.screening.assign(cands.size(), {});
    r.error.assign(cands.size(), {});
    if (cands.empty()) return r;
    std::vector<double> cost(cands.size(), 0.0);
    double slowest = 0.0;

    const auto trial = [&](std::size_t i, std::uint32_t window, TrialMetrics& m) {
        const double t0 = now_s();
        TrialOutcome o = run(i, window);
        ++r.trials;
        const double took = std::max(now_s() - t0, o.cost_s);
        cost[i] = window == 0 && o.repeat_s > 0.0 ? std::min(took, o.repeat_s) : took;
        slowest = std::max(slowest, took);
        if (o.out_of_time) {
            // The text tells a candidate that started and did not finish from one that was never started
            if (window == 0) { r.state[i] = CandidateState::NoTimeLeft; r.error[i] = "did not finish in the time budget"; }
            return false;
        }
        if (!o.error.empty() || !o.metrics.valid()) {
            r.state[i] = CandidateState::Failed;
            r.error[i] = o.error.empty() ? "invalid measurement" : std::move(o.error);
            return false;
        }
        if (!o.correct) {
            r.state[i] = CandidateState::Incorrect;
            r.error[i] = "output differs from the reference" + (o.differs.empty() ? "" : ": " + o.differs);
            return false;
        }
        m = o.metrics;
        r.state[i] = CandidateState::Measured;
        return true;
    };

    // Screening order: reference, pinned candidates, then best prediction; unpredicted ones last
    std::vector<std::size_t> order(cands.size());
    for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
    const auto rank = [&](std::size_t i) {
        const TrialMetrics& p = cands[i].predicted;
        const int group = i == 0 ? 0 : (cands[i].pinned ? 1 : (p.valid() ? 2 : 3));
        const bool comparable = group == 2 && cands[0].predicted.valid();
        return std::pair<int, double>(group, comparable ? -combined_gain(cands[0].predicted, p, rules.decode_steps) : 0.0);
    };
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return rank(a) < rank(b); });
    const auto led_by_challenger = [](const std::vector<PairedTrial>& p) {
        return static_cast<std::size_t>(std::count_if(p.begin(), p.end(), [](const PairedTrial& t) { return t.challenger_first; }));
    };
    // The two screening trials of a resumed comparison form a pair, so their order alternates too
    const bool challenger_leads = resumed && 2 * led_by_challenger(prior) < prior.size();
    if (resumed) order = challenger_leads ? std::vector<std::size_t>{1, 0} : std::vector<std::size_t>{0, 1};
    for (const std::size_t i : order) {
        // Loading the model onto an accelerator in a new way cannot be interrupted: leave room for a slow one
        const bool reload = i != order.front() && cands[i].plan.uses_accelerator() &&
            std::none_of(cands.begin(), cands.end(), [&](const StrategyCandidate& c) {
                return r.state[static_cast<std::size_t>(&c - cands.data())] == CandidateState::Measured &&
                       same_residency(c.plan, cands[i].plan);
            });
        if (const double now = now_s(); now >= deadline_s || now + (reload ? 2.0 : 1.0) * slowest > deadline_s) {
            r.state[i] = CandidateState::NoTimeLeft;
            continue;
        }
        trial(i, 0, r.screening[i]);
    }

    const auto usable = [&](std::size_t i) { return r.state[i] == CandidateState::Measured; };
    if (resumed && (r.state[0] == CandidateState::NoTimeLeft || r.state[1] == CandidateState::NoTimeLeft)) {
        r.pairs = std::move(prior); // half a pair proves nothing: the earlier evidence and choice stand
        r.challenger = 1;
        r.selected = has_incumbent ? 0 : 1;
        return r;
    }
    std::size_t reference = 0;
    if (!usable(0)) {
        // The reference itself cannot run here: continue from the first candidate that can
        const auto it = std::find_if(order.begin(), order.end(), usable);
        if (it == order.end()) return r;
        // An incumbent that merely lacked time keeps its place; nothing was learned about it
        if (has_incumbent && r.state[0] == CandidateState::NoTimeLeft) return r;
        reference = *it;
    }
    std::size_t best = reference;
    double best_gain = -kClearLoss;
    if (resumed) {
        if (reference == 0 && usable(1)) best = 1;
    } else {
        for (std::size_t i = 0; i < cands.size(); ++i) {
            if (i == reference || !usable(i)) continue;
            const double g = screening_gain(cands[reference].plan, r.screening[reference], cands[i].plan, r.screening[i], rules.decode_steps);
            if (g > best_gain) { best_gain = g; best = i; }
        }
    }
    r.reference = r.challenger = reference; // challenger == reference: nobody was faster in screening
    r.selected = reference;
    r.replaced_incumbent = has_incumbent && reference != 0;
    if (best == reference) {
        if (has_incumbent && reference == 0) r.status = Validation::Validated;
        return r;
    }
    const bool was_selected = resumed && !has_incumbent; // the provisional choice of an earlier start
    if (was_selected || ((!has_incumbent || reference != 0) && best_gain > 0.0)) r.selected = best;
    r.challenger = best;

    // Paired trials in separate windows with alternating order. Screening samples are not reused,
    // because the challenger was chosen for having a good one.
    const std::size_t windows = std::max<std::size_t>(1, rules.min_windows);
    const std::size_t per_window = (rules.min_pairs + windows - 1) / windows;
    std::vector<PairedTrial>& pairs = r.pairs;
    pairs = std::move(prior);
    std::size_t before = 0;
    for (const PairedTrial& p : pairs) before = std::max<std::size_t>(before, p.window);
    constexpr bool kCanInterleave = !std::is_same_v<std::remove_cvref_t<Pair>, std::nullptr_t>;
    const bool interleaved = kCanInterleave && same_prefill(cands[reference].plan, cands[best].plan);
    double pair_cost = cost[reference] + cost[best];
    // A resumed pair was not picked by this screening, so its screening samples are fair evidence
    const bool screening_counts = resumed && !interleaved;
    if (screening_counts)
        pairs.push_back(comparable_pair(cands[0].plan, cands[1].plan,
                                        {static_cast<std::uint32_t>(before + 1), challenger_leads, r.screening[0], r.screening[1]}));
    for (std::size_t w = before + 1; w <= before + windows; ++w)
        for (std::size_t k = screening_counts && w == before + 1 ? 1 : 0; k < per_window; ++k) {
            if (now_s() + pair_cost > deadline_s) goto decide;
            PairedTrial p;
            p.window = static_cast<std::uint32_t>(w);
            p.challenger_first = 2 * led_by_challenger(pairs) < pairs.size();
            if constexpr (kCanInterleave) {
                if (interleaved) {
                    const double t0 = now_s();
                    TrialOutcome o = pair(reference, best, p);
                    ++r.trials;
                    pair_cost = now_s() - t0;
                    if (o.out_of_time) goto decide;
                    if (!o.error.empty() || !p.incumbent.valid() || !p.challenger.valid()) {
                        r.state[best] = CandidateState::Failed;
                        r.error[best] = o.error.empty() ? "invalid measurement" : std::move(o.error);
                        goto decide;
                    }
                    pairs.push_back(p);
                    continue;
                }
            }
            const auto measure = [&](bool challenger) {
                return challenger ? trial(best, p.window, p.challenger) : trial(reference, p.window, p.incumbent);
            };
            if (!measure(p.challenger_first) || !measure(!p.challenger_first)) goto decide;
            pairs.push_back(comparable_pair(cands[reference].plan, cands[best].plan, p));
        }
decide:
    if (!usable(best)) { r.selected = reference; return r; }
    if (!usable(reference)) { r.selected = best; r.replaced_incumbent = has_incumbent; return r; }
    r.decision = decide_promotion(pairs, rules);
    if (r.decision.promote()) {
        r.selected = best;
        r.status = Validation::Validated;
        r.replaced_incumbent = has_incumbent;
    } else if (has_incumbent && reference == 0) {
        r.status = Validation::Validated; // the stored winner stands
    } else if (reference == 0 && !needs_more_pairs(r.decision, rules)) {
        r.selected = reference;           // full evidence, and it does not support the challenger
        r.status = Validation::Validated;
    } else if (!pairs.empty()) {
        r.selected = r.decision.median_gain > 0.0 ? best : reference; // provisional: the paired trials decide
    }
    return r;
}

} // namespace drex::strategy
