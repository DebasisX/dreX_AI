#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace drex::strategy {

// ============================================================================
// Incumbent vs challenger decision (pure: no clocks, devices or I/O)
// ============================================================================

// Latencies of one trial in ms, lower is better. Text: TTFT + median ITL. Image generation:
// `first` = total latency and `step` = median denoising step (same equal weighting).
struct TrialMetrics {
    double first_ms    = 0.0;
    double step_ms     = 0.0;
    double step_p95_ms = 0.0; // 0 = not measured for this workload

    bool valid() const noexcept {
        return std::isfinite(first_ms) && first_ms > 0.0 && std::isfinite(step_ms) && step_ms > 0.0 &&
               std::isfinite(step_p95_ms) && step_p95_ms >= 0.0;
    }
};

struct PairedTrial {
    std::uint32_t window = 0;         // independent measurement window
    bool challenger_first = false;    // execution order inside the pair
    TrialMetrics incumbent;
    TrialMetrics challenger;
};

struct PromotionRules {
    double      min_gain             = 0.02;
    double      max_first_regression = 0.05;
    double      max_step_regression  = 0.05;
    double      max_p95_regression   = 0.05;
    std::size_t min_pairs            = 5;
    std::size_t min_windows          = 2;
    std::size_t bootstrap_samples    = 2000;
    double      confidence           = 0.95;
    // Zero preserves the balanced objective for serving and non-text workloads.
    std::size_t decode_steps         = 0;
};

enum class PromotionVerdict : std::uint8_t {
    Promote,
    InvalidSamples,
    TooFewPairs,
    TooFewWindows,
    OrderNotAlternated,
    GainTooSmall,
    FirstRegressed,
    StepRegressed,
    P95Regressed,
    WindowNotPositive,
    NotSignificant,
};

inline const char* promotion_verdict_name(PromotionVerdict v) noexcept {
    switch (v) {
        case PromotionVerdict::Promote:            return "promote";
        case PromotionVerdict::InvalidSamples:     return "invalid_samples";
        case PromotionVerdict::TooFewPairs:        return "too_few_pairs";
        case PromotionVerdict::TooFewWindows:      return "too_few_windows";
        case PromotionVerdict::OrderNotAlternated: return "order_not_alternated";
        case PromotionVerdict::GainTooSmall:       return "gain_below_threshold";
        case PromotionVerdict::FirstRegressed:     return "ttft_regressed";
        case PromotionVerdict::StepRegressed:      return "itl_regressed";
        case PromotionVerdict::P95Regressed:       return "p95_itl_regressed";
        case PromotionVerdict::WindowNotPositive:  return "window_not_positive";
        case PromotionVerdict::NotSignificant:     return "not_significant";
    }
    return "unknown";
}

struct PromotionDecision {
    PromotionVerdict verdict = PromotionVerdict::TooFewPairs;
    double      median_gain      = 0.0;
    double      ci_low           = 0.0;
    double      ci_high          = 0.0;
    double      first_regression = 0.0; // median challenger/incumbent - 1 (negative = faster)
    double      step_regression  = 0.0;
    double      p95_regression   = 0.0;
    std::size_t pairs   = 0;
    std::size_t windows = 0;
    bool promote() const noexcept { return verdict == PromotionVerdict::Promote; }
};

inline double median_of(std::vector<double> v) noexcept {
    if (v.empty()) return 0.0;
    const std::size_t mid = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid), v.end());
    const double hi = v[mid];
    if (v.size() % 2) return hi;
    return 0.5 * (hi + *std::max_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid)));
}

// G = 0.5 (1 - first_C / first_I) + 0.5 (1 - step_C / step_I)
inline double request_ms(const TrialMetrics& m, std::size_t steps) noexcept {
    return m.first_ms + static_cast<double>(steps) * m.step_ms;
}

inline double combined_gain(const TrialMetrics& incumbent, const TrialMetrics& challenger,
                            std::size_t steps = 0) noexcept {
    if (steps) return 1.0 - request_ms(challenger, steps) / request_ms(incumbent, steps);
    return 0.5 * (1.0 - challenger.first_ms / incumbent.first_ms) +
           0.5 * (1.0 - challenger.step_ms / incumbent.step_ms);
}

// Every rule must hold; anything short of that keeps the incumbent. Deterministic for equal input.
inline PromotionDecision decide_promotion(std::span<const PairedTrial> trials, const PromotionRules& rules = {}) {
    PromotionDecision d;
    d.pairs = trials.size();

    std::vector<double> gains, first, step, p95;
    struct Window { std::uint32_t id; std::vector<double> gains; };
    std::vector<Window> windows;
    std::size_t challenger_first = 0;
    for (const PairedTrial& t : trials) {
        if (!t.incumbent.valid() || !t.challenger.valid()) {
            d.verdict = PromotionVerdict::InvalidSamples;
            return d;
        }
        const double g = combined_gain(t.incumbent, t.challenger, rules.decode_steps);
        gains.push_back(g);
        first.push_back(t.challenger.first_ms / t.incumbent.first_ms - 1.0);
        step.push_back(t.challenger.step_ms / t.incumbent.step_ms - 1.0);
        if (t.incumbent.step_p95_ms > 0.0 && t.challenger.step_p95_ms > 0.0)
            p95.push_back(rules.decode_steps ?
                (t.challenger.first_ms + rules.decode_steps * t.challenger.step_p95_ms) /
                (t.incumbent.first_ms + rules.decode_steps * t.incumbent.step_p95_ms) - 1.0 :
                t.challenger.step_p95_ms / t.incumbent.step_p95_ms - 1.0);
        challenger_first += t.challenger_first ? 1 : 0;
        auto w = std::find_if(windows.begin(), windows.end(), [&](const Window& x) { return x.id == t.window; });
        if (w == windows.end()) { windows.push_back({t.window, {}}); w = windows.end() - 1; }
        w->gains.push_back(g);
    }
    d.windows          = windows.size();
    d.median_gain      = median_of(gains);
    d.first_regression = median_of(first);
    d.step_regression  = median_of(step);
    d.p95_regression   = median_of(p95);
    if (gains.empty()) return d;

    // Paired percentile bootstrap of the median gain, resampled inside each window
    std::uint64_t state = 0x9E3779B97F4A7C15ull;
    const auto next = [&state]() noexcept { // splitmix64
        std::uint64_t z = (state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    };
    const std::size_t samples = std::max<std::size_t>(100, rules.bootstrap_samples);
    std::vector<double> medians, resample;
    medians.reserve(samples);
    for (std::size_t s = 0; s < samples; ++s) {
        resample.clear();
        for (const Window& w : windows)
            for (std::size_t i = 0; i < w.gains.size(); ++i) resample.push_back(w.gains[next() % w.gains.size()]);
        medians.push_back(median_of(resample));
    }
    std::sort(medians.begin(), medians.end());
    const double tail = (1.0 - std::clamp(rules.confidence, 0.5, 0.999)) * 0.5;
    const auto   lo   = static_cast<std::size_t>(tail * static_cast<double>(samples));
    d.ci_low  = medians[std::min(lo, samples - 1)];
    d.ci_high = medians[samples - 1 - std::min(lo, samples - 1)];

    const std::size_t incumbent_first = trials.size() - challenger_first;
    const std::size_t imbalance = challenger_first > incumbent_first ? challenger_first - incumbent_first
                                                                     : incumbent_first - challenger_first;
    if (d.pairs < rules.min_pairs)                               d.verdict = PromotionVerdict::TooFewPairs;
    else if (d.windows < rules.min_windows)                      d.verdict = PromotionVerdict::TooFewWindows;
    else if (imbalance > d.windows)                              d.verdict = PromotionVerdict::OrderNotAlternated;
    else if (d.first_regression > rules.max_first_regression)    d.verdict = PromotionVerdict::FirstRegressed;
    else if (d.step_regression > rules.max_step_regression)      d.verdict = PromotionVerdict::StepRegressed;
    else if (d.p95_regression > rules.max_p95_regression)        d.verdict = PromotionVerdict::P95Regressed;
    else if (d.median_gain < rules.min_gain)                     d.verdict = PromotionVerdict::GainTooSmall;
    else if (std::any_of(windows.begin(), windows.end(),
                         [](const Window& w) { return median_of(w.gains) <= 0.0; }))
                                                                 d.verdict = PromotionVerdict::WindowNotPositive;
    else if (d.ci_low <= 0.0)                                    d.verdict = PromotionVerdict::NotSignificant;
    else                                                         d.verdict = PromotionVerdict::Promote;
    return d;
}

// True while another pair could still change the outcome: below the minimum evidence, a sufficient gain that is
// not significant yet, or a proven gain held back only by a latency-regression check, which is the noisiest
// statistic. Capped at four times the minimum.
inline bool needs_more_pairs(const PromotionDecision& d, const PromotionRules& rules = {}) noexcept {
    if (d.pairs < rules.min_pairs || d.windows < rules.min_windows) return true;
    if (d.pairs >= 4 * rules.min_pairs) return false;
    if (d.verdict == PromotionVerdict::NotSignificant || d.verdict == PromotionVerdict::OrderNotAlternated) return true;
    const bool held_back = d.verdict == PromotionVerdict::P95Regressed || d.verdict == PromotionVerdict::FirstRegressed;
    return held_back && d.median_gain >= rules.min_gain && d.ci_low > 0.0;
}

} // namespace drex::strategy
