#pragma once

#include "drex/profiler/workload.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <string>

namespace drex::strategy {

// ============================================================================
// Detects a lasting slowdown of the strategy in use. Observes only: it never changes a plan.
//
// Comparable samples share a power-of-two length bucket. A window is 5 requests (TTFT) or 128
// decode intervals (ITL). The first window of a bucket becomes its baseline; three consecutive
// windows more than 10 % slower than that are reported as drift. So are three windows more than 15 %
// slower than the time measured when the plan was selected, which catches a machine that was already
// slow when the baseline was taken. Fixed storage, no allocation.
// ============================================================================
class RuntimePerformanceMonitor {
public:
    static constexpr std::size_t kRequestWindow = 5;
    static constexpr std::size_t kDecodeWindow  = 128;
    static constexpr double      kSlowdown      = 1.10;
    static constexpr double      kDeviation     = 1.15;
    static constexpr int         kBadWindows    = 3;

    // Decode time of the selected plan at this KV length. Other lengths have no expectation.
    void expect_decode(std::size_t kv_tokens, double ms) noexcept {
        expected_slot_ = slot(kv_tokens);
        expected_ms_   = ms > 0.0 ? ms : 0.0;
    }

    void on_prefill(std::size_t tokens, double ms) noexcept {
        if (tokens == 0 || !(ms > 0.0)) return;
        if (const double m = feed(prefill_[slot(tokens)], ms / static_cast<double>(tokens), "time to first token"); m > 0.0)
            last_prefill_ = m;
    }
    void on_decode(std::size_t kv_tokens, double ms) noexcept {
        if (!(ms > 0.0)) return;
        const std::size_t s = slot(kv_tokens);
        if (const double m = feed(decode_[s], ms, "inter-token latency", s == expected_slot_ ? expected_ms_ : 0.0); m > 0.0) {
            last_decode_ = m;
            ++decode_windows_;
        }
    }

    // Median of the latest complete window, 0 = no complete window yet
    double prefill_ms_per_token() const noexcept { return last_prefill_; }
    double decode_ms() const noexcept { return last_decode_; }
    std::size_t decode_windows() const noexcept { return decode_windows_; }

    bool drifted() const noexcept { return metric_ != nullptr; }
    std::string reason() const {
        if (!metric_) return {};
        const int pct = static_cast<int>((ratio_ - 1.0) * 100.0 + 0.5);
        return std::string(metric_) + " is " + std::to_string(pct) + "% above " + reference_ + " in " +
               std::to_string(kBadWindows) + " consecutive windows";
    }
    void reset() noexcept { *this = RuntimePerformanceMonitor{}; }

private:
    template <std::size_t N>
    struct Channel {
        std::array<float, N> samples{};
        std::size_t count = 0;
        double baseline   = 0.0;
        int    bad        = 0; // consecutive windows above the baseline
        int    off        = 0; // consecutive windows above the expectation
    };

    static std::size_t slot(std::size_t n) noexcept {
        return std::min<std::size_t>(std::bit_width(std::max<std::size_t>(1, n) - 1), kSlots - 1);
    }

    // Returns the median when `v` completes a window, else 0
    template <std::size_t N>
    double feed(Channel<N>& c, double v, const char* metric, double expected = 0.0) noexcept {
        c.samples[c.count++] = static_cast<float>(v);
        if (c.count < N) return 0.0;
        c.count = 0;
        std::nth_element(c.samples.begin(), c.samples.begin() + N / 2, c.samples.end());
        const double median = c.samples[N / 2];
        c.off = expected > 0.0 && median > expected * kDeviation ? c.off + 1 : 0;
        if (c.off >= kBadWindows) report(metric, "the value it was selected for", median / expected);
        if (c.baseline <= 0.0) { c.baseline = median; return median; }
        c.bad = median > c.baseline * kSlowdown ? c.bad + 1 : 0;
        if (c.bad >= kBadWindows) report(metric, "its baseline", median / c.baseline);
        return median;
    }

    void report(const char* metric, const char* reference, double ratio) noexcept {
        if (metric_) return; // the first finding stands
        metric_ = metric; reference_ = reference; ratio_ = ratio;
    }

    static constexpr std::size_t kSlots = 20; // up to 2^19 tokens
    std::array<Channel<kRequestWindow>, kSlots> prefill_{};
    std::array<Channel<kDecodeWindow>, kSlots>  decode_{};
    const char* metric_ = nullptr;
    const char* reference_ = "";
    std::size_t expected_slot_ = 0;
    double      expected_ms_   = 0.0;
    double      ratio_  = 0.0;
    double      last_prefill_ = 0.0, last_decode_ = 0.0;
    std::size_t decode_windows_ = 0;
};

} // namespace drex::strategy
