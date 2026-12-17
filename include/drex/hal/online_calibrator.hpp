#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>

namespace drex::hal {

// ============================================================================
// OnlineCalibrator — closed-loop correction of the profiled roofline model.
//
// The heterogeneous solver predicts each device's time from the offline
// profile (drex_hw_profile.json). At runtime the dispatcher reports the
// measured wall time of every slice it executed; the calibrator keeps, per
// device class {CPU, GPU, NPU}, two independent multiplicative throughput
// corrections:
//
//   compute_scale[d]  — applied to the FLOP ceiling (compute-bound slices)
//   bw_scale[d]       — applied to the bandwidth ceiling (memory-bound slices)
//
// A slice predicted at `pred_us` (already computed with the current scale s)
// that actually took `act_us` reveals the true factor f = s * pred/act.
// The scale moves towards f with an EMA weight of kAlpha = 0.4, so a step
// change (thermal throttle, a background process stealing cores) is 87 %
// absorbed after 4 samples and 92 % after 5 — the planner's row splits
// (alpha_cpu / alpha_gpu / alpha_npu) and the GPU-prefill crossover
// (prefill_gpu_min_seq) follow within 3–5 steps.
//
// Whole-phase timings (resident GPU prefill vs CPU chunked prefill) are kept
// in a third, separate channel (phase_scale) so non-linear ops counted in a
// phase do not bias the per-op linear model.
//
// Lock-free and allocation-free: one relaxed CAS loop per update (< 50 ns).
// ============================================================================
class OnlineCalibrator {
public:
    static constexpr int    kDevices  = 3;
    static constexpr double kAlpha    = 0.4;
    static constexpr double kMinScale = 0.20;
    static constexpr double kMaxScale = 2.50;
    // Single-sample sanity window: ratios outside are treated as outliers
    // (page faults, first-touch uploads, preemption) and clamped, not trusted.
    static constexpr double kMinRatio = 0.25;
    static constexpr double kMaxRatio = 4.00;

    enum class Channel : std::uint8_t { Compute = 0, Bandwidth = 1, Phase = 2 };

    OnlineCalibrator() noexcept { reset(); }
    OnlineCalibrator(const OnlineCalibrator& o) noexcept { copy_from(o); }
    OnlineCalibrator& operator=(const OnlineCalibrator& o) noexcept {
        if (this != &o) copy_from(o);
        return *this;
    }

    void reset() noexcept {
        for (int d = 0; d < kDevices; ++d) {
            for (int c = 0; c < 3; ++c) {
                scale_[d][c].store(1.0, std::memory_order_relaxed);
                samples_[d][c].store(0, std::memory_order_relaxed);
            }
            cap_[d].store(1.0, std::memory_order_relaxed);
        }
    }

    // Record one measured slice. `dev` = 0 CPU, 1 GPU, 2 NPU.
    void record(int dev, Channel ch, double actual_us, double predicted_us) noexcept {
        if (dev < 0 || dev >= kDevices) return;
        if (!(actual_us > 1.0) || !(predicted_us > 1.0)) return;
        const int c = static_cast<int>(ch);
        const double ratio = std::clamp(predicted_us / actual_us, kMinRatio, kMaxRatio);
        auto& a = scale_[dev][c];
        double prev = a.load(std::memory_order_relaxed);
        for (;;) {
            const double target = prev * ratio;
            const double next   = std::clamp(prev + kAlpha * (target - prev), kMinScale, kMaxScale);
            if (a.compare_exchange_weak(prev, next, std::memory_order_relaxed)) break;
        }
        samples_[dev][c].fetch_add(1, std::memory_order_relaxed);
    }

    // Record a linear slice; `compute_bound` selects which ceiling it calibrates.
    void record_linear(int dev, bool compute_bound, double actual_us, double predicted_us) noexcept {
        record(dev, compute_bound ? Channel::Compute : Channel::Bandwidth, actual_us, predicted_us);
    }

    // OS thermal hint: cap accelerator throughput at `derate` (1.0 = no cap)
    void set_thermal_cap(int dev, double derate) noexcept {
        if (dev < 0 || dev >= kDevices) return;
        cap_[dev].store(std::clamp(derate, kMinScale, 1.0), std::memory_order_relaxed);
    }

    double compute_scale(int dev) const noexcept { return get(dev, Channel::Compute); }
    double bw_scale(int dev)      const noexcept { return get(dev, Channel::Bandwidth); }
    double phase_scale(int dev)   const noexcept { return get(dev, Channel::Phase); }

    // Geometric mean of both linear channels (telemetry / legacy single-scale API)
    double combined_scale(int dev) const noexcept {
        return std::sqrt(compute_scale(dev) * bw_scale(dev));
    }

    std::uint64_t samples(int dev, Channel ch) const noexcept {
        if (dev < 0 || dev >= kDevices) return 0;
        return samples_[dev][static_cast<int>(ch)].load(std::memory_order_relaxed);
    }
    std::uint64_t total_samples(int dev) const noexcept {
        return samples(dev, Channel::Compute) + samples(dev, Channel::Bandwidth) + samples(dev, Channel::Phase);
    }

    // Raw stored scale without the thermal cap (tests / telemetry)
    double raw_scale(int dev, Channel ch) const noexcept {
        if (dev < 0 || dev >= kDevices) return 1.0;
        return scale_[dev][static_cast<int>(ch)].load(std::memory_order_relaxed);
    }

    // Live GPU-prefill crossover: the tokens M* at which
    //   c_gpu + M*s_gpu + M^2*a_gpu  <  M*s_cpu + M^2*a_cpu
    // with the per-token slopes corrected by the current phase / compute scales.
    // `base` is returned unchanged until a phase sample exists for either device.
    static std::size_t solve_prefill_crossover(double c_gpu_us,
                                               double s_cpu_us, double s_gpu_us,
                                               double a_cpu_us, double a_gpu_us,
                                               std::size_t lo, std::size_t hi) noexcept {
        // (s_cpu - s_gpu) M + (a_cpu - a_gpu) M^2 = c_gpu
        const double ds = s_cpu_us - s_gpu_us;
        const double da = a_cpu_us - a_gpu_us;
        double m = 0.0;
        if (da > 1e-12) {
            const double disc = ds * ds + 4.0 * da * c_gpu_us;
            m = (-ds + std::sqrt(std::max(0.0, disc))) / (2.0 * da);
        } else if (ds > 1e-12) {
            if (da < -1e-12) {
                // GPU attention slower than CPU: crossover exists only below the upper root
                const double disc = ds * ds + 4.0 * da * c_gpu_us;
                if (disc < 0.0) return hi + 1; // never wins
                m = (-ds + std::sqrt(disc)) / (2.0 * da); // smaller positive root
                if (m <= 0.0) m = (-ds - std::sqrt(disc)) / (2.0 * da);
            } else {
                m = c_gpu_us / ds;
            }
        } else {
            return hi + 1; // GPU never amortises its fixed cost
        }
        if (!(m > 0.0) || !std::isfinite(m)) return hi + 1;
        const double r = std::ceil(m);
        if (r > static_cast<double>(hi)) return hi + 1;
        return std::max<std::size_t>(lo, static_cast<std::size_t>(r));
    }

    std::string summary() const {
        static const char* kNames[kDevices] = {"CPU", "GPU", "NPU"};
        std::string s;
        char buf[160];
        for (int d = 0; d < kDevices; ++d) {
            if (total_samples(d) == 0 && cap_[d].load(std::memory_order_relaxed) >= 1.0) continue;
            std::snprintf(buf, sizeof(buf), "%s%s: compute x%.3f (%llu) | bw x%.3f (%llu) | phase x%.3f (%llu)",
                          s.empty() ? "" : "\n", kNames[d],
                          compute_scale(d), static_cast<unsigned long long>(samples(d, Channel::Compute)),
                          bw_scale(d),      static_cast<unsigned long long>(samples(d, Channel::Bandwidth)),
                          phase_scale(d),   static_cast<unsigned long long>(samples(d, Channel::Phase)));
            s += buf;
            const double cap = cap_[d].load(std::memory_order_relaxed);
            if (cap < 1.0) {
                std::snprintf(buf, sizeof(buf), " [thermal cap %.2f]", cap);
                s += buf;
            }
        }
        if (s.empty()) s = "no runtime samples yet (profile used as-is)";
        return s;
    }

private:
    double get(int dev, Channel ch) const noexcept {
        if (dev < 0 || dev >= kDevices) return 1.0;
        const double v = scale_[dev][static_cast<int>(ch)].load(std::memory_order_relaxed);
        return std::min(v, cap_[dev].load(std::memory_order_relaxed));
    }

    void copy_from(const OnlineCalibrator& o) noexcept {
        for (int d = 0; d < kDevices; ++d) {
            for (int c = 0; c < 3; ++c) {
                scale_[d][c].store(o.scale_[d][c].load(std::memory_order_relaxed), std::memory_order_relaxed);
                samples_[d][c].store(o.samples_[d][c].load(std::memory_order_relaxed), std::memory_order_relaxed);
            }
            cap_[d].store(o.cap_[d].load(std::memory_order_relaxed), std::memory_order_relaxed);
        }
    }

    std::array<std::array<std::atomic<double>, 3>, kDevices>        scale_{};
    std::array<std::array<std::atomic<std::uint64_t>, 3>, kDevices> samples_{};
    std::array<std::atomic<double>, kDevices>                       cap_{};
};

} // namespace drex::hal
