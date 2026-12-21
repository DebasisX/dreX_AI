#pragma once

#include <algorithm>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace drex::strategy {

// ============================================================================
// Roofline estimate of one phase (pure arithmetic: no clocks, devices or I/O)
//
// Three separate values: the hardware ceiling (peak rates), the prediction (sustained rates plus
// known overheads) and the measured time. GFLOP/s and GB/s are both "per nanosecond" rates.
// ============================================================================
struct DeviceRates {
    double peak_gflops = 0.0, peak_gbps = 0.0;           // 0 = unknown
    double sustained_gflops = 0.0, sustained_gbps = 0.0;
    bool known() const noexcept { return peak_gflops > 0.0 && peak_gbps > 0.0 && sustained_gflops > 0.0 && sustained_gbps > 0.0; }
};

struct PhaseWork {
    std::string device;
    double flops = 0.0;
    double bytes = 0.0;       // moved between memory and the device
    double overhead_ms = 0.0; // launch, conversion and synchronisation that cannot overlap
};

// T = F / P or D / BW, whichever is longer
inline double roofline_ms(double flops, double bytes, double gflops, double gbps) noexcept {
    if (gflops <= 0.0 || gbps <= 0.0) return 0.0;
    return std::max(flops / gflops, bytes / gbps) / 1e6;
}

struct RooflineEstimate {
    std::string phase, device;
    double flops = 0.0, bytes = 0.0;
    double intensity = 0.0;       // flops per byte
    bool   compute_bound = false; // on sustained rates
    DeviceRates rates;            // of the part that takes longest
    double ceiling_ms   = 0.0;    // no implementation can be faster than the peak rates allow
    double predicted_ms = 0.0;
    double overhead_ms  = 0.0;    // included in predicted_ms
    double achieved_ms  = 0.0;    // 0 = not measured

    bool   valid() const noexcept { return ceiling_ms > 0.0 && predicted_ms > 0.0; }
    // Not capped: above 1 means a ceiling in the profile is too low, which the report must show
    double efficiency() const noexcept { return achieved_ms > 0.0 ? ceiling_ms / achieved_ms : 0.0; }
    bool   above_ceiling() const noexcept { return efficiency() > 1.0; }
    double unexplained_ms() const noexcept { return achieved_ms > 0.0 ? achieved_ms - predicted_ms : 0.0; }
};

// Parts that run one after another (accelerator layers, then the CPU output layer). Invalid when any
// rate is unknown: a partial sum would look like an answer.
inline RooflineEstimate estimate_sequential(std::string phase, const std::vector<std::pair<PhaseWork, DeviceRates>>& parts,
                                            double achieved_ms) {
    RooflineEstimate e;
    e.phase = std::move(phase);
    double longest = -1.0;
    for (const auto& [w, r] : parts) {
        if (!r.known()) return RooflineEstimate{.phase = e.phase, .device = w.device, .rates = {}};
        const double t = roofline_ms(w.flops, w.bytes, r.sustained_gflops, r.sustained_gbps);
        e.flops += w.flops;
        e.bytes += w.bytes;
        e.ceiling_ms   += roofline_ms(w.flops, w.bytes, r.peak_gflops, r.peak_gbps);
        e.predicted_ms += t + w.overhead_ms;
        e.overhead_ms  += w.overhead_ms;
        e.device += (e.device.empty() ? "" : " + ") + w.device;
        if (t > longest) {
            longest = t;
            e.rates = r;
            e.compute_bound = w.flops / r.sustained_gflops >= w.bytes / r.sustained_gbps;
        }
    }
    e.intensity   = e.bytes > 0.0 ? e.flops / e.bytes : 0.0;
    e.achieved_ms = achieved_ms;
    return e;
}

} // namespace drex::strategy
