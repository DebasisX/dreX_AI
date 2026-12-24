#pragma once

#include <atomic>
#include <cstdint>

namespace drex {

// Work that belongs before a model is ready: packing weights for the CPU, putting weights on a device.
// The counters are process-wide; a request that moves them made its user wait.
struct SetupCounters { std::atomic<std::uint64_t> packs{0}, uploads{0}; };
inline SetupCounters& setup_counters() noexcept { static SetupCounters c; return c; }

struct SetupWork {
    std::uint64_t packs = 0, uploads = 0;
    bool operator==(const SetupWork&) const = default;
    static SetupWork now() noexcept {
        const SetupCounters& c = setup_counters();
        return {c.packs.load(std::memory_order_relaxed), c.uploads.load(std::memory_order_relaxed)};
    }
};

} // namespace drex
