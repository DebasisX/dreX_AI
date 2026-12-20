#pragma once

#include <chrono>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <limits>

namespace drex::strategy {

// One instance per model. Backends retain the shared state across placement
// changes. Keys describe reconstructible choices, never driver handles.
struct KernelSearch {
    using Clock = std::chrono::steady_clock;
    using Choices = std::map<std::string, int>;
    Choices choices;
    Clock::time_point deadline = Clock::time_point::max();
    bool offline = false;
    bool interrupted = false;
    std::size_t trials = 0, reused = 0;

    bool allowed() const noexcept { return !offline && Clock::now() < deadline; }
    int lookup(const std::string& key) noexcept {
        auto it = choices.find(key);
        if (it == choices.end()) return -1;
        ++reused;
        return it->second;
    }
    void limit(double seconds) {
        deadline = Clock::now() + std::chrono::duration_cast<Clock::duration>(
            std::chrono::duration<double>(seconds));
    }
};

} // namespace drex::strategy
