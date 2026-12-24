#pragma once

#include "drex/common/numa_mem.hpp"
#include "drex/common/types.hpp"
#include "drex/kernels/cpu/tile/tile_kernel.hpp"

#include <cstddef>
#include <cstdint>

namespace drex::tile {

inline std::size_t padded_k(std::size_t k) noexcept { return (k + kKUnit - 1) / kKUnit * kKUnit; }

// 64-byte aligned per-thread scratch that only grows. Large blocks get 2 MB pages where the system has them: blocks sized for the
// second-level cache would otherwise be scattered over small pages and evict parts of themselves.
template <int Slot>
inline void* scratch(std::size_t bytes) {
    static thread_local aligned_vector<std::uint8_t> small;
    static thread_local numa::LargePageBuffer large;
    constexpr std::size_t kLarge = std::size_t{2} << 20;
    if (bytes >= kLarge / 4) {
        if (large.size() < bytes) {
            large = {}; // the old block goes first
            large = numa::LargePageBuffer((bytes + kLarge - 1) / kLarge * kLarge);
        }
        return large.data();
    }
    if (small.size() < bytes) small.resize(bytes + 4096);
    return small.data();
}

} // namespace drex::tile
