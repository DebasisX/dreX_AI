#pragma once

#include "drex/common/types.hpp"
#include "drex/kernels/cpu/tile/tile_kernel.hpp"

#include <cstddef>
#include <cstdint>

namespace drex::tile {

inline std::size_t padded_k(std::size_t k) noexcept { return (k + kKUnit - 1) / kKUnit * kKUnit; }

// 64-byte aligned per-thread scratch that only grows
template <int Slot>
inline void* scratch(std::size_t bytes) {
    static thread_local aligned_vector<std::uint8_t> buf;
    if (buf.size() < bytes) buf.resize(bytes + 4096);
    return buf.data();
}

} // namespace drex::tile
