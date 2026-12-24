#pragma once

#include "drex/profiler/hw_profile.hpp"

#include <cstdint>
#include <filesystem>

namespace drex::tuner {

// What placement has to know about this machine when nobody ran drex_probe: its accelerators and roughly how fast they are, and the
// bandwidth of the memory. Without it an engine on a machine with a GPU would run on the CPU and say nothing.
//
// `hw` is a live profile. Fills in `accelerators` for the device classes in `hw_mask` and the memory bandwidth. The first call on a
// machine measures for a second or two; later ones read the result from `cache_root`, until a device or a driver changes.
// `may_measure` false: only a stored result is used. Returns false when nothing was added.
bool complete_profile(HardwareProfile& hw, std::uint8_t hw_mask, const std::filesystem::path& cache_root, bool may_measure);

} // namespace drex::tuner
