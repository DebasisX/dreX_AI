#pragma once

#include "drex/tuner/autotuner.hpp"
#include "drex/profiler/hw_profile.hpp"

#include <filesystem>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>

namespace drex {

inline std::string run_device_profiler(
    const std::filesystem::path& out_json,
    const std::function<void(int, const std::string&)>& on_progress)
{
    if (on_progress) on_progress(5, "Probing ARMv9/NEON CPU topology, caches & ISA...");
    HardwareProfile hw = HardwareProfile::probe_live();

    AutotuneOptions opts;
    opts.quick          = false;
    opts.mobile_dims    = true;
    opts.verbose_stdout = false;
    opts.on_progress    = on_progress;
    (void)run_hardware_autotune(hw, opts);

    if (on_progress) on_progress(95, "Saving tuned heterogeneous hardware profile...");
    if (out_json.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(out_json.parent_path(), ec);
    }
    if (!hw.save_json(out_json)) {
        return {};
    }

    std::ifstream ifs(out_json);
    std::ostringstream ss;
    if (ifs) ss << ifs.rdbuf();
    if (on_progress) on_progress(100, "Peak performance profile complete!");
    return ss.str();
}

} // namespace drex
