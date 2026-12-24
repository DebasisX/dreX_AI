#include "drex/tuner/quick_profile.hpp"

#include "drex/common/parallel.hpp"
#include "drex/hal/backend.hpp"
#include "drex/profiler/probes/cpu_peak.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>

namespace drex::tuner {
namespace {

constexpr int kRevision = 1; // of what is measured and how

// Everything the result depends on, as a file name
std::string key_of(const ProfileFingerprint& host, const std::vector<hal::IComputeBackend*>& devices) {
    std::string all = std::to_string(kRevision) + "|" + host.cpu_model + "|" + host.isa_name + "|" + host.kernel_abi_version;
    for (const auto* d : devices)
        all += "|" + std::string(hal::backend_kind_name(d->kind())) + ":" + std::to_string(d->caps().device_index) + ":" + d->caps().name + ":" + d->caps().driver_ver;
    std::uint64_t h = 0xCBF29CE484222325ull;
    for (const char c : all) h = (h ^ static_cast<unsigned char>(c)) * 0x100000001B3ull;
    char name[40];
    std::snprintf(name, sizeof name, "machine-%016llx.json", static_cast<unsigned long long>(h));
    return name;
}

HardwareProfile measure(const HardwareProfile& live, const std::vector<hal::IComputeBackend*>& devices) {
    HardwareProfile out = live;
    out.accelerators.clear();
    if (probes::cpu_peak_supported()) {
        ThreadPool pool(live);
        probes::PeakOptions quick;
        quick.samples   = 3;
        quick.sample_ms = 2.0;
        double read = 0.0;
        for (const auto& p : probes::measure_memory_peaks(live, pool, quick))
            if (p.level == "dram" && p.op == "read") read = std::max(read, p.gbps.median);
        if (read > 0.0) out.mem_bw_gbps = out.local_mem_bw_gbps = read;
    } // the workers are gone before the devices are measured
    for (auto* d : devices)
        if (auto p = d->profile_device()) out.accelerators.push_back(std::move(*p));
    return out;
}

} // namespace

bool complete_profile(HardwareProfile& hw, std::uint8_t hw_mask, const std::filesystem::path& cache_root, bool may_measure) {
    auto& reg = hal::BackendRegistry::instance();
    reg.discover_all();
    const auto devices = reg.available_backends();
    if (devices.empty()) return false;

    static std::mutex mu;
    static std::map<std::string, HardwareProfile> known; // of this process
    const std::lock_guard<std::mutex> lk(mu);
    const std::string key = key_of(HardwareProfile::live_fingerprint(), devices);
    auto it = known.find(key);
    if (it == known.end()) {
        const std::filesystem::path file = cache_root.empty() ? std::filesystem::path{} : cache_root / key;
        std::error_code ec;
        Result<HardwareProfile> stored = fail(ErrorCode::NotInitialized, "not stored");
        if (!file.empty() && std::filesystem::exists(file, ec)) stored = HardwareProfile::load_json(file);
        if (!stored || stored->accelerators.empty()) {
            if (!may_measure) return false;
            stored = measure(hw, devices);
            if (!file.empty()) {
                std::filesystem::create_directories(cache_root, ec);
                (void)stored->save_json(file); // a cache that cannot be written only costs the time again
            }
        }
        it = known.emplace(key, std::move(*stored)).first;
    }
    for (const auto& a : it->second.accelerators) {
        const std::uint8_t bit = a.caps.device_class == hal::DeviceClass::GPU ? hal::kMaskGPU : a.caps.device_class == hal::DeviceClass::NPU ? hal::kMaskNPU : 0;
        if (a.caps.available && (hw_mask & bit) != 0) hw.accelerators.push_back(a);
    }
    if (it->second.mem_bw_gbps > 0.0) {
        hw.mem_bw_gbps       = it->second.mem_bw_gbps;
        hw.local_mem_bw_gbps = it->second.local_mem_bw_gbps;
    }
    return !hw.accelerators.empty();
}

} // namespace drex::tuner
