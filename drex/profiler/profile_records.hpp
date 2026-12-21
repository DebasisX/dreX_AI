#pragma once

#include "drex/hal/device.hpp"
#include "drex/common/json_lite.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace drex {

// ============================================================================
// Profile schema v7: rooflines with their evidence, per physical device
// ============================================================================

// Median of repeated rates. `burst` is the best single sample; `dispersion` is the median absolute
// deviation relative to the median.
struct Measurement {
    double        median = 0.0, burst = 0.0, dispersion = 0.0;
    std::uint32_t samples = 0;

    bool valid() const noexcept { return samples > 0 && median > 0.0; }

    static Measurement of(std::vector<double> rates) {
        std::erase_if(rates, [](double r) { return !std::isfinite(r) || r <= 0.0; });
        Measurement m;
        if (rates.empty()) return m;
        const auto mid = [](std::vector<double>& v) {
            std::sort(v.begin(), v.end());
            return 0.5 * (v[v.size() / 2] + v[(v.size() - 1) / 2]);
        };
        m.samples = static_cast<std::uint32_t>(rates.size());
        m.median  = mid(rates);
        m.burst   = rates.back();
        for (double& r : rates) r = std::abs(r - m.median);
        m.dispersion = mid(rates) / m.median;
        return m;
    }
};

// One piece of silicon. Several APIs driving it are alternatives, not extra capacity.
struct PhysicalDevice {
    std::string              id;       // stable across restarts and driver updates
    hal::DeviceClass         device_class = hal::DeviceClass::CPU;
    std::string              name, vendor;
    bool                     unified_memory = false;
    std::vector<std::string> backends; // "vulkan:0", "opencl:0"
};

// One measured ceiling. supported = false keeps the reason instead of a zero that looks measured.
struct CeilingRecord {
    std::string   device;              // PhysicalDevice::id
    std::string   backend;
    std::string   kind;                // "memory" | "compute" | "transfer"
    std::string   pattern;             // "sequential", "strided", "aliased", "copy", "streams4", "kv_read", "gemm", "gemv",
                                       // "h2d", "d2h", "kv_export", "launch", "sync"
    std::string   level;               // "l1", "l2", "llc", "dram", "device"; "" for compute and transfer
    std::string   dtype;               // "" for memory
    std::size_t   threads = 0;         // 0 = not applicable
    std::size_t   working_set = 0;     // bytes
    std::size_t   batch = 0, rows = 0, cols = 0; // kv_read: rows = context tokens
    std::string   unit;                // "GB/s" | "GFLOP/s" | "us"
    Measurement   value;
    bool          supported = true;
    std::string   reason;
};

namespace profile_detail {

// "Intel(R) Iris(R) Xe Graphics (iGPU)" -> "intel-iris-xe-graphics". APIs spell the marks differently and
// append notes in brackets ("(iGPU)", "[DirectML FP16]") that say nothing about which device it is.
inline std::string normalized_name(const std::string& s) {
    std::string low;
    for (char ch : s) low += ch >= 'A' && ch <= 'Z' ? static_cast<char>(ch - 'A' + 'a') : ch;
    for (const auto& [open, close] : {std::pair{'(', ')'}, std::pair{'[', ']'}})
        for (std::size_t at; (at = low.find(open)) != std::string::npos;) {
            const std::size_t end = low.find(close, at);
            low.replace(at, end == std::string::npos ? std::string::npos : end - at + 1, " ");
        }
    std::string out;
    for (char ch : low) {
        if ((ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9')) out += ch;
        else if (!out.empty() && out.back() != '-') out += '-';
    }
    while (!out.empty() && out.back() == '-') out.pop_back();
    return out;
}

} // namespace profile_detail

// Groups backends by the silicon they drive: same class and name, n-th occurrence within one API.
// Names that differ between APIs stay separate devices.
inline std::vector<PhysicalDevice> group_physical_devices(const std::string& cpu_vendor, const std::string& cpu_model,
                                                          const std::vector<hal::AcceleratorCaps>& accelerators) {
    std::vector<PhysicalDevice> out;
    out.push_back({"cpu/" + profile_detail::normalized_name(cpu_model) + "/0", hal::DeviceClass::CPU, cpu_model, cpu_vendor, true, {"cpu"}});
    std::map<std::pair<std::string, hal::BackendKind>, int> seen;
    for (const auto& c : accelerators) {
        if (!c.available || c.device_class == hal::DeviceClass::CPU) continue;
        const std::string base = std::string(hal::device_class_name(c.device_class)) + "/" + profile_detail::normalized_name(c.name);
        const std::string id = base + "/" + std::to_string(seen[{base, c.backend}]++);
        const std::string api = std::string(hal::backend_kind_name(c.backend)) + ":" + std::to_string(c.device_index);
        auto it = std::find_if(out.begin(), out.end(), [&](const PhysicalDevice& d) { return d.id == id; });
        if (it == out.end()) out.push_back({id, c.device_class, c.name, c.vendor, c.is_uma, {api}});
        else it->backends.push_back(api);
    }
    return out;
}

inline json::Value to_json(const PhysicalDevice& d) {
    json::Array apis;
    for (const auto& b : d.backends) apis.emplace_back(b);
    json::Object o;
    o["id"]             = json::Value(d.id);
    o["device_class"]   = json::Value(std::string(hal::device_class_name(d.device_class)));
    o["name"]           = json::Value(d.name);
    o["vendor"]         = json::Value(d.vendor);
    o["unified_memory"] = json::Value(d.unified_memory);
    o["backends"]       = json::Value(std::move(apis));
    return json::Value(std::move(o));
}

inline json::Value to_json(const CeilingRecord& r) {
    const auto num = [](std::size_t v) { return json::Value(static_cast<std::int64_t>(v)); };
    json::Object o;
    o["device"]      = json::Value(r.device);
    o["backend"]     = json::Value(r.backend);
    o["kind"]        = json::Value(r.kind);
    o["pattern"]     = json::Value(r.pattern);
    o["level"]       = json::Value(r.level);
    o["dtype"]       = json::Value(r.dtype);
    o["threads"]     = num(r.threads);
    o["working_set"] = num(r.working_set);
    o["batch"]       = num(r.batch);
    o["rows"]        = num(r.rows);
    o["cols"]        = num(r.cols);
    o["unit"]        = json::Value(r.unit);
    o["supported"]   = json::Value(r.supported);
    if (r.supported) {
        o["median"]     = json::Value(r.value.median);
        o["burst"]      = json::Value(r.value.burst);
        o["dispersion"] = json::Value(r.value.dispersion);
        o["samples"]    = num(r.value.samples);
    } else {
        o["reason"] = json::Value(r.reason);
    }
    return json::Value(std::move(o));
}

namespace profile_detail {
inline std::string text(const json::Value& v, const char* key) {
    const auto* x = v.get(key);
    return x ? x->as_string_or("") : std::string();
}
inline std::size_t count(const json::Value& v, const char* key) {
    const auto* x = v.get(key);
    return x ? x->as_size(0) : 0;
}
inline double real(const json::Value& v, const char* key) {
    const auto* x = v.get(key);
    return x ? x->as_double(0.0) : 0.0;
}
} // namespace profile_detail

inline PhysicalDevice physical_device_from_json(const json::Value& v) {
    using namespace profile_detail;
    PhysicalDevice d;
    d.id     = text(v, "id");
    d.name   = text(v, "name");
    d.vendor = text(v, "vendor");
    const std::string cls = text(v, "device_class");
    d.device_class = cls == "gpu" ? hal::DeviceClass::GPU : cls == "npu" ? hal::DeviceClass::NPU : hal::DeviceClass::CPU;
    if (const auto* x = v.get("unified_memory")) d.unified_memory = x->as_bool(false);
    if (const auto* x = v.get("backends"); x && x->is_array())
        for (const auto& b : x->as_array()) d.backends.push_back(b.as_string_or(""));
    return d;
}

inline CeilingRecord ceiling_from_json(const json::Value& v) {
    using namespace profile_detail;
    CeilingRecord r;
    r.device      = text(v, "device");
    r.backend     = text(v, "backend");
    r.kind        = text(v, "kind");
    r.pattern     = text(v, "pattern");
    r.level       = text(v, "level");
    r.dtype       = text(v, "dtype");
    r.unit        = text(v, "unit");
    r.reason      = text(v, "reason");
    r.threads     = count(v, "threads");
    r.working_set = count(v, "working_set");
    r.batch       = count(v, "batch");
    r.rows        = count(v, "rows");
    r.cols        = count(v, "cols");
    if (const auto* x = v.get("supported")) r.supported = x->as_bool(true);
    r.value = {real(v, "median"), real(v, "burst"), real(v, "dispersion"), static_cast<std::uint32_t>(count(v, "samples"))};
    return r;
}

} // namespace drex
