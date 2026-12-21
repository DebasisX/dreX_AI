// Shared fixtures for the stage test suites: live-hardware singletons, a synthetic safetensors writer,
// a deterministic mock accelerator and a simulated Snapdragon 8 Elite (S25 Ultra) machine profile.
//
//   CHECK(cond, msg)   record a check; on failure stop the current test case
//   EXPECT(cond, msg)  record a check and continue
#pragma once

#include "framework/drex_test.hpp"

#include "drex/common/parallel.hpp"
#include "drex/hal/backend.hpp"
#include "drex/planner/planner.hpp"
#include "drex/profiler/hw_profile.hpp"

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <tuple>
#include <vector>

// The message is evaluated only when the check fails (as in the original legacy suites): messages such as
// `res.error().message` are valid only on failure.
#define CHECK(cond, msg)                                                         \
    do {                                                                         \
        if (static_cast<bool>(cond)) {                                           \
            t.expect(true, std::string());                                       \
        } else {                                                                 \
            t.expect(false, std::string(msg));                                   \
            return;                                                              \
        }                                                                        \
    } while (0)
#define EXPECT(cond, msg) \
    (static_cast<bool>(cond) ? t.expect(true, std::string()) : t.expect(false, std::string(msg)))

namespace drex_test {

using namespace drex;
using namespace drex::hal;

// One live probe, planner and pool per test binary (probing is the expensive part).
inline HardwareProfile& live_hw() {
    static HardwareProfile hw = HardwareProfile::probe_live();
    return hw;
}
inline RuntimePlanner& live_planner() {
    static RuntimePlanner planner(live_hw());
    return planner;
}
inline ThreadPool& live_pool() {
    static ThreadPool pool(live_hw());
    return pool;
}


// Helper to write a valid binary .safetensors file for zero-copy mmap testing
inline void write_safetensors(const std::filesystem::path& path,
                       const std::vector<std::tuple<std::string, std::string, std::vector<std::size_t>, std::vector<std::uint8_t>>>& tensors) {
    std::string header = "{";
    std::size_t offset = 0;
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        const auto& [name, dtype, shape, bytes] = tensors[i];
        if (i > 0) header += ",";
        header += "\"" + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[";
        for (std::size_t s = 0; s < shape.size(); ++s) {
            if (s > 0) header += ",";
            header += std::to_string(shape[s]);
        }
        header += "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(offset + bytes.size()) + "]}";
        offset += bytes.size();
    }
    header += "}";
    while (header.size() % 8 != 0) header.push_back(' ');

    std::ofstream out(path, std::ios::binary);
    std::uint64_t hlen = header.size();
    out.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    for (const auto& [name, dtype, shape, bytes] : tensors) {
        out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }
}

inline std::vector<std::uint8_t> to_bf16_bytes(const std::vector<float>& vals) {
    std::vector<std::uint8_t> out(vals.size() * sizeof(bf16));
    for (std::size_t i = 0; i < vals.size(); ++i) {
        bf16 b = bf16::from_float(vals[i]);
        std::memcpy(out.data() + i * 2, &b, 2);
    }
    return out;
}

// Deterministic mock accelerator backend for verifying multi-device N-row sharding,
// numerical parity, and graceful fallback on device failure.
class MockAcceleratorBackend final : public IComputeBackend {
public:
    MockAcceleratorBackend(DeviceClass cls, BackendKind bk, bool fail_on_launch = false, std::uint32_t dev_idx = 0)
        : cls_(cls), bk_(bk), fail_on_launch_(fail_on_launch) {
        caps_.device_class = cls;
        caps_.backend      = bk;
        caps_.device_index = dev_idx;
        caps_.name         = (cls == DeviceClass::GPU) ? "Mock Adreno 830 GPU" : "Mock Hexagon HTP v79 NPU";
        caps_.available    = true;
        caps_.is_uma       = true;
        caps_.supports_zero_copy = true;
    }

    BackendKind            kind() const noexcept override { return bk_; }
    DeviceClass            device_class() const noexcept override { return cls_; }
    const AcceleratorCaps& caps() const noexcept override { return caps_; }
    bool                   is_available() const noexcept override { return true; }
    Status                 initialize() override { return {}; }
    void                   shutdown() noexcept override {}

    Result<AcceleratorProfile> profile_device() override {
        AcceleratorProfile p;
        p.caps = caps_;
        return p;
    }
    Result<double> bench_compute_gflops(std::size_t, std::size_t, std::size_t, int) override { return 1000.0; }
    Result<double> bench_bandwidth_gbps(std::size_t, std::size_t, int) override { return 60.0; }
    Result<DeviceBuffer> upload_weight_shard(const QuantLinearWeight&, std::size_t, std::size_t) override { return DeviceBuffer{}; }
    void free_buffer(DeviceBuffer&) noexcept override {}

    Result<AsyncTicket> launch_linear_async(const LinearOpDesc& d, const DeviceBuffer*) override {
        ++launch_count;
        if (fail_on_launch_) {
            return fail(ErrorCode::DeviceLost, "Simulated accelerator fault");
        }
        // Compute exact reference for disjoint columns [row_begin .. row_begin + row_count)
        const auto* w_bf16 = reinterpret_cast<const bf16*>(d.weight->ptr);
        for (std::size_t m = 0; m < d.M; ++m) {
            for (std::size_t r = 0; r < d.row_count; ++r) {
                const std::size_t n = d.row_begin + r;
                float acc = d.bias_f32 ? d.bias_f32[n] : 0.0f;
                for (std::size_t k = 0; k < d.K; ++k) {
                    acc += d.input_x[m * d.K + k].to_float() * w_bf16[n * d.K + k].to_float();
                }
                d.output_y[m * d.N_total + n] = bf16::from_float(acc);
            }
        }
        AsyncTicket t;
        t.backend = bk_;
        t.pending = true;
        return t;
    }

    Status wait(AsyncTicket& t) override {
        t.pending = false;
        return {};
    }

    int launch_count = 0;

private:
    DeviceClass cls_;
    BackendKind bk_;
    bool fail_on_launch_;
    AcceleratorCaps caps_;
};

// Build a synthetic Snapdragon 8 Elite (S25 Ultra) HardwareProfile
inline HardwareProfile make_s25_ultra_profile() {
    HardwareProfile hw = HardwareProfile::probe_live();
    hw.cpu_model        = "Snapdragon 8 Elite Oryon Gen2";
    hw.peak_gflops      = 180.0;
    hw.vnni_peak_gflops = 360.0;
    hw.mem_bw_gbps      = 42.0;
    hw.compute_roofline_metrics();

    // Adreno 830 GPU (UMA zero-copy)
    AcceleratorProfile gpu;
    gpu.caps.device_class       = DeviceClass::GPU;
    gpu.caps.backend            = BackendKind::OpenCL;
    gpu.caps.name               = "Qualcomm Adreno 830";
    gpu.caps.available          = true;
    gpu.caps.is_uma             = true;
    gpu.caps.supports_zero_copy = true;
    gpu.caps.supports_fp16      = true;
    gpu.launch_latency_us       = 35.0;
    gpu.sync_latency_us         = 10.0;
    gpu.cache_flush_us          = 3.0;
    gpu.peak_fp32_gflops        = 1500.0;
    gpu.peak_fp16_gflops        = 3000.0;
    gpu.peak_int8_gops          = 4000.0;
    gpu.peak_int4_gops          = 4500.0;
    gpu.mem_bw_gbps             = 60.0;
    gpu.use_image2d             = true;
    hw.accelerators.push_back(gpu);

    // Hexagon HTP v79 NPU (UMA zero-copy, 8MB VTCM, higher dispatch latency)
    AcceleratorProfile npu;
    npu.caps.device_class       = DeviceClass::NPU;
    npu.caps.backend            = BackendKind::QnnHtp;
    npu.caps.name               = "Qualcomm Hexagon HTP v79";
    npu.caps.available          = true;
    npu.caps.is_uma             = true;
    npu.caps.supports_zero_copy = true;
    npu.caps.local_sram_kb      = 8192;
    npu.launch_latency_us       = 150.0;
    npu.sync_latency_us         = 30.0;
    npu.cache_flush_us          = 3.0;
    npu.peak_fp16_gflops        = 8000.0;
    npu.peak_int8_gops          = 45000.0;
    npu.peak_int4_gops          = 75000.0;
    npu.mem_bw_gbps             = 68.0;
    hw.accelerators.push_back(npu);

    return hw;
}

} // namespace drex_test
