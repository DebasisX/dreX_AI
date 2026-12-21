// HeterogeneousPlanner invariants on synthetic phone / Pi / laptop / server profiles: row partitions,
// --hw-* masks, capacity tiers and thermal derating.
#include "framework/drex_test.hpp"
#include "drex/profiler/hw_profile.hpp"
#include "drex/hal/backend.hpp"
#include "drex/planner/hetero_planner.hpp"
#include "drex/loader/gguf.hpp"
#include "drex/execution/runtime.hpp"
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <filesystem>
#include <functional>
#include <random>
#include <sstream>

using namespace drex;
using namespace drex::hal;

// ------------------------------------------------------------------------------------------------
// Planner invariants on synthetic device profiles (no hardware needed)
// ------------------------------------------------------------------------------------------------
namespace {
AcceleratorProfile accel(DeviceClass cls, BackendKind bk, const char* nm, bool uma, double fp16, double int8, double bw,
                         double launch_us, std::size_t vram_mb) {
    AcceleratorProfile a;
    a.caps.device_class = cls; a.caps.backend = bk; a.caps.name = nm; a.caps.available = true;
    a.caps.is_uma = uma; a.caps.supports_zero_copy = uma; a.caps.supports_fp16 = true;
    a.caps.global_mem_mb = vram_mb;
    a.launch_latency_us = launch_us; a.sync_latency_us = launch_us / 3; a.cache_flush_us = 2;
    a.peak_fp32_gflops = fp16 / 2; a.peak_fp16_gflops = fp16; a.peak_int8_gops = int8; a.peak_int4_gops = int8;
    a.mem_bw_gbps = bw;
    if (!uma) { a.h2d_bw_gbps = 12.0; a.d2h_bw_gbps = 12.0; }
    return a;
}
struct Profile { const char* name; HardwareProfile hw; };
std::vector<Profile> profiles() {
    auto base = [](double gf, double bw) {
        HardwareProfile hw = HardwareProfile::probe_live();
        hw.accelerators.clear();
        hw.peak_gflops = gf; hw.vnni_peak_gflops = gf * 2; hw.mem_bw_gbps = bw;
        hw.compute_roofline_metrics();
        return hw;
    };
    std::vector<Profile> out;
    { auto hw = base(180, 42); // Snapdragon 8 Elite phone: Adreno 830 (UMA) + Hexagon HTP
      hw.accelerators.push_back(accel(DeviceClass::GPU, BackendKind::OpenCL, "Adreno 830", true, 3000, 4000, 60, 35, 0));
      hw.accelerators.push_back(accel(DeviceClass::NPU, BackendKind::QnnHtp, "Hexagon v79", true, 6000, 12000, 55, 120, 0));
      out.push_back({"android_s25_ultra", hw}); }
    { auto hw = base(40, 17); // Raspberry Pi 5 + VideoCore VII + Hailo-8L over PCIe x1
      hw.accelerators.push_back(accel(DeviceClass::GPU, BackendKind::Vulkan, "VideoCore VII", true, 80, 80, 12, 60, 0));
      hw.accelerators.push_back(accel(DeviceClass::NPU, BackendKind::Hailo, "Hailo-8L", false, 3000, 13000, 8, 180, 0));
      out.push_back({"edge_rpi5_hailo", hw}); }
    { auto hw = base(600, 45); // i7 laptop + RTX 5050 (8 GB)
      hw.accelerators.push_back(accel(DeviceClass::GPU, BackendKind::CUDA, "RTX 5050", false, 2247, 750, 259, 17.5, 8150));
      out.push_back({"laptop_rtx", hw}); }
    { auto hw = base(3000, 300); // dual-socket server + 2 x 80 GB GPUs
      hw.accelerators.push_back(accel(DeviceClass::GPU, BackendKind::CUDA, "H100-a", false, 400000, 800000, 3350, 8, 81920));
      hw.accelerators.push_back(accel(DeviceClass::GPU, BackendKind::CUDA, "H100-b", false, 400000, 800000, 3350, 8, 81920));
      out.push_back({"server_2xh100", hw}); }
    out.push_back({"cpu_only", base(300, 40)});
    return out;
}
} // namespace

DREX_TEST(planner_row_partition_invariants_all_profiles, "hardware,planner") {
    const WeightFormat fmts[] = {WeightFormat::BF16, WeightFormat::GGUF_Q8_0, WeightFormat::GGUF_Q4_K};
    for (auto& p : profiles()) {
        HeterogeneousPlanner pl(p.hw);
        for (auto [M, N, K] : std::vector<std::array<std::size_t, 3>>{{1, 64, 64}, {1, 4096, 4096}, {128, 4096, 2048},
                                                                      {512, 11008, 4096}, {7, 151936, 896}}) {
            for (auto f : fmts) {
                const auto plan = pl.plan_linear(M, N, K, f);
                const std::string id = std::string(p.name) + " M=" + std::to_string(M) + " N=" + std::to_string(N);
                t.expect(plan.cpu_rows + plan.gpu_rows + plan.npu_rows == N, id + ": rows cover N exactly");
                // disjoint, contiguous ranges
                std::vector<std::pair<std::size_t, std::size_t>> r;
                if (plan.cpu_rows) r.emplace_back(plan.cpu_begin, plan.cpu_rows);
                if (plan.gpu_rows) r.emplace_back(plan.gpu_begin, plan.gpu_rows);
                if (plan.npu_rows) r.emplace_back(plan.npu_begin, plan.npu_rows);
                std::sort(r.begin(), r.end());
                std::size_t cur = 0;
                bool contiguous = true;
                for (auto [b, c] : r) { contiguous &= (b == cur); cur = b + c; }
                t.expect(contiguous && cur == N, id + ": disjoint contiguous shards");
                t.expect(plan.speedup_est >= 0.999, id + ": predicted no slower than CPU-only (" + std::to_string(plan.speedup_est) + ")");
                if (M == 1 && N == 64) t.expect(!plan.uses_gpu() && !plan.uses_npu(), id + ": tiny op stays on CPU");
            }
        }
    }
}

DREX_TEST(planner_hw_mask_is_respected, "hardware,planner") {
    for (auto& p : profiles()) {
        HeterogeneousPlanner pl(p.hw);
        for (std::uint8_t mask : {kMaskCPU, std::uint8_t(kMaskCPU | kMaskGPU), std::uint8_t(kMaskCPU | kMaskNPU), kMaskAll}) {
            pl.set_allowed_mask(mask);
            const auto plan = pl.plan_linear(256, 8192, 4096, WeightFormat::GGUF_Q8_0);
            const std::string id = std::string(p.name) + " mask=" + std::to_string(mask);
            if (!(mask & kMaskGPU)) t.expect(plan.gpu_rows == 0, id + ": no GPU rows when GPU masked off");
            if (!(mask & kMaskNPU)) t.expect(plan.npu_rows == 0, id + ": no NPU rows when NPU masked off");
        }
    }
}

DREX_TEST(planner_capacity_placement_tiers, "hardware,planner") {
    auto fp = [](std::size_t layers, std::size_t mb_per_layer) {
        ModelMemoryFootprint f;
        f.layer_weight_bytes.assign(layers, mb_per_layer * 1024ull * 1024ull);
        f.kv_bytes_per_layer = 4ull << 20; f.lm_head_bytes = 256ull << 20; f.activation_workspace_bytes = 64ull << 20;
        f.hidden_size = 2048; f.intermediate_size = 8192; f.vocab_size = 151936; f.max_seq_len = 4096;
        return f;
    };
    for (auto& p : profiles()) {
        HeterogeneousPlanner pl(p.hw);
        const std::string n = p.name;
        const std::size_t vram = p.hw.accelerators.empty() ? 0 : p.hw.accelerators[0].caps.global_mem_mb * 1024ull * 1024ull;
        const auto small = pl.plan_model_placement(fp(24, 16), vram, 0);
        const auto huge = pl.plan_model_placement(fp(80, 400), vram, 0);
        t.expect(small.gpu_layers + small.npu_layers + small.cpu_layers == small.num_layers, n + ": small model layers accounted");
        t.expect(huge.gpu_layers + huge.npu_layers + huge.cpu_layers == huge.num_layers, n + ": huge model layers accounted");
        t.expect(huge.gpu_used_bytes <= std::max<std::size_t>(huge.gpu_budget_bytes, 1) || huge.gpu_layers == 0,
                 n + ": tiered placement stays within the GPU budget");
        if (n == "laptop_rtx") {
            t.expect(small.mode == PlacementMode::GpuResidentFull, n + ": 0.5B-class model goes fully GPU-resident");
            t.expect(huge.mode != PlacementMode::GpuResidentFull, n + ": 32 GB model does not claim full residency on 8 GB");
        }
        if (n == "cpu_only") t.expect(small.mode == PlacementMode::CpuOnly, n + ": no accelerator -> CpuOnly");
    }
}

DREX_TEST(planner_thermal_derate_never_increases_offload, "hardware,planner") {
    auto profs = profiles();
    HeterogeneousPlanner pl(profs[0].hw); // phone
    const auto cool = pl.plan_linear(128, 8192, 4096, WeightFormat::GGUF_Q8_0);
    pl.set_thermal_headroom(1.0f);
    const auto hot = pl.plan_linear(128, 8192, 4096, WeightFormat::GGUF_Q8_0);
    t.expect(hot.gpu_rows + hot.npu_rows <= cool.gpu_rows + cool.npu_rows,
             "throttling headroom does not move more rows onto GPU/NPU (" + std::to_string(cool.gpu_rows + cool.npu_rows) +
                 " -> " + std::to_string(hot.gpu_rows + hot.npu_rows) + ")");
}
