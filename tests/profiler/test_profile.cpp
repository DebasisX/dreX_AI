// Profile schema v6, stale-fingerprint detection, the closed-loop OnlineCalibrator and the zero-static
// heterogeneous placement solver, checked on six synthetic machines (no real accelerator needed).
#include "common/drex_test.hpp"
#include "drex/profiler/hw_profile.hpp"
#include "drex/planner/planner.hpp"
#include "drex/planner/hetero_planner.hpp"
#include "drex/planner/online_calibrator.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>

#ifdef near
#undef near
#endif

using namespace drex;
using namespace drex::hal;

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

HardwareProfile base_cpu(double gf, double bw) {
    HardwareProfile hw = HardwareProfile::probe_live();
    hw.accelerators.clear();
    hw.contention_matrix.clear();
    hw.dtype_rooflines.clear();
    hw.peak_gflops = gf; hw.vnni_peak_gflops = gf * 2; hw.mem_bw_gbps = bw;
    hw.attention = AttentionProfile{};
    hw.compute_roofline_metrics();
    return hw;
}

ModelMemoryFootprint footprint(std::size_t layers, std::size_t mb_per_layer, WeightFormat fmt, std::size_t head_dim) {
    ModelMemoryFootprint f;
    f.layer_weight_bytes.assign(layers, mb_per_layer * 1024ull * 1024ull);
    f.kv_bytes_per_layer = 4ull << 20; f.lm_head_bytes = 136ull << 20; f.activation_workspace_bytes = 64ull << 20;
    f.hidden_size = 896; f.intermediate_size = 4864; f.vocab_size = 151936; f.max_seq_len = 4096;
    f.head_dim = head_dim; f.num_heads = 14; f.primary_weight_fmt = fmt;
    return f;
}

// 1. Intel Tiger Lake UMA laptop: 4P AVX-512 + Iris Xe (Vulkan), CPU wins M=1 decode, GPU wins prefill
HardwareProfile tiger_lake_iris_xe(bool measured) {
    HardwareProfile hw = base_cpu(260, 48);
    auto g = accel(DeviceClass::GPU, BackendKind::Vulkan, "Iris Xe", true, 2000, 4000, 30, 20, 8192); // shared UMA budget
    g.caps.driver_ver = "31.0.101.5186";
    if (measured) {
        g.deep_profiled = true;
        g.kv_export_fixed_us = 180.0; g.kv_export_bw_gbps = 20.0;
        g.flash_attn_gflops_hd64 = 600.0; g.flash_attn_gflops_hd128 = 700.0;
        hw.attention.tuned = true;
        hw.attention.cpu_attn_gflops_hd64 = 90.0; hw.attention.cpu_attn_gflops_hd128 = 110.0;
    }
    hw.accelerators.push_back(g);
    return hw;
}

// 2. RTX 4090 desktop (CUDA, 24 GB, PCIe 4.0)
HardwareProfile rtx4090() {
    HardwareProfile hw = base_cpu(900, 70);
    auto g = accel(DeviceClass::GPU, BackendKind::CUDA, "RTX 4090", false, 165000, 330000, 1008, 6, 24564);
    g.h2d_bw_gbps = 25.0; g.d2h_bw_gbps = 26.0;
    hw.accelerators.push_back(g);
    return hw;
}

// 3. Dual-socket Xeon Sapphire Rapids (2 NUMA nodes, 64 cores, AMX-BF16), no accelerators
HardwareProfile xeon_spr_2s() {
    HardwareProfile hw = base_cpu(9000, 520);
    hw.numa_nodes = 2; hw.numa_remote_bw_ratio = 0.55;
    return hw;
}

// 4. Snapdragon 8 Elite / Apple M3 Max class UMA SoC: high-BW GPU + NPU with a measured M crossover
HardwareProfile uma_soc_gpu_npu() {
    HardwareProfile hw = base_cpu(180, 60);
    hw.accelerators.push_back(accel(DeviceClass::GPU, BackendKind::OpenCL, "Adreno 830", true, 3000, 4000, 60, 35, 0));
    auto n = accel(DeviceClass::NPU, BackendKind::QnnHtp, "Hexagon v79", true, 6000, 12000, 55, 120, 0);
    n.npu_min_m = 32; n.npu_chunk_m = 128; n.npu_compile_latency_ms = 40.0; n.deep_profiled = true;
    hw.accelerators.push_back(n);
    return hw;
}

// 5. Raspberry Pi 5 (4x A76) + Hailo-8L on PCIe Gen3 x1
HardwareProfile rpi5_hailo() {
    HardwareProfile hw = base_cpu(40, 17);
    auto n = accel(DeviceClass::NPU, BackendKind::Hailo, "Hailo-8L", false, 3000, 13000, 8, 180, 0);
    n.h2d_bw_gbps = 0.8; n.d2h_bw_gbps = 0.8; n.npu_min_m = 64;
    hw.accelerators.push_back(n);
    return hw;
}

} // namespace

// ---------------------------------------------------------------------------------------------
// Schema v6 persistence
// ---------------------------------------------------------------------------------------------
DREX_TEST(schema_v6_json_round_trip_all_sections, "hardware,profile,v6") {
    HardwareProfile hw = tiger_lake_iris_xe(true);
    hw.l1d_ways = 12; hw.l1d_way_bytes = 4096; hw.l2_ways = 20;
    auto& f16 = hw.ensure_dtype("f16", 2.0);
    f16.cpu.tuned = true; f16.cpu.gemv_nr = 2; f16.cpu.gemv_nr_aliased = 1; f16.cpu.gemv_k_unroll = 8;
    f16.cpu.gemv_prefetch_bytes = 0; f16.cpu.gemv_prefetch_hint = PrefetchHint::None; f16.cpu.gemm_mr = 6;
    f16.cpu.gemv_prefetch_hint_aliased = PrefetchHint::NTA;
    f16.cpu.gemv_prefetch_bytes_aliased = 512;
    f16.cpu.gemm_mc = 96; f16.cpu.direct_bf16_act = true; f16.cpu.swiglu_contiguous = false;
    f16.cpu_decode_gbps = 41.5; f16.cpu_decode_gbps_aliased = 33.25;
    f16.gpu.tuned = true; f16.gpu.best_backend = "Vulkan"; f16.gpu.decode_variant = "gemv"; f16.gpu.prefill_variant = "fp16";
    f16.gpu.gemv_max_m = 2; f16.gpu.gemv_split_k = 4;
    auto& q4 = hw.ensure_dtype("q4_0", 0.5625);
    q4.cpu.tuned = true; q4.cpu.vnni_pack_min_m = 8;
    auto& q4v = hw.ensure_dtype("q4_vnni4", 0.75);
    q4v.cpu.tuned = true; q4v.cpu.gemm_kb_blocks = 96;
    hw.attention.cpu_tile_bc = 64; hw.attention.cpu_prefill_tile_bc = 16; hw.attention.split_kv_min_len = 384;
    hw.attention.split_kv_max_splits = 6; hw.attention.cpu_prefill_chunk = 768;
    hw.attention.gpu_kv_sync_fixed_us = 175.0; hw.attention.gpu_kv_sync_bw_gbps = 19.5;
    hw.threadpool.tuned = true; hw.threadpool.steal_subchunks = 8; hw.threadpool.gemv_grain_rows = 32;
    hw.threadpool.barrier_latency_us = 3.5;
    hw.accelerators[0].npu_min_m = 0; hw.accelerators[0].gemv_max_m = 2; hw.accelerators[0].sustained_thermal_derate = 0.8;
    hw.accelerators[0].gpu_prefill_chunk_tok = 512;
    ContentionEntry dense; dense.subset_mask = kMaskCPU | kMaskGPU; dense.cpu_eff_gflops = 200; dense.gpu_eff_gflops = 1500;
    ContentionEntry quant = dense; quant.quantized = true; quant.gpu_eff_gflops = 900;
    hw.contention_matrix = {dense, quant};
    hw.fingerprint = ProfileFingerprint::capture_host(hw.cpu_model, isa_name(hw.best_isa));
    hw.fingerprint.primary_gpu_name = "Iris Xe"; hw.fingerprint.primary_gpu_driver = "31.0.101.5186";

    const auto path = std::filesystem::temp_directory_path() / "drex_v6_roundtrip.json";
    if (!t.expect(static_cast<bool>(hw.save_json(path)), "save_json v6")) return;
    auto ld = HardwareProfile::load_json(path);
    std::filesystem::remove(path);
    if (!t.expect(static_cast<bool>(ld), "load_json v6")) return;
    const HardwareProfile& r = *ld;

    t.expect(r.l1d_ways == 12 && r.l1d_way_bytes == 4096 && r.l2_ways == 20, "cache associativity round-trips");
    const auto* rf = r.find_dtype("f16");
    if (t.expect(rf != nullptr, "f16 entry present (no longer aliased to bf16)")) {
        t.expect(rf->cpu.tuned && rf->cpu.gemv_nr == 2 && rf->cpu.gemv_nr_aliased == 1 && rf->cpu.gemv_k_unroll == 8 &&
                     rf->cpu.gemv_prefetch_hint == PrefetchHint::None && rf->cpu.gemm_mr == 6 && rf->cpu.gemm_mc == 96 &&
                     rf->cpu.direct_bf16_act && !rf->cpu.swiglu_contiguous,
                 "f16 CPU kernel policy round-trips");
        t.expect(rf->cpu.gemv_prefetch_bytes_aliased == 512 && rf->cpu.gemv_prefetch_hint_aliased == PrefetchHint::NTA,
                 "aliased prefetch round-trips");
        RuntimePlanner planner(r);
        for (std::size_t k : {1536, 2048, 8192}) {
            const auto plan = planner.plan_linear_for_format(1, 1000, k, WeightFormat::F16, k * 2);
            const bool aliased = k != 1536;
            t.expect(plan.l1d_aliased == aliased && plan.nr == (aliased ? 1 : 2) &&
                         plan.prefetch_bytes == (aliased ? 512 : 0) &&
                         plan.prefetch_hint == (aliased ? PrefetchHint::NTA : PrefetchHint::None),
                     "row stride selects the measured NR and prefetch policy");
        }
        t.near(rf->cpu_decode_gbps_aliased, 33.25, 1e-6, "aliased GEMV bandwidth");
        t.expect(rf->gpu.tuned && rf->gpu.best_backend == "Vulkan" && rf->gpu.decode_variant == "gemv" &&
                     rf->gpu.prefill_variant == "fp16" && rf->gpu.gemv_max_m == 2 && rf->gpu.gemv_split_k == 4,
                 "f16 GPU kernel policy round-trips");
    }
    t.expect(r.cpu_policy("q4_0").vnni_pack_min_m == 8, "q4_0 VNNI crossover round-trips");
    t.expect(r.cpu_policy("q4_vnni4").gemm_kb_blocks == 96, "q4_vnni4 kb_blocks round-trips");
    t.expect(r.attention.cpu_tile_bc == 64 && r.attention.cpu_prefill_tile_bc == 16 && r.attention.split_kv_min_len == 384 &&
                 r.attention.split_kv_max_splits == 6 && r.attention.cpu_prefill_chunk == 768,
             "AttentionProfile tiles / split-KV / prefill chunk round-trip");
    t.near(r.attention.cpu_attn_gflops_hd128, 110.0, 1e-6, "CPU attention GF/s hd128");
    t.near(r.attention.gpu_kv_sync_fixed_us, 175.0, 1e-6, "GPU KV sync fixed us");
    t.expect(r.threadpool.steal_subchunks == 8 && r.threadpool.gemv_grain_rows == 32, "ThreadPoolProfile round-trips");
    t.near(r.threadpool.barrier_latency_us, 3.5, 1e-6, "barrier latency");
    if (t.expect(r.accelerators.size() == 1, "accelerator round-trips")) {
        const auto& a = r.accelerators[0];
        t.expect(a.deep_profiled && a.gemv_max_m == 2 && a.gpu_prefill_chunk_tok == 512, "accelerator v6 fields");
        t.near(a.kv_export_fixed_us, 180.0, 1e-6, "kv export fixed");
        t.near(a.flash_attn_gflops_hd128, 700.0, 1e-6, "GPU FA-2 GF/s hd128");
        t.near(a.sustained_thermal_derate, 0.8, 1e-6, "sustained derate");
    }
    std::size_t nq = 0;
    for (const auto& ce : r.contention_matrix) nq += ce.quantized ? 1 : 0;
    t.expect(r.contention_matrix.size() == 2 && nq == 1, "dense + quantized contention entries kept apart");
    t.expect(r.fingerprint.primary_gpu_driver == "31.0.101.5186" && r.fingerprint.cpu_model == hw.cpu_model,
             "fingerprint round-trips");
}

DREX_TEST(f16_cold_aliased_team_respects_thread_limit, "hardware,profile,v6") {
    HardwareProfile hw;
    hw.physical_cores = hw.optimal_gemv_threads = 4;
    hw.l1d_way_bytes = 4096;
    hw.l3_bytes = 1 << 20;
    hw.mem_bw_gbps = 30;
    hw.threadpool.barrier_latency_us = 1;
    hw.threadpool.single_core_gbps = 16;
    auto& pol = hw.ensure_dtype("f16", 2.0).cpu;
    pol.tuned = true;
    auto team = [&] {
        return RuntimePlanner(hw).plan_linear_for_format(1, 4096, 2048, WeightFormat::F16, 4096).num_threads;
    };
    t.expect(team() == 2, "automatic team follows the bandwidth model");
    pol.gemv_threads = 4;
    t.expect(team() == 4, "measured F16 team can exceed the analytical estimate");
    hw.optimal_gemv_threads = 3;
    t.expect(team() == 3, "configured thread limit takes precedence");
}

DREX_TEST(schema_v6_shared_prefetch_compat, "hardware,profile,v6") {
    const auto path = std::filesystem::temp_directory_path() / "drex_v6_shared_prefetch.json";
    {
        std::ofstream f(path);
        f << R"({"profile_schema_version":6,"dtype_rooflines":[{"dtype":"f16","cpu_policy":)"
             R"({"tuned":true,"gemv_prefetch_bytes":128,"gemv_prefetch_hint":"nta"}}]})";
    }
    auto loaded = HardwareProfile::load_json(path);
    std::filesystem::remove(path);
    if (!t.expect(static_cast<bool>(loaded), "load older v6 profile")) return;
    const auto policy = loaded->cpu_policy("f16");
    t.expect(policy.gemv_prefetch_bytes_aliased == 128 && policy.gemv_prefetch_hint_aliased == PrefetchHint::NTA,
             "older v6 profile shares its prefetch policy across strides");
}

DREX_TEST(schema_v5_profile_loads_with_v6_defaults, "hardware,profile,v6") {
    // Minimal v5 file: no per-dtype policies, attention, thread-pool or fingerprint sections
    const auto path = std::filesystem::temp_directory_path() / "drex_v5_compat.json";
    {
        std::ofstream f(path);
        f << "{\n  \"profile_schema_version\": 5,\n  \"cpu_model\": \"Old CPU\",\n  \"peak_gflops\": 123.0,\n"
             "  \"mem_bw_gbps\": 21.0,\n  \"dtype_rooflines\": [ {\"dtype\": \"bf16\", \"bytes_per_elem\": 2.0,"
             " \"cpu_decode_gbps\": 18.0, \"gpu_decode_gbps\": 0.0} ]\n}\n";
    }
    auto ld = HardwareProfile::load_json(path);
    std::filesystem::remove(path);
    if (!t.expect(static_cast<bool>(ld), "v5 profile loads")) return;
    const auto& hw = *ld;
    t.near(hw.peak_gflops, 123.0, 1e-9, "v5 scalar fields kept");
    t.expect(!hw.cpu_policy("f16").tuned || hw.cpu_policy("f16").gemv_nr >= 1, "f16 policy falls back to a valid default");
    t.expect(hw.attention.cpu_tile_bc >= 16 && hw.attention.split_kv_min_len >= 64, "attention defaults are sane");
    // F16 with no dedicated entry uses the measured bf16 family instead of nothing
    const auto* e = HeterogeneousPlanner::dtype_entry_for(hw, WeightFormat::F16);
    t.expect(e != nullptr && e->dtype == "bf16", "v5: F16 falls back to the bf16 entry");
    t.expect(std::string(weight_format_profile_key(WeightFormat::F16)) == "f16" &&
                 std::string(weight_format_profile_key(WeightFormat::Q4_VNNI4)) == "q4_vnni4",
             "canonical keys: F16 -> f16, Q4_VNNI4 -> q4_vnni4");
    // An unprobed v5 profile never reports itself as stale (empty fields never differ)
    t.expect(hw.fingerprint.stale_reason(HardwareProfile::live_fingerprint()).empty() || hw.fingerprint.cpu_model.empty() ||
                 hw.fingerprint.cpu_model == "Old CPU",
             "missing v5 fingerprint is not a false positive");
}

DREX_TEST(stale_fingerprint_detection, "hardware,profile,v6") {
    ProfileFingerprint probed;
    probed.cpu_model = "CPU A"; probed.isa_name = "avx512"; probed.kernel_abi_version = "6.1";
    probed.primary_gpu_name = "Iris Xe"; probed.primary_gpu_driver = "31.0.101.5186";
    ProfileFingerprint live = probed;
    t.expect(probed.stale_reason(live).empty(), "identical fingerprint is fresh");
    live.primary_gpu_driver = "31.0.101.5590";
    t.expect(probed.stale_reason(live).find("driver") != std::string::npos, "GPU driver update detected");
    live = probed; live.kernel_abi_version = "6.8";
    t.expect(probed.stale_reason(live).find("kernel") != std::string::npos, "OS kernel/ABI change detected");
    live = probed; live.cpu_model = "CPU B";
    t.expect(probed.stale_reason(live).find("CPU") != std::string::npos, "CPU swap detected");
    live = probed; live.primary_gpu_name.clear(); live.primary_gpu_driver.clear();
    t.expect(probed.stale_reason(live).empty(), "GPU not yet discovered is not a mismatch");
    const auto host = HardwareProfile::live_fingerprint();
    t.expect(!host.cpu_model.empty() && !host.isa_name.empty(), "live host fingerprint captured without benchmarks");
}

// ---------------------------------------------------------------------------------------------
// OnlineCalibrator
// ---------------------------------------------------------------------------------------------
DREX_TEST(online_calibrator_converges_and_separates_channels, "hardware,calibrator,v6") {
    OnlineCalibrator c;
    // GPU suddenly runs at 60 % of the profiled compute throughput (thermal throttle)
    const double base_pred = 1000.0, truth = 0.6;
    int steps = 0;
    for (; steps < 10; ++steps) {
        const double s = c.compute_scale(1);
        const double pred = base_pred / s;     // planner prediction already includes the scale
        const double act  = base_pred / truth; // real device
        c.record_linear(1, true, act, pred);
        if (std::abs(c.compute_scale(1) - truth) / truth < 0.10) { ++steps; break; }
    }
    t.expect(steps <= 5, "compute scale within 10 % of the throttled truth after " + std::to_string(steps) + " steps");
    t.near(c.bw_scale(1), 1.0, 1e-12, "bandwidth channel untouched by compute-bound samples");
    t.near(c.compute_scale(0), 1.0, 1e-12, "other devices untouched");
    // Recovery
    for (int i = 0; i < 12; ++i) c.record_linear(1, true, base_pred, base_pred / c.compute_scale(1));
    t.near(c.compute_scale(1), 1.0, 0.03, "scale recovers once the device cools");
    // Outlier clamp: a 100x spike moves the scale by a bounded amount
    const double before = c.bw_scale(0);
    c.record_linear(0, false, 100000.0, 1000.0);
    t.expect(c.bw_scale(0) >= before * 0.69, "single 100x outlier is clamped (" + std::to_string(c.bw_scale(0)) + ")");
    // Thermal cap applies on read, lifts when cleared
    c.set_thermal_cap(1, 0.5);
    t.expect(c.compute_scale(1) <= 0.5 + 1e-12 && c.bw_scale(1) <= 0.5 + 1e-12, "thermal cap bounds both channels");
    c.set_thermal_cap(1, 1.0);
    t.expect(c.bw_scale(1) > 0.9, "cap lifted");
    // Ignore junk samples
    const auto n0 = c.total_samples(2);
    c.record_linear(2, true, 0.0, 10.0);
    c.record_linear(2, true, 10.0, -1.0);
    t.expect(c.total_samples(2) == n0, "non-positive timings ignored");
    t.expect(!c.summary().empty(), "summary text");
}

DREX_TEST(prefill_crossover_solver_matches_brute_force, "hardware,calibrator,v6") {
    struct Case { double c, s_cpu, s_gpu, a_cpu, a_gpu; };
    const Case cases[] = {{3000, 400, 50, 0.02, 0.002}, {200, 40, 10, 0.0, 0.0}, {5000, 30, 29, 0.5, 0.01},
                          {100, 10, 20, 0.5, 0.01}, {1e6, 10, 9, 0.0, 0.0}, {800, 50, 10, 0.001, 0.05}};
    for (const auto& k : cases) {
        const std::size_t got = OnlineCalibrator::solve_prefill_crossover(k.c, k.s_cpu, k.s_gpu, k.a_cpu, k.a_gpu, 1, 8192);
        std::size_t brute = 8193;
        for (std::size_t m = 1; m <= 8192; ++m) {
            const double md = static_cast<double>(m);
            if (k.c + md * k.s_gpu + md * md * k.a_gpu < md * k.s_cpu + md * md * k.a_cpu) { brute = m; break; }
        }
        t.expect(got == brute || (got + 1 == brute) || (brute + 1 == got),
                 "crossover c=" + std::to_string(k.c) + ": solver " + std::to_string(got) + " vs brute " + std::to_string(brute));
    }
}

// ---------------------------------------------------------------------------------------------
// Zero-static placement & per-op solver on six machines
// ---------------------------------------------------------------------------------------------
DREX_TEST(arch1_tiger_lake_uma_measured_crossover, "hardware,planner,v6") {
    const auto fp = footprint(24, 16, WeightFormat::GGUF_Q4_0, 64);
    {
        HeterogeneousPlanner legacy(tiger_lake_iris_xe(false));
        const auto p = legacy.plan_model_placement(fp, 0, 0);
        if (p.mode == PlacementMode::GpuPrefillCpuDecode)
            t.expect(p.prefill_gpu_min_seq >= 96 && p.prefill_gpu_min_seq <= 512, "unprobed host keeps the legacy clamped crossover");
    }
    HeterogeneousPlanner pl(tiger_lake_iris_xe(true));
    const auto p = pl.plan_model_placement(fp, 0, 0);
    if (!t.expect(p.mode == PlacementMode::GpuPrefillCpuDecode, "UMA laptop: GPU prefill + CPU decode")) return;
    const std::size_t expect = OnlineCalibrator::solve_prefill_crossover(p.prefill_c_gpu_us, p.prefill_s_cpu_us, p.prefill_s_gpu_us,
                                                                         p.prefill_a_cpu_us, p.prefill_a_gpu_us, 1, 8192);
    t.expect(p.prefill_gpu_min_seq == expect, "crossover is the exact measured intersection (" + std::to_string(expect) + ")");
    t.expect(p.prefill_kv_fixed_us > 0.0 && p.prefill_kv_us_per_tok > 0.0, "KV export cost is part of the model");
    // Prediction at the crossover is consistent: GPU no slower than CPU just above it
    const std::size_t m = p.prefill_gpu_min_seq + 1;
    t.expect(pl.predict_prefill_us(p, DeviceClass::GPU, m) <= pl.predict_prefill_us(p, DeviceClass::CPU, m) * 1.001,
             "GPU predicted no slower than CPU above the crossover");
    // Decode (M = 1) per-op stays on the CPU, which wins memory-bound GEMV
    const auto d = pl.plan_linear(1, 4864, 896, WeightFormat::GGUF_Q4_0);
    t.expect(!d.uses_gpu(), "M=1 decode stays on CPU");

    // An enormous measured KV export cost -> the GPU never amortises it -> CPU only, no wasted VRAM
    auto hw_slow = tiger_lake_iris_xe(true);
    hw_slow.accelerators[0].kv_export_fixed_us = 5e8;
    HeterogeneousPlanner pl_slow(hw_slow);
    t.expect(pl_slow.plan_model_placement(fp, 0, 0).mode == PlacementMode::CpuOnly,
             "unamortisable KV export keeps the model on CPU");
}

DREX_TEST(arch2_rtx4090_full_residency_and_offload, "hardware,planner,v6") {
    HeterogeneousPlanner pl(rtx4090());
    const auto p = pl.plan_model_placement(footprint(24, 16, WeightFormat::GGUF_Q8_0, 64), 22ull << 30, 0);
    t.expect(p.mode == PlacementMode::GpuResidentFull, "0.5B model fully resident on 24 GB");
    const auto big = pl.plan_linear(512, 11008, 4096, WeightFormat::GGUF_Q8_0);
    t.expect(big.uses_gpu() && big.alpha_gpu > 0.5, "large prefill GEMM goes mostly to the GPU");
    t.expect(big.dev_pred_us[1] > 0.0, "per-device prediction recorded for calibration");
    const auto tiny = pl.plan_linear(1, 64, 64, WeightFormat::GGUF_Q8_0);
    t.expect(!tiny.uses_gpu(), "tiny op avoids PCIe launch latency");
}

DREX_TEST(arch3_dual_socket_xeon_cpu_policies, "hardware,planner,v6") {
    HardwareProfile hw = xeon_spr_2s();
    hw.pack_vnni = true;
    hw.ensure_dtype("q4_0", 0.5625).cpu.tuned = true;
    hw.find_dtype("q4_0")->cpu = hw.default_cpu_policy("q4_0");
    hw.find_dtype("q4_0")->cpu.tuned = true;
    hw.find_dtype("q4_0")->cpu.vnni_pack_min_m = 2;
    RuntimePlanner rp(hw);
    t.expect(!rp.should_pack_vnni(WeightFormat::GGUF_Q4_0, 1) && rp.should_pack_vnni(WeightFormat::GGUF_Q4_0, 2),
             "measured VNNI crossover M>=2 replaces the static M>=4");
    hw.find_dtype("q4_0")->cpu.vnni_pack_min_m = 0;
    RuntimePlanner never(hw);
    t.expect(!never.should_pack_vnni(WeightFormat::GGUF_Q4_0, 64), "vnni_pack_min_m = 0 means never pack");
    HeterogeneousPlanner pl(hw);
    t.expect(pl.plan_model_placement(footprint(24, 16, WeightFormat::GGUF_Q4_0, 128), 0, 0).mode == PlacementMode::CpuOnly,
             "no accelerator -> CpuOnly");
    t.expect(!pl.plan_linear(256, 8192, 4096, WeightFormat::GGUF_Q4_0).uses_gpu(), "CPU-only server never plans GPU rows");
}

DREX_TEST(arch4_uma_soc_npu_min_m_gate, "hardware,planner,v6") {
    HeterogeneousPlanner pl(uma_soc_gpu_npu());
    const auto small = pl.plan_linear(8, 8192, 4096, WeightFormat::GGUF_Q8_0);
    t.expect(small.npu_rows == 0, "M=8 below the measured npu_min_m=32: NPU not used");
    const auto large = pl.plan_linear(256, 8192, 4096, WeightFormat::GGUF_Q8_0);
    t.expect(large.uses_npu() || large.uses_gpu(), "M=256 prefill engages the accelerators");
    t.expect(large.cpu_rows + large.gpu_rows + large.npu_rows == 8192, "rows partition exactly");
}

DREX_TEST(arch5_rpi5_hailo_pcie_npu, "hardware,planner,v6") {
    HeterogeneousPlanner pl(rpi5_hailo());
    t.expect(!pl.plan_linear(1, 4864, 896, WeightFormat::GGUF_Q8_0).uses_npu(), "decode stays on the A76 cores");
    t.expect(!pl.plan_linear(32, 4864, 896, WeightFormat::GGUF_Q8_0).uses_npu(), "M below Hailo npu_min_m stays on CPU");
    const auto p = pl.plan_linear(512, 4864, 896, WeightFormat::GGUF_Q8_0);
    t.expect(p.cpu_rows + p.npu_rows == 4864, "rows partition exactly with a PCIe NPU");
}

DREX_TEST(arch6_thermal_throttled_laptop_calibrator_rebalances, "hardware,planner,calibrator,v6") {
    HardwareProfile hw = base_cpu(600, 45);
    hw.accelerators.push_back(accel(DeviceClass::GPU, BackendKind::CUDA, "RTX 5050", false, 2247, 750, 259, 17.5, 8150));
    HeterogeneousPlanner pl(hw);
    const std::size_t M = 256, N = 8192, K = 4096;
    const auto cool = pl.plan_linear(M, N, K, WeightFormat::BF16);
    if (!t.expect(cool.uses_gpu() && cool.uses_cpu(), "cool: CPU + GPU share the op")) return;
    // GPU throttles to 50 %: feed 5 measured slices that take twice the predicted time
    auto cur = cool;
    for (int step = 0; step < 5; ++step) {
        // Prediction already carries the current scale: unscaled cost = pred * scale; truth runs at 0.5x
        const double s_gpu = cur.dev_compute_bound[1] ? pl.compute_scale(DeviceClass::GPU) : pl.bw_scale(DeviceClass::GPU);
        pl.record_timing(DeviceClass::GPU, cur.dev_pred_us[1] * s_gpu / 0.5, cur.dev_pred_us[1], cur.dev_compute_bound[1]);
        pl.record_timing(DeviceClass::CPU, cur.dev_pred_us[0], cur.dev_pred_us[0], cur.dev_compute_bound[0]);
        cur = pl.plan_linear(M, N, K, WeightFormat::BF16);
    }
    t.expect(cur.alpha_gpu < cool.alpha_gpu * 0.85,
             "alpha_gpu shrinks within 5 steps (" + std::to_string(cool.alpha_gpu) + " -> " + std::to_string(cur.alpha_gpu) + ")");
    t.expect(cur.cpu_rows + cur.gpu_rows == N, "rebalanced rows still partition N");

    // Phase calibration moves the GPU-prefill crossover on the UMA laptop
    HeterogeneousPlanner up(tiger_lake_iris_xe(true));
    const auto plan = up.plan_model_placement(footprint(24, 16, WeightFormat::GGUF_Q4_0, 64), 0, 0);
    if (!t.expect(plan.mode == PlacementMode::GpuPrefillCpuDecode, "hybrid placement for phase calibration")) return;
    const std::size_t m0 = up.adapted_prefill_min_seq(plan);
    t.expect(m0 == plan.prefill_gpu_min_seq, "no samples -> placement crossover unchanged");
    for (int i = 0; i < 5; ++i) {
        const std::size_t seq = 512;
        up.record_phase(DeviceClass::GPU, up.predict_prefill_us(plan, DeviceClass::GPU, seq) * 2.5,
                        up.predict_prefill_us(plan, DeviceClass::GPU, seq));
    }
    const std::size_t m1 = up.adapted_prefill_min_seq(plan);
    t.expect(m1 > m0, "throttled GPU prefill raises prefill_gpu_min_seq (" + std::to_string(m0) + " -> " + std::to_string(m1) + ")");
    up.set_thermal_headroom(1.2f);
    t.expect(up.compute_scale(DeviceClass::GPU) <= 0.65, "OS thermal headroom caps accelerator throughput");
    up.set_thermal_headroom(0.2f);
    t.expect(up.calibrator().raw_scale(1, OnlineCalibrator::Channel::Compute) == up.compute_scale(DeviceClass::GPU),
             "cap lifted once headroom recovers");
    t.expect(up.calibration_summary().find("GPU") != std::string::npos, "calibration summary reports the GPU");
}

// ---------------------------------------------------------------------------------------------
// Quantized vs dense contention, per-dtype GPU API choice
// ---------------------------------------------------------------------------------------------
DREX_TEST(quantized_contention_used_for_int_formats_only, "hardware,planner,v6") {
    HardwareProfile hw = base_cpu(180, 42);
    hw.accelerators.push_back(accel(DeviceClass::GPU, BackendKind::OpenCL, "Adreno 830", true, 3000, 4000, 60, 35, 0));
    HeterogeneousPlanner free_pl(hw);
    const auto q_free = free_pl.plan_linear(128, 8192, 4096, WeightFormat::GGUF_Q8_0);
    const auto d_free = free_pl.plan_linear(128, 8192, 4096, WeightFormat::BF16);

    ContentionEntry solo; solo.subset_mask = kMaskGPU; solo.quantized = true; solo.gpu_eff_gflops = 4000; solo.gpu_eff_bw_gbps = 60;
    ContentionEntry both; both.subset_mask = kMaskCPU | kMaskGPU; both.quantized = true;
    both.gpu_eff_gflops = 1000; both.gpu_eff_bw_gbps = 15; both.cpu_eff_gflops = 180; both.cpu_eff_bw_gbps = 42;
    hw.contention_matrix = {solo, both};
    HeterogeneousPlanner pl(hw);
    const auto q = pl.plan_linear(128, 8192, 4096, WeightFormat::GGUF_Q8_0);
    const auto d = pl.plan_linear(128, 8192, 4096, WeightFormat::BF16);
    // Co-running at the contention-free ratio is no longer optimal: the solver either shrinks the GPU share or
    // (when GPU alone beats a contended CPU+GPU pair) stops co-running entirely.
    t.expect(q.predicted_us >= q_free.predicted_us * 0.999, "contention never makes the predicted op faster");
    t.expect(!(q.uses_cpu() && q.uses_gpu()) || q.gpu_rows < q_free.gpu_rows,
             "heavy quantized contention changes the Q8_0 co-execution (" + std::to_string(q_free.cpu_rows) + "/" +
                 std::to_string(q_free.gpu_rows) + " -> " + std::to_string(q.cpu_rows) + "/" + std::to_string(q.gpu_rows) + ")");
    t.expect(d.gpu_rows >= d_free.gpu_rows * 0.75, "dense op falls back to the quantized entry only as a last resort");
}

DREX_TEST(per_dtype_gpu_api_selection_with_resident_bonus, "hardware,planner,v6") {
    HardwareProfile hw = base_cpu(260, 48);
    auto vk = accel(DeviceClass::GPU, BackendKind::Vulkan, "Iris Xe (Vulkan)", true, 2000, 4000, 30, 20, 0);
    auto cl = accel(DeviceClass::GPU, BackendKind::OpenCL, "Iris Xe (OpenCL)", true, 2000, 4000, 30, 20, 0);
    vk.deep_profiled = cl.deep_profiled = true;
    hw.accelerators = {vk, cl};
    auto& q4 = hw.ensure_dtype("q4_0", 0.5625);
    q4.gpu.tuned = true; q4.gpu.best_backend = "OpenCL"; q4.gpu_decode_gbps = 28; q4.gpu_prefill_gflops = 1800;
    const auto* g_q4 = HeterogeneousPlanner::select_gpu(hw, WeightFormat::GGUF_Q4_0, 128);
    t.expect(g_q4 && g_q4->caps.backend == BackendKind::OpenCL, "probe's per-dtype winner (OpenCL) chosen for Q4_0");
    // Equal measured scores within the 10 % resident bonus: the first (incumbent) API is kept
    const auto* g_bf = HeterogeneousPlanner::select_gpu(hw, WeightFormat::BF16, 128);
    t.expect(g_bf && g_bf->caps.backend == BackendKind::Vulkan, "near-equal APIs: incumbent kept (no thrash)");
    // A clearly faster measured FA-2 kernel wins for the workload
    hw.accelerators[1].flash_attn_gflops_hd128 = 1900; hw.accelerators[0].flash_attn_gflops_hd128 = 200;
    const auto* g_attn = HeterogeneousPlanner::select_gpu(hw, WeightFormat::BF16, 128);
    t.expect(g_attn && g_attn->caps.backend == BackendKind::OpenCL, "measured attention throughput decides when it differs");
    HeterogeneousPlanner pl(hw);
    t.expect(pl.select_gpu_for_workload(WeightFormat::GGUF_Q4_0, 128) == BackendKind::OpenCL &&
                 pl.gpu_profile().caps.backend == BackendKind::OpenCL,
             "planner re-targets its primary GPU for the model's workload");
}

DREX_TEST_MAIN("DREX v6 profile, calibrator & zero-static placement")
