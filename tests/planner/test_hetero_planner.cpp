// HeterogeneousPlanner on simulated machines: CPU guard, GPU+NPU engagement, Pi 5 + Hailo, capacity tiers, multi-GPU TP.
// Each case is self-contained and deterministic (fixed seeds); see tests/README.md.
#include "framework/drex_test.hpp"
#include "framework/fixtures.hpp"

#include "drex/common/parallel.hpp"
#include "drex/execution/c_api.h"
#include "drex/execution/continuous_scheduler.hpp"
#include "drex/execution/dispatcher.hpp"
#include "drex/execution/npu_cache.hpp"
#include "drex/execution/paged_kv_cache.hpp"
#include "drex/execution/runtime.hpp"
#include "drex/hal/backend.hpp"
#include "drex/hal/resident_engine.hpp"
#include "drex/kernels/cpu/gemm.hpp"
#include "drex/kernels/cpu/kernels.hpp"
#include "drex/kernels/cpu/quant_weights.hpp"
#include "drex/loader/gguf.hpp"
#include "drex/loader/safetensors.hpp"
#include "drex/loader/tokenizer/bpe_tokenizer.hpp"
#include "drex/models/decoder.hpp"
#include "drex/models/layers/gqa_attention.hpp"
#include "drex/models/layers/kv_cache.hpp"
#include "drex/models/layers/mla_attention.hpp"
#include "drex/models/layers/moe_ffn.hpp"
#include "drex/models/layers/vae_qwen_image.hpp"
#include "drex/models/model_base.hpp"
#include "drex/models/model_config.hpp"
#include "drex/models/qwen_image.hpp"
#include "drex/planner/hetero_planner.hpp"
#include "drex/planner/planner.hpp"
#include "drex/profiler/hw_profile.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace drex;
using namespace drex::hal;
using namespace drex_test;

DREX_TEST(small_matmul_stays_on_cpu, "planner,hetero") {
    [[maybe_unused]] HardwareProfile s25 = drex_test::make_s25_ultra_profile();
    [[maybe_unused]] HeterogeneousPlanner hp(s25);
    auto p_tiny = hp.plan_linear(1, 64, 64, WeightFormat::BF16);
    EXPECT(p_tiny.active_mask == kMaskCPU && !p_tiny.uses_gpu() && !p_tiny.uses_npu(),
          "Small task (1x64x64) guarded onto CPU-only (avoids GPU/NPU launch overhead)");
}

DREX_TEST(large_prefill_engages_gpu_and_npu, "planner,hetero") {
    [[maybe_unused]] HardwareProfile s25 = drex_test::make_s25_ultra_profile();
    [[maybe_unused]] HeterogeneousPlanner hp(s25);
    auto p_prefill = hp.plan_linear(128, 4096, 2048, WeightFormat::GGUF_Q8_0);
    EXPECT(p_prefill.uses_npu() && p_prefill.uses_gpu(),
          "Large Q8_0 prefill (128x4096x2048) splits across NPU + GPU");
    EXPECT(p_prefill.cpu_rows + p_prefill.gpu_rows + p_prefill.npu_rows == 4096,
          "Disjoint N-row shards sum exactly to N=4096");
    EXPECT(p_prefill.speedup_est > 2.0,
          "Predicted heterogeneous prefill speedup > 2.0x over CPU-only");
    std::cout << "  -> Prefill split: NPU=" << p_prefill.npu_rows
              << ", GPU=" << p_prefill.gpu_rows
              << ", CPU=" << p_prefill.cpu_rows
              << " (est speedup " << p_prefill.speedup_est << "x)\n";
}

DREX_TEST(raspberry_pi5_hailo_roofline_dispatch, "planner,edge") {
    EXPECT(parse_backend_kind(backend_kind_name(BackendKind::Hailo)) == BackendKind::Hailo,
          "BackendKind::Hailo string round-trip succeeded");

    HardwareProfile pi5 = HardwareProfile::probe_live();
    pi5.cpu_model        = "Raspberry Pi 5 Cortex-A76 (NEON DotProd)";
    pi5.peak_gflops      = 45.0;
    pi5.vnni_peak_gflops = 120.0;
    pi5.mem_bw_gbps      = 17.0;
    pi5.compute_roofline_metrics();

    AcceleratorProfile vc7;
    vc7.caps.device_class       = DeviceClass::GPU;
    vc7.caps.backend            = BackendKind::Vulkan;
    vc7.caps.name               = "Broadcom VideoCore VII (v3dv)";
    vc7.caps.available          = true;
    vc7.caps.is_uma             = true;
    vc7.caps.supports_zero_copy = true;
    vc7.launch_latency_us       = 45.0;
    vc7.sync_latency_us         = 15.0;
    vc7.peak_fp32_gflops        = 40.0;
    vc7.peak_fp16_gflops        = 80.0;
    vc7.peak_int8_gops          = 80.0;
    vc7.peak_int4_gops          = 80.0;
    vc7.mem_bw_gbps             = 14.0;
    pi5.accelerators.push_back(vc7);

    AcceleratorProfile hailo8l;
    hailo8l.caps.device_class       = DeviceClass::NPU;
    hailo8l.caps.backend            = BackendKind::Hailo;
    hailo8l.caps.name               = "Hailo-8L NPU (13 TOPS AI HAT+)";
    hailo8l.caps.available          = true;
    hailo8l.caps.is_uma             = false;
    hailo8l.caps.supports_zero_copy = false;
    hailo8l.caps.local_sram_kb      = 16384;
    hailo8l.launch_latency_us       = 180.0;
    hailo8l.sync_latency_us         = 35.0;
    hailo8l.h2d_bw_gbps             = 0.85; // PCIe Gen3 x1
    hailo8l.d2h_bw_gbps             = 0.85;
    hailo8l.peak_int8_gops          = 13000.0;
    hailo8l.peak_int4_gops          = 26000.0;
    hailo8l.mem_bw_gbps             = 12.0; // On-chip SRAM weight streaming
    pi5.accelerators.push_back(hailo8l);

    HeterogeneousPlanner pi_hp(pi5);
    auto pi_tiny = pi_hp.plan_linear(1, 256, 256, WeightFormat::GGUF_Q8_0);
    EXPECT(!pi_tiny.uses_npu(),
          "Pi 5 + Hailo-8L: small decode (1x256x256) avoids PCIe NPU launch overhead");

    auto pi_prefill = pi_hp.plan_linear(64, 2048, 1024, WeightFormat::GGUF_Q8_0);
    EXPECT(pi_prefill.uses_npu() &&
          (pi_prefill.cpu_rows + pi_prefill.gpu_rows + pi_prefill.npu_rows == 2048),
          "Pi 5 + Hailo-8L: compute-bound prefill engages Hailo-8L NPU with exact N=2048 split");
    std::cout << "  -> Pi 5 + Hailo-8L prefill split: NPU=" << pi_prefill.npu_rows
              << ", GPU=" << pi_prefill.gpu_rows
              << ", CPU=" << pi_prefill.cpu_rows
              << " (est speedup " << pi_prefill.speedup_est << "x)\n";
}

DREX_TEST(capacity_tiered_gpu_npu_cpu_placement, "planner,placement") {
    ModelMemoryFootprint fp;
    fp.hidden_size       = 896;
    fp.intermediate_size = 4864;
    fp.vocab_size        = 151936;
    fp.max_seq_len       = 2048;
    fp.kv_bytes_per_layer = 2 * 2048 * 64 * 2;
    fp.activation_workspace_bytes = 64ull * 1024 * 1024;
    fp.layer_weight_bytes.assign(24, 10ull * 1024 * 1024); // ~240 MB blocks
    fp.lm_head_bytes = 144ull * 1024 * 1024;

    HardwareProfile rtx_prof = HardwareProfile::probe_live();
    rtx_prof.mem_bw_gbps = 45.6;
    rtx_prof.peak_gflops = 604.0;
    rtx_prof.accelerators.clear();
    AcceleratorProfile rtx;
    rtx.caps.device_class = DeviceClass::GPU;
    rtx.caps.backend      = BackendKind::CUDA;
    rtx.caps.available    = true;
    rtx.caps.global_mem_mb = 8150;
    rtx.mem_bw_gbps       = 264.0;
    rtx.peak_fp16_gflops  = 15000.0;
    rtx_prof.accelerators.push_back(rtx);

    HeterogeneousPlanner rtx_hp(rtx_prof);
    auto p_full = rtx_hp.plan_model_placement(fp, 7500ull * 1024 * 1024);
    EXPECT(p_full.mode == PlacementMode::GpuResidentFull && p_full.gpu_layers == 24 && p_full.lm_head_on_gpu,
          "Capacity-tiered planner puts all 24 layers + LM head on 8GB RTX GPU (GpuResidentFull)");

    // Larger model (40 layers * 256MB = 10GB) overflows 4GB GPU -> NPU (3GB) -> CPU
    HardwareProfile tiered_prof = rtx_prof;
    tiered_prof.accelerators[0].caps.global_mem_mb = 4096;
    AcceleratorProfile npu;
    npu.caps.device_class  = DeviceClass::NPU;
    npu.caps.backend       = BackendKind::QnnHtp;
    npu.caps.available     = true;
    npu.caps.global_mem_mb = 3072;
    npu.mem_bw_gbps        = 68.0;
    npu.peak_int8_gops     = 45000.0;
    tiered_prof.accelerators.push_back(npu);

    ModelMemoryFootprint big_fp;
    big_fp.hidden_size = 4096;
    big_fp.layer_weight_bytes.assign(40, 256ull * 1024 * 1024);
    big_fp.lm_head_bytes = 512ull * 1024 * 1024;
    big_fp.activation_workspace_bytes = 64ull * 1024 * 1024;

    HeterogeneousPlanner thp(tiered_prof);
    auto p_tiered = thp.plan_model_placement(big_fp, 2800ull * 1024 * 1024, 2100ull * 1024 * 1024);
    EXPECT(p_tiered.mode == PlacementMode::TieredGpuNpuCpu &&
          p_tiered.gpu_layers > 0 && p_tiered.npu_layers > 0 && p_tiered.cpu_layers > 0 &&
          (p_tiered.gpu_layers + p_tiered.npu_layers + p_tiered.cpu_layers == 40),
          "Capacity-tiered planner cascades overflow GPU -> NPU -> CPU with exact layer sum");

    // Composable HW mask filtering on both placement & linear op planner
    thp.set_allowed_mask(kMaskCPU);
    auto p_cpu_only = thp.plan_model_placement(big_fp, 2800ull * 1024 * 1024, 2100ull * 1024 * 1024);
    auto op_cpu_only = thp.plan_linear(64, 4096, 1024, WeightFormat::GGUF_Q8_0);
    EXPECT(p_cpu_only.mode == PlacementMode::CpuOnly && p_cpu_only.cpu_layers == 40 &&
          !op_cpu_only.uses_gpu() && !op_cpu_only.uses_npu() && op_cpu_only.uses_cpu(),
          "set_allowed_mask(kMaskCPU) forces CPU-only placement and op plan");

    thp.set_allowed_mask(kMaskCPU | kMaskGPU);
    auto p_cpu_gpu = thp.plan_model_placement(big_fp, 2800ull * 1024 * 1024, 2100ull * 1024 * 1024);
    EXPECT(p_cpu_gpu.gpu_layers > 0 && p_cpu_gpu.npu_layers == 0 && p_cpu_gpu.cpu_layers > 0,
          "set_allowed_mask(kMaskCPU|kMaskGPU) uses GPU -> CPU and skips NPU");

    thp.set_allowed_mask(kMaskGPU);
    auto op_gpu_only = thp.plan_linear(64, 4096, 1024, WeightFormat::BF16);
    EXPECT(op_gpu_only.uses_gpu() && !op_gpu_only.uses_cpu() && !op_gpu_only.uses_npu(),
          "set_allowed_mask(kMaskGPU) routes linear op 100% to GPU");

    EXPECT(parse_hw_mask("cpu+npu") == (kMaskCPU | kMaskNPU) && hw_mask_name(kMaskAll) == "all",
          "parse_hw_mask / hw_mask_name string round-trip succeeded");
}

DREX_TEST(multi_gpu_tensor_parallel_planning, "planner,multigpu") {
    HardwareProfile hw2 = HardwareProfile::probe_live();
    hw2.peak_gflops      = 600.0;
    hw2.vnni_peak_gflops = 1200.0;
    hw2.mem_bw_gbps      = 80.0;
    hw2.compute_roofline_metrics();

    AcceleratorProfile g0;
    g0.caps.device_class = DeviceClass::GPU; g0.caps.backend = BackendKind::CUDA; g0.caps.device_index = 0;
    g0.caps.name = "NVIDIA RTX 4090"; g0.caps.available = true; g0.caps.global_mem_mb = 24576;
    g0.launch_latency_us = 18.0; g0.sync_latency_us = 8.0; g0.h2d_bw_gbps = 25.0; g0.d2h_bw_gbps = 25.0;
    g0.peak_fp16_gflops = 82000.0; g0.peak_int8_gops = 165000.0; g0.peak_int4_gops = 165000.0;
    g0.mem_bw_gbps = 1008.0;

    AcceleratorProfile g1;
    g1.caps.device_class = DeviceClass::GPU; g1.caps.backend = BackendKind::CUDA; g1.caps.device_index = 1;
    g1.caps.name = "NVIDIA RTX 3090"; g1.caps.available = true; g1.caps.global_mem_mb = 24576;
    g1.launch_latency_us = 20.0; g1.sync_latency_us = 8.0; g1.h2d_bw_gbps = 22.0; g1.d2h_bw_gbps = 22.0;
    g1.peak_fp16_gflops = 35000.0; g1.peak_int8_gops = 71000.0; g1.peak_int4_gops = 71000.0;
    g1.mem_bw_gbps = 936.0;

    hw2.accelerators = {g0, g1};
    HeterogeneousPlanner hp2(hw2);
    EXPECT(hp2.gpu_count() == 2, "HeterogeneousPlanner tracks all 2 GPUs in multi-GPU server rig");

    auto mg_plan = hp2.plan_linear(256, 8192, 4096, WeightFormat::BF16);
    std::size_t sum_rows = mg_plan.npu_rows + mg_plan.cpu_rows;
    for (const auto& s : mg_plan.gpu_slices) sum_rows += s.row_count;
    std::cout << "[MultiGPU Mixed 4090+3090 256x8192x4096] gpu_slices=" << mg_plan.gpu_slices.size()
              << " (g0=" << (mg_plan.gpu_slices.size() > 0 ? mg_plan.gpu_slices[0].row_count : 0)
              << ", g1=" << (mg_plan.gpu_slices.size() > 1 ? mg_plan.gpu_slices[1].row_count : 0)
              << ", cpu=" << mg_plan.cpu_rows << "), speedup=" << mg_plan.speedup_est << "x\n";
    EXPECT(mg_plan.gpu_slices.size() == 2 && sum_rows == 8192,
          "Multi-GPU plan splits disjoint rows across BOTH GPUs summing to exact N=8192");
    EXPECT(mg_plan.gpu_slices[0].row_count > mg_plan.gpu_slices[1].row_count,
          "RTX 4090 gets strictly more Tensor-Parallel rows than RTX 3090");

    // Verify numerical parity + per-GPU fault recovery across 2 mock GPUs
    constexpr std::size_t TM = 128, TN = 1024, TK = 256;
    aligned_vector<bf16> X(TM * TK), W(TN * TK), Y_ref(TM * TN), Y_mg(TM * TN), Y_fault(TM * TN);
    for (std::size_t i = 0; i < X.size(); ++i) X[i] = bf16::from_float(0.05f * std::sin(static_cast<float>(i)));
    for (std::size_t i = 0; i < W.size(); ++i) W[i] = bf16::from_float(0.05f * std::cos(static_cast<float>(i) * 0.5f));
    QuantLinearWeight qw(mdspan2d<const bf16>(W.data(), TN, TK));
    RuntimePlanner cp2(hw2);
    ThreadPool pool2(hw2);
    drex::ops::linear_quant_bf16_out(mdspan2d<bf16>(Y_ref.data(), TM, TN), mdspan2d<const bf16>(X.data(), TM, TK), qw, nullptr, cp2, pool2);

    MockAcceleratorBackend mg0(DeviceClass::GPU, BackendKind::CUDA, false, 0);
    MockAcceleratorBackend mg1(DeviceClass::GPU, BackendKind::CUDA, false, 1);
    MockAcceleratorBackend mg1_bad(DeviceClass::GPU, BackendKind::CUDA, true, 1);
    IComputeBackend* ok_gpus[]  = {&mg0, &mg1};
    IComputeBackend* bad_gpus[] = {&mg0, &mg1_bad};

    MultiDeviceDispatcher::execute_linear_bf16_out(
        mdspan2d<bf16>(Y_mg.data(), TM, TN), mdspan2d<const bf16>(X.data(), TM, TK),
        qw, nullptr, cp2, pool2, &hp2, nullptr, nullptr, nullptr, nullptr, ok_gpus);
    MultiDeviceDispatcher::execute_linear_bf16_out(
        mdspan2d<bf16>(Y_fault.data(), TM, TN), mdspan2d<const bf16>(X.data(), TM, TK),
        qw, nullptr, cp2, pool2, &hp2, nullptr, nullptr, nullptr, nullptr, bad_gpus);

    double max_e1 = 0.0, max_e2 = 0.0;
    for (std::size_t i = 0; i < Y_ref.size(); ++i) {
        max_e1 = std::max(max_e1, static_cast<double>(std::abs(Y_ref[i].to_float() - Y_mg[i].to_float())));
        max_e2 = std::max(max_e2, static_cast<double>(std::abs(Y_ref[i].to_float() - Y_fault[i].to_float())));
    }
    EXPECT(mg0.launch_count > 0 && mg1.launch_count > 0 && max_e1 < 1e-2 && max_e2 < 1e-2,
          "Multi-GPU concurrent execution + single-GPU fault fallback match CPU reference");
}
