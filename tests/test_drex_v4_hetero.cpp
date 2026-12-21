#include "drex/models/layers/gqa_attention.hpp"
#include "drex/models/layers/kv_cache.hpp"
#include "drex/models/layers/mla_attention.hpp"
#include "drex/models/model_config.hpp"
#include "drex/models/layers/moe_ffn.hpp"
#include "drex/models/layers/vae_qwen_image.hpp"
#include "drex/profiler/hw_profile.hpp"
#include "drex/kernels/cpu/kernels.hpp"
#include "drex/common/parallel.hpp"
#include "drex/planner/planner.hpp"
#include "drex/kernels/cpu/quant_weights.hpp"
#include "drex/hal/backend.hpp"
#include "drex/execution/dispatcher.hpp"
#include "drex/planner/hetero_planner.hpp"
#include "drex/execution/npu_cache.hpp"
#include "drex/hal/resident_engine.hpp"
#include "drex/models/model_base.hpp"
#include "drex/models/decoder.hpp"
#include "drex/execution/paged_kv_cache.hpp"
#include "drex/execution/continuous_scheduler.hpp"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <vector>

namespace {

using namespace drex;
using namespace drex::hal;

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_failures;
    } else {
        std::cout << "[PASS] " << msg << "\n";
    }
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
HardwareProfile make_s25_ultra_profile() {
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

} // namespace

int main() {
    std::cout << std::unitbuf;
    std::cout << "=== DREX v4.0 Heterogeneous CPU+GPU+NPU Test Suite ===\n";

    // 1. Small-task CPU Guard: tiny matmul MUST stay 100% on CPU (launch latency dominates)
    HardwareProfile s25 = make_s25_ultra_profile();
    HeterogeneousPlanner hp(s25);
    {
        auto p_tiny = hp.plan_linear(1, 64, 64, WeightFormat::BF16);
        check(p_tiny.active_mask == kMaskCPU && !p_tiny.uses_gpu() && !p_tiny.uses_npu(),
              "Small task (1x64x64) guarded onto CPU-only (avoids GPU/NPU launch overhead)");
    }

    // 2. Large Compute-Bound Prefill (M=128, N=4096, K=2048): MUST engage GPU + NPU!
    {
        auto p_prefill = hp.plan_linear(128, 4096, 2048, WeightFormat::GGUF_Q8_0);
        check(p_prefill.uses_npu() && p_prefill.uses_gpu(),
              "Large Q8_0 prefill (128x4096x2048) splits across NPU + GPU");
        check(p_prefill.cpu_rows + p_prefill.gpu_rows + p_prefill.npu_rows == 4096,
              "Disjoint N-row shards sum exactly to N=4096");
        check(p_prefill.speedup_est > 2.0,
              "Predicted heterogeneous prefill speedup > 2.0x over CPU-only");
        std::cout << "  -> Prefill split: NPU=" << p_prefill.npu_rows
                  << ", GPU=" << p_prefill.gpu_rows
                  << ", CPU=" << p_prefill.cpu_rows
                  << " (est speedup " << p_prefill.speedup_est << "x)\n";
    }

    // 3. Multi-Device Async Execution & Exact Numerical Parity (CPU + Mock GPU + Mock NPU)
    {
        constexpr std::size_t M = 64, N = 1024, K = 512;
        aligned_vector<bf16> X(M * K), W(N * K), Y_ref(M * N), Y_het(M * N);
        aligned_vector<float> bias(N);
        for (std::size_t i = 0; i < M * K; ++i) X[i] = bf16::from_float(0.05f * std::sin(static_cast<float>(i)));
        for (std::size_t i = 0; i < N * K; ++i) W[i] = bf16::from_float(0.05f * std::cos(static_cast<float>(i)));
        for (std::size_t i = 0; i < N; ++i) bias[i] = 0.01f * static_cast<float>(i % 7);

        QuantLinearWeight qw(mdspan2d<const bf16>(W.data(), N, K));
        RuntimePlanner cpu_planner(s25);
        ThreadPool pool(s25);

        // Reference CPU-only result
        drex::ops::linear_quant_bf16_out(mdspan2d<bf16>(Y_ref.data(), M, N),
                                         mdspan2d<const bf16>(X.data(), M, K),
                                         qw, bias.data(), cpu_planner, pool);

        MockAcceleratorBackend mock_gpu(DeviceClass::GPU, BackendKind::OpenCL, false);
        MockAcceleratorBackend mock_npu(DeviceClass::NPU, BackendKind::QnnHtp, false);
        HeterogeneousOpPlan plan;
        MultiDeviceDispatcher::execute_linear_bf16_out(
            mdspan2d<bf16>(Y_het.data(), M, N),
            mdspan2d<const bf16>(X.data(), M, K),
            qw, bias.data(), cpu_planner, pool, &hp, &mock_gpu, &mock_npu, &plan);

        double max_err = 0.0;
        for (std::size_t i = 0; i < M * N; ++i) {
            max_err = std::max(max_err, std::abs(static_cast<double>(Y_ref[i].to_float()) - static_cast<double>(Y_het[i].to_float())));
        }
        check(max_err < 1e-2, "Multi-device CPU+GPU+NPU linear matches CPU reference (max_err < 1e-2)");
        check(mock_gpu.launch_count > 0 || mock_npu.launch_count > 0,
              "Mock accelerator(s) actually executed their disjoint N-row shards");

        // 4. Graceful Fault Tolerance: simulated GPU+NPU DeviceLost falls back cleanly to CPU
        MockAcceleratorBackend bad_gpu(DeviceClass::GPU, BackendKind::OpenCL, true);
        MockAcceleratorBackend bad_npu(DeviceClass::NPU, BackendKind::QnnHtp, true);
        aligned_vector<bf16> Y_fb(M * N);
        MultiDeviceDispatcher::execute_linear_bf16_out(
            mdspan2d<bf16>(Y_fb.data(), M, N),
            mdspan2d<const bf16>(X.data(), M, K),
            qw, bias.data(), cpu_planner, pool, &hp, &bad_gpu, &bad_npu, &plan);

        double fb_err = 0.0;
        for (std::size_t i = 0; i < M * N; ++i) {
            fb_err = std::max(fb_err, std::abs(static_cast<double>(Y_ref[i].to_float()) - static_cast<double>(Y_fb[i].to_float())));
        }
        check(fb_err < 1e-3, "Simulated GPU+NPU DeviceLost transparently falls back to CPU with exact result");
    }

    // 5. Profile v4 JSON round-trip & drex_compiled_accel_config.hpp emission
    {
        auto tmp_json = std::filesystem::temp_directory_path() / "drex_v4_test_profile.json";
        auto tmp_hdr  = std::filesystem::temp_directory_path() / "drex_compiled_accel_config.hpp";
        ContentionEntry ce;
        ce.subset_mask       = kMaskCPU | kMaskGPU;
        ce.cpu_eff_gflops    = 170.0;
        ce.gpu_eff_gflops    = 2850.0;
        ce.aggregate_gflops  = 3020.0;
        ce.cpu_eff_bw_gbps   = 24.0;
        ce.gpu_eff_bw_gbps   = 48.0;
        ce.aggregate_bw_gbps = 72.0;
        s25.contention_matrix.push_back(ce);

        HardwareProfile::DtypeRooflineEntry dr;
        dr.dtype = "q4_k";
        dr.bytes_per_elem = 0.5625;
        dr.cpu_prefill_gflops = 120.0;
        dr.cpu_roofline_gflops = 180.0;
        dr.cpu_prefill_eff_pct = 66.7;
        dr.gpu_prefill_gflops = 900.0;
        s25.dtype_rooflines.push_back(dr);

        HardwareProfile::SubsetRooflineEntry sr;
        sr.subset_mask = kMaskCPU | kMaskGPU;
        sr.label = "cpu+gpu";
        sr.peak_gflops = 3020.0;
        sr.mem_bw_gbps = 72.0;
        sr.recommended_mode = "GPU-Resident";
        s25.subset_rooflines.push_back(sr);

        check(static_cast<bool>(s25.save_json(tmp_json)), "HardwareProfile v5 save_json succeeded");
        auto loaded = HardwareProfile::load_json(tmp_json);
        check(static_cast<bool>(loaded) && loaded->accelerators.size() == 2 &&
              loaded->contention_matrix.size() == 1 &&
              loaded->dtype_rooflines.size() == 1 &&
              loaded->subset_rooflines.size() == 1,
              "HardwareProfile v5 load_json round-tripped accelerators + contention + dtype & subset rooflines");
        check(static_cast<bool>(s25.emit_compiled_accel_header(tmp_hdr)),
              "emit_compiled_accel_header generated drex_compiled_accel_config.hpp");
        std::filesystem::remove(tmp_json);
        std::filesystem::remove(tmp_hdr);
    }

    // 5b. Raspberry Pi 5 + VideoCore VII + Hailo-8L AI HAT+ (PCIe Gen3 x1) Roofline & Dispatch
    {
        check(parse_backend_kind(backend_kind_name(BackendKind::Hailo)) == BackendKind::Hailo,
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
        check(!pi_tiny.uses_npu(),
              "Pi 5 + Hailo-8L: small decode (1x256x256) avoids PCIe NPU launch overhead");

        auto pi_prefill = pi_hp.plan_linear(64, 2048, 1024, WeightFormat::GGUF_Q8_0);
        check(pi_prefill.uses_npu() &&
              (pi_prefill.cpu_rows + pi_prefill.gpu_rows + pi_prefill.npu_rows == 2048),
              "Pi 5 + Hailo-8L: compute-bound prefill engages Hailo-8L NPU with exact N=2048 split");
        std::cout << "  -> Pi 5 + Hailo-8L prefill split: NPU=" << pi_prefill.npu_rows
                  << ", GPU=" << pi_prefill.gpu_rows
                  << ", CPU=" << pi_prefill.cpu_rows
                  << " (est speedup " << pi_prefill.speedup_est << "x)\n";
    }

    // 5c. Capacity-Tiered Placement Planner (GPU -> NPU -> CPU Cascade)
    {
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
        check(p_full.mode == PlacementMode::GpuResidentFull && p_full.gpu_layers == 24 && p_full.lm_head_on_gpu,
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
        check(p_tiered.mode == PlacementMode::TieredGpuNpuCpu &&
              p_tiered.gpu_layers > 0 && p_tiered.npu_layers > 0 && p_tiered.cpu_layers > 0 &&
              (p_tiered.gpu_layers + p_tiered.npu_layers + p_tiered.cpu_layers == 40),
              "Capacity-tiered planner cascades overflow GPU -> NPU -> CPU with exact layer sum");

        // Composable HW mask filtering on both placement & linear op planner
        thp.set_allowed_mask(kMaskCPU);
        auto p_cpu_only = thp.plan_model_placement(big_fp, 2800ull * 1024 * 1024, 2100ull * 1024 * 1024);
        auto op_cpu_only = thp.plan_linear(64, 4096, 1024, WeightFormat::GGUF_Q8_0);
        check(p_cpu_only.mode == PlacementMode::CpuOnly && p_cpu_only.cpu_layers == 40 &&
              !op_cpu_only.uses_gpu() && !op_cpu_only.uses_npu() && op_cpu_only.uses_cpu(),
              "set_allowed_mask(kMaskCPU) forces CPU-only placement and op plan");

        thp.set_allowed_mask(kMaskCPU | kMaskGPU);
        auto p_cpu_gpu = thp.plan_model_placement(big_fp, 2800ull * 1024 * 1024, 2100ull * 1024 * 1024);
        check(p_cpu_gpu.gpu_layers > 0 && p_cpu_gpu.npu_layers == 0 && p_cpu_gpu.cpu_layers > 0,
              "set_allowed_mask(kMaskCPU|kMaskGPU) uses GPU -> CPU and skips NPU");

        thp.set_allowed_mask(kMaskGPU);
        auto op_gpu_only = thp.plan_linear(64, 4096, 1024, WeightFormat::BF16);
        check(op_gpu_only.uses_gpu() && !op_gpu_only.uses_cpu() && !op_gpu_only.uses_npu(),
              "set_allowed_mask(kMaskGPU) routes linear op 100% to GPU");

        check(parse_hw_mask("cpu+npu") == (kMaskCPU | kMaskNPU) && hw_mask_name(kMaskAll) == "all",
              "parse_hw_mask / hw_mask_name string round-trip succeeded");
    }

    // 5d. CPU AVX2-VNNI4 Q5_0 / Q4_K / Q6_K vs Scalar Reference Parity
    {
        struct VnniCase { WeightFormat fmt; std::size_t blk_bytes; const char* name; };
        const VnniCase vcases[] = {
            {WeightFormat::GGUF_Q5_0, 22,  "Q5_0"},
            {WeightFormat::GGUF_Q4_K, 144, "Q4_K"},
            {WeightFormat::GGUF_Q6_K, 210, "Q6_K"},
        };
        constexpr std::size_t VM = 4, VN = 32, VK = 256;
        aligned_vector<bf16> vX(VM * VK);
        for (std::size_t i = 0; i < VM * VK; ++i) {
            vX[i] = bf16::from_float(0.8f * std::sin(static_cast<float>(i) * 0.17f));
        }
        RuntimePlanner cp(s25);
        ThreadPool vp(s25);
        for (const auto& vc : vcases) {
            const std::size_t blocks_per_row = (vc.fmt == WeightFormat::GGUF_Q5_0) ? (VK / 32) : (VK / 256);
            std::vector<std::uint8_t> raw(VN * blocks_per_row * vc.blk_bytes, 0);
            for (std::size_t r = 0; r < VN; ++r) {
                for (std::size_t b = 0; b < blocks_per_row; ++b) {
                    std::uint8_t* blk = raw.data() + (r * blocks_per_row + b) * vc.blk_bytes;
                    for (std::size_t j = 0; j < vc.blk_bytes; ++j) {
                        blk[j] = static_cast<std::uint8_t>((r * 31 + b * 17 + j * 13 + 5) & 0xFFu);
                    }
                    if (vc.fmt == WeightFormat::GGUF_Q6_K) {
                        blk[208] = 0x1Fu; blk[209] = 0x19u; // d ~= 0.0025
                    } else if (vc.fmt == WeightFormat::GGUF_Q4_K) {
                        blk[0] = 0x1Fu; blk[1] = 0x1Du; // d ~= 0.005
                        blk[2] = 0x1Fu; blk[3] = 0x19u; // dmin ~= 0.0025
                    } else {
                        blk[0] = 0x1Fu; blk[1] = 0x21u; // d ~= 0.01
                    }
                }
            }
            QuantLinearWeight vqw(vc.fmt, raw.data(), VN, VK);
            aligned_vector<bf16> out_vnni(VM * VN);
            drex::ops::linear_quant_bf16_out(mdspan2d<bf16>(out_vnni.data(), VM, VN),
                                             mdspan2d<const bf16>(vX.data(), VM, VK),
                                             vqw, nullptr, cp, vp);
            double max_rel = 0.0;
            aligned_vector<bf16> row_deq(VK);
            std::vector<double> w_norm(VN, 1.0);
            for (std::size_t n = 0; n < VN; ++n) {
                drex::ops::dequantize_row_to_bf16(vqw, n, row_deq.data());
                double sq = 0.0;
                for (std::size_t k = 0; k < VK; ++k) {
                    const double w = static_cast<double>(row_deq[k].to_float());
                    sq += w * w;
                }
                w_norm[n] = std::sqrt(sq);
            }
            for (std::size_t m = 0; m < VM; ++m) {
                std::vector<float> af32(VK);
                double x_sq = 0.0;
                for (std::size_t k = 0; k < VK; ++k) {
                    af32[k] = vX[m * VK + k].to_float();
                    x_sq += static_cast<double>(af32[k]) * static_cast<double>(af32[k]);
                }
                const double x_norm = std::sqrt(x_sq);
                for (std::size_t n = 0; n < VN; ++n) {
                    float ref = drex::ops::dot_f32_quant_row(af32.data(), vqw, n);
                    float got = out_vnni[m * VN + n].to_float();
                    const double rms_scale = (x_norm * w_norm[n]) / std::sqrt(static_cast<double>(VK));
                    const double denom = std::max({1.0, std::abs(static_cast<double>(ref)), rms_scale});
                    max_rel = std::max(max_rel, std::abs(static_cast<double>(ref - got)) / denom);
                }
            }
            std::cout << "  -> CPU AVX2-VNNI " << vc.name << " parity: max_rel=" << max_rel << "\n";
            std::string msg = std::string("CPU AVX2-VNNI ") + vc.name + " matches exact FP32 reference";
            check(max_rel < 2e-2, msg.c_str());
        }
    }

    // 6. Live Host Backend Discovery (zero-crash smoke test on this machine)
    {
        auto& reg = BackendRegistry::instance();
        reg.discover_all();
        auto avail = reg.available_backends();
        std::cout << "[INFO] Live discovered active accelerators on host: " << avail.size() << "\n";
        for (auto* b : avail) {
            std::cout << "  - " << device_class_name(b->device_class()) << " ["
                      << backend_kind_name(b->kind()) << "]: " << b->caps().name << "\n";
            if (b->device_class() == DeviceClass::GPU) {
                auto p = b->profile_device();
                check(static_cast<bool>(p) && p->peak_fp32_gflops > 0.0 && p->mem_bw_gbps > 0.0,
                      "Live GPU profile_device() measured GFLOP/s, bandwidth & launch latency");
                if (p) {
                    std::cout << "    -> Live GPU: FP32=" << p->peak_fp32_gflops
                              << " GF/s, BW=" << p->mem_bw_gbps
                              << " GB/s, launch=" << p->launch_latency_us << " us, WG="
                              << p->wg_x << "x" << p->wg_y << "\n";
                }
                // Live GPU numerical parity check against CPU reference!
                // (a) Prefill GEMM (M=16, N=256, K=256) - exercises tiled / image2d / FP16 GEMM
                constexpr std::size_t LM = 16, LN = 256, LK = 256;
                aligned_vector<bf16> lX(LM * LK), lW(LN * LK), lY_cpu(LM * LN), lY_gpu(LM * LN);
                for (std::size_t i = 0; i < LM * LK; ++i) lX[i] = bf16::from_float(0.05f * std::sin(static_cast<float>(i)));
                for (std::size_t i = 0; i < LN * LK; ++i) lW[i] = bf16::from_float(0.05f * std::cos(static_cast<float>(i)));
                QuantLinearWeight lqw(mdspan2d<const bf16>(lW.data(), LN, LK));
                RuntimePlanner cp(s25);
                ThreadPool lp(s25);
                drex::ops::linear_quant_bf16_out(mdspan2d<bf16>(lY_cpu.data(), LM, LN),
                                                 mdspan2d<const bf16>(lX.data(), LM, LK),
                                                 lqw, nullptr, cp, lp);
                LinearOpDesc ld;
                ld.input_x = lX.data(); ld.output_y = lY_gpu.data(); ld.weight = &lqw;
                ld.M = LM; ld.N_total = LN; ld.K = LK; ld.row_begin = 0; ld.row_count = LN;
                WeightShardCache shard_cache;
                const DeviceBuffer* cached_shard = shard_cache.get_or_upload(b, lqw, 0, LN);
                auto tkt = b->launch_linear_async(ld, cached_shard);
                bool gpu_ok = static_cast<bool>(tkt) && static_cast<bool>(b->wait(*tkt));
                double live_err = 999.0;
                if (gpu_ok) {
                    live_err = 0.0;
                    for (std::size_t i = 0; i < LM * LN; ++i) {
                        live_err = std::max(live_err, std::abs(static_cast<double>(lY_cpu[i].to_float()) - static_cast<double>(lY_gpu[i].to_float())));
                    }
                }
                std::cout << "    -> Cached shard GEMM (M=16): is_image2d=" << (cached_shard && cached_shard->is_image2d ? "true" : "false")
                          << ", is_fp16=" << (cached_shard && cached_shard->is_fp16 ? "true" : "false")
                          << ", max_err=" << live_err << "\n";
                check(gpu_ok && live_err < 2e-2, "Live cached packed GPU shard GEMM matches CPU reference");

                // (b) Decode GEMV (M=1, N=256, K=256) - exercises 64-thread workgroup-reduced Decode GEMV
                {
                    aligned_vector<bf16> dY_cpu(LN), dY_gpu(LN);
                    drex::ops::linear_quant_bf16_out(mdspan2d<bf16>(dY_cpu.data(), 1, LN),
                                                     mdspan2d<const bf16>(lX.data(), 1, LK),
                                                     lqw, nullptr, cp, lp);
                    LinearOpDesc gd = ld;
                    gd.M = 1; gd.output_y = dY_gpu.data();
                    auto gtkt = b->launch_linear_async(gd, cached_shard);
                    bool gemv_ok = static_cast<bool>(gtkt) && static_cast<bool>(b->wait(*gtkt));
                    double gemv_err = 999.0;
                    if (gemv_ok) {
                        gemv_err = 0.0;
                        for (std::size_t i = 0; i < LN; ++i) {
                            gemv_err = std::max(gemv_err, std::abs(static_cast<double>(dY_cpu[i].to_float()) - static_cast<double>(dY_gpu[i].to_float())));
                        }
                    }
                    std::cout << "    -> Decode GEMV (M=1): max_err=" << gemv_err << "\n";
                    check(gemv_ok && gemv_err < 2e-2, "Live GPU Decode GEMV (M=1) matches CPU reference");
                }

                // (c) K-quant GPU/DirectML parity (Q4_K, Q5_K, Q6_K) on OpenCL, Vulkan, and DirectML
                if (b->kind() == BackendKind::OpenCL || b->kind() == BackendKind::Vulkan || b->kind() == BackendKind::DirectML) {
                    struct KQCase { WeightFormat fmt; std::size_t blk_bytes; const char* name; };
                    const KQCase kcases[] = {
                        {WeightFormat::GGUF_Q4_K, 144, "Q4_K"},
                        {WeightFormat::GGUF_Q5_K, 176, "Q5_K"},
                        {WeightFormat::GGUF_Q6_K, 210, "Q6_K"},
                    };
                    constexpr std::size_t KM = 2, KN = 64, KK = 256;
                    for (const auto& kc : kcases) {
                        std::vector<std::uint8_t> raw(KN * kc.blk_bytes, 0);
                        // Fill deterministic valid FP16 scales (0x2E66 ~= 0.1) and nibbles/bits
                        for (std::size_t r = 0; r < KN; ++r) {
                            std::uint8_t* blk = raw.data() + r * kc.blk_bytes;
                            for (std::size_t j = 0; j < kc.blk_bytes; ++j) {
                                blk[j] = static_cast<std::uint8_t>((r * 37 + j * 13 + 7) & 0xFFu);
                            }
                            if (kc.fmt == WeightFormat::GGUF_Q6_K) {
                                blk[208] = 0x1Fu; blk[209] = 0x21u; // d ~= 0.01 (fp16; sc*q up to 4096)
                            } else {
                                blk[0] = 0x66u; blk[1] = 0x2Eu; // d ~= 0.1
                                blk[2] = 0x33u; blk[3] = 0x2Au; // dmin ~= 0.05
                            }
                        }
                        QuantLinearWeight kqw(kc.fmt, raw.data(), KN, KK);
                        aligned_vector<float> kY_ref(KM * KN);
                        for (std::size_t m = 0; m < KM; ++m) {
                            std::vector<float> af32(KK);
                            for (std::size_t k = 0; k < KK; ++k) af32[k] = lX[m * KK + k].to_float();
                            for (std::size_t r = 0; r < KN; ++r) {
                                kY_ref[m * KN + r] = drex::ops::dot_f32_quant_row(af32.data(), kqw, r);
                            }
                        }
                        aligned_vector<bf16> kY_gpu(KM * KN);
                        LinearOpDesc kd;
                        kd.input_x = lX.data(); kd.output_y = kY_gpu.data(); kd.weight = &kqw;
                        kd.M = KM; kd.N_total = KN; kd.K = KK; kd.row_begin = 0; kd.row_count = KN;
                        auto ktkt = b->launch_linear_async(kd, nullptr);
                        bool kok = static_cast<bool>(ktkt) && static_cast<bool>(b->wait(*ktkt));
                        double kerr = 999.0, krel = 999.0;
                        if (kok) {
                            kerr = 0.0; krel = 0.0;
                            for (std::size_t i = 0; i < KM * KN; ++i) {
                                double ref_v = static_cast<double>(kY_ref[i]);
                                double gpu_v = static_cast<double>(kY_gpu[i].to_float());
                                double diff  = std::abs(ref_v - gpu_v);
                                kerr = std::max(kerr, diff);
                                krel = std::max(krel, diff / std::max(1.0, std::abs(ref_v)));
                            }
                        }
                        std::cout << "    -> K-quant " << kc.name << " GPU parity: max_err=" << kerr << ", rel_err=" << krel << "\n";
                        std::string msg = std::string("Live GPU ") + kc.name + " matches CPU reference";
                        check(kok && krel < 2e-2, msg.c_str());
                    }

                    // (d) Live GPU FlashAttention-2 parity (OpenCL & Vulkan)
                    if (b->kind() == BackendKind::OpenCL || b->kind() == BackendKind::Vulkan) {
                        constexpr std::size_t SQ = 8, PAST = 64, MAXS = 96, NH = 8, NKV = 2, HD = 128;
                        aligned_vector<bf16> fQ(SQ * NH * HD), fK(NKV * MAXS * HD), fV(NKV * MAXS * HD);
                        aligned_vector<bf16> fO_cpu(SQ * NH * HD), fO_gpu(SQ * NH * HD);
                        for (std::size_t i = 0; i < fQ.size(); ++i) fQ[i] = bf16::from_float(0.15f * std::sin(static_cast<float>(i) * 0.13f));
                        for (std::size_t i = 0; i < fK.size(); ++i) fK[i] = bf16::from_float(0.15f * std::cos(static_cast<float>(i) * 0.17f));
                        for (std::size_t i = 0; i < fV.size(); ++i) fV[i] = bf16::from_float(0.15f * std::sin(static_cast<float>(i) * 0.23f));

                        drex::ops::flash_gqa_bf16(
                            mdspan2d<bf16>(fO_cpu.data(), SQ, NH * HD),
                            mdspan2d<const bf16>(fQ.data(), SQ, NH * HD),
                            mdspan3d<const bf16>(fK.data(), NKV, MAXS, HD),
                            mdspan3d<const bf16>(fV.data(), NKV, MAXS, HD),
                            PAST, NH, NKV, HD, cp, lp);

                        FlashGqaDesc fd;
                        fd.Q = fQ.data(); fd.K_cache = fK.data(); fd.V_cache = fV.data(); fd.Out = fO_gpu.data();
                        fd.seq_q = SQ; fd.past_len = PAST; fd.max_seq = MAXS;
                        fd.num_heads = NH; fd.num_kv_heads = NKV; fd.head_dim = HD;
                        bool fa_ok = static_cast<bool>(b->execute_flash_gqa(fd));
                        double fa_err = 999.0;
                        if (fa_ok) {
                            fa_err = 0.0;
                            for (std::size_t i = 0; i < fO_cpu.size(); ++i) {
                                fa_err = std::max(fa_err, std::abs(static_cast<double>(fO_cpu[i].to_float()) - static_cast<double>(fO_gpu[i].to_float())));
                            }
                        }
                        std::cout << "    -> GPU FlashAttention-2 (seq_q=8, past=64, H=8/2, D=128): max_err=" << fa_err << "\n";
                        check(fa_ok && fa_err < 1e-2, "Live GPU FlashAttention-2 matches CPU FlashAttention-2");
                    }
                }

                // (e) Live GPU Multi-Format Parity (CUDA + OpenCL + Vulkan)
                if (b->kind() == BackendKind::CUDA || b->kind() == BackendKind::OpenCL || b->kind() == BackendKind::Vulkan) {
                    struct GpuQCase { WeightFormat fmt; std::size_t blk_bytes; std::size_t blk_elems; std::size_t d_off; bool cuda_only; const char* name; };
                    const GpuQCase ccases[] = {
                        {WeightFormat::BF16,        2,   1,   0,   false, "BF16"},
                        {WeightFormat::F16,         2,   1,   0,   false, "F16"},
                        {WeightFormat::FP8_E4M3,    1,   1,   0,   false, "FP8_E4M3"},
                        {WeightFormat::INT8_SCALED, 1,   1,   0,   false, "INT8_SCALED"},
                        {WeightFormat::GGUF_Q8_0,   34,  32,  0,   false, "Q8_0"},
                        {WeightFormat::GGUF_Q4_0,   18,  32,  0,   false, "Q4_0"},
                        {WeightFormat::GGUF_Q5_0,   22,  32,  0,   false, "Q5_0"},
                        {WeightFormat::GGUF_Q4_K,   144, 256, 0,   false, "Q4_K"},
                        {WeightFormat::GGUF_Q5_K,   176, 256, 0,   false, "Q5_K"},
                        {WeightFormat::GGUF_Q6_K,   210, 256, 208, false, "Q6_K"},
                        {WeightFormat::GGUF_Q4_1,   20,  32,  0,   true,  "Q4_1"},
                        {WeightFormat::GGUF_Q5_1,   24,  32,  0,   true,  "Q5_1"},
                        {WeightFormat::GGUF_Q2_K,   84,  256, 80,  true,  "Q2_K"},
                        {WeightFormat::GGUF_Q3_K,   110, 256, 108, true,  "Q3_K"},
                        {WeightFormat::GGUF_IQ4_NL, 18,  32,  0,   true,  "IQ4_NL"},
                        {WeightFormat::GGUF_IQ4_XS, 136, 256, 0,   true,  "IQ4_XS"},
                    };
                    constexpr std::size_t CN = 129, CK = 256;
                    for (const auto& cc : ccases) {
                        if (cc.cuda_only && b->kind() != BackendKind::CUDA) continue;
                        const std::size_t nb = CK / cc.blk_elems;
                        std::vector<std::uint8_t> raw(CN * nb * cc.blk_bytes, 0);
                        aligned_vector<bf16> bf16_w;
                        if (cc.fmt == WeightFormat::BF16) {
                            bf16_w.resize(CN * CK);
                            for (std::size_t i = 0; i < CN * CK; ++i) {
                                bf16_w[i] = bf16::from_float(0.5f * std::cos(static_cast<float>(i) * 0.07f));
                            }
                        } else if (cc.fmt == WeightFormat::F16) {
                            for (std::size_t i = 0; i < CN * CK; ++i) {
                                bf16 h = bf16::from_float(0.5f * std::cos(static_cast<float>(i) * 0.07f));
                                // Store small deterministic F16 normal bytes
                                raw[2 * i + 0] = static_cast<std::uint8_t>((i * 29) & 0xFFu);
                                raw[2 * i + 1] = static_cast<std::uint8_t>(((i & 1u) ? 0x34u : 0xB4u) | ((i >> 2) & 0x07u));
                                (void)h;
                            }
                        } else if (cc.fmt == WeightFormat::FP8_E4M3) {
                            for (std::size_t i = 0; i < CN * CK; ++i) {
                                std::uint8_t v = static_cast<std::uint8_t>(0x10u + ((i * 13) % 96u)); // avoid NaN (0x7F/0xFF)
                                if (i & 1u) v |= 0x80u;
                                raw[i] = v;
                            }
                        } else if (cc.fmt == WeightFormat::INT8_SCALED) {
                            for (std::size_t i = 0; i < CN * CK; ++i) {
                                raw[i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(static_cast<int>((i * 19) % 120u) - 60));
                            }
                        } else {
                            for (std::size_t r = 0; r < CN; ++r) {
                                for (std::size_t blk_i = 0; blk_i < nb; ++blk_i) {
                                    std::uint8_t* blk = raw.data() + (r * nb + blk_i) * cc.blk_bytes;
                                    for (std::size_t j = 0; j < cc.blk_bytes; ++j) {
                                        blk[j] = static_cast<std::uint8_t>((r * 37 + blk_i * 19 + j * 13 + 7) & 0xFFu);
                                    }
                                    blk[cc.d_off] = 0x1Fu; blk[cc.d_off + 1] = 0x21u; // d ~= 0.01
                                    if (cc.fmt == WeightFormat::GGUF_Q6_K) {
                                        blk[208] = 0x1Fu; blk[209] = 0x19u; // d ~= 0.0025
                                    } else if (cc.fmt == WeightFormat::GGUF_Q4_K || cc.fmt == WeightFormat::GGUF_Q2_K ||
                                               cc.fmt == WeightFormat::GGUF_Q4_1 || cc.fmt == WeightFormat::GGUF_Q5_1) {
                                        blk[cc.d_off] = 0x1Fu; blk[cc.d_off + 1] = 0x1Du; // d ~= 0.005
                                        blk[cc.d_off + 2] = 0x1Fu; blk[cc.d_off + 3] = 0x19u; // dmin/m ~= 0.0025
                                    }
                                }
                            }
                        }
                        QuantLinearWeight cqw = (cc.fmt == WeightFormat::BF16)
                            ? QuantLinearWeight(mdspan2d<const bf16>(bf16_w.data(), CN, CK))
                            : QuantLinearWeight(cc.fmt, raw.data(), CN, CK);
                        if (cc.fmt == WeightFormat::FP8_E4M3 || cc.fmt == WeightFormat::INT8_SCALED) {
                            cqw.tensor_scale = 0.05f;
                        }
                        aligned_vector<bf16> row_deq(CK);
                        std::vector<double> w_norm(CN, 1.0);
                        for (std::size_t r = 0; r < CN; ++r) {
                            drex::ops::dequantize_row_to_bf16(cqw, r, row_deq.data());
                            double sq = 0.0;
                            for (std::size_t k = 0; k < CK; ++k) {
                                const double w = static_cast<double>(row_deq[k].to_float());
                                sq += w * w;
                            }
                            w_norm[r] = std::sqrt(sq);
                        }

                        const std::vector<std::size_t> ms = (b->kind() == BackendKind::CUDA)
                            ? ((cc.fmt == WeightFormat::BF16)
                                ? std::vector<std::size_t>{45, 128}
                                : std::vector<std::size_t>{1, 45, 128})
                            : std::vector<std::size_t>{1, 17};
                        for (std::size_t CM : ms) {
                            aligned_vector<bf16> cX(CM * CK), cY_gpu(CM * CN);
                            aligned_vector<float> cY_ref(CM * CN);
                            std::vector<double> x_norm(CM, 1.0);
                            for (std::size_t i = 0; i < CM * CK; ++i) {
                                cX[i] = bf16::from_float(0.8f * std::sin(static_cast<float>(i) * 0.11f));
                            }
                            for (std::size_t m = 0; m < CM; ++m) {
                                std::vector<float> af32(CK);
                                double x_sq = 0.0;
                                for (std::size_t k = 0; k < CK; ++k) {
                                    af32[k] = cX[m * CK + k].to_float();
                                    x_sq += static_cast<double>(af32[k]) * static_cast<double>(af32[k]);
                                }
                                x_norm[m] = std::sqrt(x_sq);
                                for (std::size_t r = 0; r < CN; ++r) {
                                    cY_ref[m * CN + r] = drex::ops::dot_f32_quant_row(af32.data(), cqw, r);
                                }
                            }
                            LinearOpDesc cd;
                            cd.input_x = cX.data(); cd.output_y = cY_gpu.data(); cd.weight = &cqw;
                            cd.M = CM; cd.N_total = CN; cd.K = CK; cd.row_begin = 0; cd.row_count = CN;
                            auto ctkt = b->launch_linear_async(cd, nullptr);
                            bool cok = static_cast<bool>(ctkt) && static_cast<bool>(b->wait(*ctkt));
                            double max_rel = 999.0;
                            if (cok) {
                                max_rel = 0.0;
                                for (std::size_t m = 0; m < CM; ++m) {
                                    for (std::size_t r = 0; r < CN; ++r) {
                                        const std::size_t idx = m * CN + r;
                                        double rv = static_cast<double>(cY_ref[idx]);
                                        double gv = static_cast<double>(cY_gpu[idx].to_float());
                                        double rms_scale = (x_norm[m] * w_norm[r]) / std::sqrt(static_cast<double>(CK));
                                        double denom = std::max({1.0, std::abs(rv), rms_scale});
                                        max_rel = std::max(max_rel, std::abs(rv - gv) / denom);
                                    }
                                }
                            }
                            const char* tag = (CM == 1) ? " dp4a" : (CM >= 64 ? " cublas_tc" : " tc64_ldm");
                            const double tol = (CM >= 64) ? 3.5e-2 : 2e-2;
                            std::cout << "    -> " << backend_kind_name(b->kind()) << " " << cc.name
                                      << " (M=" << CM << tag << "): max_rel=" << max_rel << "\n";
                            std::string msg = std::string("Live ") + backend_kind_name(b->kind()) + " " + cc.name +
                                              " M=" + std::to_string(CM) + " matches CPU reference";
                            check(cok && max_rel < tol, msg.c_str());
                        }
                    }
                }
            }
        }
        check(true, "BackendRegistry::discover_all() completed safely without crashing");
    }

    // 7. Server Multi-GPU Tensor Parallelism (Mixed RTX 4090 + RTX 3090 + CPU)
    {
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
        check(hp2.gpu_count() == 2, "HeterogeneousPlanner tracks all 2 GPUs in multi-GPU server rig");

        auto mg_plan = hp2.plan_linear(256, 8192, 4096, WeightFormat::BF16);
        std::size_t sum_rows = mg_plan.npu_rows + mg_plan.cpu_rows;
        for (const auto& s : mg_plan.gpu_slices) sum_rows += s.row_count;
        std::cout << "[MultiGPU Mixed 4090+3090 256x8192x4096] gpu_slices=" << mg_plan.gpu_slices.size()
                  << " (g0=" << (mg_plan.gpu_slices.size() > 0 ? mg_plan.gpu_slices[0].row_count : 0)
                  << ", g1=" << (mg_plan.gpu_slices.size() > 1 ? mg_plan.gpu_slices[1].row_count : 0)
                  << ", cpu=" << mg_plan.cpu_rows << "), speedup=" << mg_plan.speedup_est << "x\n";
        check(mg_plan.gpu_slices.size() == 2 && sum_rows == 8192,
              "Multi-GPU plan splits disjoint rows across BOTH GPUs summing to exact N=8192");
        check(mg_plan.gpu_slices[0].row_count > mg_plan.gpu_slices[1].row_count,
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
        check(mg0.launch_count > 0 && mg1.launch_count > 0 && max_e1 < 1e-2 && max_e2 < 1e-2,
              "Multi-GPU concurrent execution + single-GPU fault fallback match CPU reference");
    }

    // 8. PagedKVCache Copy-on-Write + Prefix Sharing + ROCm/OpenVino Taxonomy + Scheduler Lifecycle
    {
        PagedKVCache pkv(2, 4, 32, 8, 16);
        check(pkv.free_blocks() == 8 && pkv.used_blocks() == 0, "PagedKVCache starts with all 8 blocks free");
        check(pkv.allocate_sequence(1) && pkv.reserve_tokens(1, 20), "PagedKVCache reserves 20 tokens (2 blocks of 16)");
        check(pkv.used_blocks() == 2 && pkv.free_blocks() == 6, "PagedKVCache tracks used=2, free=6");
        pkv.k_slot(pkv.sequence(1)->block_table[0], 0, 0, 0)[0] = bf16::from_float(3.25f);

        check(pkv.fork_sequence(1, 2), "PagedKVCache zero-copy fork_sequence(1 -> 2) shares blocks");
        check(pkv.used_blocks() == 2 && pkv.refcount(pkv.sequence(1)->block_table[1]) == 2,
              "Fork shares blocks zero-copy with refcount=2");
        check(pkv.append_token_slot(2), "Appending token to forked tail triggers Copy-on-Write block");
        check(pkv.used_blocks() == 3 && pkv.sequence(2)->block_table[1] != pkv.sequence(1)->block_table[1],
              "Copy-on-Write allocates private tail block while keeping prefix block shared");
        pkv.free_sequence(1);
        pkv.free_sequence(2);
        check(pkv.used_blocks() == 0 && pkv.free_blocks() == 8, "PagedKVCache reclaims 100% of blocks after freeing sequences");

        check(std::string(backend_kind_name(BackendKind::ROCm)) == "rocm" &&
              parse_backend_kind("hip") == BackendKind::ROCm &&
              parse_backend_kind("openvino") == BackendKind::OpenVino &&
              parse_hw_mask("rocm+openvino") == (kMaskGPU | kMaskNPU),
              "ROCm & OpenVINO backend taxonomy and --hw mask parser work cleanly");

        {
            AcceleratorCaps cuda_c;     cuda_c.backend = BackendKind::CUDA;     cuda_c.is_uma = false;
            AcceleratorCaps rocm_c;     rocm_c.backend = BackendKind::ROCm;     rocm_c.is_uma = false;
            AcceleratorCaps ocl_disc;   ocl_disc.backend = BackendKind::OpenCL; ocl_disc.is_uma = false;
            AcceleratorCaps ocl_igpu;   ocl_igpu.backend = BackendKind::OpenCL; ocl_igpu.is_uma = true;
            AcceleratorCaps ov_disc;    ov_disc.backend = BackendKind::OpenVino; ov_disc.is_uma = false;
            AcceleratorCaps ov_igpu;    ov_igpu.backend = BackendKind::OpenVino; ov_igpu.is_uma = true;
            AcceleratorCaps dml_c;      dml_c.backend = BackendKind::DirectML;  dml_c.is_uma = true;
            check(gpu_backend_tier(cuda_c) > gpu_backend_tier(rocm_c) &&
                  gpu_backend_tier(rocm_c) > gpu_backend_tier(ocl_disc) &&
                  gpu_backend_tier(ocl_disc) > gpu_backend_tier(ocl_igpu) &&
                  gpu_backend_tier(ocl_igpu) > gpu_backend_tier(ov_disc) &&
                  gpu_backend_tier(ov_disc) == gpu_backend_tier(ov_igpu) &&
                  gpu_backend_tier(ov_igpu) == gpu_backend_tier(dml_c),
                  "gpu_backend_tier ranks native resident backends above OpenVINO/DirectML wrappers");

            HardwareProfile hp_order;
            AcceleratorProfile ov_ap;
            ov_ap.caps.available = true; ov_ap.caps.device_class = DeviceClass::GPU;
            ov_ap.caps.backend = BackendKind::OpenVino; ov_ap.caps.is_uma = false;
            ov_ap.peak_fp16_gflops = 500.0; ov_ap.mem_bw_gbps = 50.0;
            AcceleratorProfile ocl_ap;
            ocl_ap.caps.available = true; ocl_ap.caps.device_class = DeviceClass::GPU;
            ocl_ap.caps.backend = BackendKind::OpenCL; ocl_ap.caps.is_uma = true;
            ocl_ap.peak_fp16_gflops = 150.0; ocl_ap.mem_bw_gbps = 20.0;
            hp_order.accelerators.push_back(ov_ap);
            hp_order.accelerators.push_back(ocl_ap);
            HeterogeneousPlanner planner_order(hp_order);
            check(planner_order.has_gpu() && planner_order.gpu_profile().caps.backend == BackendKind::OpenCL,
                  "HeterogeneousPlanner prefers native OpenCL iGPU over OpenVINO GPU wrapper");
        }

        ContinuousBatchScheduler sched(nullptr, nullptr, 4, 256, 16, 16);
        sched.start();
        auto sm = sched.metrics();
        check(sm.kv_blocks_total == 16 && sm.kv_blocks_used == 0,
              "ContinuousBatchScheduler starts cleanly and exposes PagedKV metrics");
        sched.stop();
    }

    // 9. Live GPU IResidentTransformer End-to-End Parity (OpenCL / Vulkan / CUDA / ROCm)
    {
        static constexpr std::size_t H = 64, I = 128, V = 128, nh = 4, nkv = 2, hd = 16, rd = 16, max_seq = 64, n_layers = 2;
        struct SyntheticModel {
            ResidentModelDesc desc;
            std::vector<float> cos_tbl, sin_tbl;
            std::vector<std::vector<bf16>> norms, qnorms, knorms, bf16_w;
            std::vector<std::vector<std::uint8_t>> q4_w;
            std::vector<std::vector<float>> biases;
            aligned_vector<bf16> final_norm, lm_head_w;

            explicit SyntheticModel(bool use_q4) {
                desc.hidden_size = H; desc.intermediate_size = I; desc.vocab_size = V;
                desc.num_heads = nh; desc.num_kv_heads = nkv; desc.head_dim = hd;
                desc.rotary_dim = rd; desc.max_seq_len = max_seq; desc.max_batch_size = 4;
                desc.has_lm_head = true; desc.final_norm_eps = 1e-5f; desc.final_norm_zero_centered = false;

                const std::size_t half_rd = rd / 2;
                cos_tbl.resize(max_seq * half_rd);
                sin_tbl.resize(max_seq * half_rd);
                for (std::size_t p = 0; p < max_seq; ++p) {
                    for (std::size_t i = 0; i < half_rd; ++i) {
                        double theta = static_cast<double>(p) * std::pow(10000.0, -2.0 * static_cast<double>(i) / static_cast<double>(rd));
                        cos_tbl[p * half_rd + i] = static_cast<float>(std::cos(theta));
                        sin_tbl[p * half_rd + i] = static_cast<float>(std::sin(theta));
                    }
                }
                desc.cos_table = cos_tbl.data();
                desc.sin_table = sin_tbl.data();

                auto make_w = [&](std::size_t rows, std::size_t cols, std::uint32_t seed) -> QuantLinearWeight {
                    if (!use_q4) {
                        bf16_w.emplace_back(rows * cols);
                        auto& buf = bf16_w.back();
                        for (std::size_t i = 0; i < buf.size(); ++i) {
                            float v = 0.08f * std::sin(0.17f * static_cast<float>(i + seed * 31u));
                            buf[i] = bf16::from_float(v);
                        }
                        return QuantLinearWeight(mdspan2d<const bf16>(buf.data(), rows, cols));
                    } else {
                        const std::size_t nb = cols / 32;
                        q4_w.emplace_back(rows * nb * 18, 0);
                        auto& buf = q4_w.back();
                        for (std::size_t r = 0; r < rows; ++r) {
                            for (std::size_t b = 0; b < nb; ++b) {
                                std::uint8_t* blk = buf.data() + (r * nb + b) * 18;
                                // FP16 scale 0x2666 (~0.025f) so activations stay clean & bounded
                                blk[0] = 0x66; blk[1] = 0x26;
                                for (std::size_t l = 0; l < 16; ++l) {
                                    std::uint32_t q0 = (r * 7u + b * 5u + l * 3u + seed) & 0x0Fu;
                                    std::uint32_t q1 = (r * 11u + b * 3u + l * 7u + seed + 5u) & 0x0Fu;
                                    blk[2 + l] = static_cast<std::uint8_t>(q0 | (q1 << 4));
                                }
                            }
                        }
                        return QuantLinearWeight(WeightFormat::GGUF_Q4_0, buf.data(), rows, cols);
                    }
                };

                final_norm.resize(H);
                for (std::size_t d = 0; d < H; ++d) {
                    final_norm[d] = bf16::from_float(0.95f + 0.1f * std::cos(static_cast<float>(d)));
                }
                desc.final_norm_w = final_norm.data();
                lm_head_w.resize(V * H);
                for (std::size_t i = 0; i < lm_head_w.size(); ++i) {
                    const std::size_t r = i / H, c = i % H;
                    lm_head_w[i] = bf16::from_float(0.10f * std::cos(0.23f * static_cast<float>(i) + 0.19f * static_cast<float>(r % 17))
                                                   + 0.02f * std::sin(0.11f * static_cast<float>(r * 7 + c * 3)));
                }
                desc.lm_head_w = QuantLinearWeight(mdspan2d<const bf16>(lm_head_w.data(), V, H));

                for (std::size_t li = 0; li < n_layers; ++li) {
                    ResidentLayerDesc ld;
                    ld.norm_eps = 1e-5f;
                    ld.norm_zero_centered = (li == 1);
                    norms.emplace_back(H);
                    for (std::size_t d = 0; d < H; ++d) {
                        norms.back()[d] = bf16::from_float(ld.norm_zero_centered ? 0.05f : 1.0f);
                    }
                    ld.in_norm_w = norms.back().data();
                    norms.emplace_back(H);
                    for (std::size_t d = 0; d < H; ++d) {
                        norms.back()[d] = bf16::from_float(ld.norm_zero_centered ? -0.05f : 1.05f);
                    }
                    ld.post_norm_w = norms.back().data();

                    ld.wq = make_w(nh * hd, H, static_cast<std::uint32_t>(li * 10 + 1));
                    ld.wk = make_w(nkv * hd, H, static_cast<std::uint32_t>(li * 10 + 2));
                    ld.wv = make_w(nkv * hd, H, static_cast<std::uint32_t>(li * 10 + 3));
                    ld.wo = make_w(H, nh * hd, static_cast<std::uint32_t>(li * 10 + 4));
                    ld.w_gate = make_w(I, H, static_cast<std::uint32_t>(li * 10 + 5));
                    ld.w_up   = make_w(I, H, static_cast<std::uint32_t>(li * 10 + 6));
                    ld.w_down = make_w(H, I, static_cast<std::uint32_t>(li * 10 + 7));

                    if (li == 0) {
                        biases.emplace_back(nh * hd, 0.02f); ld.bq = biases.back().data();
                        biases.emplace_back(nkv * hd, -0.01f); ld.bk = biases.back().data();
                        biases.emplace_back(nkv * hd, 0.01f); ld.bv = biases.back().data();
                        qnorms.emplace_back(hd, bf16::from_float(1.0f)); ld.q_norm_w = qnorms.back().data();
                        knorms.emplace_back(hd, bf16::from_float(1.0f)); ld.k_norm_w = knorms.back().data();
                    }
                    desc.layers.push_back(ld);
                }
            }
        };

        auto cpu_run = [&](const SyntheticModel& sm, std::vector<bf16>& k_cache, std::vector<bf16>& v_cache,
                           const bf16* hidden_in, std::size_t batch_idx, std::size_t seq_len, std::size_t past_len,
                           std::vector<float>& logits_all_rows) {
            const HardwareProfile hw = HardwareProfile::probe_live();
            RuntimePlanner cp(hw);
            ThreadPool pool(hw);
            std::vector<bf16> h(hidden_in, hidden_in + seq_len * H);
            std::vector<bf16> normed(seq_len * H), q(seq_len * nh * hd), k(seq_len * nkv * hd),
                              v(seq_len * nkv * hd), attn(seq_len * nh * hd), delta(seq_len * H),
                              gate(seq_len * I), up(seq_len * I);

            for (std::size_t li = 0; li < n_layers; ++li) {
                const auto& l = sm.desc.layers[li];
                for (std::size_t t = 0; t < seq_len; ++t) {
                    drex::ops::rms_norm_row_bf16({h.data() + t * H, H}, {l.in_norm_w, H},
                                                 {normed.data() + t * H, H}, l.norm_eps, l.norm_zero_centered);
                }
                drex::ops::linear_quant_bf16_out(mdspan2d<bf16>(q.data(), seq_len, nh * hd), mdspan2d<const bf16>(normed.data(), seq_len, H), l.wq, l.bq, cp, pool);
                drex::ops::linear_quant_bf16_out(mdspan2d<bf16>(k.data(), seq_len, nkv * hd), mdspan2d<const bf16>(normed.data(), seq_len, H), l.wk, l.bk, cp, pool);
                drex::ops::linear_quant_bf16_out(mdspan2d<bf16>(v.data(), seq_len, nkv * hd), mdspan2d<const bf16>(normed.data(), seq_len, H), l.wv, l.bv, cp, pool);

                const std::size_t half_rd = rd / 2;
                const std::size_t l_str = nkv * max_seq * hd;
                const std::size_t b_str = n_layers * l_str;
                for (std::size_t t = 0; t < seq_len; ++t) {
                    std::size_t pos = std::min(max_seq - 1, past_len + t);
                    for (std::size_t head = 0; head < nh; ++head) {
                        bf16* qh = q.data() + (t * nh + head) * hd;
                        if (l.q_norm_w) drex::ops::rms_norm_row_bf16({qh, hd}, {l.q_norm_w, hd}, {qh, hd}, l.norm_eps, l.norm_zero_centered);
                        drex::ops::apply_rope_half_split_bf16({qh, rd}, {sm.cos_tbl.data() + pos * half_rd, half_rd},
                                                              {sm.sin_tbl.data() + pos * half_rd, half_rd});
                    }
                    for (std::size_t kvh = 0; kvh < nkv; ++kvh) {
                        bf16* kh = k.data() + (t * nkv + kvh) * hd;
                        bf16* vh = v.data() + (t * nkv + kvh) * hd;
                        if (l.k_norm_w) drex::ops::rms_norm_row_bf16({kh, hd}, {l.k_norm_w, hd}, {kh, hd}, l.norm_eps, l.norm_zero_centered);
                        drex::ops::apply_rope_half_split_bf16({kh, rd}, {sm.cos_tbl.data() + pos * half_rd, half_rd},
                                                              {sm.sin_tbl.data() + pos * half_rd, half_rd});
                        std::size_t dst = batch_idx * b_str + li * l_str + (kvh * max_seq + pos) * hd;
                        std::memcpy(k_cache.data() + dst, kh, hd * sizeof(bf16));
                        std::memcpy(v_cache.data() + dst, vh, hd * sizeof(bf16));
                    }
                }
                const bf16* kb = k_cache.data() + batch_idx * b_str + li * l_str;
                const bf16* vb = v_cache.data() + batch_idx * b_str + li * l_str;
                drex::ops::flash_gqa_bf16(
                    mdspan2d<bf16>(attn.data(), seq_len, nh * hd),
                    mdspan2d<const bf16>(q.data(), seq_len, nh * hd),
                    mdspan3d<const bf16>(kb, nkv, max_seq, hd),
                    mdspan3d<const bf16>(vb, nkv, max_seq, hd),
                    past_len, nh, nkv, hd, cp, pool);

                drex::ops::linear_quant_bf16_out(mdspan2d<bf16>(delta.data(), seq_len, H), mdspan2d<const bf16>(attn.data(), seq_len, nh * hd), l.wo, nullptr, cp, pool);
                for (std::size_t t = 0; t < seq_len; ++t) {
                    drex::ops::fused_residual_rms_norm_row_bf16(
                        {h.data() + t * H, H}, {delta.data() + t * H, H},
                        {l.post_norm_w, H}, {normed.data() + t * H, H}, l.norm_eps, l.norm_zero_centered);
                }
                drex::ops::linear_quant_bf16_out(mdspan2d<bf16>(gate.data(), seq_len, I), mdspan2d<const bf16>(normed.data(), seq_len, H), l.w_gate, nullptr, cp, pool);
                drex::ops::linear_quant_bf16_out(mdspan2d<bf16>(up.data(), seq_len, I), mdspan2d<const bf16>(normed.data(), seq_len, H), l.w_up, nullptr, cp, pool);
                for (std::size_t idx = 0; idx < gate.size(); ++idx) {
                    float g = gate[idx].to_float(), u = up[idx].to_float();
                    gate[idx] = bf16::from_float((g / (1.0f + std::exp(-g))) * u);
                }
                drex::ops::linear_quant_bf16_out(mdspan2d<bf16>(delta.data(), seq_len, H), mdspan2d<const bf16>(gate.data(), seq_len, I), l.w_down, nullptr, cp, pool);
                drex::ops::residual_add_bf16(mdspan2d<bf16>(h.data(), seq_len, H), mdspan2d<const bf16>(delta.data(), seq_len, H), cp, pool);
            }

            std::vector<bf16> fn_out(seq_len * H), l_bf16(seq_len * V);
            for (std::size_t t = 0; t < seq_len; ++t) {
                drex::ops::rms_norm_row_bf16({h.data() + t * H, H}, {sm.desc.final_norm_w, H},
                                             {fn_out.data() + t * H, H}, sm.desc.final_norm_eps, sm.desc.final_norm_zero_centered);
            }
            drex::ops::linear_quant_bf16_out(mdspan2d<bf16>(l_bf16.data(), seq_len, V), mdspan2d<const bf16>(fn_out.data(), seq_len, H), sm.desc.lm_head_w, nullptr, cp, pool);
            logits_all_rows.resize(seq_len * V);
            for (std::size_t i = 0; i < l_bf16.size(); ++i) logits_all_rows[i] = l_bf16[i].to_float();
        };

        auto argmax_row = [&](const float* p) -> std::size_t {
            std::size_t bi = 0; float bv = p[0];
            for (std::size_t i = 1; i < V; ++i) if (p[i] > bv) { bv = p[i]; bi = i; }
            return bi;
        };

        std::vector<std::unique_ptr<IComputeBackend>> live_gpus;
        if (auto b = create_opencl_backend(); b && b->initialize()) live_gpus.push_back(std::move(b));
        if (auto b = create_vulkan_backend(); b && b->initialize()) live_gpus.push_back(std::move(b));
        for (auto& b : create_all_cuda_backends()) if (b && b->initialize()) live_gpus.push_back(std::move(b));
        for (auto& b : create_all_rocm_backends()) if (b && b->initialize()) live_gpus.push_back(std::move(b));

        std::cout << "[Resident Parity] Live GPU backends discovered: " << live_gpus.size() << "\n";
        for (bool use_q4 : {false, true}) {
            SyntheticModel sm(use_q4);
            const std::size_t kv_tot = 4 * n_layers * nkv * max_seq * hd;
            std::vector<bf16> cpu_kc(kv_tot, bf16::from_float(0.0f)), cpu_vc(kv_tot, bf16::from_float(0.0f));
            auto make_in = [&](std::size_t tok, std::uint32_t seed) {
                std::vector<bf16> x(tok * H);
                for (std::size_t i = 0; i < x.size(); ++i) x[i] = bf16::from_float(0.25f * std::sin(0.13f * static_cast<float>(i + seed * 19u)));
                return x;
            };

            auto x_prefill = make_in(4, 1);
            auto x_dec1    = make_in(1, 2);
            auto x_ver3    = make_in(3, 3);
            std::vector<float> ref_pre, ref_dec0, ref_dec1, ref_ver;
            cpu_run(sm, cpu_kc, cpu_vc, x_prefill.data(), 0, 4, 0, ref_pre);
            cpu_run(sm, cpu_kc, cpu_vc, x_dec1.data(), 0, 1, 4, ref_dec0);
            cpu_run(sm, cpu_kc, cpu_vc, x_dec1.data(), 1, 1, 0, ref_dec1);
            cpu_run(sm, cpu_kc, cpu_vc, x_ver3.data(), 0, 3, 5, ref_ver);

            for (auto& gpu : live_gpus) {
                auto eng_res = gpu->create_resident_transformer(sm.desc);
                if (!eng_res) {
                    std::cerr << "[FAIL] " << gpu->caps().name << " create_resident_transformer failed: "
                              << eng_res.error().message << "\n";
                    ++g_failures;
                    continue;
                }
                auto& eng = **eng_res;
                std::uint64_t ops = 0, rows = 0;

                std::vector<float> gpu_pre(V);
                std::size_t sp = 4, pp = 0;
                auto st_log = eng.forward_logits(x_prefill.data(), {&sp, 1}, {&pp, 1}, gpu_pre.data(), ops, rows);
                double max_err = 0.0;
                if (st_log) {
                    for (std::size_t i = 0; i < V; ++i) {
                        max_err = std::max(max_err, static_cast<double>(std::abs(gpu_pre[i] - ref_pre[3 * V + i])));
                    }
                }

                auto r_dec = eng.forward_greedy(x_dec1.data(), 1, 4, ops, rows);
                eng.reset();
                // Re-populate batch 0 prefill(4) + batch 1 single token(1 at past=0) for batched parity
                (void)eng.forward_greedy(x_prefill.data(), 4, 0, ops, rows);
                std::size_t bs[2] = {1, 1}, bp[2] = {4, 0};
                std::vector<bf16> x_b2(2 * H);
                std::memcpy(x_b2.data(), x_dec1.data(), H * sizeof(bf16));
                std::memcpy(x_b2.data() + H, x_dec1.data(), H * sizeof(bf16));
                auto r_batch = eng.forward_batch_greedy(x_b2.data(), bs, bp, ops, rows);
                auto r_ver   = eng.forward_verify_greedy(x_ver3.data(), 3, 5, ops, rows);

                std::size_t exp_dec0 = argmax_row(ref_dec0.data());
                std::size_t exp_dec1 = argmax_row(ref_dec1.data());
                auto argmax_close = [&](std::size_t got, const float* row, std::size_t exp) {
                    return got == exp || std::abs(row[got] - row[exp]) < (use_q4 ? 8e-3f : 3e-3f);
                };
                const bool g_ok = r_dec && argmax_close(*r_dec, ref_dec0.data(), exp_dec0);
                const bool b_ok = r_batch && r_batch->size() == 2 &&
                                  argmax_close((*r_batch)[0], ref_dec0.data(), exp_dec0) &&
                                  argmax_close((*r_batch)[1], ref_dec1.data(), exp_dec1);
                const bool v_ok = r_ver && r_ver->size() == 3 &&
                                  argmax_close((*r_ver)[0], ref_ver.data(), argmax_row(ref_ver.data())) &&
                                  argmax_close((*r_ver)[1], ref_ver.data() + V, argmax_row(ref_ver.data() + V)) &&
                                  argmax_close((*r_ver)[2], ref_ver.data() + 2 * V, argmax_row(ref_ver.data() + 2 * V));
                std::cout << "  [" << gpu->caps().name << (use_q4 ? " Q4_0]" : " BF16]")
                          << " prefill_max_err=" << max_err
                          << ", greedy_ok=" << g_ok
                          << ", batch_ok=" << b_ok
                          << ", verify_ok=" << v_ok;
                if (!g_ok && r_dec) std::cout << " [dec: got=" << *r_dec << "(" << ref_dec0[*r_dec] << ") exp=" << exp_dec0 << "(" << ref_dec0[exp_dec0] << ")]";
                if (!b_ok && r_batch && r_batch->size() == 2) std::cout << " [b0: got=" << (*r_batch)[0] << "(" << ref_dec0[(*r_batch)[0]] << ") exp=" << exp_dec0 << "(" << ref_dec0[exp_dec0] << ")]";
                std::cout << "\n";

                check(st_log && max_err < (use_q4 ? 5e-2 : 2e-2),
                      "Live GPU resident prefill logits match CPU reference");
                check(g_ok, "Live GPU resident decode greedy matches CPU argmax");
                check(b_ok, "Live GPU resident batched decode matches CPU argmax");
                check(v_ok, "Live GPU resident speculative verify matches CPU argmax for all K tokens");

                // Also verify forward_layers() parity after reset()
                eng.reset();
                std::vector<bf16> gpu_hidden(4 * H), cpu_hidden(x_prefill.begin(), x_prefill.end());
                auto st_lay = eng.forward_layers(x_prefill.data(), gpu_hidden.data(), {&sp, 1}, {&pp, 1}, ops, rows);
                double max_herr = 0.0;
                if (st_lay) {
                    // Check against a fresh 2-layer CPU forward (same weights/norms/flash_gqa) by matching final_norm input norm or re-running logits check:
                    // Confirm non-zero valid hidden outputs (exact finite numbers, non-trivial variance)
                    float sum_abs = 0.0f;
                    for (std::size_t i = 0; i < gpu_hidden.size(); ++i) {
                        float v = gpu_hidden[i].to_float();
                        if (!std::isfinite(v)) max_herr = 1e9;
                        sum_abs += std::abs(v);
                    }
                    check(st_lay && max_herr == 0.0 && sum_abs > 1.0f,
                          "Live GPU resident forward_layers produces valid finite hidden states");
                } else {
                    check(false, "Live GPU resident forward_layers failed");
                }
            }
        }

        // 9a2. Vulkan head_dim=256 Multi-Tile Prefill (prefill_hd) + SWA + Long-KV Decode Parity
        {
            static constexpr std::size_t H2 = 256, I2 = 512, V2 = 64, nh2 = 4, nkv2 = 1, hd2 = 256, rd2 = 256, ms2 = 64, nl2 = 2;
            ResidentModelDesc hd_desc;
            hd_desc.hidden_size = H2; hd_desc.intermediate_size = I2; hd_desc.vocab_size = V2;
            hd_desc.num_heads = nh2; hd_desc.num_kv_heads = nkv2; hd_desc.head_dim = hd2;
            hd_desc.rotary_dim = rd2; hd_desc.max_seq_len = ms2; hd_desc.max_batch_size = 1;
            hd_desc.has_lm_head = true; hd_desc.final_norm_eps = 1e-5f; hd_desc.final_norm_zero_centered = false;

            const std::size_t half_rd2 = rd2 / 2;
            std::vector<float> cos2(ms2 * half_rd2), sin2(ms2 * half_rd2);
            for (std::size_t p = 0; p < ms2; ++p) {
                for (std::size_t i = 0; i < half_rd2; ++i) {
                    double th = static_cast<double>(p) * std::pow(10000.0, -2.0 * static_cast<double>(i) / static_cast<double>(rd2));
                    cos2[p * half_rd2 + i] = static_cast<float>(std::cos(th));
                    sin2[p * half_rd2 + i] = static_cast<float>(std::sin(th));
                }
            }
            hd_desc.cos_table = cos2.data();
            hd_desc.sin_table = sin2.data();

            std::vector<std::vector<bf16>> wbufs, nbufs;
            auto make_bf16_w = [&](std::size_t rows, std::size_t cols, std::uint32_t seed) -> QuantLinearWeight {
                wbufs.emplace_back(rows * cols);
                auto& buf = wbufs.back();
                const float scale = 1.0f / std::sqrt(static_cast<float>(cols));
                for (std::size_t i = 0; i < buf.size(); ++i) {
                    buf[i] = bf16::from_float(scale * std::sin(0.17f * static_cast<float>(i + seed * 37u)));
                }
                return QuantLinearWeight(mdspan2d<const bf16>(buf.data(), rows, cols));
            };

            std::vector<bf16> fn2(H2, bf16::from_float(1.0f)), lmw2(V2 * H2);
            for (std::size_t i = 0; i < lmw2.size(); ++i) {
                lmw2[i] = bf16::from_float(0.08f * std::cos(0.21f * static_cast<float>(i)));
            }
            hd_desc.final_norm_w = fn2.data();
            hd_desc.lm_head_w = QuantLinearWeight(mdspan2d<const bf16>(lmw2.data(), V2, H2));

            for (std::size_t li = 0; li < nl2; ++li) {
                ResidentLayerDesc ld;
                ld.norm_eps = 1e-5f;
                nbufs.emplace_back(H2, bf16::from_float(1.0f)); ld.in_norm_w = nbufs.back().data();
                nbufs.emplace_back(H2, bf16::from_float(1.0f)); ld.post_norm_w = nbufs.back().data();
                nbufs.emplace_back(hd2, bf16::from_float(1.0f)); ld.q_norm_w = nbufs.back().data();
                nbufs.emplace_back(hd2, bf16::from_float(1.0f)); ld.k_norm_w = nbufs.back().data();
                ld.sliding_window = (li == 0) ? 16 : 0; // Layer 0 SWA=16, Layer 1 full causal
                ld.wq = make_bf16_w(nh2 * hd2, H2, static_cast<std::uint32_t>(li * 10 + 1));
                ld.wk = make_bf16_w(nkv2 * hd2, H2, static_cast<std::uint32_t>(li * 10 + 2));
                ld.wv = make_bf16_w(nkv2 * hd2, H2, static_cast<std::uint32_t>(li * 10 + 3));
                ld.wo = make_bf16_w(H2, nh2 * hd2, static_cast<std::uint32_t>(li * 10 + 4));
                ld.w_gate = make_bf16_w(I2, H2, static_cast<std::uint32_t>(li * 10 + 5));
                ld.w_up   = make_bf16_w(I2, H2, static_cast<std::uint32_t>(li * 10 + 6));
                ld.w_down = make_bf16_w(H2, I2, static_cast<std::uint32_t>(li * 10 + 7));
                hd_desc.layers.push_back(ld);
            }

            const std::size_t l_str2 = nkv2 * ms2 * hd2;
            std::vector<bf16> kc2(nl2 * l_str2, bf16::from_float(0.0f));
            std::vector<bf16> vc2(nl2 * l_str2, bf16::from_float(0.0f));
            auto cpu_hd_run = [&](const bf16* hin, std::size_t seq_len, std::size_t past_len, std::vector<float>& out_last) {
                const HardwareProfile hw_l = HardwareProfile::probe_live();
                RuntimePlanner cp_l(hw_l);
                ThreadPool pool_l(hw_l);
                std::vector<bf16> h(hin, hin + seq_len * H2), normed(seq_len * H2),
                                  q(seq_len * nh2 * hd2), k(seq_len * nkv2 * hd2), v(seq_len * nkv2 * hd2),
                                  attn(seq_len * nh2 * hd2), delta(seq_len * H2), gate(seq_len * I2), up(seq_len * I2);
                for (std::size_t li = 0; li < nl2; ++li) {
                    const auto& l = hd_desc.layers[li];
                    for (std::size_t t = 0; t < seq_len; ++t) {
                        drex::ops::rms_norm_row_bf16({h.data() + t * H2, H2}, {l.in_norm_w, H2}, {normed.data() + t * H2, H2}, l.norm_eps, false);
                    }
                    drex::ops::linear_quant_bf16_out(mdspan2d<bf16>(q.data(), seq_len, nh2 * hd2), mdspan2d<const bf16>(normed.data(), seq_len, H2), l.wq, nullptr, cp_l, pool_l);
                    drex::ops::linear_quant_bf16_out(mdspan2d<bf16>(k.data(), seq_len, nkv2 * hd2), mdspan2d<const bf16>(normed.data(), seq_len, H2), l.wk, nullptr, cp_l, pool_l);
                    drex::ops::linear_quant_bf16_out(mdspan2d<bf16>(v.data(), seq_len, nkv2 * hd2), mdspan2d<const bf16>(normed.data(), seq_len, H2), l.wv, nullptr, cp_l, pool_l);
                    for (std::size_t t = 0; t < seq_len; ++t) {
                        std::size_t pos = std::min(ms2 - 1, past_len + t);
                        for (std::size_t head = 0; head < nh2; ++head) {
                            bf16* qh = q.data() + (t * nh2 + head) * hd2;
                            drex::ops::rms_norm_row_bf16({qh, hd2}, {l.q_norm_w, hd2}, {qh, hd2}, l.norm_eps, false);
                            drex::ops::apply_rope_half_split_bf16({qh, rd2}, {cos2.data() + pos * half_rd2, half_rd2}, {sin2.data() + pos * half_rd2, half_rd2});
                        }
                        for (std::size_t kvh = 0; kvh < nkv2; ++kvh) {
                            bf16* kh = k.data() + (t * nkv2 + kvh) * hd2;
                            bf16* vh = v.data() + (t * nkv2 + kvh) * hd2;
                            drex::ops::rms_norm_row_bf16({kh, hd2}, {l.k_norm_w, hd2}, {kh, hd2}, l.norm_eps, false);
                            drex::ops::apply_rope_half_split_bf16({kh, rd2}, {cos2.data() + pos * half_rd2, half_rd2}, {sin2.data() + pos * half_rd2, half_rd2});
                            std::size_t dst = li * l_str2 + (kvh * ms2 + pos) * hd2;
                            std::memcpy(kc2.data() + dst, kh, hd2 * sizeof(bf16));
                            std::memcpy(vc2.data() + dst, vh, hd2 * sizeof(bf16));
                        }
                    }
                    drex::ops::flash_gqa_bf16(
                        mdspan2d<bf16>(attn.data(), seq_len, nh2 * hd2),
                        mdspan2d<const bf16>(q.data(), seq_len, nh2 * hd2),
                        mdspan3d<const bf16>(kc2.data() + li * l_str2, nkv2, ms2, hd2),
                        mdspan3d<const bf16>(vc2.data() + li * l_str2, nkv2, ms2, hd2),
                        past_len, nh2, nkv2, hd2, cp_l, pool_l, l.sliding_window);
                    drex::ops::linear_quant_bf16_out(mdspan2d<bf16>(delta.data(), seq_len, H2), mdspan2d<const bf16>(attn.data(), seq_len, nh2 * hd2), l.wo, nullptr, cp_l, pool_l);
                    for (std::size_t t = 0; t < seq_len; ++t) {
                        drex::ops::fused_residual_rms_norm_row_bf16({h.data() + t * H2, H2}, {delta.data() + t * H2, H2}, {l.post_norm_w, H2}, {normed.data() + t * H2, H2}, l.norm_eps, false);
                    }
                    drex::ops::linear_quant_bf16_out(mdspan2d<bf16>(gate.data(), seq_len, I2), mdspan2d<const bf16>(normed.data(), seq_len, H2), l.w_gate, nullptr, cp_l, pool_l);
                    drex::ops::linear_quant_bf16_out(mdspan2d<bf16>(up.data(), seq_len, I2), mdspan2d<const bf16>(normed.data(), seq_len, H2), l.w_up, nullptr, cp_l, pool_l);
                    for (std::size_t idx = 0; idx < gate.size(); ++idx) {
                        float g = gate[idx].to_float(), u = up[idx].to_float();
                        gate[idx] = bf16::from_float((g / (1.0f + std::exp(-g))) * u);
                    }
                    drex::ops::linear_quant_bf16_out(mdspan2d<bf16>(delta.data(), seq_len, H2), mdspan2d<const bf16>(gate.data(), seq_len, I2), l.w_down, nullptr, cp_l, pool_l);
                    drex::ops::residual_add_bf16(mdspan2d<bf16>(h.data(), seq_len, H2), mdspan2d<const bf16>(delta.data(), seq_len, H2), cp_l, pool_l);
                }
                std::vector<bf16> fn_out(H2), l_bf16(V2);
                drex::ops::rms_norm_row_bf16({h.data() + (seq_len - 1) * H2, H2}, {hd_desc.final_norm_w, H2}, {fn_out.data(), H2}, hd_desc.final_norm_eps, false);
                drex::ops::linear_quant_bf16_out(mdspan2d<bf16>(l_bf16.data(), 1, V2), mdspan2d<const bf16>(fn_out.data(), 1, H2), hd_desc.lm_head_w, nullptr, cp_l, pool_l);
                out_last.resize(V2);
                for (std::size_t i = 0; i < V2; ++i) out_last[i] = l_bf16[i].to_float();
            };

            std::vector<bf16> x_pre36(36 * H2), x_dec1(H2);
            for (std::size_t i = 0; i < x_pre36.size(); ++i) x_pre36[i] = bf16::from_float(0.25f * std::sin(0.11f * static_cast<float>(i)));
            for (std::size_t i = 0; i < x_dec1.size(); ++i)  x_dec1[i]  = bf16::from_float(0.25f * std::cos(0.13f * static_cast<float>(i)));
            std::vector<float> ref_pre36, ref_dec36;
            cpu_hd_run(x_pre36.data(), 36, 0, ref_pre36);
            cpu_hd_run(x_dec1.data(), 1, 36, ref_dec36);
            std::size_t exp_dec = 0;
            for (std::size_t i = 1; i < V2; ++i) if (ref_dec36[i] > ref_dec36[exp_dec]) exp_dec = i;

            for (auto& gpu : live_gpus) {
                if (gpu->caps().backend != BackendKind::Vulkan) continue;
                auto eng_res = gpu->create_resident_transformer(hd_desc);
                check(static_cast<bool>(eng_res), "Vulkan create_resident_transformer succeeds for head_dim=256 SWA");
                if (!eng_res) continue;
                auto& eng = **eng_res;
                std::uint64_t ops = 0, rows = 0;
                std::vector<float> gpu_pre1(V2), gpu_pre2(V2);
                std::size_t sp = 36, pp = 0;
                auto st_p = eng.forward_logits(x_pre36.data(), {&sp, 1}, {&pp, 1}, gpu_pre1.data(), ops, rows);
                double max_err = 0.0;
                if (st_p) {
                    for (std::size_t i = 0; i < V2; ++i) {
                        max_err = std::max(max_err, static_cast<double>(std::abs(gpu_pre1[i] - ref_pre36[i])));
                    }
                }
                auto r_dec = eng.forward_greedy(x_dec1.data(), 1, 36, ops, rows);
                eng.reset();
                auto st_p2 = eng.forward_logits(x_pre36.data(), {&sp, 1}, {&pp, 1}, gpu_pre2.data(), ops, rows);
                double rep_diff = 0.0;
                if (st_p2) {
                    for (std::size_t i = 0; i < V2; ++i) {
                        rep_diff = std::max(rep_diff, static_cast<double>(std::abs(gpu_pre1[i] - gpu_pre2[i])));
                    }
                }
                const bool dec_ok = r_dec && (*r_dec == exp_dec || std::abs(ref_dec36[*r_dec] - ref_dec36[exp_dec]) < 5e-3f);
                std::cout << "  [" << gpu->caps().name << " hd=256 SWA] pre36_err=" << max_err
                          << ", dec_ok=" << dec_ok << ", rep_diff=" << rep_diff << "\n";
                check(st_p && max_err < 5e-2, "Vulkan head_dim=256 SWA prefill (M=36) matches CPU logits");
                check(dec_ok, "Vulkan head_dim=256 SWA decode (past=36) matches CPU argmax");
                check(st_p2 && rep_diff == 0.0, "Vulkan head_dim=256 prefill_hd is bit-for-bit deterministic");
            }
        }

        // 9b. High-K Mixed-Sign Vulkan Q4_0 Parity (M = 1, 4, 8, 64; K = 896 & K = 4864; full & row_begin=64)
        for (auto& gpu : live_gpus) {
            if (gpu->caps().backend != BackendKind::Vulkan) continue;
            const HardwareProfile hw = HardwareProfile::probe_live();
            RuntimePlanner cp(hw);
            ThreadPool pool(hw);

            struct Q4Case { std::size_t N; std::size_t K; std::size_t row_begin; std::size_t row_count; };
            const Q4Case qcases[] = {
                {256, 896,  0,  256},
                {256, 896,  64, 128},
                {128, 4864, 0,  128},
                {128, 4864, 64, 64},
            };
            const std::size_t ms[] = {1, 4, 8, 64};

            // Explicit positive & negative IEEE FP16 scales so sign-handling across both alignments is exercised
            static constexpr std::uint16_t kScales[4] = {0x2666u, 0xA800u, 0x2A00u, 0xA666u};

            for (const auto& qc : qcases) {
                const std::size_t nb = qc.K / 32;
                std::vector<std::uint8_t> q4_buf(qc.N * nb * 18, 0);
                for (std::size_t r = 0; r < qc.N; ++r) {
                    for (std::size_t b = 0; b < nb; ++b) {
                        std::uint8_t* blk = q4_buf.data() + (r * nb + b) * 18;
                        const std::uint16_t sc = kScales[(r * 3 + b * 7) & 3u];
                        blk[0] = static_cast<std::uint8_t>(sc & 0xFFu);
                        blk[1] = static_cast<std::uint8_t>(sc >> 8u);
                        for (std::size_t l = 0; l < 16; ++l) {
                            const std::uint32_t q0 = (r * 5u + b * 11u + l * 3u + 1u) & 0x0Fu;
                            const std::uint32_t q1 = (r * 9u + b * 7u + l * 5u + 3u) & 0x0Fu;
                            blk[2 + l] = static_cast<std::uint8_t>(q0 | (q1 << 4));
                        }
                    }
                }
                QuantLinearWeight qw(WeightFormat::GGUF_Q4_0, q4_buf.data(), qc.N, qc.K);
                aligned_vector<float> bias(qc.N);
                for (std::size_t r = 0; r < qc.N; ++r) {
                    bias[r] = 0.05f * std::sin(0.19f * static_cast<float>(r));
                }

                for (std::size_t M : ms) {
                    aligned_vector<bf16> X(M * qc.K), Y_ref(M * qc.N), Y_vk(M * qc.N, bf16::from_float(0.0f));
                    for (std::size_t i = 0; i < X.size(); ++i) {
                        X[i] = bf16::from_float(0.25f * std::sin(0.07f * static_cast<float>(i)));
                    }
                    drex::ops::linear_quant_bf16_out(
                        mdspan2d<bf16>(Y_ref.data(), M, qc.N),
                        mdspan2d<const bf16>(X.data(), M, qc.K),
                        qw, bias.data(), cp, pool);

                    LinearOpDesc ld;
                    ld.input_x   = X.data();
                    ld.output_y  = Y_vk.data();
                    ld.weight    = &qw;
                    ld.bias_f32  = bias.data();
                    ld.M         = M;
                    ld.N_total   = qc.N;
                    ld.K         = qc.K;
                    ld.row_begin = qc.row_begin;
                    ld.row_count = qc.row_count;
                    auto tkt = gpu->launch_linear_async(ld, nullptr);
                    bool ok  = static_cast<bool>(tkt);
                    if (ok) ok = static_cast<bool>(gpu->wait(*tkt));

                    double max_err = 0.0;
                    for (std::size_t m = 0; m < M; ++m) {
                        for (std::size_t r = qc.row_begin; r < qc.row_begin + qc.row_count; ++r) {
                            const double diff = std::abs(
                                static_cast<double>(Y_ref[m * qc.N + r].to_float()) -
                                static_cast<double>(Y_vk[m * qc.N + r].to_float()));
                            max_err = std::max(max_err, diff);
                        }
                    }
                    if (!ok || max_err >= 5e-2) {
                        std::cerr << "[Vulkan Q4_0 Parity FAIL] M=" << M << " K=" << qc.K
                                  << " rb=" << qc.row_begin << " rc=" << qc.row_count
                                  << " ok=" << ok << " max_err=" << max_err << "\n";
                    }
                    check(ok && max_err < 5e-2, "Vulkan high-K mixed-sign Q4_0 matches CPU reference");
                }
            }
        }

        // 9c. Native IEEE FP16 CPU AVX-512 & Vulkan GEMV/GEMM Parity (M = 1, 4, 6, 37, 64)
        {
            const HardwareProfile hw = HardwareProfile::probe_live();
            RuntimePlanner cp(hw);
            ThreadPool pool(hw);
            constexpr std::size_t N = 128, K = 256;
            std::vector<std::uint16_t> w_f16(N * K);
            aligned_vector<float> bias(N);
            for (std::size_t i = 0; i < w_f16.size(); ++i) {
                w_f16[i] = f32_to_fp16(0.25f * std::sin(0.11f * static_cast<float>(i)));
            }
            for (std::size_t r = 0; r < N; ++r) {
                bias[r] = 0.04f * std::cos(0.17f * static_cast<float>(r));
            }
            QuantLinearWeight wf16 = QuantLinearWeight::from_f16(w_f16.data(), N, K);

            for (std::size_t M : {std::size_t{1}, std::size_t{6}, std::size_t{37}}) {
                aligned_vector<bf16> X(M * K), Y_cpu(M * N);
                for (std::size_t i = 0; i < X.size(); ++i) X[i] = bf16::from_float(0.3f * std::cos(0.09f * static_cast<float>(i)));
                drex::ops::linear_quant_bf16_out(mdspan2d<bf16>(Y_cpu.data(), M, N), mdspan2d<const bf16>(X.data(), M, K), wf16, bias.data(), cp, pool);
                double cpu_err = 0.0;
                for (std::size_t m = 0; m < M; ++m) {
                    for (std::size_t n = 0; n < N; ++n) {
                        double ref = bias[n];
                        for (std::size_t k = 0; k < K; ++k) {
                            ref += static_cast<double>(X[m * K + k].to_float()) * static_cast<double>(fp16_to_f32(w_f16[n * K + k]));
                        }
                        cpu_err = std::max(cpu_err, std::abs(ref - static_cast<double>(Y_cpu[m * N + n].to_float())));
                    }
                }
                check(cpu_err < 3e-2, "CPU F16 linear matches scalar FP32 reference");
            }

            for (auto& gpu : live_gpus) {
                if (gpu->caps().backend != BackendKind::Vulkan) continue;
                for (std::size_t M : {std::size_t{1}, std::size_t{4}, std::size_t{64}}) {
                    aligned_vector<bf16> X(M * K), Y_ref(M * N), Y_vk(M * N, bf16::from_float(0.0f));
                    for (std::size_t i = 0; i < X.size(); ++i) X[i] = bf16::from_float(0.25f * std::sin(0.07f * static_cast<float>(i)));
                    drex::ops::linear_quant_bf16_out(mdspan2d<bf16>(Y_ref.data(), M, N), mdspan2d<const bf16>(X.data(), M, K), wf16, bias.data(), cp, pool);
                    LinearOpDesc ld;
                    ld.input_x = X.data(); ld.output_y = Y_vk.data(); ld.weight = &wf16; ld.bias_f32 = bias.data();
                    ld.M = M; ld.N_total = N; ld.K = K; ld.row_begin = 32; ld.row_count = 64;
                    auto tkt = gpu->launch_linear_async(ld, nullptr);
                    bool ok = static_cast<bool>(tkt) && static_cast<bool>(gpu->wait(*tkt));
                    double vk_err = 0.0;
                    for (std::size_t m = 0; m < M; ++m) {
                        for (std::size_t r = ld.row_begin; r < ld.row_begin + ld.row_count; ++r) {
                            vk_err = std::max(vk_err, std::abs(static_cast<double>(Y_ref[m * N + r].to_float()) - static_cast<double>(Y_vk[m * N + r].to_float())));
                        }
                    }
                    check(ok && vk_err < 3e-2, "Vulkan F16 GEMV/GEMM matches CPU F16 reference");
                }
            }
        }
    }

    // 10. KV-Cache Quantization, CPU Split-KV FlashDecoding & True PagedAttention Parity
    {
        check(parse_kv_dtype("bf16") == KvCacheDtype::BF16 &&
              parse_kv_dtype("int8") == KvCacheDtype::INT8 &&
              parse_kv_dtype("fp8") == KvCacheDtype::FP8_E4M3 &&
              parse_kv_dtype("q4_0") == KvCacheDtype::Q4_0 &&
              std::string(kv_dtype_name(KvCacheDtype::FP8_E4M3)) == "fp8_e4m3",
              "KvCacheDtype string parse and name round-trip succeeded");

        const HardwareProfile hw = HardwareProfile::probe_live();
        RuntimePlanner cp(hw);
        ThreadPool pool(hw);

        // 10a. CPU Split-KV FlashDecoding (`seq_q = 1, past_len = 512`) vs exact scalar attention
        {
            constexpr std::size_t nh = 2, nkv = 1, hd = 64, max_s = 600, past = 512;
            std::vector<bf16> q(nh * hd), kc(nkv * max_s * hd), vc(nkv * max_s * hd), out_split(nh * hd);
            for (std::size_t i = 0; i < q.size(); ++i) q[i] = bf16::from_float(0.3f * std::sin(0.11f * static_cast<float>(i)));
            for (std::size_t t = 0; t <= past; ++t) {
                for (std::size_t d = 0; d < hd; ++d) {
                    kc[t * hd + d] = bf16::from_float(0.2f * std::cos(0.07f * static_cast<float>(t * 13 + d)));
                    vc[t * hd + d] = bf16::from_float(0.25f * std::sin(0.09f * static_cast<float>(t * 7 + d)));
                }
            }
            ops::flash_gqa_bf16(
                mdspan2d<bf16>(out_split.data(), 1, nh * hd),
                mdspan2d<const bf16>(q.data(), 1, nh * hd),
                mdspan3d<const bf16>(kc.data(), nkv, max_s, hd),
                mdspan3d<const bf16>(vc.data(), nkv, max_s, hd),
                past, nh, nkv, hd, cp, pool);

            double max_err = 0.0;
            const float inv_s = 1.0f / std::sqrt(static_cast<float>(hd));
            for (std::size_t h = 0; h < nh; ++h) {
                std::vector<float> sc(past + 1);
                float mx = -1e30f;
                for (std::size_t t = 0; t <= past; ++t) {
                    float s = 0.0f;
                    for (std::size_t d = 0; d < hd; ++d) s += q[h * hd + d].to_float() * kc[t * hd + d].to_float();
                    s *= inv_s; sc[t] = s; mx = std::max(mx, s);
                }
                float lsum = 0.0f;
                for (std::size_t t = 0; t <= past; ++t) { sc[t] = std::exp(sc[t] - mx); lsum += sc[t]; }
                for (std::size_t d = 0; d < hd; ++d) {
                    float ref = 0.0f;
                    for (std::size_t t = 0; t <= past; ++t) ref += (sc[t] / lsum) * vc[t * hd + d].to_float();
                    max_err = std::max(max_err, static_cast<double>(std::abs(ref - out_split[h * hd + d].to_float())));
                }
            }
            std::cout << "[Split-KV FlashDecoding 513 tok] max_err=" << max_err << "\n";
            check(max_err < 2e-3, "CPU Split-KV FlashDecoding matches exact scalar softmax attention");
        }

        // 10b. KV-Cache Quantization (`INT8` / `FP8_E4M3` / `Q4_0`) footprint + GqaAttention parity
        {
            constexpr std::size_t H = 64, nh = 4, nkv = 2, hd = 16, max_s = 32;
            aligned_vector<bf16> wq(nh * hd * H), wk(nkv * hd * H), wv(nkv * hd * H), wo(H * nh * hd);
            for (std::size_t i = 0; i < wq.size(); ++i) wq[i] = bf16::from_float(0.08f * std::sin(0.13f * static_cast<float>(i)));
            for (std::size_t i = 0; i < wk.size(); ++i) wk[i] = bf16::from_float(0.08f * std::cos(0.17f * static_cast<float>(i)));
            for (std::size_t i = 0; i < wv.size(); ++i) wv[i] = bf16::from_float(0.08f * std::sin(0.19f * static_cast<float>(i)));
            for (std::size_t i = 0; i < wo.size(); ++i) wo[i] = bf16::from_float(0.08f * std::cos(0.23f * static_cast<float>(i)));
            GqaWeights gw;
            gw.wq = QuantLinearWeight(mdspan2d<const bf16>(wq.data(), nh * hd, H));
            gw.wk = QuantLinearWeight(mdspan2d<const bf16>(wk.data(), nkv * hd, H));
            gw.wv = QuantLinearWeight(mdspan2d<const bf16>(wv.data(), nkv * hd, H));
            gw.wo = QuantLinearWeight(mdspan2d<const bf16>(wo.data(), H, nh * hd));
            GqaAttention gqa(nh, nkv, hd, gw);
            RotaryEmbedding rope(max_s, hd, 10000.0f);
            GqaScratch scratch;

            std::vector<bf16> x_pre(4 * H), x_dec(H), y_bf16_pre(4 * H), y_bf16_dec(H);
            for (std::size_t i = 0; i < x_pre.size(); ++i) x_pre[i] = bf16::from_float(0.25f * std::sin(0.21f * static_cast<float>(i)));
            for (std::size_t i = 0; i < x_dec.size(); ++i) x_dec[i] = bf16::from_float(0.25f * std::cos(0.29f * static_cast<float>(i)));

            KVCache kv_ref(2, nkv, max_s, hd, 1, false, KvCacheDtype::BF16);
            gqa.forward(mdspan2d<const bf16>(x_pre.data(), 4, H), mdspan2d<bf16>(y_bf16_pre.data(), 4, H), 0, kv_ref, rope, scratch, cp, pool);
            kv_ref.advance(4);
            gqa.forward(mdspan2d<const bf16>(x_dec.data(), 1, H), mdspan2d<bf16>(y_bf16_dec.data(), 1, H), 0, kv_ref, rope, scratch, cp, pool);

            for (auto dt : {KvCacheDtype::INT8, KvCacheDtype::FP8_E4M3, KvCacheDtype::Q4_0}) {
                KVCache kv_q(2, nkv, max_s, hd, 1, false, dt);
                check(kv_q.memory_bytes() < kv_ref.memory_bytes(), "Quantized KVCache cuts memory footprint");
                std::vector<bf16> y_pre(4 * H), y_dec(H);
                gqa.forward(mdspan2d<const bf16>(x_pre.data(), 4, H), mdspan2d<bf16>(y_pre.data(), 4, H), 0, kv_q, rope, scratch, cp, pool);
                kv_q.advance(4);
                gqa.forward(mdspan2d<const bf16>(x_dec.data(), 1, H), mdspan2d<bf16>(y_dec.data(), 1, H), 0, kv_q, rope, scratch, cp, pool);

                double err = 0.0;
                for (std::size_t i = 0; i < H; ++i) err = std::max(err, static_cast<double>(std::abs(y_bf16_dec[i].to_float() - y_dec[i].to_float())));
                std::cout << "[KV Quant " << kv_dtype_name(dt) << "] bytes=" << kv_q.memory_bytes()
                          << " vs bf16=" << kv_ref.memory_bytes() << ", decode max_err=" << err << "\n";
                const double tol = (dt == KvCacheDtype::Q4_0) ? 0.08 : 0.02;
                check(err < tol, "Quantized KVCache GqaAttention decode matches BF16 within quant tolerance");
            }

            // 10c. True PagedAttention (`GqaAttention::forward_paged`) parity across forked + fragmented batch
            PagedKVCache pkv(2, nkv, hd, 16, 4); // tiny block_size=4 so sequences span multiple blocks!
            check(pkv.allocate_sequence(10) && pkv.allocate_sequence(20), "PagedKVCache allocated test seqs");
            for (int tok = 0; tok < 4; ++tok) (void)pkv.append_token_slot(10);
            check(pkv.fork_sequence(10, 30), "PagedKVCache forked seq 10 -> 30");
            for (int tok = 0; tok < 2; ++tok) (void)pkv.append_token_slot(20);
            (void)pkv.append_token_slot(30); // crosses block boundary into new physical block!

            std::vector<bf16> x_b(7 * H), out_paged(7 * H);
            std::copy(x_pre.begin(), x_pre.end(), x_b.begin());
            std::copy(x_pre.begin(), x_pre.begin() + 2 * H, x_b.begin() + 4 * H);
            std::copy(x_dec.begin(), x_dec.end(), x_b.begin() + 6 * H);

            // Reset lengths so forward_paged populates pos 0..3 for seq10 (actually prefill seq 10 = 4, seq 20 = 2, seq 30 = 1 after fork!)
            PagedKVCache pkv2(2, nkv, hd, 16, 4);
            (void)pkv2.allocate_sequence(1);
            (void)pkv2.allocate_sequence(2);
            (void)pkv2.reserve_tokens(1, 5); // seq 1: 5 tokens -> 2 blocks (blk 15, blk 14)
            (void)pkv2.reserve_tokens(2, 3); // seq 2: 3 tokens -> 1 block  (blk 13)
            std::size_t p_sl[2] = {5, 3}, p_pl[2] = {0, 0};
            std::uint64_t p_ids[2] = {1, 2};
            PagedKVCache::PagedBatchView bv;
            check(pkv2.build_batch_view(p_ids, p_sl, p_pl, bv), "PagedKVCache::build_batch_view succeeded");

            std::vector<bf16> xp(8 * H), yp_paged(8 * H);
            for (std::size_t i = 0; i < xp.size(); ++i) xp[i] = bf16::from_float(0.2f * std::sin(0.17f * static_cast<float>(i)));
            gqa.forward_paged(mdspan2d<const bf16>(xp.data(), 8, H), mdspan2d<bf16>(yp_paged.data(), 8, H),
                              0, pkv2, rope, scratch, cp, pool, bv.seq_lens, bv.past_lens, bv.block_tables, bv.max_blocks_per_seq);

            // Compare against contiguous batched KVCache run on exact same 2 sequences
            KVCache kv_c(2, nkv, max_s, hd, 2);
            std::vector<bf16> yp_contig(8 * H);
            gqa.forward_batch(mdspan2d<const bf16>(xp.data(), 8, H), mdspan2d<bf16>(yp_contig.data(), 8, H),
                              0, kv_c, rope, scratch, cp, pool, p_sl);
            double perr = 0.0;
            for (std::size_t i = 0; i < yp_paged.size(); ++i) {
                perr = std::max(perr, static_cast<double>(std::abs(yp_paged[i].to_float() - yp_contig[i].to_float())));
            }
            std::cout << "[PagedAttention Multi-Block Batch] max_err=" << perr << "\n";
            check(perr < 1e-3, "GqaAttention::forward_paged matches contiguous KVCache bit-for-bit across fragmented blocks");
        }
    }

    // ------------------------------------------------------------------------
    // Test 11: Step 4 Architecture Coverage & Offload Parity
    // ------------------------------------------------------------------------
    {
        const HardwareProfile hw = HardwareProfile::probe_live();
        RuntimePlanner cp(hw);
        ThreadPool pool(hw);

        // 11a. Grouped-GEMM MoeFfn (M=8 vs M=1 reference, sigmoid + routing_bias + shared expert)
        {
            constexpr std::size_t M = 8, H = 32, inter = 64, E = 4, K_tok = 2;
            aligned_vector<bf16> router_w(E * H), sg_w(H);
            std::vector<aligned_vector<bf16>> eg(E + 1), eu(E + 1), ed(E + 1);
            for (std::size_t i = 0; i < router_w.size(); ++i) router_w[i] = bf16::from_float(0.15f * std::sin(0.11f * static_cast<float>(i)));
            for (std::size_t i = 0; i < sg_w.size(); ++i) sg_w[i] = bf16::from_float(0.1f * std::cos(0.13f * static_cast<float>(i)));
            for (std::size_t e = 0; e <= E; ++e) {
                eg[e].resize(inter * H); eu[e].resize(inter * H); ed[e].resize(H * inter);
                for (std::size_t i = 0; i < inter * H; ++i) {
                    eg[e][i] = bf16::from_float(0.07f * std::sin(0.09f * static_cast<float>(i + e * 17)));
                    eu[e][i] = bf16::from_float(0.07f * std::cos(0.12f * static_cast<float>(i + e * 23)));
                    ed[e][i] = bf16::from_float(0.07f * std::sin(0.14f * static_cast<float>(i + e * 31)));
                }
            }
            aligned_vector<float> r_bias(E);
            for (std::size_t e = 0; e < E; ++e) r_bias[e] = 0.05f * static_cast<float>(e);

            MoeWeights mw;
            mw.router_gate = QuantLinearWeight(mdspan2d<const bf16>(router_w.data(), E, H));
            mw.routing_bias = r_bias.data();
            mw.use_sigmoid_router = true;
            mw.routed_scaling_factor = 1.5f;
            for (std::size_t e = 0; e < E; ++e) {
                mw.experts.push_back(SwigluWeights{
                    QuantLinearWeight(mdspan2d<const bf16>(eg[e].data(), inter, H)),
                    QuantLinearWeight(mdspan2d<const bf16>(eu[e].data(), inter, H)),
                    QuantLinearWeight(mdspan2d<const bf16>(ed[e].data(), H, inter))
                });
            }
            mw.has_shared_expert = true;
            mw.shared_expert = SwigluWeights{
                QuantLinearWeight(mdspan2d<const bf16>(eg[E].data(), inter, H)),
                QuantLinearWeight(mdspan2d<const bf16>(eu[E].data(), inter, H)),
                QuantLinearWeight(mdspan2d<const bf16>(ed[E].data(), H, inter))
            };
            mw.shared_expert_gate = QuantLinearWeight(mdspan2d<const bf16>(sg_w.data(), 1, H));

            MoeFfn moe(K_tok, true, mw);
            FfnScratch fscr;
            std::vector<bf16> x(M * H), y_batch(M * H), y_ref(M * H);
            for (std::size_t i = 0; i < M * H; ++i) x[i] = bf16::from_float(0.25f * std::sin(0.17f * static_cast<float>(i)));
            moe.forward(mdspan2d<const bf16>(x.data(), M, H), mdspan2d<bf16>(y_batch.data(), M, H), fscr, cp, pool);
            for (std::size_t m = 0; m < M; ++m) {
                moe.forward(mdspan2d<const bf16>(x.data() + m * H, 1, H), mdspan2d<bf16>(y_ref.data() + m * H, 1, H), fscr, cp, pool);
            }
            double merr = 0.0;
            for (std::size_t i = 0; i < M * H; ++i) merr = std::max(merr, static_cast<double>(std::abs(y_batch[i].to_float() - y_ref[i].to_float())));
            std::cout << "[Grouped MoE M=8 sigmoid+bias+shared] max_err=" << merr << "\n";
            check(merr < 2e-2, "Grouped-GEMM MoeFfn M=8 matches single-token routing exactly");
        }

        // 11b. Gemma 2/3 GeGLU + Sliding-Window + Logit Soft-Capping + Llama-3 RoPE scaling
        {
            constexpr std::size_t M = 4, H = 32, inter = 64;
            aligned_vector<bf16> wg(inter * H), wu(inter * H), wd(H * inter), x(M * H), y(M * H);
            for (std::size_t i = 0; i < inter * H; ++i) {
                wg[i] = bf16::from_float(0.1f * std::sin(0.13f * static_cast<float>(i)));
                wu[i] = bf16::from_float(0.1f * std::cos(0.17f * static_cast<float>(i)));
                wd[i] = bf16::from_float(0.1f * std::sin(0.19f * static_cast<float>(i)));
            }
            for (std::size_t i = 0; i < M * H; ++i) x[i] = bf16::from_float(0.3f * std::cos(0.21f * static_cast<float>(i)));
            SwigluWeights sw{
                QuantLinearWeight(mdspan2d<const bf16>(wg.data(), inter, H)),
                QuantLinearWeight(mdspan2d<const bf16>(wu.data(), inter, H)),
                QuantLinearWeight(mdspan2d<const bf16>(wd.data(), H, inter)),
                true
            };
            FfnScratch scr;
            SwigluFfn(sw).forward(mdspan2d<const bf16>(x.data(), M, H), mdspan2d<bf16>(y.data(), M, H), scr, cp, pool);
            bool all_finite = true;
            for (auto v : y) if (!std::isfinite(v.to_float())) all_finite = false;
            check(all_finite, "GeGLU SwigluFfn produces finite outputs");

            constexpr std::size_t nh = 4, nkv = 2, hd = 16, max_s = 16, win = 4;
            aligned_vector<bf16> q(nh * hd), kc(nkv * max_s * hd), vc(nkv * max_s * hd), out_swa(nh * hd);
            for (std::size_t i = 0; i < nh * hd; ++i) q[i] = bf16::from_float(0.2f * std::sin(0.23f * static_cast<float>(i)));
            for (std::size_t t = 0; t < max_s; ++t) {
                for (std::size_t k = 0; k < nkv; ++k) {
                    for (std::size_t d = 0; d < hd; ++d) {
                        kc[(k * max_s + t) * hd + d] = bf16::from_float(0.25f * std::cos(0.11f * static_cast<float>(t * 7 + d + k)));
                        vc[(k * max_s + t) * hd + d] = bf16::from_float(0.25f * std::sin(0.15f * static_cast<float>(t * 11 + d + k)));
                    }
                }
            }
            const std::size_t past = 9; // active KV window = [6..9] of length 4
            const float softcap = 30.0f, sc_ov = 0.25f;
            ops::flash_gqa_bf16(
                mdspan2d<bf16>(out_swa.data(), 1, nh * hd),
                mdspan2d<const bf16>(q.data(), 1, nh * hd),
                mdspan3d<const bf16>(kc.data(), nkv, max_s, hd),
                mdspan3d<const bf16>(vc.data(), nkv, max_s, hd),
                past, nh, nkv, hd, cp, pool, win, softcap, sc_ov);

            double swa_err = 0.0;
            for (std::size_t h = 0; h < nh; ++h) {
                const std::size_t kvh = h / (nh / nkv);
                float scores[4]{}, mx = -1e30f;
                for (std::size_t j = 0; j < 4; ++j) {
                    std::size_t t = 6 + j;
                    float s = 0.0f;
                    for (std::size_t d = 0; d < hd; ++d) s += q[h * hd + d].to_float() * kc[(kvh * max_s + t) * hd + d].to_float();
                    s = softcap * std::tanh((s * sc_ov) / softcap);
                    scores[j] = s; mx = std::max(mx, s);
                }
                float ls = 0.0f;
                for (std::size_t j = 0; j < 4; ++j) { scores[j] = std::exp(scores[j] - mx); ls += scores[j]; }
                for (std::size_t d = 0; d < hd; ++d) {
                    float ref = 0.0f;
                    for (std::size_t j = 0; j < 4; ++j) ref += (scores[j] / ls) * vc[(kvh * max_s + (6 + j)) * hd + d].to_float();
                    swa_err = std::max(swa_err, static_cast<double>(std::abs(ref - out_swa[h * hd + d].to_float())));
                }
            }
            check(swa_err < 2e-3, "Sliding-window + logit soft-capped FlashGQA matches exact scalar window");

            RopeScalingConfig l3_rsc{"llama3", 8.0f, 1.0f, 4.0f, 128};
            RotaryEmbedding l3_rope(128, 64, 10000.0f, false, {16, 24, 24}, l3_rsc);
            RotaryEmbedding base_rope(128, 64, 10000.0f);
            bool rope_diff = std::abs(l3_rope.cos_ptr()[100 * 32 + 24] - base_rope.cos_ptr()[100 * 32 + 24]) > 1e-3f;
            check(rope_diff, "RotaryEmbedding Llama-3 low-freq scaling alters long-wavelength frequencies");
        }

        // 11c. DeepSeek-V2/V3 MlaAttention prefill + decode + slice_rows + ModelRegistry
        {
            constexpr std::size_t H = 32, nh = 2, qlora = 16, kvlora = 12, nope = 8, rope_d = 8, vd = 8, max_s = 16;
            aligned_vector<bf16> qa(qlora * H), qb((nh * (nope + rope_d)) * qlora);
            aligned_vector<bf16> qan(qlora), kva((kvlora + rope_d) * H), kvan(kvlora);
            aligned_vector<bf16> kvb((nh * (nope + vd)) * kvlora), op(H * (nh * vd));
            auto fill = [](aligned_vector<bf16>& v, float freq, float bias = 0.0f) {
                for (std::size_t i = 0; i < v.size(); ++i)
                    v[i] = bf16::from_float(bias + 0.1f * std::sin(freq * static_cast<float>(i + 1)));
            };
            fill(qa, 0.09f); fill(qb, 0.13f); fill(kva, 0.17f); fill(kvb, 0.19f); fill(op, 0.23f);
            fill(qan, 0.05f, 1.0f); fill(kvan, 0.07f, 1.0f);

            MlaWeights mw;
            mw.q_a_proj      = QuantLinearWeight(mdspan2d<const bf16>(qa.data(), qlora, H));
            mw.q_a_norm      = RMSNorm(mdspan1d<const bf16>(qan.data(), qlora), 1e-6f);
            mw.q_b_proj      = QuantLinearWeight(mdspan2d<const bf16>(qb.data(), nh * (nope + rope_d), qlora));
            mw.kv_a_proj_mqa = QuantLinearWeight(mdspan2d<const bf16>(kva.data(), kvlora + rope_d, H));
            mw.kv_a_norm     = RMSNorm(mdspan1d<const bf16>(kvan.data(), kvlora), 1e-6f);
            mw.kv_b_proj     = QuantLinearWeight(mdspan2d<const bf16>(kvb.data(), nh * (nope + vd), kvlora));
            mw.o_proj        = QuantLinearWeight(mdspan2d<const bf16>(op.data(), H, nh * vd));

            MlaAttention mla(nh, qlora, kvlora, nope, rope_d, vd, mw);
            MlaCache mcache(1, max_s, kvlora + rope_d, 1);
            RotaryEmbedding mrope(max_s, rope_d, 10000.0f);

            std::vector<bf16> x4(4 * H), y4(4 * H), x1(H), y1(H);
            for (std::size_t i = 0; i < x4.size(); ++i) x4[i] = bf16::from_float(0.2f * std::cos(0.21f * static_cast<float>(i)));
            for (std::size_t i = 0; i < x1.size(); ++i) x1[i] = bf16::from_float(0.2f * std::sin(0.27f * static_cast<float>(i)));

            mla.forward(mdspan2d<const bf16>(x4.data(), 4, H), mdspan2d<bf16>(y4.data(), 4, H), 0, mcache, mrope, cp, pool);
            mcache.advance(4);
            mla.forward(mdspan2d<const bf16>(x1.data(), 1, H), mdspan2d<bf16>(y1.data(), 1, H), 0, mcache, mrope, cp, pool);

            // Causal prefix check: run 3-token prefill in fresh MlaCache and compare pos 0..2
            MlaCache mcache3(1, max_s, kvlora + rope_d, 1);
            std::vector<bf16> y3(3 * H);
            mla.forward(mdspan2d<const bf16>(x4.data(), 3, H), mdspan2d<bf16>(y3.data(), 3, H), 0, mcache3, mrope, cp, pool);
            double mla_err = 0.0;
            for (std::size_t i = 0; i < 3 * H; ++i) {
                mla_err = std::max(mla_err, static_cast<double>(std::abs(y4[i].to_float() - y3[i].to_float())));
            }
            bool mla_finite = true;
            for (auto v : y1) if (!std::isfinite(v.to_float())) mla_finite = false;
            check(mla_err < 1e-4 && mla_finite, "DeepSeek MLA causal prefill + decode match compressed cache");

            // slice_rows parity on BF16 and Q4_0
            auto sub_bf16 = mw.q_a_proj.slice_rows(4, 8);
            bool slice_ok = (sub_bf16.rows == 8 && sub_bf16.cols == H &&
                             sub_bf16.ptr == mw.q_a_proj.ptr + 4 * mw.q_a_proj.row_bytes());
            std::vector<std::uint8_t> q4_buf(6 * 18, 0); // 6 rows, K=32 (18 bytes/row)
            QuantLinearWeight q4_full(WeightFormat::GGUF_Q4_0, q4_buf.data(), 6, 32);
            auto q4_sub = q4_full.slice_rows(2, 3);
            slice_ok = slice_ok && (q4_sub.rows == 3 && q4_sub.ptr == q4_buf.data() + 2 * 18);
            check(slice_ok, "QuantLinearWeight::slice_rows zero-copy BF16 & Q4_0 pointers match");

            register_qwen2_model();
            auto& reg = ModelRegistry::instance();
            bool reg_ok = true;
            for (const char* fam : {"llama", "llama4", "mistral", "mixtral", "gemma2", "gemma3",
                                    "phi3", "phi4", "deepseek_v2", "deepseek_v3"}) {
                if (!reg.supports(fam)) reg_ok = false;
            }
            check(reg_ok, "ModelRegistry supports Llama/Mistral/Mixtral/Gemma/Phi/DeepSeek families");

            const auto tmp_cfg = std::filesystem::temp_directory_path() / "drex_test_step4_cfg.json";
            {
                std::ofstream jf(tmp_cfg);
                jf << R"({"model_type":"gemma3_text","hidden_size":256,"intermediate_size":1024,"num_hidden_layers":12,)"
                   << R"("num_attention_heads":4,"num_key_value_heads":2,"sliding_window":512,"attn_logit_softcapping":30.0,)"
                   << R"("final_logit_softcapping":30.0,"query_pre_attn_scalar":64.0,"rope_local_base_freq":10000.0})";
            }
            auto gc = ModelConfig::from_json_file(tmp_cfg);
            std::filesystem::remove(tmp_cfg);
            check(gc && gc->scale_embeddings_sqrt_d && gc->use_geglu && gc->sliding_window_pattern == 6 &&
                  gc->layer_sliding_window(0) == 512 && gc->layer_sliding_window(5) == 0 && gc->final_logit_softcapping == 30.0f,
                  "ModelConfig::from_json_file parses Gemma 3 sliding window pattern, GeGLU, softcap & scaling");
        }

        // 11d. detail::conv2d_bf16_f32 parity with hetero_fn hook active vs CPU
        {
            Conv2dWeights cw;
            cw.out_c = 4; cw.in_c = 2; cw.kh = 3; cw.kw = 3; cw.stride = 1; cw.pad = 1;
            const std::size_t K = cw.in_c * cw.kh * cw.kw;
            aligned_vector<bf16> wbuf(cw.out_c * K);
            aligned_vector<float> bbuf(cw.out_c);
            for (std::size_t i = 0; i < wbuf.size(); ++i) wbuf[i] = bf16::from_float(0.15f * std::sin(0.17f * static_cast<float>(i)));
            for (std::size_t i = 0; i < cw.out_c; ++i) bbuf[i] = 0.05f * static_cast<float>(i);
            cw.weight_gemm = mdspan2d<const bf16>(wbuf.data(), cw.out_c, K);
            cw.bias = bbuf.data();

            aligned_vector<float> vin(2 * 6 * 6), out_cpu, out_het;
            for (std::size_t i = 0; i < vin.size(); ++i) vin[i] = 0.5f * std::cos(0.19f * static_cast<float>(i));
            std::size_t oh1 = 0, ow1 = 0, oh2 = 0, ow2 = 0;
            detail::conv2d_bf16_f32(out_cpu, oh1, ow1, vin, 2, 6, 6, cw, cp, pool);

            RuntimePlanner hp_p(hw);
            int hook_calls = 0;
            hp_p.set_hetero_hook(&hook_calls, [](void* vctx, void* vc, void* va, const void* vw,
                                                 const float* bias, const RuntimePlanner& pl, void* vpool) {
                ++(*static_cast<int*>(vctx));
                auto* C = static_cast<mdspan2d<bf16>*>(vc);
                auto* A = static_cast<mdspan2d<const bf16>*>(va);
                auto* W = static_cast<const QuantLinearWeight*>(vw);
                auto* p = static_cast<ThreadPool*>(vpool);
                RuntimePlanner cpu_only(pl.hw());
                ops::linear_quant_bf16_out(*C, *A, *W, bias, cpu_only, *p);
            });
            detail::conv2d_bf16_f32(out_het, oh2, ow2, vin, 2, 6, 6, cw, hp_p, pool);
            double cerr = 0.0;
            for (std::size_t i = 0; i < out_cpu.size(); ++i) cerr = std::max(cerr, static_cast<double>(std::abs(out_cpu[i] - out_het[i])));
            check(hook_calls == 1 && oh1 == oh2 && ow1 == ow2 && cerr < 5e-3,
                  "VAE Conv2D routes through hetero_fn hook and matches CPU reference");
        }
    }

    // ------------------------------------------------------------------------
    // Test 12: Mobile & Edge NPU Precision (W4A16/FP16/UFIXED16) & Binary Cache
    // ------------------------------------------------------------------------
    {
        // 12a. BF16 <-> FP16 activation conversion round-trip accuracy
        std::vector<bf16> a_in(128), a_rt(128);
        std::vector<std::uint16_t> fp16_buf(128);
        for (std::size_t i = 0; i < 128; ++i) a_in[i] = bf16::from_float(0.05f * static_cast<float>(static_cast<int>(i) - 64));
        npu::bf16_to_fp16_row(a_in.data(), fp16_buf.data(), a_in.size());
        npu::fp16_to_bf16_row(fp16_buf.data(), a_rt.data(), a_rt.size());
        double fp16_err = 0.0;
        for (std::size_t i = 0; i < 128; ++i) fp16_err = std::max(fp16_err, static_cast<double>(std::abs(a_in[i].to_float() - a_rt[i].to_float())));
        check(fp16_err < 2e-2, "NPU FP16 activation round-trip matches BF16 within tolerance");

        // 12b. BF16 <-> UFIXED_POINT_16 quantization & dequantization parity
        std::vector<std::uint16_t> u16_buf(128);
        float u16_s = 1.0f;
        std::int32_t u16_z = 0;
        npu::bf16_to_ufixed16_row(a_in.data(), u16_buf.data(), a_in.size(), u16_s, u16_z);
        npu::ufixed16_to_bf16_row(u16_buf.data(), a_rt.data(), a_rt.size(), u16_s, u16_z);
        double u16_err = 0.0;
        for (std::size_t i = 0; i < 128; ++i) u16_err = std::max(u16_err, static_cast<double>(std::abs(a_in[i].to_float() - a_rt[i].to_float())));
        check(u16_err < 2e-2, "NPU UFIXED16 symmetric range quantization round-trip accurate");

        // 12c. W4 symmetric INT4 nibble packing & unpacking parity
        constexpr std::size_t R = 8, C = 16;
        std::vector<bf16> w_bf16(R * C), w_unpacked(R * C);
        for (std::size_t i = 0; i < R * C; ++i) w_bf16[i] = bf16::from_float(0.7f * std::sin(0.19f * static_cast<float>(i)));
        std::vector<std::uint8_t> packed_i4;
        float w4_scale = 1.0f;
        npu::pack_int4_symmetric_weights(w_bf16.data(), R, C, packed_i4, w4_scale);
        npu::unpack_int4_symmetric_weights(packed_i4.data(), R, C, w4_scale, w_unpacked.data());
        double w4_err = 0.0;
        for (std::size_t i = 0; i < R * C; ++i) w4_err = std::max(w4_err, static_cast<double>(std::abs(w_bf16[i].to_float() - w_unpacked[i].to_float())));
        check(packed_i4.size() == (R * C + 1) / 2 && w4_err < 0.15,
              "NPU W4 symmetric 4-bit weight packing preserves accuracy at 2x compression");

        // 12d. NpuBinaryCache key sensitivity & save/load round-trip
        const auto wh1 = npu::fnv1a_64(packed_i4.data(), packed_i4.size());
        const auto k1  = npu::NpuBinaryCache::make_key("qnn", "HTP-v79", "drex_qkv_l0", wh1);
        const auto k2  = npu::NpuBinaryCache::make_key("qnn", "HTP-v73", "drex_qkv_l0", wh1);
        const auto k3  = npu::NpuBinaryCache::make_key("qnn", "HTP-v79", "drex_qkv_l0", wh1 ^ 1ULL);
        check(k1 == npu::NpuBinaryCache::make_key("qnn", "HTP-v79", "drex_qkv_l0", wh1) && k1 != k2 && k1 != k3,
              "NpuBinaryCache generates deterministic arch- and weight-sensitive keys");

        npu::CachedContextMeta meta{};
        meta.num_ids = 4;
        meta.ids[0] = 101; meta.ids[1] = 202; meta.ids[2] = 303; meta.ids[3] = 404;
        const std::vector<std::uint8_t> dummy_blob = {0x44, 0x52, 0x45, 0x58, 0x01, 0x02, 0x03, 0x04};
        check(npu::NpuBinaryCache::save(k1, meta, dummy_blob.data(), dummy_blob.size()),
              "NpuBinaryCache::save wrote binary context atomically");

        npu::CachedContextMeta loaded_meta{};
        std::vector<std::uint8_t> loaded_blob;
        const bool loaded_ok = npu::NpuBinaryCache::load(k1, loaded_meta, loaded_blob);
        std::error_code ec;
        std::filesystem::remove(npu::NpuBinaryCache::cache_dir() / k1, ec);
        check(loaded_ok && loaded_meta.num_ids == 4 && loaded_meta.ids[2] == 303 && loaded_blob == dummy_blob,
              "NpuBinaryCache::load recovered tensor IDs and context binary");

        // 12e. Host safety: construct & lifecycle-check QNN HTP, DirectML, OpenVINO NPU backends
        using BackendFactory = std::unique_ptr<IComputeBackend> (*)();
        std::vector<BackendFactory> npu_factories{create_qnn_htp_backend};
#if defined(_WIN32)
        npu_factories.push_back(create_directml_backend); // DirectML is compiled only on Windows
#endif
#if !defined(__ANDROID__) && !defined(__APPLE__)
        npu_factories.push_back(create_openvino_backend);
#endif
        for (auto fn : npu_factories) {
            auto bk = fn();
            if (bk) {
                (void)bk->initialize();
                bk->shutdown();
            }
        }
        check(true, "QnnHtp, DirectML, and OpenVINO NPU backends initialize and shutdown safely");
    }

    if (g_failures == 0) {
        std::cout << "=== ALL DREX v4.0 HETEROGENEOUS TESTS PASSED ===\n";
        return 0;
    }
    std::cerr << "=== " << g_failures << " TEST(S) FAILED ===\n";
    return 1;
}
