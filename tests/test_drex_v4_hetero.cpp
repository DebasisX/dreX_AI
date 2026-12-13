#include "drex/core/hw_profile.hpp"
#include "drex/core/kernels.hpp"
#include "drex/core/parallel.hpp"
#include "drex/core/planner.hpp"
#include "drex/core/quant_weights.hpp"
#include "drex/hal/backend.hpp"
#include "drex/hal/dispatcher.hpp"
#include "drex/hal/hetero_planner.hpp"

#include <cmath>
#include <cstdio>
#include <filesystem>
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
    MockAcceleratorBackend(DeviceClass cls, BackendKind bk, bool fail_on_launch = false)
        : cls_(cls), bk_(bk), fail_on_launch_(fail_on_launch) {
        caps_.device_class = cls;
        caps_.backend      = bk;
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

                // (e) Live CUDA dp4a (M=1), ldmatrix+cp.async (M=45) & cuBLAS (M=128) Parity
                if (b->kind() == BackendKind::CUDA) {
                    struct CudaQCase { WeightFormat fmt; std::size_t blk_bytes; std::size_t blk_elems; const char* name; };
                    const CudaQCase ccases[] = {
                        {WeightFormat::BF16,      2,   1,   "BF16"},
                        {WeightFormat::GGUF_Q8_0, 34,  32,  "Q8_0"},
                        {WeightFormat::GGUF_Q4_0, 18,  32,  "Q4_0"},
                        {WeightFormat::GGUF_Q5_0, 22,  32,  "Q5_0"},
                        {WeightFormat::GGUF_Q4_K, 144, 256, "Q4_K"},
                        {WeightFormat::GGUF_Q6_K, 210, 256, "Q6_K"},
                    };
                    constexpr std::size_t CN = 129, CK = 256;
                    for (const auto& cc : ccases) {
                        const std::size_t nb = CK / cc.blk_elems;
                        std::vector<std::uint8_t> raw(CN * nb * cc.blk_bytes, 0);
                        aligned_vector<bf16> bf16_w;
                        if (cc.fmt == WeightFormat::BF16) {
                            bf16_w.resize(CN * CK);
                            for (std::size_t i = 0; i < CN * CK; ++i) {
                                bf16_w[i] = bf16::from_float(0.5f * std::cos(static_cast<float>(i) * 0.07f));
                            }
                        } else {
                            for (std::size_t r = 0; r < CN; ++r) {
                                for (std::size_t blk_i = 0; blk_i < nb; ++blk_i) {
                                    std::uint8_t* blk = raw.data() + (r * nb + blk_i) * cc.blk_bytes;
                                    for (std::size_t j = 0; j < cc.blk_bytes; ++j) {
                                        blk[j] = static_cast<std::uint8_t>((r * 37 + blk_i * 19 + j * 13 + 7) & 0xFFu);
                                    }
                                    if (cc.fmt == WeightFormat::GGUF_Q6_K) {
                                        blk[208] = 0x1Fu; blk[209] = 0x19u; // d ~= 0.0025
                                    } else if (cc.fmt == WeightFormat::GGUF_Q4_K) {
                                        blk[0] = 0x1Fu; blk[1] = 0x1Du; // d ~= 0.005
                                        blk[2] = 0x1Fu; blk[3] = 0x19u; // dmin ~= 0.0025
                                    } else {
                                        blk[0] = 0x1Fu; blk[1] = 0x21u; // d ~= 0.01
                                    }
                                }
                            }
                        }
                        QuantLinearWeight cqw = (cc.fmt == WeightFormat::BF16)
                            ? QuantLinearWeight(mdspan2d<const bf16>(bf16_w.data(), CN, CK))
                            : QuantLinearWeight(cc.fmt, raw.data(), CN, CK);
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

                        const std::vector<std::size_t> ms = (cc.fmt == WeightFormat::BF16)
                            ? std::vector<std::size_t>{45, 128}
                            : std::vector<std::size_t>{1, 45, 128};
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
                            const double tol = (cc.fmt == WeightFormat::BF16 && CM >= 64) ? 3.5e-2 : 2e-2;
                            std::cout << "    -> CUDA " << cc.name << " (M=" << CM << tag
                                      << "): max_rel=" << max_rel << "\n";
                            std::string msg = std::string("Live CUDA ") + cc.name + " M=" + std::to_string(CM) + " matches CPU reference";
                            check(cok && max_rel < tol, msg.c_str());
                        }
                    }
                }
            }
        }
        check(true, "BackendRegistry::discover_all() completed safely without crashing");
    }

    if (g_failures == 0) {
        std::cout << "=== ALL DREX v4.0 HETEROGENEOUS TESTS PASSED ===\n";
        return 0;
    }
    std::cerr << "=== " << g_failures << " TEST(S) FAILED ===\n";
    return 1;
}
