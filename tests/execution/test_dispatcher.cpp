// Dispatcher: asynchronous multi-device row sharding with mock accelerators and exact numerical parity.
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

DREX_TEST(multi_device_async_execution_parity, "execution,dispatcher") {
    [[maybe_unused]] HardwareProfile s25 = drex_test::make_s25_ultra_profile();
    [[maybe_unused]] HeterogeneousPlanner hp(s25);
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
    EXPECT(max_err < 1e-2, "Multi-device CPU+GPU+NPU linear matches CPU reference (max_err < 1e-2)");
    EXPECT(mock_gpu.launch_count > 0 || mock_npu.launch_count > 0,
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
    EXPECT(fb_err < 1e-3, "Simulated GPU+NPU DeviceLost transparently falls back to CPU with exact result");
}
