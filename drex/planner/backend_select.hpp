#pragma once

#include "drex/hal/backend.hpp"
#include "drex/planner/hetero_planner.hpp"

#include <vector>

namespace drex::hal {

// The backend chosen by this planner instance for `cls`. The choice lives in the planner, not in the
// process-wide registry, so two runtimes in one process can drive the same GPU through different APIs.
inline IComputeBackend* selected_backend(const HeterogeneousPlanner& planner, DeviceClass cls) {
    auto& reg = BackendRegistry::instance();
    const bool chosen = cls == DeviceClass::GPU ? planner.has_gpu() : (cls == DeviceClass::NPU && planner.has_npu());
    if (chosen) {
        const AcceleratorCaps& c = cls == DeviceClass::GPU ? planner.gpu_profile().caps : planner.npu_profile().caps;
        if (auto* b = reg.get(c.backend, c.device_index)) return b;
        if (auto* b = reg.get(c.backend)) return b;
    }
    return reg.best_for_class(cls);
}

// Every available GPU driven by the same API as `primary` (tensor parallelism)
inline std::vector<IComputeBackend*> same_api_gpus(const IComputeBackend& primary) {
    std::vector<IComputeBackend*> out;
    for (auto* b : BackendRegistry::instance().available_backends())
        if (b->device_class() == DeviceClass::GPU && b->kind() == primary.kind()) out.push_back(b);
    return out;
}

// Backends that implement create_resident_transformer()
inline bool has_resident_engine(BackendKind k) noexcept {
    return k == BackendKind::CUDA || k == BackendKind::ROCm || k == BackendKind::Vulkan ||
           k == BackendKind::OpenCL || k == BackendKind::QnnHtp;
}

// Resident engines whose supports_kv_sync() is true: required for accelerator prefill + CPU decode
inline bool resident_exports_kv(BackendKind k) noexcept { return k == BackendKind::Vulkan; }

// Resident engines with reserve_slots(): required to serve batches from device memory
inline bool resident_serves_batches(BackendKind k) noexcept { return k == BackendKind::CUDA || k == BackendKind::Vulkan; }

// Weight formats the resident engines run in their stored precision (unscaled rows only)
inline bool resident_format_supported(BackendKind k, WeightFormat f, std::size_t cols) noexcept {
    const bool native = k == BackendKind::CUDA || k == BackendKind::ROCm;
    switch (f) {
        case WeightFormat::BF16:
        case WeightFormat::F16:
        case WeightFormat::GGUF_Q8_0:
        case WeightFormat::GGUF_Q4_0:
        case WeightFormat::GGUF_Q5_0:
        case WeightFormat::FP8_E4M3:
        case WeightFormat::INT8_SCALED:
            return true;
        case WeightFormat::GGUF_Q4_K:
        case WeightFormat::GGUF_Q5_K:
        case WeightFormat::GGUF_Q6_K:
            return cols % 256 == 0;
        case WeightFormat::GGUF_Q4_1:
        case WeightFormat::GGUF_Q5_1:
        case WeightFormat::GGUF_IQ4_NL:
            return native;
        case WeightFormat::GGUF_Q2_K:
        case WeightFormat::GGUF_Q3_K:
        case WeightFormat::GGUF_IQ4_XS:
            return native && cols % 256 == 0;
        default:
            return false;
    }
}

// Formats without a shader are decoded to F16 when the model moves to the device. llama.cpp writes a few Q4_1 matrices into Q4_0
// files, and those must not cost the whole model the resident engine. The largest rounding error of a weight is 0.05%.
inline bool resident_format_decoded(BackendKind k, WeightFormat f, std::size_t cols) noexcept {
    if ((k != BackendKind::Vulkan && k != BackendKind::OpenCL) || resident_format_supported(k, f, cols)) return false;
    switch (f) {
        case WeightFormat::GGUF_Q4_1:
        case WeightFormat::GGUF_Q5_1:
        case WeightFormat::GGUF_IQ4_NL:
        case WeightFormat::GGUF_IQ4_XS:
        case WeightFormat::GGUF_Q2_K:
        case WeightFormat::GGUF_Q3_K:
            return true;
        default:
            return false;
    }
}

} // namespace drex::hal
