#include "drex/hal/backend.hpp"

namespace drex::hal {

void BackendRegistry::discover_all() {
    std::lock_guard<std::mutex> lk(mu_);
    if (discovered_) return;
    discovered_ = true;

    // Registration priority (fastest native API first; profiler can override with empirical winner!):
    //   GPU: CUDA (NVIDIA) -> Metal (Apple) -> OpenCL (Adreno image2d / iGPU) -> Vulkan Compute (universal)
    //   NPU: QNN HTP (Snapdragon Hexagon) -> DirectML (Windows NPU) -> Hailo-8/8L/10H (Raspberry Pi AI HAT+ / PCIe)
    auto try_add = [&](std::unique_ptr<IComputeBackend> b) {
        if (!b || has_backend_locked(b->kind(), b->caps().device_index)) return;
        (void)b->initialize(); // Safe: missing drivers simply leave is_available() == false
        backends_.push_back(std::move(b));
    };

#if !defined(__ANDROID__) && !defined(__APPLE__)
    auto try_add_all = [&](std::vector<std::unique_ptr<IComputeBackend>> list) {
        for (auto& b : list) try_add(std::move(b));
    };

    try_add_all(create_all_cuda_backends());
    try_add_all(create_all_rocm_backends());
    try_add(create_openvino_backend());
#endif
#if defined(__APPLE__)
    try_add(create_metal_backend());
#endif
    try_add(create_opencl_backend());
    try_add(create_vulkan_backend());
    try_add(create_qnn_htp_backend());
#if defined(_WIN32)
    try_add(create_directml_backend());
#endif
#if !defined(__ANDROID__)
    try_add(create_hailo_backend());
#endif
}

#if defined(__ANDROID__) || defined(__APPLE__)
Result<std::unique_ptr<IResidentTransformer>> create_multi_gpu_resident_transformer(
    std::span<IComputeBackend* const>, const ResidentModelDesc&) {
    return fail(ErrorCode::BackendUnavailable, "Multi-GPU CUDA tensor parallelism unavailable on this platform");
}
#endif

} // namespace drex::hal
