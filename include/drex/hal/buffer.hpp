#pragma once

#include "drex/hal/device.hpp"

#include <cstddef>
#include <cstdint>

namespace drex::hal {

// ============================================================================
// DeviceBuffer — Unified Device / Zero-Copy Memory Handle
// Supports:
//   - Host 64-byte aligned RAM (CPU)
//   - Unified zero-copy shared CPU + Adreno / Metal / NPU memory
//   - Backend-owned opaque native handle (cl_mem, CUdeviceptr, VkBuffer, Qnn_MemHandle_t)
// ============================================================================
struct DeviceBuffer {
    BackendKind  backend       = BackendKind::CPU;
    MemoryDomain domain        = MemoryDomain::HostRAM;
    void*        host_ptr      = nullptr; // Non-null for HostRAM & UnifiedZeroCopy
    void*        native_handle = nullptr; // Backend handle (cl_mem / CUdeviceptr / etc.)
    std::size_t  size_bytes    = 0;
    bool         owns_host     = false;
    bool         is_image2d    = false;   // True for OpenCL RGBA16UI 2D texture-packed shards
    bool         is_fp16       = false;   // True for FP16-packed shards (e.g. DirectML FP16)

    bool valid() const noexcept {
        return size_bytes > 0 && (host_ptr != nullptr || native_handle != nullptr);
    }

    bool is_uma_zero_copy() const noexcept {
        return domain == MemoryDomain::UnifiedZeroCopy && host_ptr != nullptr;
    }
};

} // namespace drex::hal
