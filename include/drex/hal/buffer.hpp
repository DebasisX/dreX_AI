#pragma once

#include "drex/core/status.hpp"
#include "drex/core/types.hpp"
#include "drex/hal/device.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>

#if defined(__ANDROID__) && __ANDROID_API__ >= 26
#include <android/hardware_buffer.h>
#define DREX_HAS_AHARDWAREBUFFER 1
#else
#define DREX_HAS_AHARDWAREBUFFER 0
#endif

namespace drex::hal {

// ============================================================================
// DeviceBuffer & Unified Zero-Copy Memory Handle
// Supports:
//   - Host 64-byte aligned RAM (CPU)
//   - Android AHardwareBuffer / DMA-BUF zero-copy shared CPU + Adreno + Hexagon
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

// RAII zero-copy unified slab (uses AHardwareBuffer on Android API >= 26 when requested,
// falling back seamlessly to 64-byte aligned host RAM).
class UnifiedSlab {
public:
    UnifiedSlab() = default;
    ~UnifiedSlab() { release(); }

    UnifiedSlab(const UnifiedSlab&) = delete;
    UnifiedSlab& operator=(const UnifiedSlab&) = delete;

    UnifiedSlab(UnifiedSlab&& o) noexcept { *this = std::move(o); }
    UnifiedSlab& operator=(UnifiedSlab&& o) noexcept {
        if (this != &o) {
            release();
            host_ptr_   = o.host_ptr_;
            size_bytes_ = o.size_bytes_;
            uma_handle_ = o.uma_handle_;
            is_ahb_     = o.is_ahb_;
            o.host_ptr_   = nullptr;
            o.size_bytes_ = 0;
            o.uma_handle_ = nullptr;
            o.is_ahb_     = false;
        }
        return *this;
    }

    Status allocate(std::size_t bytes, bool prefer_ahb_zero_copy = true) {
        release();
        if (bytes == 0) return {};

#if DREX_HAS_AHARDWAREBUFFER
        if (prefer_ahb_zero_copy) {
            AHardwareBuffer_Desc desc{};
            desc.width  = static_cast<std::uint32_t>((bytes + 63u) & ~std::size_t(63));
            desc.height = 1;
            desc.layers = 1;
            desc.format = AHARDWAREBUFFER_FORMAT_BLOB;
            desc.usage  = AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN |
                          AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN |
                          AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER;
            AHardwareBuffer* ahb = nullptr;
            if (AHardwareBuffer_allocate(&desc, &ahb) == 0 && ahb != nullptr) {
                void* mapped = nullptr;
                if (AHardwareBuffer_lock(ahb,
                                         AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN | AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN,
                                         -1, nullptr, &mapped) == 0 && mapped != nullptr) {
                    uma_handle_ = ahb;
                    host_ptr_   = mapped;
                    size_bytes_ = desc.width;
                    is_ahb_     = true;
                    return {};
                }
                AHardwareBuffer_release(ahb);
            }
        }
#else
        (void)prefer_ahb_zero_copy;
#endif
        const std::size_t aligned_sz = (bytes + 63u) & ~std::size_t(63);
        void* p = numa::alloc_on_node(aligned_sz, 64, -1);
        if (!p) return fail(ErrorCode::OutOfMemory, "UnifiedSlab allocation failed");
        host_ptr_   = p;
        size_bytes_ = aligned_sz;
        is_ahb_     = false;
        return {};
    }

    void release() noexcept {
#if DREX_HAS_AHARDWAREBUFFER
        if (is_ahb_ && uma_handle_) {
            auto* ahb = static_cast<AHardwareBuffer*>(uma_handle_);
            AHardwareBuffer_unlock(ahb, nullptr);
            AHardwareBuffer_release(ahb);
        } else
#endif
        if (host_ptr_) {
            numa::free_on_node(host_ptr_, size_bytes_, 64, -1);
        }
        host_ptr_   = nullptr;
        size_bytes_ = 0;
        uma_handle_ = nullptr;
        is_ahb_     = false;
    }

    void*       data() const noexcept       { return host_ptr_; }
    std::size_t size_bytes() const noexcept { return size_bytes_; }
    void*       ahb_handle() const noexcept { return uma_handle_; }
    bool        is_zero_copy_ahb() const noexcept { return is_ahb_; }

private:
    void*       host_ptr_   = nullptr;
    std::size_t size_bytes_ = 0;
    void*       uma_handle_ = nullptr;
    bool        is_ahb_     = false;
};

} // namespace drex::hal
