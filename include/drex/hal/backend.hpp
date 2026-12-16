#pragma once

#include "drex/core/quant_weights.hpp"
#include "drex/core/status.hpp"
#include "drex/core/types.hpp"
#include "drex/hal/buffer.hpp"
#include "drex/hal/device.hpp"
#include "drex/hal/resident_engine.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

namespace drex::hal {

// ============================================================================
// LinearOpDesc — Unified descriptor for a matrix-multiply / GEMV slice
// Computes Y[0..M, row_offset .. row_offset + N_slice] = X[0..M, 0..K] * W_slice^T + bias_slice
// ============================================================================
struct LinearOpDesc {
    const bf16*          input_x     = nullptr; // [M, K] row-major bf16
    bf16*                output_y    = nullptr; // [M, N_total] row-major bf16
    const QuantLinearWeight* weight  = nullptr; // Full weight matrix [N_total, K]
    const float*         bias_f32    = nullptr; // Optional [N_total] bias (nullable)
    const bf16*          bias_bf16   = nullptr; // Optional [N_total] bf16 bias (nullable)

    std::size_t          M           = 0;
    std::size_t          N_total     = 0;
    std::size_t          K           = 0;
    std::size_t          row_begin   = 0;       // Disjoint N-row shard start
    std::size_t          row_count   = 0;       // Disjoint N-row shard count
};

// ============================================================================
// FlashGqaDesc — Unified descriptor for GPU FlashAttention-2 / FlashDecoding
// Computes causal Grouped-Query Attention without materializing [seq_q, kv_len].
// ============================================================================
struct FlashGqaDesc {
    const bf16* Q            = nullptr; // [seq_q, num_heads * head_dim]
    const bf16* K_cache      = nullptr; // [num_kv_heads, max_seq, head_dim]
    const bf16* V_cache      = nullptr; // [num_kv_heads, max_seq, head_dim]
    bf16*       Out          = nullptr; // [seq_q, num_heads * head_dim]
    std::size_t seq_q        = 0;
    std::size_t past_len     = 0;
    std::size_t max_seq      = 0;
    std::size_t num_heads    = 0;
    std::size_t num_kv_heads = 0;
    std::size_t head_dim     = 0;
};

// Opaque handle for an async backend execution ticket
struct AsyncTicket {
    BackendKind backend = BackendKind::CPU;
    void*       handle  = nullptr;
    bool        pending = false;
};

// ============================================================================
// IComputeBackend — Lean, zero-bloat polymorphic interface implemented by:
//   - OpenCLBackend  (Adreno 830, Mali, Intel/AMD/NVIDIA OpenCL)
//   - CudaBackend    (NVIDIA Driver API + NVRTC)
//   - QnnHtpBackend  (Qualcomm Hexagon HTP NPU)
// All backends load their native drivers dynamically via dlopen/LoadLibrary.
// ============================================================================
class IComputeBackend {
public:
    virtual ~IComputeBackend() = default;

    virtual BackendKind            kind() const noexcept = 0;
    virtual DeviceClass            device_class() const noexcept = 0;
    virtual const AcceleratorCaps& caps() const noexcept = 0;
    virtual bool                   is_available() const noexcept = 0;

    // Lifecycle & hardware profiling
    virtual Status initialize() = 0;
    virtual void   shutdown() noexcept = 0;

    // Run live micro-benchmarks to populate AcceleratorProfile (launch latency, H2D/D2H,
    // isolated GFLOP/s, cold-DRAM/VRAM GB/s, optimal tile/workgroup configs)
    virtual Result<AcceleratorProfile> profile_device() = 0;

    // Run a sustained compute or bandwidth kernel of given iterations (for Stage 4 Contention Matrix)
    virtual Result<double> bench_compute_gflops(std::size_t M, std::size_t N, std::size_t K, int iters) = 0;
    virtual Result<double> bench_bandwidth_gbps(std::size_t N, std::size_t K, int iters) = 0;
    virtual Result<double> bench_quant_prefill_gflops(
        WeightFormat /*fmt*/, std::size_t /*M*/, std::size_t /*N*/, std::size_t /*K*/, int /*iters*/) {
        return fail(ErrorCode::UnsupportedDtype, "Resident quantized prefill bench not implemented");
    }

    // Weight shard preparation & caching (converts/uploads [row_begin, row_begin+row_count) once)
    virtual Result<DeviceBuffer> upload_weight_shard(
        const QuantLinearWeight& full_weight,
        std::size_t row_begin,
        std::size_t row_count) = 0;

    virtual void free_buffer(DeviceBuffer& buf) noexcept = 0;

    // Asynchronous linear slice execution: launches work on backend queue and returns immediately.
    // Call wait(ticket) to synchronize output into desc.output_y (disjoint columns [row_begin..row_end)).
    virtual Result<AsyncTicket> launch_linear_async(
        const LinearOpDesc& desc,
        const DeviceBuffer* cached_weight_shard = nullptr) = 0;

    virtual Status wait(AsyncTicket& ticket) = 0;

    // Optional GPU FlashAttention-2 (causal Online-Softmax GQA, zero O(S^2) matrix).
    // Default returns UnsupportedDtype so backends without FlashAttention fall back to CPU FlashAttention-2.
    virtual Status execute_flash_gqa(const FlashGqaDesc& desc) {
        (void)desc;
        return fail(ErrorCode::UnsupportedDtype, "Backend does not implement GPU FlashAttention-2");
    }

    // Dynamic free memory query (bytes) for capacity-tiered placement
    virtual std::size_t free_memory_bytes() const noexcept {
        return caps().global_mem_mb * 1024ull * 1024ull;
    }

    // Optional zero-host-sync resident transformer execution engine
    virtual Result<std::unique_ptr<IResidentTransformer>> create_resident_transformer(const ResidentModelDesc& desc) {
        (void)desc;
        return fail(ErrorCode::UnsupportedDtype, "Backend does not support resident transformer execution");
    }
};

// ============================================================================
// BackendRegistry — Global registry of available heterogeneous accelerators
// ============================================================================
class BackendRegistry {
public:
    static BackendRegistry& instance() {
        // Immortal singleton: avoids calling GPU/NPU driver teardown or FreeLibrary
        // inside Windows DLL_PROCESS_DETACH after ExitProcess terminates driver threads.
        static BackendRegistry* reg = new BackendRegistry();
        return *reg;
    }

    void register_backend(std::unique_ptr<IComputeBackend> backend) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!backend || has_backend_locked(backend->kind(), backend->caps().device_index)) return;
        backends_.push_back(std::move(backend));
    }

    // Discover & initialize all compiled-in backends (safe: missing drivers never fail/crash)
    void discover_all();

    IComputeBackend* get(BackendKind kind) const {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& b : backends_) {
            if (b->kind() == kind && b->is_available()) return b.get();
        }
        return nullptr;
    }

    IComputeBackend* get(BackendKind kind, std::uint32_t device_index) const {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& b : backends_) {
            if (b->kind() == kind && b->caps().device_index == device_index && b->is_available()) {
                return b.get();
            }
        }
        return nullptr;
    }

    // Select the empirically fastest backend for a device class (e.g. OpenCL vs Vulkan on Adreno)
    void set_preferred_backend(DeviceClass cls, BackendKind preferred) {
        const std::size_t idx = static_cast<std::size_t>(cls);
        if (idx >= 3) return;
        std::lock_guard<std::mutex> lk(mu_);
        preferred_[idx] = preferred;
        has_preferred_[idx] = true;
    }

    IComputeBackend* best_for_class(DeviceClass cls) const {
        std::lock_guard<std::mutex> lk(mu_);
        const std::size_t idx = static_cast<std::size_t>(cls);
        if (idx < 3 && has_preferred_[idx]) {
            for (const auto& b : backends_) {
                if (b->device_class() == cls && b->kind() == preferred_[idx] && b->is_available()) {
                    return b.get();
                }
            }
        }
        for (const auto& b : backends_) {
            if (b->device_class() == cls && b->is_available()) return b.get();
        }
        return nullptr;
    }

    std::vector<IComputeBackend*> all_for_class(DeviceClass cls) const {
        std::lock_guard<std::mutex> lk(mu_);
        const std::size_t idx = static_cast<std::size_t>(cls);
        BackendKind target_kind = BackendKind::CPU;
        bool have_target = false;
        if (idx < 3 && has_preferred_[idx]) {
            for (const auto& b : backends_) {
                if (b->device_class() == cls && b->kind() == preferred_[idx] && b->is_available()) {
                    target_kind = preferred_[idx];
                    have_target = true;
                    break;
                }
            }
        }
        if (!have_target) {
            for (const auto& b : backends_) {
                if (b->device_class() == cls && b->is_available()) {
                    target_kind = b->kind();
                    have_target = true;
                    break;
                }
            }
        }
        std::vector<IComputeBackend*> out;
        if (!have_target) return out;
        for (const auto& b : backends_) {
            if (b->device_class() == cls && b->kind() == target_kind && b->is_available()) {
                out.push_back(b.get());
            }
        }
        return out;
    }

    std::vector<IComputeBackend*> available_backends() const {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<IComputeBackend*> out;
        for (const auto& b : backends_) {
            if (b->is_available()) out.push_back(b.get());
        }
        return out;
    }

    std::vector<AcceleratorCaps> all_caps() const {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<AcceleratorCaps> out;
        for (const auto& b : backends_) {
            out.push_back(b->caps());
        }
        return out;
    }

private:
    bool has_backend_locked(BackendKind kind, std::uint32_t device_index) const noexcept {
        for (const auto& existing : backends_) {
            if (existing->kind() == kind && existing->caps().device_index == device_index) {
                return true;
            }
        }
        return false;
    }

    mutable std::mutex mu_;
    std::vector<std::unique_ptr<IComputeBackend>> backends_;
    bool discovered_ = false;
    BackendKind preferred_[3] = {BackendKind::CPU, BackendKind::OpenCL, BackendKind::QnnHtp};
    bool has_preferred_[3] = {false, false, false};
};

// Factory declarations (defined in src/backends/*)
std::unique_ptr<IComputeBackend> create_opencl_backend();
std::vector<std::unique_ptr<IComputeBackend>> create_all_cuda_backends();
Result<std::unique_ptr<IResidentTransformer>> create_multi_gpu_resident_transformer(
    std::span<IComputeBackend* const> gpus,
    const ResidentModelDesc& desc);
std::vector<std::unique_ptr<IComputeBackend>> create_all_rocm_backends();
std::unique_ptr<IComputeBackend> create_openvino_backend();
std::unique_ptr<IComputeBackend> create_vulkan_backend();
std::unique_ptr<IComputeBackend> create_qnn_htp_backend();
std::unique_ptr<IComputeBackend> create_directml_backend();
std::unique_ptr<IComputeBackend> create_hailo_backend();
#if defined(__APPLE__)
std::unique_ptr<IComputeBackend> create_metal_backend();
#endif

} // namespace drex::hal
