#pragma once

#include "drex/kernels/cpu/quant_weights.hpp"
#include "drex/common/status.hpp"
#include "drex/common/types.hpp"
#include "drex/hal/buffer.hpp"
#include "drex/hal/device.hpp"
#include "drex/hal/resident_engine.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <utility>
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

    // ------------------------------------------------------------------------
    // Schema v6: profile-guided persistence & deep autotuning
    // ------------------------------------------------------------------------

    // Push probed tiles / workgroups / shader variants / GEMV cutoffs / NPU chunk into the
    // backend so a fresh runtime process reuses drex_probe's winners. Overrides must call
    // the base (or store the config) and then re-derive their internal launch parameters.
    virtual Status apply_tuned_profile(const TunedAccelConfig& cfg) {
        tuned_cfg_ = cfg;
        has_tuned_cfg_ = true;
        return {};
    }
    bool                    has_tuned_profile() const noexcept { return has_tuned_cfg_; }
    const TunedAccelConfig& tuned_profile() const noexcept { return tuned_cfg_; }

    // Named kernel variants the backend can run for `fmt` (decode = M <= gemv_max_m GEMV path,
    // otherwise GEMM / prefill). drex_probe sweeps each one through apply_tuned_profile().
    // Empty = the backend has a single implementation for this dtype.
    virtual std::vector<std::string> kernel_variants(WeightFormat fmt, bool decode) const {
        (void)fmt; (void)decode;
        return {};
    }

    // Backend-specific deep measurements (real H2D / D2H via native staging, VTCM sizing, ...).
    // Called by drex_probe after profile_device(); generic sweeps (variants, GEMV cutoff,
    // thermal, attention, KV export) are run by the autotuner on top of it.
    virtual Status profile_device_deep(const DeepProfileOptions& opts, AcceleratorProfile& prof) {
        (void)opts; (void)prof;
        return {};
    }

    // Real FlashAttention-2 throughput (GFLOP/s) for causal prefill at `head_dim`.
    // Default drives execute_flash_gqa() with host buffers (includes transfer cost, as at runtime).
    virtual Result<double> bench_flash_gqa_gflops(std::size_t head_dim, std::size_t seq, int iters) {
        constexpr std::size_t kHeads = 8, kKvHeads = 2;
        if (head_dim == 0 || seq == 0) return fail(ErrorCode::InvalidArgument, "bad flash bench shape");
        std::vector<bf16> q(seq * kHeads * head_dim, bf16::from_float(0.01f));
        std::vector<bf16> k(kKvHeads * seq * head_dim, bf16::from_float(0.02f));
        std::vector<bf16> v(kKvHeads * seq * head_dim, bf16::from_float(0.03f));
        std::vector<bf16> o(seq * kHeads * head_dim);
        FlashGqaDesc d;
        d.Q = q.data(); d.K_cache = k.data(); d.V_cache = v.data(); d.Out = o.data();
        d.seq_q = seq; d.past_len = 0; d.max_seq = seq;
        d.num_heads = kHeads; d.num_kv_heads = kKvHeads; d.head_dim = head_dim;
        if (auto st = execute_flash_gqa(d); !st) return std::unexpected(st.error());
        double best = 1e30;
        for (int i = 0; i < (iters > 0 ? iters : 1); ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            if (auto st = execute_flash_gqa(d); !st) return std::unexpected(st.error());
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (s > 0.0 && s < best) best = s;
        }
        // causal: QK^T + PV = 4 * hd FLOP per (query, key) pair, seq*(seq+1)/2 pairs per head
        const double flops = 4.0 * static_cast<double>(head_dim) * static_cast<double>(kHeads)
                           * static_cast<double>(seq) * static_cast<double>(seq + 1) * 0.5;
        return best < 1e29 ? flops / best / 1e9 : 0.0;
    }

    // Device -> host export cost model {fixed_us, bandwidth_gbps}: two readbacks of different
    // sizes through the real launch/wait path; slope = bandwidth, intercept = fixed latency.
    virtual Result<std::pair<double, double>> bench_kv_sync_overhead(int iters) {
        constexpr std::size_t kK = 32;
        auto time_readback = [&](std::size_t n_out) -> Result<double> {
            std::vector<std::uint8_t> raw(n_out * 34 * (kK / 32), 0);   // GGUF Q8_0: 34 B per 32 weights
            for (std::size_t b = 0; b + 1 < raw.size(); b += 34) { raw[b] = 0x66u; raw[b + 1] = 0x2Eu; }
            QuantLinearWeight w(WeightFormat::GGUF_Q8_0, raw.data(), n_out, kK);
            auto shard = upload_weight_shard(w, 0, n_out);
            if (!shard) return std::unexpected(shard.error());
            std::vector<bf16> x(kK, bf16::from_float(0.01f)), y(n_out);
            LinearOpDesc d;
            d.input_x = x.data(); d.output_y = y.data(); d.weight = &w;
            d.M = 1; d.N_total = n_out; d.K = kK; d.row_begin = 0; d.row_count = n_out;
            double best = 1e30;
            for (int i = 0; i < (iters > 0 ? iters : 1) + 1; ++i) {
                const auto t0 = std::chrono::steady_clock::now();
                auto t = launch_linear_async(d, &(*shard));
                if (!t || !wait(*t)) { free_buffer(*shard); return fail(ErrorCode::InternalError, "kv sync bench launch failed"); }
                const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (i > 0 && s > 0.0 && s < best) best = s;
            }
            free_buffer(*shard);
            return best;
        };
        constexpr std::size_t kSmall = 1024, kLarge = 1u << 21;   // 2 KB vs 4 MB of bf16 output
        auto ts = time_readback(kSmall);
        if (!ts) return std::unexpected(ts.error());
        auto tl = time_readback(kLarge);
        if (!tl) return std::unexpected(tl.error());
        const double dbytes = static_cast<double>((kLarge - kSmall) * sizeof(bf16));
        const double dt = std::max(1e-9, *tl - *ts);
        const double bw = dbytes / dt / 1e9;
        const double fixed_us = std::max(0.0, *ts * 1e6 - static_cast<double>(kSmall * sizeof(bf16)) / (bw * 1e3));
        return std::make_pair(fixed_us, bw);
    }

protected:
    // Tuned per-dtype policy pushed by apply_tuned_profile(), or nullptr (use the backend's defaults)
    const GpuDtypeKernelPolicy* tuned_policy(WeightFormat f) const noexcept {
        if (!has_tuned_cfg_) return nullptr;
        const GpuDtypeKernelPolicy& p = tuned_cfg_.policy(f);
        return p.tuned ? &p : nullptr;
    }

    TunedAccelConfig tuned_cfg_{};
    bool             has_tuned_cfg_ = false;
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

// Factory declarations (defined in drex/kernels/{gpu,npu}/*)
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
