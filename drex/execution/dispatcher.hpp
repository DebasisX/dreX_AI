#pragma once

#include "drex/common/setup_work.hpp"
#include "drex/common/parallel.hpp"
#include "drex/planner/planner.hpp"
#include "drex/kernels/cpu/quant_weights.hpp"
#include "drex/common/status.hpp"
#include "drex/common/types.hpp"
#include "drex/hal/backend.hpp"
#include "drex/planner/backend_select.hpp"
#include "drex/planner/hetero_planner.hpp"

#include <chrono>
#include <cstddef>
#include <cstring>
#include <map>
#include <mutex>
#include <span>
#include <tuple>
#include <vector>

namespace drex::hal {

// ============================================================================
// WeightShardCache — Persistent GPU/NPU device-memory weight shard cache
// Ensures each weight shard is uploaded/converted ONCE (not on every token!),
// keeping benchmark & decode latency free of repeated weight transfers.
// ============================================================================
class WeightShardCache {
public:
    ~WeightShardCache() { clear(); }

    const DeviceBuffer* get_or_upload(IComputeBackend* backend,
                                      const QuantLinearWeight& W,
                                      std::size_t row_begin,
                                      std::size_t row_count,
                                      bool* out_was_cached = nullptr) {
        if (out_was_cached) *out_was_cached = false;
        if (!backend || !W.ptr || row_count == 0) return nullptr;
        Key k{W.ptr, row_begin, row_count, static_cast<std::uint8_t>(backend->kind()), backend->caps().device_index};
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = entries_.find(k);
            if (it != entries_.end()) {
                if (out_was_cached) *out_was_cached = true;
                return &it->second.buf;
            }
        }
        auto res = backend->upload_weight_shard(W, row_begin, row_count);
        if (!res) return nullptr;
        setup_counters().uploads.fetch_add(1, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(mu_);
        auto it = entries_.find(k);
        if (it != entries_.end()) {
            backend->free_buffer(*res);
            if (out_was_cached) *out_was_cached = true;
            return &it->second.buf;
        }
        auto [ins_it, _] = entries_.emplace(k, Entry{backend, std::move(*res)});
        return &ins_it->second.buf;
    }

    // Per-shard CPU Pack-B / VNNI cache: packs ONLY the CPU's disjoint [row_begin..row_end) slice
    // so GPU/DirectML/NPU still read raw GGUF/BF16 shards with ZERO memory duplication!
    const QuantLinearWeight* get_or_pack_cpu_shard(const QuantLinearWeight& W,
                                                   std::size_t row_begin,
                                                   std::size_t row_count,
                                                   bool enable_pack_b,
                                                   bool enable_vnni,
                                                   std::size_t pack_nr,
                                                   ThreadPool* pool) {
        if ((!enable_pack_b && !enable_vnni) || !W.ptr || row_count == 0) return nullptr;
        if (W.format != WeightFormat::BF16 && W.format != WeightFormat::GGUF_Q8_0 &&
            W.format != WeightFormat::GGUF_Q4_0 && W.format != WeightFormat::GGUF_Q4_K) {
            return nullptr;
        }
        if (W.format == WeightFormat::GGUF_Q4_K && (W.cols % 256) != 0) return nullptr;

        Key k{W.ptr, row_begin, row_count, static_cast<std::uint8_t>(BackendKind::CPU), 0u};
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = cpu_packed_.find(k);
            if (it != cpu_packed_.end()) return &it->second.weight;
        }

        QuantLinearWeight sub = W;
        sub.rows = row_count;
        sub.ptr = W.ptr + row_begin * W.row_bytes();

        WeightFormat dst_fmt = W.format;
        if (W.format == WeightFormat::BF16) {
            if (!enable_pack_b) return nullptr;
            dst_fmt = enable_vnni ? WeightFormat::BF16_VNNI2 : WeightFormat::BF16_PACKED;
        } else if (W.format == WeightFormat::GGUF_Q8_0 && enable_vnni && (W.cols % 32) == 0) {
            dst_fmt = WeightFormat::Q8_VNNI4;
        } else if ((W.format == WeightFormat::GGUF_Q4_0 || W.format == WeightFormat::GGUF_Q4_K) &&
                   enable_vnni && (W.cols % 32) == 0) {
            dst_fmt = WeightFormat::Q4_VNNI4;
        } else {
            return nullptr;
        }

        auto arena = std::make_unique<std::vector<aligned_vector<std::uint8_t>>>();
        // Always let VNNI-4 pick the ISA-native full vector width (NR=16 on AVX-512, NR=8 on AVX2/NEON)
        // instead of constraining it to the BF16 GEMV NR!
        const std::size_t req_nr =
            (dst_fmt == WeightFormat::Q8_VNNI4 || dst_fmt == WeightFormat::Q4_VNNI4) ? 0 : pack_nr;
        QuantLinearWeight packed = convert_and_pack_weight(sub, dst_fmt, true, *arena, pool, req_nr);
        if (!packed.valid()) return nullptr;
        setup_counters().packs.fetch_add(1, std::memory_order_relaxed);

        std::lock_guard<std::mutex> lk(mu_);
        auto [it, _] = cpu_packed_.emplace(k, CpuPackedEntry{std::move(arena), packed});
        return &it->second.weight;
    }

    void clear() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& [k, e] : entries_) {
            if (e.backend) e.backend->free_buffer(e.buf);
        }
        entries_.clear();
        cpu_packed_.clear();
    }

    std::size_t size() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return entries_.size() + cpu_packed_.size();
    }

private:
    using Key = std::tuple<const std::uint8_t*, std::size_t, std::size_t, std::uint8_t, std::uint32_t>;
    struct Entry {
        IComputeBackend* backend = nullptr;
        DeviceBuffer     buf;
    };
    struct CpuPackedEntry {
        std::unique_ptr<std::vector<aligned_vector<std::uint8_t>>> arena;
        QuantLinearWeight weight;
    };
    mutable std::mutex mu_;
    std::map<Key, Entry> entries_;
    std::map<Key, CpuPackedEntry> cpu_packed_;
};

// ============================================================================
// MultiDeviceDispatcher — Orchestrates Concurrent CPU + GPU + NPU Execution
//
// Execution timeline for a linear projection Y[M, N] = X[M, K] * W[N, K]^T + bias:
//   1. Queries HeterogeneousPlanner::plan_linear(M, N, K, W.format) in O(1).
//   2. If plan is CPU-only -> calls drex::ops::linear_quant_bf16_out directly (zero overhead!).
//   3. If heterogeneous:
//        a) Launches NPU slice [npu_begin .. npu_end) asynchronously.
//        b) Launches GPU slice [gpu_begin .. gpu_end) asynchronously.
//        c) Executes CPU slice [cpu_begin .. cpu_end) inline on ThreadPool.
//        d) Synchronizes GPU & NPU tickets.
//        e) On ANY accelerator error -> transparently falls back to CPU for that slice!
//        f) Feeds each device's measured wall time vs its own predicted finish time
//           (compute- or bandwidth-bound) into the OnlineCalibrator for closed-loop
//           thermal / background-load rebalancing of the alpha splits.
// ============================================================================
class MultiDeviceDispatcher {
public:
    // Raw GGUF -> CPU VNNI-4 repack decision. The M crossover is the profiled
    // `CpuDtypeKernelPolicy::vnni_pack_min_m` (0 = never, 1 = always, N = M >= N); unprobed hosts
    // keep the legacy analytic default (Q8_0 always, Q4_0 / Q4_K at M >= 4).
    static bool should_use_cpu_vnni_shard(const QuantLinearWeight& W, std::size_t M,
                                          const RuntimePlanner& planner) noexcept {
        const HardwareProfile& hw = planner.hw();
        if (!hw.pack_vnni || !W.ptr || (W.cols % 32) != 0) return false;
        if (W.format != WeightFormat::GGUF_Q8_0 && W.format != WeightFormat::GGUF_Q4_0 &&
            W.format != WeightFormat::GGUF_Q4_K) return false;
        if (W.format == WeightFormat::GGUF_Q4_K && (W.cols % 256) != 0) return false;
        return planner.should_pack_vnni(W.format, M);
    }

    static void execute_linear_bf16_out(
        mdspan2d<bf16> out_y,
        mdspan2d<const bf16> in_x,
        const QuantLinearWeight& W,
        const float* bias_f32,
        const RuntimePlanner& cpu_planner,
        ThreadPool& pool,
        HeterogeneousPlanner* hetero_planner,
        IComputeBackend* gpu_override = nullptr,
        IComputeBackend* npu_override = nullptr,
        HeterogeneousOpPlan* out_plan = nullptr,
        WeightShardCache* shard_cache = nullptr,
        std::span<IComputeBackend* const> gpu_overrides = {})
    {
        const std::size_t M = in_x.extent(0);
        const std::size_t K = in_x.extent(1);
        const std::size_t N = W.rows;

        if (!hetero_planner || (!hetero_planner->has_gpu() && !hetero_planner->has_npu())) {
            if (out_plan) {
                *out_plan = HeterogeneousOpPlan{};
                out_plan->cpu_rows = N;
            }
            drex::ops::linear_quant_bf16_out(out_y, in_x, W, bias_f32, cpu_planner, pool);
            return;
        }

        auto& reg = BackendRegistry::instance();
        IComputeBackend* gpu = gpu_override ? gpu_override
            : (!gpu_overrides.empty() ? gpu_overrides[0] : selected_backend(*hetero_planner, DeviceClass::GPU));
        IComputeBackend* npu = npu_override ? npu_override
            : selected_backend(*hetero_planner, DeviceClass::NPU);

        HeterogeneousOpPlan plan = hetero_planner->plan_linear(
            M, N, K, W.format, (gpu != nullptr || !gpu_overrides.empty()), npu != nullptr);
        if (out_plan) *out_plan = plan;
        hetero_planner->record_dispatch(plan);

        // Fast path: small ops or CPU-winning ops pay ZERO accelerator dispatch overhead!
        if (!plan.uses_gpu() && !plan.uses_npu()) {
            if (shard_cache && should_use_cpu_vnni_shard(W, M, cpu_planner)) {
                if (const QuantLinearWeight* packed_cpu = shard_cache->get_or_pack_cpu_shard(
                        W, 0, N, cpu_planner.hw().pack_b, true, cpu_planner.hw().gemv_nr, &pool)) {
                    drex::ops::linear_quant_bf16_out(out_y, in_x, *packed_cpu, bias_f32, cpu_planner, pool);
                    return;
                }
            }
            drex::ops::linear_quant_bf16_out(out_y, in_x, W, bias_f32, cpu_planner, pool);
            return;
        }

        using clock = std::chrono::steady_clock;

        // 1. Launch NPU slice asynchronously
        AsyncTicket npu_ticket{};
        bool npu_launched = false;
        bool npu_was_cached = false;
        decltype(clock::now()) t_npu0{};
        if (plan.uses_npu() && npu) {
            LinearOpDesc d;
            d.input_x   = in_x.data_handle();
            d.output_y  = out_y.data_handle();
            d.weight    = &W;
            d.bias_f32  = bias_f32;
            d.M         = M;
            d.N_total   = N;
            d.K         = K;
            d.row_begin = plan.npu_begin;
            d.row_count = plan.npu_rows;
            const DeviceBuffer* cached = shard_cache
                ? shard_cache->get_or_upload(npu, W, plan.npu_begin, plan.npu_rows, &npu_was_cached)
                : nullptr;
            t_npu0 = clock::now();
            auto res = npu->launch_linear_async(d, cached);
            if (res) {
                npu_ticket   = *res;
                npu_launched = true;
            }
        }

        // 2. Launch ALL GPU slices asynchronously (single-GPU OR multi-GPU Tensor Parallelism!)
        struct LaunchedGpuSlice {
            IComputeBackend* dev        = nullptr;
            std::size_t      row_begin  = 0;
            std::size_t      row_count  = 0;
            AsyncTicket      ticket{};
            bool             launched   = false;
            bool             was_cached = false;
            decltype(clock::now()) t0{};
        };
        std::vector<LaunchedGpuSlice> launched_gpus;
        if (plan.uses_gpu()) {
            auto resolve_gpu = [&](std::size_t idx, BackendKind bk, std::uint32_t dev_idx) -> IComputeBackend* {
                if (!gpu_overrides.empty()) {
                    for (auto* b : gpu_overrides) {
                        if (b && b->caps().device_index == dev_idx) return b;
                    }
                    if (idx < gpu_overrides.size() && gpu_overrides[idx]) return gpu_overrides[idx];
                }
                if (auto* b = reg.get(bk, dev_idx)) return b;
                if (gpu_override) return gpu_override;
                return gpu;
            };

            if (!plan.gpu_slices.empty()) {
                launched_gpus.reserve(plan.gpu_slices.size());
                for (std::size_t si = 0; si < plan.gpu_slices.size(); ++si) {
                    const auto& gs = plan.gpu_slices[si];
                    if (gs.row_count == 0) continue;
                    LaunchedGpuSlice item;
                    item.dev       = resolve_gpu(si, gs.backend, gs.device_index);
                    item.row_begin = gs.row_begin;
                    item.row_count = gs.row_count;
                    if (item.dev) {
                        LinearOpDesc d;
                        d.input_x   = in_x.data_handle();
                        d.output_y  = out_y.data_handle();
                        d.weight    = &W;
                        d.bias_f32  = bias_f32;
                        d.M         = M;
                        d.N_total   = N;
                        d.K         = K;
                        d.row_begin = gs.row_begin;
                        d.row_count = gs.row_count;
                        const DeviceBuffer* cached = shard_cache
                            ? shard_cache->get_or_upload(item.dev, W, gs.row_begin, gs.row_count, &item.was_cached)
                            : nullptr;
                        item.t0 = clock::now();
                        auto res = item.dev->launch_linear_async(d, cached);
                        if (res) {
                            item.ticket   = *res;
                            item.launched = true;
                        }
                    }
                    launched_gpus.push_back(std::move(item));
                }
            } else if (gpu) {
                LaunchedGpuSlice item;
                item.dev       = gpu;
                item.row_begin = plan.gpu_begin;
                item.row_count = plan.gpu_rows;
                LinearOpDesc d;
                d.input_x   = in_x.data_handle();
                d.output_y  = out_y.data_handle();
                d.weight    = &W;
                d.bias_f32  = bias_f32;
                d.M         = M;
                d.N_total   = N;
                d.K         = K;
                d.row_begin = plan.gpu_begin;
                d.row_count = plan.gpu_rows;
                const DeviceBuffer* cached = shard_cache
                    ? shard_cache->get_or_upload(gpu, W, plan.gpu_begin, plan.gpu_rows, &item.was_cached)
                    : nullptr;
                item.t0 = clock::now();
                auto res = gpu->launch_linear_async(d, cached);
                if (res) {
                    item.ticket   = *res;
                    item.launched = true;
                }
                launched_gpus.push_back(std::move(item));
            }
        }

        // 3. Execute CPU slice inline while ALL GPUs & NPU run concurrently!
        if (plan.uses_cpu()) {
            auto t_cpu0 = clock::now();
            execute_cpu_row_slice(out_y, in_x, W, bias_f32, plan.cpu_begin, plan.cpu_rows, cpu_planner, pool, shard_cache);
            auto t_cpu1 = clock::now();
            double cpu_us = std::chrono::duration<double, std::micro>(t_cpu1 - t_cpu0).count();
            hetero_planner->record_timing(DeviceClass::CPU, cpu_us, plan.dev_pred_us[0], plan.dev_compute_bound[0]);
        }

        // 4. Synchronize all GPU slices (with transparent per-slice CPU fallback on error)
        if (plan.uses_gpu()) {
            if (launched_gpus.empty()) {
                execute_cpu_row_slice(out_y, in_x, W, bias_f32, plan.gpu_begin, plan.gpu_rows, cpu_planner, pool);
            } else {
                for (auto& item : launched_gpus) {
                    bool ok = false;
                    if (item.launched && item.dev) {
                        auto st = item.dev->wait(item.ticket);
                        if (st) {
                            ok = true;
                            if (item.was_cached) {
                                auto t_gpu1 = clock::now();
                                double gpu_us = std::chrono::duration<double, std::micro>(t_gpu1 - item.t0).count();
                                hetero_planner->record_timing(DeviceClass::GPU, gpu_us, plan.dev_pred_us[1], plan.dev_compute_bound[1]);
                            }
                        }
                    }
                    if (!ok) {
                        execute_cpu_row_slice(out_y, in_x, W, bias_f32, item.row_begin, item.row_count, cpu_planner, pool);
                    }
                }
            }
        }

        // 5. Synchronize NPU slice (with transparent CPU fallback on error)
        if (plan.uses_npu()) {
            bool ok = false;
            if (npu_launched && npu) {
                auto st = npu->wait(npu_ticket);
                if (st) {
                    ok = true;
                    if (npu_was_cached) {
                        auto t_npu1 = clock::now();
                        double npu_us = std::chrono::duration<double, std::micro>(t_npu1 - t_npu0).count();
                        hetero_planner->record_timing(DeviceClass::NPU, npu_us, plan.dev_pred_us[2], plan.dev_compute_bound[2]);
                    }
                }
            }
            if (!ok) {
                execute_cpu_row_slice(out_y, in_x, W, bias_f32, plan.npu_begin, plan.npu_rows, cpu_planner, pool);
            }
        }
    }

    // Helper: compute an exact disjoint N-row slice [row_begin, row_begin + row_count) on CPU
    // using the exact same QuantLinearWeight storage (works for BF16, F16, F32, Q8_0, Q4_0, etc.)
    static void execute_cpu_row_slice(
        mdspan2d<bf16> out_y,
        mdspan2d<const bf16> in_x,
        const QuantLinearWeight& W,
        const float* bias_f32,
        std::size_t row_begin,
        std::size_t row_count,
        const RuntimePlanner& cpu_planner,
        ThreadPool& pool,
        WeightShardCache* shard_cache = nullptr)
    {
        if (row_count == 0) return;
        const std::size_t M = in_x.extent(0);
        const std::size_t K = in_x.extent(1);
        const std::size_t N = W.rows;

        const bool want_vnni = should_use_cpu_vnni_shard(W, M, cpu_planner);
        if (row_begin == 0 && row_count == N) {
            if (shard_cache && want_vnni) {
                if (const QuantLinearWeight* packed_cpu = shard_cache->get_or_pack_cpu_shard(
                        W, 0, N, cpu_planner.hw().pack_b, true, cpu_planner.hw().gemv_nr, &pool)) {
                    drex::ops::linear_quant_bf16_out(out_y, in_x, *packed_cpu, bias_f32, cpu_planner, pool);
                    return;
                }
            }
            drex::ops::linear_quant_bf16_out(out_y, in_x, W, bias_f32, cpu_planner, pool);
            return;
        }

        // Per-shard CPU Pack-B / VNNI fast path (packs ONLY this CPU slice once!)
        const QuantLinearWeight* packed_cpu = nullptr;
        if (shard_cache && (cpu_planner.hw().pack_b || want_vnni)) {
            packed_cpu = shard_cache->get_or_pack_cpu_shard(
                W, row_begin, row_count, cpu_planner.hw().pack_b, want_vnni,
                cpu_planner.hw().gemv_nr, &pool);
        }
        if (packed_cpu) {
            const float* sub_bias = bias_f32 ? (bias_f32 + row_begin) : nullptr;
            if (M == 1) {
                mdspan2d<bf16> sub_out(out_y.data_handle() + row_begin, 1, row_count);
                drex::ops::linear_quant_bf16_out(sub_out, in_x, *packed_cpu, sub_bias, cpu_planner, pool);
            } else {
                aligned_vector<bf16> tmp(M * row_count);
                mdspan2d<bf16> tmp_view(tmp.data(), M, row_count);
                drex::ops::linear_quant_bf16_out(tmp_view, in_x, *packed_cpu, sub_bias, cpu_planner, pool);
                for (std::size_t m = 0; m < M; ++m) {
                    std::memcpy(out_y.data_handle() + m * N + row_begin,
                                tmp.data() + m * row_count,
                                row_count * sizeof(bf16));
                }
            }
            return;
        }

        // Fast contiguous slice for standard row-major formats (zero copy!)
        QuantLinearWeight sub = W;
        sub.rows = row_count;
        bool direct_slice = false;
        if (W.ptr && !is_cpu_packed_format(W.format)) {
            sub.ptr = W.ptr + row_begin * W.row_bytes();
            if (sub.row_scales) sub.row_scales += row_begin;
            if (W.format == WeightFormat::ST_AWQ_INT4 || W.format == WeightFormat::ST_GPTQ_INT4) {
                const std::size_t gs = W.group_size ? W.group_size : 128;
                const std::size_t ng = (K + gs - 1) / gs;
                if (sub.aux_scales) sub.aux_scales += row_begin * ng * 2;
                if (sub.aux_zeros)  sub.aux_zeros  += row_begin * ((ng + 7) / 8) * 4;
            } else if (W.format == WeightFormat::ST_MXFP4) {
                const std::size_t gs = W.group_size ? W.group_size : 32;
                const std::size_t ng = (K + gs - 1) / gs;
                if (sub.aux_scales) sub.aux_scales += row_begin * ng;
            }
            direct_slice = true;
        }

        if (direct_slice) {
            const float* sub_bias = bias_f32 ? (bias_f32 + row_begin) : nullptr;
            if (M == 1) {
                mdspan2d<bf16> sub_out(out_y.data_handle() + row_begin, 1, row_count);
                drex::ops::linear_quant_bf16_out(sub_out, in_x, sub, sub_bias, cpu_planner, pool);
            } else {
                aligned_vector<bf16> tmp(M * row_count);
                mdspan2d<bf16> tmp_view(tmp.data(), M, row_count);
                drex::ops::linear_quant_bf16_out(tmp_view, in_x, sub, sub_bias, cpu_planner, pool);
                for (std::size_t m = 0; m < M; ++m) {
                    std::memcpy(out_y.data_handle() + m * N + row_begin,
                                tmp.data() + m * row_count,
                                row_count * sizeof(bf16));
                }
            }
            return;
        }

        // Packed/non-trivial formats: fall back cleanly to full CPU linear for safety
        aligned_vector<bf16> tmp_full(M * N);
        mdspan2d<bf16> tmp_full_v(tmp_full.data(), M, N);
        drex::ops::linear_quant_bf16_out(tmp_full_v, in_x, W, bias_f32, cpu_planner, pool);
        for (std::size_t m = 0; m < M; ++m) {
            std::memcpy(out_y.data_handle() + m * N + row_begin,
                        tmp_full.data() + m * N + row_begin,
                        row_count * sizeof(bf16));
        }
    }
};

} // namespace drex::hal
