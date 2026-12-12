#pragma once

#include "drex/core/parallel.hpp"
#include "drex/core/planner.hpp"
#include "drex/core/quant_weights.hpp"
#include "drex/core/status.hpp"
#include "drex/core/types.hpp"
#include "drex/hal/backend.hpp"
#include "drex/hal/hetero_planner.hpp"

#include <chrono>
#include <cstddef>
#include <cstring>
#include <map>
#include <mutex>
#include <tuple>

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
        Key k{W.ptr, row_begin, row_count, static_cast<std::uint8_t>(backend->kind())};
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
        std::lock_guard<std::mutex> lk(mu_);
        auto [it, inserted] = entries_.emplace(k, Entry{backend, std::move(*res)});
        if (!inserted) {
            // Another thread raced us; free duplicate
            DeviceBuffer dup = std::move(*res);
            backend->free_buffer(dup);
        }
        return &it->second.buf;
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
        if (!enable_pack_b || !W.ptr || row_count == 0) return nullptr;
        if (W.format != WeightFormat::BF16 && W.format != WeightFormat::GGUF_Q8_0) return nullptr;

        Key k{W.ptr, row_begin, row_count, static_cast<std::uint8_t>(BackendKind::CPU)};
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = cpu_packed_.find(k);
            if (it != cpu_packed_.end()) return &it->second.weight;
        }

        QuantLinearWeight sub = W;
        sub.rows = row_count;
        if (W.format == WeightFormat::BF16) {
            sub.ptr = W.ptr + row_begin * W.cols * sizeof(bf16);
        } else {
            sub.ptr = W.ptr + row_begin * ((W.cols + 31) / 32) * 34;
        }

        WeightFormat dst_fmt = W.format;
        if (W.format == WeightFormat::BF16) {
            dst_fmt = enable_vnni ? WeightFormat::BF16_VNNI2 : WeightFormat::BF16_PACKED;
        } else if (W.format == WeightFormat::GGUF_Q8_0 && enable_vnni) {
            dst_fmt = WeightFormat::Q8_VNNI4;
        } else {
            return nullptr;
        }

        auto arena = std::make_unique<std::vector<aligned_vector<std::uint8_t>>>();
        QuantLinearWeight packed = convert_and_pack_weight(sub, dst_fmt, true, *arena, pool, pack_nr);
        if (!packed.valid()) return nullptr;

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
    using Key = std::tuple<const std::uint8_t*, std::size_t, std::size_t, std::uint8_t>;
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
//        f) Feeds measured wall times back into HeterogeneousPlanner::record_timing()
//           for closed-loop thermal/jitter rebalancing.
// ============================================================================
class MultiDeviceDispatcher {
public:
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
        WeightShardCache* shard_cache = nullptr)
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

        IComputeBackend* gpu = gpu_override ? gpu_override
            : BackendRegistry::instance().best_for_class(DeviceClass::GPU);
        IComputeBackend* npu = npu_override ? npu_override
            : BackendRegistry::instance().best_for_class(DeviceClass::NPU);

        HeterogeneousOpPlan plan = hetero_planner->plan_linear(
            M, N, K, W.format, gpu != nullptr, npu != nullptr);
        if (out_plan) *out_plan = plan;
        hetero_planner->record_dispatch(plan);

        // Fast path: small ops or CPU-winning ops pay ZERO accelerator dispatch overhead!
        if (!plan.uses_gpu() && !plan.uses_npu()) {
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

        // 2. Launch GPU slice asynchronously
        AsyncTicket gpu_ticket{};
        bool gpu_launched = false;
        bool gpu_was_cached = false;
        decltype(clock::now()) t_gpu0{};
        if (plan.uses_gpu() && gpu) {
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
                ? shard_cache->get_or_upload(gpu, W, plan.gpu_begin, plan.gpu_rows, &gpu_was_cached)
                : nullptr;
            t_gpu0 = clock::now();
            auto res = gpu->launch_linear_async(d, cached);
            if (res) {
                gpu_ticket   = *res;
                gpu_launched = true;
            }
        }

        // 3. Execute CPU slice inline while GPU & NPU run concurrently!
        if (plan.uses_cpu()) {
            auto t_cpu0 = clock::now();
            execute_cpu_row_slice(out_y, in_x, W, bias_f32, plan.cpu_begin, plan.cpu_rows, cpu_planner, pool, shard_cache);
            auto t_cpu1 = clock::now();
            double cpu_us = std::chrono::duration<double, std::micro>(t_cpu1 - t_cpu0).count();
            hetero_planner->record_timing(DeviceClass::CPU, cpu_us, plan.predicted_us);
        }

        // 4. Synchronize GPU slice (with transparent CPU fallback on error)
        if (plan.uses_gpu()) {
            bool ok = false;
            if (gpu_launched && gpu) {
                auto st = gpu->wait(gpu_ticket);
                if (st) {
                    ok = true;
                    if (gpu_was_cached) {
                        auto t_gpu1 = clock::now();
                        double gpu_us = std::chrono::duration<double, std::micro>(t_gpu1 - t_gpu0).count();
                        hetero_planner->record_timing(DeviceClass::GPU, gpu_us, plan.predicted_us);
                    }
                }
            }
            if (!ok) {
                execute_cpu_row_slice(out_y, in_x, W, bias_f32, plan.gpu_begin, plan.gpu_rows, cpu_planner, pool);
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
                        hetero_planner->record_timing(DeviceClass::NPU, npu_us, plan.predicted_us);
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

        if (row_begin == 0 && row_count == N) {
            drex::ops::linear_quant_bf16_out(out_y, in_x, W, bias_f32, cpu_planner, pool);
            return;
        }

        // Per-shard CPU Pack-B / VNNI fast path (packs ONLY this CPU slice once!)
        const QuantLinearWeight* packed_cpu = nullptr;
        if (shard_cache && cpu_planner.hw().pack_b) {
            packed_cpu = shard_cache->get_or_pack_cpu_shard(
                W, row_begin, row_count, true, cpu_planner.hw().pack_vnni,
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
        if (W.format == WeightFormat::BF16 && W.ptr) {
            sub.ptr = W.ptr + row_begin * K * sizeof(bf16);
            direct_slice = true;
        } else if (W.format == WeightFormat::F16 && W.ptr) {
            sub.ptr = W.ptr + row_begin * K * sizeof(std::uint16_t);
            direct_slice = true;
        } else if (W.format == WeightFormat::F32 && W.ptr) {
            sub.ptr = W.ptr + row_begin * K * sizeof(float);
            direct_slice = true;
        } else if (W.format == WeightFormat::GGUF_Q8_0 && W.ptr) {
            const std::size_t blocks_per_row = (K + 31) / 32;
            sub.ptr = W.ptr + row_begin * blocks_per_row * 34;
            direct_slice = true;
        } else if (W.format == WeightFormat::GGUF_Q4_0 && W.ptr) {
            const std::size_t blocks_per_row = (K + 31) / 32;
            sub.ptr = W.ptr + row_begin * blocks_per_row * 18;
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
