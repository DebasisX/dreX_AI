#pragma once

#include "drex/tuner/autotuner_stages.hpp"

namespace drex::autotune_v7 {

// Profile schema v7 stage: rooflines per physical device, each stored with its spread and sample
// count. These records document the ceilings; the planner keeps using the v6 fields.

using autotune_v6::Clock;
using autotune_v6::seconds_since;
using autotune_v6::V6Options;

// Rates of `fn` (units per call / seconds / 1e9), after one warm-up. Short calls are repeated inside
// a sample so that the clock resolution does not show up as spread.
template <typename Fn>
Measurement measure_rate(double units, int samples, Fn&& fn) {
    const auto t0 = Clock::now();
    fn();
    const double once = std::max(1e-9, seconds_since(t0));
    const int inner = static_cast<int>(std::clamp(2e-3 / once, 1.0, 1e5));
    std::vector<double> rates;
    for (int i = 0; i < samples; ++i) {
        const auto t = Clock::now();
        for (int k = 0; k < inner; ++k) fn();
        const double s = seconds_since(t);
        if (s > 0.0) rates.push_back(units * inner / s / 1e9);
    }
    return Measurement::of(std::move(rates));
}

inline std::uint64_t sum_words(const std::uint8_t* p, std::size_t bytes) noexcept {
    const auto* w = reinterpret_cast<const std::uint64_t*>(p);
    std::uint64_t a = 0;
    for (std::size_t i = 0; i < bytes / 8; ++i) a += w[i];
    return a;
}

inline void cpu_memory_rooflines(HardwareProfile& hw, ThreadPool& pool, const std::string& device, const V6Options& o) {
    const std::size_t nt = std::max<std::size_t>(1, pool.num_workers());
    const std::size_t line = std::max<std::size_t>(32, hw.cache_line_bytes);
    const std::size_t cold = autotune_v6::cold_bytes(hw, o);
    const int samples = std::max(5, o.reps());
    aligned_vector<std::uint8_t> src(cold), dst(cold);
    pool.parallel_for_static(cold / 4096, 16, nt, [&](std::size_t b, std::size_t e, std::size_t) {
        std::memset(src.data() + b * 4096, 1, (e - b) * 4096);
        std::memset(dst.data() + b * 4096, 2, (e - b) * 4096);
    });
    std::atomic<std::uint64_t> sink{0};

    const auto record = [&](const char* pattern, const char* level, std::size_t threads, std::size_t bytes, Measurement m) {
        CeilingRecord r;
        r.device = device; r.backend = "cpu"; r.kind = "memory"; r.unit = "GB/s";
        r.pattern = pattern; r.level = level; r.threads = threads; r.working_set = bytes; r.value = m;
        hw.ceilings.push_back(std::move(r));
    };
    // `per_thread` private caches: every worker reads its own slice
    const auto sequential = [&](const char* level, std::size_t per_thread, std::size_t threads) {
        const std::size_t slice = std::min(per_thread, cold / threads) / 64 * 64;
        // Small slices are read many times per dispatch, or the fork/join cost would hide the cache
        const std::size_t passes = std::max<std::size_t>(1, (std::size_t{8} << 20) / std::max<std::size_t>(64, slice));
        record("sequential", level, threads, slice * threads, measure_rate(static_cast<double>(slice * threads * passes), samples, [&] {
            pool.parallel_for_static(threads, 1, threads, [&](std::size_t b, std::size_t e, std::size_t) {
                std::uint64_t a = 0;
                for (std::size_t t = b; t < e; ++t)
                    for (std::size_t k = 0; k < passes; ++k) {
                        a += sum_words(src.data() + t * slice, slice);
                        std::atomic_signal_fence(std::memory_order_seq_cst); // keeps every pass
                    }
                sink.fetch_add(a, std::memory_order_relaxed);
            });
        }));
    };
    std::vector<std::size_t> teams{1};
    if (nt > 1) teams.push_back(nt);
    for (const std::size_t t : teams) {
        sequential("l1", hw.l1d_bytes / 2, t);
        sequential("l2", hw.l2_bytes / 2, t);
        // A small LLC share can fit into L2: not an LLC measurement then
        if (hw.l3_bytes / 2 / t > hw.l2_bytes) sequential("llc", hw.l3_bytes / 2 / t, t);
        sequential("dram", cold / t, t);
    }

    // Every line of the buffer once, but never two neighbours in a row. (One pass over a few lines would
    // fit into the caches.) A stride of exactly one L1d way puts consecutive visits into the same set.
    const auto strided = [&](const char* pattern, std::size_t stride) {
        const std::size_t steps = cold / stride;
        record(pattern, "dram", nt, steps * stride, measure_rate(static_cast<double>(steps * stride), samples, [&] {
            pool.parallel_for_static(steps, 64, nt, [&](std::size_t b, std::size_t e, std::size_t) {
                std::uint64_t a = 0;
                for (std::size_t off = 0; off < stride; off += line)
                    for (std::size_t i = b; i < e; ++i) a += *reinterpret_cast<const std::uint64_t*>(src.data() + i * stride + off);
                sink.fetch_add(a, std::memory_order_relaxed);
            });
        }));
    };
    const std::size_t way = std::max<std::size_t>(1024, hw.l1d_way_bytes);
    strided("strided", way / 2 + line);
    strided("aliased", way);

    // Read + write (KV and activation traffic), and several weight rows at once
    constexpr std::size_t kBlk = 64 * 1024;
    record("copy", "dram", nt, 2 * (cold / kBlk) * kBlk, measure_rate(2.0 * static_cast<double>(cold / kBlk * kBlk), samples, [&] {
        pool.parallel_for_static(cold / kBlk, 1, nt, [&](std::size_t b, std::size_t e, std::size_t) {
            std::memcpy(dst.data() + b * kBlk, src.data() + b * kBlk, (e - b) * kBlk);
        });
    }));
    const std::size_t groups = cold / (4 * kBlk);
    record("streams4", "dram", nt, groups * 4 * kBlk, measure_rate(static_cast<double>(groups * 4 * kBlk), samples, [&] {
        pool.parallel_for_static(groups, 1, nt, [&](std::size_t b, std::size_t e, std::size_t) {
            std::uint64_t a = 0;
            for (std::size_t g = b; g < e; ++g) {
                const auto* w = reinterpret_cast<const std::uint64_t*>(src.data() + g * 4 * kBlk);
                constexpr std::size_t s = kBlk / 8;
                for (std::size_t i = 0; i < s; ++i) a += w[i] + w[i + s] + w[i + 2 * s] + w[i + 3 * s];
            }
            sink.fetch_add(a, std::memory_order_relaxed);
        });
    }));

    // KV reads while the context grows: each head owns a region sized for the full context, and attention
    // reads only its filled front part. Short contexts sit in the caches, long ones stream from DRAM.
    constexpr std::size_t kTokenBytes = 64 * sizeof(bf16), kMaxContext = 8192; // one head of 64 dimensions
    const std::size_t region = kMaxContext * kTokenBytes, heads = cold / region;
    for (std::size_t context = 128; heads > 0 && context <= kMaxContext; context *= 4) {
        const std::size_t filled = context * kTokenBytes;
        record("kv_read", "kv", nt, heads * filled, measure_rate(static_cast<double>(heads * filled), samples, [&] {
            pool.parallel_for_static(heads, 1, nt, [&](std::size_t b, std::size_t e, std::size_t) {
                std::uint64_t a = 0;
                for (std::size_t h = b; h < e; ++h) a += sum_words(src.data() + h * region, filled);
                sink.fetch_add(a, std::memory_order_relaxed);
            });
        }));
        hw.ceilings.back().rows = context;
    }
}

// GEMV and GEMM through the real kernel path, on one core and on all of them
inline void cpu_compute_rooflines(HardwareProfile& hw, ThreadPool& pool, const std::string& device, const V6Options& o) {
    const std::size_t nt = std::max<std::size_t>(1, pool.num_workers());
    const int samples = std::max(5, o.reps());
    for (const auto& sp : autotune_v6::cpu_dtype_specs()) {
        if (!o.want(sp.name)) continue;
        std::vector<aligned_vector<std::uint8_t>> arena;
        constexpr std::size_t N = 1024, K = 1024;
        const QuantLinearWeight w = autotune_v6::make_weight(sp.fmt, N, K, arena, &pool);
        if (!w.valid()) continue;
        for (const std::size_t threads : {std::size_t{1}, nt}) {
            HardwareProfile team = hw;
            team.optimal_gemm_threads = team.optimal_gemv_threads = threads;
            const RuntimePlanner pl(team);
            for (const std::size_t M : {std::size_t{1}, std::size_t{64}}) {
                aligned_vector<bf16> a(M * K, bf16::from_float(0.01f)), c(M * N);
                mdspan2d<const bf16> av(a.data(), M, K);
                mdspan2d<bf16> cv(c.data(), M, N);
                CeilingRecord r;
                r.device = device; r.backend = "cpu"; r.kind = "compute"; r.unit = "GFLOP/s";
                r.pattern = M == 1 ? "gemv" : "gemm"; r.dtype = sp.name; r.threads = threads;
                r.batch = M; r.rows = N; r.cols = K;
                r.working_set = static_cast<std::size_t>(static_cast<double>(N * K) * sp.bpe);
                r.value = measure_rate(2.0 * static_cast<double>(M * N * K), samples,
                                       [&] { ops::linear_quant_bf16_out(cv, av, w, nullptr, pl, pool); });
                hw.ceilings.push_back(std::move(r));
            }
            if (nt == 1) break;
        }
    }
}

// Same interface for every accelerator. A backend that cannot run a measurement is recorded as unsupported.
inline void accelerator_rooflines(HardwareProfile& hw, hal::IComputeBackend& b, const std::string& device, const V6Options& o) {
    const int samples = std::max(5, o.reps());
    const auto record = [&](const char* kind, const char* pattern, const char* unit, std::size_t M, std::size_t N, std::size_t K,
                            const std::string& dtype, const std::function<Result<double>()>& bench) {
        CeilingRecord r;
        r.device = device; r.backend = hal::backend_kind_name(b.kind());
        r.kind = kind; r.pattern = pattern; r.unit = unit; r.dtype = dtype;
        r.level = std::string(kind) == "memory" ? "device" : "";
        r.batch = M; r.rows = N; r.cols = K;
        std::vector<double> rates;
        for (int i = 0; i < samples; ++i) {
            const auto v = bench();
            if (!v) { r.supported = false; r.reason = v.error().message; break; }
            rates.push_back(*v);
        }
        r.value = r.supported ? Measurement::of(std::move(rates)) : Measurement{};
        if (r.supported && !r.value.valid()) { r.supported = false; r.reason = "the backend returned no rate"; }
        hw.ceilings.push_back(std::move(r));
    };
    const std::size_t M = o.mobile ? 64 : 256;
    record("memory", "sequential", "GB/s", 1, 8192, 1024, "", [&] { return b.bench_bandwidth_gbps(8192, 1024, 2); });
    record("compute", "gemm", "GFLOP/s", M, 1024, 1024, "bf16", [&] { return b.bench_compute_gflops(M, 1024, 1024, 2); });
    for (const auto& [name, fmt] : {std::pair{"f16", WeightFormat::F16}, std::pair{"q8_0", WeightFormat::GGUF_Q8_0},
                                    std::pair{"q4_0", WeightFormat::GGUF_Q4_0}}) {
        if (o.want(name))
            record("compute", "gemm", "GFLOP/s", M, 1024, 1024, name, [&] { return b.bench_quant_prefill_gflops(fmt, M, 1024, 1024, 2); });
    }
}

// Costs of moving work and data to a device, as its backend measured them in the earlier stages
inline void transfer_records(HardwareProfile& hw, const hal::AcceleratorProfile& p, const std::string& device) {
    const auto record = [&](const char* pattern, const char* unit, double value, const char* missing) {
        CeilingRecord r;
        r.device = device; r.backend = hal::backend_kind_name(p.caps.backend);
        r.kind = "transfer"; r.pattern = pattern; r.unit = unit;
        r.supported = value > 0.0;
        if (r.supported) r.value = Measurement::of({value});
        else             r.reason = missing;
        hw.ceilings.push_back(std::move(r));
    };
    const char* no_copy = p.caps.is_uma ? "unified memory: nothing is copied" : "not measured by this backend";
    record("h2d", "GB/s", p.h2d_bw_gbps, no_copy);
    record("d2h", "GB/s", p.d2h_bw_gbps, no_copy);
    record("kv_export", "GB/s", p.kv_export_bw_gbps, "not measured by this backend");
    record("launch", "us", p.launch_latency_us, "not measured by this backend");
    record("sync", "us", p.sync_latency_us, "not measured by this backend");
}

inline void run_rooflines(HardwareProfile& hw, const std::vector<hal::IComputeBackend*>& backends, const V6Options& o) {
    const auto t0 = Clock::now();
    std::vector<hal::AcceleratorCaps> caps;
    for (const auto* b : backends) caps.push_back(b->caps());
    hw.physical_devices = group_physical_devices(hw.cpu_vendor, hw.cpu_model, caps);
    hw.ceilings.clear();
    const std::string cpu = hw.physical_devices.front().id;
    {
        ThreadPool pool(hw); // released before the accelerators run: its workers spin
        cpu_memory_rooflines(hw, pool, cpu, o);
        cpu_compute_rooflines(hw, pool, cpu, o);
    }
    for (auto* b : backends) {
        if (b->device_class() == hal::DeviceClass::CPU) continue;
        const std::string api = std::string(hal::backend_kind_name(b->kind())) + ":" + std::to_string(b->caps().device_index);
        for (const auto& d : hw.physical_devices)
            if (std::find(d.backends.begin(), d.backends.end(), api) != d.backends.end()) {
                accelerator_rooflines(hw, *b, d.id, o);
                for (const auto& p : hw.accelerators)
                    if (p.caps.backend == b->kind() && p.caps.device_index == b->caps().device_index) transfer_records(hw, p, d.id);
            }
    }
    if (!o.verbose) return;
    std::cout << "  [Schema v7] " << hw.physical_devices.size() << " physical devices, " << hw.ceilings.size()
              << " roofline records (" << std::fixed << std::setprecision(1) << seconds_since(t0) << " s)\n";
}

} // namespace drex::autotune_v7
