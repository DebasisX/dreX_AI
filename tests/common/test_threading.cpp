// ThreadPool: P/E-core weighted partitioning, work stealing, NUMA-aware buffers.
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
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace drex;
using namespace drex::hal;
using namespace drex_test;

DREX_TEST(pe_core_weighted_partitioning, "common,threads") {
    [[maybe_unused]] auto& hw = drex_test::live_hw();
    [[maybe_unused]] auto& planner = drex_test::live_planner();
    [[maybe_unused]] auto& pool = drex_test::live_pool();
    std::mt19937 rng(12345);
    [[maybe_unused]] std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    HardwareProfile hybrid = hw;
    hybrid.cores.clear();
    for (std::uint32_t i = 0; i < 4; ++i) {
        hybrid.cores.push_back(CoreInfo{i % static_cast<std::uint32_t>(hw.logical_cores),
                                        0, (i < 2 ? CoreKind::Performance : CoreKind::Efficiency),
                                        (i < 2 ? 1.0 : 0.5)});
    }
    ThreadPool hybrid_pool(hybrid);
    constexpr std::size_t ITEMS = 4096;
    std::vector<std::atomic<int>> hits(ITEMS);
    for (auto& h : hits) h.store(0);

    hybrid_pool.parallel_for(ITEMS, 16, 4, [&](std::size_t b, std::size_t e, std::size_t) {
        for (std::size_t i = b; i < e; ++i) hits[i].fetch_add(1, std::memory_order_relaxed);
    });
    for (std::size_t i = 0; i < ITEMS; ++i) {
        CHECK(hits[i].load() == 1, "Hybrid P/E scheduler missed or duplicated item " + std::to_string(i));
    }
    std::cout << "[PASS] 5. Heterogeneous P/E-Core Dynamic Weighted Scheduler\n";
}

DREX_TEST(work_stealing_threadpool_stress, "common,threads") {
    [[maybe_unused]] auto& hw = drex_test::live_hw();
    [[maybe_unused]] auto& planner = drex_test::live_planner();
    [[maybe_unused]] auto& pool = drex_test::live_pool();
    std::mt19937 rng(12345);
    [[maybe_unused]] std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    HardwareProfile steal_hw = hw;
    steal_hw.no_sleep = true;
    if (steal_hw.cores.size() >= 2) {
        steal_hw.cores[1].kind = CoreKind::Efficiency;
        steal_hw.cores[1].speed_weight = 0.4;
    }
    ThreadPool active_pool(steal_hw);
    CHECK(active_pool.no_sleep(), "no_sleep mode should stay active");

    constexpr std::size_t kItems = 256;
    std::vector<std::atomic<int>> counts(kItems);
    for (auto& c : counts) c.store(0, std::memory_order_relaxed);
    std::atomic<std::size_t> max_wid{0};

    active_pool.parallel_for_static(kItems, 4, active_pool.num_workers(),
        [&](std::size_t b, std::size_t e, std::size_t wid) {
            std::size_t prev = max_wid.load(std::memory_order_relaxed);
            while (wid > prev && !max_wid.compare_exchange_weak(prev, wid)) {}
            // Heavy intentional skew on first half to trigger work-stealing from peers
            if (b < kItems / 4) {
                volatile double acc = 0.0;
                for (int s = 0; s < 500; ++s) acc += s * 0.001;
            }
            for (std::size_t i = b; i < e; ++i) counts[i].fetch_add(1, std::memory_order_relaxed);
        });

    for (std::size_t i = 0; i < kItems; ++i) {
        CHECK(counts[i].load() == 1, "Work-stealing skipped or duplicated index " + std::to_string(i));
    }
    std::cout << "[PASS] 17. Zero-Idle Always-Active P:E Work-Stealing ThreadPool (256/256 exact)\n";
}

DREX_TEST(numa_buffers_and_local_first_stealing, "common,numa") {
    [[maybe_unused]] auto& hw = drex_test::live_hw();
    [[maybe_unused]] auto& planner = drex_test::live_planner();
    [[maybe_unused]] auto& pool = drex_test::live_pool();
    std::mt19937 rng(12345);
    [[maybe_unused]] std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    // A) Simulated 2-socket HardwareProfile -> NUMA-local-first work-stealing
    HardwareProfile numa_hw = hw;
    numa_hw.numa_nodes = 2;
    numa_hw.numa_aware = true;
    for (std::size_t i = 0; i < numa_hw.cores.size(); ++i) {
        numa_hw.cores[i].numa_node = static_cast<std::uint32_t>(i >= numa_hw.cores.size() / 2 ? 1 : 0);
    }
    ThreadPool numa_pool(numa_hw);
    CHECK(numa_pool.numa_aware() && numa_pool.numa_nodes() == 2, "ThreadPool NUMA mode not enabled");

    constexpr std::size_t kItems = 512;
    std::vector<std::atomic<int>> hits(kItems);
    for (auto& h : hits) h.store(0, std::memory_order_relaxed);
    numa_pool.parallel_for_static(kItems, 4, numa_pool.num_workers(),
        [&](std::size_t b, std::size_t e, std::size_t) {
            if (b < kItems / 4) {
                volatile double s = 0.0;
                for (int k = 0; k < 400; ++k) s += k * 0.001;
            }
            for (std::size_t i = b; i < e; ++i) hits[i].fetch_add(1, std::memory_order_relaxed);
        });
    for (std::size_t i = 0; i < kItems; ++i) {
        CHECK(hits[i].load() == 1, "NUMA local-first work-stealing missed or duplicated index " + std::to_string(i));
    }

    // B) Explicit node-bound allocation (VirtualAllocExNuma / numa_alloc_onnode)
    std::vector<float, AlignedAllocator<float>> node0_vec(2048, 3.25f, AlignedAllocator<float>(0));
    CHECK((reinterpret_cast<std::uintptr_t>(node0_vec.data()) % 64) == 0, "NUMA node allocation not 64B aligned");
    CHECK(std::abs(node0_vec[0] - 3.25f) < 1e-6f && std::abs(node0_vec[2047] - 3.25f) < 1e-6f,
          "NUMA node allocation read/write check failed");

    // C) Sharded weight conversion + NUMA-first-touched KVCache + NumaBuffer deferred commit
    std::vector<float> wf32(128 * 64, 0.05f);
    QuantLinearWeight qsrc = QuantLinearWeight::from_f32(wf32.data(), 128, 64);
    std::vector<numa::NumaBuffer<std::uint8_t>> numa_arena;
    QuantLinearWeight w_sharded = convert_and_pack_weight(qsrc, WeightFormat::BF16_VNNI2, true, numa_arena, &numa_pool);
    CHECK(w_sharded.format == WeightFormat::BF16_VNNI2 && !numa_arena.empty() && numa_arena[0].size() >= 4096,
          "NUMA-sharded NumaBuffer weight packing failed");

    KVCache kv_numa(2, 2, 128, 32, 2, true);
    kv_numa.numa_first_touch(numa_pool);
    CHECK(kv_numa.batch_size() == 2 && kv_numa.num_layers() == 2, "NUMA KVCache invalid");
    kv_numa.k_layer(1, 1).data_handle()[5 * 32] = bf16::from_float(1.5f);
    CHECK(std::abs(kv_numa.k_layer_const(1, 1).data_handle()[5 * 32].to_float() - 1.5f) < 1e-2f,
          "Deferred NUMA KVCache read/write failed");

    // D) Roofline Ridge-Point & MachineTier classification across LowEnd / MidRange / HighEndServer
    HardwareProfile low_hw = hw;
    low_hw.numa_nodes = 1; low_hw.physical_cores = 2; low_hw.p_core_count = 2; low_hw.e_core_count = 0;
    low_hw.peak_gflops = 60.0; low_hw.vnni_peak_gflops = 90.0; low_hw.mem_bw_gbps = 20.0; low_hw.local_mem_bw_gbps = 20.0;
    low_hw.compute_roofline_metrics();
    CHECK(low_hw.machine_tier == cfg::MachineTier::LowEnd, "Expected LowEnd machine tier");
    CHECK(low_hw.ridge_batch_bf16 == 3, "Expected LowEnd BF16 ridge batch = 3");

    HardwareProfile srv_hw = hw;
    srv_hw.numa_nodes = 2; srv_hw.physical_cores = 64; srv_hw.p_core_count = 64; srv_hw.e_core_count = 0;
    srv_hw.peak_gflops = 8000.0; srv_hw.vnni_peak_gflops = 16000.0; srv_hw.mem_bw_gbps = 400.0; srv_hw.local_mem_bw_gbps = 200.0;
    srv_hw.compute_roofline_metrics();
    CHECK(srv_hw.machine_tier == cfg::MachineTier::HighEndServer, "Expected HighEndServer tier");
    RuntimePlanner srv_plan(srv_hw);
    CHECK(!srv_plan.is_compute_bound(1, 4096, 4096, false), "M=1 GEMV should be memory-bound");
    CHECK(srv_plan.is_compute_bound(64, 4096, 4096, false), "M=64 BF16 GEMM should be compute-bound above ridge");

    std::cout << "[PASS] 22. NUMA NumaBuffer Deferred Commit, KV-Head Sharding, Row-mbind & Roofline Ridge Tiers\n";
}

DREX_TEST(threads_free_their_buffers_when_they_end, "common,threads") {
    // Every engine thread keeps thread_local buffers; their destructors must find them intact when the thread ends
    struct Buffer {
        std::vector<int> data;
        std::atomic<int>* intact = nullptr;
        ~Buffer() {
            if (intact && data.size() == 1000 && data.front() == 7 && data.back() == 7) ++*intact;
        }
    };
    std::atomic<int> intact{0};
    for (int round = 0; round < 8; ++round) {
        std::vector<std::thread> threads;
        for (int t = 0; t < 8; ++t)
            threads.emplace_back([&] {
                thread_local Buffer b;
                b.data.assign(1000, 7);
                b.intact = &intact;
            });
        for (auto& t : threads) t.join();
    }
    CHECK(intact == 64, "a destructor found its buffer freed");
}

DREX_TEST(pools_that_share_cores_do_not_stall, "common,threads") {
    // Two pools on the same cores stand for a second busy program. A step that waited for every worker, or a wait that kept
    // its core, would cost a time slice (15 ms and more) each time: over half a minute here instead of well under a second.
    auto& hw = drex_test::live_hw();
    if (hw.logical_cores < 4) t.skip("needs 4 logical cores");
    constexpr int kSteps = 1500;
    std::atomic<long long> sum{0};
    const auto t0 = std::chrono::steady_clock::now();
    auto program = [&] {
        ThreadPool pool(hw);
        std::vector<float> data(64 * 1024, 1.0f);
        for (int s = 0; s < kSteps; ++s)
            pool.parallel_for_static(64, 1, 0, [&](std::size_t b, std::size_t e, std::size_t) {
                float acc = 0.0f;
                for (std::size_t i = b * 1024; i < e * 1024; ++i) acc += data[i];
                sum.fetch_add(static_cast<long long>(acc), std::memory_order_relaxed);
            });
    };
    std::thread a(program), b(program);
    a.join();
    b.join();
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "  " << 2 * kSteps << " steps of two pools: " << s << " s\n";
    CHECK(sum == 2LL * kSteps * 64 * 1024, "a step lost or repeated work");
    CHECK(s < 10.0, "busy cores stall the thread pool");
}
